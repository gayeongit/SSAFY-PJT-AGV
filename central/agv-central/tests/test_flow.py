import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from dispatch.app import create_app
from dispatch.domain import Conflict, Store, parse_layout

LAYOUT = [['red','blue',None],['green',None,None],[None,None,None]]


class Rig:
    def __init__(self, path, counts=None):
        self.now = 1000
        self.s = Store(path, clock=lambda:self.now)
        self.sessions = {}
        for role in ('supplier','collector'):
            self.sessions[role] = self.s.new_session(role)['session']
            self.beat(role)
        self.s.supplier_config({'destination':'handoff-orange'})
        self.s.stock_update('supplier', dict(counts=counts or dict(red=3,blue=3,green=2),
            needs_check=False, session=self.sessions['supplier'], seq=0))

    def beat(self, role, ready=True, seq=0):
        self.s.heartbeat(role, dict(session=self.sessions[role],seq=seq,ready=ready,mode='simulation'))

    def create(self, layout=LAYOUT, key=None):
        return self.s.create_job(dict(layout=layout,destination='handoff-orange'),key or uuid.uuid4().hex)

    def j(self, jid):
        return next(j for j in self.s.snapshot()['jobs'] if j['id']==jid)

    def action(self, jid, action, **kw):
        return self.s.operator(jid, action, dict(version=self.j(jid)['version'],**kw))

    def event(self, role, kind, jid=None, slot=0, attempt=1, **kw):
        body=dict(session=self.sessions[role],event_id=uuid.uuid4().hex,kind=kind,
                  job_id=jid,slot=slot,attempt=attempt,**kw)
        self.s.report(role, body)
        return body

    def zone(self, role, jid):
        z=self.s.zone(role,'acquire',dict(job_id=jid))
        self.s.zone(role,'enter',dict(token=z['token']))
        return z['token']

    def exit(self, role, token):
        self.s.zone(role,'exit',dict(token=token,exit_confirmed=True))

    def supply(self, jid, slot=0, attempt=1):
        self.event('supplier','pick',jid,slot,attempt)
        token=self.zone('supplier',jid)
        self.event('supplier','drop',jid,slot,attempt,zone_token=token)
        self.exit('supplier',token)
        self.now+=3

    def collect(self, jid, slot=0, attempt=1):
        self.s.reserve('collector',jid,slot,attempt)
        token=self.zone('collector',jid)
        self.event('collector','collect',jid,slot,attempt,zone_token=token)
        self.exit('collector',token)

    def finish(self, jid, slot=0, attempt=1):
        self.supply(jid,slot,attempt)
        self.collect(jid,slot,attempt)
        self.event('collector','stack',jid,slot,attempt,stable_confirmed=True)


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path/'state.sqlite3')


def test_layout_compiles_from_bottom():
    cells,stages=parse_layout(LAYOUT)
    assert len(cells)==3
    assert stages==[dict(priority=1,items=[dict(color='red',quantity=1),dict(color='blue',quantity=1)]),
                    dict(priority=2,items=[dict(color='green',quantity=1)])]


@pytest.mark.parametrize('layout', [[], [[None]*4]*3, [[None]*3]*3,
    [['red',None,None],[None,'green',None],[None]*3], [['purple',None,None],[None]*3,[None]*3]])
def test_invalid_layouts(layout):
    with pytest.raises(Conflict): parse_layout(layout)


def test_source_not_initialized_blocks(tmp_path):
    s=Store(tmp_path/'state.sqlite3')
    s.supplier_config({'destination':'x'})
    with pytest.raises(Conflict,match='최신'):s.create_job(dict(layout=LAYOUT,destination='x'),uuid.uuid4().hex)
    assert not s.snapshot()['jobs']


def test_all_layers_count_stock_shortage(tmp_path):
    r=Rig(tmp_path/'s.sqlite3',dict(red=1,blue=0,green=0))
    with pytest.raises(Conflict) as ex:r.create([['red',None,None],['red',None,None],[None]*3])
    assert ex.value.code=='stock_shortage'
    assert not r.s.snapshot()['jobs']


def test_atomic_allocation_prevents_concurrent_requests(tmp_path):
    r=Rig(tmp_path/'s.sqlite3',dict(red=1,blue=0,green=0))
    layout=[['red',None,None],[None]*3,[None]*3]
    def create(_):
        try:r.create(layout);return True
        except Conflict:return False
    with ThreadPoolExecutor(2) as pool:assert sum(pool.map(create,range(2)))==1
    snap=r.s.snapshot();assert snap['stock']['counts']['red']==1
    assert snap['stock']['available']['red']==0


def test_registration_idempotency(rig):
    a=rig.create(key='same-key-1234');b=rig.create(key='same-key-1234');assert a['id']==b['id']
    with pytest.raises(Conflict):rig.create([['red',None,None],[None]*3,[None]*3],key='same-key-1234')


def test_request_starts_at_once_and_only_one_job(rig):
    # 12/02: no queue - a request starts immediately and a second one is refused while it is open.
    j=rig.create();assert j['status']=='running';assert rig.s.commands('supplier')['candidates']
    with pytest.raises(Conflict) as ex:rig.create()
    assert ex.value.code=='busy'
    assert len(rig.s.snapshot()['jobs'])==1 and rig.s.snapshot()['job']['id']==j['id']


def test_start_needs_both_prepared_and_stores_nothing_otherwise(rig):
    rig.beat('collector',False,seq=1)
    with pytest.raises(Conflict) as ex:rig.create()
    assert ex.value.code=='not_ready' and not rig.s.snapshot()['jobs']
    rig.beat('collector',True,seq=2);assert rig.create()['status']=='running'
    with pytest.raises(Conflict):rig.s.operator(rig.s.snapshot()['job']['id'],'start',dict(version=rig.s.snapshot()['job']['version']))


def test_stale_connection_blocks_start_and_commands(rig):
    rig.now+=16
    with pytest.raises(Conflict):rig.create()
    rig.beat('supplier',seq=1);rig.beat('collector',seq=1);j=rig.create()
    rig.now+=16;assert not rig.s.commands('supplier')['candidates']
    assert rig.j(j['id'])['status']=='paused'
    rig.beat('supplier',seq=2);rig.beat('collector',seq=2)
    assert not rig.s.commands('supplier')['candidates']


def test_full_flow_waits_for_lower_assembly(rig):
    jid=rig.create()['id']
    # 12/01: one block waits in the handoff square at a time. 12/08: the supplier may already fetch
    # the next block; only the drop (zone acquire) waits for collection.
    for slot in (0,1):
        rig.supply(jid,slot)
        nxt=rig.s.commands('supplier')['candidates']
        assert nxt and all(u['state']=='demand' for u in nxt)
        with pytest.raises(Conflict) as full:rig.zone('supplier',jid)
        assert full.value.code=='handoff_full'
        rig.collect(jid,slot);rig.event('collector','stack',jid,slot,stable_confirmed=True)
    assert rig.j(jid)['supplied']==2 and rig.j(jid)['placed']==2
    rig.finish(jid,3)
    assert rig.j(jid)['status']=='completed' and rig.j(jid)['supplied']==3


def test_zone_exclusion_and_explicit_exit(rig):
    jid=rig.create()['id']
    token=rig.zone('supplier',jid)
    with pytest.raises(Conflict):rig.zone('collector',jid)
    with pytest.raises(Conflict):rig.s.zone('supplier','exit',dict(token=token))
    rig.event('supplier','pick',jid,0)
    rig.event('supplier','drop',jid,0,zone_token=token)
    assert rig.s.snapshot()['zone']['owner']=='supplier'
    rig.exit('supplier',token);rig.zone('collector',jid)


def test_zone_does_not_expire_on_disconnect(rig):
    jid=rig.create()['id'];rig.zone('supplier',jid)
    rig.now+=1000
    assert rig.s.snapshot()['zone']['owner']=='supplier'
    with pytest.raises(Conflict):rig.zone('collector',jid)


def test_duplicate_pick_not_double_decrement(rig):
    jid=rig.create()['id'];event=rig.event('supplier','pick',jid)
    assert rig.s.report('supplier',event)['duplicate']
    assert rig.s.snapshot()['stock']['counts']['red']==2
    event['slot']=1
    with pytest.raises(Conflict):rig.s.report('supplier',event)


def test_collection_needs_reservation_and_zone(rig):
    jid=rig.create()['id'];rig.supply(jid)
    with pytest.raises(Conflict):rig.event('collector','collect',jid)
    token=rig.zone('collector',jid)
    with pytest.raises(Conflict):rig.event('collector','collect',jid,zone_token=token)


def test_no_loss_or_restock_reports(tmp_path):
    # 12/02: 낙하·보충 복구는 지원하지 않는다 -> 보고 자체를 받지 않고, 작업은 그대로 진행·완료
    r=Rig(tmp_path/'s.sqlite3',dict(red=1,blue=0,green=0))
    jid=r.create([['red',None,None],[None]*3,[None]*3])['id']
    r.supply(jid);r.collect(jid)
    with pytest.raises(Conflict):r.event('collector','loss',jid)
    with pytest.raises(Conflict):r.event('supplier','restock',color='red',quantity=1)
    assert r.j(jid)['status']=='running'
    r.event('collector','stack',jid,stable_confirmed=True)
    j=r.j(jid);assert j['status']=='completed' and j['placed']==1 and 'losses' not in j


def test_resume_needs_no_scene_check(rig):
    # 12/02: 재개는 현장 확인 체크 없이, 막는 것이 없으면 된다
    jid=rig.create()['id'];rig.action(jid,'pause')
    rig.action(jid,'resume');assert rig.j(jid)['status']=='running'


def test_cancellation_keeps_carrying(rig):
    jid=rig.create()['id'];rig.event('supplier','pick',jid)
    rig.action(jid,'end');snap=rig.s.snapshot()
    assert snap['jobs'][0]['units'][0]['state']=='supplier_carry'
    assert snap['stock']['counts']['red']==2
    assert snap['stock']['allocated']==dict(red=0,blue=0,green=0)


def test_restart_keeps_carry_stock_and_zone_needs_review(rig):
    jid=rig.create()['id'];rig.event('supplier','pick',jid);rig.zone('supplier',jid)
    s=Store(rig.s.path,clock=lambda:rig.now);snap=s.snapshot()
    assert snap['jobs'][0]['status']=='paused'
    assert snap['zone']['owner']=='supplier' and snap['zone']['review']
    assert not any(r['ready'] for r in snap['robots'])
    assert snap['stock']['counts']['red']==2


def test_full_stock_snapshot_cannot_overwrite_inflight_change(rig):
    jid=rig.create()['id'];rig.event('supplier','pick',jid)
    with pytest.raises(Conflict):rig.s.stock_update('supplier',dict(counts=dict(red=3,blue=3,green=2),
        session=rig.sessions['supplier'],seq=1,needs_check=False))


def test_stale_status_and_old_session_rejected(rig):
    with pytest.raises(Conflict):rig.beat('supplier',seq=0)
    rig.s.new_session('supplier')
    with pytest.raises(Conflict):rig.beat('supplier',seq=1)


def test_api_auth_roles_and_static(tmp_path):
    app=create_app(tmp_path,tokens={x:x+'-test-token' for x in ('operator','supplier','collector')})
    with TestClient(app) as c:
        assert c.get('/health').status_code==200
        assert c.get('/').status_code==200
        assert c.get('/api/v1/state').status_code==401
        assert c.post('/api/v1/robots/me/session',json={},headers={'Authorization':'Bearer operator-test-token'}).status_code==403
        assert c.post('/api/v1/requests',json={},headers={'Authorization':'Bearer collector-test-token'}).status_code==403


def test_real_source_drop_waits_three_seconds_for_simulated_collector(rig):
    rig.s.heartbeat('supplier',dict(session=rig.sessions['supplier'],seq=1,ready=True,mode='hardware'))
    jid=rig.create()['id']
    zone=rig.s.zone('supplier','acquire',dict(job_id=jid))
    cycle=rig.s.supply_cycle('supplier',dict(cycle_id='physical-cycle',job_id=jid,
        session=rig.sessions['supplier'],zone_token=zone['token']))
    assert cycle['units'][0]['slot']==0
    rig.event('supplier','pick',jid,cycle_id='physical-cycle')
    rig.event('supplier','drop',jid,cycle_id='physical-cycle',zone_token=zone['token'])
    assert not rig.s.commands('collector')['candidates']
    with pytest.raises(Conflict):rig.s.zone('supplier','simulation-handoff',dict(token=zone['token'],arm_clear_confirmed=True))
    rig.now+=3
    rig.s.zone('supplier','simulation-handoff',dict(token=zone['token'],arm_clear_confirmed=True))
    assert rig.s.commands('collector')['candidates'][0]['slot']==0


def test_actual_pick_result_after_pause_is_not_lost(rig):
    rig.s.heartbeat('supplier',dict(session=rig.sessions['supplier'],seq=1,ready=True,mode='hardware'))
    jid=rig.create()['id']
    z=rig.s.zone('supplier','acquire',dict(job_id=jid))
    rig.s.supply_cycle('supplier',dict(cycle_id='physical-cycle',job_id=jid,
        session=rig.sessions['supplier'],zone_token=z['token']))
    rig.action(jid,'pause')
    rig.event('supplier','pick',jid,cycle_id='physical-cycle')
    rig.event('supplier','drop',jid,cycle_id='physical-cycle',zone_token=z['token'])
    assert rig.j(jid)['status']=='paused'
    assert rig.j(jid)['units'][0]['state']=='handoff'
    assert rig.s.snapshot()['stock']['counts']['red']==2


def test_late_real_pick_after_end_keeps_the_load_without_restarting(rig):
    rig.s.heartbeat('supplier',dict(session=rig.sessions['supplier'],seq=1,ready=True,mode='hardware'))
    jid=rig.create()['id']
    z=rig.s.zone('supplier','acquire',dict(job_id=jid))
    rig.s.supply_cycle('supplier',dict(cycle_id='physical-cycle',job_id=jid,
        session=rig.sessions['supplier'],zone_token=z['token']))
    rig.action(jid,'end')
    rig.event('supplier','pick',jid,cycle_id='physical-cycle')
    assert rig.j(jid)['status']=='ended'
    assert rig.j(jid)['units'][0]['state']=='supplier_carry'
    assert rig.s.snapshot()['stock']['counts']['red']==2


def test_block_left_by_an_ended_job_does_not_block_the_next(rig):
    # 12/22, 12/23: dropped, then the job was ended before the stacking AGV took the block
    old=rig.create()['id'];rig.supply(old,0)
    rig.action(old,'pause');rig.action(old,'delete',confirmed=True)
    rig.s.heartbeat('supplier',dict(session=rig.sessions['supplier'],seq=99,ready=True,mode='hardware'))
    rig.s.delete_ack(dict(job_id=old,session=rig.sessions['supplier'],empty_confirmed=True))
    rig.beat('supplier',seq=100)
    with rig.s.tx() as db:
        assert db.execute("SELECT COUNT(*) FROM units WHERE job_id=? AND state='handoff'",(old,)).fetchone()[0]==1
    new=rig.create()['id'];rig.event('supplier','pick',new,0)
    assert rig.zone('supplier',new)
