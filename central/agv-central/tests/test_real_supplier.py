import copy
import pytest
from fastapi.testclient import TestClient
from dispatch.app import create_app
from dispatch.client import APIError
from jetbot_supplier import SupplierBridge
from simulator import Simulator


class API:
    def __init__(self,c,role):self.c,self.role=c,role
    def call(self,path,body=None,method=None):
        r=self.c.request(method or ('GET' if body is None else 'POST'),'/api/v1'+path,json=body,
                         headers={'Authorization':'Bearer '+self.role})
        if r.status_code>=400:raise APIError(r.status_code,r.json())
        return r.json()
    def upload(self,path,data,params,content_type='image/jpeg'):
        r=self.c.post('/api/v1'+path,params=params,content=data,
                      headers={'Authorization':'Bearer '+self.role,'Content-Type':content_type})
        if r.status_code>=400:raise APIError(r.status_code,r.json())
        return r.json()


class Jet:
    def __init__(self):
        self.starts=0;self.lose_start_ack=False;self.permit=None
        self.s=dict(mode='hardware',initialized=True,busy=False,phase='idle',carrying=None,needs_robot_review=False,
            settings=dict(physical_heading='clockwise'),dispatch_capabilities=dict(durable_events=True,drop_gate=True),
            preparation=dict(border_registered=True,start_confirmed=True),mission=None,dispatch_events=[],
            stations=dict(yellow=dict(role='pickup',inventory=dict(red=0,blue=1,green=0),needs_check=False),
                          orange=dict(role='dropoff',inventory=dict(red=0,blue=0,green=0),needs_check=False)))
    def call(self,path,body=None):
        if path=='/state':return copy.deepcopy(self.s)
        if path=='/dispatch-start':
            self.starts+=1;self.s.update(busy=True,phase='searching',mission=copy.deepcopy(body))
            if self.lose_start_ack:self.lose_start_ack=False;raise OSError('lost start ACK')
        elif path=='/dispatch-ack':self.s['dispatch_events']=[e for e in self.s['dispatch_events'] if e['event_id'] not in body['event_ids']]
        elif path=='/dispatch-delete':self.s.update(mission=None,phase='idle')
        elif path=='/stop':self.s.update(busy=False,phase='stopped')
        elif path=='/dispatch-drop-permit':
            assert body['cycle_id']==self.s['mission']['external']['cycle_id'];self.permit=body['cycle_id']
        return copy.deepcopy(self.s)
    def arrive(self):
        # 12/08: at the drop station with the block, waiting for the handoff square
        self.s.update(busy=True,phase='waiting_handoff')
    def confirmed(self,kind):
        ext=self.s['mission']['external'];u=ext['units'][0]
        if kind=='drop' and self.s['dispatch_capabilities'].get('drop_gate'):
            assert self.permit==ext['cycle_id'], 'dropped without the handoff permit'
        self.s['dispatch_events'].append(dict(event_id='actual-'+kind+'-'+str(self.starts)+'-12345',kind=kind,cycle_id=ext['cycle_id'],
            job_id=ext['job_id'],slot=u['slot'],attempt=u['attempt']))
        if kind=='pick':
            self.s['stations']['yellow']['inventory']['blue']-=1;self.s['carrying']={'color':'blue'}
        else:self.s.update(busy=False,phase='completed',carrying=None)


def setup(tmp_path):
    now=[1000];app=create_app(tmp_path,tokens={x:x for x in ('operator','supplier','collector','viewer')},clock=lambda:now[0])
    client=TestClient(app);collector=Simulator(API(client,'collector'),'collector',tmp_path/'collector.json');collector.connect()
    jet=Jet();bridge=SupplierBridge(API(client,'supplier'),jet,tmp_path/'bridge.json','orange');bridge.connect();bridge.tick()
    s=app.state.store
    j=s.create_job(dict(destination='orange',layout=[['blue',None,None],[None]*3,[None]*3]),'real-bridge-test-key')
    assert jet.starts==0
    return now,s,collector,jet,bridge


def test_real_bridge_reports_only_actual_results_and_delays_handoff(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path)
    bridge.tick();assert jet.starts==1
    assert s.snapshot()['stock']['counts']['blue']==1
    jet.confirmed('pick');bridge.tick()
    assert s.snapshot()['stock']['counts']['blue']==0
    assert s.snapshot()['jobs'][0]['units'][0]['state']=='supplier_carry'
    assert s.snapshot()['zone']['owner'] is None      # 12/08: no grant while fetching
    jet.arrive();bridge.tick();assert jet.permit
    assert s.snapshot()['zone']['owner']=='supplier'
    jet.confirmed('drop')
    with pytest.raises(APIError) as ex:bridge.tick()
    assert ex.value.body['error']=='handoff_delay'
    assert not s.commands('collector')['candidates']
    now[0]+=3;bridge.tick();collector.tick();collector.tick()
    snap=s.snapshot();assert snap['jobs'][0]['status']=='completed'
    assert snap['jobs'][0]['supplied']==1 and snap['jobs'][0]['placed']==1
    assert snap['zone']['owner'] is None and jet.starts==1
    assert snap['jobs'][0]['deleted']==1
    bridge.tick()
    assert s.snapshot()['jobs'][0]['deleted']==2
    assert jet.s['mission'] is None
    assert s.snapshot()['stock']['counts']['blue']==0


def test_start_ack_loss_does_not_repeat_source_start(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);jet.lose_start_ack=True
    with pytest.raises(OSError):bridge.tick()
    bridge.tick();assert jet.starts==1


def test_central_disconnect_stops_only_owned_real_cycle(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);bridge.tick()
    class Offline:
        def call(self,*args):raise OSError('network lost')
    bridge.central=Offline()
    with pytest.raises(OSError):bridge.tick()
    assert not jet.s['busy'] and jet.s['phase']=='stopped'


def test_transient_grip_uncertainty_does_not_interrupt_local_retry(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);bridge.tick()
    jet.s.update(phase='picking',needs_robot_review=True)
    bridge.tick();bridge.tick()
    assert jet.s['busy']
    assert s.snapshot()['jobs'][0]['status']=='running'
    assert next(r for r in s.snapshot()['robots'] if r['role']=='supplier')['ready']
    jet.s.update(needs_robot_review=False)
    bridge.tick()
    assert jet.s['busy'] and s.snapshot()['jobs'][0]['status']=='running'


def test_stable_grip_uncertainty_after_worker_stops_still_blocks(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);bridge.tick()
    jet.s.update(phase='error',needs_robot_review=True,busy=False)
    bridge.tick()
    assert s.snapshot()['jobs'][0]['status']=='paused'
    assert not next(r for r in s.snapshot()['robots'] if r['role']=='supplier')['ready']


def test_delete_stops_both_and_clears_cycle_without_restock(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);bridge.tick()
    j=s.snapshot()['jobs'][0]
    s.operator(j['id'],'delete',dict(version=j['version']))
    bridge.tick();assert not jet.s['busy']
    bridge.tick()
    assert jet.s['mission'] is None and bridge.state['cycle'] is None
    snap=s.snapshot()
    assert snap['jobs'][0]['deleted']==2
    assert snap['zone']['owner'] is None
    assert snap['stock']['counts']['blue']==1
    assert not s.commands('collector')['job']
    bridge.tick();assert jet.starts==1


def test_hardware_inventory_sync_while_paused(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);bridge.tick()
    j=s.snapshot()['jobs'][0];s.operator(j['id'],'pause',dict(version=j['version']))
    bridge.tick()
    jet.s['stations']['yellow']['inventory']['red']=3
    bridge.tick()
    assert s.snapshot()['stock']['counts']['red']==3


def test_delete_retains_confirmed_carrying(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);bridge.tick()
    jet.confirmed('pick');bridge.tick()
    j=s.snapshot()['jobs'][0];s.operator(j['id'],'delete',dict(version=j['version']))
    bridge.tick();bridge.tick()
    snap=s.snapshot()
    assert snap['jobs'][0]['units'][0]['state']=='supplier_carry'
    assert snap['stock']['counts']['blue']==0
    assert jet.s['carrying'] is not None


def test_ended_while_carrying_is_cleaned_after_load_resolved(tmp_path):
    # 12/10 (12/09 시뮬레이터): 블록을 든 채 작업 종료 -> 그때는 운반 기록이 남지만,
    # 젯봇에서 '물건 내려놓음 · 운반 상태 정리' 하면 다시 확인해서 정리 -> 다음 작업이 안 막힘
    now,s,collector,jet,bridge=setup(tmp_path);bridge.tick()
    jet.confirmed('pick');bridge.tick()
    j=s.snapshot()['jobs'][0];s.operator(j['id'],'end',dict(version=j['version']))
    bridge.tick();bridge.tick()
    snap=s.snapshot()
    assert snap['jobs'][0]['deleted']==2 and snap['jobs'][0]['units'][0]['state']=='supplier_carry'
    assert any(b['code']=='carrying' and '운반 상태 정리' in b['fix'] for b in snap['start_blockers'])
    jet.s.update(carrying=None)          # 운반 상태 정리
    bridge.tick()
    snap=s.snapshot()
    assert snap['jobs'][0]['units'][0]['state']=='cancelled'
    assert not any(b['code']=='carrying' for b in snap['start_blockers'])
    assert not bridge.state.get('carry_left')


def test_deleted_old_reviewed_grant_and_resolved_load_do_not_block_new_job(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path)
    jet.s['dispatch_capabilities']['drop_gate']=False   # older JetBot: grant held from the cycle start
    bridge.tick()
    jet.confirmed('pick');bridge.tick()
    j=s.snapshot()['jobs'][0];s.operator(j['id'],'delete',dict(version=j['version']))
    # Operator has already resolved the load on the real supplier UI.
    jet.s.update(busy=False,phase='idle',carrying=None,needs_robot_review=False)
    with s.tx() as db:db.execute('UPDATE zone SET review=1')
    bridge.tick()
    snap=s.snapshot()
    assert snap['jobs'][0]['deleted']==2
    assert not any(u['state']=='supplier_carry' for u in snap['jobs'][0]['units'])
    assert snap['zone']['owner'] is None and not snap['zone']['review']
    assert snap['stock']['counts']['blue']==0
    jet.s['stations']['yellow']['inventory']['red']=1;bridge.tick()
    j=s.create_job(dict(destination='orange',layout=[['red',None,None],[None]*3,[None]*3]),'after-deleted-old-grant')
    bridge.tick();assert jet.starts==2


def test_manual_zone_recovery_endpoint_removed(tmp_path):
    app=create_app(tmp_path,tokens={x:x for x in ('operator','supplier','collector')})
    c=TestClient(app)
    assert c.post('/api/v1/zone/recover',json={'physically_empty':True,'note':'test'},headers={'Authorization':'Bearer operator'}).status_code==404


# ---- 12/01: integration findings (11/27 report) ----

def tick(bridge):
    try:bridge.tick()
    except APIError as error:
        assert error.body.get('error')=='handoff_delay', error.body


def stale_collector(now,s,bridge):
    """Collector stops reporting for >15 s while the supplier bridge keeps beating."""
    for _ in range(4):
        now[0]+=5;tick(bridge)


def test_peer_stale_lets_current_pick_finish_then_waits(tmp_path):
    # Report #3: collector link lost while the JetBot is closing the gripper.
    now,s,collector,jet,bridge=setup(tmp_path);tick(bridge)
    jet.s.update(phase='picking')
    stale_collector(now,s,bridge)
    job=s.snapshot()['jobs'][0]
    assert job['status']=='paused' and '수거·적재 AGV' in job['reason']
    assert jet.s['busy'], 'JetBot must not be stopped mid-grasp'
    jet.confirmed('pick');tick(bridge);now[0]+=1
    jet.arrive();tick(bridge)
    assert jet.s['busy'] and not jet.permit    # 12/08: holds the block at the drop station while paused
    collector.tick()                          # collector back
    j=s.snapshot()['jobs'][0]
    s.operator(j['id'],'resume',dict(version=j['version']))
    tick(bridge);assert jet.permit
    jet.confirmed('drop');tick(bridge);now[0]+=3;tick(bridge)
    snap=s.snapshot()
    assert snap['jobs'][0]['units'][0]['state']=='handoff'
    assert snap['zone']['owner'] is None and not snap['zone']['review']
    collector.tick();collector.tick()
    assert s.snapshot()['jobs'][0]['status']=='completed'


def test_operator_pause_still_stops_at_once(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);tick(bridge)
    j=s.snapshot()['jobs'][0];s.operator(j['id'],'pause',dict(version=j['version']))
    tick(bridge)
    assert not jet.s['busy'] and jet.s['phase']=='stopped'


def test_next_block_fetched_at_once_and_waits_at_full_square(tmp_path):
    # Report #1 (12/01) + 12/08: never two blocks in the square, but the supplier does not idle
    # after a drop. It fetches the next block (even the next layer) and waits only at the square.
    now,s,collector,jet,bridge=setup(tmp_path)
    old=s.snapshot()['jobs'][0]
    s.operator(old['id'],'end',dict(version=old['version']));tick(bridge);tick(bridge)
    jet.s['stations']['yellow']['inventory']['blue']=2;tick(bridge)
    j=s.create_job(dict(destination='orange',layout=[['blue',None,None],['blue',None,None],[None]*3]),'two-blocks-key-1')
    tick(bridge);jet.confirmed('pick');tick(bridge);jet.arrive();tick(bridge);jet.confirmed('drop');tick(bridge)
    now[0]+=3;tick(bridge);tick(bridge)          # (3 s is only the simulated collector's handoff timer)
    assert jet.starts==2, 'next block (layer 2) is fetched right after the drop'
    assert jet.s['mission']['external']['units'][0]['slot']==3
    jet.permit=None;jet.s['carrying']=None;jet.confirmed('pick');tick(bridge)
    jet.arrive()
    for _ in range(3):tick(bridge)
    assert not jet.permit, 'block 1 still in the square: wait with block 2 in hand'
    now[0]+=3;collector.tick()                  # collector takes block 1 out of the square
    snap=s.snapshot();assert snap['zone']['owner'] is None
    tick(bridge);assert jet.permit
    jet.confirmed('drop');tick(bridge);now[0]+=3;tick(bridge)
    for _ in range(3):collector.tick()          # stack 1, collect 2, stack 2
    done=next(x for x in s.snapshot()['jobs'] if x['id']==j['id'])
    assert done['status']=='completed' and done['placed']==2


def test_drop_saved_while_bridge_down_is_accepted_after_restart(tmp_path):
    # Report #2: drop finished while the bridge was off; central paused; later report was rejected.
    now,s,collector,jet,bridge=setup(tmp_path);tick(bridge)
    jet.confirmed('pick');tick(bridge);jet.arrive();tick(bridge)
    jet.confirmed('drop')                       # stored on the JetBot, bridge is down now
    for _ in range(4):
        now[0]+=5;collector.tick()
    assert s.snapshot()['jobs'][0]['status']=='paused'
    bridge2=SupplierBridge(bridge.central,jet,tmp_path/'bridge.json','orange');bridge2.connect()
    tick(bridge2);now[0]+=3;tick(bridge2)
    snap=s.snapshot()
    assert snap['jobs'][0]['units'][0]['state']=='handoff'
    assert snap['zone']['owner'] is None and not snap['zone']['review']
    j=snap['jobs'][0]
    s.operator(j['id'],'resume',dict(version=j['version']))
    collector.tick();collector.tick()
    assert s.snapshot()['jobs'][0]['status']=='completed'


def test_lap_failure_reason_reaches_central(tmp_path):
    # Report #4: central said "장비 연결·준비 해제" instead of the JetBot's reason.
    now,s,collector,jet,bridge=setup(tmp_path);tick(bridge)
    jet.s.update(busy=False,phase='error',alert='한 바퀴 동안 blue 수거 실패',
                 preparation=dict(border_registered=True,start_confirmed=False))
    tick(bridge)
    j=s.snapshot()['jobs'][0]
    assert j['status']=='paused' and '한 바퀴 동안 blue 수거 실패' in j['reason']


def test_end_cleans_up_and_next_job_starts(tmp_path):
    # Report #5 / 12/01 user: records of a stopped job kept blocking the next request.
    now,s,collector,jet,bridge=setup(tmp_path);tick(bridge)
    jet.confirmed('pick');tick(bridge)
    jet.s.update(busy=False,phase='error',alert='주행선 놓침')
    tick(bridge)
    j=s.snapshot()['jobs'][0];assert j['status']=='paused'
    s.operator(j['id'],'end',dict(version=j['version']))
    # The load is put down by hand and cleared on the JetBot UI.
    jet.s.update(phase='idle',carrying=None,alert=None,preparation=dict(border_registered=True,start_confirmed=True))
    jet.s['stations']['yellow']['inventory']['red']=1
    tick(bridge);tick(bridge)
    snap=s.snapshot()
    assert not [x for x in snap['jobs'] if not x['deleted']], 'ended job leaves the list'
    assert snap['start_blockers']==[]
    n=s.create_job(dict(destination='orange',layout=[['red',None,None],[None]*3,[None]*3]),'after-end-key-1')
    tick(bridge);assert jet.starts==2


def test_zone_released_by_exit_for_real_collector(tmp_path):
    # 12/07: 실물 쌓기(mode hardware)면 3초 모의 인계 대신 일반 퇴장으로 인계 칸을 비운다
    now,s,collector,jet,bridge=setup(tmp_path)
    collector.state['seq']+=1
    collector.api.call('/robots/me/status',dict(session=collector.state['session'],seq=collector.state['seq'],
                       ready=True,mode='hardware',reason='실물 쌓기 앱'),'PUT')
    bridge.tick();jet.confirmed('pick');bridge.tick();jet.arrive();bridge.tick();jet.confirmed('drop')
    bridge.tick()                      # 팔 복귀(completed) 확인 즉시 퇴장
    assert s.snapshot()['zone']['owner'] is None
    assert s.snapshot()['jobs'][0]['units'][0]['state']=='handoff'


def test_end_right_after_start_releases_grant_with_real_collector(tmp_path):
    # 12/08: 시작 직후 운영자 정지 -> 종료. 공급 AGV 가 예약만 하고 안 들어간 인계 칸은
    # 쌓기 쪽이 실물(mode hardware)이어도 풀려야 다음 작업을 시작할 수 있다.
    now,s,collector,jet,bridge=setup(tmp_path)
    jet.s['dispatch_capabilities']['drop_gate']=False   # 12/08: older JetBot -> grant taken at cycle start
    collector.state['seq']+=1
    collector.api.call('/robots/me/status',dict(session=collector.state['session'],seq=collector.state['seq'],
                       ready=True,mode='hardware',reason='실물 쌓기 앱'),'PUT')
    bridge.tick()
    assert s.snapshot()['zone']['owner']=='supplier' and s.snapshot()['zone']['state']=='granted'
    j=s.snapshot()['jobs'][0];s.operator(j['id'],'pause',dict(version=j['version']))
    tick(bridge)
    j=s.snapshot()['jobs'][0];s.operator(j['id'],'end',dict(version=j['version']))
    jet.s.update(busy=False,phase='idle',carrying=None,needs_robot_review=False)
    tick(bridge)
    snap=s.snapshot()
    assert snap['zone']['owner'] is None
    assert not any('인계 구역' in b['text'] for b in snap['start_blockers'])


# ---- 12/08 ----

def test_jetbot_continue_resumes_central(tmp_path):
    # 12/08 log: lap failure -> stock refilled -> '멈춘 작업 이어서 시작' on the JetBot.
    # Central stayed paused for 3.5 min until a separate [재개].
    now,s,collector,jet,bridge=setup(tmp_path);tick(bridge)
    jet.s.update(busy=False,phase='error',alert='한 바퀴 동안 blue 수거 실패',
                 preparation=dict(border_registered=True,start_confirmed=False))
    tick(bridge);tick(bridge)
    assert s.snapshot()['jobs'][0]['status']=='paused'
    jet.s.update(busy=True,phase='searching',alert=None)       # continued on the JetBot screen
    tick(bridge)
    j=s.snapshot()['jobs'][0]
    assert j['status']=='running' and j['reason']==''
    jet.confirmed('pick');tick(bridge);jet.arrive();tick(bridge);assert jet.permit


def test_operator_pause_is_not_resumed_from_jetbot(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);tick(bridge)
    j=s.snapshot()['jobs'][0];s.operator(j['id'],'pause',dict(version=j['version']))
    tick(bridge);tick(bridge)
    jet.s.update(busy=True,phase='searching')                 # someone continues on the JetBot
    tick(bridge)
    assert s.snapshot()['jobs'][0]['status']=='paused'
    assert not jet.s['busy'], 'operator stop wins'


def test_robot_resume_only_for_own_failure(tmp_path):
    from dispatch.domain import Conflict
    now,s,collector,jet,bridge=setup(tmp_path);tick(bridge)
    j=s.snapshot()['jobs'][0]
    s.robot_fault('collector',dict(job_id=j['id'],reason='쌓기 실패'))
    with pytest.raises(Conflict) as ex:s.robot_resume('supplier',dict(job_id=j['id']))
    assert ex.value.code=='not_own_pause'
    assert s.robot_resume('collector',dict(job_id=j['id']))['status']=='running'


def test_position_for_lcd_map(tmp_path):
    # 12/08: station/phase/heading pass through for the LCD map only, stamped in server time
    now,s,collector,jet,bridge=setup(tmp_path)
    jet.s.update(current_station='yellow',phase='searching');bridge.tick()
    sup=next(r for r in s.snapshot()['robots'] if r['id']=='supplier')
    assert (sup['station'],sup['phase'],sup['heading'])==('yellow','searching','clockwise')
    assert sup['station_since']<=now[0] and now[0]-sup['station_since']<5
    col=next(r for r in s.snapshot()['robots'] if r['id']=='collector')
    assert 'station' not in col
    # 12/09: per-station stock as on the JetBot screen
    assert sup['stations']['yellow']=={'role':'pickup','needs_check':False,'inventory':{'red':0,'blue':1,'green':0}}
    assert sup['stations']['orange']['role']=='dropoff'


def test_bad_position_is_dropped_not_rejected(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path)
    st=bridge.state
    s.heartbeat('supplier',dict(session=st['session'],seq=st['seq']+5,ready=True,mode='hardware',reason='',
                                position=dict(station='<script>',phase=3,heading='up',station_age=-4)))
    sup=next(r for r in s.snapshot()['robots'] if r['id']=='supplier')
    assert sup['station'] is None and sup['phase'] is None and sup['heading'] is None
    s.heartbeat('supplier',dict(session=st['session'],seq=st['seq']+7,ready=True,mode='hardware',reason='',
                                position=dict(stations={'<x>':{}, 'red':dict(role='pickup',needs_check='yes',
                                              inventory=dict(red=-1,blue=True,green=2)), 'blue':'x'})))
    assert next(r for r in s.snapshot()['robots'] if r['id']=='supplier')['stations']=={
        'red':{'role':'pickup','needs_check':False,'inventory':{'red':0,'blue':0,'green':2}}}
    s.heartbeat('supplier',dict(session=st['session'],seq=st['seq']+8,ready=True,mode='hardware',reason='',position='x'))
    assert next(r for r in s.snapshot()['robots'] if r['id']=='supplier')['station'] is None


# ---------- 12/11: operation records ----------
import sqlite3


def rows(tmp_path, sql, args=()):
    db = sqlite3.connect(str(tmp_path/'central.sqlite3')); db.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in db.execute(sql, args)]
    finally:
        db.close()


def test_records_forwarded_once_and_acked(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path)
    acked=[]
    original=jet.call
    def call(path,body=None):
        if path=='/record-ack':
            acked.extend(body['event_ids']);jet.s['record_events']=[r for r in jet.s['record_events'] if r['event_id'] not in body['event_ids']]
            return {}
        return original(path,body)
    jet.call=call
    jid=s.snapshot()['job']['id']
    jet.s['record_events']=[
        dict(event_id='run-start-0001',kind='run_started',run_id='run-0000001',job_id=jid,ts=1001.0,data=dict(resumed=False)),
        dict(event_id='pick-try-0001',kind='pick_attempt',run_id='run-0000001',job_id=jid,ts=1002.0,
             data=dict(station='yellow',wanted=['blue'],color=None,result='missed',reason_code='out_of_reach',detail='팔이 안 닿음',duration_s=4.2)),
        dict(event_id='pick-try-0002',kind='pick_attempt',run_id='run-0000001',job_id=jid,ts=1003.0,
             data=dict(station='yellow',wanted=['blue'],color='blue',result='picked',reason_code='picked',duration_s=3.1)),
        dict(event_id='lap-fail-0001',kind='lap_fail',run_id='run-0000001',job_id=jid,ts=1004.0,data=dict(station='yellow',wanted=['blue'])),
        dict(event_id='run-end-00001',kind='run_ended',run_id='run-0000001',job_id=jid,ts=1005.0,
             data=dict(end_reason='error',drive_dirs=['1211_090000','1211_090200'])),
        dict(event_id='bad-kind-0001',kind='teleport',run_id=None,job_id=None,ts=1006.0,data={})]
    bridge.tick()
    assert jet.s['record_events']==[] and len(acked)==6          # malformed one is dropped, not retried forever
    picks=rows(tmp_path,'SELECT * FROM pick_attempts ORDER BY ts')
    assert [(p['result'],p['reason_code']) for p in picks]==[('missed','out_of_reach'),('picked','picked')]
    assert picks[0]['wanted']=='blue' and picks[0]['duration_s']==4.2 and picks[0]['job_id']==jid
    run=rows(tmp_path,'SELECT * FROM runs')[0]
    assert run['started']==1001.0 and run['ended']==1005.0 and run['end_reason']=='error'
    assert run['drive_dirs']=='["1211_090000", "1211_090200"]'
    assert rows(tmp_path,"SELECT COUNT(*) n FROM events WHERE kind='lap_fail'")[0]['n']==1
    # same event again (lost ACK) is accepted as a duplicate and stored once
    assert s.record('supplier',dict(event_id='pick-try-0001',kind='pick_attempt',run_id='run-0000001',job_id=jid,ts=1002.0,
        data=dict(station='yellow',wanted=['blue'],color=None,result='missed',reason_code='out_of_reach',detail='팔이 안 닿음',duration_s=4.2)))['duplicate']
    assert len(rows(tmp_path,'SELECT * FROM pick_attempts'))==2
    # records never touch the job or stock
    assert s.snapshot()['stock']['counts']['blue']==1 and s.snapshot()['job']['status']=='running'


def test_records_wait_while_central_rejects_auth(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path)
    jet.s['record_events']=[dict(event_id='run-start-0002',kind='run_started',run_id='run-0000002',job_id=None,ts=1.0,data={})]
    real=bridge.central.call
    def deny(path,body=None,method=None):
        if path=='/robots/me/records':raise APIError(503,{'message':'busy'})
        return real(path,body,method)
    bridge.central.call=deny
    bridge.tick()
    assert len(jet.s['record_events'])==1                       # kept for the next tick
    assert s.snapshot()['job']['status']=='running'              # dispatch unaffected


def test_pause_resume_and_job_times_are_recorded(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path)
    j=s.snapshot()['job'];jid=j['id']
    assert rows(tmp_path,'SELECT started FROM jobs')[0]['started']==1000
    now[0]=1004;j=s.operator(jid,'pause',dict(version=j['version']))
    now[0]=1010;j=s.operator(jid,'resume',dict(version=j['version']))
    now[0]=1012;s.robot_fault('supplier',dict(job_id=jid,reason='현재 단계의 물건을 한 바퀴 동안 수거하지 못해 작업을 정지했습니다.'))
    now[0]=1014;j=s.snapshot()['job'];s.operator(jid,'end',dict(version=j['version']))
    p=rows(tmp_path,'SELECT * FROM pauses ORDER BY id')
    assert [(x['reason_code'],x['robot'],x['started'],x['ended'],x['resumed_by']) for x in p]==[
        ('user_stop','operator',1004,1010,'operator'),('lap_fail','supplier',1012,1014,'job_ended')]
    assert rows(tmp_path,'SELECT finished FROM jobs')[0]['finished']==1014


def test_link_loss_and_position_changes_are_recorded(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path)
    jet.s['current_station']='yellow';bridge.tick()
    jet.s['current_station']='yellow';bridge.tick()              # same station: no new row
    jet.s['current_station']='orange';bridge.tick()
    assert [r['station'] for r in rows(tmp_path,"SELECT station FROM positions WHERE robot='supplier' ORDER BY id")]==['yellow','orange']
    now[0]+=40;s.snapshot()                                      # 40 s silent -> paused as link lost
    bridge.tick()
    link=rows(tmp_path,"SELECT * FROM links WHERE robot='supplier'")
    assert len(link)==1 and link[0]['back']-link[0]['lost']==40
    assert rows(tmp_path,'SELECT reason_code FROM pauses')[0]['reason_code']=='link_lost'


def test_pause_cause_codes():
    from dispatch.domain import pause_cause
    assert pause_cause('운영자 정지')==('operator','user_stop')
    assert pause_cause('공급 AGV, 수거·적재 AGV 연결 끊김(15초 이상 보고 없음) · 연결되면 재개')[1]=='link_lost'
    assert pause_cause('공급 AGV 준비 해제 · 젯봇: 현재 단계의 물건을 한 바퀴 동안 수거하지 못해')==('supplier','lap_fail')
    assert pause_cause('공급 AGV · 물건은 잡았지만 주행선 복귀 또는 운반 준비에 실패했습니다.')==('supplier','carrying')
    assert pause_cause('서버 재시작 · 상태 재확인 필요')==(None,'server_restart')
    assert pause_cause('공급 AGV · 집게 서보 응답 없음')==('supplier','robot_error')


# ---------- 12/11: failure photos ----------
import hashlib

JPEG=b'\xff\xd8\xff\xe0'+b'photo'*50


def photo_rig(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path)
    jid=s.snapshot()['job']['id']
    files={1:JPEG,2:JPEG+b'2',3:b'\x89PNG'+b'x'*20}
    acked=[]
    original=jet.call
    def call(path,body=None):
        if path=='/record-ack':
            jet.s['record_events']=[r for r in jet.s['record_events'] if r['event_id'] not in body['event_ids']];return {}
        if path=='/photo-ack':
            acked.extend(body['ids']);jet.s['photo_events']=[p for p in jet.s['photo_events'] if p['id'] not in body['ids']];return {}
        return original(path,body)
    def fetch(path):
        pid=int(path.split('=')[1])
        if pid not in files:raise APIError(404,{'message':'사진이 없습니다'})
        return files[pid]
    jet.call=call;jet.fetch=fetch
    jet.s['record_events']=[dict(event_id='pick-fail-0001',kind='pick_attempt',run_id='run-0000001',job_id=jid,ts=1002.0,
        data=dict(station='yellow',wanted=['blue'],result='not_found',reason_code='not_found'))]
    jet.s['photo_events']=[dict(id=i,event_id='pick-fail-0001',name='%d.%s'%(i,'png' if i==3 else 'jpg'),size=len(b),
                                sha256=hashlib.sha256(b).hexdigest()) for i,b in files.items()]
    return now,s,jet,bridge,acked,files,jid


def test_failure_photos_follow_their_record_and_are_acked(tmp_path):
    now,s,jet,bridge,acked,files,jid=photo_rig(tmp_path)
    bridge.tick()
    assert acked==[1,2,3] and jet.s['photo_events']==[]
    stored=rows(tmp_path,'SELECT * FROM photos ORDER BY name')
    assert [(p['name'],p['kind'],p['job_id'],p['size']) for p in stored]==[
        ('1.jpg','pick_attempt',jid,len(files[1])),('2.jpg','pick_attempt',jid,len(files[2])),('3.png','pick_attempt',jid,len(files[3]))]
    assert (tmp_path/'photos'/stored[0]['file']).read_bytes()==files[1]
    # a lost ACK sends the same photo again: kept once
    assert s.store_photo('supplier','pick-fail-0001','1.jpg',hashlib.sha256(files[1]).hexdigest(),files[1])['duplicate']
    assert len(rows(tmp_path,'SELECT * FROM photos'))==3
    assert s.snapshot()['stock']['counts']['blue']==1 and s.snapshot()['job']['status']=='running'


def test_photo_waits_for_its_record_and_for_central(tmp_path):
    now,s,jet,bridge,acked,files,jid=photo_rig(tmp_path)
    records=jet.s['record_events'];jet.s['record_events']=[]
    bridge.tick()
    assert acked==[] and len(jet.s['photo_events'])==3            # record not in yet: kept
    jet.s['record_events']=records
    real=bridge.central.upload
    def busy(*a,**k):raise APIError(503,{'message':'busy'})
    bridge.central.upload=busy;bridge.tick()
    assert acked==[] and len(jet.s['photo_events'])==3            # central busy: kept
    bridge.central.upload=real;bridge.tick()
    assert acked==[1,2,3]


def test_damaged_or_missing_photo(tmp_path):
    now,s,jet,bridge,acked,files,jid=photo_rig(tmp_path)
    files[1]=b'\xff\xd8\xff damaged on the way'
    del files[2]
    bridge.tick()
    assert acked==[]                                              # checksum mismatch: fetch again next tick
    files[1]=JPEG;bridge.tick()
    assert acked==[1,2,3]                                         # deleted on the robot: acked without a photo
    assert [p['name'] for p in rows(tmp_path,'SELECT name FROM photos ORDER BY name')]==['1.jpg','3.png']


def test_photo_upload_is_checked(tmp_path):
    now,s,jet,bridge,acked,files,jid=photo_rig(tmp_path)
    bridge.tick()
    api=bridge.central
    def up(name,data,sha=None,event='pick-fail-0001',role='supplier'):
        try:
            API(api.c,role).upload('/robots/me/photos',data,dict(event_id=event,name=name,sha256=sha or hashlib.sha256(data).hexdigest()))
            return 200
        except APIError as exc:return exc.status
    assert up('9.jpg',JPEG,sha='0'*64)==422                       # checksum
    assert up('9.jpg',b'<html>not a photo')==422                  # not a JPEG
    assert up('../x.jpg',JPEG)==422                                # file name
    assert up('9.jpg',JPEG,role='operator')==403
    assert up('1.jpg',JPEG+b'other')==409                          # same name, different content
    assert up('9.jpg',JPEG,event='run-start-none')==409            # no such record
    big=b'\xff\xd8\xff'+b'x'*(1_000_001)
    assert up('9.jpg',big)==413


def test_supplier_bridge_recovers_state_with_a_tail(tmp_path):
    # 12/23: two bridges wrote the state file at once
    path=tmp_path/'real-supplier.json'
    path.write_text('{"session": "a", "seq": 42881, "cycle": null, "carry_left": []}": []}')
    bridge=SupplierBridge(None,None,path,'orange')
    assert bridge.state==dict(session='a',seq=42881,cycle=None,carry_left=[])
    assert (tmp_path/'real-supplier.broken.json').exists()


def test_only_one_supplier_bridge(tmp_path):
    from dispatch.client import single_instance
    first=single_instance(tmp_path/'x.lock')
    with pytest.raises(SystemExit):
        single_instance(tmp_path/'x.lock')
    first.close()
    single_instance(tmp_path/'x.lock').close()
