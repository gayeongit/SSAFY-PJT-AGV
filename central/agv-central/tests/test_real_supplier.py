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


class Jet:
    def __init__(self):
        self.starts=0;self.lose_start_ack=False
        self.s=dict(mode='hardware',initialized=True,busy=False,phase='idle',carrying=None,needs_robot_review=False,
            settings=dict(physical_heading='clockwise'),dispatch_capabilities=dict(durable_events=True),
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
        return copy.deepcopy(self.s)
    def confirmed(self,kind):
        ext=self.s['mission']['external'];u=ext['units'][0]
        self.s['dispatch_events'].append(dict(event_id='actual-'+kind+'-12345',kind=kind,cycle_id=ext['cycle_id'],
            job_id=ext['job_id'],slot=u['slot'],attempt=u['attempt']))
        if kind=='pick':
            self.s['stations']['yellow']['inventory']['blue']=0;self.s['carrying']={'color':'blue'}
        else:self.s.update(busy=False,phase='completed',carrying=None)


def setup(tmp_path):
    now=[1000];app=create_app(tmp_path,tokens={x:x for x in ('operator','supplier','collector')},clock=lambda:now[0])
    client=TestClient(app);collector=Simulator(API(client,'collector'),'collector',tmp_path/'collector.json');collector.connect()
    jet=Jet();bridge=SupplierBridge(API(client,'supplier'),jet,tmp_path/'bridge.json','orange');bridge.connect();bridge.tick()
    s=app.state.store
    j=s.create_job(dict(destination='orange',layout=[['blue',None,None],[None]*3,[None]*3]),'real-bridge-test-key')
    assert jet.starts==0
    s.operator(j['id'],'start',dict(version=j['version']))
    return now,s,collector,jet,bridge


def test_real_bridge_reports_only_actual_results_and_delays_handoff(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path)
    bridge.tick();assert jet.starts==1
    assert s.snapshot()['stock']['counts']['blue']==1
    jet.confirmed('pick');bridge.tick()
    assert s.snapshot()['stock']['counts']['blue']==0
    assert s.snapshot()['jobs'][0]['units'][0]['state']=='supplier_carry'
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


def test_deleted_old_reviewed_grant_and_resolved_load_do_not_block_new_job(tmp_path):
    now,s,collector,jet,bridge=setup(tmp_path);bridge.tick()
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
    s.operator(j['id'],'start',dict(version=j['version']))
    bridge.tick();assert jet.starts==2


def test_manual_zone_recovery_endpoint_removed(tmp_path):
    app=create_app(tmp_path,tokens={x:x for x in ('operator','supplier','collector')})
    c=TestClient(app)
    assert c.post('/api/v1/zone/recover',json={'physically_empty':True,'note':'test'},headers={'Authorization':'Bearer operator'}).status_code==404
