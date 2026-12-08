from fastapi.testclient import TestClient
from dispatch.app import create_app
from dispatch.client import APIError
from simulator import Simulator


class LocalAPI:
    def __init__(self, client, role):
        self.client, self.role = client, role

    def call(self, path, body=None, method=None):
        res = self.client.request(method or ('GET' if body is None else 'POST'), '/api/v1'+path,
                                  json=body, headers={'Authorization':'Bearer '+self.role})
        if res.status_code >= 400:
            raise APIError(res.status_code,res.json())
        return res.json()


def test_simulators_use_http_contract_and_finish(tmp_path):
    now=[1000]
    app=create_app(tmp_path,tokens={x:x for x in ('operator','supplier','collector')},clock=lambda:now[0])
    with TestClient(app) as client:
        sims={r:Simulator(LocalAPI(client,r),r,tmp_path/(r+'.json')) for r in ('supplier','collector')}
        for s in sims.values():s.connect()
        supplier=sims['supplier'];supplier.api.call('/supplier/config',{'destination':'x'},'PUT')
        supplier.api.call('/supplier/stock',dict(session=supplier.state['session'],seq=0,needs_check=False,counts=dict(red=1,blue=1,green=1)),'PUT')
        s=app.state.store
        j=s.create_job(dict(layout=[['red','blue',None],['green',None,None],[None]*3],destination='x'),'http-test-key')
        for _ in range(20):
            for sim in sims.values():
                try:sim.tick()
                except APIError:pass      # 12/08: supplier holds the next block until the square is free
            now[0]+=1
        snap=s.snapshot()
        assert snap['jobs'][0]['status']=='completed'
        assert snap['jobs'][0]['placed']==3 and snap['jobs'][0]['supplied']==3
        assert snap['zone']['owner'] is None


def test_lost_event_ack_keeps_same_id(tmp_path):
    class API:
        def __init__(self):self.events=[]
        def call(self,path,body):
            self.events.append(body.copy())
            if len(self.events)==1:raise OSError('lost ACK after server committed')
            return {'ok':True,'duplicate':True}
    api=API();sim=Simulator(api,'collector',tmp_path/'sim.json')
    sim.state['session']='session'
    try:sim.report('stack',job_id='j',slot=0,attempt=1)
    except OSError:pass
    restarted=Simulator(api,'collector',tmp_path/'sim.json');restarted.flush()
    assert api.events[0]==api.events[1]
    assert restarted.state['pending'] is None
