"""Loopback HTTP tests with a pipe in place of the motor process."""
import json
import os
import re
import secrets
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app import make_handler, DashboardServer
from cube_transfer_jobs import CubeTransferJobs


class FakeMotion:
    def __init__(self,argv,**kw):
        self.call=argv[3:6]
        self.argv=argv
        assert 'CUBE_CONTROL_TOKEN' not in kw['env']
        r,w=os.pipe()
        self.stdout=os.fdopen(r)
        self.stream=os.fdopen(w,'w')
        self.send_signal=Mock()

    def progress(self,name,**kw):
        self.stream.write(json.dumps(dict(progress=dict(event=name,**kw)))+'\n')
        self.stream.flush()

    def finish(self,status,**kw):
        if not self.stream.closed:
            self.stream.write(json.dumps(dict(result=dict(status=status,**kw)))+'\n')
            self.stream.close()

    def wait(self):
        return 0


class CollectorTests(unittest.TestCase):
    api='/api/place-cube'
    mode='/api/local/listen'
    local='/api/local/place-cube'
    ack='/api/local/confirm-exit'
    cube=dict(color='blue',zone=2,layer=3)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        release=self.root/'loading-mission-current'
        release.mkdir()
        (release/'cube_transfer.py').touch()
        self.calls=[]
        def launch(*args,**kw):
            child=FakeMotion(*args,**kw)
            self.calls.append(child)
            return child
        self.jobs=CubeTransferJobs(self.root,launch)
        self.worker=Mock()
        self.worker.snapshot.return_value=dict(camera=dict(ok=True))
        self.drive=Mock()
        self.drive.get_status.return_value=dict(stop_confirmed=True,running=False,armed=False)
        grip,grasp,look=Mock(),Mock(),Mock()
        grasp.lock=threading.Lock()
        grasp.state=dict(busy=False,phase='IDLE')
        grip.get_status.return_value=dict(connected=False,busy=False)
        look.status.return_value=dict(busy=False)
        self.key=secrets.token_urlsafe()
        self.ui=secrets.token_urlsafe()
        index=Path(__file__).with_name('index.html').read_bytes().replace(b'__CONTROL_TOKEN__',self.ui.encode())
        handler=make_handler(self.worker,index,grip,self.ui,grasp,self.drive,look,
                             cube_jobs=self.jobs,bridge_token=self.key,screen_token_ips={'192.0.2.92'})
        self.server=DashboardServer(('127.0.0.1',0),handler)
        self.address='http://127.0.0.1:%s'%self.server.server_port
        self.thread=threading.Thread(target=self.server.serve_forever,args=(.01,))
        self.thread.start()

    def tearDown(self):
        for child in self.calls:
            child.finish('cancelled')
        if self.jobs.thread:
            self.jobs.thread.join(2)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def request(self,path,body=None,key=None):
        data=None if body is None else json.dumps(body).encode()
        headers={'X-Cube-Control':key} if key else {}
        try:
            with urlopen(Request(self.address+path,data,headers),timeout=3) as f:
                return f.status,json.load(f)
        except HTTPError as e:
            with e:
                return e.code,json.load(e)

    def enable(self):
        self.assertEqual(self.request(self.mode,dict(listen=True),self.ui)[0],200)

    def get(self):
        return self.request(self.api+'/status')[1]

    def start(self):
        code,receipt=self.request(self.api,self.cube,self.key)
        self.assertEqual(code,202)
        self.assertEqual(receipt['status'],'running')
        return receipt['job_id']

    def test_resume_keeps_job_and_rejects_duplicates(self):
        job='abc123abc123'
        self.jobs.bridge.begin(job,self.cube)
        self.jobs.bridge.review('stopped','상승 정체')
        self.jobs.state=dict(self.jobs.bridge.state,external=True)
        path='/api/local/resume-lift'
        self.assertEqual(self.request(path,dict(job_id='000000000000'),self.ui)[0],409)
        self.assertEqual(self.request(path,dict(job_id=job),self.ui)[0],202)
        self.assertEqual(self.get()['job_id'],job)
        self.assertEqual(self.calls[0].argv[6:8],['--resume-warehouse-job',job])
        self.assertNotIn(job,self.calls[0].argv[-1])
        self.assertEqual(self.request(path,dict(job_id=job),self.ui)[0],409)
        self.assertEqual(len(self.calls),1)

    def test_registered_screen_client_can_start_and_stop_only_while_listening(self):
        handler=self.server.RequestHandlerClass
        class Remote(handler):
            peer='192.0.2.92'
            def setup(self):
                super().setup()
                self.client_address=(self.peer,51001)
        self.server.RequestHandlerClass=Remote
        try:
            with urlopen(self.address+'/',timeout=3) as response:
                key=re.search(rb"'X-Cube-Control':'([a-zA-Z0-9_-]+)'",response.read())[1].decode()
            self.assertEqual(key,self.ui)
            self.assertEqual(self.request(self.api,self.cube,key)[0],403)
            self.assertEqual(self.request(self.mode,dict(listen=True),key)[0],403)
            self.assertEqual(self.request(self.local,self.cube,key)[0],403)
            self.jobs.set_listen(True)
            self.assertEqual(self.request(self.api,self.cube,'expired')[0],403)
            self.assertEqual(self.request(self.api,self.cube,None)[0],403)
            Remote.peer='192.0.2.93'
            self.assertEqual(self.request('/')[0],403)
            forged=Request(self.address+self.api,json.dumps(self.cube).encode(),
                           {'X-Cube-Control':key,'X-Forwarded-For':'192.0.2.92'})
            with self.assertRaises(HTTPError) as denied:
                urlopen(forged,timeout=3)
            self.assertEqual(denied.exception.code,403)
            denied.exception.close()
            Remote.peer='192.0.2.92'
            code,receipt=self.request(self.api,self.cube,key)
            self.assertEqual(code,202)
            body=dict(job_id=receipt['job_id'])
            self.assertEqual(self.request(self.api+'/stop',body,key)[0],202)
            self.assertEqual(len(self.calls),1)
        finally:
            self.server.RequestHandlerClass=handler

    def test_external_clients_from_other_hosts_and_ports(self):
        self.enable()
        handler=self.server.RequestHandlerClass
        peers=[('192.0.2.12',31234),('198.51.100.8',51110)]
        class Remote(handler):
            def setup(self):
                super().setup()
                self.client_address=peers[0]
        self.server.RequestHandlerClass=Remote
        try:
            for path,method in ((self.api,'POST'),(self.api+'/stop','POST'),(self.api+'/status','GET')):
                headers={'Origin':'http://192.0.2.12:5173','Access-Control-Request-Method':method,
                         'Access-Control-Request-Headers':'content-type,x-cube-control'}
                with urlopen(Request(self.address+path+'/',headers=headers,method='OPTIONS'),timeout=3) as r:
                    self.assertEqual(r.status,204)
                    self.assertEqual(r.headers['Access-Control-Allow-Origin'],'*')
                    self.assertEqual(r.headers['Access-Control-Allow-Methods'],method)
                    self.assertIn('x-cube-control',r.headers['Access-Control-Allow-Headers'].lower())
            self.assertFalse(self.calls)
            self.assertFalse(self.jobs.dashboard_status(True)['activity']['rows'])
            for path in (self.mode,self.local,'/api/drive/start'):
                with self.assertRaises(HTTPError) as failed:
                    urlopen(Request(self.address+path,headers=headers,method='OPTIONS'),timeout=3)
                self.assertIsNone(failed.exception.headers.get('Access-Control-Allow-Origin'))
                failed.exception.close()
            headers={'Origin':'http://192.0.2.12:5173','Content-Type':'application/json','X-Cube-Control':self.key}
            req=Request(self.address+self.api+'/?v=1',json.dumps(self.cube).encode(),headers)
            with urlopen(req,timeout=3) as r:
                self.assertEqual(r.status,202)
                self.assertEqual(r.headers['Access-Control-Allow-Origin'],'*')
                job=json.load(r)['job_id']
            peers.pop(0)
            with urlopen(Request(self.address+self.api+'/status/',headers={'Origin':'http://198.51.100.8:3000'}),timeout=3) as r:
                self.assertEqual(r.headers['Access-Control-Allow-Origin'],'*')
                self.assertEqual(json.load(r)['job_id'],job)
            self.assertEqual(self.request(self.api+'/stop/?v=1',dict(job_id=job),self.key)[0],202)
            self.assertEqual(len(self.calls),1)
            self.assertEqual(self.jobs.dashboard_status(True)['activity']['counts']['accepted'],2)
        finally:
            self.server.RequestHandlerClass=handler

    def test_listen_activity_separates_queries_and_commands_and_hides_credentials(self):
        view=self.local+'/status?activity=1'
        self.enable()
        original=self.server.RequestHandlerClass
        class Remote(original):
            def setup(self):
                super().setup()
                self.client_address=('192.0.2.12',0)
        self.server.RequestHandlerClass=Remote
        try:
            self.assertEqual(self.request(view)[0],403)
            self.assertEqual(self.request(self.api,dict(secret='not-recorded'),'wrong')[0],403)
            self.assertEqual(self.request(self.api,dict(self.cube,layer=7),self.key)[0],422)
            job=self.start()
            self.assertEqual(self.request(self.api,self.cube,self.key)[0],409)
            for _ in range(35):
                self.assertNotIn('activity',self.get())
            self.assertEqual(self.request(self.api+'/stop',dict(job_id=job),self.key)[0],202)
            self.finish('cancelled',evidence={'handoff_exit_verified':True})
        finally:
            self.server.RequestHandlerClass=original
        history=self.request(view)[1]['activity']
        # finish() reads the final public status once more.
        self.assertEqual(history['counts'],dict(accepted=2,rejected=3,queries=36))
        self.assertEqual(len(history['rows']),6)
        self.assertEqual(next(r for r in history['rows'] if r['method']=='GET')['count'],36)
        item=next(r for r in history['rows'] if r.get('job_id')==job and r['path']==self.api)
        self.assertEqual((item['ip'],item['color'],item['zone'],item['layer'],item['status']),
                         ('192.0.2.12','blue',2,3,'cancelled'))
        for secret in (self.key,self.ui,'not-recorded','wrong'):
            self.assertNotIn(secret,json.dumps(history))
        self.assertNotIn('activity',self.request(self.local+'/status')[1])
        for _ in range(34):
            self.request(self.api,{},'bad')
        recent=self.request(view)[1]['activity']
        self.assertEqual(len(recent['rows']),31)
        self.assertEqual(recent['counts']['rejected'],37)

    def lift(self):
        child=self.calls[-1]
        child.progress('lift_verified',source='warehouse')
        child.progress('view_ready',location=dict(zone=2,layer=3))
        for _ in range(100):
            if self.get()['event']=='lift_verified':
                break
            time.sleep(.01)
        self.assertEqual(self.get()['event'],'lift_verified')

    def finish(self,*a,**kw):
        self.calls[-1].finish(*a,**kw)
        self.jobs.thread.join(2)
        self.assertFalse(self.jobs.thread.is_alive())
        return self.get()

    def test_init_auth_modes_and_local_isolation(self):
        self.worker.snapshot.return_value['camera']['ok']=False
        self.assertEqual(self.request(self.api+'/status')[0],503)
        self.worker.snapshot.return_value['camera']['ok']=True
        self.assertEqual(self.get(),dict(job_id=None,event=None,status='idle',busy=False,stage='대기',reason=None))
        self.assertEqual(self.request(self.mode,{'listen':True},self.key)[0],403)
        self.assertEqual(self.request(self.api,self.cube,self.key)[0],403)
        self.assertEqual(self.request(self.local,self.cube,self.ui)[0],202)
        self.assertEqual(self.request(self.mode,{'listen':True},self.ui)[0],409)
        self.assertEqual(self.finish('stopped')['status'],'idle')
        self.enable()
        self.assertEqual(self.request(self.local,self.cube,self.ui)[0],409)
        for key in (None,self.ui,'bad'):
            for path in (self.api,self.api+'/stop'):
                self.assertEqual(self.request(path,{},key)[0],403)
        for bad in ([],{},dict(self.cube,extra=0),dict(self.cube,zone=True),dict(self.cube,layer=2.0),
                    dict(self.cube,zone=4),dict(self.cube,color='R'),dict(self.cube,color='BLUE')):
            self.assertEqual(self.request(self.api,bad,self.key)[0],422)
        self.assertEqual(self.request(self.api+'/stop',{},self.key)[0],422)
        self.assertEqual(len(self.calls),1)

    def test_remote_operator_cannot_bypass_listen_or_read_the_dashboard(self):
        # Use the real socket peer, never a client-supplied forwarded header.
        handler=self.server.RequestHandlerClass
        class Remote(handler):
            def setup(self):
                super().setup()
                self.client_address=('192.0.2.12',0)
        self.server.RequestHandlerClass=Remote
        try:
            for path in ('/',self.local+'/status',self.api+'/status'):
                self.assertEqual(self.request(path)[0],403)
            self.assertEqual(self.request(self.mode,dict(listen=True),self.ui)[0],403)
            self.assertEqual(self.request(self.local,self.cube,self.ui)[0],403)
            self.jobs.set_listen(True)
            self.assertEqual(self.request(self.api+'/status')[0],200)
            self.assertEqual(self.request(self.mode,dict(listen=False),self.ui)[0],403)
            self.assertEqual(self.request(self.api,self.cube,self.ui)[0],403)
            self.assertEqual(self.request(self.api,self.cube,self.key)[0],202)
        finally:
            self.server.RequestHandlerClass=handler

    def test_no_token_no_listen_and_local_works_after_switching_back(self):
        self.enable()
        self.assertEqual(self.request(self.mode,dict(listen=False),self.ui)[0],200)
        self.assertEqual(self.request(self.api,self.cube,self.key)[0],403)
        self.assertEqual(self.request(self.local,self.cube,self.ui)[0],202)
        self.finish('stopped')
        old=self.server.RequestHandlerClass
        self.server.RequestHandlerClass=make_handler(self.worker,b'home',Mock(),self.ui,cube_jobs=self.jobs)
        try:
            self.assertEqual(self.request(self.mode,dict(listen=True),self.ui)[0],503)
            self.assertEqual(self.request(self.api,self.cube)[0],403)
        finally:
            self.server.RequestHandlerClass=old

    def test_first_confirmed_rise_reports_collection_before_transport(self):
        self.enable()
        job=self.start()
        child=self.calls[-1]
        for event in ('pick_start','warehouse_width_contact_confirmed','pick_grip_settled',
                      'warehouse_continuous_lift_queued','warehouse_shoulder_lead_partial'):
            child.progress(event)
        child.progress('view_ready',location='warehouse')
        for _ in range(100):
            if self.get()['stage']=='창고에서 선택한 색을 찾는 중':
                break
            time.sleep(.01)
        self.assertIsNone(self.get()['event'])
        child.progress('warehouse_shoulder_lead_verified',rise_mm=4.75,rise_px=36.33)
        for _ in range(100):
            if self.get()['event']=='lift_verified':
                break
            time.sleep(.01)
        early=self.get()
        self.assertEqual((early['job_id'],early['event'],early['status'],early['busy']),
                         (job,'lift_verified','running',True))
        self.assertTrue(self.jobs.bridge.state['initial_lift_only'])
        child.progress('warehouse_shoulder_lead_verified',rise_mm=4.75,rise_px=36.33)
        child.progress('lift_verified',source='warehouse')
        child.progress('view_ready',location=dict(zone=2,layer=3))
        for _ in range(100):
            if self.jobs.bridge.state.get('at_target'):
                break
            time.sleep(.01)
        self.assertFalse(self.jobs.bridge.state.get('initial_lift_only'))
        self.assertEqual(self.get()['event'],'lift_verified')
        for event in ('seat_verified','cube_released','post_placement_lift_verified'):
            child.progress(event)
        done=self.finish('placed',evidence=dict(parked=True,warehouse_ready=True))
        self.assertEqual((done['job_id'],done['event']),(job,'placement_verified'))

    def test_race_sticky_lift_two_jobs_and_restart(self):
        self.enable()
        with ThreadPoolExecutor(5) as pool:
            replies=list(pool.map(lambda _:self.request(self.api,self.cube,self.key),range(5)))
        self.assertEqual(sorted(r[0] for r in replies),[202,409,409,409,409])
        first=self.get()['job_id']
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.calls[0].call,['blue','2','3'])
        self.assertIsNone(self.get()['event'])
        self.lift()
        for event in ('seat_verified','cube_released','post_placement_lift_verified'):
            self.calls[-1].progress(event)
        done=self.finish('placed',evidence=dict(parked=True,warehouse_ready=True))
        self.assertEqual((done['job_id'],done['event'],done['busy'],done['status']),
                         (first,'placement_verified',False,'placed'))
        restarted=CubeTransferJobs(self.root,Mock())
        self.assertEqual(restarted.bridge_status(),done)
        self.assertFalse(restarted.dashboard_status()['listen'])
        self.assertNotEqual(first,self.start())
        self.assertEqual(len(self.calls),2)
        self.assertIsNone(self.get()['event'])
        self.calls[-1].progress('view_ready',location='warehouse')
        self.assertEqual(self.finish('not_found',reason='색 없음')['status'],'not_found')

    def test_scoped_stop_and_missing_clearance(self):
        self.enable()
        for lifted in (False,True):
            job=dict(job_id=self.start())
            if lifted:
                self.lift()
            else:
                self.calls[-1].progress('view_ready',location='warehouse')
            stop=self.api+'/stop'
            self.assertEqual(self.request(stop,dict(job_id='wrong'),self.key)[0],409)
            for _ in range(2):
                self.assertEqual(self.request(stop,job,self.key)[0],202)
            self.calls[-1].send_signal.assert_called_once()
            self.assertTrue(self.get()['busy'])
            self.assertEqual(self.get()['status'],'running')
            state=self.finish('cancelled',reason='취소')
            if lifted:
                self.assertEqual(state['event'],'lift_verified')
                self.assertTrue(state['busy'])
                self.assertEqual(self.request(self.api,self.cube,self.key)[0],409)
                self.assertEqual(self.request(self.ack,job,self.key)[0],403)
                self.drive.get_status.return_value['running']=True
                self.assertEqual(self.request(self.ack,job,self.ui)[0],409)
                self.drive.get_status.return_value['running']=False
                self.assertEqual(self.request(self.ack,job,self.ui)[0],200)
            self.assertEqual(self.get()['status'],'cancelled')
            self.assertEqual(self.request(stop,job,self.key)[0],409)

    def test_no_success_from_a_command_or_on_restart(self):
        self.enable()
        job=self.start()
        self.calls[-1].progress('pick_start')
        launcher=Mock()
        restarted=CubeTransferJobs(self.root,launcher)
        self.assertTrue(restarted.dashboard_status()['review'])
        self.assertEqual(restarted.bridge_status()['job_id'],job)
        launcher.assert_not_called()
        result=self.finish('placed',evidence=dict(parked=True,warehouse_ready=True))
        self.assertTrue(result['busy'])
        self.assertIsNone(result['event'])
        self.assertTrue(result['reason'])
        self.assertEqual(self.request(self.ack,dict(job_id=job),self.ui)[0],200)
        self.assertEqual(self.get()['status'],'stopped')


if __name__=='__main__':
    unittest.main()
