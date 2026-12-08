import copy
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock

from server import App


class ExternalSupplierTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.app=App(Path(self.tmp.name));self.c=self.app.controller;self.r=self.c.robot
        self.c.initialized=True
        self.r.prepare=Mock(side_effect=InterruptedError('stop before any motion'))
        stations=self.app.store.snapshot()['stations']
        stations['orange']['role']='dropoff'
        stations['red']['inventory']['red']=1
        stations['blue']['inventory']['blue']=1
        self.c.configure(stations)
        self.request=dict(destination='orange',direction='clockwise',items=[dict(color='red',quantity=1),dict(color='blue',quantity=1)],
            external=dict(cycle_id='cycle-12345678',job_id='central-12345678',
                units=[dict(slot=0,color='red',attempt=1),dict(slot=1,color='blue',attempt=1)]))

    def tearDown(self):
        self.c.stop()
        if self.c.worker:self.c.worker.join(2)
        self.app.store.db.close();self.tmp.cleanup()

    def start(self):
        j=self.c.start(copy.deepcopy(self.request));self.c.worker.join(2);self.c.cancel.clear();return j

    def test_retry_does_not_start_another_worker(self):
        j=self.start();worker=self.c.worker
        self.c.initialized=False
        self.assertEqual(self.c.start(self.request)['id'],j['id'])
        self.assertIs(self.c.worker,worker)

    def test_pick_first_found_color_and_atomic_outbox(self):
        j=self.start()
        self.c._commit_pick(j,'blue','blue',0,'physical-pick-123',370)
        s=self.app.store.snapshot()
        self.assertEqual(s['stations']['blue']['inventory']['blue'],0)
        self.assertEqual(s['carrying']['central_unit']['slot'],1)
        self.assertEqual(s['mission']['quantity'],1)
        self.assertEqual(j['quantity'],1)
        self.assertEqual(s['dispatch_events'][0]['kind'],'pick')
        self.c._commit_pick(j,'blue','blue',0,'physical-pick-123',370)
        self.assertEqual(len(self.app.store.snapshot()['dispatch_events']),1)
        self.c._commit_delivery('orange','blue','physical-drop-123')
        self.c._commit_delivery('orange','blue','physical-drop-123')
        s=self.app.store.snapshot()
        self.assertEqual([e['kind'] for e in s['dispatch_events']],['pick','drop'])
        self.assertEqual(s['stations']['orange']['inventory']['blue'],1)

    def test_reject_mismatched_candidates(self):
        self.request['external']['units'][1]['color']='green'
        with self.assertRaises(ValueError):self.c.start(self.request)
        self.r.prepare.assert_not_called()

    def test_lease_expiry_stops_local_worker(self):
        worker=Mock();self.c.worker=worker;worker.is_alive.return_value=True
        self.c.dispatch_deadline=time.monotonic()-1
        original=self.c.stop
        self.c.stop=Mock()
        self.c._watch_dispatch(worker)
        self.c.stop.assert_called_once()
        self.c.stop=original;self.c.worker=None

    def test_one_delivery_even_when_other_colors_requested(self):
        self.r.prepare=Mock()
        self.r.next_station=Mock(return_value='blue')
        self.r.stop_at_station=Mock()
        self.c._finish_pose=Mock()
        def picked(j,colors,station,stage):
            self.c._commit_pick(j,station,'blue',stage,'one-pick',370)
            return 'picked','blue'
        self.c._pick_with_commit=Mock(side_effect=picked)
        self.c._deliver_carried=Mock(side_effect=lambda j:self.c._commit_delivery('orange','blue','one-drop'))
        self.c.start(copy.deepcopy(self.request));self.c.worker.join(2)
        s=self.app.store.snapshot()
        self.assertEqual(s['phase'],'completed')
        self.assertEqual(s['mission']['quantity'],1)
        self.assertEqual(s['mission']['delivered'],1)
        self.c._pick_with_commit.assert_called_once()


if __name__=='__main__':unittest.main()


class DropGateTests(unittest.TestCase):
    """12/08: at the drop station the JetBot waits (block in hand) until central grants the square."""
    def setUp(self):
        import threading
        self.tmp=tempfile.TemporaryDirectory()
        self.app=App(Path(self.tmp.name));self.c=self.app.controller
        self.c.dispatch_deadline=time.monotonic()+60
        self.app.store.change(lambda s:s.update(mission=dict(id='m1',external=dict(cycle_id='cycle-12345678',
            job_id='central-12345678',units=[])),phase='placing'))
        self.placed=threading.Event()

    def tearDown(self):
        self.c.cancel.set();self.app.store.db.close();self.tmp.cleanup()

    def run_gate(self):
        import threading
        mission=self.app.store.snapshot()['mission']
        def worker():
            try:self.c._wait_drop_permit(mission);self.placed.set()
            except InterruptedError:pass
        t=threading.Thread(target=worker,daemon=True);t.start();return t

    def test_waits_until_permit(self):
        t=self.run_gate();time.sleep(.5)
        self.assertFalse(self.placed.is_set())
        self.assertEqual(self.app.store.snapshot()['phase'],'waiting_handoff')
        with self.assertRaises(ValueError):self.c.permit_drop('other-cycle-1234')
        self.c.permit_drop('cycle-12345678');t.join(2)
        self.assertTrue(self.placed.is_set())
        self.assertEqual(self.app.store.snapshot()['phase'],'placing')

    def test_stop_while_waiting(self):
        t=self.run_gate();time.sleep(.3)
        self.c.cancel.set();t.join(2)
        self.assertFalse(self.placed.is_set())

    def test_capability_advertised(self):
        self.assertTrue(self.app.status()['dispatch_capabilities']['drop_gate'])
