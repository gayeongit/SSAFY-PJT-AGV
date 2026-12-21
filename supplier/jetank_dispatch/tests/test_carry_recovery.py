from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from controller import MissionController
from hardware import JetankRobot
from simulation import SimRobot
from store import Store


class FastRobot(SimRobot):
    def wait(self,seconds):
        if self.cancel.is_set():raise InterruptedError('stop')


class CarryRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.store=Store(Path(self.temp.name)/'state.db')
        self.robot=FastRobot()
        self.c=MissionController(self.store,self.robot,{})
        self.c.set_start_station('orange')
        stations=self.store.snapshot()['stations']
        stations['orange']['role']='dropoff'
        stations['blue']['inventory']['blue']=1
        self.c.configure(stations)
        self.c.initialize('clockwise');self.c.worker.join(2)
        self.request=dict(destination='orange',direction='clockwise',color='blue',quantity=1)
        def physical_grasp_then_line_failure(colors,station):
            self.robot.carry_raw=500
            self.robot.on_pick_confirmed('blue',station,500)
            self.robot.uncertain=True
            raise RuntimeError('road recovery failed')
        self.robot.pick_any=Mock(side_effect=physical_grasp_then_line_failure)

    def tearDown(self):
        self.c.stop()
        if self.c.worker:self.c.worker.join(3)
        self.store.db.close();self.temp.cleanup()

    def paused(self):
        self.c.start(self.request);self.c.worker.join(3)
        self.assertFalse(self.c.worker.is_alive())
        return self.store.snapshot()

    def test_grasp_committed_before_recovery_error(self):
        state=self.paused()
        self.assertEqual(state['phase'],'carrying_recovery')
        self.assertEqual(state['stations']['blue']['inventory']['blue'],0)
        self.assertEqual(state['stations']['orange']['inventory']['blue'],0)
        self.assertEqual(state['mission']['delivered'],0)
        self.assertEqual(state['carrying']['quantity'],1)
        self.assertEqual(state['carrying']['hold_raw'],500)
        self.assertTrue(state['carrying']['grasp_confirmed'])

    def test_resume_delivers_existing_load_without_repick_or_double_decrement(self):
        state=self.paused();job=state['mission']['id']
        self.c.resume_carrying();self.c.worker.join(3)
        state=self.store.snapshot()
        self.assertEqual(state['phase'],'completed')
        self.robot.pick_any.assert_called_once()
        self.assertEqual(state['mission']['id'],job)
        self.assertEqual(state['stations']['blue']['inventory']['blue'],0)
        self.assertEqual(state['stations']['orange']['inventory']['blue'],1)
        self.assertEqual(state['mission']['delivered'],1)
        self.assertIsNone(state['carrying'])

    def test_failed_recheck_keeps_load_and_counts_and_does_not_drive(self):
        self.paused()
        self.robot.prepare_loaded_transport=Mock(side_effect=RuntimeError('line absent'))
        self.robot.next_station=Mock(side_effect=AssertionError('must not drive'))
        self.c.resume_carrying();self.c.worker.join(3)
        state=self.store.snapshot()
        self.assertEqual(state['phase'],'carrying_recovery')
        self.assertEqual(state['stations']['blue']['inventory']['blue'],0)
        self.assertIsNotNone(state['carrying'])
        self.robot.next_station.assert_not_called()

    def test_confirmation_is_idempotent_including_normal_return_fallback(self):
        def pick(colors,station):
            self.robot.on_pick_confirmed('blue',station,500)
            self.robot.on_pick_confirmed('blue',station,500)
            return 'picked','blue'
        self.robot.pick_any.side_effect=pick
        state=self.paused()
        self.assertEqual(state['phase'],'completed')
        self.assertEqual(state['stations']['blue']['inventory']['blue'],0)
        self.assertEqual(state['stations']['orange']['inventory']['blue'],1)
        self.assertEqual(sum('수거 재고 -1' in e['message'] for e in state['events']),1)

    def test_unconfirmed_load_cannot_use_transport_resume(self):
        def unconfirmed(colors,station):
            self.robot.carry_raw=500;self.robot.uncertain=True
            raise RuntimeError('lift not verified')
        self.robot.pick_any.side_effect=unconfirmed
        state=self.paused()
        self.assertEqual(state['stations']['blue']['inventory']['blue'],1)
        with self.assertRaises(ValueError):self.c.resume_carrying()

    def test_release_count_committed_even_if_return_after_release_fails(self):
        self.robot.pick_any.side_effect=lambda colors,station:('picked','blue')
        def place(destination):
            self.robot.on_place_confirmed()
            raise RuntimeError('line return after release failed')
        self.robot.place=place
        state=self.paused()
        self.assertEqual(state['phase'],'error')
        self.assertIsNone(state['carrying'])
        self.assertEqual(state['mission']['delivered'],1)
        self.assertEqual(state['stations']['orange']['inventory']['blue'],1)

    def test_release_confirmation_is_not_double_counted(self):
        self.robot.pick_any.side_effect=lambda colors,station:('picked','blue')
        def place(destination):
            self.robot.on_place_confirmed();self.robot.on_place_confirmed()
            return True
        self.robot.place=place
        state=self.paused()
        self.assertEqual(state['phase'],'completed')
        self.assertEqual(state['mission']['delivered'],1)
        self.assertEqual(state['stations']['orange']['inventory']['blue'],1)

    def test_restart_preserves_pick_record_and_resumes_without_picking(self):
        self.paused()
        other=FastRobot();other.station='blue'
        other.pick_any=Mock(side_effect=AssertionError('no new grasp'))
        self.c=MissionController(self.store,other,{})
        self.assertFalse(self.c.initialized)
        self.c.resume_carrying();self.c.worker.join(3)
        self.assertEqual(self.store.snapshot()['phase'],'completed')
        self.assertEqual(self.store.snapshot()['stations']['blue']['inventory']['blue'],0)
        other.pick_any.assert_not_called()

    def test_immediate_stop_during_recheck_keeps_existing_load(self):
        self.paused()
        def interrupted(*args):
            self.c.stop();raise InterruptedError('stop')
        self.robot.prepare_loaded_transport=interrupted
        self.c.resume_carrying();self.c.worker.join(3)
        state=self.store.snapshot()
        self.assertEqual(state['phase'],'stopped')
        self.assertEqual(state['stations']['blue']['inventory']['blue'],0)
        self.assertIsNotNone(state['carrying'])


class PhysicalLoadChecks(unittest.TestCase):
    def robot(self):
        r=JetankRobot('.');r.cancel=threading.Event()
        r.ns={'read_raw':Mock(return_value=500),'_run':{'on':False}}
        r.ttl=SimpleNamespace(COMM_SUCCESS=0,portHandler=object(),ADDR_SCS_TORQUE_ENABLE=40,
            packetHandler=SimpleNamespace(read1ByteTxRx=Mock(return_value=(1,0,0))))
        return r

    def test_grip_position_and_torque_must_both_match(self):
        r=self.robot();r.uncertain=True
        r.verify_carried_load({'hold_raw':500})
        self.assertFalse(r.uncertain)
        for raw in (472,528):                     # 12/21: within 28 (about 6°) of the grasp position
            r.ns['read_raw'].return_value=raw
            r.verify_carried_load({'hold_raw':500})
        for raw in (None,471,529):
            r.ns['read_raw'].return_value=raw
            with self.assertRaises(RuntimeError):r.verify_carried_load({'hold_raw':500})
        r.ns['read_raw'].return_value=500
        r.ttl.packetHandler.read1ByteTxRx.return_value=(0,0,0)
        with self.assertRaises(RuntimeError):r.verify_carried_load({'hold_raw':500})
        with self.assertRaises(RuntimeError):r.verify_carried_load({})

    def test_carry_stops_only_when_the_gripper_stays_closed_past_the_tolerance(self):
        import hardware
        r=self.robot();r.carry_raw=500
        clock=[100.0]
        real=hardware.time.monotonic
        hardware.time.monotonic=lambda:clock[0]
        try:
            r.ns['read_raw'].return_value=480     # settles 20 closer: within tolerance
            self.assertIsNone(r._check_carry_slip(None))
            r.ns['read_raw'].return_value=460     # 40 past: starts the clock, no stop yet
            since=r._check_carry_slip(None)
            self.assertEqual(since,100.0)
            clock[0]=100.3
            self.assertEqual(r._check_carry_slip(since),100.0)
            r.ns['read_raw'].return_value=490     # back within: clock resets
            self.assertIsNone(r._check_carry_slip(since))
            r.ns['read_raw'].return_value=None    # unreadable counts as past
            since=r._check_carry_slip(None)
            clock[0]=100.8
            with self.assertRaises(RuntimeError) as stop:
                r._check_carry_slip(since)
            self.assertIn('기준 500',str(stop.exception))
        finally:
            hardware.time.monotonic=real

    def test_confirmation_precedes_arm_return_even_when_return_fails(self):
        import test_retry_camera
        r,camera,grip=test_retry_camera.RetryCameraTests().robot('hold')
        grip.hold_raw=500
        r.ns['read_raw']=lambda sid:500
        order=[]
        r.on_pick_confirmed=lambda *args:order.append(('confirmed',args))
        def home():
            order.append(('home',None));raise RuntimeError('return failed')
        r.home=home
        with self.assertRaises(RuntimeError):r._pick_once({'pan':-60,'color':'blue','station':'blue'})
        self.assertEqual(order,[('confirmed',('blue','blue',500)),('home',None)])

    def test_load_is_checked_before_and_after_line_confirmation(self):
        r=self.robot();r.robot=Mock();r._load=Mock();r.preflight=Mock()
        r._servo_torque=Mock();r.set_start_station=Mock();r.prepare=Mock()
        order=[]
        r.verify_carried_load=lambda load:order.append('load')
        r.confirm_road_line=lambda:order.append('line')
        r.prepare_loaded_transport({},'clockwise',{'hold_raw':500},'blue')
        self.assertEqual(order,['load','line','load'])
