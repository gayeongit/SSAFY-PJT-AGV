from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from controller import MissionController
from simulation import SimRobot
from store import Store


class FastRobot(SimRobot):
    def wait(self,seconds):
        if self.cancel.is_set():raise InterruptedError('stop')


class AutoNextPickTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.store=Store(Path(self.temp.name)/'state.db')
        self.robot=FastRobot()
        self.c=MissionController(self.store,self.robot,{})
        self.c.set_start_station('orange')
        stations=self.store.snapshot()['stations']
        stations['orange']['role']='dropoff'
        stations['blue']['inventory']['blue']=2
        stations['purple']['inventory']['blue']=1
        stations['green']['inventory']['green']=1
        self.c.configure(stations)
        self.c.initialize('clockwise');self.c.worker.join(2)
        self.request=dict(destination='orange',direction='clockwise',stages=[
            [dict(color='blue',quantity=1)],[dict(color='green',quantity=1)]])
        self.picks=[];self.road=[]
        original=self.robot.next_station
        def next_station():
            state=self.store.snapshot()
            self.assertNotEqual(state['phase'],'awaiting_pick_choice')
            self.assertIsNone(state.get('pick_failure'))
            self.assertIsNone(state['alert'])
            station=original();self.road.append(station);return station
        self.robot.next_station=next_station
        def failed(colors,station):
            self.picks.append((list(colors),station))
            return 'missed',colors[0]
        self.robot.pick_any=failed
        self.robot.confirm_road_line=Mock()
        self.robot.finish_pose=Mock()

    def tearDown(self):
        self.c.stop()
        if self.c.worker:self.c.worker.join(3)
        self.store.db.close();self.temp.cleanup()

    def run_job(self):
        self.c.start(self.request);self.c.worker.join(3)
        self.assertFalse(self.c.worker.is_alive())
        return self.store.snapshot()

    def test_failed_grasps_automatically_continue_until_full_lap_alert(self):
        before=self.store.snapshot()['stations']
        state=self.run_job()
        self.assertEqual(self.picks,[(['blue'],'blue'),(['blue'],'purple')])
        self.assertEqual(self.robot.confirm_road_line.call_count,2)
        self.assertEqual(state['phase'],'error')
        self.assertIn('한 바퀴',state['alert'])
        self.assertIn('출발 칸(주황)',state['alert'])
        self.assertIn('1순위 · 파랑 1개',state['alert'])
        self.assertEqual(state['mission']['delivered'],0)
        self.assertEqual(state['mission']['stage'],0)
        self.assertIsNone(state['carrying'])
        for color in before:
            self.assertEqual(state['stations'][color]['inventory'],before[color]['inventory'])
        self.assertTrue(state['stations']['blue']['needs_check'])
        self.assertTrue(state['stations']['purple']['needs_check'])

    def test_success_at_next_station_keeps_priority_and_delivers(self):
        original=SimRobot.pick_any.__get__(self.robot,FastRobot)
        self.robot.pick_any=lambda colors,station:('missed',colors[0]) if station=='blue' else original(colors,station)
        state=self.run_job()
        self.assertEqual(state['phase'],'completed')
        self.assertEqual(state['mission']['delivered'],2)
        self.assertEqual(state['stations']['blue']['inventory']['blue'],2)
        self.robot.confirm_road_line.assert_called_once()

    def test_line_failure_stops_before_next_station(self):
        self.robot.confirm_road_line.side_effect=RuntimeError('line absent')
        state=self.run_job()
        self.assertEqual(state['phase'],'error')
        self.assertEqual(state['current_station'],'blue')
        self.assertEqual(state['alert'],'line absent')
        self.assertEqual(len(self.picks),1)

    def test_immediate_stop_prevents_continuing(self):
        self.robot.confirm_road_line.side_effect=lambda:self.c.stop()
        state=self.run_job()
        self.assertEqual(state['phase'],'stopped')
        self.assertEqual(state['current_station'],'blue')
        self.assertEqual(len(self.picks),1)

    def test_full_lap_can_resume_with_existing_progress(self):
        state=self.run_job();job_id=state['mission']['id']
        self.robot.pick_any=SimRobot.pick_any.__get__(self.robot,FastRobot)
        self.c.resume();self.c.worker.join(3)
        state=self.store.snapshot()
        self.assertEqual(state['phase'],'completed')
        self.assertEqual(state['mission']['id'],job_id)
        self.assertEqual(state['mission']['delivered'],2)
