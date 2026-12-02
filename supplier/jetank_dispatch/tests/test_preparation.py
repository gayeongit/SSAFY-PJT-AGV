import copy
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from server import App
from hardware import JetankRobot

MARKER = dict(verified=False, hsv=dict(lower=[0,0,0], upper=[179,255,100]),
              image_points=[], ground_points_mm=[], method='estimated',
              shape='black_border', pose=dict(pan=-60, tilt=40, width=320, height=240))


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = App(Path(self.temp.name))
        self.c = self.app.controller
        self.robot = self.c.robot
        self.robot.mode = 'hardware'  # Fake hardware: no camera, bus or motors opened.
        self.robot.wait = lambda seconds: self.c._check()
        self.robot.verify_border = Mock()
        self.robot.prepare = Mock(side_effect=InterruptedError('end test before driving'))
        self.c.initialized = True
        self.c.set_start_station('orange')
        stations = self.app.store.snapshot()['stations']
        stations['orange']['role'] = 'dropoff'
        stations['blue']['inventory']['blue'] = 1
        self.c.configure(stations)
        self.request = dict(destination='orange', direction='clockwise', color='blue', quantity=1)

    def tearDown(self):
        self.c.stop()
        if self.c.worker:
            self.c.worker.join(3)
        self.app.store.db.close()
        self.temp.cleanup()

    def register(self):
        self.app.save_auto_border(copy.deepcopy(MARKER))

    def test_manual_start_and_auto_registration_are_required(self):
        with self.assertRaises(ValueError): self.c.start(self.request)
        self.register()
        self.c.start_confirmed = False
        with self.assertRaises(ValueError): self.c.start(self.request)
        self.assertFalse(self.robot.prepare.called)

    def test_direction_profiles_persist_and_switch_without_reusing_other_side(self):
        self.register()
        self.app.set_direction('counterclockwise')
        self.assertFalse(self.app.status()['preparation']['border_registered'])
        self.assertIsNone(self.app.settings['marker']['hsv'])
        other = copy.deepcopy(MARKER)
        other['pose']['pan'] = 60
        self.app.save_auto_border(other)
        self.app.set_direction('clockwise')
        self.assertEqual(self.app.settings['marker'], MARKER)
        reopened = App(Path(self.temp.name))
        try:
            self.assertEqual(len(reopened.border_profiles), 2)
            self.assertFalse(reopened.controller.start_confirmed)
        finally:
            reopened.store.db.close()

    def test_legacy_color_marker_cannot_enable_start(self):
        self.app.settings['marker'] = copy.deepcopy(MARKER)
        with self.assertRaises(ValueError): self.c.start(self.request)
        self.assertFalse(self.robot.prepare.called)

    def test_registered_sides_survive_direction_and_start_station_changes(self):
        self.assertEqual(self.app.status()['preparation']['border_sides'],dict(left=False,right=False))
        self.register()
        self.assertEqual(self.app.status()['preparation']['border_sides'],dict(left=True,right=False))
        self.app.set_direction('counterclockwise')
        self.assertFalse(self.app.status()['preparation']['border_registered'])
        self.assertTrue(self.app.status()['preparation']['border_sides']['left'])
        right=copy.deepcopy(MARKER)
        right['pose']['pan']=60
        self.app.save_auto_border(right)
        self.c.set_start_station('blue')
        self.assertTrue(self.app.status()['preparation']['border_registered'])
        self.assertEqual(self.app.settings['marker'],right)
        self.app.set_direction('clockwise')
        self.c.set_start_station('green')
        self.assertEqual(self.app.settings['marker'],MARKER)
        self.assertEqual(self.app.status()['preparation']['border_sides'],dict(left=True,right=True))
        self.assertTrue(self.app.status()['preparation']['border_registered'])
        self.app.set_direction('counterclockwise')
        self.assertEqual(self.app.settings['marker'],right)
        self.assertTrue(self.app.status()['preparation']['border_registered'])

    def test_old_profile_on_wrong_side_requires_registration(self):
        self.register()
        wrong = copy.deepcopy(MARKER)
        wrong['pose']['pan'] = 60
        self.app.profiles_path.write_text(__import__('json').dumps({'clockwise':wrong}))
        reopened = App(Path(self.temp.name))
        try:
            self.assertFalse(reopened.status()['preparation']['border_registered'])
            self.assertNotIn('clockwise',reopened.border_profiles)
        finally:
            reopened.store.db.close()

    def test_different_start_station_does_not_inspect_destination_border(self):
        self.register()
        self.c.set_start_station('yellow')
        before = self.app.store.snapshot()['stations']
        self.robot.verify_border.side_effect = RuntimeError('no border at yellow')
        self.c.start(self.request)
        self.c.worker.join(3)
        self.robot.verify_border.assert_not_called()
        self.robot.prepare.assert_called_once_with('clockwise')
        state = self.app.store.snapshot()
        self.assertEqual(state['phase'], 'stopped')
        self.assertEqual(state['mission']['start_station'], 'yellow')
        self.assertTrue(state['mission']['preparation_verified'])
        self.assertFalse(self.c.start_confirmed)
        self.assertEqual(state['stations'], before)
        self.c.resume()
        self.c.worker.join(3)
        self.robot.verify_border.assert_not_called()
        self.assertEqual(self.robot.prepare.call_count, 2)

    def test_destination_still_runs_place_detection(self):
        self.register()
        self.c.set_start_station('yellow')
        self.c.start(self.request)
        self.c.worker.join(3)
        self.c.cancel.clear()
        mission = self.app.store.snapshot()['mission']
        self.c._commit_pick(mission, 'blue', 'blue', 0, 'test-pick')
        self.robot.next_station = Mock(return_value='orange')
        self.robot.place = Mock(return_value=False)
        with self.assertRaises(RuntimeError):
            self.c._deliver_carried(mission)
        self.robot.place.assert_called_once_with('orange')
        state = self.app.store.snapshot()
        self.assertEqual(state['mission']['delivered'], 0)
        self.assertIsNotNone(state['carrying'])

    def test_stop_before_prepare_still_prevents_driving(self):
        self.register()
        mission = dict(id='cancel-test', direction='clockwise', color='blue', quantity=1,
                       delivered=0, destination='orange')
        self.app.store.change(lambda s: s.update(mission=mission))
        self.c.cancel.set()
        self.c._run(mission, verify_preparation=True)
        self.robot.prepare.assert_not_called()
        self.robot.verify_border.assert_not_called()
        self.assertEqual(self.app.store.snapshot()['phase'], 'stopped')


class BorderVerificationTests(unittest.TestCase):
    def setUp(self):
        self.r = JetankRobot('.')
        self.r.cancel = threading.Event()
        self.r.robot = Mock()
        self.r.ns = dict(CFG=dict(camera=dict(width=320,height=240)), move_camera=Mock())
        self.r._started = True
        self.r.wait = Mock()
        self.r.fresh_frame = Mock()
        self.r.cv2 = Mock()
        self.r.cv2.countNonZero.side_effect = lambda mask: mask

    def test_requires_three_stable_frames(self):
        with patch('marker_target.border_mask', side_effect=[4095,4095,4095]) as detect:
            self.r.verify_border(MARKER)
            self.assertEqual(detect.call_count, 3)
            self.r.robot.stop.assert_called_once()
        with patch('marker_target.border_mask', return_value=0):
            with self.assertRaises(RuntimeError): self.r.verify_border(MARKER)
        with patch('marker_target.border_mask', side_effect=[4095,6144,4095]):
            with self.assertRaises(RuntimeError): self.r.verify_border(MARKER)

    def test_resolution_change_rejected_before_camera_move(self):
        self.r.ns['CFG']['camera']['width'] = 640
        with self.assertRaises(RuntimeError): self.r.verify_border(MARKER)
        self.r.ns['move_camera'].assert_not_called()
