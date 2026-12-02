import copy
from pathlib import Path
import tempfile
import unittest
from server import App


MARKER=dict(verified=False,hsv={'lower':[0,0,0],'upper':[179,255,100]},
            image_points=[],ground_points_mm=[],pose=dict(pan=-60,tilt=50,width=320,height=240),
            method='estimated',shape='black_border')


class AutoBorderTests(unittest.TestCase):
    def test_initializes_scans_and_saves_in_order(self):
        with tempfile.TemporaryDirectory() as directory:
            app=App(Path(directory));order=[]
            app.controller.robot.initialize=lambda direction:order.append('initialize')
            def scan(progress):
                order.append('scan');progress('좌우 탐색');return copy.deepcopy(MARKER)
            app.controller.robot.scan_border=scan
            app.controller.register_border(app.save_auto_border)
            app.controller.worker.join(3)
            self.assertEqual(order,['initialize','scan'])
            self.assertEqual(app.settings['marker'],MARKER)
            self.assertEqual(app.status()['marker_registration']['status'],'completed')
            self.assertTrue(app.controller.initialized)

    def test_failure_keeps_previous_registration(self):
        with tempfile.TemporaryDirectory() as directory:
            app=App(Path(directory));before=copy.deepcopy(app.settings)
            def fail(progress):raise RuntimeError('테두리 없음')
            app.controller.robot.scan_border=fail
            app.controller.register_border(app.save_auto_border)
            app.controller.worker.join(3)
            self.assertEqual(app.settings,before)
            self.assertEqual(app.status()['marker_registration']['status'],'error')

    def test_carrying_blocks_arm_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            app=App(Path(directory))
            app.store.change(lambda s:s.update(carrying={'color':'green','source':'green'}))
            with self.assertRaises(ValueError):app.controller.register_border(app.save_auto_border)
            self.assertIsNone(app.controller.worker)
