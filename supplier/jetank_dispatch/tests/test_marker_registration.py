import copy
from pathlib import Path
import tempfile
import unittest
from server import App


class MarkerRegistrationTests(unittest.TestCase):
    def test_color_only_change_preserves_carried_item(self):
        with tempfile.TemporaryDirectory() as folder:
            app=App(Path(folder))
            load={"color":"green","source":"green"}
            app.store.change(lambda s:s.update(carrying=load))
            body=copy.deepcopy(app.settings)
            body["marker"].update(hsv={"lower":[18,80,100],"upper":[36,255,255]},
                                  method="estimated",pose=dict(pan=0,tilt=40,width=320,height=240))
            app.update_settings(body,marker_only=True)
            self.assertEqual(app.store.snapshot()["carrying"],load)
            self.assertEqual(app.settings["marker"]["hsv"],body["marker"]["hsv"])
            bad=copy.deepcopy(body);bad["physical_heading"]="counterclockwise"
            with self.assertRaises(ValueError):app.update_settings(bad,marker_only=True)
            with self.assertRaises(ValueError):app.update_settings(body)

    def test_active_job_blocks_registration(self):
        with tempfile.TemporaryDirectory() as folder:
            app=App(Path(folder))
            class Worker:
                def is_alive(self):return True
            app.controller.worker=Worker()
            with self.assertRaises(ValueError):
                app.update_settings(copy.deepcopy(app.settings),marker_only=True)
