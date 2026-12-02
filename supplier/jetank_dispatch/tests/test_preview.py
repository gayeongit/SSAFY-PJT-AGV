import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hardware import JetankRobot


class Frame:
    size = 1
    def copy(self):
        return self


class Camera:
    value = Frame()
    def observe(self,*args,**kwargs):
        pass


class Preview(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "config").mkdir()
        (self.root / "config/road.json").write_text(
            json.dumps({"camera":{"width":320,"height":240}}),encoding="utf-8")
        self.robot = JetankRobot(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_preview_before_calibration_without_robot_initialization(self):
        calls = []
        def instance(**kwargs):
            calls.append(kwargs)
            return Camera()
        def forbidden_motor():
            self.fail("Preview initialized motors")
        module = types.SimpleNamespace(Camera=types.SimpleNamespace(instance=instance),
                                       Robot=forbidden_motor,bgr8_to_jpeg=lambda frame:b"jpeg")
        with patch.dict(sys.modules,{"jetbot":module}):
            self.robot.start_preview()
            self.robot.preview_thread.join(2)
            self.assertEqual(self.robot.preview_status()["state"],"ready")
            self.assertEqual(self.robot.camera_jpeg(),b"jpeg")
            self.robot._open_camera()
        self.assertEqual(len(calls),1)
        self.assertIsNone(self.robot.ns)
        self.assertIsNone(self.robot.robot)
        self.assertIsNone(self.robot.settings)

    def test_failure_is_visible_and_can_retry(self):
        def fail(**kwargs):
            raise RuntimeError("camera busy")
        module = types.SimpleNamespace(Camera=types.SimpleNamespace(instance=fail),
                                       bgr8_to_jpeg=lambda frame:b"jpeg")
        with patch.dict(sys.modules,{"jetbot":module}):
            self.robot.start_preview()
            self.robot.preview_thread.join(2)
            self.assertEqual(self.robot.preview_status()["state"],"error")
            self.assertIn("camera busy",self.robot.preview_status()["message"])
            module.Camera.instance = lambda **kwargs:Camera()
            self.robot.start_preview()
            self.robot.preview_thread.join(2)
            self.assertEqual(self.robot.preview_status()["state"],"ready")


if __name__ == "__main__":
    unittest.main()
