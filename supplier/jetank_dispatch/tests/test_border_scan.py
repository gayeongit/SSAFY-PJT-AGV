from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from hardware import JetankRobot


class BorderScanTests(unittest.TestCase):
    def test_unreachable_pose_is_skipped_and_scan_avoids_60_degrees(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=JetankRobot(directory)
            robot.settings={'physical_heading':'clockwise'}
            robot.check=lambda:None
            robot.wait=lambda duration:None
            robot.home=lambda:None
            robot.cv2,robot.np=cv2,np
            stopped=[];poses=[];messages=[]
            robot.ttl=types.SimpleNamespace(servoStop=lambda sid:stopped.append(sid))
            position=[0,40]
            def move(pan,tilt):
                poses.append((pan,tilt));position[:]=[pan,tilt]
                if (pan,tilt)==(-85,40):
                    raise RuntimeError("팬/틸트 도착 시간 초과: 틸트")
            def frame():
                image=np.full((240,320,3),220,np.uint8)
                if position[0]<0:cv2.rectangle(image,(65,65),(255,160),(20,20,20),3)
                return image
            robot.fresh_frame=frame
            robot.preview_pose=lambda:dict(pan=position[0],tilt=position[1],width=320,height=240)
            robot.ns={'move_camera':move,'pixel_azimuth':lambda *a:0}
            with patch('marker_target.estimate_target',return_value=(170,-125,-85,(150,110))):
                marker=robot.scan_border(messages.append)
            self.assertEqual(marker['shape'],'black_border')
            self.assertEqual(stopped,[1,5])
            self.assertTrue(any('건너뜀' in message for message in messages))
            self.assertTrue(all(tilt<=50 for pan,tilt in poses))
            self.assertTrue(all(pan<0 for pan,tilt in poses))

    def test_each_direction_only_scans_its_assigned_side(self):
        for heading,sign in [('clockwise',-1),('counterclockwise',1)]:
            for visible in (True,False):
                with self.subTest(heading=heading,visible=visible), tempfile.TemporaryDirectory() as directory:
                    robot=JetankRobot(directory)
                    robot.settings={'physical_heading':heading}
                    robot.check=lambda:None
                    robot.wait=lambda duration:None
                    robot.home=lambda:None
                    robot.cv2,robot.np=cv2,np
                    poses=[];position=[0,40];messages=[]
                    def move(pan,tilt):
                        poses.append((pan,tilt));position[:]=[pan,tilt]
                    def frame():
                        image=np.full((240,320,3),220,np.uint8)
                        # A border on the opposite side must never be selected.
                        if visible or position[0]*sign<0:
                            cv2.rectangle(image,(65,65),(255,160),(20,20,20),3)
                        return image
                    robot.fresh_frame=frame
                    robot.preview_pose=lambda:dict(pan=position[0],tilt=position[1],width=320,height=240)
                    robot.ns={'move_camera':move,'pixel_azimuth':lambda *a:0}
                    with patch('marker_target.estimate_target',return_value=(170,-125,sign*85,(150,110))):
                        if visible:
                            marker=robot.scan_border(messages.append)
                            self.assertGreater(marker['pose']['pan']*sign,0)
                        else:
                            with self.assertRaisesRegex(RuntimeError,'반대쪽은 탐색하지 않습니다'):
                                robot.scan_border(messages.append)
                    self.assertTrue(poses)
                    self.assertTrue(all(pan*sign>0 for pan,tilt in poses))
