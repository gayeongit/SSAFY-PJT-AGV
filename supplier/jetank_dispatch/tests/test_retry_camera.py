import threading
from unittest import TestCase
from unittest.mock import Mock, patch

from hardware import JetankRobot


class RetryCameraTests(TestCase):
    def robot(self, result):
        robot=JetankRobot('.')
        robot.cancel=threading.Event()
        robot.wait=Mock()
        robot.snapshot=Mock()
        robot._pick_note=Mock()
        camera={'pan':-60,'tilt':40}
        grip=Mock()
        grip.poll.return_value=result
        def move_camera(pan,tilt):camera.update(pan=pan,tilt=tilt)
        robot.ns={
            'ARM':{'x':140,'y':-100},
            'CFG':{'drive_pose':{'arm_x':100,'arm_y':20,'pan':0,'tilt':10}},
            'PICK':{'reach_max_mm':210,'grasp_x_cap':200,'base_approach':{'target_max_mm':185}},
            'SCAN':{'tilt':40},
            'grasp_target':lambda info:(150,-115,-3,150,None),
            'reachable':lambda x,y:True,
            'move_camera':move_camera,
            'Gripper':lambda:grip,
            '_approach':lambda x,y:[(x,y)],
            'set_pan':lambda pan:camera.update(pan=pan),
            'set_tilt':lambda tilt:camera.update(tilt=tilt),
            'wait_camera_pose':Mock()}
        robot.go=lambda x,y:robot.ns['ARM'].update(x=x,y=y)
        return robot,camera,grip

    def test_empty_or_unconfirmed_grasp_retracts_without_front_camera_reset(self):
        for result in ('empty',None):
            with self.subTest(result=result):
                robot,camera,grip=self.robot(result)
                original_home=robot.home
                robot.home=Mock(side_effect=AssertionError('No front reset between attempts'))
                with patch('hardware.time.monotonic',side_effect=[0,0,3]):
                    self.assertEqual(robot._pick_once({'pan':-60}),'missed')
                self.assertEqual(camera,{'pan':-63,'tilt':40})
                self.assertEqual(robot.ns['ARM'],{'x':100,'y':20})
                self.assertFalse(robot.drive_ready)
                self.assertFalse(robot.uncertain)
                robot.home.assert_not_called()
                self.assertEqual(grip.open.call_count,2)
                # The final road return still restores the normal camera pose.
                original_home()
                self.assertEqual(camera,{'pan':0,'tilt':10})
                self.assertTrue(robot.drive_ready)

    def test_repeated_empty_attempts_keep_the_target_view(self):
        robot,camera,grip=self.robot('empty')
        robot.home=Mock(side_effect=AssertionError('No front reset'))
        for _ in range(2):
            self.assertEqual(robot._pick_once({'pan':-60}),'missed')
            self.assertEqual(camera,{'pan':-63,'tilt':40})
        self.assertEqual(grip.close.call_count,2)
        robot.home.assert_not_called()
