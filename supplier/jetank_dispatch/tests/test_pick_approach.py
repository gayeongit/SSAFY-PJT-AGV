import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from hardware import JetankRobot
from pick_approach import DEFAULTS, next_motion, return_commands, same_road_pose, scan_order


class ApproachTests(unittest.TestCase):
    def test_forward_reverse_only_and_unreachable_side_is_rejected(self):
        self.assertEqual(next_motion(232,-48,DEFAULTS)[:3],('move',.22,.22))
        self.assertEqual(next_motion(120,-85,DEFAULTS)[:3],('move',-.22,-.22))
        with self.assertRaisesRegex(RuntimeError,'전후진만으로'):
            next_motion(240,-85,DEFAULTS)
        self.assertEqual(next_motion(240,0,DEFAULTS)[:3],('move',.22,.22))
        self.assertEqual(next_motion(120,0,DEFAULTS)[:3],('move',-.22,-.22))
        self.assertIsNone(next_motion(175,0,DEFAULTS))

    def test_unknown_or_extreme_distance_cannot_move(self):
        for reach in (None,float('nan'),50,500):
            with self.assertRaises(RuntimeError):next_motion(reach,0,DEFAULTS)

    def test_large_errors_use_larger_bounded_steps(self):
        for near,far in [(205,280),(140,90)]:
            a=next_motion(near,0,DEFAULTS);b=next_motion(far,0,DEFAULTS)
            self.assertGreater(b[3],a[3])
            self.assertLessEqual(b[3],DEFAULTS['move_pulse_max_s'])
        for bearing in (-60,-48,0,48,60):
            motion=next_motion(230,bearing,DEFAULTS)
            self.assertEqual(motion[1],motion[2])

    def test_scan_looks_at_outer_side_first(self):
        self.assertEqual(scan_order('clockwise',{})[0],'left_deg')
        self.assertEqual(scan_order('counterclockwise',{})[0],'right_deg')
        self.assertEqual(sorted(scan_order('clockwise',{})),['center_deg','left_deg','right_deg'])
        self.assertEqual(scan_order('clockwise',{'first_side':{'clockwise':'right_deg'}})[0],'right_deg')

    def test_first_grasp_beyond_185_moves_closer_first(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=JetankRobot(directory)
            robot.log=lambda *a:None
            moved=[]
            robot.go=lambda *a:moved.append(a)
            def ns(limit):
                return {'SCAN':{'tilt':40},'PICK':{'reach_max_mm':210,'base_approach':{'enabled':True,'target_max_mm':limit},'grasp_x_cap':200},
                        'grasp_target':lambda info:(info['reach'],-125,0,info['reach'],'t'),
                        'reachable':lambda x,y:140<=x<=200}
            robot.ns=ns(185)
            self.assertEqual(robot._pick_once({'reach':193,'pan':-45}),'out_of_reach')
            robot.ns=ns(200)
            robot.ns['move_camera']=lambda *a:(_ for _ in ()).throw(RuntimeError('reached grasp'))
            with self.assertRaisesRegex(RuntimeError,'reached grasp'):
                robot._pick_once({'reach':193,'pan':-45})
            self.assertEqual(moved,[])

    def test_return_reverses_order_and_wheel_signs(self):
        self.assertEqual(return_commands([(-.15,.15,.16),(.15,.15,.12)]),
                         [(-.15,-.15,.12),(.15,-.15,.16)])

    def test_visual_return_requires_matching_position(self):
        image=np.random.RandomState(17).randint(0,256,(240,320,3)).astype(np.uint8)
        self.assertTrue(same_road_pose(image,image)[0])
        shifted=cv2.warpAffine(image,np.float32([[1,0,20],[0,1,0]]),(320,240))
        self.assertFalse(same_road_pose(image,shifted)[0])
        self.assertFalse(same_road_pose(np.zeros_like(image),np.zeros_like(image))[0])

    def robot(self,directory,measurements):
        robot=JetankRobot(directory)
        robot.cancel=threading.Event()
        robot.home=lambda:None
        robot.fresh_frame=lambda:np.zeros((240,320,3),np.uint8)
        robot.cv2=types.SimpleNamespace(imwrite=lambda *a:True)
        robot.log=lambda *a:None
        robot._approach_note=lambda *a,**k:None
        def grasp(info):robot.carry_raw=370;return 'picked'
        robot._pick_once=grasp
        robot.pulses=[]
        def pulse(l,r,d):robot.pulses.append((l,r,d));return d
        robot._base_pulse=pulse
        robot.go=lambda *a:None
        robot.pick_road_reference=np.zeros((240,320,3),np.uint8)
        def reaim(info):
            if not measurements:return False
            reach,pan=measurements.pop(0);info.update(reach_mm=reach,pan=pan);return True
        robot.ns={'PICK':{'home_x':100,'home_y':0,'reach_max_mm':200,'x_near':140,'grasp_x_cap':200},
                  'ARM':{'x':100,'y':0},'_reaim':reaim,'reach_from_info':lambda info:info['reach_mm'],
                  'grasp_target':lambda info:(info['reach_mm'],-125,0,info['reach_mm'],'test'),
                  'reachable':lambda x,y:140<=x<=200,'arm_safe':lambda x,y:(x,y),
                  'pan_limits':lambda:(-90,95),'V':{},
                  'lv':types.SimpleNamespace(analyze=lambda *a:{'map_ratio':1,'line_found':[True]*3})}
        return robot

    def test_pulse_keeps_camera_pose_and_stops_on_cancellation(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=JetankRobot(directory)
            robot.cancel=threading.Event()
            commands=[]
            robot.robot=types.SimpleNamespace(set_motors=lambda l,r:commands.append((l,r)),
                                              stop=lambda:commands.append('stop'))
            def unexpected_home():raise AssertionError('카메라를 정면으로 돌리면 안 됨')
            robot.home=unexpected_home
            def cancel(duration):raise InterruptedError('stop')
            robot.wait=cancel
            with self.assertRaises(InterruptedError):robot._base_pulse(.15,.15,.12)
            self.assertEqual(commands,[(.15,.15),'stop'])

    def test_remeasure_pick_and_return_before_success(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(230,-20),(220,0),(175,0)])
            with patch('hardware.same_road_pose',return_value=(True,{})):
                self.assertEqual(robot._adjust_range_and_pick({},Path(directory)),'picked')
            self.assertEqual(robot.pulses[2:],return_commands(robot.pulses[:2]))

    def test_lost_target_returns_to_line(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(230,0)])
            self.assertEqual(robot._adjust_range_and_pick({},Path(directory)),'missed')
            self.assertEqual(robot.pulses[1:],return_commands(robot.pulses[:1]))

    def test_return_without_line_stops_the_job(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(220,0),(175,0)])
            robot.ns['lv']=types.SimpleNamespace(analyze=lambda *a:{'map_ratio':1,'line_found':[False,False,True]})
            with self.assertRaisesRegex(RuntimeError,'주행선'):
                robot._adjust_range_and_pick({},Path(directory))

    def test_move_budget_is_bounded_and_attempt_returns(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(230,0)]*30)
            self.assertEqual(robot._adjust_range_and_pick({},Path(directory)),'missed')
            outward=[p for p in robot.pulses if p[0]>0]
            self.assertLessEqual(sum(p[2] for p in outward),DEFAULTS['max_move_s']+1e-9)
            self.assertEqual(robot.pulses[len(outward):],return_commands(outward))

    def test_194_mm_is_picked_without_more_forward_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(230,0),(194,0)])
            with patch('hardware.same_road_pose',return_value=(True,{})):
                self.assertEqual(robot._adjust_range_and_pick({},Path(directory)),'picked')
            self.assertEqual(len(robot.pulses),2)

    def test_empty_grasp_returns_to_line_and_reports_missed(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(230,0),(194,0)])
            robot._pick_once=lambda info:'missed'
            self.assertEqual(robot._adjust_range_and_pick({},Path(directory)),'missed')
            self.assertEqual(robot.pulses[1:],return_commands(robot.pulses[:1]))

    def test_second_grasp_after_empty_first_one(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(230,0),(194,0),(190,0),(190,0)])
            results=['missed','picked']
            calls=[]
            def grasp(info):
                calls.append(info['reach_mm']);r=results.pop(0)
                if r=='picked':robot.carry_raw=370
                return r
            robot._pick_once=grasp
            with patch('hardware.same_road_pose',return_value=(True,{})):
                self.assertEqual(robot._adjust_range_and_pick({},Path(directory)),'picked')
            self.assertEqual(calls,[194,190])
            self.assertEqual(robot.pulses[1:],return_commands(robot.pulses[:1]))

    def test_never_more_than_two_grasps(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(194,0)]*10)
            calls=[]
            robot._pick_once=lambda info:calls.append(1) or 'missed'
            self.assertEqual(robot._adjust_range_and_pick({},Path(directory)),'missed')
            self.assertEqual(len(calls),2)
            robot=self.robot(directory,[(194,0)]*10)
            calls.clear()
            robot._pick_once=lambda info:calls.append(1) or 'missed'
            self.assertEqual(robot._adjust_range_and_pick({},Path(directory),grasps=1),'missed')
            self.assertEqual(len(calls),1)

    def test_first_recheck_miss_keeps_initial_aim(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[])
            calls=[]
            def reaim(info):
                calls.append(1)
                if len(calls)==1:return False          # flaky single frame right after the aim
                info.update(reach_mm=190,pan=0);return True
            robot.ns['_reaim']=reaim
            with patch('hardware.same_road_pose',return_value=(True,{})):
                self.assertEqual(robot._adjust_range_and_pick({'reach_mm':206,'pan':0},Path(directory)),'picked')

    def test_later_recheck_is_retried_once(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(230,0)])
            seq=[False,True]
            def reaim(info):
                if robot.pulses and seq:
                    ok=seq.pop(0)
                    if ok:info.update(reach_mm=190,pan=0)
                    return ok
                info.update(reach_mm=230,pan=0);return True
            robot.ns['_reaim']=reaim
            with patch('hardware.same_road_pose',return_value=(True,{})):
                self.assertEqual(robot._adjust_range_and_pick({},Path(directory)),'picked')

    def test_side_target_is_skipped_without_moving(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=self.robot(directory,[(240,-85)])
            self.assertEqual(robot._adjust_range_and_pick({},Path(directory)),'missed')
            self.assertEqual(robot.pulses,[])

    def test_one_computed_move_with_measured_speed(self):
        settings=dict(DEFAULTS,move_mm_per_s=22,max_move_s=6)
        kind,left,right,duration=next_motion(232,-48,settings)
        self.assertEqual((kind,left,right),('move',.22,.22))
        self.assertAlmostEqual(duration,53.6/22,delta=.15)
        self.assertGreater(duration,DEFAULTS['move_pulse_max_s'])
        self.assertLessEqual(next_motion(400*.85,0,settings)[3],6)
