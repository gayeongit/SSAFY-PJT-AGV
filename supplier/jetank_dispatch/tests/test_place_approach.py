import threading
import unittest
from unittest.mock import Mock, patch

from hardware import JetankRobot


class PlaceApproachTests(unittest.TestCase):
    def setUp(self):
        self.r=JetankRobot('.')
        self.r.cancel=threading.Event();self.r.carry_raw=500
        self.r.ns={'PICK':{'place':{'mode':'slots'}},'move_camera':Mock()}
        self.r.wait=Mock();self.r.fresh_frame=Mock()
        self.r.verify_carried_load=Mock();self.r._place_diagnostics=Mock();self.r.log=Mock()
        self.r._release_at=Mock(return_value=True)
        self.r.confirm_road_line=Mock()
        self.moves=[]
        def pulse(left,right,duration):
            self.moves.append((left,right,duration));return duration
        self.r._base_pulse=pulse
        self.marker={'shape':'black_border'};self.pose={'pan':-60,'tilt':40}

    def good(self,n,frames,pose,debug):
        debug.update(stats={'slots':4,'occupied':0},best={'index':0})
        return 170,-100,-60,(160,150)

    def unreachable(self,n,frames,pose,debug):
        debug['slots']=[{'occupied':False,'reachable':False,'reach':200,'pan':0}]
        raise RuntimeError('unreachable')

    def test_no_correction_when_target_is_reachable(self):
        with patch('marker_target.estimate_slot_target',side_effect=self.good):
            self.assertTrue(self.r._place_estimated(self.marker,self.pose))
        self.assertFalse(self.moves)
        self.r._release_at.assert_called_once()

    def test_unreachable_free_slot_moves_remeasures_releases_and_returns(self):
        calls=[self.unreachable,self.good]
        def estimate(*args,**kwargs):return calls.pop(0)(*args,**kwargs)
        with patch('marker_target.estimate_slot_target',side_effect=estimate):
            self.assertTrue(self.r._place_estimated(self.marker,self.pose))
        self.assertEqual(len(self.moves),2)
        self.assertEqual(self.moves[0][0],self.moves[0][1])
        self.assertEqual(self.moves[1][0],-self.moves[0][0])
        self.assertLessEqual(self.moves[0][2],4)          # 11/27: budget 4 s (place.align.max_s)
        self.r.confirm_road_line.assert_called_once()

    def test_full_or_missing_border_never_moves_or_releases(self):
        for occupied in (True,None):
            def unavailable(n,frames,pose,debug):
                if occupied is not None:
                    debug['slots']=[{'occupied':True,'reachable':True,'reach':200,'pan':0}]
                raise RuntimeError('full or missing')
            with patch('marker_target.estimate_slot_target',side_effect=unavailable):
                with self.assertRaises(RuntimeError):self.r._place_estimated(self.marker,self.pose)
        self.assertFalse(self.moves)
        self.r._release_at.assert_not_called()

    def test_correction_is_bounded_and_returns_if_still_unreachable(self):
        with patch('marker_target.estimate_slot_target',side_effect=self.unreachable):
            with self.assertRaises(RuntimeError):self.r._place_estimated(self.marker,self.pose)
        forward=[m for m in self.moves if m[0]>0]
        self.assertLessEqual(len(forward),2)
        self.assertLessEqual(sum(m[2] for m in forward),4)
        self.r._release_at.assert_not_called()
        self.r.confirm_road_line.assert_called_once()

    def test_one_slot_centre_is_aligned_to_goal_angle(self):
        calls=[]
        def estimate(n,frames,pose,debug):
            calls.append(1)
            pan=-85 if len(calls)==1 else -72
            debug.update(stats={'slots':1,'occupied':0},best={'index':0,'pan':pan,'fx':-200,'fy':17 if len(calls)==1 else 65,'reach':201})
            return 190,-90,pan,(160,150)
        with patch('marker_target.estimate_slot_target',side_effect=estimate):
            self.assertTrue(self.r._place_estimated(self.marker,self.pose))
        self.assertEqual(len(calls),2)
        self.assertLess(self.moves[0][0],0)                    # centre too far back -> reverse
        self.assertEqual(self.moves[-1][0],-self.moves[0][0])   # and drive back afterwards
        self.r._release_at.assert_called_once()

    def test_sideways_far_slot_is_not_corrected(self):
        def far(n,frames,pose,debug):
            debug['slots']=[{'occupied':False,'reachable':False,'reach':232,'pan':-80,'fx':-228,'fy':40}]
            raise RuntimeError('unreachable')
        with patch('marker_target.estimate_slot_target',side_effect=far):
            with self.assertRaisesRegex(RuntimeError,'옆으로 먼'):self.r._place_estimated(self.marker,self.pose)
        self.assertFalse(self.moves)

    def test_stop_wins_over_return_motion(self):
        def pulse(left,right,duration):
            self.moves.append((left,right,duration));self.r.cancel.set();return duration
        self.r._base_pulse=pulse
        with patch('marker_target.estimate_slot_target',side_effect=self.unreachable):
            with self.assertRaises(InterruptedError):self.r._place_estimated(self.marker,self.pose)
        self.assertEqual(len(self.moves),1)
        self.r._release_at.assert_not_called()

    def test_lost_load_blocks_correction(self):
        self.r.verify_carried_load.side_effect=RuntimeError('load absent')
        with patch('marker_target.estimate_slot_target',side_effect=self.unreachable):
            with self.assertRaises(RuntimeError):self.r._place_estimated(self.marker,self.pose)
        self.assertFalse(self.moves)
