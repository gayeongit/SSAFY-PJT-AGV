from pathlib import Path
import unittest
from pick_approach import eligible_cube


SCAN=dict(cam_fwd_mm=98,cube_mm=40,cube_px_150=61)


class PickTrackingTests(unittest.TestCase):
    def setUp(self):
        self.ns={'SCAN':SCAN}
        core=Path(__file__).resolve().parents[1]/'vendor/pick_core.py'
        exec(core.read_text(encoding='utf-8-sig'),self.ns)

    def test_actual_floor_rejection_is_not_reintroduced_by_tracking(self):
        cube=dict(color='green',cx=162,w=36,dist=169,ok=False,why='far')
        floor=dict(color='green',cx=160,w=80,dist=20,ok=False,why='ragged+size')
        self.assertIs(self.ns['_pick_track']([floor,cube],'green',160),cube)
        self.assertIsNone(self.ns['_pick_track']([floor],'green',160))

    def test_all_shape_and_clipping_failures_stay_rejected(self):
        for reason in ('flat','ragged','size','edge','roi','far+ragged','far+edge'):
            candidate=dict(ok=False,why=reason,w=36,dist=169)
            self.assertFalse(eligible_cube(candidate,SCAN))

    def test_only_range_failures_with_consistent_size_are_allowed(self):
        self.assertTrue(eligible_cube(dict(ok=False,why='far',w=36,dist=169),SCAN))
        self.assertFalse(eligible_cube(dict(ok=False,why='far',w=150,dist=169),SCAN))
        self.assertFalse(eligible_cube(dict(ok=False,why='far',w=36,dist=500),SCAN))
