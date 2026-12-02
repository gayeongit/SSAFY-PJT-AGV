import unittest
from road_path import select_straight_path, limit_steer


def bands(values):
    return [dict(y0=220-i*32, y1=235-i*32,
                 blobs=[dict(x=x) for x in v]) for i, v in enumerate(values)]


class StraightPathTests(unittest.TestCase):
    def test_forks_ignore_previous_branch(self):
        for side in (-1, 1):
            self.assertEqual(select_straight_path(
                bands([[0], [0, side*.5], [0, side*.8]]),
                [0, side*.5, side*.8]), [0, 0, 0])

    def test_floor_artifact_cannot_cancel_branch(self):
        self.assertEqual(select_straight_path(
            bands([[-.5, .25], [.18, .56], [.26, .48]]),
            [.25, .18, .26]), [.25, .18, .26])

    def test_single_curve_is_followed(self):
        self.assertEqual(select_straight_path(
            bands([[.1], [.35], [.7]]), [None]*3), [.1, .35, .7])

    def test_missing_line_is_not_invented(self):
        self.assertEqual(select_straight_path(bands([[], [], []]), []),
                         [None, None, None])

    def test_parallel_edge_cannot_replace_nearby_track(self):
        selected = select_straight_path(
            bands([[.16, .8], [.43, .83], [.65, .87]]), [.16, .43, .65])
        self.assertEqual(selected[0], .16)

    def test_steering_step_and_forward_wheels(self):
        steer = limit_steer(.44, .17, .27, .05)
        self.assertAlmostEqual(steer, .21)
        self.assertGreater(.27-steer, 0)
        for speed in (.3, .22):
            for request in (-1, 1):
                value = limit_steer(request, 0, speed, .05)
                self.assertLessEqual(abs(value), .04+1e-9)
                self.assertGreaterEqual(speed-abs(value), 0)

