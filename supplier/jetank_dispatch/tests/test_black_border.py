import unittest
import cv2
import numpy as np
from marker_target import border_mask


class BlackBorderTests(unittest.TestCase):
    def test_rectangle_interior_and_border_exclusion(self):
        frame=np.full((240,320,3),220,np.uint8)
        cv2.rectangle(frame,(65,65),(255,160),(20,20,20),3)
        mask=border_mask(frame)
        self.assertEqual(mask[110,150],255)
        self.assertEqual(mask[65,65],0)
        self.assertEqual(mask[180,150],0)

    def test_open_path_and_round_marker_are_rejected(self):
        for shape in ('line','circle'):
            frame=np.full((240,320,3),220,np.uint8)
            if shape=='line':cv2.line(frame,(60,60),(250,160),(10,10,10),4)
            else:cv2.circle(frame,(160,110),60,(10,10,10),3)
            self.assertEqual(cv2.countNonZero(border_mask(frame)),0)
