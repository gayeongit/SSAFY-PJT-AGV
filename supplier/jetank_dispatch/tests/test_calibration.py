import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibration import validate_plane


class Calibration(unittest.TestCase):
    def test_valid_plane(self):
        validate_plane([[20,30],[200,35],[210,150],[10,160]],
                       [[-150,200],[50,200],[50,80],[-150,80]])

    def test_reject_crossed_or_degenerate(self):
        ground=[[-150,200],[50,200],[50,80],[-150,80]]
        for points in ([[20,30],[210,150],[200,35],[10,160]],
                       [[1,1],[2,2],[3,3],[4,4]],
                       [[20,30],[200,35],[200,35],[10,160]]):
            with self.assertRaises(ValueError):
                validate_plane(points,ground)

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            validate_plane([[0,0],[10,0],[10,10],[0,10]],
                           [[0,0],[float("nan"),0],[100,100],[0,100]])


if __name__ == "__main__":
    unittest.main()
