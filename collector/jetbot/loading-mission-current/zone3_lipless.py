"""Register the approved zone-3 lower cube against the stationary wall."""
import cv2
import numpy as np

from lipless_zone2 import Pad, patch_motion, project_floor
from loading_vision import red_boxes, register
from stack_zone1 import layer_cube_profile


BANKS = (
    ((37, 38, 75, 58), (65, 98, 80, 68), (92, 155, 82, 52), (42, 182, 92, 62)),
    ((490, 32, 80, 60), (546, 68, 65, 67), (519, 111, 82, 60), (468, 139, 66, 57), (455, 277, 88, 62)),
)


class FloorSupport:
    """Require both wall sides and the lower cube's front, never the moving jaws."""

    def __init__(self, camera, reference, config):
        if reference is None or reference.shape != (360, 640, 3):
            raise ValueError('3번 1층 기준 사진이 없습니다.')
        uv, _ = project_floor(camera, config['wall_landmarks_px'])
        self.pad = Pad(camera, uv)
        self.reference = reference
        self.marks = np.asarray(config['support_landmarks_px'], float)
        self.fit = layer_cube_profile(self.marks, self.pad)
        if self.fit is None or self.fit['tilt_deg'] > 8.:
            raise ValueError('3번 1층 큐브 윗면을 읽을 수 없습니다.')
        self.wall_corners = np.asarray(config['wall_landmarks_px'], float)
        left = max(self.marks[0, 0], self.marks[3, 0])
        right = min(self.marks[1, 0], self.marks[2, 0])
        seam = max(self.marks[:2, 1])
        bottom = min(self.marks[2:4, 1])
        self.roi = (left + 17, seam + 9, right - 17, bottom - 7)

    def wall(self, frame, radius=18):
        shifts = [register(self.reference, frame, boxes, radius) for boxes in BANKS]
        if any(x is None for x in shifts) or np.max(np.abs(shifts[0]-shifts[1])) > 4.5:
            return None
        return np.mean(shifts, axis=0)

    def static(self, frame, radius=18, lower_tolerance=3.4):
        shift = self.wall(frame, radius)
        lower = patch_motion(self.reference, frame, self.roi)
        if shift is None or lower is None or np.max(np.abs(lower-shift)) > lower_tolerance:
            return None
        return dict(cx=float(shift[0]), bottom=float(shift[1]), wall=shift.tolist(),
                    support_motion=(lower-shift).tolist())

    def observe(self, frame, radius=18, lower_tolerance=3.4):
        fixed = self.static(frame, radius, lower_tolerance)
        if fixed is None:
            return None
        shift = np.asarray(fixed['wall'])
        bottom = np.mean(self.marks[2:4], axis=0) + shift
        cubes = [b for b in red_boxes(frame) if abs(b['cx']-bottom[0]) < 12. and
                 abs(b['bottom']-bottom[1]) < 7. and 96 <= b['width'] <= 144]
        if len(cubes) != 1:
            return None
        return dict(fixed,box=cubes[0])


class TwoLayerSupport(FloorSupport):
    """Track the two supporting cubes separately during a third-layer placement."""

    def __init__(self, camera, reference, config):
        lower = dict(config, support_landmarks_px=config['layer1_landmarks_px'])
        super().__init__(camera, reference, lower)
        top_marks = np.asarray(config['layer2_landmarks_px'], float)
        top_fit = layer_cube_profile(top_marks, self.pad)
        if top_fit is None or top_fit['tilt_deg'] > 8.:
            raise ValueError('3번 2층의 받침면 위치를 확인하지 못했습니다.')
        self.floor_cube = self.fit
        self.fit = top_fit
        self.top_marks = top_marks
        x0 = max(top_marks[0, 0], top_marks[3, 0])
        x1 = min(top_marks[1, 0], top_marks[2, 0])
        y0 = max(top_marks[0, 1], top_marks[1, 1])
        y1 = min(top_marks[2, 1], top_marks[3, 1])
        self.middle_roi = (x0 + 18, y0 + 12, x1 - 17, y1 - 12)

    def static(self, frame, radius=18, lower_tolerance=3.4):
        fixed = super().static(frame, radius, lower_tolerance)
        if fixed is None:
            return None
        move = patch_motion(self.reference, frame, self.middle_roi)
        if move is None:
            return None
        middle = move - np.asarray(fixed['wall'])
        if np.max(np.abs(middle)) > lower_tolerance:
            return None
        return dict(fixed, middle_motion=middle.tolist())
