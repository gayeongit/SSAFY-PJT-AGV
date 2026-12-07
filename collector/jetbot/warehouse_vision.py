"""Locate a single dark, outlined warehouse square on a light surface."""
import math

import cv2
import numpy as np


def _quadrilateral(contour):
    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, .018 * perimeter, True)
    if len(polygon) != 4 or not cv2.isContourConvex(polygon):
        return None
    area = cv2.contourArea(polygon)
    if area <= 0 or abs(cv2.contourArea(contour) - area) > .09 * area:
        return None
    points = polygon.reshape(4, 2).astype(np.float32)
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.sqrt((edges * edges).sum(axis=1))
    if lengths.min() < max(9., .22 * lengths.max()):
        return None
    unit = edges / lengths[:, None]
    if np.max(np.abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1))) > .93:
        return None
    return points


def _center(points):
    # The physical center projects to the intersection of the two diagonals.
    d, e = points[2] - points[0], points[3] - points[1]
    v = points[1] - points[0]
    determinant = d[0] * e[1] - d[1] * e[0]
    t = (v[0] * e[1] - v[1] * e[0]) / determinant
    return points[0] + t * d


def _light_outside_each_edge(points, center, dark, light):
    # Follow short paths outward across the inner boundary. A dark band
    # followed by light paper confirms the border even when a tape tail or
    # adjacent shadow merges its outer contour with the rest of the scene.
    height, width = dark.shape
    along = np.linspace(.12, .88, 16)[:, None, None]
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        e = b - a
        normal = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        radius = np.dot((a + b) / 2. - center, normal)
        if radius < 0:
            normal = -normal
        offsets = np.arange(max(7, int(.65 * abs(radius))))[None, :, None]
        pixels = np.rint(a + along * e + offsets * normal).astype(np.int32)
        x, y = pixels[:, :, 0], pixels[:, :, 1]
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y = np.clip(x, 0, width-1), np.clip(y, 0, height-1)
        stripe = valid & dark[y, x]
        first = np.argmax(stripe, axis=1)
        # Corners, shadows, and nearby cubes may cover part of a side.
        # Every side must still show the transition at most sample points.
        nearby = np.any(stripe[:, :max(5, int(.12 * abs(radius)))], axis=1)
        beyond = offsets[0, :, 0][None, :] > first[:, None]
        outside = np.any(valid & beyond & light[y, x], axis=1)
        if np.count_nonzero(nearby & outside) < 10:
            return False
    return True


def detect_warehouse(frame):
    """Return normalized center and cyclic corners, original image aspect and framing metrics.

    A partial border, no matching border, or multiple matching borders yield
    None. Coordinates and area describe the image, not distance or arm reach.
    """
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
            or frame.shape[2] != 3 or min(frame.shape[:2]) < 40):
        return None
    h, w = frame.shape[:2]
    image_aspect = w / float(h)
    if max(w, h) > 800:
        scale = 800. / max(w, h)
        frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark_limit = min(145, max(48, int(otsu)))
    dark = ((gray <= dark_limit) & ((saturation <= 90) | (gray < 30))).astype(np.uint8) * 255
    mask = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-2:]
    if hierarchy is None:
        return None

    light = (gray >= max(100, dark_limit + 20)) & (saturation <= 82)
    result = None
    for i, hole in enumerate(contours):
        if hierarchy[0, i, 3] < 0:
            continue
        fraction = cv2.contourArea(hole) / (w * h)
        if not .006 <= fraction <= .92:
            continue
        x, y, width, height = cv2.boundingRect(hole)
        if x < 2 or y < 2 or x + width > w - 2 or y + height > h - 2:
            continue
        inner = _quadrilateral(hole)
        if inner is None:
            continue
        center = _center(inner)
        interior = np.zeros((height, width), np.uint8)
        crop_points = np.rint(center + .93 * (inner - center) - [x, y]).astype(np.int32)
        cv2.fillConvexPoly(interior, crop_points, 255)
        selected = interior != 0
        if np.count_nonzero(light[y:y+height, x:x+width] & selected) < .73 * np.count_nonzero(selected):
            continue
        if not _light_outside_each_edge(inner, center, dark != 0, light):
            continue
        if result is not None:
            return None
        cx, cy = float(center[0]) / w, float(center[1]) / h
        centering = max(0., 1. - math.hypot(cx - .5, cy - .5) / math.sqrt(.5))
        size = min(1., math.sqrt(fraction / .45))
        clear_margin = min(x / float(w), y / float(h),
                           (w - x - width) / float(w), (h - y - height) / float(h))
        result = dict(center=[cx, cy], corners=(inner / [w, h]).tolist(), area_fraction=fraction,
                      image_aspect=image_aspect,
                      well_framed=(abs(cx - .5) <= .16 and abs(cy - .5) <= .18
                                   and fraction >= .075 and clear_margin >= .025),
                      score=.65 * centering + .35 * size)
    return result
