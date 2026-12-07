"""Blue/red/green cube detection from color blobs (drop-in for cube_detector.detect_cubes).

Strongly saturated cube colors separate from the floor, the dark line tape and
white surroundings by color alone, so each cube is a connected color region.
Every cube of every color is reported, a single visible face is enough, and
the work is a few OpenCV calls on a half-size image instead of line geometry.
"""
import cv2
import numpy as np

COLORS = (('blue', '파란 큐브'), ('red', '빨간 큐브'), ('green', '초록 큐브'))

# HSV ranges (OpenCV hue 0..180). Same bounds as cube_detector.color_masks so
# results stay comparable; tune here for the room lighting.
MIN_SAT, MIN_VAL = 70, 45
HUE_RANGES = {
    'blue': ((90, 135),),
    'red': ((0, 10), (170, 180)),
    'green': ((39, 89),),
}

PROCESS_SCALE = 0.5        # detect on 320x180, report in full-frame pixels
MIN_AREA_RATIO = 0.001     # of the frame: about 15x15 px at 640x360
MAX_AREA_RATIO = 0.28      # same upper bound as the multi-face detector
MIN_FILL = 0.45            # blob pixels / bounding box; rejects thin streaks
SINGLE_ASPECT_MAX = 1.7    # wider (or taller) blobs are treated as touching cubes
NOMINAL_ASPECT = 1.2       # typical width/height of one cube seen by the camera
FACE_SPLIT_MIN_SHARE = 0.15
FACE_SPLIT_MIN_DELTA = 18  # brightness gap between two visible faces


def color_masks(hsv):
    masks = {}
    for color, ranges in HUE_RANGES.items():
        mask = None
        for lo, hi in ranges:
            part = cv2.inRange(hsv, np.array((lo, MIN_SAT, MIN_VAL), np.uint8),
                               np.array((hi, 255, 255), np.uint8))
            mask = part if mask is None else cv2.bitwise_or(mask, part)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        masks[color] = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return masks


def split_touching(mask, x, y, w, h, count):
    """Cut a merged blob along its long axis at the thinnest points near equal spacing."""
    region = mask[y:y+h, x:x+w] > 0
    horizontal = w >= h
    profile = region.sum(axis=0 if horizontal else 1).astype(np.float32)
    profile = np.convolve(profile, np.ones(3, np.float32) / 3, mode='same')
    length = len(profile)
    cuts, window = [0], max(1, int(length / count * 0.2))
    for k in range(1, count):
        guess = int(round(length * k / count))
        lo, hi = max(cuts[-1] + 1, guess - window), min(length - 1, guess + window)
        cuts.append(lo + int(np.argmin(profile[lo:hi+1])) if lo <= hi else guess)
    cuts.append(length)
    pieces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        part = region[:, a:b] if horizontal else region[a:b, :]
        ys, xs = np.nonzero(part)
        if len(xs) == 0:
            continue
        ox, oy = (x + a, y) if horizontal else (x, y + a)
        # Plain ints: numpy scalars would break json.dumps in app.py.
        pieces.append((int(ox + xs.min()), int(oy + ys.min()), int(xs.max() - xs.min() + 1),
                       int(ys.max() - ys.min() + 1), int(len(xs))))
    return pieces


def estimate_faces(values):
    """Count visible faces (1..3) from brightness groups; lit faces differ in brightness."""
    faces, group, total = 1, values, len(values)
    while faces < 3 and len(group) >= 20:
        threshold, _ = cv2.threshold(group.reshape(-1, 1), 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark, bright = group[group <= threshold], group[group > threshold]
        if min(len(dark), len(bright)) < total * FACE_SPLIT_MIN_SHARE:
            break
        if float(bright.mean()) - float(dark.mean()) < FACE_SPLIT_MIN_DELTA:
            break
        faces += 1
        group = dark if len(dark) > len(bright) else bright
    return faces


def detect_cubes(frame):
    full_h, full_w = frame.shape[:2]
    small = cv2.resize(frame, (int(full_w * PROCESS_SCALE), int(full_h * PROCESS_SCALE)),
                       interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    height, width = small.shape[:2]
    min_area, max_area = width * height * MIN_AREA_RATIO, width * height * MAX_AREA_RATIO
    up = 1.0 / PROCESS_SCALE
    output = []
    masks = color_masks(hsv)
    for color, label in COLORS:
        mask = masks[color]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        found = []
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if not min_area <= area <= max_area * 2 or area < MIN_FILL * w * h:
                continue
            aspect = max(w, h) / float(min(w, h))
            pieces = [(x, y, w, h, area)]
            if aspect > SINGLE_ASPECT_MAX:
                component = np.where(labels == i, 255, 0).astype(np.uint8)
                pieces = split_touching(component, x, y, w, h,
                                        max(2, int(round(aspect / NOMINAL_ASPECT))))
            for px, py, pw, ph, parea in pieces:
                if not min_area <= parea <= max_area or parea < MIN_FILL * pw * ph:
                    continue
                inside = (labels[py:py+ph, px:px+pw] == i)
                values = hsv[py:py+ph, px:px+pw, 2][inside]
                fx, fy, fw, fh = (int(round(v * up)) for v in (px, py, pw, ph))
                found.append(dict(
                    color=color, label=label, x=fx, y=fy, width=fw, height=fh,
                    cx=round(fx + fw / 2., 1), cy=round(fy + fh / 2., 1),
                    area=round(parea * up * up, 1), geometry='blob',
                    visible_faces=estimate_faces(values), split=len(pieces) > 1,
                    clipped=bool(px <= 0 or py <= 0 or px + pw >= width or py + ph >= height)))
        # Largest first: app.py treats the first blue entry as the primary target.
        output.extend(sorted(found, key=lambda item: -item['area']))
    return output
