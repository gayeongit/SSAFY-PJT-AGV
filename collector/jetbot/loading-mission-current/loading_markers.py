"""Floor tags for coarse bay identification. Not a placement or wall-clearance check."""
from functools import lru_cache

import cv2
import numpy as np


# Left-to-right on the installed loading floor (not numeric ID order).
# Pair centers are from the Dec 10 aligned frames at camera ticks 618–623.
ZONE_TAGS = {1: (0, 2), 2: (2, 1), 3: (1, 3)}
REFERENCE_X = {1: (202., 493.), 2: (201., 477.), 3: (206., 459.)}
FLOOR_TILT_COMMAND = 626
FLOOR_TILT_RANGE = (617, 630)
COARSE_TOLERANCE_PX = 23.

# The JetBot's OpenCV build lacks cv2.aruco. Keep the full DICT_4X4_50
# codebook, including unused IDs, so a different tag cannot be read as ours.
_WORDS = ['1011010100110010', '0000111110011010', '0011001100101101', '1001100101000110', '0101010010011110', '0111100111001101', '1001111000101110', '1100010011110010', '1111111011011010', '1100111101010110', '1111100110010001', '0001000110100111', '0000111010110111', '0010101000001111', '0010010010110001', '0010011000111110', '0100011001100101', '0110011000000000', '0110110001011110', '0111011010101111', '1000011010001011', '1011000000101011', '1100110011010101', '1101110110000010', '1111111001000111', '1001010001110001', '1010110011100100', '1010010101010100', '0010000100100011', '0011010001101111', '0100010000010101', '0101011110110010', '1001111011001111', '1111000011001011', '0000100010101110', '0000100100101001', '0001100001110101', '0000010011111111', '0000110111110110', '0001110001011010', '0001011100011000', '0010101000101000', '0011001010001100', '0011100010110010', '0010010011101000', '0010111011101011', '0010110100111111', '0100101101100100', '0101000000101110', '0101000000010011']
_TAG_ORDER = (0, 2, 1, 3)
_CANONICAL_CORNERS = np.float32([[0, 0], [59, 0], [59, 59], [0, 59]])
_CODEBOOK = np.asarray([[int(bit) for bit in word] for word in _WORDS], dtype=np.uint8)


@lru_cache(maxsize=1024)
def _decode(code):
    cells = np.asarray(code, dtype=np.uint8).reshape(4, 4)
    variants = np.asarray([np.rot90(cells, k).ravel() for k in range(4)])
    errors = np.count_nonzero(_CODEBOOK[:, None, :] != variants, axis=2).min(axis=1)
    closest = int(errors.argmin())
    if errors[closest] > 1 or np.count_nonzero(errors == errors[closest]) != 1:
        return None
    return closest


def detect_floor_tags(frame):
    """Return unambiguous, fully visible IDs and centers in the calibrated image."""
    if frame is None or frame.shape != (360, 640, 3):
        return {}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    masks = (cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 31, 9),
             cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1])
    hits = {}
    ambiguous = set()
    for mask in masks:
        for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]:
            if not 380 <= cv2.contourArea(contour) <= 24000:
                continue
            approx = cv2.approxPolyDP(contour, .035 * cv2.arcLength(contour, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            p = approx[:, 0].astype(np.float32)
            cx, cy = center = p.mean(axis=0)
            if (not (26 < cx < 614 and 195 < cy < 348)
                    or p[:, 0].min() < 3 or p[:, 0].max() > 636 or p[:, 1].max() > 356):
                continue
            p = p[np.argsort(np.arctan2(p[:, 1] - cy, p[:, 0] - cx))]
            p = np.roll(p, -int(p.sum(axis=1).argmin()), axis=0)
            if np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).min() < 22:
                continue
            square = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(p, _CANONICAL_CORNERS), (60, 60))
            cells = np.median(square.reshape(6, 10, 6, 10)[:, 3:7, :, 3:7], axis=(1, 3))
            lo, hi = np.percentile(cells, [12, 88])
            if hi - lo < 35:
                continue
            bits = (cells > (hi + lo) / 2).astype(np.uint8)
            if bits.sum() - bits[1:-1, 1:-1].sum() > 1:
                continue
            ident = _decode(tuple(bits[1:-1, 1:-1].ravel()))
            if ident not in _TAG_ORDER:
                continue
            if ident in hits and np.linalg.norm(center - hits[ident]) >= 13:
                ambiguous.add(ident)
            hits.setdefault(ident, center)
    return {ident: tuple(map(float, center)) for ident, center in hits.items() if ident not in ambiguous}


def bay_observation(tags, target):
    """Choose an adjacent known pair and return a coarse movement observation."""
    if target not in ZONE_TAGS:
        return None
    ordered = [tags[i][0] for i in _TAG_ORDER if i in tags]
    if any(b <= a for a, b in zip(ordered, ordered[1:])):
        return None
    pairs = {}
    for zone, (left, right) in ZONE_TAGS.items():
        if left not in tags or right not in tags:
            continue
        (x0,y0), (x1,y1) = tags[left], tags[right]
        if not (160. <= x1-x0 <= 345. and abs(y1-y0) <= 55.):
            continue
        base0, base1 = REFERENCE_X[zone]
        if abs((x0-base0)-(x1-base1)) > 53.:
            continue
        pairs[zone] = ((x0,y0), (x1,y1))
    if not pairs:
        # At the lower screen edge in the approach from 1 to 2, tag 2
        # can be clipped while 0 and 1 are both intact. Their wide spacing
        # corroborates a coarse move, but never identifies a target bay.
        sparse=(0,1)
        if not all(i in tags for i in sparse):
            return None
        shared=[i for i in sparse if i in ZONE_TAGS[target]]
        (x0,y0), (x1,y1) = map(tags.__getitem__,sparse)
        if len(shared)!=1 or not (430.<=x1-x0<=530. and abs(y1-y0)<=62.):
            return None
        anchor=shared[0]
        error=tags[anchor][0]-REFERENCE_X[target][ZONE_TAGS[target].index(anchor)]
        if abs(error)<33.:
            return None
        return dict(zone=0,pair=sparse,ids=sorted(tags),anchors=tags,cx=(x0+x1)/2,
                    bottom=(y0+y1)/2,error_px=error,stability_coordinates=(0,x0,x1,y0,y1))
    # If both sides imply different directions and the requested pair is
    # unreadable, do not guess. The existing wall/symbol detector can take over.
    if target not in pairs and min(pairs) < target < max(pairs):
        return None
    zone = min(pairs, key=lambda z: abs(z-target))
    (x0,y0), (x1,y1) = pairs[zone]
    error = (x0+x1-sum(REFERENCE_X[zone]))/2 if zone == target else (36. if target > zone else -36.)
    return dict(zone=zone, pair=ZONE_TAGS[zone], ids=sorted(tags), anchors=tags,
                cx=(x0+x1)/2, bottom=(y0+y1)/2, error_px=error,
                stability_coordinates=(zone, x0, x1, y0, y1))


def confirm_bay(frame, target):
    tags = detect_floor_tags(frame)
    observation = bay_observation(tags, target)
    return dict(ids=sorted(tags), expected=list(ZONE_TAGS[target]),
                matched=bool(observation and observation['zone'] == target and
                             abs(observation['error_px']) <= COARSE_TOLERANCE_PX))
