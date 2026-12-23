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
MAX_BORDER_ERRORS = 2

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


def _bottom_border_tag(gray, contour):
    """Recover only the outside border. All sixteen code cells must be in frame."""
    hull = cv2.convexHull(contour)
    quad = cv2.approxPolyDP(hull, .035 * cv2.arcLength(hull, True), True)
    if len(quad) != 4:
        return None
    p = quad[:, 0].astype(np.float32)
    p = p[np.argsort(p[:, 1])]
    top = p[:2][np.argsort(p[:2, 0])]
    base = p[2:][np.argsort(p[2:, 0])]
    width = top[1, 0] - top[0, 0]
    sides = base - top
    if (not 30 <= width <= 110 or base[:, 1].min() < gray.shape[0]-4
            or sides[:, 1].min() < .48*width or sides[:, 1].max() > 1.2*width
            or abs(top[1, 1]-top[0, 1]) > .25*width
            or np.max(np.abs(sides[:, 0])) > .6*width
            or p[:, 0].min() < 3 or p[:, 0].max() > 636):
        return None
    # Extrapolate along the measured sides. Search at most one border cell.
    matches = {}
    for extra in range(0, int(width/6)+1, 2):
        height = sides[:, 1].max()+extra
        bottom = top + sides*(height/sides[:, 1:2])
        corners = np.vstack((top, bottom[::-1]))
        mapping = cv2.getPerspectiveTransform(_CANONICAL_CORNERS, corners)
        last = cv2.perspectiveTransform(np.float32([[[13,46],[46,46]]]), mapping)
        if last[:, :, 1].max() >= gray.shape[0]-1:
            break
        square = cv2.warpPerspective(gray, mapping, (60,60),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        # Ignore the cropped border row entirely, including any warp padding.
        cells = np.median(square.reshape(6,10,6,10)[:5,3:7,:,3:7], axis=(1,3))
        rim = np.r_[cells[0], cells[1:,0], cells[1:,-1]]
        core = cells[1:,1:-1]
        contrast = core.max()-np.median(rim)
        threshold = core.max()-contrast/2
        if (contrast < 35 or np.count_nonzero(rim >= threshold) > MAX_BORDER_ERRORS
                or np.min(abs(core-threshold)) < .15*contrast):
            continue
        bits = (core > threshold).astype(np.uint8)
        ident = _decode(tuple(bits.ravel()))
        if ident not in _TAG_ORDER or not any(np.array_equal(np.rot90(bits,k).ravel(), _CODEBOOK[ident])
                                              for k in range(4)):
            continue
        matches.setdefault(ident, []).append(corners.mean(axis=0))
    if len(matches) != 1:
        return None
    ident, centers = next(iter(matches.items()))
    return ident, np.median(centers, axis=0)


def detect_floor_tags(frame, *, zone=None, at_release=False):
    """Keep the primary readings and retry a missing bay pair on the same frame."""
    if frame is None or frame.shape != (360, 640, 3):
        return {}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    def adaptive(size):
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, size, 9)
    hits = {}
    ambiguous = set()
    clipped = []
    masks = (adaptive(31), cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1])
    _read_masks(gray, masks, hits, ambiguous, clipped)
    primary = _resolve_tags(gray, hits, ambiguous, clipped, at_release)
    pairs = (ZONE_TAGS[zone],) if zone is not None else ZONE_TAGS.values()
    if any(left in primary and right in primary for left, right in pairs):
        return primary

    # Keep the original full-tag centers. A conflicting ID remains ambiguous,
    # and a clipped border still needs an independently decoded neighbor.
    _read_masks(gray, (adaptive(21),), hits, ambiguous, clipped)
    return _resolve_tags(gray, hits, ambiguous, clipped, at_release)


def _read_masks(gray, masks, hits, ambiguous, clipped):
    for mask in masks:
        for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]:
            if not 380 <= cv2.contourArea(contour) <= 24000:
                continue
            if contour[:, 0, 1].max() >= gray.shape[0]-3:
                clipped.append(contour)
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
            if bits.sum() - bits[1:-1, 1:-1].sum() > MAX_BORDER_ERRORS:
                continue
            ident = _decode(tuple(bits[1:-1, 1:-1].ravel()))
            if ident not in _TAG_ORDER:
                continue
            if ident in hits and np.linalg.norm(center - hits[ident]) >= 13:
                ambiguous.add(ident)
            hits.setdefault(ident, center)


def _resolve_tags(gray, hits, ambiguous, clipped, at_release):
    full = {ident: tuple(map(float, center)) for ident, center in hits.items() if ident not in ambiguous}
    if not full:
        return {}
    recovered = {}
    for contour in clipped:
        decoded = _bottom_border_tag(gray, contour)
        if decoded is None:
            continue
        ident, center = decoded
        if ident in hits or ident in ambiguous:
            continue
        candidate = dict(full)
        candidate[ident] = tuple(map(float, center))
        for zone, pair in ZONE_TAGS.items():
            if ident not in pair or not all(i in candidate for i in pair):
                continue
            observation = bay_observation(candidate, zone)
            # Only use a reconstructed border for navigation near a known
            # alignment. At the seat, the board/guide check owns alignment.
            if not at_release and any(abs(candidate[i][0]-x) > 10.
                                      for i,x in zip(pair,REFERENCE_X[zone])):
                continue
            if observation and observation['zone'] == zone:
                if ident in recovered and np.linalg.norm(center-recovered[ident]) >= 13:
                    ambiguous.add(ident)
                recovered.setdefault(ident, candidate[ident])
    full.update((i, xy) for i, xy in recovered.items() if i not in ambiguous)
    return full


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
    tags = detect_floor_tags(frame, zone=target)
    observation = bay_observation(tags, target)
    return dict(ids=sorted(tags), expected=list(ZONE_TAGS[target]),
                matched=bool(observation and observation['zone'] == target and
                             abs(observation['error_px']) <= COARSE_TOLERANCE_PX))
