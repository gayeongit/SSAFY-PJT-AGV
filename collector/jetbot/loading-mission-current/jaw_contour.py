"""Estimate two visible finger ends from the articulated gripper silhouette."""

import math
from functools import lru_cache

import cv2
import numpy as np


COVER_RIM_MIN = 0.30
FALLBACK_CONTOUR_SCORE_MIN = 0.70
FALLBACK_SUPPORT_MIN = (0.05, 0.25, 0.15)  # Tip, finger sides, upper linkage.


# In the 625-tick calibration image the 47 mm screw pitch spans 167 px.
# Coordinates are relative to each contact screw, positive outwards/upwards.
# Each part is traced separately so a floor line cannot stand in for a link.
# No screw texture is included. The inner and outer arms rotate as the
# opening changes, while each distal finger translates with its pivot.
@lru_cache(maxsize=64)
def _profile(side, tick):
    hand = 1 if side else -1
    dx = -3 if side else 1
    pivot = 43 + dx
    swing = (tick - 474) * 0.64
    sections = (
        # Foot including the lower rim and the inner contact pad.
        [
            (-17, -5, 3, -6),
            (3, -6, 16 + dx, 0),
            (-17, -4, -16, 18),
            (-16, 18, -11, 30),
            (-11, 30, -2, 32),
        ],
        # Both sides of the finger, up to the hinge.
        [(17 + dx, 0, 48 + dx, 48), (10 + dx, 36, 24 + dx, 60)],
        # V-shaped linkage between the hinge and the two upper pivots.
        [
            (pivot + 11, 49, 110 + dx - 0.32 * swing, 104),
            (pivot - 16, 64, -28 - 0.52 * swing, 105),
            (pivot - 4, 82, -34 - 0.52 * swing, 137),
            (pivot + 5, 93, 76 + dx - 0.32 * swing, 129),
        ],
    )
    result = []
    for part, segments in enumerate(sections):
        for x, y, u, v in segments:
            nx, ny = v - y, hand * (u - x)
            channel = round(math.atan2(ny, nx) * 6 / math.pi) % 6
            for t in np.arange(0.05, 1.0, 4.0 / math.hypot(u - x, v - y)):
                result.append((hand * (x + t * (u - x)), -y - t * (v - y), channel, part))
    # The projected hinge-to-pad height is 59 px at the reference pitch.
    shape = np.asarray(result)
    shape[:, 1] *= 1.025
    return shape


def _edges(frame):
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    gx, gy = (cv2.Sobel(gray, cv2.CV_32F, i, 1 - i) for i in (1, 0))
    # Unsigned edge direction is invariant to the metal getting brighter
    # or darker than the background. Suppress flat areas before pooling.
    norm = cv2.magnitude(gx, gy)
    lo, hi = np.percentile(gray[80:260:3, 140:510:3], (5, 95))
    threshold = float(np.clip((hi - lo) * 0.44, 32.0, 52.0))
    strength = np.maximum(norm, threshold)
    gx /= strength
    gy /= strength
    maps = []
    for k in range(6):
        a = k * math.pi / 6
        response = cv2.pow(gx * math.cos(a) + gy * math.sin(a), 6)
        maps.append(cv2.GaussianBlur(cv2.dilate(response, None), (5, 5), 1.2))
    return maps, norm


def _search(maps, profile, scale, x0, x1, y0, y1):
    scores = np.zeros((3, y1 - y0, x1 - x0), np.float32)
    coords = np.rint(profile[:, :2] * scale).astype(int)
    for (dx, dy), (_, _, channel, part) in zip(coords, profile):
        scores[int(part)] += maps[int(channel)][y0 + dy : y1 + dy, x0 + dx : x1 + dx]
    scores /= np.bincount(profile[:, 3].astype(int))[:, None, None]
    return scores


def yellow_mask(frame):
    """Separate yellow rubber from metal and R/G/B cubes, including in shade."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Leave a hue gap on both sides of the red and green cube masks.
    mask = cv2.inRange(hsv, (15, 68, 40), (37, 255, 255))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _cover_scores(mask, side, scale, x0, x1, y0, y1):
    """Match the taper and lower rim around the original calibrated contact.

    The sleeve extends up over the hinge. Its centroid varies with how much
    of the cuff is visible, so sample across the lower finger only. A yellow
    field with no outer edge must not score like a cover.
    """
    hand = 1 if side else -1
    # Height above contact and inner/outer boundaries, in reference pixels.
    rows = ((0, -18, 17), (10, -17, 25), (21, -15, 33),
            (33, -12, 41), (46, -7, 52), (54, -3, 59))

    def sample(out, up):
        dx, dy = round(hand * out * scale), -round(up * scale)
        return mask[y0 + dy:y1 + dy, x0 + dx:x1 + dx]

    inside = np.zeros((y1 - y0, x1 - x0), np.float32)
    outside = np.zeros_like(inside)
    for up, inner, outer in rows:
        for u in (inner + 4, (inner + outer) / 2, outer - 4):
            inside += sample(u, up)
        outside += sample(inner - 5, up)
        outside += sample(outer + 5, up)
    for u in (-11, -5, 1, 7):
        inside += sample(u, -4)
        outside += sample(u, -12)
    return inside / 22., 1. - outside / 16.


def cover_at(mask, side, point, scale):
    """Verify a tracked pad against today's pixels, not its old screw patch."""
    x, y = (int(round(v)) for v in point)
    if not (90 <= x < mask.shape[1] - 90 and 70 <= y < mask.shape[0] - 15):
        return False
    fill, rim = _cover_scores(mask, side, scale, x, x + 1, y, y + 1)
    return bool(fill[0, 0] >= .66 and rim[0, 0] >= COVER_RIM_MIN)


def _cover_bottoms(mask, tips):
    """Find the lowest row of each separate sleeve, ignoring unrelated yellow."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    bottoms = []
    used = set()
    for x, y in tips:
        label = int(labels[y, x])
        if not label or label in used:
            return None
        used.add(label)
        left, top, width, height, area = map(int, stats[label])
        bottom = top + height - 1
        if area < 300 or height < 32 or bottom >= mask.shape[0] - 1:
            return None
        # Use the middle of the bottom edge, not the first pixel on it.
        xs = np.flatnonzero(labels[bottom, left:left + width] == label)
        if len(xs) < 3 or xs[-1] - xs[0] + 1 != len(xs):
            return None
        bottoms.append((left + float(np.median(xs)), bottom))
    return bottoms


def _resolve_cover_pair(mask, candidates, minimum, detail):
    """Resolve competing fits using the rubber ends without shifting calibration."""
    bottoms = _cover_bottoms(mask, candidates[0][2])
    if bottoms is None:
        return None
    detail['bottoms_px'] = bottoms
    ranked = []
    for option in candidates:
        score, scale, points, parts, _ = option
        if score < 1.48 or not np.all(parts >= minimum):
            continue
        # Contact coordinates refer to the screw, slightly above the rubber
        # edge. Keep that reference for the existing 3-D jaw calibration.
        delta = np.subtract(bottoms, points)
        if (np.any(np.abs(delta[:, 0]) > 10 * scale)
                or np.any(delta[:, 1] < 0) or np.any(delta[:, 1] > 16 * scale)):
            continue
        error = float(np.sum(np.hypot(delta[:, 0], delta[:, 1] - 8 * scale)))
        ranked.append((error, option))
    if not ranked:
        return None
    error, chosen = min(ranked, key=lambda item: item[0])
    for other_error, other in ranked:
        if other_error - error < 3 and np.max(np.abs(np.subtract(chosen[2], other[2]))) > 10:
            return None
    detail.update(selection='sleeve_bottom', bottom_fit_error_px=round(error, 2))
    return chosen


def _pair_peak(left, right, origin, span):
    """Joint peak, allowing for perspective and encoder quantization."""
    x0, y0 = origin
    combined = left + cv2.dilate(right, np.ones((5, 13), np.uint8))
    _, _, _, (x, y) = cv2.minMaxLoc(combined)
    xlo, ylo = max(0, x - 6), max(0, y - 2)
    _, _, _, (u, v) = cv2.minMaxLoc(right[ylo:y + 3, xlo:x + 7])
    u += xlo
    v += ylo
    tips = [(x0 + x, y0 + y), (x0 + span + u, y0 + v)]
    score = float(left[y, x] + right[v, u]) - 0.004 * abs(u - x) - 0.005 * abs(y - v)
    return score, tips, ((y, x), (v, u))


def estimate_pair(
    frame,
    box,
    tilt,
    tick,
    spacing_mm,
    *,
    diagnostics,
    probe=False,
    min_bottom=205,
    projected_row=None
):
    """Score both arms at a common scale constrained by the measured aperture."""
    if (
        frame.shape[:2] != (360, 640)
        or not 611 <= tilt <= 646
        or not (436 if probe else 465) <= tick <= 503
        or box.get("clipped", True)
        or not 300 <= box["cx"] <= 356
        or not min_bottom <= box["bottom"] <= 352
    ):
        diagnostics.update(reason="contour_outside_view", tilt_tick=tilt, jaw_tick=tick)
        return None
    maps, gradient = _edges(frame)
    sleeve_mask = yellow_mask(frame)
    covers = []
    if cv2.countNonZero(sleeve_mask[65:, 100:540]) >= 600:
        yellow = cv2.GaussianBlur(sleeve_mask.astype(np.float32) / 255., (5, 5), 1.2)
    else:
        yellow = None
    profiles = [_profile(i, int(tick)) for i in (0, 1)]
    # At fx ~= fy ~= 398, project the taught fingertip row into the live
    # camera. The broad vertical band allows a change in shoulder reach.
    pitch = (tilt - 625) * math.pi / 850.0
    row = (
        projected_row
        if projected_row is not None
        else 175.0 + 398.0 * math.tan(math.atan2(228.0 - 175.0, 398.0) - pitch)
    )
    top = max(100, int(box["y"]) - 8)
    bottom = min(345, int(box["bottom"]) + 2)
    fits = []
    for scale in (0.74, 0.80, 0.86, 0.91, 0.96, 1.0, 1.04, 1.08, 1.12):
        span = round(spacing_mm * 167.0 / 47.0 * scale)
        if not 96 <= span <= 206:
            continue
        expected = row + 250.0 * (scale - 1.0)
        y0 = max(top, math.ceil(141 * scale), int(expected - 46))
        y1 = min(bottom, int(expected + 47))
        if y1 <= y0:
            continue
        center = round(330 + 32 * (scale - 1))
        x0 = center - span // 2 - 20
        x1 = x0 + 41
        left = _search(maps, profiles[0], scale, x0, x1, y0, y1)
        right = _search(maps, profiles[1], scale, x0 + span, x1 + span, y0, y1)
        l = 0.34 * left[0] + 0.36 * left[1] + 0.30 * left[2]
        r = 0.34 * right[0] + 0.36 * right[1] + 0.30 * right[2]
        score, tips, ((y, x), (v, u)) = _pair_peak(l, r, (x0, y0), span)
        parts = np.array([left[:, y, x], right[:, v, u]])
        fits.append((score, scale, tips, parts, span))
        if yellow is not None:
            views = []
            scores = []
            for side, arm in enumerate((left, right)):
                offset = side * span
                fill, rim = _cover_scores(yellow, side, scale, x0 + offset, x1 + offset, y0, y1)
                views.append((fill, rim, arm[2]))
                scores.append(.39 * fill + .38 * rim + .23 * arm[2])
            value, points, peaks = _pair_peak(*scores, origin=(x0, y0), span=span)
            evidence = np.array([[m[p] for m in view] for view, p in zip(views, peaks)])
            covers.append((value, scale, points, evidence, span))
    if not fits:
        diagnostics.update(
            reason="no_contour_search_window", row_px=round(row, 2), top=top, bottom=bottom
        )
        return None
    selected = None
    if covers:
        covers.sort(key=lambda item: item[0], reverse=True)
        best = covers[0]
        # Both tips must have yellow rubber, a distinct boundary and an
        # independent V-link above them. One yellow background object or a
        # fully hidden pad is not a direct observation of a pair.
        minimum = (.66, COVER_RIM_MIN, .17)
        close = [c for c in covers if best[0] - c[0] < .035]
        conflict = next((c for c in close if np.max(np.abs(np.subtract(best[2], c[2]))) > 10), None)
        if conflict is not None and best[0] >= 1.48 and np.all(best[3] >= minimum):
            resolved = _resolve_cover_pair(sleeve_mask, close, minimum, diagnostics)
            if resolved is not None:
                best = resolved
                conflict = None
        diagnostics['yellow'] = dict(
            score=round(best[0], 3), minimum_score=1.48,
            fill_rim_link=np.round(best[3].astype(float), 3).tolist(),
            minimum_fill_rim_link=list(minimum), tips_px=best[2])
        if best[0] >= 1.48 and np.all(best[3] >= minimum):
            selected = best
    score, scale, tips, parts, span = selected or max(fits, key=lambda item: item[0])
    diagnostics.update(
        estimated_px=tips,
        score=round(score, 3),
        scale=scale,
        support=np.round(parts.astype(float), 3).tolist(),
        expected_span_px=span,
        spacing_mm=round(spacing_mm, 2),
        tilt_tick=tilt,
        jaw_tick=tick,
    )
    (lx, ly), (rx, ry) = tips
    if not (
        (96 if probe else 113) <= rx - lx <= 191 + max(0.0, tick - 481) * 0.88
        and abs((lx + rx) / 2 - box["cx"]) <= 30
        and lx < box["cx"] - 25
        and rx > box["cx"] + 25
    ):
        diagnostics.update(reason="contour_pair_geometry", center_px=box["cx"], span_px=rx - lx)
        return None
    if selected is not None:
        if conflict is not None:
            diagnostics.update(reason='ambiguous_yellow_pair', alternative_px=conflict[2],
                               lead=round(score-conflict[0], 4), minimum_lead=.035)
            return None
        diagnostics.update(method='yellow_cover', independent=True)
        return tips
    # A candidate needs independent evidence on both shafts and upper
    # links. The screw refinement cannot rescue an unsupported outline.
    if score < FALLBACK_CONTOUR_SCORE_MIN or np.any(parts < FALLBACK_SUPPORT_MIN):
        diagnostics.update(
            reason="insufficient_contour_support",
            minimum_score=FALLBACK_CONTOUR_SCORE_MIN,
            minimum_support=list(FALLBACK_SUPPORT_MIN),
        )
        return None
    for other, _, alternative, _, _ in fits:
        if score - other < 0.045 and np.max(np.abs(np.subtract(tips, alternative))) > 10:
            diagnostics.update(
                reason="ambiguous_contour", alternative_px=alternative, lead=round(score - other, 4)
            )
            return None
    # Scattered edges on a textured background cannot substitute for the
    # comparatively smooth metal along either distal link.
    for side, (x, y) in enumerate(tips):
        # JetBot's NumPy accepts only a single axis for ptp.
        patch = frame[y - 7 : y + 8, x - 7 : x + 8].reshape(-1, 3)
        if np.ptp(patch, axis=0).max() == 0:
            diagnostics.update(reason="covered_contact", pixel=(x, y))
            return None
        offset = round((25 if side else -28) * scale)
        shaft = gradient[
            y - round(49 * scale) : y - round(20 * scale), x + offset - 11 : x + offset + 12
        ]
        density = float(np.mean(shaft > 100.0))
        if density > 0.60:
            diagnostics.update(
                reason="cluttered_link", side=side, edge_density=density, maximum=0.60
            )
            return None
    diagnostics["independent"] = bool(
        score >= 1.14 and np.all(parts >= (0.52, 0.53, 0.20)) and scale <= 1.08
    )
    return tips


def refine(tips, fasteners, detail):
    """Only refine a measured arm outline, never accept screws on their own."""
    if tips is None:
        return None
    if detail.get('method') == 'yellow_cover':
        return tips
    if fasteners is not None:
        delta = float(np.max(np.abs(np.subtract(tips, fasteners))))
        detail["screw_delta_px"] = round(delta, 2)
        if delta <= 6.0:
            detail["method"] = "contour_refined"
            return fasteners
    if detail.get("independent"):
        detail["method"] = "contour"
        return tips
    detail["reason"] = "contour_needs_confirmation"
    return None
