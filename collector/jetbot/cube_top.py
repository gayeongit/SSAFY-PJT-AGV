"""Find the top of an isolated colored cube, including when its base exits the image."""
import cv2
import numpy as np

from cube_detector import color_masks


def _edge_support(start, ends, inside, lab, mask, offset):
    """Contrast on each side of a proposed edge, sampled away from its corners."""
    steps = np.linspace(.12, .88, 17)[None, :, None]
    direction = ends - start
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    normal /= np.maximum(1., np.linalg.norm(normal, axis=1))[:, None]
    normal *= np.sign(np.sum((inside-start)*normal, axis=1))[:, None]
    locations = start + direction[:, None, :] * steps
    inner = np.rint(locations + offset*normal[:, None, :]).astype(int)
    outer = np.rint(locations - offset*normal[:, None, :]).astype(int)
    h, w = mask.shape
    valid = np.ones(len(ends), bool)
    for points in (inner, outer):
        valid &= ((points[:,:,0] >= 0) & (points[:,:,0] < w) &
                  (points[:,:,1] >= 0) & (points[:,:,1] < h)).all(axis=1)
        np.clip(points[:,:,0], 0, w-1, out=points[:,:,0])
        np.clip(points[:,:,1], 0, h-1, out=points[:,:,1])
    iy, ix = inner[:,:,1], inner[:,:,0]
    oy, ox = outer[:,:,1], outer[:,:,0]
    delta = lab[iy, ix].astype(np.float32) - lab[oy, ox]
    # Use a consistent color transition along the line, tolerating cube texture.
    distance = np.linalg.norm(np.median(delta, axis=1), axis=1)
    valid &= np.mean(mask[iy, ix] != 0, axis=1) >= .85
    colored_outside = np.mean(mask[oy, ox] != 0, axis=1)
    return distance, colored_outside, valid


def _top_quads(hull, lab, mask, width):
    h, w = mask.shape
    low = np.min(hull[:,1])
    # Two adjacent exposed edges end at the highest corner of the top face.
    # Perspective slightly changes the lengths of the opposite two edges.
    ratios = np.linspace(.70, 1.35, 14)
    ka, kc = (u.reshape(-1, 1) for u in np.meshgrid(ratios, ratios))
    offset = max(2., .038 * width)
    candidates = []
    for i, b in enumerate(hull):
        a, c = hull[i-1], hull[(i+1) % len(hull)]
        if b[1] > low + .08*width or min(a[1], c[1]) < b[1] - .06*width:
            continue
        arms = np.asarray([a-b, c-b])
        lengths = np.linalg.norm(arms, axis=1)
        area = abs(arms[0,0]*arms[1,1] - arms[0,1]*arms[1,0])
        if min(lengths) < .19*width or area < .115*width**2:
            continue
        if np.max([a[1], b[1], c[1]]) >= h-1-offset:
            continue
        outside_edges = np.array([a, c])
        contrasts, colored_neighbors, supported = _edge_support(
            b, outside_edges, (a+c)*.5, lab, mask, offset)
        if not supported.all() or max(colored_neighbors) > .35 or min(contrasts) < 12.:
            continue
        ends = b + ka*arms[0] + kc*arms[1]
        mid = (a+b+c+ends)*.25
        ok = ((ends[:,1] >= max(a[1], c[1]) - .05*width) &
              (ends[:,1] <= h-1-offset) & (ends[:,0] >= offset) & (ends[:,0] <= w-1-offset))
        if not np.any(ok):
            continue
        ends, mid = ends[ok], mid[ok]
        first, ob1, in1 = _edge_support(a, ends, mid, lab, mask, offset)
        second, ob2, in2 = _edge_support(c, ends, mid, lab, mask, offset)
        valid = (in1 & in2 & (np.minimum(first, second) >= 6.) &
                 (np.maximum(ob1, ob2) >= .76) & (np.maximum(first, second) >= 13.))
        valid &= ((ob1 >= .86) | (ob1 < .2)) & ((ob2 >= .86) | (ob2 < .2))
        # At least one interior edge must separate the top from a visibly
        # different, same-colored side. Silhouette alone does not prove a top.
        valid &= (((ob1 >= .76) & (first >= 10.)) | ((ob2 >= .76) & (second >= 10.)))
        for index in np.flatnonzero(valid):
            d = ends[index]
            quad = np.array([a,b,c,d], dtype=float)
            if np.ptp(quad[:,0]) < .65*width:
                continue
            score = min(first[index], 30.) + min(second[index], 30.)
            # A very narrow side face has a weak crease next to a much
            # stronger background edge. Prefer two supported face creases.
            score += 26. * min(ob1[index], ob2[index])
            candidates.append((score, quad))
    return candidates


def _center(quad):
    # Perspective does not preserve the arithmetic mean of the four corners.
    # It does preserve the intersection of the square's two diagonals.
    a, b, c, d = quad
    t = np.linalg.solve(np.column_stack((c-a, b-d)), b-a)[0]
    return a + t*(c-a)


def _fit_quad(quad, lab, width):
    """Locate each observed transition more precisely than the coarse shading search."""
    h, w = lab.shape[:2]
    lines = []
    for a, b in zip(quad, np.roll(quad,-1,axis=0)):
        axis = b-a
        length = np.linalg.norm(axis)
        normal = np.array([-axis[1],axis[0]])/length
        along = np.linspace(.12, .88, 21)*length
        offsets = np.arange(-max(3, int(.067*width)), max(3, int(.067*width))+1)
        samples = a + along[:,None,None]*(axis/length) + offsets[None,:,None]*normal
        points = np.rint(samples).astype(int)
        values = lab[np.clip(points[:,:,1],0,h-1), np.clip(points[:,:,0],0,w-1)].astype(float)
        strength = np.linalg.norm(values[:,4:] - values[:,:-4], axis=2)
        peak = np.argmax(strength, axis=1)
        shift = offsets[peak+2]
        good = (strength[np.arange(len(peak)),peak] > 5.) & (abs(shift-np.median(shift)) <= .035*width)
        if good.sum() >= 13:
            slope, intercept = np.polyfit(along[good],shift[good],1)
            if abs(slope) < .17 and max(abs(intercept), abs(slope*length+intercept)) < .09*width:
                a = a + intercept*normal
                axis = axis + slope*length*normal
        lines.append((a,axis))
    corners = []
    for i, (origin, axis) in enumerate(lines):
        previous, other = lines[i-1]
        matrix = np.column_stack((axis,-other))
        if abs(np.linalg.det(matrix)) < 1.:
            return quad
        t = np.linalg.solve(matrix, previous-origin)[0]
        corners.append(origin+t*axis)
    fitted = np.array(corners)
    return fitted if np.max(np.linalg.norm(fitted-quad,axis=1)) <= .12*width else quad


def visible_top(frame, detection):
    """Return a measured top quad and its diagonal intersection, or None."""
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
            or frame.dtype != np.uint8 or detection.get('split')):
        return None
    x, y, w, h = (int(detection[k]) for k in ('x','y','width','height'))
    fh, fw = frame.shape[:2]
    if min(w,h) < 20 or x < 2 or y < 2 or x+w >= fw-1:
        return None
    border = max(5, int(round(.09*w)))
    ox, oy = max(0,x-border), max(0,y-border)
    patch = frame[oy:min(y+h+border, fh), ox:min(x+w+border, fw)]
    mask = color_masks(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)).get(detection['color'])
    if mask is None:
        return None
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    large = [c for c in contours if cv2.contourArea(c) > .06*w*h]
    if len(large) != 1:
        return None
    contour = large[0]
    hull = cv2.convexHull(contour)
    if cv2.contourArea(contour) < .94 * cv2.contourArea(hull):
        return None   # A notch can be the join between two touching cubes.
    hull = cv2.approxPolyDP(hull, .012*cv2.arcLength(hull, True), True).reshape(-1, 2)
    if not 5 <= len(hull) <= 10:
        return None
    lab = cv2.cvtColor(cv2.medianBlur(patch, 5), cv2.COLOR_BGR2LAB)
    candidates = _top_quads(hull.astype(float), lab, mask, w)
    if not candidates:
        return None
    candidates.sort(key=lambda candidate: -candidate[0])
    score, quad = candidates[0]
    center = _center(quad)
    for other_score, other in candidates[1:]:
        if other_score < score - 2.5:
            break
        if np.linalg.norm(_center(other)-center) > .09*w:
            return None
    quad = _fit_quad(quad, lab, w)
    if (np.any(quad < 1.) or np.any(quad[:,0] >= patch.shape[1]-1)
            or np.any(quad[:,1] >= patch.shape[0]-1)):
        return None
    center = _center(quad)
    # Reject a different-colored object covering the interior of the face.
    # Insets keep the stripe of mixed pixels at the outline out of this test.
    face = np.zeros_like(mask)
    cv2.fillConvexPoly(face, np.rint(.86*quad+.14*center).astype(np.int32), 255)
    if np.mean(mask[face != 0] != 0) < .94:
        return None
    shift = np.array([ox, oy])
    return dict(top_center_px=(center+shift).tolist(), top_corners_px=(quad+shift).tolist(),
                top_complete=True)
