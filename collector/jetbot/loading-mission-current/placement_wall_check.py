"""Read-only checks for wall-relative cube angle and visible wall stability."""
import cv2
import numpy as np

from cube_top import visible_top
from stack_zone3_pad_geometry import calibrate_pad


def _front_top(image, mask, box):
    """Recover a near-frontal square using its silhouette and wide top crease."""
    x, y, w, h = (box[k] for k in ('x', 'y', 'width', 'height'))
    xc = x+.5*w
    xx = np.rint(np.linspace(x+.17*w, x+.83*w, 17)).astype(int)
    xoff = xx-xc
    rear = []
    for x0 in xx:
        rows = np.flatnonzero(mask[y:y+int(.37*h), x0])
        if len(rows) < 6:
            raise ValueError('The rear top edge is not continuously visible')
        rear.append(rows[0]+y)
    rear = np.asarray(rear)
    keep = abs(rear - np.median(rear)) < 4.5
    if np.count_nonzero(keep) < 13:
        raise ValueError('Too little of the rear edge is visible')
    back_s, back_b = np.polyfit(xoff[keep], rear[keep], 1)
    if abs(back_s) > .2 or np.median(abs(rear[keep]-(back_s*xoff[keep]+back_b))) > 1.4:
        raise ValueError('No coherent rear edge')
    lab = cv2.cvtColor(cv2.medianBlur(image, 3), cv2.COLOR_BGR2LAB).astype(np.float32)
    centers, slopes = np.meshgrid(np.arange(round(back_b+.15*h), round(back_b+.45*h)),
                                  np.arange(-.2, .201, .02))
    shape = centers.shape
    yy = np.rint(centers.ravel()[:, None]+slopes.ravel()[:, None]*xoff).astype(int)
    before = sum(lab[yy+i, xx] for i in (-4, -3, -2))/3.
    after = sum(lab[yy+i, xx] for i in (2, 3, 4))/3.
    diff = before-after
    mid = np.median(diff, axis=1)
    power = np.linalg.norm(mid, axis=1)
    aligned = np.sum(diff*mid[:, None, :], axis=2)/(power[:, None]+.001)
    support = np.percentile(aligned, 18, axis=1)
    score = power+.6*support
    best = int(np.argmax(score))
    if power[best] < 11. or support[best] < 5.8:
        raise ValueError('The front top crease is not independently visible')
    cy = float(centers.ravel()[best])
    cs = float(slopes.ravel()[best])
    if np.any((score.reshape(shape) >= score[best]-.9) & (abs(centers-cy)>5.)):
        raise ValueError('More than one top crease is plausible')

    ids = np.arange(max(0, x-3), min(mask.shape[1], x+w+3))
    def endpoints(slope, intercept, offset, minimum):
        ay = np.rint(intercept+slope*(ids-xc)+offset).astype(int)
        good = np.mean(mask[ay+np.arange(-1,2)[:, None], ids], axis=0) >= .66
        spans = np.split(ids[good], np.flatnonzero(np.diff(ids[good]) > 3)+1)
        spans = [s for s in spans if len(s) >= minimum*w and s[0] < xc < s[-1]]
        if len(spans) != 1:
            raise ValueError('Front or rear endpoint is obscured')
        return [[float(px), float(intercept+slope*(px-xc))]
                for px in (spans[0][0]-.3, spans[0][-1]+.3)]
    far = endpoints(back_s, back_b, 5., .58)
    near = endpoints(cs, cy, 5., .77)
    return dict(top_corners_px=[near[0], far[0], far[1], near[1]])


def observe_cube(image, camera, pad_corners, x_window, top_height_mm=30.):
    """Measure the two broad top-face edges in floor coordinates, not pixels.

    A tilted or occluded top is not sufficient evidence that a cube is square.
    When top_height_mm is None, a level 30 mm top independently determines
    its elevation and depth. Reject disagreement rather than substitute a
    plausible-looking image center.
    """
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    mask = (((h < 10) | (h > 171)) & (s > 110) & (v > 62)).astype(np.uint8)
    candidates = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        x, y, w, height = cv2.boundingRect(c)
        if (x_window[0] <= x + .5 * w <= x_window[1]
                and 65 <= w <= 150 and 60 <= height <= 155
                and cv2.contourArea(c) >= 3200):
            candidates.append(dict(x=x, y=y, width=w, height=height, color='red'))
    if len(candidates) != 1:
        raise ValueError('The target cube cannot be isolated')
    top = visible_top(image, candidates[0])
    if top is None:
        top = _front_top(image, mask, candidates[0])

    K = np.asarray(camera['intrinsics'], float)
    D = np.asarray(camera['distortion'], float)
    floor = calibrate_pad(30., 30., K, D, pad_corners)
    R = np.asarray(floor['pad_to_camera_rotation'])
    C = np.asarray(floor['camera_in_pad_mm'])
    corners = np.asarray(top['top_corners_px'], float)
    uv = cv2.undistortPoints(corners.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    rays = (R.T @ np.c_[uv, np.ones(4)].T).T
    if np.any(rays[:, 2] <= .09):
        raise ValueError('The cube top projection is too shallow')
    unit = rays[:, :2] / rays[:, 2, None]
    if top_height_mm is None:
        edge_scales = 30. / np.linalg.norm(np.roll(unit, -1, axis=0) - unit, axis=1)
        diagonals = 30. * np.sqrt(2.) / np.linalg.norm(unit[:2] - unit[2:], axis=1)
        scales = np.r_[edge_scales, diagonals]
        scale = float(np.median(scales))
        if not 7. <= scale <= 97. or np.max(abs(scales / scale - 1.)) > .18:
            raise ValueError('The 30 mm top does not agree with a level cube')
        top_height_mm = -C[2] - scale
    distance = -float(top_height_mm) - C[2]
    if distance <= 5.:
        raise ValueError('The cube top is too close to the camera height')
    xy = C[:2] + unit * distance
    edges = np.roll(xy, -1, axis=0) - xy
    broad = np.argsort(abs(edges[:, 0]))[-2:]
    if set(broad.tolist()) not in ({0, 2}, {1, 3}):
        raise ValueError('No matching opposite edges point along the wall')
    angles = (np.degrees(np.arctan2(edges[broad, 1], edges[broad, 0])) + 90.) % 180. - 90.
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths < 20.) or np.any(lengths > 40.) or np.ptp(angles) > 5.:
        raise ValueError('The top edges do not agree on the measured cube orientation')
    center = np.mean(xy, axis=0)
    return dict(yaw_deg=float(np.mean(angles)), opposite_edge_angles_deg=angles.tolist(),
                top_height_mm=float(top_height_mm),
                center_mm=center.tolist(), nearest_top_corner_to_wall_mm=float(np.min(xy[:, 1])+15.),
                top_corners_px=corners.tolist(), pad_fit_rms_px=floor['projected_guide_rms_px'])


def fit_marked_prism(camera, pad_corners, six_image_vertices):
    """Fit four top vertices and two visible front-bottom vertices in 3D."""
    K = np.asarray(camera['intrinsics'], float)
    D = np.asarray(camera['distortion'], float)
    floor = calibrate_pad(30., 30., K, D, pad_corners)
    pad_R = np.asarray(floor['pad_to_camera_rotation'])
    pad_T = np.asarray(floor['pad_to_camera_center_mm'])
    p = np.asarray([[-15, 15, -30], [-15, -15, -30], [15, -15, -30],
                    [15, 15, -30], [-15, 15, 0], [15, 15, 0]], np.float64)
    pixels = np.asarray(six_image_vertices, np.float64)
    if pixels.shape != (6, 2):
        raise ValueError('Six distinct image vertices required')
    ok, r, t = cv2.solvePnP(p, pixels, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError('The six vertices did not determine a cube')
    projected = cv2.projectPoints(p, r, t, K, D)[0].reshape(-1, 2)
    error = float(np.sqrt(np.mean(np.sum((pixels-projected)**2, axis=1))))
    rotation = pad_R.T @ cv2.Rodrigues(r)[0]
    if error > 3.4 or rotation[2, 2] < .82:
        raise ValueError('The measured vertices do not fit an upright 30 mm cube')
    origin = pad_R.T @ (t.ravel()-pad_T)
    vertices = np.array([[x, y, z] for x in (-15, 15) for y in (-15, 15) for z in (-30, 0)])
    pp = vertices @ rotation.T + origin
    underside = pp[vertices[:, 2] == 0.]
    yaw = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return dict(yaw_deg=float(yaw), tilt_deg=float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1., 1.)))),
                wall_gap_mm=float(np.min(pp[:, 1])+15.), front_over_pad_mm=float(np.max(pp[:, 1])-15.),
                front_foot_mm=float(np.max(underside[:, 1])),
                bottom_clearance_mm=float(-np.max(underside[:, 2])),
                highest_foot_mm=float(-np.min(underside[:, 2])),
                center_from_wall_mm=float(origin[1]+15.), reprojection_rms_px=error)


def wall_drift(reference, current, anchors, radius=12):
    """Track separated, textured wall anchors at a fixed camera pose."""
    before = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    offsets = []
    for x, y, w, h in anchors:
        if min(x, y) < radius or x+w+radius > before.shape[1] or y+h+radius > before.shape[0]:
            raise ValueError('A wall anchor has no search margin')
        needle = before[y:y+h, x:x+w]
        if np.std(needle) < 5.:
            raise ValueError('A wall anchor has no trackable marking')
        area = after[y-radius:y+h+radius, x-radius:x+w+radius]
        result = cv2.matchTemplate(area, needle, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(result)
        if score < .72 or min(dx, dy, 2*radius-dx, 2*radius-dy) == 0:
            raise ValueError('The wall anchor moved outside the measurable range')
        offsets.append([dx-radius, dy-radius, float(score)])
    if len(offsets) < 2:
        raise ValueError('Two separate wall anchors are required')
    return offsets
