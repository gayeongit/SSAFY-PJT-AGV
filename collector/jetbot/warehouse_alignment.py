"""Compare a floor square to its image with the chassis centered by the operator.

The same physical square, camera intrinsics, and measured viewing pose must be
used for teaching and alignment. Full outlines are rectified into the square's
plane. In a side-on view with converging side stripes, the visually centered
position is where both stripes lean outward equally against image vertical.
"""
import math

import numpy as np


_UNIT = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
_MID = np.array([.5, .5])
ANGLE_TOLERANCE_DEG = 1.1
ALONG_TOLERANCE = .06
CROSS_TOLERANCE = .10
SCALE_TOLERANCE = .12
SHAPE_TOLERANCE = .085
FAR_EDGE_PAN_TOLERANCE_DEG = 3.
SIDE_BALANCE_TOLERANCE = .045  # fraction of current far-edge width
MIN_OUTWARD_TILT_DEG = 8.
MAX_TILT_DIFFERENCE_DEG = 5.


def _numeric(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _angles(values):
    if not isinstance(values, dict):
        raise ValueError('창고를 촬영한 카메라의 실제 좌우·상하 각도가 필요합니다.')
    result = {}
    for axis in (1, 5):
        value = values.get(axis, values.get(str(axis)))
        if not _numeric(value) or not math.isfinite(value) or abs(value) > 180.:
            raise ValueError('창고 카메라 각도 값이 올바르지 않습니다.')
        result[str(axis)] = float(value)
    return result


def _corners(detection):
    if not isinstance(detection, dict):
        raise ValueError('창고 테두리의 네 꼭짓점이 모두 보여야 합니다.')
    try:
        corners = np.asarray(detection.get('corners'))
    except (TypeError, ValueError, OverflowError):
        corners = None
    if (corners is None or corners.shape != (4, 2) or corners.dtype.kind not in 'uif'
            or not np.isfinite(corners).all() or (corners < 0.).any() or (corners > 1.).any()):
        raise ValueError('창고의 네 꼭짓점에 올바른 영상 좌표가 필요합니다.')
    corners = corners.astype(float)
    edges = np.roll(corners, -1, axis=0) - corners
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if not (np.all(turns > .0001) or np.all(turns < -.0001)):
        raise ValueError('창고 꼭짓점으로 온전한 사각형을 확인할 수 없습니다.')
    return corners


def _image_homography(corners):
    """Map the unit square to its four cyclic vertices in normalized pixels."""
    system = []
    for (u, v), (x, y) in zip(_UNIT, corners):
        system.append([u, v, 1., 0., 0., 0., -u*x, -v*x])
        system.append([0., 0., 0., u, v, 1., -u*y, -v*y])
    try:
        params = np.linalg.solve(system, corners.ravel())
    except np.linalg.LinAlgError:
        raise ValueError('창고 테두리로 바닥 기준면을 계산할 수 없습니다.')
    return np.append(params, 1.).reshape(3, 3)


def _map(transform, points):
    points = np.atleast_2d(points)
    projected = points.dot(transform[:, :2].T) + transform[:, 2]
    if not np.isfinite(projected).all() or np.any(projected[:, 2] <= 1.e-6):
        raise ValueError('현재 창고 테두리가 기준 영상의 바닥 범위를 벗어났습니다.')
    return projected[:, :2] / projected[:, 2:3]


def _settings(sign, right_pan, measured_pan):
    if not _numeric(sign) or sign not in (-1, 1):
        raise ValueError('창고 영상에서 전진 방향을 -1 또는 1로 지정해야 합니다.')
    if right_pan is None:
        right_pan = measured_pan
    if not _numeric(right_pan) or not math.isfinite(right_pan) or abs(right_pan - measured_pan) > 25.:
        raise ValueError('오른쪽 보기 근처에서 창고 정렬 기준을 등록하세요.')
    return int(sign), float(right_pan)


def _far_edge(target):
    try:
        anchors = np.asarray(target.get('anchors'))
        sides = np.asarray(target.get('sides'))
    except (TypeError, ValueError, OverflowError):
        raise ValueError('창고의 먼 쪽 모서리 두 곳과 양옆 테두리가 필요합니다.')
    if any(a.shape != (2, 2) or a.dtype.kind not in 'uif' or not np.isfinite(a).all()
           for a in (anchors, sides)):
        raise ValueError('창고의 먼 쪽 모서리 두 곳과 양옆 테두리가 필요합니다.')
    anchors, sides = anchors.astype(float), sides.astype(float)
    dx, dy = anchors[1] - anchors[0]
    lengths = np.linalg.norm(sides, axis=1)
    if (np.any(anchors < 0.) or np.any(anchors > 1.) or dx < .12 or abs(dy) > .55*dx
            or np.any(abs(lengths - 1.) > .04) or np.any(sides[:, 1] < .45)):
        raise ValueError('창고 먼 쪽 테두리의 폭이나 두 옆선의 방향이 올바르지 않습니다.')
    return anchors, sides / lengths[:, None]


def _edge_pose(right, measured):
    if right is None or abs(right - measured) > FAR_EDGE_PAN_TOLERANCE_DEG:
        raise ValueError('먼 쪽 테두리로 정렬하려면 카메라를 정오른쪽 보기 각도로 맞춰주세요.')


def make_reference(target, angles, forward_image_sign=-1, right_pan_deg=None):
    """Teach a JSON-safe reference after the operator centers the stationary body.

    In the right view, a target ahead is normally to the left in the image.
    Use +1 for a horizontally mirrored camera. Pass the calibrated front pan
    plus 90° when the final camera pan may differ from exactly side-on.
    """
    if not isinstance(target, dict) or not target.get('well_framed'):
        raise ValueError('창고 테두리를 선명하게 확인한 뒤 기준을 등록하세요.')
    angles = _angles(angles)
    sign, right = _settings(forward_image_sign, right_pan_deg, angles['1'])
    settings = dict(angles=angles, forward_image_sign=sign, right_pan_deg=right)
    kind = target.get('kind', 'square')
    if kind == 'far_edge':
        _edge_pose(right_pan_deg, angles['1'])
        anchors, sides = _far_edge(target)
        return dict(settings, version=2, kind=kind, anchors=anchors.tolist(), sides=sides.tolist())
    if kind != 'square':
        raise ValueError('창고 테두리의 종류를 확인할 수 없습니다.')
    return dict(settings, version=1, corners=_corners(target).tolist())


def _track_axes(h, sign, inward_deg):
    center = _map(h, _MID)[0]
    depth = h[2, :2].dot(_MID) + h[2, 2]
    # The last homography row describes how camera depth varies on the
    # square. Its perpendicular is the physical side-view horizontal, even
    # for a rolled camera or a square rotated on the floor.
    depth_gradient = h[2, :2] / depth
    jacobian = (h[:2, :2] - np.outer(center, h[2, :2])) / depth
    slope = np.linalg.norm(depth_gradient)
    if slope >= .08:
        toward_camera = -depth_gradient / slope
        horizontal = np.array([-toward_camera[1], toward_camera[0]])
        if jacobian[0].dot(horizontal) * sign < 0.:
            horizontal = -horizontal
    else:
        # Near overhead, depth has too little variation to define a reliable
        # horizon. Use the horizontal of this specific reference image.
        horizontal = np.linalg.solve(jacobian, [sign, 0.])
        horizontal /= np.linalg.norm(horizontal)
        toward_camera = np.array([-horizontal[1], horizontal[0]])
        if jacobian[1].dot(toward_camera) < 0.:
            toward_camera = -toward_camera
    inward = math.radians(inward_deg)
    forward = math.cos(inward)*horizontal - math.sin(inward)*toward_camera
    across = math.sin(inward)*horizontal + math.cos(inward)*toward_camera
    return forward, across


def _side_balance(geometry, anchors, sides, sign, aspect):
    """Translate the far endpoints until the observed descending slopes mirror.

    For a horizontal image translation t the slopes change by t/depth on
    each side, with depth measured vertically from the sides' intersection.
    The two endpoints can be at different heights. The resulting fraction
    of the far-edge width does not depend on image aspect ratio.
    """
    left, right = sides[:, 0] / sides[:, 1]
    spread = right - left
    width, rise = anchors[1] - anchors[0]
    if aspect is not None and (not _numeric(aspect) or not math.isfinite(aspect) or aspect <= 0.):
        raise ValueError('창고 영상의 가로세로 비율을 확인할 수 없습니다.')
    # Historical stored features are axis-normalized. They still permit a
    # width-fraction balance measurement even without display dimensions.
    min_slope = math.tan(math.radians(MIN_OUTWARD_TILT_DEG))/aspect if aspect else .08
    angle_match = True
    if aspect:
        left_deg, right_deg = [math.degrees(math.atan(m * aspect)) for m in (left, right)]
        geometry.update(left_tilt_deg=left_deg, right_tilt_deg=right_deg)
        angle_match = abs(left_deg + right_deg) <= MAX_TILT_DIFFERENCE_DEG
    if spread < 2.2 * min_slope:
        return dict(geometry, along=0., reachable=False, aligned=False)
    depth_left = (width - right * rise) / spread
    depth_right = depth_left + rise
    if min(depth_left, depth_right) <= 0.:
        return dict(geometry, along=0., reachable=False, aligned=False)
    offset = float(sign * (left + right)/(width * (1./depth_left + 1./depth_right)))
    aligned = (geometry['reachable'] and abs(offset) <= SIDE_BALANCE_TOLERANCE and angle_match
               and left <= -min_slope and right >= min_slope)
    return dict(geometry, along=offset, aligned=bool(aligned))


def _square_side_view(corners):
    # Select the two upper, adjacent corners, then use their respective
    # neighboring lower corners, independent of contour start or winding.
    upper = sorted(np.argsort(corners[:, 1])[:2], key=lambda i: corners[i, 0])
    lower = [i for i in range(4) if i not in upper]
    ends = []
    for i in upper:
        adjacent = [j for j in lower if (i-j) % 2 == 1]
        if len(adjacent) != 1:
            return None
        ends.append(adjacent[0])
    anchors = corners[upper]
    width, rise = anchors[1] - anchors[0]
    sides = corners[ends] - anchors
    near_span = corners[ends[1]] - corners[ends[0]]
    if (width <= 0. or abs(rise) > .24*width or near_span[0] <= 0.
            or abs(near_span[1]) > .24*near_span[0] or np.any(sides[:, 1] <= .08*width)):
        return None
    return anchors, sides


def supports_square_side_view(target):
    """Whether a full square has two identifiable, visibly diverging side edges."""
    try:
        view = _square_side_view(_corners(target))
    except ValueError:
        return False
    if view is None:
        return False
    aspect = target.get('image_aspect')
    if aspect is not None and (not _numeric(aspect) or not math.isfinite(aspect) or aspect <= 0.):
        return False
    sides = view[1]
    slopes = sides[:, 0] / sides[:, 1]
    min_slope = math.tan(math.radians(MIN_OUTWARD_TILT_DEG))/aspect if aspect else .08
    return bool(slopes[1] - slopes[0] >= 2.2 * min_slope)


def _far_edge_error(reference, target, sign):
    taught, taught_sides = _far_edge(reference)
    current, sides = _far_edge(target)
    base_edge, now_edge = taught[1] - taught[0], current[1] - current[0]
    width = np.linalg.norm(base_edge)
    current_width = np.linalg.norm(now_edge)
    tangent = base_edge / width
    normal = np.array([-tangent[1], tangent[0]])
    delta = (current.mean(axis=0) - taught.mean(axis=0)) / width
    along_reference, cross = float(delta.dot(tangent)), float(delta.dot(normal))
    scale_error = abs(float(current_width / width) - 1.)

    # Parallel ground stripes keep their vanishing direction as a side-on
    # camera translates. Their observed slopes at each endpoint do change.
    # Homogeneous lines also handle an image in which the stripes are parallel.
    normals = np.column_stack((-taught_sides[:, 1], taught_sides[:, 0]))
    lines = np.column_stack((normals, -np.sum(normals * taught, axis=1)))
    vanishing = np.cross(lines[0], lines[1])
    expected_sides = vanishing[:2] - vanishing[2] * current
    magnitudes = np.linalg.norm(expected_sides, axis=1)
    if np.any(magnitudes < 1.e-6):
        raise ValueError('창고의 두 옆선을 서로 구분할 수 없습니다.')
    expected_sides /= magnitudes[:, None]
    expected_sides[expected_sides[:, 1] < 0.] *= -1.
    side_change = np.linalg.norm(sides - expected_sides, axis=1).max()
    angle_change = np.linalg.norm(now_edge / current_width - tangent)
    shape_error = .5 * float(max(side_change, angle_change))
    # The view has no near edge to certify depth. Limit vertical drift and
    # magnification more tightly than for a complete rectified square.
    scale_limit = .08
    if abs(vanishing[2]) > 1.e-6:
        depth = taught[:, 1].mean() - vanishing[1]/vanishing[2]
        if depth > .1:
            # On a receding far edge, travel along it changes image height
            # and apparent width. Allow a small additional scale change only
            # in that expected direction, with an absolute limit of 12%.
            shift_y = along_reference * width * tangent[1]
            projected = (1. + shift_y / depth)**2 - 1.
            if projected * (current_width / width - 1.) > 0.:
                scale_limit += min(.04, abs(projected))
    # A small sideways offset can be left unchanged during straight
    # fore/aft centering. Accept that margin only when both sides closely
    # match the taught perspective and apparent depth. This does not
    # certify the cube's reach or change the taught reference.
    tight_outline = (shape_error <= .035 and scale_error <= .08
                     and _numeric(target.get('score')) and target['score'] >= .64)
    cross_limit = .10 if tight_outline else .07
    geometry = dict(cross=cross, scale_error=scale_error, shape_error=shape_error,
                    reachable=bool(abs(cross) <= cross_limit and scale_error <= scale_limit
                                   and shape_error <= SHAPE_TOLERANCE))
    return _side_balance(geometry, current, sides, sign, target.get('image_aspect'))


def alignment_error(reference, target, angles):
    """Measure target displacement from the taught view with the camera held.

    Positive along commands forward. Positive cross is toward the chassis.
    Scale and shape errors are nonnegative deviations in the reference plane.
    A false reachable flag means a straight forward/reverse correction cannot
    reconcile the two views. A complete off-center detection can guide motion.
    """
    if not isinstance(reference, dict) or not isinstance(target, dict):
        raise ValueError('등록된 창고 차체 정렬 기준이 필요합니다.')
    kind = reference.get('kind', 'square')
    if (reference.get('version'), kind) not in ((1, 'square'), (2, 'far_edge')):
        raise ValueError('창고 차체 정렬 기준의 형식이 올바르지 않습니다.')
    if target.get('kind', 'square') != kind:
        raise ValueError('저장한 창고 기준과 같은 종류의 테두리가 필요합니다.')
    taught_angles = _angles(reference.get('angles'))
    actual_angles = _angles(angles)
    if any(abs(taught_angles[key] - actual_angles[key]) > ANGLE_TOLERANCE_DEG for key in taught_angles):
        raise ValueError('카메라를 기준 등록 때와 같은 좌우·상하 각도로 맞춰야 합니다.')
    sign, right = _settings(reference.get('forward_image_sign'), reference.get('right_pan_deg'), taught_angles['1'])
    if kind == 'far_edge':
        _edge_pose(reference.get('right_pan_deg'), taught_angles['1'])
        _edge_pose(right, actual_angles['1'])
        return _far_edge_error(reference, target, sign)
    current = _corners(target)
    h = _image_homography(_corners(reference))
    # Undo perspective with the taught floor square. Pure translation of the
    # chassis translates all four rectified points by the same amount.
    floor = np.linalg.inv(h)
    points = _map(floor, current)
    center_image = _map(_image_homography(current), _MID)
    delta = _map(floor, center_image)[0] - _MID
    forward, across = _track_axes(h, sign, right - taught_angles['1'])
    along, cross = float(delta.dot(forward)), float(delta.dot(across))

    nxt = np.roll(points, -1, axis=0)
    area = .5 * abs(np.sum(points[:, 0]*nxt[:, 1] - points[:, 1]*nxt[:, 0]))
    scale = math.sqrt(area)
    # Fit shape independent of the contour's starting corner and winding.
    # Equal centers alone would accept a different scale, shear or body yaw.
    offsets = points - points.mean(axis=0)
    expected = scale * (_UNIT - _MID)
    shape_error = min(float(np.linalg.norm(offsets - np.roll(order, k, axis=0), axis=1).max())
                      for order in (expected, expected[::-1]) for k in range(4))
    scale_error = abs(scale - 1.)
    reachable = abs(cross) <= CROSS_TOLERANCE and scale_error <= SCALE_TOLERANCE and shape_error <= SHAPE_TOLERANCE
    geometry = dict(along=along, cross=cross, scale_error=scale_error, shape_error=shape_error,
                    reachable=reachable, aligned=reachable and abs(along) <= ALONG_TOLERANCE)
    aspect = target.get('image_aspect')
    if (max(abs(right - taught_angles['1']), abs(right - actual_angles['1'])) <= FAR_EDGE_PAN_TOLERANCE_DEG
            and supports_square_side_view(dict(reference, image_aspect=aspect))):
        view = _square_side_view(current)
        if view is None:
            return dict(geometry, reachable=False, aligned=False)
        return _side_balance(geometry, view[0], view[1], sign, aspect)
    if aspect is not None:
        # A live contour without an observable side-on perspective cannot
        # establish the requested symmetric pose even if its centroid matches.
        return dict(geometry, reachable=False, aligned=False)
    return geometry
