"""Cube grasping from camera detections and vertical lifting from joint feedback."""
import base64
import copy
import math
import os
import threading
import time
import uuid

import cv2
import numpy as np

from cube_detector import detect_cubes
from cube_top import visible_top
from grasp_api import GraspController, GraspError
from grasp_hardware import angle
from grasp_kinematics import ArmModel, ray_to_height
from grasp_vision import fingerprint, iou
from look_hardware import chassis_ownership, jetank_directory, new_servo_bus
from grab_base_motion import BaseNudger, default_config, validate_motion_config
from saved_cube_lift import SavedCubeLift
from warehouse_edge import detect_warehouse_edge
from warehouse_vision import detect_warehouse


ALIASES = {
    'b': 'blue', 'blue': 'blue', '파랑': 'blue', '파란색': 'blue', '파란': 'blue',
    'r': 'red', 'red': 'red', '빨강': 'red', '빨간색': 'red', '빨간': 'red',
    'g': 'green', 'green': 'green', '초록': 'green', '초록색': 'green', '녹색': 'green',
}


def normalize_color(value):
    if not isinstance(value, str) or value.strip().lower() not in ALIASES:
        raise GraspError('UNSUPPORTED_COLOR', '빨강(r), 초록(g), 파랑(b) 중 하나를 지정하세요.')
    return ALIASES[value.strip().lower()]


def color_boxes(frame, color):
    boxes = [box for box in detect_cubes(frame) if box['color'] == color]
    for box in boxes:
        top = visible_top(frame, box)
        if top is not None:
            box.update(top)
    return boxes


def uncertain_box(box):
    if box.get('split'):
        return True
    if box.get('top_complete') and box.get('top_corners_px') and box.get('top_center_px'):
        return False
    return (box.get('clipped') or
            max(box['width'], box['height']) > 1.5 * min(box['width'], box['height']))


def floor_center(box, camera, edge_mm, floor_z_mm=0.):
    """Locate a standing cube from its top plane or its visible floor contact."""
    if isinstance(floor_z_mm, bool) or not isinstance(floor_z_mm, (float, int)) or not math.isfinite(floor_z_mm):
        raise ValueError('Invalid calibrated floor height')
    if box.get('top_complete'):
        # A clipped lower face has no observable floor contact. Project the
        # four visible top corners onto the known top plane and check the 30 mm
        # square before accepting the grasp position.
        corners = np.asarray([ray_to_height(p, camera, floor_z_mm + edge_mm)[:2]
                              for p in box['top_corners_px']])
        lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        diagonals = np.linalg.norm(corners[:2] - corners[2:], axis=1)
        if (np.all(abs(lengths / edge_mm - 1.) <= .22) and
                np.all(abs(diagonals / (edge_mm * math.sqrt(2.)) - 1.) <= .18)):
            center = np.mean(corners, axis=0)
            return [float(center[0]), float(center[1]), floor_z_mm + edge_mm / 2.]
    if box.get('clipped'):
        raise ValueError('Clipped cube needs a complete top matching the measured cube size')
    front = ray_to_height([box['cx'], box['y'] + box['height'] - 0.5], camera, floor_z_mm)
    eye = np.asarray(camera['base_from_camera'], dtype=float)[:2, 3]
    direction = front[:2] - eye
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        raise ValueError('Cube floor point is beneath the camera')
    center = front[:2] + direction / length * edge_mm / 2.
    return [float(center[0]), float(center[1]), floor_z_mm + edge_mm / 2.]


def choose_nearest(detections, color, camera=None, edge_mm=None, floor_z_mm=0.):
    candidates = [dict(d) for d in detections if d.get('color') == color]
    if not candidates:
        raise GraspError('NO_TARGET', '화면에 선택한 색의 큐브가 없습니다.', {'color': color})
    uncertain = [d for d in candidates if uncertain_box(d)]
    if uncertain:
        # Skipping an uncertain candidate could silently select a farther cube.
        raise GraspError('AMBIGUOUS_TARGET', '같은 색 큐브가 잘렸거나 붙어서 구분이 어렵습니다. 큐브 전체가 서로 떨어져 보이게 놓아주세요.',
                         {'color': color, 'ambiguous_count': len(uncertain)})
    valid = candidates
    excluded = 0
    calibrated = camera is not None and edge_mm is not None
    for box in valid:
        if calibrated:
            try:
                center = floor_center(box, camera, edge_mm, floor_z_mm)
            except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
                raise GraspError('INVALID_CAMERA_GEOMETRY', '큐브의 거리 계산에 실패했습니다.', {'reason': str(exc)})
            if not all(math.isfinite(v) for v in center):
                raise GraspError('INVALID_CAMERA_GEOMETRY', '큐브의 작업면 좌표를 계산하지 못했습니다.')
            box.update(center_mm=center, distance_mm=math.hypot(center[0], center[1]))
        else:
            box.update(center_mm=None, distance_mm=None)
    if calibrated:
        valid.sort(key=lambda d: (d['distance_mm'], d['x']))
        method = 'calibrated_floor_distance'
    elif any(d.get('clipped') for d in valid):
        # Bottom pixels at the frame boundary tie no matter how close the
        # cubes are. Compare a like feature for all cubes on the same floor.
        complete_tops = all(d.get('top_complete') for d in valid)
        def top_height(d):
            return d['top_center_px'][1] if complete_tops else d['y']
        valid.sort(key=lambda d: (-top_height(d), -d['area'], d['x']))
        method = 'image_top_estimate'
    else:
        # This is only an uncalibrated preview, never an executable distance.
        valid.sort(key=lambda d: (-(d['y'] + d['height']), -d['area'], d['x']))
        method = 'image_bottom_estimate'
    return {'target': valid[0], 'candidates': valid, 'excluded_count': excluded,
            'selection_method': method,
            'distance_reference': 'robot_base_xy_origin' if calibrated else None,
            'distance_is_estimate': True}


def warehouse_cube_boxes(frame, color, reference=None):
    """Exclude color matches whose floor contact is outside the visible warehouse."""
    shape = detect_warehouse(frame)
    full = shape is not None
    if not full:
        shape = detect_warehouse_edge(frame, reference=reference)
    if shape is None:
        raise GraspError('WAREHOUSE_NOT_VISIBLE', '최신 영상에서 창고 테두리를 확인할 수 없습니다.')
    h,w = frame.shape[:2]
    if full:
        corners = np.asarray(shape['corners'], dtype=np.float32)
        def inside(x, y):
            return cv2.pointPolygonTest(corners, (x,y), False) >= 0
    else:
        # Both side stripes diverge towards the near edge. For the supported
        # partial view the near edge is out of frame; use only visible pixels.
        (a,b), (left,right) = shape['anchors'], shape['sides']
        def inside(x, y):
            edge_y = a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
            return (y >= edge_y and 0 <= y < 1
                    and a[0] + left[0]/left[1]*(y-a[1]) <= x
                    <= b[0] + right[0]/right[1]*(y-b[1]))
    return [box for box in color_boxes(frame, color)
            if inside(float(box['cx'])/w, (min(h, box['y']+box['height'])-.5)/h)]


class ColorGraspController(GraspController):
    def __init__(self, *args, **kwargs):
        self.ownership_factory = kwargs.pop('ownership_factory', chassis_ownership)
        self.activity_guard = kwargs.pop('activity_guard', lambda: None)
        self.warehouse_provider = kwargs.pop('warehouse_provider', lambda: {})
        self.warehouse_reference_provider = kwargs.pop('warehouse_reference_provider', lambda: None)
        self.on_base_motion = kwargs.pop('on_base_motion', lambda: None)
        self.nudger_factory = kwargs.pop('nudger_factory', BaseNudger)
        self.saved_lift_bus_factory = kwargs.pop('saved_lift_bus_factory', new_servo_bus)
        self.hardware_runtime_required = kwargs.get('executor_factory') is None
        super().__init__(*args, **kwargs)
        self.config.setdefault('base_motion', default_config())
        self.color_requests = {}

    def color_missing(self):
        missing = list(self.missing(True))
        cube = self.config.get('cube', {})
        edge = cube.get('edge_mm')
        if (isinstance(edge, bool) or not isinstance(edge, (int, float))
                or not math.isfinite(edge) or not 5 <= edge <= 100
                or cube.get('dimensions_verified') is not True):
            missing.append('cube_dimensions')
        if self.hardware_runtime_required:
            try:
                root = jetank_directory()
                available = all(os.access(str(root / name), os.R_OK) for name in
                                ('servo_bus.lock', 'joystick_drive.lock')) and os.access('/dev/ttyTHS1', os.R_OK | os.W_OK)
            except RuntimeError:
                available = False
            if not available:
                missing.append('hardware_runtime')
        return sorted(set(missing))

    def status(self):
        result = super().status()
        profile = self.config.get('saved_cube_lift')
        result['color_grab'] = {'supported_colors': ['blue', 'red', 'green'],
                                'missing': self.color_missing(),
                                'ready': not self.color_missing(),
                                'cube_edge_mm': self.config.get('cube', {}).get('edge_mm'),
                                'base_motion': self.base_motion_status(),
                                'warehouse_ready': self.warehouse_ready(),
                                'saved_lift': None if profile is None else {
                                    'station': profile['station'],
                                    'target_shoulder_tick': profile['target_shoulder_tick']}}
        return result

    def warehouse_ready(self):
        state = self.warehouse_provider()
        return (state.get('direction') == 'warehouse' and state.get('phase') == 'done'
                and not state.get('busy') and state.get('chassis_aligned') is True)

    def require_warehouse(self):
        if not self.warehouse_ready():
            raise GraspError('WAREHOUSE_VIEW_REQUIRED', '창고 주시를 실행하고 정렬 완료를 확인해 주세요.')

    def _warehouse_boxes(self, frame, color):
        reference = self.warehouse_reference_provider()
        if reference is None:
            return warehouse_cube_boxes(frame, color)
        return warehouse_cube_boxes(frame, color, reference=reference)

    def require_face_alignment(self, model, edge):
        corners = self.selection.get('top_corners_px')
        if not self.selection.get('top_complete') or corners is None:
            raise GraspError('CUBE_FACE_UNKNOWN', '큐브 양면을 잡을 수 있도록 윗면 전체가 보여야 합니다.')
        try:
            z = self.config['geometry']['floor_z_mm'] + edge
            xy = np.asarray([ray_to_height(p, self.config['camera'], z)[:2] for p in corners])
            axes = np.roll(xy, -1, axis=0) - xy
            lengths = np.linalg.norm(axes, axis=1)
            direction = np.array([model.yaw_cos, model.yaw_sin])
            alignment = abs(axes.dot(direction)) / np.maximum(lengths, 1.e-6)
            if (xy.shape == (4, 2) and np.all(abs(lengths / edge - 1.) <= .22)
                    and np.count_nonzero(alignment >= math.cos(math.radians(12.))) == 2
                    and np.count_nonzero(alignment <= math.sin(math.radians(12.))) == 2):
                facing = min(1., float(np.mean(alignment[alignment >= math.cos(math.radians(12.))])))
                return edge * (facing + math.sqrt(1.-facing*facing))
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
            pass
        raise GraspError('CUBE_FACE_UNALIGNED', '가장 가까운 큐브의 양면이 집게와 나란하지 않습니다.')

    def saved_height(self, model):
        profile = self.config.get('saved_cube_lift', {})
        ticks_pair = [profile.get('target_shoulder_tick'), profile.get('target_elbow_tick')]
        if any(type(tick) is not int or not 0 <= tick <= 1023 for tick in ticks_pair):
            raise GraspError('SAVED_LIFT_MISSING', '실제 들어 올려 저장한 목표 높이가 필요합니다.')
        try:
            return float(model.check_pose([angle(tick) for tick in ticks_pair])[2])
        except ValueError as exc:
            raise GraspError('SAVED_LIFT_PATH', '현재 팔 보정과 저장 높이가 맞지 않습니다.') from exc

    def base_motion_status(self):
        cfg = dict(default_config(), **self.config.get('base_motion', {}))
        missing = []
        try:
            validate_motion_config(cfg)
        except GraspError as exc:
            missing = [exc.code]
        return {'enabled': cfg.get('enabled') is True,
                'ready': cfg.get('enabled') is True and not missing,
                'missing': missing, 'max_step_mm': cfg['max_step_mm'],
                'max_total_mm': cfg['max_total_mm'], 'max_attempts': cfg['max_attempts']}

    def _travel_pose(self, pose, cfg):
        self.validate_camera_pose(pose)
        ArmModel(self.config).check_pose(pose['q_deg'])
        if max(abs(a-b) for a, b in zip(pose['q_deg'], cfg['travel_q_deg'])) > cfg['travel_pose_tolerance_deg']:
            raise GraspError('BASE_TRAVEL_POSE_REQUIRED', '앞뒤 이동 전에 팔을 보정된 이동 자세에 놓아주세요.')

    def _plan_or_direction(self, pose, edge, allow_reposition, remaining_mm=None, direction=None,
                           auto_lift=False):
        """Return an arm plan or a bounded repositioning plan.

        Hypothetical plans are discarded: after travel, only a new observation
        and a newly checked arm pose may be used for the actual trajectory.
        """
        model = ArmModel(self.config)
        target = self.selection['center_mm']
        grip_width = self.require_face_alignment(model, edge) if auto_lift else edge
        opening_width = grip_width if auto_lift else edge * math.sqrt(2.)
        closing_width = grip_width - self.config['gripper']['max_compression_mm']
        lift_height = self.saved_height(model) if auto_lift else None
        def optimize(q, xyz):
            if auto_lift:
                return model.optimize(q, xyz, opening_width, lift_z_mm=lift_height)
            return model.optimize(q, xyz, opening_width)
        try:
            plan = optimize(pose['q_deg'], target)
            plan.update(closing_mm=closing_width, grip_width_mm=grip_width)
            return plan, None
        except ValueError as exc:
            reason = str(exc)
        if not allow_reposition or self.config['base_motion'].get('enabled') is not True:
            raise GraspError('NO_FEASIBLE_GRASP', '가장 가까운 큐브에 팔이 닿는 경로가 없습니다.', {'reason': reason})
        # These causes cannot be repaired by translating the chassis along X.
        current_q = pose['q_deg']
        current_tip = model.check_pose(current_q)
        lateral = model.arm_coordinates(target)[1]
        tolerance = self.config['limits']['lateral_tolerance_mm']
        if ('TOO_WIDE' in reason or
                (abs(model.yaw_sin) < 1e-8 and abs(lateral) > tolerance)):
            raise GraspError('NO_FEASIBLE_GRASP', '앞뒤 이동으로 해결할 수 없는 집게 폭 또는 좌우 정렬 문제입니다.', {'reason': reason})
        cfg = validate_motion_config(self.config['base_motion'])
        self.validate_camera_pose(pose)
        # If the arm is extended, plan the stationary move to its measured
        # travel pose first. Both the wheel feasibility check and the future
        # arm approach must start from the pose the hardware will occupy.
        planned_q = current_q
        travel_segment = None
        travel_q = cfg['travel_q_deg']
        tolerance_deg = cfg['travel_pose_tolerance_deg']
        if max(abs(a-b) for a, b in zip(current_q, travel_q)) > tolerance_deg:
            try:
                travel_tip = model.check_pose(travel_q)
                travel_segment = model.cartesian_segment(current_tip, travel_tip, current_q)
                planned_q = travel_segment['samples'][-1]['q_deg']
                if max(abs(a-b) for a, b in zip(planned_q, travel_q)) > tolerance_deg:
                    raise ValueError('TRAVEL_POSE_BRANCH_MISMATCH')
            except ValueError as exc:
                raise GraspError('BASE_TRAVEL_POSE_REQUIRED', '팔을 차체 이동 자세로 옮길 경로가 없습니다.',
                                 {'reason': str(exc)})
        remaining = cfg['max_total_mm'] if remaining_mm is None else min(remaining_mm, cfg['max_total_mm'])
        if remaining <= cfg['coast_mm']:
            raise GraspError('BASE_MOTION_LIMIT', '앞뒤 미세 이동 거리 한도에 도달했습니다.')
        # The tracks always translate along chassis X. At right-facing yaw
        # this aligns the target across the arm plane instead of extending reach.
        distances = list(np.linspace(min(cfg['max_step_mm'], remaining), remaining, 4))
        if abs(model.yaw_sin) > 1e-8:
            centered = abs(lateral / model.yaw_sin)
            if 0. < centered <= remaining:
                distances.append(centered)
        for distance in sorted(set(distances)):
            for sign in ((direction,) if direction is not None else (1, -1)):
                if self.cancel.is_set():
                    raise InterruptedError('Grasp cancelled')
                hypothetical = list(target)
                hypothetical[0] -= sign * float(distance)
                radial, cross, _ = model.arm_coordinates(hypothetical)
                if radial <= 0 or abs(cross) > tolerance + 1e-9:
                    continue
                try:
                    candidate = optimize(planned_q, hypothetical)
                except ValueError:
                    continue
                travel_segments = {} if travel_segment is None else {'travel': travel_segment}
                return dict(requires_reposition=True, direction=sign, segments=travel_segments,
                            opening_mm=candidate['opening_mm'],
                            closing_mm=closing_width, grip_width_mm=grip_width), sign
        raise GraspError('NO_FEASIBLE_GRASP', '허용된 앞뒤 미세 이동 범위에서도 잡을 경로가 없습니다.', {'reason': reason})

    def _reobserve_after_motion(self, stopped_at, previous_frame, direction, distance_bound, cancel):
        """Reacquire the selected cube, never call choose_nearest after moving."""
        deadline = time.monotonic() + 2.
        image = None
        while time.monotonic() < deadline:
            if cancel.is_set():
                raise InterruptedError('Grasp cancelled')
            candidate = self.fresh_frame()
            captured = candidate.get('captured_at')
            read_started = candidate.get('capture_started_at')
            if (isinstance(captured, (int, float)) and math.isfinite(captured)
                    and isinstance(read_started, (int, float)) and math.isfinite(read_started)
                    and stopped_at + .25 <= read_started <= captured <= time.monotonic()
                    and candidate['frame_id'] > previous_frame):
                image = candidate
                break
            if cancel.wait(.03):
                raise InterruptedError('Grasp cancelled')
        if image is None:
            raise GraspError('STALE_CAMERA', '정지한 뒤 촬영된 새 영상이 없습니다.')
        if list(image['frame'].shape[1::-1]) != self.config['camera']['image_size']:
            raise GraspError('CAMERA_SIZE_CHANGED', '카메라 해상도가 보정 당시와 다릅니다.')
        old = self.selection
        matches = []
        boxes = self._warehouse_boxes if old.get('warehouse_scope') else color_boxes
        for box in boxes(image['frame'], old['color']):
            if uncertain_box(box):
                continue
            bbox = [box[k] for k in ('x', 'y', 'width', 'height')]
            fp = fingerprint(image['frame'], bbox)
            if iou(bbox, old['bbox_px']) < .60 or float(np.mean(np.abs(fp-old['fingerprint']))) >= .10:
                continue
            center = floor_center(box, self.config['camera'], self.config['cube']['edge_mm'],
                                  self.config['geometry']['floor_z_mm'])
            if not all(math.isfinite(v) for v in center):
                continue
            progress = direction * (old['center_mm'][0] - center[0])
            if (progress < .3 or progress > distance_bound + 1.
                    or abs(center[1]-old['center_mm'][1]) > 1.5):
                continue
            matches.append((box, bbox, fp, center, progress))
        if len(matches) != 1:
            raise GraspError('BASE_TARGET_LOST', '앞뒤 이동 후 같은 큐브의 위치를 확실히 확인할 수 없어 멈췄습니다.')
        box, bbox, fp, center, progress = matches[0]
        with self.lock:
            # A newly exposed full cube may switch from top to floor evidence.
            for field in ('top_corners_px', 'top_center_px', 'top_complete'):
                self.selection.pop(field, None)
            self.selection.update(box, label='cube', bbox_px=bbox, fingerprint=fp, center_mm=center,
                                  distance_mm=math.hypot(center[0], center[1]),
                                  selected_frame_id=image['frame_id'], selected_at=time.time())
        return progress

    def _observe_color(self, color, require_calibrated=False, warehouse_scope=False):
        image = self.fresh_frame()
        camera = self.config['camera']
        calibrated = (camera.get('intrinsics') is not None
                      and camera.get('base_from_camera') is not None
                      and 'cube_dimensions' not in self.color_missing()
                      and self.config['verified'].get('camera_extrinsics') is True
                      and self.config['verified'].get('floor_plane') is True)
        if calibrated and list(image['frame'].shape[1::-1]) != camera['image_size']:
            raise GraspError('CAMERA_SIZE_CHANGED', '카메라 해상도가 보정 당시와 다릅니다.')
        if require_calibrated and not calibrated:
            raise GraspError('CALIBRATION_REQUIRED', '거리 보정과 큐브 크기 확인이 필요합니다.')
        # Preview does not read servos, so even a calibrated preview cannot
        # certify the physical camera pose. Execution checks that pose below.
        boxes = self._warehouse_boxes if warehouse_scope else color_boxes
        result = choose_nearest(boxes(image['frame'], color), color,
                                camera if calibrated else None,
                                self.config.get('cube', {}).get('edge_mm') if calibrated else None,
                                self.config['geometry']['floor_z_mm'] if calibrated else 0.)
        result.update(color=color, frame_id=image['frame_id'], age_ms=image['age_ms'],
                      missing_calibration=self.color_missing(),
                      camera_pose_verified=False)
        return image, result

    def verify_target(self):
        if not self.selection or self.selection.get('label') != 'cube':
            return super().verify_target()
        image = self.fresh_frame()
        matches = []
        for box in color_boxes(image['frame'], self.selection['color']):
            if uncertain_box(box):
                continue
            bbox = [box[k] for k in ('x', 'y', 'width', 'height')]
            if (iou(bbox, self.selection['bbox_px']) >= .80
                    and float(np.mean(np.abs(fingerprint(image['frame'], bbox)
                                             - self.selection['fingerprint']))) < .10):
                center = floor_center(box, self.config['camera'], self.config['cube']['edge_mm'],
                                      self.config['geometry']['floor_z_mm'])
                if np.linalg.norm(np.asarray(center) - self.selection['center_mm']) <= 3.:
                    matches.append(box)
        if len(matches) != 1:
            raise GraspError('TARGET_CHANGED', '선택한 큐브가 움직였거나 가려졌습니다. 다시 선택하세요.')
        return matches[0]

    def move_optimization(self, payload):
        if self.selection and self.selection.get('label') == 'cube':
            raise GraspError('COLOR_GRAB_REQUIRED', '색상 큐브는 grab(색)으로 새로 선택하고 실행하세요.')
        return super().move_optimization(payload)

    def _run_job(self, kind, plan, expected, cancel):
        # The existing explicit lift route must also exclude chassis driving.
        if not self.selection or self.selection.get('label') != 'cube':
            return super()._run_job(kind, plan, expected, cancel)
        try:
            with self.ownership_factory():
                self.activity_guard()
                if cancel.is_set():
                    raise InterruptedError('Grasp cancelled')
                return super()._run_job(kind, plan, expected, cancel)
        except BaseException as exc:
            with self.lock:
                self.state.update(phase='STOPPED' if cancel.is_set() else 'FAULT', busy=False,
                                  error=str(exc), error_code=getattr(exc, 'code', 'EXECUTION_FAILED'))

    def _missing_lift_calibration(self):
        required = ('joint_axes_and_zero', 'tool_contact_point', 'floor_plane',
                    'collision_envelope', 'servo_load_thresholds')
        missing = [key for key in required if self.config['verified'].get(key) is not True]
        if self.config.get('hardware_enabled') is not True:
            missing.append('hardware_enabled')
        if any(self.config['camera']['pose_ticks'].get(key) is None for key in ('1', '5')):
            missing.append('fixed_camera_pose')
        gripper = self.config['gripper']
        if (gripper.get('contact_load_raw') is None or gripper.get('maximum_load_raw') is None
                or self.config['limits'].get('maximum_servo_load_raw') is None):
            missing.append('load_limits')
        return missing

    def _lift_held(self, payload):
        """Plan a relative rise from the encoders, without selecting a camera target."""
        mode = payload.get('mode', 'preview')
        if mode not in ('preview', 'execute') or 'color' in payload or 'plan_id' in payload:
            raise ValueError('lift_held takes a height and preview or execute mode')
        height = payload.get('lift_height_mm', 50)
        pitch_limit = payload.get('max_pitch_change_deg')
        if (pitch_limit is not None and
                (type(pitch_limit) not in (int, float) or not math.isfinite(pitch_limit)
                 or not 0 < pitch_limit <= 30.)):
            raise ValueError('max_pitch_change_deg must be in (0, 30]')
        rid = payload.get('request_id')
        with self.lock:
            if mode == 'execute':
                if payload.get('confirm_grasp') is not True:
                    raise GraspError('CONFIRM_GRASP', '큐브가 집게에 잡혀 있는지 확인해 주세요.')
                if not isinstance(rid, str) or not 1 <= len(rid) <= 100:
                    raise ValueError('A unique request_id is required')
                previous = self.requests.get(rid)
                if previous:
                    if (previous['kind'] != 'lift_held' or isinstance(height, bool)
                            or previous['lift_height_mm'] != height
                            or previous.get('max_pitch_change_deg') != pitch_limit):
                        raise GraspError('REQUEST_ID_CONFLICT', '다른 작업에서 사용한 요청 ID입니다.')
                    return dict(job_id=previous['job_id'], duplicate=True, status=dict(self.state))
                if sum(r['kind'] == 'lift_held' for r in self.requests.values()) >= 512:
                    raise GraspError('REQUEST_HISTORY_FULL', '올리기 작업 기록이 가득 찼습니다.')
            self.idle()
            missing = self._missing_lift_calibration()
            if mode == 'execute':
                if missing:
                    raise GraspError('CALIBRATION_REQUIRED', '팔과 집게 보정이 끝나야 실제로 올릴 수 있습니다.',
                                     {'missing': missing})
                self.validate_lift_limits()
                self.cancel = threading.Event()
            model = ArmModel(self.config)
            with self.ownership_factory():
                self.activity_guard()
                pose = self.pose_provider()
                if mode == 'execute':
                    self.validate_camera_pose(pose)
                try:
                    plan = model.lift_from_pose(pose['q_deg'], height, max_pitch_change_deg=pitch_limit)
                except ValueError as exc:
                    if str(exc).startswith('LIFT_TOOL_PITCH_LIMIT'):
                        raise GraspError('LIFT_TOOL_PITCH_LIMIT', '요청한 높이까지 올리면 집게가 허용 각도보다 더 기울어집니다.',
                                         {'reason': str(exc)}) from exc
                    raise
            segment = plan['segments']['lift']
            summary = {k: plan[k] for k in ('start_xyz_mm', 'lift_xyz_mm', 'lift_height_mm',
                                           'max_tool_pitch_change_deg')}
            summary.update(start_q_deg=list(pose['q_deg']), target_q_deg=segment['samples'][-1]['q_deg'],
                           duration_s=segment['duration_s'])
            if mode == 'preview':
                return dict(mode='preview', lift=summary, missing_calibration=missing)
            if self.cancel.is_set():
                raise GraspError('CANCELLED', '들어 올리기가 취소되었습니다.')
            job = uuid.uuid4().hex
            if pitch_limit is not None:
                plan['max_pitch_change_deg'] = pitch_limit
            self.requests[rid] = dict(kind='lift_held', job_id=job, lift_height_mm=height,
                                      max_pitch_change_deg=pitch_limit)
            self.plan = None
            self.selection = None
            self.state.update(phase='LIFT_RUNNING', stage='checking_grip', busy=True, job_id=job,
                              lift=summary, error=None, error_code=None, contact=None, verified_grasp=False)
            self.thread = threading.Thread(target=self._run_held_lift, args=(model, plan, self.cancel), daemon=True)
            self.thread.start()
            return dict(job_id=job, lift=summary, status=dict(self.state))

    def _run_held_lift(self, model, plan, cancel):
        def emit(stage):
            with self.lock:
                self.state['stage'] = stage
        segment = plan['segments']['lift']
        error = code = None
        try:
            with self.ownership_factory():
                self.activity_guard()
                if cancel.is_set():
                    raise InterruptedError('Lift cancelled')
                executor = self.executor_factory(self.config, model, cancel, emit, self.fresh_frame)
                try:
                    executor.open_held_lift(segment['samples'][0]['q_deg'], plan)
                    executor.segment('lift', segment)
                    actual_tip = model.check_pose(executor.current_pose()['q_deg'])
                    rise = float(actual_tip[2] - plan['start_xyz_mm'][2])
                    with self.lock:
                        self.state['lift']['encoder_rise_mm'] = round(rise, 2)
                    if abs(rise - plan['lift_height_mm']) > min(2., .1 * plan['lift_height_mm']):
                        raise GraspError('LIFT_HEIGHT_MISSED', '관절에서 읽은 높이가 목표에 도달하지 않았습니다.')
                finally:
                    executor.close()
        except BaseException as exc:
            error, code = str(exc), getattr(exc, 'code', 'EXECUTION_FAILED')
        finally:
            phase = 'STOPPED' if cancel.is_set() else ('FAULT' if code else 'LIFT_ARM_AT_HEIGHT')
            with self.lock:
                self.state.update(busy=False, phase=phase, stage=phase, error=error, error_code=code)

    def _saved_lift(self, payload):
        mode, rid = payload.get('mode', 'preview'), payload.get('request_id')
        if (mode not in ('preview', 'execute')
                or any(key in payload for key in ('color', 'plan_id', 'lift_height_mm'))):
            raise ValueError('저장 높이 올리기는 별도의 목표 높이 또는 색을 받지 않습니다.')
        with self.lock:
            if mode == 'execute':
                if payload.get('confirm_grasp') is not True:
                    raise GraspError('CONFIRM_GRASP', '큐브 양면을 집게가 잡았는지 확인해 주세요.')
                if not isinstance(rid, str) or not 1 <= len(rid) <= 100:
                    raise ValueError('100자 이내의 request_id가 필요합니다.')
                previous = self.requests.get(rid)
                if previous:
                    if previous['kind'] != 'lift_saved':
                        raise GraspError('REQUEST_ID_CONFLICT', '다른 작업에서 사용한 요청 ID입니다.')
                    return dict(job_id=previous['job_id'], duplicate=True, status=dict(self.state))
                if sum(r['kind'] == 'lift_saved' for r in self.requests.values()) >= 512:
                    raise GraspError('REQUEST_HISTORY_FULL', '저장 높이 올리기 작업 기록이 가득 찼습니다.')
            self.idle()
            if not self.config.get('saved_cube_lift'):
                raise GraspError('SAVED_LIFT_MISSING', '이 장비에 저장된 큐브 올리기 높이가 없습니다.')
            cancel = threading.Event()
            if mode == 'execute':
                self.cancel = cancel
            lift = SavedCubeLift(ArmModel(self.config), cancel)
            with self.ownership_factory():
                self.activity_guard()
                bus = self.saved_lift_bus_factory((2,))
                try:
                    bus.open()
                    _, summary = lift.inspect(bus)
                finally:
                    bus.close()
            if mode == 'preview':
                return dict(mode='preview', saved_lift=summary)
            if cancel.is_set():
                raise GraspError('CANCELLED', '들어 올리기를 멈췄습니다.')
            job = uuid.uuid4().hex
            self.requests[rid] = dict(kind='lift_saved', job_id=job)
            self.plan = self.selection = None
            self.state.update(phase='LIFT_RUNNING', stage='lifting_saved', busy=True, job_id=job,
                              lift=dict(summary, mode='saved'), error=None, error_code=None,
                              contact=None, verified_grasp=False)
            self.thread = threading.Thread(target=self._run_saved_lift, args=(lift, cancel), daemon=True)
            self.thread.start()
            return dict(job_id=job, saved_lift=summary, status=dict(self.state))

    def _run_saved_lift(self, lift, cancel):
        error = code = result = None
        try:
            with self.ownership_factory():
                self.activity_guard()
                if cancel.is_set():
                    raise InterruptedError('들어 올리기를 멈췄습니다.')
                self.fresh_frame()
                bus = self.saved_lift_bus_factory((2,))
                try:
                    bus.open()
                    result = lift.run(bus)
                finally:
                    bus.close()
        except Exception as exc:
            error, code = str(exc), getattr(exc, 'code', 'EXECUTION_FAILED')
        finally:
            phase = 'STOPPED' if cancel.is_set() else ('FAULT' if code else 'LIFT_ARM_AT_HEIGHT')
            with self.lock:
                if result is not None:
                    self.state['lift'] = dict(self.state['lift'], **result)
                self.state.update(busy=False, phase=phase, stage=phase, error=error, error_code=code)

    def grab(self, payload):
        if isinstance(payload, str):
            payload = {'color': payload, 'request_id': uuid.uuid4().hex}
        if 'action' in payload:
            if payload['action'] == 'lift_saved':
                return self._saved_lift(payload)
            if payload['action'] != 'lift_held':
                raise ValueError('Unknown grab action')
            return self._lift_held(payload)
        if 'color' not in payload:
            return super().grab(payload)
        color = normalize_color(payload['color'])
        mode = payload.get('mode', 'execute')
        if mode not in ('preview', 'execute'):
            raise ValueError('mode must be preview or execute')
        allow_reposition = payload.get('allow_reposition', True)
        auto_lift = payload.get('auto_lift', False)
        if not isinstance(allow_reposition, bool) or not isinstance(auto_lift, bool):
            raise ValueError('allow_reposition and auto_lift must be true or false')
        requested_at = time.monotonic()
        with self.lock:
            rid = payload.get('request_id')
            if mode == 'execute':
                if not isinstance(rid, str) or not 1 <= len(rid) <= 100:
                    raise ValueError('A unique request_id is required')
                if rid in self.color_requests:
                    old = self.color_requests[rid]
                    if (old['color'] != color or old['allow_reposition'] != allow_reposition
                            or old['auto_lift'] != auto_lift):
                        raise GraspError('REQUEST_ID_CONFLICT', '같은 요청 ID에 다른 색이나 이동 옵션을 사용할 수 없습니다.')
                    return dict(old, duplicate=True, status=dict(self.state))
                if rid in self.requests:
                    raise GraspError('REQUEST_ID_CONFLICT', '이미 사용한 요청 ID입니다.')
            self.idle()
            if self.state['phase'] in ('HOLDING_UNVERIFIED', 'PICK_LIFT_DONE'):
                raise GraspError('HOLDING_OBJECT', '집게가 물체를 잡고 있을 수 있습니다. 먼저 파지 상태를 확인하세요.')
            if mode == 'execute':
                if len(self.color_requests) >= 512:
                    raise GraspError('REQUEST_HISTORY_FULL', '요청 기록이 가득 찼습니다. 서버를 점검하세요.')
                self.cancel = threading.Event()
                self.plan = None
                self.state['contact'] = None
            if auto_lift:
                self.require_warehouse()
            image, observation = self._observe_color(color, warehouse_scope=auto_lift)
            if mode == 'preview':
                preview = image['frame'].copy()
                box = observation['target']
                x, y, w, h = (box[k] for k in ('x', 'y', 'width', 'height'))
                cv2.rectangle(preview, (x, y), (x+w, y+h), (0, 230, 255), 3)
                ok, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                observation['preview_jpeg'] = base64.b64encode(encoded.tobytes()).decode('ascii') if ok else None
                return observation
            missing = self.color_missing()
            if missing:
                raise GraspError('CALIBRATION_REQUIRED', '실제 잡기 전에 카메라·집게 보정과 실행 환경 확인이 필요합니다.',
                                 {'missing': missing, 'selection': observation})
            self.activity_guard()
            self.validate_execution_config()
            edge = self.config['cube']['edge_mm']
            gap_table = self.config['gripper']['gap_angle_table']
            if not gap_table[0][0] <= edge - self.config['gripper']['max_compression_mm'] <= gap_table[-1][0]:
                raise GraspError('INVALID_CALIBRATION', '큐브를 잡을 때의 집게 폭도 보정 범위에 있어야 합니다.')
            pose = self.pose_provider()
            self.validate_camera_pose(pose)
            # Use the same calibrated observation for selection. The later
            # identity check must confirm it rather than silently reranking.
            if observation['selection_method'] != 'calibrated_floor_distance':
                raise GraspError('CALIBRATION_REQUIRED', '거리 보정과 큐브 크기 확인이 필요합니다.')
            target = observation['target']
            # Do not silently switch to a farther cube if the nearest one is
            # beyond arm reach or outside the fixed-yaw arm plane.
            edge = self.config['cube']['edge_mm']
            bbox = [target[k] for k in ('x', 'y', 'width', 'height')]
            self.selection = dict(target, label='cube', bbox_px=bbox,
                                  object_id=uuid.uuid4().hex, selection_id=uuid.uuid4().hex,
                                  selected_frame_id=image['frame_id'], selected_at=time.time(),
                                  warehouse_scope=auto_lift,
                                  dimensions_mm={'width': edge, 'height': edge},
                                  fingerprint=fingerprint(image['frame'], bbox))
            # Open for the cube diagonal since its yaw is unknown. Reposition
            # only if a bounded shift yields a feasible full arm trajectory.
            plan, direction = self._plan_or_direction(pose, edge, allow_reposition, auto_lift=auto_lift)
            plan.update(plan_id=uuid.uuid4().hex, selection_id=self.selection['selection_id'],
                        created_at=time.time(), simulation_only=False, calibrated=True,
                        current_q_deg=list(pose['q_deg']), pose_positions=pose['positions'])
            self.verify_target()
            if self.cancel.is_set():
                raise GraspError('CANCELLED', '잡기 요청이 취소되었습니다.')
            self.plan = plan
            job = uuid.uuid4().hex
            response = {'job_id': job, 'plan_id': plan['plan_id'], 'color': color,
                        'target': target, 'selection_method': observation['selection_method'],
                        'allow_reposition': allow_reposition, 'auto_lift': auto_lift,
                        'requires_reposition': direction is not None}
            self.color_requests[rid] = response
            self.requests[rid] = {'kind': 'color_grab', 'plan_id': plan['plan_id'], 'job_id': job}
            # No eviction: an old request must never accidentally move twice.
            self.state.update(phase='COLOR_GRAB_RUNNING', busy=True, error=None,
                              error_code=None, stage='preparing',
                              base_motion={'attempts': 0, 'distance_bound_mm': 0., 'observed_mm': 0.},
                              job_id=job, color=color, verified_grasp=False, contact=None, lift=None,
                              duration_s=None,
                              stage_times_s={'preflight': round(time.monotonic()-requested_at, 3)})
            self.thread = threading.Thread(target=self._run_color_job,
                                           args=(copy.deepcopy(plan), edge, self.cancel, auto_lift, requested_at), daemon=True)
            self.thread.start()
            return dict(response, status=dict(self.state))

    def _run_color_job(self, plan, edge, cancel, auto_lift=False, requested_at=None):
        controller = None
        nudger = None
        failure = None
        failure_code = None
        stage_time = [time.monotonic()]
        requested_at = stage_time[0] if requested_at is None else requested_at
        def stage_finished(now):
            old_stage = self.state['stage']
            times = dict(self.state.get('stage_times_s', {}))
            times[old_stage] = round(times.get(old_stage, 0.) + now - stage_time[0], 3)
            self.state['stage_times_s'] = times
            stage_time[0] = now
        def emit(stage):
            stage = {'approach': 'approaching', 'descend': 'descending'}.get(stage, stage)
            with self.lock:
                if self.state['stage'] == stage:
                    return
                stage_finished(time.monotonic())
                self.state['stage'] = stage
        try:
            # Keep one chassis lock from the first correction through grasp.
            # Executor also owns the servo bus during chassis positioning.
            with self.ownership_factory():
                try:
                    self.activity_guard()
                    if cancel.is_set():
                        raise InterruptedError('Grasp cancelled')
                    if auto_lift:
                        self.require_warehouse()
                    self.verify_target()
                    controller = self.executor_factory(self.config, ArmModel(self.config), cancel, emit, self.fresh_frame)
                    reposition = plan.get('requires_reposition', False)
                    controller.open(plan['current_q_deg'], plan)
                    if reposition:
                        cfg = validate_motion_config(self.config['base_motion'])
                        travel_segment = plan.get('segments', {}).get('travel')
                        if travel_segment is not None:
                            controller.segment('travel', travel_segment)
                            self._travel_pose(controller.current_pose(), cfg)
                        nudger = self.nudger_factory(cfg)
                        direction = plan['direction']
                        used = observed = 0.
                        for attempt in range(1, cfg['max_attempts'] + 1):
                            controller.check()
                            self._travel_pose(controller.current_pose(), cfg)
                            self.activity_guard()
                            self.verify_target()
                            previous_frame = self.fresh_frame()['frame_id']
                            emit('repositioning')
                            with self.lock:
                                self.state['base_motion']['direction'] = direction
                            self.on_base_motion()
                            pulse = nudger.pulse(direction, cancel, cfg['max_total_mm']-used)
                            stopped_at = time.monotonic()
                            used += pulse['distance_bound_mm']
                            with self.lock:
                                self.state['base_motion'] = {'attempts': attempt, 'direction': direction,
                                                             'distance_bound_mm': used, 'observed_mm': observed}
                            emit('reobserving')
                            observed += self._reobserve_after_motion(stopped_at, previous_frame, direction,
                                                                     pulse['distance_bound_mm'], cancel)
                            if observed > cfg['max_total_mm']:
                                raise GraspError('BASE_MOTION_LIMIT', '영상에서 확인한 이동량이 한도를 넘었습니다.')
                            pose = controller.current_pose()
                            self._travel_pose(pose, cfg)
                            with self.lock:
                                self.state['base_motion']['observed_mm'] = observed
                            emit('replanning')
                            fresh_plan, next_direction = self._plan_or_direction(
                                pose, edge, True, cfg['max_total_mm']-used, direction, auto_lift=auto_lift)
                            controller.check()
                            if next_direction is None:
                                fresh_plan.update(plan_id=plan['plan_id'], selection_id=plan['selection_id'],
                                                  created_at=time.time(), simulation_only=False, calibrated=True,
                                                  current_q_deg=list(pose['q_deg']), pose_positions=pose['positions'])
                                controller.validate_plan(fresh_plan)
                                # A slow planning pass must not hide arm drift.
                                actual = controller.current_pose()
                                if max(abs(a-b) for a, b in zip(actual['q_deg'], pose['q_deg'])) > 1.2:
                                    raise GraspError('ARM_POSE_CHANGED', '다시 계획하는 동안 팔 자세가 변했습니다.')
                                self.verify_target()
                                plan = fresh_plan
                                with self.lock:
                                    self.plan = copy.deepcopy(plan)
                                break
                        else:
                            raise GraspError('BASE_MOTION_LIMIT', '허용된 횟수만큼 이동했지만 잡을 위치에 도달하지 못했습니다.')
                    emit('opening')
                    controller.gap(plan['opening_mm'])
                    self.verify_target()
                    emit('approaching')
                    controller.segment('approach', plan['segments']['approach'])
                    self.verify_target()
                    emit('descending')
                    controller.segment('descend', plan['segments']['descend'])
                    emit('closing')
                    if auto_lift:
                        contact = controller.gap(plan['closing_mm'], closing=True, hold_width_mm=plan['grip_width_mm'])
                    else:
                        contact = controller.gap(plan['closing_mm'], closing=True)
                    self.record_contact(contact, plan['plan_id'])
                    if auto_lift:
                        self.require_contact(plan['plan_id'])
                        emit('lifting_saved')
                        controller.segment('lifting_saved', plan['segments']['lift'])
                        actual_z = float(ArmModel(self.config).check_pose(controller.current_pose()['q_deg'])[2])
                        target_z = float(plan['lift_xyz_mm'][2])
                        if abs(actual_z - target_z) > 3.:
                            raise GraspError('LIFT_HEIGHT_MISSED', '관절에서 읽은 높이가 저장 높이에 도달하지 않았습니다.')
                        with self.lock:
                            self.state['lift'] = {'mode': 'saved', 'target_height_mm': target_z,
                                                  'final_height_mm': actual_z}
                    else:
                        emit('holding_for_confirmation')
                finally:
                    try:
                        if nudger is not None:
                            try:
                                nudger.close()
                            finally:
                                # Even an interrupted or failed write may have
                                # moved the chassis; retain consumed budgets.
                                if hasattr(nudger, 'status'):
                                    with self.lock:
                                        self.state['base_motion'].update(nudger.status())
                    finally:
                        if controller is not None:
                            controller.close()
        except BaseException as exc:
            failure = str(exc)
            failure_code = getattr(exc, 'code', 'EXECUTION_FAILED')
        finally:
            with self.lock:
                ended = time.monotonic()
                stage_finished(ended)
                final = 'PICK_LIFT_DONE' if auto_lift else 'HOLDING_UNVERIFIED'
                phase = 'STOPPED' if cancel.is_set() else ('FAULT' if failure else final)
                self.state.update(phase=phase, busy=False, error=failure, error_code=failure_code,
                                  verified_grasp=False, duration_s=round(ended-requested_at, 3))
