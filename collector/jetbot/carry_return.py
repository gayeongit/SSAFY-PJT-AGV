"""Lift a held red cube at the right warehouse, then turn the arm left.

The wall and the sweep envelope are physical measurements. The arm model is
used to check the rising path, never to certify an unmeasured wall clearance.
The caller owns the chassis lock throughout. Neither wheels nor jaw are written.
"""
from functools import partial
import json
import math
from pathlib import Path
import time

from camera_motion import CameraMotion, NEUTRAL_TILT, TOLERANCE, _look_targets
from grasp_api import GraspError
from grasp_hardware import _read_pose, angle
from look_hardware import new_servo_bus


DEFAULT_PATH = Path(__file__).resolve().with_name('carry_return.json')
RIGHT_PAN = (908, 935)
# The high lift remains within the previously exercised shoulder travel
# (606 ticks while holding a cube). The installed limits still apply at
# every commanded point; this envelope does not certify a pan sweep.
ARM_LIMITS = {2: (625, 810), 3: (330, 515)}
ARM_SPEED = {2: 49, 3: 42}
MAX_LOAD = {1: 340, 2: 385, 3: 270, 4: 242, 5: 350}
MIN_WALL_MARGIN_MM = 15.
POSE_TOLERANCE = 3
# Measured warehouse floor axes, with camera tilt at 618 ticks. Source:
# work/grab-calibration/warehouse-pan-axis-2026-12-04.json.
WAREHOUSE_RAYS = (
    (0.9963762574590707, 0.08235225116054383, -0.021271114231438657),
    (-0.02333151103030107, 0.5051252895672725, 0.8627305966711869),
    (0.0817923845165254, -0.8591079958703505, 0.5052162480232906),
)


def _num(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_profile(path=DEFAULT_PATH):
    try:
        profile = json.loads(path.read_text())
        if not isinstance(profile, dict):
            raise ValueError('profile')
        target = profile['lift_pose_ticks']
        if (not isinstance(target, list) or len(target) != 2
                or any(type(v) is not int or not ARM_LIMITS[s][0] <= v <= ARM_LIMITS[s][1]
                       for s, v in zip((2, 3), target))
                or not 630 <= target[0] <= 690 or not 295 <= target[0] - target[1] <= 315):
            raise ValueError('target')
        return profile
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise GraspError('CARRY_PROFILE', '돌아보기 상승 자세 설정을 확인해 주세요.') from exc


def clearance(profile, left_tick):
    """Fail closed unless this exact carry pose and left endpoint were checked."""
    proof = profile.get('sweep_measurement')
    if not isinstance(proof, dict):
        raise GraspError('CARRY_CLEARANCE_REQUIRED', '도로벽과 들고 있는 큐브 사이의 여유를 먼저 확인해 주세요.')
    wall, swept = profile.get('highest_wall_mm'), proof.get('lowest_swept_point_mm')
    tilt = proof.get('camera_tilt_tick')
    # Allow a direct reading of the narrowest swept gap instead of requiring
    # two absolute measurements. This short-lived reading is only usable at
    # the photographed and checked current pose (no arm movement to get there).
    operator_pose = proof.get('actual_pose_ticks')
    if 'minimum_sweep_clearance_mm' in proof:
        margin = proof.get('minimum_sweep_clearance_mm')
        expires = proof.get('expires_at_unix')
        valid_clearance = (
            proof.get('source') == 'operator_minimum_current_sweep'
            and _num(margin) and MIN_WALL_MARGIN_MM <= margin <= 350
            and _num(expires) and 0 < expires-time.time() <= 600
            and isinstance(operator_pose, dict)
            and all(type(operator_pose.get(str(s))) is int and 0 <= operator_pose[str(s)] <= 1023
                    for s in (1,2,3,4,5))
            and operator_pose['1'] == proof.get('right_pan_tick') and operator_pose['5'] == tilt
            and all(abs(operator_pose[str(s)]-target) <= POSE_TOLERANCE
                    for s, target in zip((2,3), profile['lift_pose_ticks'])))
    else:
        valid_clearance = (_num(wall) and _num(swept) and 0 < wall < swept <= 350
                           and swept-wall >= MIN_WALL_MARGIN_MM)
        margin = swept-wall if valid_clearance else None
    if (proof.get('sweep_checked') is not True
            or proof.get('lift_pose_ticks') != profile['lift_pose_ticks']
            or type(proof.get('left_pan_tick')) is not int or proof['left_pan_tick'] != left_tick
            or type(tilt) is not int or not NEUTRAL_TILT <= tilt <= 625
            or not valid_clearance):
        raise GraspError('CARRY_CLEARANCE_REQUIRED',
                         '같은 자세로 왼쪽까지 돌 때 벽 위 여유가 최소 15mm인지 확인해야 합니다.')
    pan = proof.get('right_pan_tick')
    if type(pan) is not int or not RIGHT_PAN[0] <= pan <= RIGHT_PAN[1]:
        raise GraspError('CARRY_CLEARANCE_REQUIRED', '검증한 오른쪽 시작 각도가 필요합니다.')
    if 'resume_pan_tick' in proof:
        resume = proof['resume_pan_tick']
        if (not isinstance(operator_pose, dict) or 'minimum_sweep_clearance_mm' not in proof
                or type(resume) is not int or not left_tick <= resume <= pan):
            raise GraspError('CARRY_CLEARANCE_REQUIRED', '확인한 회전 경로 밖에서는 이어서 돌 수 없습니다.')
    return float(margin), tilt, pan


def arm_path(start, target):
    start = tuple(start)
    end = tuple(target)
    travel = [a - b for a, b in zip(start, end)]
    if max(abs(n) for n in travel) <= POSE_TOLERANCE:
        # Neither motor needs to move when already at the verified height.
        return []
    if min(travel) < -POSE_TOLERANCE or not 295 <= start[0] - start[1] <= 319:
        raise GraspError('CARRY_POSE', '현재 자세에서 팔을 더 내리거나 크게 기울여야 해 돌아보기를 중단했습니다.')
    if min(travel) < 0 or abs(travel[0] - travel[1]) > 14:
        raise GraspError('CARRY_POSE', '큐브를 기울이지 않고 저장한 높이로 올릴 수 있는 자세가 아닙니다.')
    if 1 <= travel[0] <= 6 and travel[1] == 0:
        # The elbow is already at its mark. A single monitored shoulder
        # correction of at most 1.3° avoids several within-deadband goals.
        return [end]
    count = max(1, int(math.ceil(max(travel) / 10.)), int(math.ceil(abs(travel[0]-travel[1]) / 2.)))
    return [tuple(round(a + (b-a) * i / count) for a, b in zip(start, end))
            for i in range(1, count + 1)]


def cube_view(item):
    """Follow the large, near red face. Ignore small red detections behind it."""
    import cv2
    import numpy as np
    if not item or item.get('frame') is None:
        raise RuntimeError('큐브 영상이 끊겼습니다.')
    a = item['frame']
    if a.shape[:2] != (360, 640):
        raise RuntimeError('돌아보기용 영상 크기가 달라졌습니다.')
    # Use the whole horizontal image. The original center crop could cut off
    # a cube that was fully visible on the real camera during a turn.
    left, right = 32, 608
    h, s, v = cv2.split(cv2.cvtColor(a[:, left:right], cv2.COLOR_BGR2HSV))
    mask = (((h < 12) | (h > 169)) & (s > 119) & (v > 60)).astype('uint8')
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    found = sorted((c for c in found if cv2.contourArea(c) >= 4500), key=cv2.contourArea, reverse=True)
    if len(found) != 1:
        raise RuntimeError('집게에 든 빨간 큐브 하나를 영상에서 구분하지 못했습니다.')
    contour = found[0]
    x, y, w, h = cv2.boundingRect(contour)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [contour], -1, 1, -1)
    # A small red object behind the cube may briefly touch the contour.
    # Select columns that span most of the near cube's face, not that tail.
    band = filled[y+h//6:y+5*h//6]
    dense = np.flatnonzero(band.mean(axis=0) > .58) if band.size else np.array([])
    if len(dense) < 54:
        raise RuntimeError('집게에 든 큐브의 옆면을 구분하지 못했습니다.')
    spans = sorted(np.split(dense,np.flatnonzero(np.diff(dense)>3)+1),key=len,reverse=True)
    body = spans[0]
    if len(body) < 54 or (len(spans)>1 and len(spans[1])>=len(body)*.25):
        raise RuntimeError('집게에 든 큐브의 옆면을 구분하지 못했습니다.')
    x, w = int(body[0]), int(body[-1]-body[0]+1)
    rows = np.flatnonzero(filled[:, x+w//3:x+2*w//3].mean(axis=1) > .60)
    if len(rows) < 54:
        raise RuntimeError('큐브의 윗면과 아랫면이 가려졌습니다.')
    y, h = int(rows[0]), int(rows[-1]-rows[0]+1)
    if x < 2 or x+w >= right-left-2 or y < 3 or y+h >= 357:
        raise RuntimeError('큐브가 영상 가장자리에 가까워 더 움직이지 않았습니다.')
    cols = np.arange(x + w//3, x + 2*w//3)
    edge = np.array([np.flatnonzero(filled[:, c])[-1] for c in cols if filled[:, c].any()])
    if len(edge) != len(cols):
        raise RuntimeError('큐브 아랫면을 확인하지 못했습니다.')
    slope, offset = np.polyfit(cols, edge, 1)
    if np.median(np.abs(edge - (slope * cols + offset))) > 2.8:
        raise RuntimeError('큐브 아랫면이 가려졌습니다.')
    return dict(x=x+w/2.+left, top=y, bottom=float(np.median(edge)), width=w,
                tilt=math.degrees(math.atan(slope)))

def relative_cube_depth_mm(view, tilt, camera):
    """Perspective-corrected drop proxy. Never used for wall clearance.

    Divide the downward ray by the horizontal angular width of the object.
    This cancels the size change caused by a closer cube at fixed camera tilt.
    The result is only a relative signal for the same held, untwisted cube.
    """
    import cv2
    import numpy as np
    x, w, y = view['x'], view['width'], view['bottom']
    points = np.asarray(((x-w/2,y),(x,y),(x+w/2,y)), dtype=np.float64).reshape((-1,1,2))
    K = np.asarray(camera['intrinsics'], dtype=np.float64)
    D = np.asarray(camera['distortion'], dtype=np.float64)
    n = cv2.undistortPoints(points, K, D).reshape((-1,2))
    a = (tilt-618)*math.pi/850.
    turn = np.asarray(((1,0,0),(0,math.cos(a),-math.sin(a)),(0,math.sin(a),math.cos(a))))
    rays = np.c_[n,np.ones(3)] @ (turn @ np.asarray(WAREHOUSE_RAYS))
    span = rays[2,0]-rays[0,0]
    if not .10 <= span <= 1.1:
        raise RuntimeError('영상에서 큐브 높이 변화를 확인할 수 없습니다.')
    return float(30*rays[1,2]/span)

def framing_tilt(view, current):
    # Near maximum reach the cube takes up most of the image. Use both
    # edges so following the upper edge cannot push the lower edge out.
    top, bottom = view['top'], view['bottom']
    if bottom > 316 and top > 65 and current <= 608:
        return min(625,current+12)
    if top < 45 and bottom < 284 and current > NEUTRAL_TILT+8:
        return max(NEUTRAL_TILT,current-12)
    return None


class CarryReturn:
    def __init__(self, model, path=DEFAULT_PATH, factory=None, clip=None,
                 camera_factory=CameraMotion, measure=cube_view):
        self.model = model
        self.path = path
        self.factory = factory or partial(new_servo_bus, (1, 2, 3, 5))
        self.clip = clip
        self.camera_factory = camera_factory
        self.measure = measure

    def require_clearance(self, front):
        return clearance(load_profile(self.path), _look_targets(front)['left'])

    def run(self, direction, front, frame, next_frame, cancel, emit):
        if direction not in ('carry_raise', 'carry_return'):
            raise ValueError('지원하지 않는 큐브 이동입니다.')
        profile = load_profile(self.path)
        target = profile['lift_pose_ticks']
        pan_left = _look_targets(front)['left']
        proof = clearance(profile, pan_left) if direction == 'carry_return' else None
        bus = self.factory()
        bus.open()
        try:
            if self.clip is None:
                from arm_limits import clip_arm_goal
            else:
                clip_arm_goal = self.clip
            measured = profile.get('sweep_measurement') or {}
            operator_pose = measured.get('actual_pose_ticks') if 'minimum_sweep_clearance_mm' in measured else None
            return _Job(self, bus, clip_arm_goal, cancel, frame, next_frame, emit).run(
                target, proof, pan_left, operator_pose=operator_pose if proof is not None else None,
                resume_pan=measured.get('resume_pan_tick') if proof is not None else None)
        finally:
            bus.close()


class _Job:
    def __init__(self, owner, bus, clip, cancel, frame, next_frame, emit):
        self.owner, self.bus, self.clip, self.cancel = owner, bus, clip, cancel
        self.frame, self.next_frame, self.emit = frame, next_frame, emit
        self.deadline = time.monotonic() + 100.
        self.bounds = {s: (bus.read2(s, 9), bus.read2(s, 11)) for s in (1, 2, 3, 5)}
        self.camera = owner.camera_factory(cancel=cancel, emit=lambda _: None)
        self.camera.bus = bus
        self.camera.bounds = {s: self.bounds[s] for s in (1, 5)}
        self.last_image = (None, None)
        self.heights = {}

    def check(self):
        if self.cancel.is_set():
            raise InterruptedError('돌아보기를 정지했습니다.')
        if time.monotonic() > self.deadline:
            raise RuntimeError('제한 시간 안에 돌아보기 자세를 확인하지 못했습니다.')

    def pose(self):
        self.check()
        return {int(k): v for k, v in _read_pose(self.bus)['positions'].items()}

    def health(self, axes):
        b = self.bus
        for s in axes:
            if (b.read1(s, 40) != 1 or b.read1(s, 65)
                    or b.read2(s, 60) & 1023 > MAX_LOAD[s]):
                raise RuntimeError('관절 {}의 힘이나 위치를 안정적으로 유지하지 못했습니다.'.format(s))
        if 4 in axes and (b.read2(4, 42) != self.jaw_goal
                          or abs(b.read2(4, 56) - self.jaw) > 2
                          or (b.read2(4, 60) & 1023) < 105):
            raise RuntimeError('큐브 파지가 달라져 동작을 멈췄습니다.')

    def image(self, ref=None, settled=False, mode='lift', tilt=None):
        self.check()
        item = self.next_frame() if settled else self.frame()
        if not item or not 0 <= time.monotonic() - item['captured_at'] <= .55:
            raise RuntimeError('새 큐브 영상이 없어 동작을 멈췄습니다.')
        fid = item['frame_id']
        if fid != self.last_image[0]:
            self.last_image = (fid, self.owner.measure(item))
        v = self.last_image[1]
        if abs(v['tilt']) > 13:
            raise RuntimeError('영상에서 큐브가 기울어 동작을 멈췄습니다.')
        if ref is not None:
            if abs(v['tilt'] - ref['tilt']) > 7:
                raise RuntimeError('큐브 옆면 각도가 변해 동작을 멈췄습니다.')
            if abs(v['x'] - ref['x']) > 22 or not .75 <= v['width'] / ref['width'] <= 1.35:
                raise RuntimeError('큐브의 너비나 좌우 위치가 달라져 동작을 멈췄습니다.')
            if mode == 'lift' and tilt is not None and v['bottom'] > ref['bottom'] + 6:
                camera = self.owner.model.config['camera']
                drop = relative_cube_depth_mm(v, tilt, camera)-relative_cube_depth_mm(ref, tilt, camera)
                if drop > 3.:
                    raise RuntimeError('카메라 거리 변화를 보정해도 큐브가 내려가 동작을 멈췄습니다.')
            elif mode == 'pan' and abs(v['bottom'] - ref['bottom']) > 10:
                raise RuntimeError('큐브 높이가 예상과 달라 동작을 멈췄습니다.')
        return v

    def z(self, s, e):
        return float(self.owner.model.check_pose([angle(s), angle(e)])[2])

    def validate_arm(self, start, s, e, minimum_z):
        if any(not self.bounds[j][0] <= v <= self.bounds[j][1]
               or not ARM_LIMITS[j][0] <= v <= ARM_LIMITS[j][1] for j, v in ((2,s),(3,e))):
            raise RuntimeError('팔 올리기 경로가 검증 범위를 벗어났습니다.')
        if (s, e) not in self.heights:
            self.heights[s, e] = self.z(s,e)
        if self.heights[s, e] < minimum_z:
            raise RuntimeError('상승 중 큐브가 다시 낮아지는 경로는 사용할 수 없습니다.')
        if (self.clip(2, start[2], s, start[3], start[5])[0] != s
                or self.clip(3, start[3], e, start[2], start[5])[0] != e):
            raise RuntimeError('관절의 설치 제한 때문에 높이 올리기를 중단했습니다.')

    def write_goal(self, j, value):
        self.check()
        self.bus.write2(j, 42, value)
        if self.bus.read2(j, 42) != value:
            raise RuntimeError('관절 목표를 확인할 수 없습니다.')

    def hold(self, axes):
        errors = []
        for j in axes:
            try:
                self.bus.write2(j, 42, self.bus.read2(j, 56))
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError('정지 위치를 확인할 수 없습니다. ' + ' / '.join(errors))

    def trim_pitch(self, start, gap, ref):
        # Recover a slightly shoulder-leading stop while still facing right.
        # Do not restart the rise until the elbow has caught up.
        err = gap - (start[2]-start[3])
        if not 10 <= err <= 16:
            raise GraspError('CARRY_POSE', '멈춘 자세에서 집게 각도를 다시 맞출 수 없습니다.')
        z0 = self.z(start[2],start[3])
        goal = start[3]-(err-5)
        lead = max(goal-8, start[3]-err-1, ARM_LIMITS[3][0])
        self.validate_arm(start, start[2], lead, z0-5.)
        try:
            self.write_goal(3, lead)
            end = time.monotonic()+1.8
            while time.monotonic() < end:
                p = self.pose()
                self.health((2,3,4))
                self.image(ref, mode='trim')
                if (any(abs(p[j]-start[j]) > 2 for j in (1,2,4,5))
                        or not lead-2 <= p[3] <= start[3]+2
                        or self.z(p[2],p[3]) < z0-5.):
                    raise RuntimeError('정지 자세에서 집게 각도를 맞추는 범위를 벗어났습니다.')
                if p[3] <= goal+2:
                    self.write_goal(3, p[3])
                    self.cancel.wait(.27)
                    p = self.pose()
                    self.health((2,3,4))
                    if abs(p[2]-p[3]-gap) <= 8:
                        return p
                    break
                self.cancel.wait(.028)
            raise RuntimeError('두 관절의 시작 각도를 다시 맞추지 못했습니다.')
        except BaseException:
            self.hold((3,))
            raise

    def pulse(self, start, end, ref):
        z0 = self.z(start[2], start[3])
        # Check intermediate synchronisation errors before issuing a move.
        for k in range(1, 5):
            p = tuple(round(start[j]+(v-start[j])*k/4.) for j, v in zip((2,3), end))
            for ds, de in ((0,0),(-4,0),(0,-3)):
                a, b = max(ARM_LIMITS[2][0], p[0]+ds), max(ARM_LIMITS[3][0], p[1]+de)
                self.validate_arm(start, a, b, z0-4.)
        last = {2: start[2], 3: start[3]}
        t0 = time.monotonic()
        last_full = t0
        shoulder_moved = False
        while time.monotonic() - t0 < 3.4:
            self.check()
            p = dict(start)
            p.update({j:self.bus.read2(j, 56) for j in (2,3)})
            now = time.monotonic()
            if now-last_full > .095:
                full = self.pose()
                if any(abs(full[j]-start[j]) > 2 for j in (1,4,5)):
                    raise RuntimeError('팔을 올리는 동안 다른 관절이 움직였습니다.')
                self.health((2,3,4))
                self.image(ref, tilt=start[5])
                last_full = now
            gap_error = (p[2]-p[3]) - (end[0]-end[1])
            if abs(gap_error) > 9 or self.z(p[2],p[3]) < z0-4:
                raise RuntimeError('두 관절이 함께 올라가지 못했습니다 ({}, {}).'.format(p[2],p[3]))
            if all(abs(p[j]-v)<=2 for j, v in zip((2,3), end)) and abs(gap_error) <= 4:
                for j in (2,3):
                    if last[j] != p[j]:
                        self.write_goal(j, p[j])
                samples = []
                for _ in range(6):
                    self.cancel.wait(.085)
                    after = self.pose()
                    self.health((2,3,4))
                    self.image(ref, tilt=start[5])
                    if (any(abs(after[j]-goal) > 6 for j, goal in zip((2,3), end))
                            or abs(after[2]-after[3]-(end[0]-end[1])) > 8):
                        break
                    samples.append(after)
                    if len(samples) >= 3 and all(
                            max(v[j] for v in samples[-3:])-min(v[j] for v in samples[-3:]) <= 2
                            for j in (2,3)):
                        return after
                raise RuntimeError('올린 팔이 정지 자세를 유지하지 못했습니다.')
            else:
                shoulder_moved |= p[2] < start[2] or abs(p[2]-end[0]) <= 2 or gap_error <= -3
                commands = {}
                for j, goal, lead, ahead in ((2,end[0],19,-gap_error),(3,end[1],8,gap_error)):
                    if j == 3 and not shoulder_moved:
                        continue
                    if ahead >= 3 or p[j] <= goal + 1:
                        cmd = p[j] if last[j] < p[j]-1 else last[j]
                    else:
                        cmd = max(ARM_LIMITS[j][0], goal-(12 if j==2 else 6), p[j]-lead)
                        if j == 2:
                            cmd = max(cmd, p[3]+end[0]-end[1]-10)
                        else:
                            cmd = max(cmd, p[2]-(end[0]-end[1])-9)
                    if cmd != last[j]:
                        commands[j] = cmd
                if commands:
                    self.validate_arm(p, commands.get(2, p[2]), commands.get(3, p[3]), z0-4.)
                    for j, goal in commands.items():
                        self.write_goal(j, goal)
                        last[j] = goal
            self.cancel.wait(.014)
        raise RuntimeError('두 관절이 함께 목표 높이에 도달하지 못했습니다.')

    def final_shoulder_step(self, start, end, ref):
        if not (630 <= end[0] <= 635 and 333 <= start[3] == end[1] <= 338):
            return self.pulse(start, end, ref)
        # The shoulder can settle 8–12 ticks short of the written goal.
        # Allow lead only for this high, fixed-elbow finish, with feedback
        # stopping the actual move at the original small height step.
        lead = max(618, self.bounds[2][0], end[0]-13)
        if self.clip(2,start[2],lead,start[3],start[5])[0] != lead:
            raise RuntimeError('마지막 상승에서 어깨 관절의 이동 한계가 확인되지 않았습니다.')
        z0 = self.z(start[2],start[3])
        for shoulder in range(lead, start[2]+1):
            if self.z(shoulder,start[3]) < z0:
                raise RuntimeError('마지막 높이 보정 경로가 아래로 내려갑니다.')
        old = self.bus.read2(2, 46)
        try:
            self.check()
            self.bus.write2(2, 46, 70)
            self.write_goal(2, lead)
            deadline = time.monotonic()+1.5
            while time.monotonic() < deadline:
                p = self.pose()
                self.health((2,3,4))
                self.image(ref, tilt=start[5])
                if (any(abs(p[j]-start[j]) > 2 for j in (1,3,4,5))
                        or not end[0]-4 <= p[2] <= start[2]+2):
                    raise RuntimeError('마지막 높이 보정 범위를 벗어났습니다.')
                if p[2] <= end[0]+1:
                    self.write_goal(2,p[2])
                    self.cancel.wait(.22)
                    self.health((2,3,4))
                    return self.pose()
                self.cancel.wait(.025)
            raise RuntimeError('어깨가 마지막 몇 mm를 올리지 못했습니다.')
        except BaseException:
            self.hold((2,))
            raise
        finally:
            self.bus.write2(2, 46, old)

    def move_camera(self, axis, goal, pose, ref, exact=True):
        self.camera.guard(goal)
        old = self.bus.read2(axis, 46)
        def monitor():
            p = self.pose()
            self.health((2,3,4,axis))
            if axis == 1 and not goal[1]-TOLERANCE <= p[1] <= pose[1]+TOLERANCE:
                raise RuntimeError('확인한 왼쪽 회전 범위를 벗어났습니다.')
            if any(abs(p[j]-pose[j]) > (POSE_TOLERANCE if axis == 1 else 2)
                   for j in (1,2,3,4,5) if j != axis):
                raise RuntimeError('카메라가 도는 동안 큐브를 든 팔의 자세가 바뀌었습니다.')
            self.image(ref, mode='pan' if axis == 1 else 'tilt')
            return p
        if axis == 5:
            # The geared tilt servo can stop 6–8 ticks short at low load.
            # Give it bounded lead, then hold at the measured position.
            direction = 1 if goal[5] > pose[5] else -1
            lo, hi = self.bounds[5]
            lead = max(NEUTRAL_TILT, lo, min(625, hi, goal[5] + direction*14))
            self.camera.guard({1:pose[1], 5:lead})
            monitor()
            touched = False
            try:
                self.bus.write2(5, 46, 100)
                touched = True
                self.write_goal(5, lead)
                deadline = time.monotonic()+2.2
                while time.monotonic() < deadline:
                    p = monitor()
                    if not min(pose[5], lead)-2 <= p[5] <= max(pose[5], lead)+2:
                        raise RuntimeError('카메라가 확인한 위아래 이동 범위를 벗어났습니다.')
                    if direction*(p[5]-goal[5]) >= -TOLERANCE:
                        self.write_goal(5, p[5])
                        tilt_samples = []
                        for _ in range(8):
                            self.cancel.wait(.095)
                            after = monitor()
                            if (not min(pose[5], lead)-2 <= after[5] <= max(pose[5], lead)+2
                                    or (exact and abs(after[5]-goal[5]) > TOLERANCE)
                                    or (not exact and direction*(after[5]-pose[5]) < 8)):
                                break
                            tilt_samples.append(after[5])
                            if len(tilt_samples) >= 4 and max(tilt_samples[-4:])-min(tilt_samples[-4:]) <= 1:
                                return after
                        raise RuntimeError('카메라 위아래 각도를 목표에서 유지하지 못했습니다.')
                    self.cancel.wait(.035)
                raise RuntimeError('카메라가 든 큐브를 따라가지 못했습니다.')
            except BaseException:
                if touched:
                    self.hold((5,))
                raise
            finally:
                if touched:
                    self.bus.write2(5, 46, old)
        try:
            monitor()
            self.camera._prepare((axis,), [('carry', goal)], speed=80)
            self.camera.move('carry_left', goal, axes=(axis,), monitor=monitor, rate_deg_s=9.0)
            monitor()
        except BaseException:
            if axis in self.camera.prepared:
                self.hold((axis,))
            raise
        finally:
            if axis in self.camera.prepared:
                self.camera.prepared.remove(axis)
                self.bus.write2(axis, 46, old)
        return self.pose()

    def run(self, target, proof, pan_left, operator_pose=None, resume_pan=None):
        p = self.pose()
        self.jaw_goal, self.jaw = self.bus.read2(4, 42), p[4]
        admissible_pan = (abs(p[1]-resume_pan) <= 2 if resume_pan is not None
                          else RIGHT_PAN[0] <= p[1] <= RIGHT_PAN[1])
        if (not admissible_pan or not NEUTRAL_TILT <= p[5] <= 625
                or not 400 <= self.jaw <= 408 or self.jaw_goal != 392):
            raise GraspError('CARRY_POSE', '오른쪽 창고에서 확인한 빨간 큐브 집기 자세가 아닙니다.')
        if any(not 0 <= lo <= p[j] <= hi <= 1023 or lo == hi for j, (lo, hi) in self.bounds.items()):
            raise RuntimeError('현재 관절 또는 회전 한계를 확인하지 못했습니다.')
        if proof is not None and not self.bounds[1][0] <= pan_left <= self.bounds[1][1]:
            raise RuntimeError('왼쪽 보기 목표가 관절 이동 한계를 벗어났습니다.')
        if proof is not None and resume_pan is None and abs(p[1]-proof[2]) > TOLERANCE:
            raise GraspError('CARRY_CLEARANCE_REQUIRED', '벽 여유를 확인한 오른쪽 각도와 현재 각도가 다릅니다.')
        if proof is not None and not self.bounds[5][0] <= proof[1] <= self.bounds[5][1]:
            raise GraspError('CARRY_CLEARANCE_REQUIRED', '회전 중 카메라 각도를 유지할 수 없습니다.')
        if operator_pose is not None and (any(abs(p[s]-operator_pose[str(s)]) > 2
                                              for s in ((2,3,4,5) if resume_pan is not None else (1,2,3,4,5)))
                or any(abs(p[s]-v) > POSE_TOLERANCE for s, v in zip((2,3), target))):
            raise GraspError('CARRY_CLEARANCE_REQUIRED', '실측할 때와 팔 자세가 달라 다시 확인해야 합니다.')
        self.health((1,2,3,4,5))
        gap = target[0]-target[1]
        recover = p[2]-p[3] < gap-10
        if recover and (proof is not None or not 10 <= gap-(p[2]-p[3]) <= 16
                        or p[2] < target[0]+10):
            raise GraspError('CARRY_POSE', '먼저 오른쪽에서 큐브를 안정적으로 올리는 동작을 확인해 주세요.')
        start_z = self.z(p[2], p[3])
        path = None if recover else arm_path((p[2], p[3]), target)
        if path is not None:
            for s, e in path:  # Model and installed joint limits before first write.
                self.validate_arm(p, s, e, start_z-4.)
        ref = self.image(settled=True)
        self.image(ref, settled=True, mode='pan')
        if recover or path:
            self.emit('큐브가 기울지 않도록 두 관절을 맞춰 높이 올리는 중')
            old = {j: self.bus.read2(j, 46) for j in (2,3)}
            touched = set()
            try:
                for j in (2,3):
                    self.check()
                    self.bus.write2(j, 46, ARM_SPEED[j])
                    touched.add(j)
                if recover:
                    p = self.trim_pitch(p, gap, ref)
                    ref = self.image(ref, settled=True, mode='trim')
                    path = arm_path((p[2],p[3]), target)
                    for s, e in path:
                        self.validate_arm(p, s, e, start_z-5.)
                for end in path:
                    tilt_goal = framing_tilt(ref, p[5])
                    if tilt_goal is not None:
                        p = self.move_camera(5, {1:p[1], 5:tilt_goal}, p, ref, exact=False)
                        ref = self.image(ref, settled=True, mode='tilt')
                    if ref['top'] < 32:
                        raise RuntimeError('큐브가 화면 위쪽에 있어 계속 올릴 수 없습니다.')
                    if end[1] == p[3] and 1 <= p[2]-end[0] <= 6:
                        p = self.final_shoulder_step(p, end, ref)
                    else:
                        p = self.pulse(p, end, ref)
                    ref = self.image(ref, settled=True, tilt=p[5])
            except BaseException:
                if touched:
                    self.hold(touched)
                raise
            finally:
                for j in touched:
                    self.bus.write2(j, 46, old[j])
        if any(abs(p[j]-goal) > POSE_TOLERANCE for j, goal in zip((2,3), target)):
            raise RuntimeError('도로벽을 넘길 목표 높이가 확인되지 않았습니다.')
        result = dict(stage='돌아보기 높이 유지 중', side='right', lift_positions=p,
                      lift_rise_model_mm=round(self.z(p[2],p[3])-start_z, 1), observations=2)
        if proof is None:
            return result
        margin, tilt, _ = proof
        if abs(p[5]-tilt) > TOLERANCE:
            p = self.move_camera(5, {1:p[1], 5:tilt}, p, ref)
            ref = self.image(ref, settled=True, mode='tilt')
        # At the measured height, keep the arm and grip still throughout pan.
        self.emit('벽 위 여유를 확인했습니다. 큐브를 든 채 왼쪽으로 도는 중')
        final = self.move_camera(1, {1:pan_left, 5:p[5]}, p, ref)
        self.image(ref, settled=True, mode='pan')
        self.health((1,2,3,4,5))
        return dict(result, stage='큐브를 들고 왼쪽 보기 완료', side='left',
                    clearance_mm=margin, positions=final, observations=3)
