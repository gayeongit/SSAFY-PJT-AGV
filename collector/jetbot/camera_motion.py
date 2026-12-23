"""Camera home / look-around for JETANK. Importing this module never moves hardware.

Angles are servo coordinates, not calibrated optical angles. Python >= 3.6.
"""
import argparse
import math
import sys
import threading
import time
from contextlib import contextmanager

IDS = (1, 5)
HOME_PAN = 0.0
HOME_TILT = 10.0
SCAN_SPAN = 35.0
SCAN_TILT = 20.0
RATE = 20.0                  # maximum planned degrees/second
ACCELERATION = 60.0          # maximum planned degrees/second squared
INTERVAL = 0.10
MOVE_GRACE_S = 10.0
TOLERANCE = 5                # about 1.06 degrees; require stable feedback
TICKS_PER_DEGREE = 850.0 / 180.0
LIMITS = {1: (-80.0, 80.0), 5: (-45.0, 25.0)}
LOOK_SPAN = 90.0             # dashboard camera views, relative to the recorded front heading
RIGHT_VIEW_START_MIN_TICK = 30
TILT_STEP = 5.0
NEUTRAL_TILT = 512
LOOK_VIEWS = ((1, 'right'), (1, 'left'), (2, 'right'), (2, 'left'))
WAREHOUSE_INWARD_DEG = 16.
WAREHOUSE_TILT_RECOVERY_DEG = 10.
WAREHOUSE_TILT_DEG = (25., 10., -5., -20., -35., -45.)
WAREHOUSE_REFINEMENTS = 4
LOADING_VIEW_TILT = 618  # Same floor framing used for the measured zone-1 descent.


class CameraMoveTimeout(RuntimeError):
    def __init__(self, name, axes, goal, actual, elapsed, duration, stable):
        # Loading recovery handlers match this message exactly. Attach the
        # final encoder sample separately, before hold() changes the goals.
        super().__init__('Camera did not reach {} in time'.format(name))
        self.details = dict(stop_condition='camera_move_timeout', stage=name,
                            moving_axes=list(axes), elapsed_s=elapsed, planned_s=duration,
                            grace_s=MOVE_GRACE_S, timeout_s=duration + MOVE_GRACE_S,
                            tolerance_ticks=TOLERANCE, stable_samples=stable)
        for sid, axis in ((1, 'pan'), (5, 'tilt')):
            self.details[axis] = dict(target_ticks=goal[sid], actual_ticks=actual[sid],
                                      delta_ticks=goal[sid] - actual[sid])


def angle(position):
    return (position - 512) / TICKS_PER_DEGREE


def ticks(degrees):
    if not math.isfinite(degrees):
        raise ValueError('Camera angles must be finite.')
    return int(round(512 + degrees * TICKS_PER_DEGREE))


def _look_targets(front_pan_deg, left_pan_tick=None):
    if (isinstance(front_pan_deg, bool) or not isinstance(front_pan_deg, (int, float))
            or not angle(0) <= front_pan_deg <= angle(1023)):
        raise ValueError('A valid front pan angle is required')
    center = ticks(front_pan_deg)
    offset = ticks(LOOK_SPAN) - ticks(0.0)
    if not 0 <= center - offset < center + offset <= 1023:
        raise ValueError('Full sweep around the front heading exceeds servo limits')
    # The board's camera joystick maps right to increasing ID 1 ticks.
    left = center - offset
    if left_pan_tick is not None:
        if (type(left_pan_tick) is not int or not 0 <= left_pan_tick < center
                or abs(left_pan_tick-left) > ticks(8.)-ticks(0.)):
            raise ValueError('Saved left view is outside the calibrated adjustment range')
        left = left_pan_tick
    return {'center': center, 'left': left, 'right': center + offset}


def _check_look_start(pan, targets, tolerance, other_front_pan_deg):
    if targets['left'] - tolerance <= pan <= targets['right'] + tolerance:
        return
    if other_front_pan_deg is not None:
        other = _look_targets(other_front_pan_deg)
        if other['left'] - TOLERANCE <= pan <= other['right'] + TOLERANCE:
            return
    raise ValueError('Starting pan is outside the calibrated view limits')


def _bounded(value, bounds):
    return min(bounds[1], max(bounds[0], value))


def _warehouse_refinement(target, pan, tilt, pan_bounds, tilt_bounds):
    """Use the observed offset to request one small image-centering adjustment."""
    if not target:
        return None
    x, y = target['center']
    if not all(isinstance(v, (float, int)) and not isinstance(v, bool)
               and 0. <= v <= 1. for v in (x, y)):
        raise ValueError('창고 위치가 영상 범위를 벗어났습니다.')
    dx = _bounded((x - .5)*35., (-8., 8.))
    # On this camera mount, increasing ID 5 looks down toward lower image rows.
    dy = _bounded((y - .5)*30., (-8., 8.))
    return (_bounded(pan + round(dx*TICKS_PER_DEGREE), pan_bounds),
            _bounded(tilt + round(dy*TICKS_PER_DEGREE), tilt_bounds))


def _previous_warehouse_pose(angles, pan_bounds, tilt_bounds, current_tilt):
    if not isinstance(angles, dict):
        return None
    values = [angles.get(sid, angles.get(str(sid))) for sid in IDS]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not angle(0) <= v <= angle(1023)
           for v in values):
        return None
    pan, tilt = (ticks(v) for v in values)
    if not pan_bounds[0] - TOLERANCE <= pan <= pan_bounds[1] + TOLERANCE:
        return None
    pan = _bounded(pan, pan_bounds)
    if tilt_bounds[0] - TOLERANCE <= tilt <= tilt_bounds[1] + TOLERANCE:
        return pan, _bounded(tilt, tilt_bounds)
    # An earlier stationary right view may have been taught above +25°.
    # Reuse it only if it is already the measured tilt; never drive up to it here.
    if (abs(pan - pan_bounds[1]) <= TOLERANCE and abs(tilt - current_tilt) <= TOLERANCE
            and tilt_bounds[1] < current_tilt <= ticks(LIMITS[5][1] + WAREHOUSE_TILT_RECOVERY_DEG)):
        return pan, current_tilt
    return None


def make_plan(action, home_pan=HOME_PAN, home_tilt=HOME_TILT,
              span=SCAN_SPAN, scan_tilt=SCAN_TILT):
    """Pure planning: no hardware connection. Values are absolute servo degrees."""
    if action not in ('home', 'scan'):
        raise ValueError('action must be home or scan')
    if not math.isfinite(span) or not 0 < span <= 60:
        raise ValueError('span must be between 0 and 60 degrees')
    home = {1: float(home_pan), 5: float(home_tilt)}
    plan = [('home', home)]
    if action == 'scan':
        plan += [('pan_minus', {1: home_pan-span, 5: home_tilt}),
                 ('pan_plus', {1: home_pan+span, 5: home_tilt}),
                 ('tilt_view', {1: home_pan, 5: scan_tilt}),
                 ('return_home', dict(home))]
    for _, pose in plan:
        for sid in IDS:
            if not math.isfinite(pose[sid]) or not LIMITS[sid][0] <= pose[sid] <= LIMITS[sid][1]:
                raise ValueError('Camera {} target is outside software limits'.format(sid))
    return plan


def hardware_bus():
    if '/workspace/JETANK' not in sys.path:
        sys.path.insert(0, '/workspace/JETANK')
    from servo_bus import ServoBus
    return ServoBus(IDS)     # shares the existing joystick/gripper bus lock


class CameraMotion:
    def __init__(self, bus_factory=None, clock=time, cancel=None, emit=print,
                 warehouse_view_provider=None, left_pan_provider=None):
        self.bus_factory = bus_factory or hardware_bus
        self.clock = clock
        self.cancel = cancel if cancel is not None else threading.Event()
        self.emit = emit
        self.bus = None
        self.bounds = {}
        self.prepared = set()
        self.warehouse_view_provider = warehouse_view_provider
        self.left_pan_provider = left_pan_provider

    def _fixed_targets(self, front_pan_deg):
        left = self.left_pan_provider() if self.left_pan_provider is not None else None
        return _look_targets(front_pan_deg, left)

    def _check_raised_pan_pose(self):
        if not (596 <= self.read(2) <= 606 and 342 <= self.read(3) <= 350):
            raise RuntimeError('회전하기 전에 팔을 벽을 넘을 수 있는 높은 자세로 올려 주세요.')

    def read(self, sid):
        p = self.bus.read2(sid, 56)
        if isinstance(p, bool) or not isinstance(p, int) or not 0 <= p <= 1023:
            raise RuntimeError('Invalid servo {} position'.format(sid))
        return p

    def check_cancel(self):
        if self.cancel.is_set():
            raise InterruptedError('Camera motion cancelled')

    def _warehouse_position(self, expected):
        self.check_cancel()
        measured = {sid: self.read(sid) for sid in IDS}
        self.guard(measured)
        if any(abs(measured[sid] - expected[sid]) > TOLERANCE for sid in IDS):
            raise RuntimeError('창고 영상을 확인하는 동안 카메라가 움직여 위치가 변했습니다.')
        self.check_cancel()
        return measured

    def _inspect_warehouse_pose(self, expected, inspect):
        before = self._warehouse_position(expected)
        target = inspect()
        actual = self._warehouse_position(expected)
        if any(abs(actual[sid] - before[sid]) > TOLERANCE for sid in IDS):
            raise RuntimeError('창고 영상을 확인하는 동안 카메라 위치가 변했습니다.')
        return dict(stage='warehouse', target=target, positions=actual,
                    angles={sid: round(angle(actual[sid]), 2) for sid in IDS})

    def arm_is_lowered(self):
        a = math.radians(angle(self.read(2)))
        b = math.radians(angle(self.read(3)))
        return 90*math.cos(a) - 160*math.sin(a-b) < -40.0

    def guard(self, pose, recovery_floor=None):
        for sid in IDS:
            lo, hi = self.bounds[sid]
            if not lo <= pose[sid] <= hi:
                raise RuntimeError('Camera {} target exceeds EEPROM limits'.format(sid))
        # The existing arm clearance zone applies only below neutral tilt.
        # Check both measured and commanded tilt via the callers in move().
        if pose[5] < NEUTRAL_TILT and self.arm_is_lowered():
            if recovery_floor is None or pose[5] < recovery_floor:
                raise RuntimeError('팔이 낮아 카메라 위쪽 이동이 제한됩니다 (camera clearance). '
                                   '카메라 아래로 또는 중앙 정렬을 눌러 주세요.')

    def _needs_tilt_recovery(self, pose):
        return pose[5] < NEUTRAL_TILT and self.arm_is_lowered()

    def pause(self, seconds):
        end = self.clock.monotonic() + seconds
        while self.clock.monotonic() < end:
            self.check_cancel()
            self.clock.sleep(min(INTERVAL, max(0, end-self.clock.monotonic())))

    def hold(self):
        errors = []
        for sid in sorted(self.prepared):
            try:
                self.bus.write2(sid, 42, self.read(sid))
            except Exception as exc:
                errors.append('{}: {}'.format(sid, exc))
        if errors:
            raise RuntimeError('Camera hold could not be confirmed: ' + '; '.join(errors))

    def move(self, name, goal, axes=IDS, already_holding=False, tilt_bounds=None, recovering=False,
             monitor=None, rate_deg_s=RATE):
        return_pan = (name == 'warehouse_return' and axes == (1,) and monitor is not None
                      and not recovering and not already_holding and 925 <= goal[1] <= 986)
        limit = 30.0 if return_pan else RATE
        if type(rate_deg_s) not in (int, float) or not math.isfinite(rate_deg_s) or not 0 < rate_deg_s <= limit:
            raise ValueError('Invalid camera move rate')
        start = {sid: self.read(sid) for sid in IDS}
        if recovering and (axes != (5,) or not ticks(-TILT_STEP) <= start[5] < NEUTRAL_TILT
                           or goal[5] < NEUTRAL_TILT + TOLERANCE):
            raise RuntimeError('카메라 복귀 경로를 확인하지 못했습니다.')
        if already_holding:
            # The active register already contains the goal. Monitor feedback
            # through settling without sending the encoder's small error back.
            start.update({sid: goal[sid] for sid in axes})
        distance = max(abs(angle(goal[s])-angle(start[s])) for s in axes)
        # Quintic scaling: max s'=1.875, max |s''|=10/sqrt(3).
        duration = max(0.6, 1.875*distance/rate_deg_s,
                       math.sqrt((10/math.sqrt(3))*distance/ACCELERATION))
        started = self.clock.monotonic()
        last_goal = dict(start)
        reference = dict(start)
        last_progress = {sid: started for sid in IDS}
        stable = 0
        highest_tilt = start[5]
        self.emit('CAMERA: ' + name)
        while True:
            self.check_cancel()
            now = self.clock.monotonic()
            actual = {sid: self.read(sid) for sid in IDS}
            if monitor is not None:
                monitor()
            highest_tilt = max(highest_tilt, actual[5])
            recovery_floor = (highest_tilt - 2
                              if recovering and highest_tilt < NEUTRAL_TILT else None)
            self.guard(actual, recovery_floor)
            if now-started > duration + MOVE_GRACE_S:
                raise CameraMoveTimeout(name, axes, goal, actual, now-started, duration, stable)
            if 5 not in axes and abs(actual[5] - goal[5]) > TOLERANCE:
                raise RuntimeError('Camera tilt drifted during pan')
            if 1 not in axes and abs(actual[1] - goal[1]) > TOLERANCE:
                raise RuntimeError('Camera pan drifted during tilt')
            for sid in axes:
                if abs(actual[sid]-reference[sid]) >= 2:
                    reference[sid], last_progress[sid] = actual[sid], now
                elif abs(last_goal[sid]-actual[sid]) <= TOLERANCE:
                    last_progress[sid] = now
                elif now-last_progress[sid] > 1.0:
                    raise RuntimeError('Camera {} stalled'.format(sid))
                if abs(last_goal[sid]-actual[sid]) > ticks(6)-512:
                    raise RuntimeError('Camera {} is not following its target'.format(sid))
            u = min(1.0, (now-started)/duration)
            s = 10*u**3 - 15*u**4 + 6*u**5
            target = dict(actual)
            target.update({sid: int(round(start[sid]+(goal[sid]-start[sid])*s)) for sid in axes})
            if tilt_bounds is not None and 5 in axes:
                # A prior manual view may already be above the search ceiling.
                # Send only legal setpoints while reentering the search range.
                target[5] = _bounded(target[5], tilt_bounds)
            if recovering:
                target[5] = max(target[5], last_goal[5], actual[5])
            self.guard(target, recovery_floor)
            for sid in axes:
                self.check_cancel()
                if target[sid] != last_goal[sid]:
                    self.bus.write2(sid, 42, target[sid])
                    last_goal[sid] = target[sid]
            if u >= 1 and all(abs(goal[sid]-actual[sid]) <= TOLERANCE for sid in axes):
                stable += 1
                if stable >= 3:
                    return {'stage': name, 'positions': actual,
                            'angles': {sid: round(angle(actual[sid]), 2) for sid in IDS}}
            else:
                stable = 0
            self.pause(INTERVAL / 2 if return_pan else INTERVAL)

    @contextmanager
    def _session(self, recovery_allowed=False):
        self.check_cancel()
        self.bus = self.bus_factory()
        try:
            self.bus.open()
            for sid in IDS:
                lo, hi = self.bus.read2(sid, 9), self.bus.read2(sid, 11)
                if not 0 <= lo < hi <= 1023:
                    raise RuntimeError('Invalid camera EEPROM limits')
                self.bounds[sid] = (lo, hi)
            current = {sid: self.read(sid) for sid in IDS}
            recovery_floor = current[5] if recovery_allowed and current[5] >= ticks(-TILT_STEP) else None
            self.guard(current, recovery_floor)
            yield current
        except BaseException as original:
            # An error/cancel holds here. Do not start an unverified return trip.
            try:
                self.hold()
            except Exception as stop_error:
                raise RuntimeError('{}; {}'.format(original, stop_error)) from original
            raise
        finally:
            self.bus.close()
            self.bus = None
            self.prepared.clear()

    def _prepare(self, axes, goals, speed=150):
        # Validate the entire path before setting speed, position, or torque.
        for _, goal in goals:
            self.guard(goal)
        for sid in axes:
            self.check_cancel()
            enabled = self.bus.read1(sid, 40)
            if enabled not in (0, 1):
                raise RuntimeError('Invalid camera torque state')
            self.bus.write2(sid, 46, speed)
            self.prepared.add(sid)
            self.bus.write2(sid, 42, self.read(sid))
            if not enabled:
                self.check_cancel()
                self.bus.write1(sid, 40, 1)

    def run(self, action='home', **options):
        plan = make_plan(action, **options)
        with self._session():
            goals = [(name, {sid: ticks(pose[sid]) for sid in IDS}) for name, pose in plan]
            self._prepare(IDS, goals)
            results = []
            for name, goal in goals:
                results.append(self.move(name, goal))
                self.pause(0.4)
            self.emit('CAMERA: home reached')
            return results

    def look_around(self, observe, front_pan_deg, *, other_front_pan_deg=None):
        """Sweep both sides of vehicle front twice; restore the measured start."""
        if not callable(observe):
            raise ValueError('An observation callback is required')
        targets = _look_targets(front_pan_deg)
        with self._session() as start:
            _check_look_start(start[1], self._fixed_targets(front_pan_deg), 0, other_front_pan_deg)
            goals = []
            for cycle, side in LOOK_VIEWS:
                goals.append(('look_{}_{}'.format(cycle, side), {1: targets[side], 5: start[5]}))
            goals.append(('return_start', start))
            self._prepare((1,), goals)
            results = []
            for i, (stage, goal) in enumerate(goals):
                results.append(self.move(stage, goal, (1,)))
                if i < len(LOOK_VIEWS):
                    self.check_cancel()
                    observe(*LOOK_VIEWS[i])
                    self.pause(0.4)
            self.check_cancel()
            return results

    def look_direction(self, direction, front_pan_deg, *, other_front_pan_deg=None, center_tilt_deg=None):
        """Pan once to the selected vehicle-relative view and hold there."""
        targets = self._fixed_targets(front_pan_deg)
        if direction not in ('center', 'left', 'right'):
            raise ValueError('Direction must be center, left, or right')
        stage = 'look_' + direction
        combined_center = direction == 'center' and center_tilt_deg is not None
        with self._session(recovery_allowed=combined_center) as start:
            # Loading placement can start left of the ordinary viewing range.
            # Right view can return from there within the EEPROM bounds.
            returning_from_loading = direction == 'right' and start[1] < targets['left'] - TOLERANCE
            if direction == 'right' and start[1] < RIGHT_VIEW_START_MIN_TICK:
                raise ValueError('오른쪽 보기 시작 회전축이 {}눈금입니다. 하한은 {}눈금입니다.'.format(
                    start[1], RIGHT_VIEW_START_MIN_TICK))
            if not returning_from_loading:
                _check_look_start(start[1], targets, TOLERANCE, other_front_pan_deg)
            goal = {1: targets[direction], 5: start[5]}
            extended_left = (direction == 'left' and targets['left'] < _look_targets(front_pan_deg)['left'])
            if combined_center:
                if not LIMITS[5][0] <= center_tilt_deg <= LIMITS[5][1]:
                    raise ValueError('중앙 정렬의 카메라 위아래 각도를 확인해 주세요.')
                goal[5] = ticks(center_tilt_deg)
                self.guard(goal)
                if self._needs_tilt_recovery(start):
                    recovered = dict(start)
                    recovered[5] = NEUTRAL_TILT + TOLERANCE
                    self._prepare((5,), [('tilt_recovery', recovered)], speed=90)
                    self.move('tilt_recovery', recovered, (5,), recovering=True)
                self._prepare(IDS, [(stage, goal)])
                return self.move(stage, goal)
            holding = (abs(start[1] - goal[1]) <= TOLERANCE and self.bus.read1(1, 40) == 1
                       and self.bus.read2(1, 42) == goal[1])
            monitor = self._check_raised_pan_pose if extended_left and not holding else None
            if monitor is not None:
                monitor()
            if holding:
                self.guard(goal)
                self.prepared.add(1)
            else:
                self._prepare((1,), [(stage, goal)])
            result = self.move(stage, goal, (1,), already_holding=holding, monitor=monitor)
            self.check_cancel()
            return result

    def loading_view(self, front_pan_deg, *, other_front_pan_deg=None):
        """Use the saved left bearing and frame the loading floor without driving."""
        targets = self._fixed_targets(front_pan_deg)
        left = targets['left']
        with self._session() as start:
            if not 925 <= start[1] <= 984:  # The verified warehouse look also goes past the road sweep.
                _check_look_start(start[1], targets, TOLERANCE, other_front_pan_deg)
            needs_pan = abs(start[1] - left) > TOLERANCE
            final = {1: left if needs_pan else start[1], 5: LOADING_VIEW_TILT}
            self.guard(final)
            if needs_pan:
                self._check_raised_pan_pose()
                turn = {1: left, 5: start[5]}
                self._prepare((1,), [('loading_view_left', turn)])
                result = self.move('loading_view_left', turn, (1,), monitor=self._check_raised_pan_pose)
                final[1] = result['positions'][1]
            self._prepare((5,), [('loading_view', final)], speed=90)
            return self.move('loading_view', final, (5,))

    def tilt_direction(self, direction):
        if direction not in ('tilt_up', 'tilt_down'):
            raise ValueError('지원하지 않는 카메라 각도 동작입니다.')
        with self._session(recovery_allowed=direction == 'tilt_down') as start:
            low = max(self.bounds[5][0], ticks(LIMITS[5][0]))
            high = min(self.bounds[5][1], ticks(LIMITS[5][1]))
            delta = -TILT_STEP if direction == 'tilt_up' else TILT_STEP
            target = _bounded(ticks(angle(start[5]) + delta), (low, high))
            recovery = self._needs_tilt_recovery(start)
            if recovery:
                target = max(target, NEUTRAL_TILT + TOLERANCE)
            elif delta < 0 and target < NEUTRAL_TILT and self.arm_is_lowered():
                target = NEUTRAL_TILT + TOLERANCE
            if not low <= target <= high or (target - start[5]) * delta <= 0:
                raise ValueError('이 방향의 카메라 각도 한계에 도달했습니다.')
            goal = dict(start)
            goal[5] = target
            self._prepare((5,), [(direction, goal)], speed=90)
            return self.move(direction, goal, (5,), recovering=recovery)

    def watch_warehouse(self, front_pan_deg, inspect, other_front_pan_deg=None):
        """Hold the first right-side view in which fresh frames confirm the warehouse."""
        if not callable(inspect):
            raise ValueError('창고 영상을 확인할 함수가 필요합니다.')
        targets = _look_targets(front_pan_deg)
        right = targets['right']
        with self._session() as start:
            _check_look_start(start[1], self._fixed_targets(front_pan_deg), TOLERANCE, other_front_pan_deg)
            pan_bounds = (max(self.bounds[1][0], right - round(WAREHOUSE_INWARD_DEG*TICKS_PER_DEGREE)), right)
            tilt_bounds = (max(self.bounds[5][0], ticks(LIMITS[5][0])),
                           min(self.bounds[5][1], ticks(LIMITS[5][1])))
            pose = (right, start[5])
            preferred = []
            if self.warehouse_view_provider is not None and tilt_bounds[0] <= tilt_bounds[1]:
                saved = _previous_warehouse_pose(self.warehouse_view_provider(), pan_bounds, tilt_bounds, start[5])
                floor_view = (right, tilt_bounds[1])
                at_saved = saved is not None and all(abs(start[i]-v) <= TOLERANCE for i, v in zip(IDS, saved))
                at_floor = (right - round(3.*TICKS_PER_DEGREE) <= start[1] <= right + TOLERANCE
                            and ticks(15.) <= start[5] <= tilt_bounds[1] + TOLERANCE)
                if at_saved or at_floor:
                    for _ in range(3):
                        result = self._inspect_warehouse_pose(start, inspect)
                        if result['target'] and result['target'].get('well_framed') is True:
                            return result
                pose = saved or floor_view
                if pose != floor_view:
                    preferred.append(floor_view)
            first_pan = {1: pose[0], 5: start[5]}
            self._prepare((1,), [('warehouse_right', first_pan), ('warehouse_first_view', {1: pose[0], 5: pose[1]})])
            if pose[1] != start[5] and abs(pose[0] - start[1]) > TOLERANCE:
                self.move('warehouse_pan', first_pan, (1,))

            # Sweep in alternating directions at successive heights to keep
            # adjacent poses close. Visual centering can preempt this grid.
            grid = []
            if tilt_bounds[0] <= tilt_bounds[1]:
                levels = sorted(set(_bounded(ticks(a), tilt_bounds) for a in WAREHOUSE_TILT_DEG),
                                key=lambda t: abs(t - start[5]))
                for row, tilt in enumerate(levels):
                    for pan in (pan_bounds if row % 2 else reversed(pan_bounds)):
                        grid.append((pan, tilt))
            visited = set()
            previous_tilt = start[5]
            corrections = 0
            while pose is not None:
                self.check_cancel()
                pan, tilt = pose
                goal = {1: pan, 5: tilt}
                self.guard(goal)
                axes = (1,)
                if tilt != previous_tilt:
                    if 5 not in self.prepared:
                        if abs(previous_tilt - _bounded(previous_tilt, tilt_bounds)) > round(WAREHOUSE_TILT_RECOVERY_DEG*TICKS_PER_DEGREE):
                            raise RuntimeError('현재 카메라 높이가 창고 탐색 범위에서 너무 멉니다.')
                        self._prepare((5,), [('warehouse_tilt', goal)], speed=90)
                    axes = IDS
                self.move('warehouse', goal, axes, tilt_bounds=tilt_bounds)
                previous_tilt = tilt
                visited.add(pose)
                result = self._inspect_warehouse_pose(goal, inspect)
                target = result['target']
                if target and target.get('well_framed') is True:
                    return result
                if preferred:
                    pose = preferred.pop(0)
                    continue
                candidate = None
                if target and grid and corrections < WAREHOUSE_REFINEMENTS:
                    candidate = _warehouse_refinement(target, pan, tilt, pan_bounds, tilt_bounds)
                    if candidate not in visited:
                        corrections += 1
                    else:
                        candidate = None
                pose = candidate or next((p for p in grid if p not in visited), None)
            raise RuntimeError('오른쪽 탐색 범위에서 창고 테두리를 확인하지 못했습니다. 먼 쪽 테이프 양 끝과 양옆 테이프가 보이는지 확인하세요.')

    def at_warehouse_reference(self, front_pan_deg, reference_angles, align_callback, other_front_pan_deg=None):
        """Restore a taught right-side camera view and keep the bus for chassis alignment."""
        if not callable(align_callback):
            raise ValueError('창고 정렬 상태를 확인할 함수가 필요합니다.')
        if not isinstance(reference_angles, dict) or set(reference_angles) not in ({1, 5}, {'1', '5'}):
            raise ValueError('저장된 창고 카메라의 두 관절 각도가 필요합니다.')
        reference = {}
        for key, value in reference_angles.items():
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not angle(0) <= value <= angle(1023):
                raise ValueError('저장된 창고 카메라 각도가 올바르지 않습니다.')
            reference[int(key)] = ticks(value)
        targets = _look_targets(front_pan_deg)
        right = targets['right']
        pan_bounds = (right - round(WAREHOUSE_INWARD_DEG*TICKS_PER_DEGREE), right)
        if not pan_bounds[0] - TOLERANCE <= reference[1] <= right + TOLERANCE:
            raise ValueError('저장된 창고 방향이 오른쪽 탐색 범위를 벗어났습니다.')
        tilt_lo, tilt_hi = (ticks(v) for v in LIMITS[5])
        # The search can teach a higher tilt only on its first pose: full right,
        # with the original tilt undisturbed. Restore that measured pose only.
        recovery_hi = ticks(LIMITS[5][1] + WAREHOUSE_TILT_RECOVERY_DEG)
        if (not tilt_lo - TOLERANCE <= reference[5] <= recovery_hi
                or reference[5] > tilt_hi + TOLERANCE and abs(reference[1] - right) > TOLERANCE):
            raise ValueError('저장된 창고 카메라 높이가 탐색 범위를 벗어났습니다.')
        tilt_ceiling = recovery_hi if abs(reference[1] - right) <= TOLERANCE else tilt_hi
        goal = {1: _bounded(reference[1], pan_bounds), 5: _bounded(reference[5], (tilt_lo, tilt_ceiling))}
        with self._session() as start:
            _check_look_start(start[1], self._fixed_targets(front_pan_deg), TOLERANCE, other_front_pan_deg)
            if not tilt_lo - TOLERANCE <= start[5] <= recovery_hi + TOLERANCE:
                raise RuntimeError('현재 카메라 높이가 창고 복귀 범위를 벗어났습니다.')
            self.guard(reference)

            def holding_reference():
                if not all(self.bus.read1(sid, 40) == 1 for sid in IDS):
                    return False
                commands = {sid: self.bus.read2(sid, 42) for sid in IDS}
                if any(abs(commands[sid] - reference[sid]) > TOLERANCE for sid in IDS):
                    return False
                self.guard(commands)
                return True

            already_held = all(abs(start[sid] - reference[sid]) <= TOLERANCE for sid in IDS) and holding_reference()
            if already_held:
                self.move('warehouse_reference_hold', goal, already_holding=True)
            else:
                pan_goal = {1: goal[1], 5: start[5]}
                self._prepare((1,), [('warehouse_reference_pan', pan_goal), ('warehouse_reference', goal)])
                self.move('warehouse_reference_pan', pan_goal, (1,))
                self._prepare((5,), [('warehouse_reference', goal)], speed=90)
                self.move('warehouse_reference', goal)

            def read_angles():
                measured = self._warehouse_position(reference)
                if already_held and not holding_reference():
                    raise RuntimeError('차체 정렬 중 카메라 관절이 저장된 방향을 유지하지 못했습니다.')
                self.check_cancel()
                return {sid: round(angle(measured[sid]), 2) for sid in IDS}

            read_angles()
            result = align_callback(read_angles)
            read_angles()
            return result


def camera_home(**options):
    """Move only camera servos to the configured home pose, then release bus."""
    return CameraMotion().run('home', **options)


def camera_look_around(**options):
    """Home -> pan both ways -> tilt view -> home. Blocks until completion."""
    return CameraMotion().run('scan', **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['home', 'scan'])
    parser.add_argument('--execute', action='store_true', help='Actually move camera servos')
    args = parser.parse_args()
    if not args.execute:
        for name, pose in make_plan(args.action):
            print(name, pose)
        print('Plan only. Add --execute to move the camera.')
        return
    try:
        CameraMotion().run(args.action)
    except KeyboardInterrupt:
        print('CAMERA: interrupted and held at current position')


if __name__ == '__main__':
    main()
