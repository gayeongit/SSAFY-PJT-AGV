"""Small, measured straight-line chassis pulses used by color grabbing.

The caller owns the chassis lock and verifies the arm travel pose. This module
does not read a camera or create a motor connection until pulse() is called.
"""
import math
import time

from grasp_api import GraspError
from line_follow import load_robot


def default_config():
    return {
        'enabled': True,
        'calibrated': False,
        'speed': .08,
        'max_pulse_s': .2,
        'max_step_mm': 5.,
        'max_total_mm': 20.,
        'max_attempts': 4,
        'forward_mm_s_upper': None,
        'reverse_mm_s_upper': None,
        'coast_mm': None,
        'forward_sign': None,
        'travel_q_deg': None,
        'travel_pose_tolerance_deg': 2.,
    }


def _invalid(message, field=None):
    return GraspError('INVALID_BASE_MOTION_CONFIG', message,
                      {'field': field} if field else {})


def _number(value, field, lower=None, upper=None, zero_allowed=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid('%s must be a finite number' % field, field)
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise _invalid('%s must be a finite number' % field, field)
    if not math.isfinite(value):
        raise _invalid('%s must be a finite number' % field, field)
    if lower is not None and (value < lower if zero_allowed else value <= lower):
        raise _invalid('%s is below its allowed range' % field, field)
    if upper is not None and value > upper:
        raise _invalid('%s exceeds its hard limit' % field, field)
    return value


def validate_motion_config(config):
    """Validate the contents of the base_motion configuration section.

    A disabled section may retain empty calibration fields. Enabling movement
    requires measurements at the configured motor speed and load; upper speed
    bounds and stopping drift are used to bound each pulse's total travel.
    """
    if not isinstance(config, dict):
        raise _invalid('base_motion must be an object')
    result = default_config()
    result.update(config)
    for key in ('enabled', 'calibrated'):
        if not isinstance(result[key], bool):
            raise _invalid('%s must be true or false' % key, key)
    limits = {'speed': .10, 'max_pulse_s': .2, 'max_step_mm': 5.,
              'max_total_mm': 20., 'travel_pose_tolerance_deg': 2.}
    for key, upper in limits.items():
        result[key] = _number(result[key], key, 0., upper)
    attempts = result['max_attempts']
    if isinstance(attempts, bool) or not isinstance(attempts, int) or not 1 <= attempts <= 4:
        raise _invalid('max_attempts must be an integer from 1 to 4', 'max_attempts')

    measured = ('forward_mm_s_upper', 'reverse_mm_s_upper', 'coast_mm',
                'forward_sign', 'travel_q_deg')
    missing = [key for key in measured if result[key] is None]
    if result['enabled'] and (not result['calibrated'] or missing):
        if not result['calibrated']:
            missing.insert(0, 'calibrated')
        raise GraspError('BASE_MOTION_CALIBRATION_REQUIRED',
                         '작은 앞뒤 이동에는 차체 속도·정지 거리와 팔의 이동 자세 보정이 필요합니다.',
                         {'missing': missing})
    for key in ('forward_mm_s_upper', 'reverse_mm_s_upper'):
        if result[key] is not None:
            result[key] = _number(result[key], key, 0.)
    if result['coast_mm'] is not None:
        result['coast_mm'] = _number(result['coast_mm'], 'coast_mm', 0., 2., True)
        if result['coast_mm'] >= result['max_step_mm']:
            raise _invalid('coast_mm must be less than max_step_mm', 'coast_mm')
    sign = result['forward_sign']
    if sign is not None:
        if isinstance(sign, bool) or not isinstance(sign, (int, float)) or sign not in (-1, 1):
            raise _invalid('forward_sign must be exactly +1 or -1', 'forward_sign')
        result['forward_sign'] = int(sign)
    pose = result['travel_q_deg']
    if pose is not None:
        if not isinstance(pose, (list, tuple)) or len(pose) != 2:
            raise _invalid('travel_q_deg must contain two finite angles', 'travel_q_deg')
        result['travel_q_deg'] = [_number(angle, 'travel_q_deg') for angle in pose]
    return result


class BaseNudger:
    """Execute bounded pulses; create one instance per grab operation.

    All attempted motor writes consume the full planned distance and attempt
    budget, even if cancellation or an I/O failure prevents confirmed travel.
    """
    def __init__(self, config, robot_factory=None):
        self.config = validate_motion_config(config)
        self._robot_factory = robot_factory or load_robot
        self._robot = None
        self._used_mm = 0.
        self._attempts = 0
        self._overrun = False

    def _get_robot(self):
        if self._robot is None:
            self._robot = self._robot_factory()
        return self._robot

    def pulse(self, direction, cancel, remaining_mm=None):
        """Move +1 forward or -1 backward, then stop before returning.

        distance_bound_mm includes measured stopping drift. Cancellation raises
        InterruptedError; validation and exhausted budgets raise GraspError.
        """
        if (isinstance(direction, bool) or not isinstance(direction, (int, float))
                or direction not in (-1, 1)):
            raise _invalid('direction must be exactly +1 or -1', 'direction')
        if not self.config['enabled']:
            raise _invalid('base motion is disabled', 'enabled')
        if self._overrun:
            raise GraspError('BASE_COMMAND_OVERRUN', '정지 시간 한도를 넘겨 추가 이동을 중단했습니다.')
        if cancel.is_set():
            raise InterruptedError('Base motion cancelled')
        cfg = self.config
        budget = min(cfg['max_step_mm'], cfg['max_total_mm'] - self._used_mm)
        if remaining_mm is not None:
            budget = min(budget, _number(remaining_mm, 'remaining_mm', 0.))
        if self._attempts >= cfg['max_attempts'] or budget <= cfg['coast_mm']:
            raise GraspError('BASE_MOTION_LIMIT', '앞뒤 미세 이동의 횟수 또는 거리 한도에 도달했습니다.')
        upper = cfg['forward_mm_s_upper'] if direction == 1 else cfg['reverse_mm_s_upper']
        duration = min(cfg['max_pulse_s'], (budget - cfg['coast_mm']) / upper)
        bound = upper * duration + cfg['coast_mm']
        # A finite but extremely small measured speed must not overflow into a
        # non-finite duration, and rounding must never exceed the travel budget.
        if not math.isfinite(duration) or duration <= 0 or not math.isfinite(bound):
            raise _invalid('Calibration cannot produce a finite positive pulse')
        if bound > budget:
            duration = math.nextafter(duration, 0.) if hasattr(math, 'nextafter') else duration * (1. - 1e-15)
            bound = upper * duration + cfg['coast_mm']
        if duration <= 0 or bound > budget:
            raise _invalid('Calibration cannot produce a pulse within its distance budget')
        if cancel.is_set():
            raise InterruptedError('Base motion cancelled')
        robot = self._get_robot()
        started = None
        try:
            # Clear any stale wheel command before checking cancellation again.
            robot.stop()
            if cancel.is_set():
                raise InterruptedError('Base motion cancelled')
            self._attempts += 1
            self._used_mm += bound
            motor = cfg['speed'] * int(direction) * cfg['forward_sign']
            started = time.monotonic()
            # Reserve time for wakeup and for the driver's two stop writes.
            # A blocking driver call can overrun; verify elapsed time below.
            deadline = started + duration - min(.02, duration * .20)
            robot.set_motors(motor, motor)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GraspError('BASE_COMMAND_OVERRUN', '모터 명령이 지연되어 이동을 중단했습니다.')
            cancel.wait(remaining)
        finally:
            robot.stop()
            if started is not None:
                elapsed = time.monotonic() - started
                if elapsed > duration:
                    self._used_mm += upper * (elapsed - duration)
                    self._overrun = True
                    raise GraspError('BASE_COMMAND_OVERRUN', '바퀴 정지가 지연되어 추가 이동과 잡기를 중단했습니다.')
        if cancel.is_set():
            raise InterruptedError('Base motion cancelled')
        return {'direction': int(direction), 'duration_s': duration,
                'distance_bound_mm': bound}

    def close(self):
        if self._robot is not None:
            self._robot.stop()

    def status(self):
        return {'attempts': self._attempts, 'distance_bound_mm': self._used_mm}
