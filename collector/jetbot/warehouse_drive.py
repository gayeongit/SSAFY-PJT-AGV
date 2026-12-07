"""Align the stopped chassis to a warehouse marker from a fixed camera pose.

The caller holds the chassis and camera locks throughout. observe() supplies
a newly captured frame after each settle, with target and measured angles.
"""
import math
import time

from grasp_api import GraspError
from line_follow import LineFollower, load_robot
from warehouse_alignment import alignment_error


SPEED = LineFollower.MAX_SPEED
MAX_STEPS = 22
MAX_PULSE_S = .30
MIN_PULSE_S = .13
SECONDS_PER_MARKER_WIDTH = .65
REMAINING_ERROR_FRACTION = .60
MAX_MOTOR_TIME_S = 6.0
STOP_LATENCY_S = .04
SETTLE_S = .22
TIMEOUT_S = 36.
MIN_PROGRESS = .009  # fraction of the marker width
FAR_RETRY_ERROR = .115
BREAKAWAY_PULSE_S = .36


def _initial_pulse_floor(reference):
    """Optional starting pulse measured on the floor used for this reference."""
    value = reference.get('initial_pulse_floor_s', MIN_PULSE_S)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not MIN_PULSE_S <= value <= MAX_PULSE_S):
        raise ValueError('창고 기준의 첫 이동 시간은 허용 범위 안에 있어야 합니다.')
    return float(value)


def _check(cancel, deadline):
    if cancel.is_set():
        raise InterruptedError('창고 정렬을 정지했습니다.')
    if time.monotonic() >= deadline:
        raise GraspError('WAREHOUSE_ALIGN_TIMEOUT', '제한 시간 안에 차체 위치를 확인하지 못했습니다.')


def align_chassis(reference, observe, cancel, emit, robot_factory=load_robot, on_progress=None):
    """Return target, alignment and pulse count after two aligned observations.

    Positive along error calls for equal positive wheel outputs (forward).
    The normalized visual offset selects pulse duration, not metric distance.
    """
    initial_floor = _initial_pulse_floor(reference)
    deadline = time.monotonic() + TIMEOUT_S
    robot = None
    steps, motor_time = 0, 0.
    last_offset = None
    last_frame = None
    confirming = False
    breakaway_used = False
    geometry = None
    wheel_output = 0.
    samples, pulses = [], []
    near_samples = []

    def snapshot():
        return dict(steps=steps, alignment=geometry, wheel_output=wheel_output,
                    alignment_samples=[dict(s) for s in samples], wheel_pulses=[dict(p) for p in pulses])

    def publish():
        if on_progress is not None:
            on_progress(snapshot())

    try:
        while True:
            _check(cancel, deadline)
            emit('창고 정렬 위치를 새 영상으로 확인하는 중')
            sample = observe()
            _check(cancel, deadline)
            if not isinstance(sample, dict) or not sample.get('target'):
                raise GraspError('WAREHOUSE_MARKER_LOST', '저장한 창고 테두리를 다시 확인할 수 없어 정렬을 중단했습니다.')
            if 'frame_id' in sample:
                frame_id = sample['frame_id']
                if type(frame_id) is not int or frame_id < 0 or (last_frame is not None and frame_id <= last_frame):
                    raise GraspError('STALE_CAMERA', '정렬 확인에 새 영상이 필요합니다.')
                last_frame = frame_id
            target = sample['target']
            geometry = alignment_error(reference, target, sample.get('angles'))
            offset = geometry['along']
            if not math.isfinite(offset):
                geometry = dict(geometry, along=None, reachable=False, aligned=False)
            samples.append(dict(frame_id=sample.get('frame_id'), along=geometry['along'],
                                aligned=geometry['aligned'], reachable=geometry['reachable']))
            if pulses and pulses[-1]['after_frame_index'] is None:
                pulse = pulses[-1]
                pulse.update(after_frame_index=len(samples) - 1, after_along=geometry['along'])
                if geometry['reachable']:
                    pulse['observed_advance'] = pulse['before_along'] - offset
            publish()
            if not geometry['reachable']:
                raise GraspError('WAREHOUSE_UNREACHABLE', '현재 위치와 표식 각도는 직진이나 후진으로 맞출 수 없습니다.')
            partial = bool(target.get('inferred_corner') or target.get('reconstructed_from_fragments'))
            if partial and abs(offset)<=.075 and last_frame is not None:
                # A few pencil/reflective pixels can change the angle of a
                # short recovered side. Near the target, get five independent
                # settled observations before moving again or declaring success.
                near_samples.append((geometry,target))
                if len(near_samples)<5:
                    continue
                ordered=sorted(near_samples,key=lambda pair:pair[0]['along'])
                stable=ordered[-1][0]['along']-ordered[0][0]['along']<=.05
                aligned=[pair for pair in ordered if pair[0]['aligned']]
                if stable and len(aligned)>=3:
                    geometry,target=aligned[len(aligned)//2]
                    publish()
                    return dict(snapshot(),target=target)
                if (not stable or aligned or abs(ordered[2][0]['along'])<=.047
                        or any(pair[0]['along']*ordered[2][0]['along']<=0 for pair in ordered)):
                    raise GraspError('WAREHOUSE_ALIGNMENT_UNSTABLE','가려진 테두리의 정렬값이 영상마다 달라 멈췄습니다.')
                geometry,target=ordered[2]
                offset=geometry['along']
            near_samples.clear()
            if geometry['aligned']:
                if confirming:
                    return dict(snapshot(), target=target)
                confirming = True
                continue
            if confirming:
                raise GraspError('WAREHOUSE_ALIGNMENT_UNSTABLE', '차체 정렬 위치가 두 영상에서 일치하지 않습니다.')
            planned_s = abs(offset) * SECONDS_PER_MARKER_WIDTH
            recovery = False
            far_verified = (initial_floor >= .24 and abs(offset)>=FAR_RETRY_ERROR
                            and last_frame is not None and target.get('kind')=='far_edge'
                            and target.get('score',0.)>=.64)
            if last_offset is not None:
                if offset * last_offset <= 0:
                    raise GraspError('WAREHOUSE_ALIGNMENT_OVERSHOOT', '차체가 정렬 위치를 지나쳐 정지했습니다.')
                progress = abs(last_offset) - abs(offset)
                if progress < MIN_PROGRESS:
                    # The first short pulse sometimes cannot overcome floor
                    # friction. Retry only once, after a fresh, stationary
                    # observation, far from the target and not moving away.
                    if not (far_verified and not breakaway_used and progress>=-.002):
                        raise GraspError('WAREHOUSE_ALIGNMENT_NO_PROGRESS', '이동 후 창고 위치 오차가 줄지 않아 정지했습니다.')
                    planned_s=BREAKAWAY_PULSE_S if abs(offset)>=.16 else MAX_PULSE_S
                    recovery=breakaway_used=True
                else:
                    # Camera-measured travel per requested motor second.
                    rate = progress / pulses[-1]['duration_s']
                    planned_s = REMAINING_ERROR_FRACTION * abs(offset) / rate
            remaining = MAX_MOTOR_TIME_S - motor_time
            pulse_floor = initial_floor if steps == 0 else MIN_PULSE_S
            if far_verified and steps>0:
                pulse_floor=max(pulse_floor,.27)
            if steps >= MAX_STEPS or remaining < pulse_floor + STOP_LATENCY_S:
                raise GraspError('WAREHOUSE_ALIGNMENT_LIMIT', '짧은 이동 한도 안에서 차체를 정렬하지 못했습니다.')
            pulse_ceiling = planned_s if recovery else .34 if far_verified and steps>0 else MAX_PULSE_S
            duration = min(pulse_ceiling, max(pulse_floor, planned_s),
                           remaining - STOP_LATENCY_S)
            if robot is None:
                robot = robot_factory()
                robot.stop()
            emit('창고 정렬 · 차체 {} {}/{}'.format('전진' if offset > 0 else '후진', steps + 1, MAX_STEPS))
            _check(cancel, deadline)
            wheel_output = SPEED if offset > 0 else -SPEED
            pulse = dict(step=steps + 1, motor_output=wheel_output, duration_s=duration,
                         before_frame_index=len(samples) - 1, before_along=offset,
                         after_frame_index=None, after_along=None, observed_advance=None,
                         command_accepted=False, stop_acknowledged=None, elapsed_s=None)
            pulses.append(pulse)
            publish()
            _check(cancel, deadline)
            started = time.monotonic()
            end = min(started + duration, deadline)
            try:
                robot.set_motors(wheel_output, wheel_output)
                pulse['command_accepted'] = True
                steps += 1
                wait = end - time.monotonic()
                if wait <= 0:
                    raise GraspError('WAREHOUSE_MOTOR_DELAY', '바퀴 명령이 지연되어 창고 정렬을 중단했습니다.')
                cancel.wait(wait)
            finally:
                pulse['stop_acknowledged'] = False
                try:
                    robot.stop()
                    pulse['stop_acknowledged'] = True
                    wheel_output = 0.
                finally:
                    elapsed = time.monotonic() - started
                    pulse['elapsed_s'] = elapsed
            publish()
            if elapsed > duration + STOP_LATENCY_S:
                raise GraspError('WAREHOUSE_MOTOR_DELAY', '바퀴 정지가 지연되어 창고 정렬을 중단했습니다.')
            motor_time += max(duration, elapsed)
            last_offset = offset
            _check(cancel, deadline)
            cancel.wait(SETTLE_S)
    finally:
        try:
            if robot is not None:
                robot.stop()
                wheel_output = 0.
        finally:
            publish()
