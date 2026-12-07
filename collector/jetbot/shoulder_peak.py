"""Run on the robot. Default: preview. --execute: raise the empty arm's shoulder."""
import argparse
import json
import math
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from grasp_hardware import _read_pose, angle
from grasp_kinematics import ArmModel
from look_hardware import chassis_ownership, new_servo_bus
from shoulder_peak_plan import plan_peak


def api_status(controller):
    with urlopen('http://127.0.0.1:8080/api/' + controller + '/status', timeout=1.) as response:
        return json.load(response)


def check_station_idle():
    drive = api_status('drive')
    if (drive['armed'] or drive['running'] or not drive['stop_confirmed']
            or drive['left_speed'] != 0 or drive['right_speed'] != 0):
        raise RuntimeError('Chassis is not stopped')
    jaw = api_status('gripper')
    grasp = api_status('grasp')
    if jaw['busy'] or jaw['connected'] or grasp['busy'] or api_status('look-around')['busy']:
        raise RuntimeError('Another robot controller is active')
    return grasp['hardware_enabled']


def missing_settings(config, live_enabled):
    missing = []
    if config.get('hardware_enabled') is not True or live_enabled is not True:
        missing.append('hardware_enabled')
    for name in ('joint_axes_and_zero', 'collision_envelope', 'floor_plane',
                 'tool_contact_point', 'servo_load_thresholds'):
        if config['verified'].get(name) is not True:
            missing.append(name)
    limit = config['limits'].get('maximum_servo_load_raw')
    if type(limit) not in (int, float) or not 0 < limit < 1024:
        missing.append('maximum_servo_load_raw')
    if any(type(config['camera']['pose_ticks'].get(key)) is not int for key in ('1', '5')):
        missing.append('fixed_base_and_camera_pose')
    return missing


def move_shoulder(bus, model, config, plan, positions, report, check_idle):
    start, target = plan['start_tick'], plan['target_tick']
    limits = config['limits']
    distance_deg = abs(angle(target) - angle(start))
    duration = max(.8, 1.875 * distance_deg / limits['joint_speed_deg_s'],
                   math.sqrt((10. / math.sqrt(3.)) * distance_deg / limits['joint_acceleration_deg_s2']))
    if duration >= limits['max_job_seconds']:
        raise RuntimeError('Trajectory exceeds the configured job duration')
    direction = 1 if target > start else -1
    # Do not command progressively larger errors if gravity or an obstruction holds the arm.
    max_lead = min(6, int(limits['maximum_tracking_error_ticks']))
    tolerance = min(2, int(limits['tracking_tolerance_ticks']))
    if not 0 <= tolerance < max_lead:
        raise ValueError('Invalid tracking limits')
    before_torque = bus.read1(2, 40)
    before_speed = bus.read2(2, 46)
    if before_torque not in (0, 1) or not 0 <= before_speed <= 1023:
        raise RuntimeError('Invalid initial servo state')
    previous_goal = start
    active = False
    servo_fault = False
    stable = 0
    check_idle()
    try:
        actual = bus.read2(2, 56)
        if abs(actual - start) > 1:
            raise RuntimeError('Shoulder moved since planning')
        if start == target:
            return
        # The position write can enable torque on its own. First match live feedback.
        active = True
        bus.write2(2, 46, 80)
        bus.write2(2, 42, actual)
        bus.write1(2, 40, 1)
        now = time.monotonic()
        started = progress_at = status_at = now
        best = 0
        while True:
            now = time.monotonic()
            if now - started > limits['max_job_seconds']:
                raise RuntimeError('Maximum run time exceeded')
            if now - status_at >= .5:
                check_idle()
                status_at = time.monotonic()
            actual = bus.read2(2, 56)
            elbow = bus.read2(3, 56)
            if abs(elbow - positions['3']) > tolerance:
                raise RuntimeError('Elbow moved during shoulder motion')
            for sid in (1, 5):
                if abs(bus.read2(sid, 56) - positions[str(sid)]) > config['camera']['pose_tolerance_ticks']:
                    raise RuntimeError('Base swivel or camera pose changed')
            model.check_pose([angle(actual), angle(elbow)])
            if bus.read1(2, 65) != 0 or bus.read1(2, 40) != 1:
                servo_fault = True
                raise RuntimeError('Shoulder reported a fault or lost torque')
            if (bus.read2(2, 60) & 1023) > limits['maximum_servo_load_raw']:
                raise RuntimeError('Shoulder exceeded its calibrated load limit')
            progress = direction * (actual - start)
            if (progress < -tolerance or progress > abs(target-start) + tolerance
                    or abs(actual - previous_goal) > max_lead + tolerance):
                raise RuntimeError('Shoulder is outside the commanded path')
            if progress > best:
                best, progress_at = progress, now
            if abs(previous_goal - actual) <= tolerance:
                progress_at = now
            elif now - progress_at > .9:
                raise RuntimeError('Shoulder did not follow the command')
            u = min(1., (now - started) / duration)
            fraction = u**3 * (10. + u * (-15. + 6.*u))
            wanted = int(round(abs(target-start) * fraction))
            step = min(wanted, max(0, progress + max_lead))
            goal = start + direction * step
            if direction * (goal - previous_goal) > 0:
                bus.write2(2, 42, goal)
                report['motion_goals_sent'] += 1
                if bus.read2(2, 42) != goal:
                    raise RuntimeError('Shoulder did not acknowledge its goal')
                previous_goal = goal
            if previous_goal == target and progress > 0 and abs(target - actual) <= tolerance:
                stable += 1
                if stable == 3:
                    report['reached_tick'] = actual
                    return
            else:
                stable = 0
            time.sleep(.05)
    finally:
        if active:
            # A hold-position command can re-energize a motor that has tripped.
            powered = bus.read1(2, 40)
            if servo_fault or powered != 1 or bus.read1(2, 65) != 0:
                if powered != 0:
                    bus.write1(2, 40, 0)
                if bus.read1(2, 40) != 0:
                    raise RuntimeError('Could not verify the faulted shoulder is off')
                raise RuntimeError('Shoulder lost torque or reported a fault; motion stopped')
            actual = bus.read2(2, 56)
            if not 0 <= actual <= 1023:
                raise RuntimeError('Cannot verify stopping position')
            bus.write2(2, 42, actual)
            if bus.read2(2, 42) != actual:
                raise RuntimeError('Could not confirm shoulder hold')
            bus.write2(2, 46, before_speed)
            # Keep a raised arm supported. Release a previously idle, stationary shoulder.
            if not before_torque and abs(actual - start) <= 1:
                bus.write1(2, 40, 0)
                if bus.read1(2, 40) != 0:
                    raise RuntimeError('Could not confirm shoulder released')


def run(execute, report):
    config = json.loads(Path(__file__).with_name('grasp_calibration.json').read_text())
    model = ArmModel(config)
    with chassis_ownership():
        live_enabled = check_station_idle()
        missing = missing_settings(config, live_enabled)
        bus = new_servo_bus((2,) if execute and not missing else ())
        from arm_limits import clip_arm_goal
        try:
            bus.open()
            positions = _read_pose(bus)['positions']
            start, elbow, tilt = (positions[key] for key in ('2', '3', '5'))
            lower, upper = bus.read2(2, 9), bus.read2(2, 11)
            if not 0 <= lower <= start <= upper <= 1023 or lower >= upper:
                raise RuntimeError('Invalid shoulder travel limits')
            lower, _ = clip_arm_goal(2, start, lower, elbow, tilt)
            upper, _ = clip_arm_goal(2, start, upper, elbow, tilt)
            plan = plan_peak(model, start, elbow, lower, upper)
            report.update(plan=plan, missing_settings=missing, start_positions=positions,
                          initial_shoulder_enabled=bus.read1(2, 40))
            if not execute:
                report['outcome'] = 'preview'
            elif missing:
                report['outcome'] = 'blocked_before_motion'
            else:
                camera = config['camera']
                if any(abs(positions[key] - camera['pose_ticks'][key]) > camera['pose_tolerance_ticks']
                       for key in ('1', '5')):
                    raise RuntimeError('Current pose differs from the calibrated base and camera pose')

                def check_live():
                    if check_station_idle() is not True:
                        raise RuntimeError('Automatic arm motion was disabled')
                    if bus.read1(2, 65) or bus.read1(3, 65):
                        raise RuntimeError('Arm servo fault')
                    if not bus.read1(2, 15) <= bus.read1(2, 62) <= bus.read1(2, 14):
                        raise RuntimeError('Supply voltage outside servo limits')
                    if bus.read1(2, 63) >= bus.read1(2, 13):
                        raise RuntimeError('Shoulder temperature at limit')
                    if bus.read1(3, 40) != 1:
                        raise RuntimeError('Elbow must already be holding its calibrated angle')

                move_shoulder(bus, model, config, plan, positions, report, check_live)
                report['outcome'] = 'at_target'
        finally:
            try:
                if 'start_positions' in report:
                    report['end_positions'] = _read_pose(bus)['positions']
                    report['final_shoulder_enabled'] = bus.read1(2, 40)
            finally:
                bus.close()


def interrupt(signum, frame):
    raise InterruptedError('Interrupted by signal {}'.format(signum))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    result = {'utc': datetime.now(timezone.utc).isoformat(), 'execute': args.execute,
              'outcome': 'error', 'motion_goals_sent': 0}
    try:
        run(args.execute, result)
    except Exception as error:
        result.update(outcome='error', error=str(error))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    sys.exit(0 if result['outcome'] in ('at_target', 'preview') else 2)
