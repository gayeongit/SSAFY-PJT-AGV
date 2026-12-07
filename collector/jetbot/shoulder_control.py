"""Bounded manual shoulder steps and an empty-arm down/up cycle."""
from collections import OrderedDict
import threading
import time

from grasp_hardware import _read_pose, angle, ticks
from look_hardware import chassis_ownership, new_servo_bus


class HoldShoulder(RuntimeError):
    """A tool monitor stopped the run while the shoulder was still healthy."""


class ShoulderControl:
    STEP_DEGREES = {'up': 8.0, 'down': 2.0}
    STOP_LOAD_RAW = {'up': 650, 'down': 250}
    CYCLE_DOWN_STEPS = 8
    RETURN_TOLERANCE = 4
    RETURN_LEAD_TICKS = 14

    def __init__(self, model):
        self.model = model
        self.requests = OrderedDict()
        self.cancel = threading.Event()

    def stop(self):
        self.cancel.set()
        return {'stop_requested': True}

    def step(self, payload):
        direction, request_id = payload.get('direction'), payload.get('request_id')
        if direction not in ('up', 'down', 'cycle'):
            raise ValueError('팔 이동 방향이 올바르지 않습니다.')
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 100:
            raise ValueError('100자 이내의 request_id가 필요합니다.')
        # The dashboard admission lock serializes all calls to this method.
        if request_id in self.requests:
            previous_direction, previous_result = self.requests[request_id]
            if previous_direction != direction:
                raise ValueError('같은 요청 번호를 다른 방향에 사용할 수 없습니다.')
            if previous_result is None:
                raise RuntimeError('이미 처리한 요청입니다. 팔 위치를 확인한 뒤 다시 누르세요.')
            return dict(previous_result, duplicate=True)
        self.requests[request_id] = direction, None
        if len(self.requests) > 64:
            self.requests.popitem(last=False)
        self.cancel.clear()
        with chassis_ownership():
            bus = new_servo_bus((2,))
            try:
                bus.open()
                result = self._cycle(bus) if direction == 'cycle' else self._step(bus, direction)
            finally:
                bus.close()
        self.requests[request_id] = direction, result
        return result

    def _path(self, bus, pose, direction, count, min_z=None):
        from arm_limits import clip_arm_goal
        start, elbow, tilt = (pose[key] for key in ('2', '3', '5'))
        low, high = bus.read2(2, 9), bus.read2(2, 11)
        if not 0 <= low <= start <= high <= 1023 or low >= high:
            raise RuntimeError('어깨 관절의 이동 범위를 확인할 수 없습니다.')
        height_sign = 1 if direction == 'up' else -1
        start_z = float(self.model.check_pose([angle(start), angle(elbow)])[2])
        candidates = []
        for sign in (-1, 1):
            limit = max(low, min(high, start + sign * count))
            limit, _ = clip_arm_goal(2, start, limit, elbow, tilt)
            z = start_z
            path = []
            for target in range(start + sign, limit + sign, sign):
                try:
                    next_z = float(self.model.check_pose([angle(target), angle(elbow)])[2])
                except ValueError:
                    break
                if height_sign * (next_z - z) <= 0 or (min_z is not None and next_z < min_z):
                    break
                path.append(target)
                z = next_z
            if path:
                candidates.append((height_sign * (z - start_z), path))
        return max(candidates, default=(0., []), key=lambda item: item[0])[1]

    def _step(self, bus, direction):
        pose = _read_pose(bus)['positions']
        count = ticks(self.STEP_DEGREES[direction]) - ticks(0)
        path = self._path(bus, pose, direction, count)
        if len(path) != count:
            raise RuntimeError('현재 자세에서 이 방향으로 팔을 움직일 여유가 없습니다.')
        return self._move(bus, pose, path[-1], direction)

    def _cycle(self, bus):
        start = _read_pose(bus)['positions']
        home = start['2']
        down_step = ticks(self.STEP_DEGREES['down']) - ticks(0)
        up_step = ticks(self.STEP_DEGREES['up']) - ticks(0)
        config = self.model.config
        # Keep the empty-arm sweep above the cube tops in the station model.
        floor = config['geometry']['floor_z_mm']
        min_z = floor + config['cube']['edge_mm'] + 15.
        down_path = self._path(bus, start, 'down', down_step * self.CYCLE_DOWN_STEPS, min_z)
        down_targets = down_path[down_step - 1::down_step]
        if not down_targets:
            raise RuntimeError('현재 자세에서 안전하게 내릴 수 있는 구간이 부족합니다.')
        down_sign = 1 if down_path[0] > home else -1
        up_path = self._path(bus, start, 'up', self.RETURN_LEAD_TICKS)
        # Extra goal distance supplies starting force while the feedback stops
        # the return at the original position. It must be within the swept path.
        return_limit = up_path[-1] if up_path and (up_path[0] - home) * down_sign < 0 else home
        bottom = dict(start)
        bottom['2'] = down_targets[-1]
        return_path = self._path(bus, bottom, 'up', abs(bottom['2'] - return_limit), min_z)
        if home not in return_path or return_limit not in return_path:
            raise RuntimeError('시작 높이로 돌아오는 경로를 확인하지 못했습니다.')
        deadline = time.monotonic() + 17.
        lowest = home
        last = {'final_tick': home, 'angle_deg': round(angle(home), 1)}
        outcome = 'down_incomplete'
        for target in down_targets:
            if self.cancel.is_set() or time.monotonic() >= deadline:
                break
            pose = self._cycle_pose(bus, start)
            last = self._move(bus, pose, target, 'down')
            lowest = last['final_tick']
            if not last['reached']:
                break
        else:
            outcome = 'return_incomplete'
            for _ in range(self.CYCLE_DOWN_STEPS):
                if self.cancel.is_set() or time.monotonic() >= deadline:
                    break
                pose = self._cycle_pose(bus, start)
                current = pose['2']
                if abs(home - current) <= self.RETURN_TOLERANCE:
                    outcome = 'complete'
                    break
                if (current - home) * down_sign < 0:
                    break
                target = current - down_sign * min(up_step, abs(current - return_limit))
                if target not in return_path:
                    break
                last = self._move(bus, pose, target, 'up', stop_at=home)
                if abs(last['final_tick'] - home) <= self.RETURN_TOLERANCE:
                    outcome = 'complete'
                    break
                if last['travel_ticks'] < 3:
                    break
        if self.cancel.is_set():
            outcome = 'stopped'
        return dict(last, direction='cycle', outcome=outcome, reached=outcome == 'complete',
                    start_tick=home, lowest_tick=lowest,
                    travel_deg=round(abs(angle(lowest) - angle(home)), 1))

    @staticmethod
    def _cycle_pose(bus, start):
        pose = _read_pose(bus)['positions']
        if any(abs(pose[key] - start[key]) > 2 for key in ('1', '3', '4', '5')):
            raise RuntimeError('어깨 외 다른 관절 위치가 변해 동작을 끊었습니다.')
        return pose

    def _move(self, bus, pose, target, direction, stop_at=None, monitor=None):
        start = pose['2']
        sign = 1 if target > start else -1
        initially_enabled = bus.read1(2, 40)
        min_voltage, max_voltage = bus.read1(2, 15), bus.read1(2, 14)
        max_temperature = bus.read1(2, 13)
        firmware_limit = min(bus.read2(2, 16), bus.read1(2, 39) * 10)
        if not 20 < firmware_limit <= 1000:
            raise RuntimeError('어깨 모터의 출력 제한을 확인할 수 없습니다.')
        stop_load = min(self.STOP_LOAD_RAW[direction], firmware_limit - 20)
        if (initially_enabled not in (0, 1) or bus.read1(2, 65)
                or not min_voltage <= bus.read1(2, 62) <= max_voltage
                or not 0 < bus.read1(2, 63) < max_temperature):
            raise RuntimeError('어깨 모터 상태 또는 전원을 확인하세요.')
        current = bus.read2(2, 56)
        if abs(current - start) > 1:
            raise RuntimeError('팔 위치가 바뀌었습니다. 멈춘 뒤 다시 눌러 주세요.')
        keep_hold = False
        peak_load = best_progress = reported_progress = stable = 0
        reached = False
        try:
            if self.cancel.is_set():
                return dict(direction=direction, reached=False, held=bool(initially_enabled),
                            final_tick=current, angle_deg=round(angle(current), 1), travel_ticks=0)
            bus.write2(2, 46, 70 if stop_at is not None else 150)
            if not initially_enabled:
                bus.write2(2, 42, current)
                bus.write1(2, 40, 1)
            bus.write2(2, 42, target)
            if bus.read2(2, 42) != target:
                raise RuntimeError('어깨 모터가 목표 위치를 확인하지 못했습니다.')
            started = last_progress = time.monotonic()
            while True:
                actual = _read_pose(bus)['positions']
                final_tick = actual['2']
                if not min(start, target) - 2 <= final_tick <= max(start, target) + 2:
                    raise RuntimeError('어깨가 요청한 이동 범위를 벗어났습니다.')
                if any(abs(actual[key] - pose[key]) > 2 for key in ('1', '3', '4', '5')):
                    raise RuntimeError('어깨 외 다른 관절 위치가 변해 이동을 멈췄습니다.')
                self.model.check_pose([angle(final_tick), angle(actual['3'])])
                peak_load = max(peak_load, bus.read2(2, 60) & 1023)
                if (peak_load > stop_load or bus.read1(2, 65) or bus.read1(2, 40) != 1
                        or bus.read1(2, 63) >= max_temperature
                        or not min_voltage <= bus.read1(2, 62) <= max_voltage):
                    raise RuntimeError('어깨 모터의 부하 또는 전원 상태로 이동을 멈췄습니다.')
                if monitor is not None:
                    monitor(actual)
                now = time.monotonic()
                progress = sign * (final_tick - start)
                best_progress = max(best_progress, progress)
                if progress >= reported_progress + 2:
                    reported_progress, last_progress = progress, now
                stable = stable + 1 if abs(final_tick - target) <= 2 and progress > 2 else 0
                if self.cancel.is_set() or (stop_at is not None and sign * (stop_at - final_tick) <= 2):
                    break
                if stable >= 2:
                    reached = True
                    break
                if now - last_progress >= .5 or now - started >= 1.2:
                    break
                time.sleep(.04)

            # A stalled motor must stop driving against the old target.
            if not reached:
                bus.write2(2, 42, final_tick)
                if bus.read2(2, 42) != final_tick:
                    raise RuntimeError('어깨가 멈춘 위치를 확인하지 못했습니다.')
            keep_hold = reached or initially_enabled == 1 or progress > 2
            return dict(direction=direction, reached=reached, held=keep_hold,
                        before_deg=round(angle(start), 1), angle_deg=round(angle(final_tick), 1),
                        start_tick=start, target_tick=target, final_tick=final_tick,
                        peak_load_raw=peak_load, travel_ticks=best_progress,
                        duration_s=round(time.monotonic()-started, 3))
        except HoldShoulder:
            # Cancel the previous motion goal without dropping a healthy arm.
            final_tick = bus.read2(2, 56)
            if (min(start, target) - 2 <= final_tick <= max(start, target) + 2
                    and bus.read1(2, 40) == 1 and not bus.read1(2, 65)):
                bus.write2(2, 42, final_tick)
                keep_hold = bus.read2(2, 42) == final_tick
            raise
        finally:
            if not keep_hold:
                bus.write1(2, 40, 0)
                if bus.read1(2, 40) != 0:
                    raise RuntimeError('어깨 모터 힘이 풀렸는지 확인하지 못했습니다.')
