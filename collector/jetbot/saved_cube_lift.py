"""Replay the taught right-warehouse lift without moving the chassis or jaw."""
import time

from grasp_api import GraspError
from grasp_hardware import _read_pose, angle, ticks
from shoulder_control import HoldShoulder, ShoulderControl


class SavedCubeLift:
    POSE_BANDS = {'1': 'pan_ticks', '3': 'elbow_ticks', '5': 'camera_tilt_ticks'}

    def __init__(self, model, cancel):
        self.profile = model.config['saved_cube_lift']
        self.control = ShoulderControl(model)
        self.control.cancel = cancel
        self.target = self.profile['target_shoulder_tick']
        self.tol = self.profile['target_tolerance_ticks']
        self.lead = self.target - self.profile['final_lead_ticks']
        self.cancel = cancel

    @staticmethod
    def in_band(value, band):
        return band[0] <= value <= band[1]

    def check_grip(self, bus, jaw):
        p = self.profile
        if (not self.in_band(jaw, p['gripper_position_ticks'])
                or bus.read2(4, 42) != p['gripper_goal_tick']
                or not self.in_band(bus.read2(4, 60) & 1023, p['gripper_load_raw'])
                or bus.read1(4, 40) != 1 or bus.read1(4, 65)):
            raise GraspError('SAVED_LIFT_GRIP', '저장 자세에 맞는 집게 위치와 파지 압력이 확인되지 않습니다.')

    def check_station(self, pose):
        if any(not self.in_band(pose[sid], self.profile[key]) for sid, key in self.POSE_BANDS.items()):
            raise GraspError('SAVED_LIFT_POSE', '오른쪽 창고에서 높이를 저장한 팔과 카메라 자세가 아닙니다.')
        if pose['2'] < self.target - self.tol:
            raise GraspError('SAVED_LIFT_ABOVE_TARGET', '이미 저장 높이보다 높습니다. 팔을 내리지 않았습니다.')
        if pose['2'] > self.profile['max_start_shoulder_tick']:
            raise GraspError('SAVED_LIFT_POSE', '팔이 검증한 바닥 집기 위치보다 아래에 있습니다.')

    def inspect(self, bus):
        """Check the entire reachable corridor and report the fixed destination. Never write."""
        pose = _read_pose(bus)['positions']
        self.check_station(pose)
        self.check_grip(bus, pose['4'])
        current = pose['2']
        at_height = abs(current - self.target) <= self.tol
        if at_height:
            if bus.read1(2, 40) != 1 or bus.read1(2, 65):
                raise GraspError('SAVED_LIFT_POSE', '목표 높이에서 어깨가 자세를 유지하고 있는지 확인할 수 없습니다.')
        else:
            path = self.control._path(bus, pose, 'up', current - self.lead)
            if self.lead not in path:
                raise GraspError('SAVED_LIFT_PATH', '현재 자세에서 저장 높이까지 팔이 지나갈 공간을 확인할 수 없습니다.')
        return pose, {'target_shoulder_tick': self.target, 'current_shoulder_tick': current,
                      'already_at_height': at_height, 'station': self.profile['station']}

    def run(self, bus):
        start, summary = self.inspect(bus)
        if summary['already_at_height']:
            return dict(summary, final_shoulder_tick=start['2'], moves=0)
        count = ticks(self.control.STEP_DEGREES['up']) - ticks(0)
        deadline = time.monotonic() + 24.

        def monitor(pose):
            try:
                self.check_grip(bus, pose['4'])
            except GraspError as exc:
                raise HoldShoulder(str(exc)) from exc

        for moves in range(13):
            if self.cancel.is_set():
                raise InterruptedError('들어 올리기를 멈췄습니다.')
            current = _read_pose(bus)['positions']
            self.check_grip(bus, current['4'])
            self.check_station(current)
            if any(abs(current[sid] - start[sid]) > 2 for sid in self.POSE_BANDS):
                raise GraspError('SAVED_LIFT_POSE', '팔을 올리던 중 어깨 외 관절 위치가 바뀌었습니다.')
            if abs(current['2'] - self.target) <= self.tol:
                if bus.read1(2, 40) != 1 or bus.read1(2, 65):
                    raise GraspError('SAVED_LIFT_POSE', '목표에서 어깨 자세 유지에 실패했습니다.')
                return dict(summary, final_shoulder_tick=current['2'], moves=moves)
            if moves == 12 or time.monotonic() >= deadline:
                break
            goal = max(self.lead, current['2'] - count)
            path = self.control._path(bus, current, 'up', current['2'] - goal)
            if goal not in path:
                raise GraspError('SAVED_LIFT_PATH', '다음 올리기 구간이 관절 이동 범위를 벗어납니다.')
            try:
                step = self.control._move(bus, current, goal, 'up',
                                          stop_at=self.target if goal <= self.target else None,
                                          monitor=monitor)
            except HoldShoulder as exc:
                raise GraspError('SAVED_LIFT_GRIP', str(exc)) from exc
            if self.cancel.wait(.20):
                raise InterruptedError('들어 올리기를 멈췄습니다.')
            if step['travel_ticks'] < 3 and abs(step['final_tick'] - self.target) > self.tol:
                break
        raise GraspError('SAVED_LIFT_HEIGHT_MISSED', '팔이 저장 높이에 도달하기 전에 멈췄습니다.')
