"""Exclusive, feedback-checked SCS movement. No hardware access on import."""
import math
import time
import numpy as np

from look_hardware import new_servo_bus


def new_bus():
    return new_servo_bus((2, 3, 4))


def angle(p):return (p-512)*180./850.
def ticks(a):return int(round(512+a*850./180.))


def _read_pose(bus):
    positions = {str(sid): bus.read2(sid, 56) for sid in (1, 2, 3, 4, 5)}
    if any(type(value) is not int or not 0 <= value <= 1023 for value in positions.values()):
        raise RuntimeError('Invalid servo feedback')
    return {'positions': positions, 'q_deg': [angle(positions['2']), angle(positions['3'])]}


def read_pose():
    bus = new_bus()
    try:
        bus.open()
        return _read_pose(bus)
    finally:
        bus.close()


class Executor:
    def __init__(self,config,model,cancel,emit,frame_check,bus_factory=None):
        self.config=config;self.model=model;self.cancel=cancel;self.emit=emit
        self.frame_check=frame_check;self.bus_factory=bus_factory or new_bus
        self.bus=None;self.active=set();self.bounds={};self.started=None
        self.lift_bus_factory = bus_factory or (lambda: new_servo_bus((2, 3)))
        self.held_jaw = None
        self.held_lift_height = None
        self.held_pitch_limit = None

    def check(self):
        if self.cancel.is_set():raise InterruptedError('Grasp cancelled')
        if time.monotonic()-self.started>self.config['limits']['max_job_seconds']:
            raise RuntimeError('Job timeout')
        self.frame_check()
        for sid,value in self.config['camera']['pose_ticks'].items():
            if abs(self.bus.read2(int(sid),56)-value)>self.config['camera']['pose_tolerance_ticks']:
                raise RuntimeError('Camera/base pose changed; stop and recalibrate/reselect')
        max_load=self.config['limits']['maximum_servo_load_raw']
        monitored = (2, 3) if self.held_jaw is not None else self.active
        for sid in monitored:
            load=self.bus.read2(sid,60)&1023
            if load>max_load:raise RuntimeError('Servo load exceeded calibrated threshold')
            if self.held_jaw is not None:
                if self.bus.read1(sid, 65) != 0:
                    raise RuntimeError('팔 관절 모터가 오류를 보고했습니다.')
                if sid in self.active and self.bus.read1(sid, 40) != 1:
                    raise RuntimeError('상승 중 팔 관절의 힘이 풀렸습니다.')
        if self.held_jaw is not None:
            self._check_held_jaw()

    def _check_start_pose(self, expected_q):
        q=[angle(self.bus.read2(s,56)) for s in (2,3)]
        if max(abs(a-b) for a,b in zip(q,expected_q))>1.2:
            raise RuntimeError('Arm pose changed since planning')
        return self.model.check_pose(q)

    def _open_bus(self, expected_q, factory):
        self.bus=factory();self.bus.open();self.started=time.monotonic()
        self._check_start_pose(expected_q)
        for sid in (2,3,4):
            lo,hi=self.bus.read2(sid,9),self.bus.read2(sid,11)
            if not 0<=lo<hi<=1023:raise RuntimeError('Invalid servo limits')
            if sid == 4:
                # The installed arm limits restrict the jaw to -90..0 degrees.
                lo, hi = max(lo, ticks(-90.)), min(hi, ticks(0.))
                if lo >= hi:
                    raise RuntimeError('Jaw travel limits do not overlap the servo limits')
            self.bounds[sid]=(lo,hi)
        jaw_min, jaw_max = self.bounds[4]
        if not jaw_min <= self.bus.read2(4, 56) <= jaw_max:
            raise RuntimeError('Initial jaw position outside allowed travel')

    def open(self,expected_q,plan=None):
        self._open_bus(expected_q, self.bus_factory)
        if plan is not None:self.validate_plan(plan)
        self._enable_joints((2, 3, 4))

    def _enable_joints(self, joints):
        jaw_min, jaw_max = self.bounds[4]
        self.check()
        for sid in joints:
            self.check()
            p=self.bus.read2(sid,56)
            if sid == 4 and not jaw_min <= p <= jaw_max:
                raise RuntimeError('Jaw moved outside allowed travel before torque enable')
            self.bus.write2(sid,46,80)
            self.active.add(sid)
            self.bus.write2(sid,42,p)
            self.bus.write1(sid,40,1)

    def _check_held_jaw(self):
        goal, start_position = self.held_jaw
        if self.bus.read1(4, 40) != 1 or self.bus.read2(4, 42) != goal:
            raise RuntimeError('집게가 파지 목표를 유지하지 못했습니다.')
        if self.bus.read1(4, 65) != 0:
            raise RuntimeError('집게 모터가 오류를 보고했습니다.')
        position = self.bus.read2(4, 56)
        lower, upper = self.bounds[4]
        tolerance = self.config['limits']['tracking_tolerance_ticks']
        if not lower <= position <= upper or abs(position - start_position) > tolerance:
            raise RuntimeError('큐브를 잡은 집게의 폭이 변했습니다.')
        load = self.bus.read2(4, 60) & 1023
        gripper = self.config['gripper']
        if not gripper['contact_load_raw'] <= load <= gripper['maximum_load_raw']:
            raise RuntimeError('집게 출력이 큐브를 잡고 있을 때의 보정 범위를 벗어났습니다.')

    def open_held_lift(self, expected_q, plan):
        """Start a vertical arm move without sending any command to the jaw."""
        self._open_bus(expected_q, self.lift_bus_factory)
        self._validate_arm_segments((plan['segments']['lift'],))
        gripper = self.config['gripper']
        limits = self.config['limits']
        thresholds = (gripper['contact_load_raw'], gripper['maximum_load_raw'],
                      limits['maximum_servo_load_raw'])
        if (not all(type(n) in (float, int) and math.isfinite(n) for n in thresholds)
                or not 0 < thresholds[0] < thresholds[1] <= thresholds[2] < 1024):
            raise RuntimeError('파지와 관절의 출력 기준을 먼저 보정해야 합니다.')
        goal, position = self.bus.read2(4, 42), self.bus.read2(4, 56)
        lower, upper = self.bounds[4]
        if not lower <= goal <= upper or abs(goal - position) > limits['maximum_tracking_error_ticks']:
            raise RuntimeError('집게가 파지 목표 위치에 도달하지 못했습니다.')
        self.held_jaw = (goal, position)
        self.check()
        for _ in range(2):
            self.wait_jaw_sample()
            self.check()
            if abs(self.bus.read2(4, 56) - position) > 1:
                raise RuntimeError('집게가 아직 움직이고 있습니다.')
        start_tip = self._check_start_pose(expected_q)
        rise = plan['lift_height_mm']
        self.held_lift_height = (float(start_tip[2]), plan['lift_xyz_mm'][2], rise)
        if 'max_pitch_change_deg' in plan:
            start = [angle(self.bus.read2(s,56)) for s in (2,3)]
            self.held_pitch_limit = (start[1]-start[0], plan['max_pitch_change_deg'])
        self._enable_joints((2, 3))

    def current_pose(self):
        """Read under our existing servo lock, including after chassis travel."""
        self.check()
        pose = _read_pose(self.bus)
        self.model.check_pose(pose['q_deg'])
        return pose

    def _validate_arm_segments(self, segments):
        # Validate the complete trajectory against physical register limits
        # before enabling torque or sending any goal.
        for segment in segments:
            for sample in segment['samples']:
                quantized = [angle(ticks(a)) for a in sample['q_deg']]
                self.model.check_pose(quantized)
                for sid, a in zip((2, 3), sample['q_deg']):
                    if not self.bounds[sid][0] <= ticks(a) <= self.bounds[sid][1]:
                        raise RuntimeError('Planned path exceeds actual EEPROM limits')

    def validate_plan(self, plan):
        self._validate_arm_segments(plan['segments'].values())
        opening = plan['opening_mm']
        closing = plan.get('closing_mm')
        if closing is None:
            width = opening - 2 * self.config['limits']['jaw_margin_mm']
            closing = width - self.config['gripper']['max_compression_mm']
        self.gap_target(opening)
        self.gap_target(closing)

    def gap_target(self, width):
        table = np.asarray(self.config['gripper']['gap_angle_table'], dtype=float)
        if (table.ndim != 2 or table.shape[0] < 2 or table.shape[1] != 2
                or not np.all(np.isfinite(table)) or np.any(np.diff(table[:, 0]) <= 0)
                or not table[0, 0] <= width <= table[-1, 0]):
            raise RuntimeError('Planned gap exceeds calibrated table')
        target = ticks(float(np.interp(width, table[:, 0], table[:, 1])))
        if not self.bounds[4][0] <= target <= self.bounds[4][1]:
            raise RuntimeError('Planned gap exceeds allowed jaw travel')
        return target

    def grouped_arm_goal(self,goals):
        from SCSCtrl.scservo_sdk.group_sync_write import GroupSyncWrite
        from SCSCtrl.scservo_sdk.scservo_def import SCS_LOBYTE,SCS_HIBYTE
        packet=GroupSyncWrite(self.bus.port,self.bus.packet,42,2)
        try:
            for sid,value in goals.items():
                if sid not in (2,3) or not self.bounds[sid][0]<=value<=self.bounds[sid][1]:
                    raise RuntimeError('Invalid arm command')
                if not packet.addParam(sid,[SCS_LOBYTE(value),SCS_HIBYTE(value)]):
                    raise RuntimeError('Could not add synchronized goal')
            self.bus._pace()
            result=packet.txPacket();self.bus.last_io=time.monotonic()
            if result!=0:raise RuntimeError('Sync Write failed: '+str(result))
            # During placement the closed-loop controller checks actual motion.
            # A stale goal echo alone is neither a failed move nor arrival.
            observe=getattr(self,'placement_goal_observer',None)
            if observe is not None:
                reported={sid:self.bus.read2(sid,42) for sid in goals}
                if reported!=goals:
                    actual={sid:self.bus.read2(sid,56) for sid in goals}
                    observe('placement_goal_readback',requested=goals,reported=reported,
                            actual=actual,action='continue_from_feedback')
                return
            for sid,value in goals.items():
                if self.bus.read2(sid,42)!=value:raise RuntimeError('Goal register was not confirmed')
        finally:packet.clearParam()

    def segment(self,name,segment):
        self.emit(name);started=time.monotonic();previous=None
        last_command = None
        for sample in segment['samples']:
            q=sample['q_deg']
            goals={s:ticks(a) for s,a in zip((2,3),q)}
            due=started+sample['t']
            if last_command is not None and goals!=previous:
                # If feedback or a write takes longer than expected, do not
                # rush the remaining goals to catch up with the original clock.
                sent_at, sample_at = last_command
                due=max(due,sent_at+sample['t']-sample_at)
            while time.monotonic()<due:
                if self.cancel.wait(min(.03,max(0.,due-time.monotonic()))):
                    raise InterruptedError('Grasp cancelled')
            self.check()
            self.model.check_pose(q)
            actual={s:self.bus.read2(s,56) for s in (2,3)}
            self.model.check_pose([angle(actual[s]) for s in (2,3)])
            self._check_actual_pitch(actual)
            if previous and any(abs(actual[s]-previous[s])>self.config['limits']['maximum_tracking_error_ticks'] for s in (2,3)):
                raise RuntimeError('Arm is not following trajectory')
            if goals!=previous:
                sent_at=time.monotonic()
                self.grouped_arm_goal(goals)
                last_command=(sent_at,sample['t'])
                previous=goals
        end=time.monotonic()+2.;stable=0
        while time.monotonic()<end:
            self.check()
            actual = {sid: self.bus.read2(sid, 56) for sid in (2, 3)}
            self._check_actual_pitch(actual)
            settled = all(abs(actual[sid] - previous[sid]) <= self.config['limits']['tracking_tolerance_ticks']
                          for sid in (2, 3))
            if settled and self.held_lift_height is not None:
                start_z, goal_z, rise = self.held_lift_height
                actual_z = self.model.check_pose([angle(actual[sid]) for sid in (2, 3)])[2]
                tolerance = min(2., rise * .1)
                settled = abs(actual_z - goal_z) <= tolerance and abs((actual_z - start_z) - rise) <= tolerance
            if settled:
                stable+=1
                if stable>=3:return
            else:stable=0
            if self.cancel.wait(.1):raise InterruptedError('Grasp cancelled')
        raise RuntimeError('Arm did not settle at target')

    def _check_actual_pitch(self, actual):
        if self.held_pitch_limit is not None:
            baseline, limit = self.held_pitch_limit
            pitch = angle(actual[3])-angle(actual[2])
            if abs(pitch-baseline) > limit:
                raise RuntimeError('큐브를 든 집게의 실제 각도가 허용 범위를 벗어났습니다.')

    def jaw_feedback(self, previous_goal):
        self.check()
        position = self.bus.read2(4, 56)
        load = self.bus.read2(4, 60) & 1023
        if not self.bounds[4][0] <= position <= self.bounds[4][1]:
            raise RuntimeError('집게 위치가 설정된 동작 범위를 벗어났습니다.')
        if load > self.config['gripper']['maximum_load_raw']:
            raise RuntimeError('집게 출력이 보정된 상한을 넘었습니다.')
        if abs(position - previous_goal) > self.config['limits']['maximum_tracking_error_ticks']:
            raise RuntimeError('집게가 목표 위치를 따라가지 못했습니다.')
        return position, load

    def wait_jaw_sample(self):
        if self.cancel.wait(.1):
            raise InterruptedError('Grasp cancelled')

    def jaw_contact(self, position, load, previous_goal, hold_band=None):
        threshold = self.config['gripper']['contact_load_raw']
        if load < threshold:
            return False
        # Keep the existing goal steady while observing a possible contact.
        # Advancing the ramp here would both squeeze harder and skip setpoints.
        positions = [position]
        for _ in range(4):
            self.wait_jaw_sample()
            position, load = self.jaw_feedback(previous_goal)
            if load < threshold:
                return False
            positions.append(position)
            recent = positions[-3:]
            if len(recent) == 3 and max(recent) - min(recent) <= 1:
                if hold_band is not None:
                    if not hold_band[0] <= position <= hold_band[1]:
                        raise RuntimeError('집게가 큐브 폭과 맞지 않는 위치에서 걸렸습니다.')
                    # Rewriting to the encoder position would release pressure.
                    self.held_jaw = (previous_goal, position)
                    self._check_held_jaw()
                    return True
                self.bus.write2(4, 42, position)
                return True
        raise RuntimeError('집게 출력이 높은 채 위치가 계속 변해 닫기를 멈췄습니다.')

    def gap(self, width, closing=False, hold_width_mm=None):
        goal = self.gap_target(width)
        start = self.bus.read2(4, 56)
        gripper = self.config['gripper']
        table = gripper['gap_angle_table']
        hold_band = None
        if hold_width_mm is not None:
            if not closing:
                raise ValueError('Contact hold is only supported when closing')
            # Compare contact with the calibrated width, not with motor load alone.
            opposite = self.gap_target(hold_width_mm)
            tolerance = self.config['limits']['tracking_tolerance_ticks']
            hold_band = (min(goal, opposite)-tolerance, max(goal, opposite)+tolerance)
        if closing and (start - goal) * (table[-1][1] - table[0][1]) <= 0:
            raise RuntimeError('집게가 이미 닫힘 목표에 도달했거나 더 좁아져 있습니다.')
        step = max(.1, self.config['gripper']['closing_speed_deg_s'] * .1 * 850. / 180.)
        count = max(1, int(math.ceil(abs(goal - start) / step)))
        previous = start
        candidate = {'contact_candidate': True, 'verified_grasp': False}
        for target in np.linspace(start, goal, count + 1)[1:]:
            position, load = self.jaw_feedback(previous)
            if closing:
                if previous == start and load >= gripper['contact_load_raw']:
                    raise RuntimeError('닫기 전부터 집게 출력이 높아 접촉을 구분할 수 없습니다.')
                if self.jaw_contact(position, load, previous, hold_band):
                    return candidate
            previous = int(round(target))
            self.bus.write2(4, 42, previous)
            self.wait_jaw_sample()

        # An object can first touch on the last command. Sample that position
        # before reporting an empty close, just as during the ramp.
        deadline = time.monotonic() + 2.
        settled = []
        while time.monotonic() < deadline:
            position, load = self.jaw_feedback(goal)
            if closing and self.jaw_contact(position, load, goal, hold_band):
                return candidate
            if abs(position - goal) <= self.config['limits']['tracking_tolerance_ticks']:
                if not closing:
                    return {'opened': True}
                if load < gripper['contact_load_raw']:
                    settled = (settled + [position])[-3:]
                else:
                    settled.clear()
                if len(settled) == 3 and max(settled) - min(settled) <= 1:
                    return {'contact_candidate': False, 'verified_grasp': False}
            else:
                settled.clear()
            self.wait_jaw_sample()
        raise RuntimeError('집게가 요청한 폭에 도달하지 못했습니다.')

    def close(self):
        failures=[]
        if self.bus:
            try:
                for sid in sorted(self.active):
                    if sid == 4 and self.held_jaw is not None:
                        # Keep clamping only while the measured grip remains normal.
                        try:
                            self._check_held_jaw()
                            continue
                        except Exception:
                            pass
                    try:self.bus.write2(sid,42,self.bus.read2(sid,56))
                    except Exception as e:failures.append(str(e))
            finally:self.bus.close()
        if failures:raise RuntimeError('Hold not confirmed: '+'; '.join(failures))
