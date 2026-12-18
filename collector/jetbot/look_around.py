"""Dashboard jobs for a camera sweep or one view, with fresh frames at each stop."""
import json
import math
import os
import threading
import time
from pathlib import Path

from camera_motion import CameraMotion, LOOK_VIEWS, angle
from grasp_api import GraspError
from stacking_alignment import COMMANDS as STACK_COMMANDS

# On the Nano, a fresh image, tape detection and the two servo readbacks can
# take over half a second per sample. Wheels are stopped throughout this window.
FAR_EDGE_CONFIRM_SECONDS = 2.5
FAR_EDGE_CONFIRM_FRAMES = 4


def load_front_pan(path=Path('/home/jetbot/road_test/camera_front.json')):
    try:
        front = json.loads(path.read_text())['pan_deg']
        if isinstance(front, bool) or not isinstance(front, (int, float)) or not math.isfinite(front):
            raise ValueError('Invalid pan_deg')
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise GraspError('FRONT_CALIBRATION', '카메라의 정면 보정값을 확인해 주세요.') from exc
    return front


def load_view_center():
    return load_front_pan(Path(__file__).resolve().with_name('view_center.json'))


def load_view_left(path=None):
    path = path or Path(__file__).resolve().with_name('view_center.json')
    try:
        value = json.loads(path.read_text()).get('left_pan_tick')
        if value is not None and (type(value) is not int or not 0 <= value <= 1023):
            raise ValueError('Invalid left_pan_tick')
        return value
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise GraspError('LEFT_CALIBRATION', '카메라의 왼쪽 보기 기준을 확인해 주세요.') from exc


def load_view_tilt():
    try:
        value = json.loads(Path(__file__).resolve().with_name('view_center.json').read_text())['tilt_deg']
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Invalid tilt_deg')
        return value
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise GraspError('FRONT_CALIBRATION', '카메라의 중앙 위아래 각도를 확인해 주세요.') from exc


class LookAround:
    VIEWS = LOOK_VIEWS

    def __init__(self, frame_provider, activity_guard, ownership_factory, bus_factory,
                 motion_factory=CameraMotion, frame_timeout=2.0, front_provider=load_front_pan,
                 single_view_front_provider=load_view_center, warehouse_bus_factory=None,
                 warehouse_reference_path=None, warehouse_robot_factory=None, center_tilt_provider=None,
                 carry_return=None, stacking_alignment=None, center_alignment=None):
        self.frame_provider = frame_provider
        self.activity_guard = activity_guard
        self.ownership_factory = ownership_factory
        self.bus_factory = bus_factory
        self.motion_factory = motion_factory
        self.frame_timeout = frame_timeout
        self.front_provider = front_provider
        self.single_view_front_provider = single_view_front_provider
        self.warehouse_bus_factory = warehouse_bus_factory
        self.center_tilt_provider = center_tilt_provider
        self.carry_return = carry_return
        self.stacking_alignment = stacking_alignment
        self.center_alignment = center_alignment
        self.reference_path = (Path(warehouse_reference_path) if warehouse_reference_path is not None
                               else Path(__file__).resolve().with_name('warehouse_reference.json'))
        self.warehouse_robot_factory = warehouse_robot_factory
        self._lock = threading.Lock()
        self._state = dict(phase='idle', busy=False, cycle=0, side='center',
                           observations=0, error=None, request_id=None)
        self._last_warehouse_teach = None
        self._requests = {}
        self._cancel = None
        self._thread = None
        self._closed = False

    def _report(self, job, **extra):
        teach = self._last_warehouse_teach
        summary = None
        if teach is not None:
            summary = {field: teach.get(field) for field in
                       ('request_id', 'phase', 'stage', 'observations', 'detected_frames',
                        'well_framed_frames', 'unstable_pairs', 'feature_kind', 'reference_written', 'error', 'error_code')}
            if teach['observations'] and not teach['well_framed_frames']:
                summary['framing_hint'] = ('오른쪽 창고의 테두리 전체가 영상 중앙에 오도록 맞춰 주세요.'
                                           if teach['detected_frames'] else
                                           '오른쪽 창고의 검은 테두리 네 변 또는 먼 쪽 양 모서리와 이어진 옆선이 보이는지 확인하세요.')
        return dict(job, warehouse_reference_saved=self.reference_path.is_file(),
                    last_warehouse_teach=summary, **extra)

    def status(self):
        with self._lock:
            return self._report(self._state)

    def chassis_moved(self):
        with self._lock:
            if self._state.get('chassis_aligned'):
                self._state.update(chassis_aligned=False, stage='차체 이동 후 중앙 위치 재확인 필요')

    @staticmethod
    def _request_id(payload):
        request_id = payload.get('request_id')
        if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 100:
            raise ValueError('둘러보기 요청 ID가 필요합니다.')
        return request_id

    def start(self, payload):
        request_id = self._request_id(payload)
        direction = payload.get('direction')
        if 'direction' in payload and direction not in ('center', 'left', 'right', 'warehouse', 'loading_view',
                                                        'warehouse_teach', 'tilt_up', 'tilt_down',
                                                        'carry_raise', 'carry_return') + tuple(STACK_COMMANDS):
            raise ValueError('지원하지 않는 카메라 동작입니다.')
        with self._lock:
            if request_id in self._requests:
                previous = self._requests[request_id]
                if 'direction' in previous and previous['direction'] != direction:
                    raise GraspError('REQUEST_ID_CONFLICT', '같은 요청 ID의 카메라 동작을 변경할 수 없습니다.')
                return self._report(previous, duplicate=True)
            if self._closed:
                raise GraspError('SHUTTING_DOWN', '앱을 종료하는 중입니다.')
            if self._state['busy']:
                raise GraspError('LOOK_AROUND_BUSY', '이미 주변을 둘러보고 있습니다.')
            job = dict(request_id=request_id, phase='running', busy=True, cycle=1,
                       direction=direction, side='center', observations=0, error=None)
            if direction in STACK_COMMANDS:
                if self.stacking_alignment is None:
                    raise GraspError('STACK_UNAVAILABLE', '적재 구역 정렬이 아직 설정되지 않았습니다.')
                job.update(zone=STACK_COMMANDS[direction], side='left', chassis_aligned=False,
                           wheel_output=0., stage='적재 구역 표식 확인 중')
            if direction in ('carry_raise', 'carry_return'):
                if self.carry_return is None:
                    raise GraspError('CARRY_UNAVAILABLE', '큐브 돌아보기 기능이 설정되지 않았습니다.')
                if direction == 'carry_return':
                    self.carry_return.require_clearance(self.single_view_front_provider())
                job.update(stage='큐브 파지와 팔 위치를 확인하는 중', side='right')
            if direction in ('warehouse', 'warehouse_teach'):
                if self.warehouse_bus_factory is None:
                    raise GraspError('WAREHOUSE_UNAVAILABLE', '창고 보기용 카메라 관절이 설정되지 않았습니다.')
                if direction == 'warehouse' and not self.reference_path.is_file():
                    raise GraspError('WAREHOUSE_REFERENCE_REQUIRED', '먼저 젯봇을 창고 중앙에 맞춰 놓고 중앙 기준을 저장하세요.')
                job.update(stage='오른쪽 창고로 카메라를 돌리는 중', target=None, chassis_aligned=False)
                if direction == 'warehouse_teach':
                    job.update(detected_frames=0, well_framed_frames=0, unstable_pairs=0, reference_written=False)
                    self._last_warehouse_teach = job
                else:
                    job.update(steps=0, wheel_output=0., alignment=None, wheel_pulses=[], alignment_samples=[])
            cancel = threading.Event()
            self._state = self._requests[request_id] = job
            self._cancel = cancel
            self._thread = threading.Thread(target=self._run, args=(job, cancel),
                                            name='camera-look-around')
            try:
                self._thread.start()
            except RuntimeError as exc:
                job.update(phase='fault', busy=False, error=str(exc))
                self._thread = None
                raise
            return self._report(job)

    def stop(self, payload=None):
        request_id = self._request_id(payload) if payload and 'request_id' in payload else None
        with self._lock:
            job = self._state
            if request_id is not None:
                job = self._requests.get(request_id)
                if job is None:
                    # An HTTP stop can overtake its start. Remember the ID
                    # so a delayed or retried start cannot move the camera.
                    job = dict(request_id=request_id, phase='stopped', busy=False, cycle=0,
                               side='center', observations=0, error=None)
                    self._requests[request_id] = job
            if job is self._state and job['busy']:
                self._cancel.set()
            return self._report(job)

    def shutdown(self):
        with self._lock:
            self._closed = True
            if self._state['busy']:
                self._cancel.set()
            thread = self._thread
        if thread is not None:
            thread.join()

    @staticmethod
    def _check_cancel(cancel):
        if cancel.is_set():
            raise InterruptedError('둘러보기를 정지했습니다.')

    def _frame(self, after=None):
        item = self.frame_provider()
        if not item or item.get('frame') is None:
            return None
        frame_id = item.get('frame_id')
        captured = item.get('captured_at')
        started = item.get('capture_started_at', captured if after is None else None)
        if not isinstance(frame_id, int) or isinstance(frame_id, bool):
            return None
        if any(not isinstance(t, (float, int)) or not math.isfinite(t) for t in (captured, started)):
            return None
        now = time.monotonic()
        if started > captured or not 0. <= now - captured <= 1.:
            return None
        if after is not None and started < after:
            return None
        return item

    def _next_frame(self, last_id, cancel, settled=None, deadline=None):
        now = time.monotonic()
        settled = now if settled is None else settled
        deadline = min(deadline, now + self.frame_timeout) if deadline is not None else now + self.frame_timeout
        while time.monotonic() < deadline:
            self._check_cancel(cancel)
            frame = self._frame(after=settled)
            if frame is not None and frame['frame_id'] > last_id:
                self._check_cancel(cancel)
                return frame
            cancel.wait(min(.05, max(0., deadline - time.monotonic())))
        self._check_cancel(cancel)
        raise GraspError('STALE_CAMERA', '관절이 멈춘 뒤 새 영상을 받지 못해 카메라 동작을 중단했습니다.')

    @staticmethod
    def _same_warehouse(first, second, require_well_framed=True):
        if first is None or second is None or first.get('kind') != second.get('kind'):
            return False
        if require_well_framed and not second['well_framed']:
            return False
        cx, cy = first['center']
        if math.hypot(cx - second['center'][0], cy - second['center'][1]) > .035:
            return False
        if first.get('kind') == 'far_edge':
            # Anchors are ordered left to right. Both visible side lines must
            # leave the same corners in the same directions in the next frame.
            for field, tolerance in (('anchors', .03), ('sides', .18)):
                a, b = first[field], second[field]
                if len(a) != 2 or len(b) != 2:
                    return False
                if any(math.hypot(x - u, y - v) > tolerance for (x, y), (u, v) in zip(a, b)):
                    return False
            return True
        # Full contours may start from any corner in either direction.
        if not .85 * first['area_fraction'] <= second['area_fraction'] <= 1.15 * first['area_fraction']:
            return False
        a, b = first['corners'], second['corners']
        if len(a) != 4 or len(b) != 4:
            return False
        return any(all(math.hypot(x - b[(start + step*i) % 4][0], y - b[(start + step*i) % 4][1]) <= .045
                       for i, (x, y) in enumerate(a))
                   for start in range(4) for step in (1, -1))

    def _confirm_far_edge(self, first, sample, deadline, require_well_framed, measure_sides=False):
        """Accept consecutive matching observations from this stationary pose only."""
        previous = first['target']
        def partial(target):
            return bool(measure_sides and target and
                        (target.get('inferred_corner') or target.get('reconstructed_from_fragments')))
        seen_partial=partial(previous)
        history=[previous]
        unstable_pairs = 0
        for index in range(2*FAR_EDGE_CONFIRM_FRAMES - 1):
            if time.monotonic() >= deadline or (index>=FAR_EDGE_CONFIRM_FRAMES-1 and not seen_partial):
                break
            current = sample()
            if time.monotonic() >= deadline:
                break
            target = current['target']
            seen_partial=seen_partial or partial(target)
            # Occlusion can leave a noisy fragment for one frame. Compare to
            # a short stationary window, without accepting a wider error or
            # reusing a frame from before the most recent movement.
            checks=history[-4:][::-1] if seen_partial else [previous]
            for earlier in checks:
                if not self._same_warehouse(earlier, target, require_well_framed):
                    continue
                if not measure_sides:
                    return current, unstable_pairs
                # Two stationary frames can pick slightly different pixels on
                # the same strip. Average only independently agreeing slopes.
                sides = []
                for (px, py), (cx, cy) in zip(earlier['sides'], target['sides']):
                    if min(py, cy) <= 0. or abs(px / py - cx / cy) > .065:
                        break
                    slope = (px / py + cx / cy) / 2.
                    norm = math.hypot(slope, 1.)
                    sides.append([slope / norm, 1. / norm])
                if len(sides) == 2:
                    return dict(current, target=dict(target, sides=sides)), unstable_pairs
            if previous is not None:
                unstable_pairs += 1
            previous = target  # A missed detection breaks the consecutive pair.
            history.append(target)
        return None, unstable_pairs

    def _teach_warehouse(self, job, cancel, motion, front_pan_deg, other_front_pan_deg, next_frame):
        from warehouse_alignment import FAR_EDGE_PAN_TOLERANCE_DEG, make_reference, supports_square_side_view
        from warehouse_edge import detect_warehouse_edge
        from warehouse_vision import detect_warehouse
        confirmed = None

        def at_right():
            return abs(angle(motion.read(1)) - (front_pan_deg + 90.)) <= FAR_EDGE_PAN_TOLERANCE_DEG

        def detect(stage, kind=None, settled=None, deadline=None):
            with self._lock:
                job.update(side='right', stage=stage)
            image = next_frame(settled, deadline)
            target = None if kind == 'far_edge' else detect_warehouse(image['frame'])
            if target is not None and (not supports_square_side_view(target) or not at_right()):
                target = None
            if kind != 'square' and (target is None or not target['well_framed']):
                edge = detect_warehouse_edge(image['frame'])
                if edge is not None and edge['well_framed'] and at_right():
                    target = edge
            self._check_cancel(cancel)
            with self._lock:
                job['observations'] += 1
                if target is not None:
                    job['detected_frames'] += 1
                    if target['well_framed']:
                        job['well_framed_frames'] += 1
            return target

        def inspect():
            nonlocal confirmed
            confirmed = None
            settled = time.monotonic()
            deadline = settled + FAR_EDGE_CONFIRM_SECONDS
            target = detect('오른쪽 창고의 검은 테두리와 먼 쪽 양 모서리를 찾는 중')
            if target is not None and target.get('kind') == 'far_edge':
                def sample_edge():
                    edge = detect('같은 각도에서 창고 먼 쪽 양 모서리와 옆선을 다시 확인하는 중',
                                  'far_edge', settled, deadline)
                    return {'target': edge}
                pair, unstable = self._confirm_far_edge({'target': target}, sample_edge, deadline, True)
                with self._lock:
                    job['unstable_pairs'] += unstable
                if pair is not None:
                    confirmed = pair['target']
                return confirmed
            if target is not None and target['well_framed']:
                second = detect('새 영상으로 창고 테두리 네 모서리를 다시 확인하는 중', 'square')
                if not self._same_warehouse(target, second):
                    with self._lock:
                        job.update(unstable_pairs=job['unstable_pairs'] + 1, stage='다른 각도에서 창고를 다시 찾는 중')
                    return None
                confirmed = second
                return second
            with self._lock:
                job['stage'] = '창고가 화면에 들어오도록 카메라를 조정하는 중'
            return target

        result = motion.watch_warehouse(front_pan_deg, inspect, other_front_pan_deg=other_front_pan_deg)
        self._check_cancel(cancel)
        if confirmed is None or result['target'] != confirmed:
            if job['unstable_pairs']:
                raise GraspError('WAREHOUSE_UNSTABLE', '두 영상에서 같은 창고 테두리를 확인하지 못했습니다. '
                                 '차체와 표식을 고정하고 다시 저장하세요.')
            raise GraspError('WAREHOUSE_NOT_FOUND', '오른쪽 창고의 테두리 전체 또는 먼 쪽 양 모서리와 옆선이 보이게 맞춰 주세요.')
        reference = make_reference(confirmed, result['angles'], right_pan_deg=front_pan_deg + 90.)
        tmp = self.reference_path.with_suffix('.tmp')
        try:
            tmp.write_text(json.dumps(reference, allow_nan=False))
            with self._lock:
                self._check_cancel(cancel)
                os.replace(str(tmp), str(self.reference_path))
                kind = confirmed.get('kind', 'square')
                stage = '창고 먼 쪽 양 모서리로 중앙 기준 저장 완료' if kind == 'far_edge' else '창고 전체 테두리로 중앙 기준 저장 완료'
                job.update(stage=stage, feature_kind=kind, reference_written=True, target=confirmed,
                           angles=result['angles'], positions=result['positions'])
        except OSError as exc:
            raise GraspError('WAREHOUSE_REFERENCE_WRITE', '젯봇에 기준을 저장하지 못했습니다. '
                             '관제 앱 폴더의 쓰기 권한과 남은 저장 공간을 확인하세요. ({})'.format(exc)) from exc
        finally:
            try:
                tmp.unlink()
            except OSError:
                # Preserve the outcome of the atomic replacement or its original failure.
                pass

    def _align_warehouse(self, job, cancel, motion, front, other_front, next_frame):
        from warehouse_drive import align_chassis
        reference = json.loads(self.reference_path.read_text())
        far_edge = reference.get('version') == 2 and reference.get('kind') == 'far_edge'
        if far_edge:
            from warehouse_edge import detect_warehouse_edge
            def detect(frame):
                return detect_warehouse_edge(frame,reference=reference)
        elif reference.get('version') == 1 and reference.get('kind', 'square') == 'square':
            from warehouse_vision import detect_warehouse as detect
        else:
            raise GraspError('WAREHOUSE_REFERENCE_INVALID', '저장된 창고 표식을 읽을 수 없습니다. 중앙 기준을 다시 저장하세요.')

        def stage(message):
            with self._lock:
                job.update(side='right', stage=message)

        def progress(update):
            with self._lock:
                job.update(update)

        def align(read_angles):
            def sample(settled=None, deadline=None):
                read_angles()
                frame = next_frame(settled, deadline)
                target = detect(frame['frame'])
                angles = read_angles()
                with self._lock:
                    job.update(target=target, angles=angles, observations=job['observations'] + 1)
                return dict(target=target, angles=angles, frame_id=frame['frame_id'])
            def observe():
                if not far_edge:
                    return sample()
                settled = time.monotonic()
                deadline = settled + FAR_EDGE_CONFIRM_SECONDS
                first = sample(settled, deadline)
                stage('새 영상에서 창고 테이프와 보이는 모서리를 다시 확인하는 중')
                pair, unstable = self._confirm_far_edge(first, lambda: sample(settled, deadline), deadline,
                                                        require_well_framed=False, measure_sides=True)
                if pair is not None:
                    with self._lock:
                        job['target'] = pair['target']
                    return pair
                if unstable:
                    raise GraspError('WAREHOUSE_UNSTABLE', '연속된 새 영상에서 같은 창고 모서리와 옆선을 확인하지 못했습니다.')
                raise GraspError('WAREHOUSE_MARKER_LOST', '창고 기준을 확인할 만큼의 테이프와 모서리를 찾지 못했습니다.')

            opts = {} if self.warehouse_robot_factory is None else {'robot_factory': self.warehouse_robot_factory}
            return align_chassis(reference, observe, cancel, stage, on_progress=progress, **opts)

        result = motion.at_warehouse_reference(front, reference['angles'], align, other_front_pan_deg=other_front)
        self._check_cancel(cancel)
        if not result['alignment']['aligned']:
            raise GraspError('WAREHOUSE_ALIGNMENT', '차체 중앙 정렬을 확인하지 못했습니다.')
        with self._lock:
            job.update(stage='창고 중앙 정렬 완료', target=result['target'], chassis_aligned=True,
                       steps=result['steps'], alignment=result['alignment'])

    def _run(self, job, cancel):
        phase, error, error_code = 'done', None, None
        direction = job['direction']
        views = self.VIEWS if direction is None else ((1, direction),)
        try:
            self._check_cancel(cancel)
            self.activity_guard()
            with self.ownership_factory():
                self._check_cancel(cancel)
                self.activity_guard()
                initial = self._frame()
                if initial is None:
                    raise GraspError('STALE_CAMERA', '카메라에 새 영상이 들어온 뒤 다시 시도하세요.')

                last_id = initial['frame_id']
                def next_frame(settled=None, deadline=None):
                    nonlocal last_id
                    frame = self._next_frame(last_id, cancel, settled, deadline)
                    last_id = frame['frame_id']
                    return frame

                def observe(cycle, side):
                    self._check_cancel(cancel)
                    count = job['observations']
                    if count >= len(views) or views[count] != (cycle, side):
                        raise RuntimeError('카메라 관찰 순서가 일치하지 않습니다.')
                    with self._lock:
                        job.update(cycle=cycle, side=side)
                    next_frame()
                    with self._lock:
                        job['observations'] = count + 1

                self._check_cancel(cancel)
                if direction in STACK_COMMANDS:
                    def stack_progress(update):
                        with self._lock:
                            job.update(update)
                    result = self.stacking_alignment.run(STACK_COMMANDS[direction],next_frame,
                                                         cancel,stack_progress)
                    self._check_cancel(cancel)
                    with self._lock:
                        job.update(result)
                    return
                if direction in ('carry_raise', 'carry_return'):
                    def carry_stage(message):
                        with self._lock:
                            job['stage'] = message
                    result = self.carry_return.run(direction, self.single_view_front_provider(),
                                                   self._frame, next_frame, cancel, carry_stage)
                    self._check_cancel(cancel)
                    with self._lock:
                        job.update(result)
                    return
                selected_front, other_front = self.front_provider, self.single_view_front_provider
                tilt_job = direction in ('tilt_up', 'tilt_down')
                combined_center = direction == 'center' and self.center_tilt_provider is not None
                if tilt_job:
                    motion = self.motion_factory(bus_factory=self.warehouse_bus_factory or self.bus_factory,
                                                 cancel=cancel, emit=lambda _: None)
                    result = motion.tilt_direction(direction)
                    observe(1, direction)
                    with self._lock:
                        job.update(result)
                    return
                if direction is not None:
                    selected_front, other_front = other_front, selected_front
                front_pan_deg = selected_front()
                try:
                    other_front_pan_deg = other_front()
                except (GraspError, ValueError, OSError):
                    other_front_pan_deg = None
                if combined_center and self.center_alignment is not None:
                    def center_stage(message):
                        with self._lock:
                            job['stage'] = message
                    result = self.center_alignment.run(front_pan_deg, self.center_tilt_provider(),
                                                       other_front_pan_deg, self._frame,
                                                       cancel, center_stage)
                    observe(1, 'center')
                    self._check_cancel(cancel)
                    with self._lock:
                        job.update(result)
                    return
                warehouse_job = direction in ('warehouse', 'warehouse_teach')
                bus = self.bus_factory
                if warehouse_job or combined_center or direction == 'loading_view':
                    bus = self.warehouse_bus_factory or bus
                motion = self.motion_factory(bus_factory=bus, cancel=cancel, emit=lambda _: None)
                if direction == 'loading_view':
                    result = motion.loading_view(front_pan_deg, other_front_pan_deg=other_front_pan_deg)
                    observe(1, direction)
                    with self._lock:
                        job.update(result)
                    return
                if direction == 'warehouse':
                    self._align_warehouse(job, cancel, motion, front_pan_deg, other_front_pan_deg, next_frame)
                    return
                if direction == 'warehouse_teach':
                    self._teach_warehouse(job, cancel, motion, front_pan_deg, other_front_pan_deg, next_frame)
                    return
                if direction is None:
                    motion.look_around(observe, front_pan_deg, other_front_pan_deg=other_front_pan_deg)
                else:
                    options = {'other_front_pan_deg': other_front_pan_deg}
                    if combined_center:
                        options['center_tilt_deg'] = self.center_tilt_provider()
                    result = motion.look_direction(direction, front_pan_deg, **options)
                    observe(1, direction)
                    if combined_center:
                        with self._lock:
                            job.update(result)
                self._check_cancel(cancel)
                if job['observations'] != len(views):
                    raise RuntimeError('요청한 방향의 영상을 모두 확인하지 못했습니다.')
        except InterruptedError as exc:
            phase, error = ('stopped', None) if cancel.is_set() else ('fault', str(exc))
        except Exception as exc:
            phase, error = 'fault', str(exc)
            error_code = getattr(exc, 'code', None)
        finally:
            with self._lock:
                if phase == 'done':
                    if direction not in ('carry_raise', 'carry_return') and direction not in STACK_COMMANDS:
                        job['side'] = ('right' if direction in ('warehouse', 'warehouse_teach')
                                       else 'left' if direction == 'loading_view' else (direction or 'center'))
                    if cancel.is_set() and not job.get('reference_written'):
                        phase = 'stopped'
                job.update(busy=False, phase=phase, error=error, error_code=error_code)
