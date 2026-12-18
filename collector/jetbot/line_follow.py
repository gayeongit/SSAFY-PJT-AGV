"""User-started line following with a short renewable controller lease."""
import math
import secrets
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def load_robot():
    # The host runs the camera outside the JetBot Jupyter image. Its wheel-only
    # runtime contains the board's own Robot and Motor plus their dependencies.
    runtime = Path(__file__).with_name('wheel_runtime.zip').resolve()
    if runtime.is_file():
        if str(runtime) not in sys.path:
            sys.path.append(str(runtime))
        from jetbot_wheels import Robot
    else:
        from jetbot import Robot
    return Robot()


def _within(value, minimum, maximum):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and minimum <= value <= maximum)


def _line_geometry(line):
    error = line.get('error')
    lateral = line.get('lateral_error')
    heading = line.get('heading', 0.0)
    curvature = line.get('curvature', 0.0)
    if not (_within(error, -1.0, 1.0) and _within(heading, -1.0, 1.0)
            and _within(curvature, 0.0, 1.0)):
        raise ObservationError('line_invalid', '선의 위치가 올바르지 않아 정지했습니다.')
    return (lateral if _within(lateral, -1.0, 1.0) else error, heading, curvature)


def _line_trace(line):
    if not isinstance(line, dict) or line.get('found') is not True:
        raise ObservationError('fork_invalid', '두 갈래의 경로를 확인할 수 없습니다.')
    geometry = _line_geometry(line)
    roi, points = line.get('roi'), line.get('points')
    if not isinstance(roi, dict) or not isinstance(points, list):
        raise ObservationError('fork_invalid', '갈래의 위치가 올바르지 않습니다.')
    width, height, top = roi.get('width'), roi.get('height'), roi.get('y')
    if not (_within(width, 80, 10000) and _within(height, 1, 10000)
            and _within(top, 0, 10000)):
        raise ObservationError('fork_invalid', '갈래의 영상 영역이 올바르지 않습니다.')
    columns = {}
    for point in points:
        if not (isinstance(point, dict) and _within(point.get('x'), 2, width - 3)
                and _within(point.get('y'), top, top + height - 1)):
            raise ObservationError('fork_invalid', '갈래의 위치가 올바르지 않습니다.')
        columns[point['y']] = point['x']
    if len(columns) != len(points) or len(columns) < 5:
        raise ObservationError('fork_invalid', '갈래의 위치가 올바르지 않습니다.')
    return geometry, columns, width


def _trace_is_continuous(old, new):
    old_geometry, old_columns, width = old
    new_geometry, new_columns, new_width = new
    rows = old_columns.keys() & new_columns.keys()
    return (width == new_width and len(rows) >= 5
            and abs(old_geometry[0] - new_geometry[0]) <= 0.20
            and abs(old_geometry[1] - new_geometry[1]) <= 0.35
            and max(abs(old_columns[y] - new_columns[y]) for y in rows) <= width * 0.12)


def _same_curve_approach(old, new):
    if old is None:
        return False
    old_geometry, old_columns, width = old
    new_geometry, new_columns, new_width = new
    if (width is None or width != new_width
            or abs(new_geometry[0]) > 0.48
            or abs(old_geometry[0] - new_geometry[0]) > 0.15
            or max(abs(old_geometry[1]), abs(new_geometry[1]), old_geometry[2], new_geometry[2]) < 0.45):
        return False
    # The far end of a bend can move out of view as the chassis slows.
    # Verify that the lower approach and its direction still agree.
    rows = sorted(old_columns.keys() & new_columns.keys(), reverse=True)[:4]
    if len(rows) != 4 or rows[0] != min(max(old_columns), max(new_columns)):
        return False
    offsets = [new_columns[row] - old_columns[row] for row in rows]
    return max(map(abs, offsets)) <= width * 0.06 and abs(offsets[-1] - offsets[0]) <= width * 0.04


def _arm_distances(chosen, other, current):
    _, chosen_columns, width = chosen
    other_columns, columns = other[1], current[1]
    rows = [y for y in chosen_columns.keys() & other_columns.keys() & columns.keys()
            if abs(chosen_columns[y] - other_columns[y]) >= width * 0.025]
    if not rows:
        return None
    return (sum(abs(columns[y] - chosen_columns[y]) for y in rows),
            sum(abs(columns[y] - other_columns[y]) for y in rows))


def _fork_tracks(choices):
    left, right = _line_trace(choices['left']), _line_trace(choices['right'])
    left_columns, right_columns, width = left[1], right[1], left[2]
    rows = left_columns.keys() & right_columns.keys()
    differences = [right_columns[y] - left_columns[y] for y in rows]
    if (width != right[2] or len(rows) < 5 or min(differences) < 0
            or max(differences) < width * 0.025):
        raise ObservationError('fork_invalid', '서로 구분되는 두 갈래를 확인할 수 없습니다.')
    return left, right


def _verified_turn_hint(line, trace):
    hint = line.get('turn_hint')
    if type(hint) is not int or hint not in (-1, 1):
        return None
    (lateral, heading, _), columns, _ = trace
    roi = line['roi']
    if (abs(lateral) <= 0.24 and heading * hint >= -0.06
            and max(columns) >= roi['y'] + roi['height'] * 0.80):
        return hint
    return None


def _corner_is_near(line, trace, hint):
    (_, heading, _), columns, _ = trace
    roi = line['roi']
    return (heading * hint >= 0.43
            or _within(line.get('turn_row'), roi['y'] + roi['height'] * 0.30, max(columns)))


def _centered_supported_track(line, trace):
    if _verified_turn_hint(line, trace) is not None:
        return True
    lateral, heading, _ = trace[0]
    return abs(lateral) <= 0.35 and abs(heading) <= 0.67 and _has_forward_sample_span(line, trace[1])


def _has_forward_sample_span(line, columns):
    roi = line['roi']
    return (len(columns) >= 7
            and max(columns) >= roi['y'] + roi['height'] * 0.80
            and min(columns) <= roi['y'] + roi['height'] * 0.38)


def _same_parked_track(old, new, minimum_rows):
    old_geometry, old_columns, width = old
    new_geometry, new_columns, new_width = new
    rows = old_columns.keys() & new_columns.keys()
    return (width == new_width and len(rows) >= minimum_rows
            and abs(old_geometry[1] - new_geometry[1]) <= 0.15
            and max(abs(old_columns[row] - new_columns[row]) for row in rows) <= width * 0.04)


def _turn_has_progress(anchor, current, side):
    old_geometry, old_columns, width = anchor
    geometry, columns, new_width = current
    rows = sorted(old_columns.keys() & columns.keys(), reverse=True)[:3]
    if width != new_width or len(rows) != 3:
        return False
    shift = sum(-side * (columns[row] - old_columns[row]) for row in rows) / len(rows)
    return shift >= width * 0.02 or abs(old_geometry[1]) - abs(geometry[1]) >= 0.10


def _recovery_trace(line, geometry):
    if 'roi' in line or line.get('points'):
        return _line_trace(line)
    # Older line providers supplied steering geometry without image points.
    return geometry, {}, None


def _same_recovery_route(old, new, shared_stem=None):
    old_geometry, old_columns, width = old
    new_geometry, new_columns, new_width = new
    if width is None and new_width is None:
        return (abs(old_geometry[0] - new_geometry[0]) <= 0.20
                and abs(old_geometry[1] - new_geometry[1]) <= 0.35)
    if shared_stem is None:
        return _trace_is_continuous(old, new)
    # At a newly visible fork the outgoing heading can differ from the
    # previous line, so verify against the shared incoming stem instead.
    rows = old_columns.keys() & new_columns.keys() & shared_stem
    return (width == new_width and len(rows) >= 4
            and abs(old_geometry[0] - new_geometry[0]) <= 0.20
            and max(abs(old_columns[y] - new_columns[y]) for y in rows) <= width * 0.12)


class ObservationError(RuntimeError):
    def __init__(self, cause, message):
        super().__init__(message)
        self.cause = cause


@contextmanager
def joystick_ownership():
    """Share the existing JETANK joystick's nonblocking motor ownership lock."""
    import fcntl
    try:
        lockfile = open('/workspace/JETANK/joystick_drive.lock', 'a')
    except OSError as exc:
        raise RuntimeError('이동 제어 잠금 파일을 열 수 없습니다: ' + str(exc))
    try:
        try:
            fcntl.flock(lockfile.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('조이스틱 등 다른 이동 제어를 먼저 종료하세요: ' + str(exc))
        yield
    finally:
        lockfile.close()


class LineFollower:
    FRAME_TIMEOUT = 0.75
    CAMERA_TIMEOUT = 10.0
    HEARTBEAT_TIMEOUT = 5.0
    CONTROL_RECONNECT_TIMEOUT = 25.0
    RUN_TIMEOUT = 30.0
    FORK_TIMEOUT = 6.0
    LINE_REACQUIRE_TIMEOUT = 2.0
    LINE_REACQUIRE_FRAMES = 3
    PARKED_ROUTE_DELAY = 1.0
    PARKED_ROUTE_FRAMES = 4
    MAX_SPEED = 0.22
    PIVOT_OUTPUT = 0.18
    PIVOT_SECONDS = 0.15
    PIVOT_STEPS_WITHOUT_PROGRESS = 4
    STRAIGHT_MIN_SECONDS = 0.3
    STRAIGHT_MAX_SECONDS = 3.0
    STRAIGHT_ARM_TIMEOUT = 2.0
    STRAIGHT_SPEED = 0.16
    STRAIGHT_MAX_TURN = 0.03
    STRAIGHT_NEAR_LIMIT = 0.24
    STRAIGHT_FAR_LIMIT = 0.22
    JOG_SECONDS = 0.25
    JOG_SPEED = 0.22
    REQUEST_LIMIT = 2048

    def __init__(self, snapshot, robot_factory=None, clock=None,
                 start_thread=True, ownership_factory=None, jog_guard=None):
        self._snapshot = snapshot
        self._factory = robot_factory or load_robot
        self._clock = clock or time.monotonic
        self._ownership_factory = (ownership_factory if ownership_factory is not None
                                   else joystick_ownership if robot_factory is None
                                   else None)
        self._ownership = None
        self._jog_guard = jog_guard
        self._jog_until = None
        self._robot = None
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._capture_priority = threading.Event()
        self._requests = set()
        self._stop_generation = 0
        self._request_id = None
        self._session = None
        self._resume_challenge = None
        self._resume_confirmation = None
        self._confirmation_started = 0.0
        self._heartbeat = 0.0
        self._started = 0.0
        self._run_timeout = self.RUN_TIMEOUT
        self._direction = 'follow'
        self._straight_start_frame = None
        self._straight_arm_deadline = None
        self._straight_command_at = None
        self._fork_side = None
        self._fork_trace = None
        self._last_command = (None, None)
        self._frame_id = None
        self._frame_time = 0.0
        self._observed_line = None
        self._camera_wait_since = None
        self._last_good_track = None
        self._last_good_partial = False
        self._line_wait_since = None
        self._recovery_fork_side = None
        self._recovery_frame_id = None
        self._recovery_sample = None
        self._recovery_count = 0
        self._parked_candidate = None
        self._pivot_step = None
        self._pivot_frame_id = None
        self._pivot_window = None
        self._latched_error = None
        self._state = dict(running=False, armed=False, reason='이동 대기 중',
                           error=None, left_speed=0.0, right_speed=0.0,
                           stop_confirmed=True, waiting_for_camera=False,
                           waiting_for_line=False, waiting_for_control=False,
                           line=None, line_frame_id=None, last_stop=None)
        self._thread = None
        if start_thread:
            self._thread = threading.Thread(target=self._watch, daemon=True)
            self._thread.start()

    @staticmethod
    def _request(value):
        if not isinstance(value, str) or not 1 <= len(value) <= 100:
            raise ValueError('100자 이내의 request_id가 필요합니다.')
        return value

    def _status(self, session=False):
        result = dict(self._state)
        continuous = result['running'] and self._run_timeout is None
        if result['line'] is not None:
            result['line'] = dict(result['line'])
        if result['last_stop'] is not None:
            result['last_stop'] = dict(result['last_stop'])
        result.update(heartbeat_timeout_s=self.HEARTBEAT_TIMEOUT,
                      stop_generation=self._stop_generation,
                      control_reconnect_timeout_s=self.CONTROL_RECONNECT_TIMEOUT if continuous else None,
                      frame_timeout_s=self.FRAME_TIMEOUT,
                      camera_timeout_s=self.CAMERA_TIMEOUT,
                      continuous=continuous,
                      direction=self._direction if result['running'] else None,
                      line_reacquire_timeout_s=None if continuous else self.LINE_REACQUIRE_TIMEOUT,
                      run_timeout_s=self._run_timeout if result['running'] else self.RUN_TIMEOUT,
                      fork_side=self._fork_side if result['running'] else None)
        if session and self._session is not None:
            result['session_id'] = self._session
        return result

    def get_status(self):
        with self._lock:
            return self._status()

    @property
    def prioritizes_frames(self):
        # Camera capture must keep progressing while hardware initializes with
        # the controller lock held. This flag is for frame scheduling only.
        return self._capture_priority.is_set()

    def _clear_fork(self):
        self._fork_side = None
        self._fork_trace = None

    def _remember_track(self, geometry):
        line = self._observed_line
        self._last_good_track = _recovery_trace(line, geometry)
        self._last_good_partial = bool(line.get('partial_track'))

    def _track_matches(self, reference, track):
        return (_trace_is_continuous(reference, track)
                or self._run_timeout is None and self._line_wait_since is not None
                and self._fork_side is None and self._recovery_fork_side is None
                and _same_curve_approach(reference, track))

    def _select_partial_track(self, line):
        candidates = line.get('track_candidates') if isinstance(line, dict) else None
        if not isinstance(candidates, list):
            return None
        reference = self._last_good_track
        ranked = []
        for candidate in candidates:
            try:
                trace = _line_trace(candidate)
            except ObservationError:
                continue
            columns, width = trace[1:]
            roi = candidate['roi']
            if max(columns) < roi['y'] + roi['height'] * 0.80:
                continue
            if reference is None:
                score = abs(trace[0][0])
                if score > 0.35:
                    continue
            else:
                if not self._track_matches(reference, trace):
                    continue
                if self._fork_trace is not None:
                    distances = _arm_distances(*self._fork_trace, trace)
                    if distances is not None and distances[0] >= distances[1]:
                        continue
                rows = reference[1].keys() & columns.keys()
                score = sum(abs(reference[1][y] - columns[y]) for y in rows) / (width * len(rows))
            ranked.append((score, candidate))
        ranked.sort(key=lambda item: item[0])
        margin = 0.10 if reference is None else 0.025
        if not ranked or len(ranked) > 1 and ranked[1][0] - ranked[0][0] < margin:
            return None
        return dict(ranked[0][1], partial_track=True)

    def _select_line(self, line, require_fork):
        if isinstance(line, dict) and line.get('found') and not require_fork:
            if self._last_good_partial and not self._track_matches(self._last_good_track, _line_trace(line)):
                raise ObservationError('line_lost', '이어지는 검은 선을 다시 찾는 중입니다.')
            if self._fork_side is not None:
                selected, other = self._fork_trace
                current = _line_trace(line)
                # A single visible line must match the outgoing arm. Rows where
                # the two arms shared a stem cannot establish that match.
                distances = _arm_distances(selected, other, current)
                reference = self._last_good_track if self._last_good_partial else selected
                if (not _trace_is_continuous(reference, current)
                        or distances is None and not self._last_good_partial
                        or distances is not None and distances[0] >= distances[1]):
                    raise ObservationError('fork_changed', '선택한 갈래를 확인할 수 없어 정지했습니다.')
                if distances is None:
                    # Locally continuous, but the single visible strip does
                    # not yet distinguish the selected arm from the stem.
                    return dict(line, partial_track=True)
                self._clear_fork()
            return line
        recommendation = line.get('fork_recommendation') if isinstance(line, dict) else None
        side = self._fork_side or self._recovery_fork_side
        if side is None and recommendation in ('left', 'right'):
            side = recommendation
        choices = line.get('fork_choices') if isinstance(line, dict) and line.get('found') is False else None
        if (choices is None and self._state['running'] and self._fork_side is not None
                and self._fork_trace is not None and isinstance(line, dict) and line.get('found') is False):
            # After the shared stem leaves the camera, only a committed fork
            # may use the two tracks, subject to the same continuity checks.
            choices = line.get('fork_continuations')
        if not isinstance(choices, dict) or choices.keys() != {'left', 'right'}:
            if choices is None and not require_fork:
                partial = self._select_partial_track(line)
                if partial is not None:
                    return partial
            if side is None:
                raise ObservationError('line_lost', '선을 찾지 못해 정지했습니다.')
            raise ObservationError('fork_lost', '선택할 수 있는 갈림길을 확인하지 못했습니다.')
        left, right = _fork_tracks(choices)
        if side is None:
            side = secrets.choice(('left', 'right'))
            # A trial observation must not commit the fork before reacquisition,
            # but consecutive observations must evaluate the same chosen arm.
            if self._line_wait_since is not None:
                self._recovery_fork_side = side
        paths = (left, right) if side == 'left' else (right, left)
        if self._fork_trace is not None:
            selected, other = self._fork_trace
            reference = self._last_good_track if self._last_good_partial else selected
            distances = _arm_distances(selected, other, paths[0])
            if (not _trace_is_continuous(reference, paths[0])
                    or distances is not None and distances[0] >= distances[1]):
                raise ObservationError('fork_changed', '선택한 갈림길의 위치가 달라져 정지했습니다.')
        self._fork_side = side
        self._fork_trace = paths
        return choices[side]

    def _sample(self, now, initial=False):
        frame = self._snapshot()
        line = frame.get('line')
        self._observed_line = dict(line) if isinstance(line, dict) else None
        age = frame.get('age_ms')
        if (not frame.get('camera', {}).get('ok') or isinstance(age, bool)
                or not isinstance(age, (int, float)) or not math.isfinite(age)
                or age < 0 or age > self.FRAME_TIMEOUT * 1000):
            raise ObservationError('camera_stale', '새 카메라 영상이 없어 정지했습니다.')
        frame_id = frame.get('frame_id')
        if (isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0
                or (self._frame_id is not None and frame_id < self._frame_id)):
            raise ObservationError('camera_invalid', '카메라 프레임 번호가 없어 정지했습니다.')
        if self._camera_wait_since is not None and frame_id == self._frame_id:
            raise ObservationError('camera_stale', '카메라 영상이 멈춰 정지했습니다.')
        if initial or frame_id != self._frame_id:
            self._frame_id = frame_id
            self._frame_time = now - age / 1000.0
        if now - self._frame_time > self.FRAME_TIMEOUT:
            raise ObservationError('camera_stale', '카메라 영상이 멈춰 정지했습니다.')
        self._camera_wait_since = None
        self._state['waiting_for_camera'] = False
        if line is not None and (not isinstance(line, dict) or not isinstance(line.get('found'), bool)):
            raise ObservationError('line_invalid', '선 감지 정보가 올바르지 않아 정지했습니다.')
        return line

    def _observe_line(self, line, require_fork=False):
        chosen = (self._select_line(line, require_fork) if self._direction == 'follow'
                  else self._straight_line(line))
        geometry = _line_geometry(chosen)
        self._observed_line = dict(chosen)
        return geometry

    def _straight_line(self, line):
        reason = '직선 주행 시험에 필요한 중앙의 검은 직선을 확인할 수 없습니다.'
        try:
            trace = _line_trace(line)
        except ObservationError as exc:
            raise ObservationError('straight_line_invalid', reason) from exc
        _, heading, curvature = trace[0]
        if (not _within(line.get('lateral_error'), -self.STRAIGHT_NEAR_LIMIT, self.STRAIGHT_NEAR_LIMIT)
                or 'heading' not in line or 'curvature' not in line
                or abs(heading) > 0.20 or curvature > 0.20 or 'turn_hint' in line
                or any(line.get(field) for field in ('fork_choices', 'fork_continuations',
                                                      'track_candidates', 'partial_track'))
                or not self._straight_has_centered_span(line, trace)):
            raise ObservationError('straight_line_invalid', reason)
        if self._last_good_track is not None and not _trace_is_continuous(self._last_good_track, trace):
            raise ObservationError('straight_line_changed', '직선의 위치가 갑자기 바뀌어 시험을 종료했습니다.')
        return line

    def _straight_has_centered_span(self, line, trace):
        _, columns, width = trace
        if not _has_forward_sample_span(line, columns):
            return False
        roi = line['roi']
        far_edge = roi['y'] + roi['height'] * 0.38
        near_edge = roi['y'] + roi['height'] * 0.60
        far = [x for y, x in columns.items() if y <= far_edge]
        near = [x for y, x in columns.items() if y >= near_edge]
        center = (width - 1) / 2.0
        return (len(far) >= 3 and len(near) >= 3
                and max(abs(x - center) for x in far) <= width / 2.0 * self.STRAIGHT_FAR_LIMIT
                and max(abs(x - center) for x in near) <= width / 2.0 * self.STRAIGHT_NEAR_LIMIT)

    def _release(self):
        if self._ownership is not None:
            self._ownership.__exit__(None, None, None)
            self._ownership = None

    def _halt(self, reason, error=None, cause='internal', preserve_reason=False):
        was_running = self._state['running']
        # An HTTP cleanup stop can arrive after the onboard watchdog stopped.
        # Retain that first cause, while still retrying a failed motor stop.
        if not preserve_reason:
            line = self._observed_line
            stopped_at = self._clock()
            command_elapsed = (round(stopped_at - self._straight_command_at, 3)
                               if was_running and self._straight_command_at is not None else None)
            self._state.update(reason=reason, error=error,
                               last_stop=dict(cause=cause, reason=reason,
                                              at_monotonic_s=round(stopped_at, 3),
                                              request_id=self._request_id if was_running else None,
                                              direction=self._direction if was_running else None,
                                              frame_id=self._frame_id,
                                              line_found=line.get('found') if line else None,
                                              left_command=self._last_command[0],
                                              right_command=self._last_command[1],
                                              run_limit_s=self._run_timeout if was_running else None,
                                              elapsed_s=round(stopped_at - self._started, 3) if was_running else None,
                                              command_elapsed_s=command_elapsed))
        self._state.update(running=False, armed=False, waiting_for_camera=False, waiting_for_control=False,
                           line=None, line_frame_id=None)
        self._camera_wait_since = None
        self._last_good_track = None
        self._last_good_partial = False
        self._clear_line_wait()
        self._capture_priority.clear()
        self._session = None
        self._resume_challenge = None
        self._resume_confirmation = None
        self._request_id = None
        self._run_timeout = self.RUN_TIMEOUT
        self._jog_until = None
        self._direction = 'follow'
        self._straight_start_frame = None
        self._straight_arm_deadline = None
        self._straight_command_at = None
        self._clear_fork()
        self._last_command = (None, None)
        self._pivot_step = None
        self._pivot_frame_id = None
        self._pivot_window = None
        try:
            if self._robot is not None:
                self._robot.stop()
            self._state.update(left_speed=0.0, right_speed=0.0, stop_confirmed=True)
        except Exception as exc:
            self._latched_error = '모터 정지 명령 전달 실패: ' + str(exc)
            self._state.update(left_speed=None, right_speed=None,
                               stop_confirmed=False, error=self._latched_error,
                               reason='정지 상태를 확인할 수 없습니다. 로봇 전원을 확인하세요.')
        # Retain ownership if stopping is uncertain: another controller must not
        # silently take over hardware whose last command could still be active.
        if self._state['stop_confirmed']:
            try:
                self._release()
                self._robot = None
            except Exception as exc:
                self._latched_error = '이동 제어 잠금 해제 실패: ' + str(exc)
                self._state['error'] = self._latched_error
        if self._latched_error:
            self._state['error'] = self._latched_error

    def _prepare_robot(self, *, prioritize_frames=True):
        if self._ownership_factory is not None:
            ownership = self._ownership_factory()
            try:
                ownership.__enter__()
            except RuntimeError as exc:
                raise ObservationError('motor_busy', str(exc)) from exc
            self._ownership = ownership
        if prioritize_frames:
            self._capture_priority.set()
        try:
            self._robot = self._factory()
            self._robot.stop()
        except Exception as exc:
            self._latched_error = '모터 연결 또는 정지 준비 실패: ' + str(exc)
            self._halt('이동을 시작하지 못했습니다.', self._latched_error, cause='motor_error')
            raise RuntimeError(self._state['error'])

    def _pause_motors(self):
        if self._pivot_step is not None:
            self._pivot_step = None
            self._pivot_frame_id = self._frame_id
        if not self._state['stop_confirmed']:
            try:
                self._robot.stop()
            except Exception as exc:
                self._latched_error = '대기 중 모터 정지 실패: ' + str(exc)
                self._halt('모터 오류로 이동을 중단했습니다.', self._latched_error, cause='motor_error')
                return False
        self._state.update(left_speed=0.0, right_speed=0.0, stop_confirmed=True,
                           line=None, line_frame_id=None)
        return True

    def _hold_for_camera(self, now):
        if self._camera_wait_since is not None or not self._pause_motors():
            return
        self._camera_wait_since = self._frame_time if self._frame_id is not None else now
        self._reset_recovery_frames()
        self._parked_candidate = None
        self._state.update(waiting_for_camera=True, reason='바퀴를 멈추고 카메라 응답을 기다리는 중입니다.')

    def _hold_for_control(self):
        if self._state['waiting_for_control']:
            return True
        if not self._pause_motors():
            return False
        self._resume_challenge = secrets.token_urlsafe(24)
        self._resume_confirmation = None
        self._parked_candidate = None
        self._state.update(armed=False, waiting_for_control=True,
                           reason='바퀴를 멈추고 관제 연결을 기다리는 중입니다.')
        return True

    def _reset_recovery_frames(self):
        self._recovery_frame_id = self._frame_id
        self._recovery_sample = None
        self._recovery_count = 0

    def _clear_line_wait(self):
        self._line_wait_since = None
        self._recovery_fork_side = None
        self._reset_recovery_frames()
        self._parked_candidate = None
        self._state['waiting_for_line'] = False

    def _hold_for_line(self, now):
        if not self._pause_motors():
            return
        if self._line_wait_since is None:
            self._line_wait_since = now
        self._reset_recovery_frames()
        self._state.update(waiting_for_line=True, reason='바퀴를 멈추고 같은 주행 경로를 다시 찾는 중입니다.')

    def _confirm_line_recovery(self, track, previous_side):
        if self._frame_id == self._recovery_frame_id:
            return False
        self._recovery_frame_id = self._frame_id
        if self._last_good_track is None:
            return False
        shared_stem = None
        if previous_side is None and self._fork_side is not None:
            chosen, other = self._fork_trace
            shared_stem = {row for row in chosen[1].keys() & other[1].keys()
                           if chosen[1][row] == other[1][row]}
        same_route = _same_recovery_route(self._last_good_track, track, shared_stem)
        if (not same_route and self._run_timeout is None and previous_side is None
                and self._fork_side is None and self._recovery_fork_side is None):
            same_route = _same_curve_approach(self._last_good_track, track)
        if not same_route:
            self._reset_recovery_frames()
            return False
        if self._recovery_sample is not None:
            prior_side, prior_track = self._recovery_sample
            if prior_side != self._fork_side or not _same_recovery_route(prior_track, track):
                self._recovery_count = 0
        self._recovery_sample = self._fork_side, track
        self._recovery_count += 1
        return self._recovery_count >= self.LINE_REACQUIRE_FRAMES

    def _parked_route(self, line, now):
        if (self._run_timeout is not None or not self._state['stop_confirmed']
                or now - self._line_wait_since < self.PARKED_ROUTE_DELAY):
            return None
        if self._parked_candidate is not None and self._parked_candidate[0] == self._frame_id:
            return None
        candidate = self._verified_local_route(line)
        if candidate is None:
            self._parked_candidate = None
            return None
        chosen, side, trace, fork = candidate
        turn = _verified_turn_hint(chosen, trace)
        count = 1
        anchor = trace
        if self._parked_candidate is not None:
            _, prior_side, prior_turn, prior_anchor, prior_count = self._parked_candidate
            minimum_rows = 5 if turn is not None else 7
            if (side == prior_side and prior_turn == turn
                    and _same_parked_track(prior_anchor, trace, minimum_rows)):
                anchor, count = prior_anchor, prior_count + 1
        self._parked_candidate = self._frame_id, side, turn, anchor, count
        if count < self.PARKED_ROUTE_FRAMES:
            return None
        self._fork_side, self._fork_trace = side, fork
        self._pivot_window = None
        self._observed_line = dict(chosen)
        return trace[0]

    @staticmethod
    def _verified_local_route(line):
        if line is None:
            return None
        try:
            if line['found']:
                trace = _line_trace(line)
                if _centered_supported_track(line, trace):
                    return line, None, trace, None
                return None
            choices = line.get('fork_choices')
            if not isinstance(choices, dict) or choices.keys() != {'left', 'right'}:
                return None
            left, right = _fork_tracks(choices)
        except ObservationError:
            return None
        tracks = {'left': left, 'right': right}
        eligible = [side for side, trace in tracks.items() if _centered_supported_track(choices[side], trace)]
        if len(eligible) == 1:
            side = eligible[0]
        elif len(eligible) == 2 and line.get('fork_recommendation') in eligible:
            side = line['fork_recommendation']
        else:
            return None
        fork = (left, right) if side == 'left' else (right, left)
        return choices[side], side, fork[0], fork

    def _start(self, payload):
        request = self._request(payload.get('request_id'))
        if request in self._requests:
            # Completed and cancelled nonces are never reusable, including when
            # an earlier HTTP response was lost or stop overtook start.
            return self._status(session=request == self._request_id)
        if self._closed.is_set():
            raise RuntimeError('이동 서버가 종료되었습니다.')
        if self._latched_error:
            raise RuntimeError(self._latched_error + ' 서버 재시작 전에는 이동할 수 없습니다.')
        if len(self._requests) >= self.REQUEST_LIMIT:
            raise RuntimeError('이동 요청 한도에 도달했습니다. 서버를 재시작하세요.')
        fork_side = payload.get('fork_side')
        if 'fork_side' in payload and fork_side not in ('left', 'right'):
            raise ValueError('fork_side는 left 또는 right여야 합니다.')
        continuous = payload.get('continuous', False)
        if not isinstance(continuous, bool):
            raise ValueError('continuous는 true 또는 false여야 합니다.')
        direction = payload.get('direction', 'follow')
        if direction not in ('follow', 'straight_forward', 'straight_reverse'):
            raise ValueError('direction은 follow, straight_forward 또는 straight_reverse여야 합니다.')
        straight = direction != 'follow'
        if straight and (continuous or fork_side is not None or 'duration_s' not in payload):
            raise ValueError('직선 주행 시험에는 duration_s를 지정하고 연속 이동과 갈래 선택은 해제하세요.')
        if 'expected_stop_generation' in payload:
            generation = payload['expected_stop_generation']
            if not straight or type(generation) is not int or generation < 0:
                raise ValueError('expected_stop_generation은 직선 시험에서 0 이상의 정수여야 합니다.')
            if generation != self._stop_generation:
                raise RuntimeError('정지 요청이 들어와 직선 시험을 시작하지 않았습니다.')
        if continuous and ('duration_s' in payload or fork_side is not None):
            raise ValueError('연속 이동에는 duration_s 또는 fork_side를 지정할 수 없습니다.')
        time_limit = (self.STRAIGHT_MAX_SECONDS if straight else
                      self.FORK_TIMEOUT if fork_side is not None else self.RUN_TIMEOUT)
        minimum_time = self.STRAIGHT_MIN_SECONDS if straight else 0.5
        duration = payload.get('duration_s', time_limit)
        if not _within(duration, minimum_time, time_limit):
            raise ValueError('duration_s는 {:g}에서 {:g} 사이의 숫자여야 합니다.'.format(minimum_time, time_limit))
        self._requests.add(request)
        if self._state['running']:
            raise RuntimeError('이미 이동 중입니다. 먼저 멈추기를 누르세요.')
        self._frame_id = None
        self._last_good_track = None
        self._last_good_partial = False
        self._fork_side = fork_side
        self._direction = direction
        if straight:
            self._straight_arm_deadline = self._clock() + self.STRAIGHT_ARM_TIMEOUT
        waiting = False
        try:
            geometry = self._observe_line(self._sample(self._clock(), initial=True),
                                          require_fork=fork_side is not None)
            self._remember_track(geometry)
            self._prepare_robot()
            # Hardware initialization may have taken time. Revalidate before arming.
            geometry = self._observe_line(self._sample(self._clock()), require_fork=fork_side is not None)
            self._remember_track(geometry)
            if straight and self._clock() >= self._straight_arm_deadline:
                raise self._straight_arm_error()
        except ObservationError as exc:
            if straight or exc.cause != 'camera_stale' or self._fork_side is not None:
                self._clear_fork()
                if self._robot is not None:
                    self._halt(str(exc), cause=exc.cause)
                raise
            waiting = True
        except Exception as exc:
            self._clear_fork()
            if self._robot is not None and self._state['stop_confirmed']:
                self._halt(str(exc), cause='camera_error')
            raise
        now = self._clock()
        self._capture_priority.set()
        self._request_id = request
        self._session = secrets.token_urlsafe(24)
        self._run_timeout = None if continuous else float(duration)
        self._straight_start_frame = self._frame_id if straight else None
        self._started = self._heartbeat = now
        self._state.update(running=True, armed=True, reason='이동 연결 확인 중',
                           error=None, left_speed=0.0, right_speed=0.0,
                           stop_confirmed=True)
        if waiting:
            self._hold_for_camera(now)
        return self._status(session=True)

    def _start_jog(self, payload):
        if not set(payload) <= {'request_id', 'direction', 'expected_stop_generation'}:
            raise ValueError('수동 전후진에는 방향과 요청 ID만 지정할 수 있습니다.')
        request = self._request(payload.get('request_id'))
        direction = payload.get('direction')
        if direction not in ('forward', 'reverse'):
            raise ValueError('수동 전후진 방향은 forward 또는 reverse여야 합니다.')
        if request in self._requests:
            return self._status()
        generation = payload.get('expected_stop_generation', self._stop_generation)
        if type(generation) is not int or generation < 0:
            raise ValueError('expected_stop_generation은 0 이상의 정수여야 합니다.')
        if (generation != self._stop_generation or self._closed.is_set()
                or self._state['running'] or not self._state['stop_confirmed'] or self._latched_error):
            raise RuntimeError('차체 정지 상태를 다시 확인한 뒤 수동 전후진을 눌러 주세요.')
        if len(self._requests) >= self.REQUEST_LIMIT:
            raise RuntimeError('이동 요청 한도에 도달했습니다. 서버를 재시작하세요.')
        self._requests.add(request)
        self._prepare_robot(prioritize_frames=False)
        try:
            if self._jog_guard is not None:
                self._jog_guard()
        except Exception as exc:
            self._halt(str(exc), cause='jog_pose')
            raise
        self._request_id = request
        self._direction = 'jog_' + direction
        self._run_timeout = self.JOG_SECONDS
        self._frame_id, self._observed_line = None, None
        self._started = self._straight_command_at = self._clock()
        self._jog_until = self._started + self.JOG_SECONDS
        value = self.JOG_SPEED if direction == 'forward' else -self.JOG_SPEED
        self._last_command = (value, value)
        self._state.update(running=True, armed=False, reason='적재 수동 ' + ('전진 중' if value>0 else '후진 중'),
                           error=None, stop_confirmed=False, line=None, line_frame_id=None,
                           left_speed=value, right_speed=value)
        try:
            self._robot.set_motors(value, value)
        except Exception as exc:
            self._latched_error = '모터 제어 실패: ' + str(exc)
            self._halt('모터 오류로 이동을 중단했습니다.', self._latched_error, cause='motor_error')
            raise RuntimeError(self._state['error'])
        self._tick_locked(self._clock())
        return self._status()

    def submit(self, action, payload):
        if not isinstance(payload, dict):
            raise ValueError('JSON 객체가 필요합니다.')
        with self._lock:
            if action == 'start':
                return self._start(payload)
            if action == 'jog':
                return self._start_jog(payload)
            if action == 'stop':
                # A stop always takes effect, even when the cancellation nonce
                # is malformed. A full nonce store already rejects new starts.
                self._stop_generation += 1
                request = payload.get('request_id')
                if isinstance(request, str) and 1 <= len(request) <= 100:
                    if len(self._requests) < self.REQUEST_LIMIT:
                        self._requests.add(request)
                messages = {
                    'user': '사용자가 이동을 멈췄습니다.',
                    'page_hidden': '관제 화면을 벗어나 이동을 멈췄습니다.',
                    'connection_lost': '관제 응답을 받지 못해 이동을 멈췄습니다.',
                    'start_failed': '시작 응답을 확인하지 못해 이동을 취소했습니다.',
                    'repeat_cancelled': '반복 시험을 종료했습니다.',
                }
                cause = payload.get('cause')
                if not isinstance(cause, str) or cause not in messages:
                    cause = 'user'
                preserve = not self._state['running'] and self._state['last_stop'] is not None
                self._halt(messages[cause], cause=cause, preserve_reason=preserve)
                return self._status()
            if action == 'heartbeat':
                return self._acknowledge_control(payload)
            raise ValueError('지원하지 않는 이동 명령입니다.')

    def _acknowledge_control(self, payload):
        session = payload.get('session_id')
        if (not isinstance(session, str) or self._session is None
                or not secrets.compare_digest(session.encode('utf-8'), self._session.encode('ascii'))):
            raise RuntimeError('이동 세션이 만료되었습니다. 다시 시작하세요.')
        # A late request cannot revive an expired lease, even if the watchdog
        # has not yet run since the deadline.
        now = self._clock()
        if self._expired(now):
            raise RuntimeError(self._state['reason'])

        reconnect = payload.get('reconnect')
        if 'reconnect' in payload and (self._run_timeout is not None or reconnect not in ('probe', 'resume')):
            raise ValueError('연속 이동의 reconnect는 probe 또는 resume이어야 합니다.')
        if reconnect == 'probe':
            if not self._hold_for_control():
                raise RuntimeError(self._state['reason'])
            self._tick_locked(now)
            if not self._state['running']:
                raise RuntimeError(self._state['reason'])
            return dict(self._status(), resume_challenge=self._resume_challenge)
        if reconnect == 'resume':
            challenge = payload.get('resume_challenge')
            if (not isinstance(challenge, str) or self._resume_challenge is None
                    or not secrets.compare_digest(challenge.encode('utf-8'),
                                                  self._resume_challenge.encode('ascii'))):
                raise RuntimeError('관제 재연결 신호가 만료되었습니다. 연결을 다시 확인하세요.')
            self._tick_locked(now)
            if not self._state['running']:
                raise RuntimeError(self._state['reason'])
            self._resume_challenge = None
            self._resume_confirmation = secrets.token_urlsafe(24)
            self._confirmation_started = now
            self._state.update(armed=True, waiting_for_control=False)
            self._line_wait_since = now
            self._hold_for_line(now)
            return dict(self._status(), resume_confirmation=self._resume_confirmation)
        if self._state['waiting_for_control']:
            return self._status()
        if self._resume_confirmation is not None:
            confirmation = payload.get('resume_confirmation')
            if (not isinstance(confirmation, str)
                    or not secrets.compare_digest(confirmation.encode('utf-8'),
                                                  self._resume_confirmation.encode('ascii'))):
                return self._status()
            # Confirm receipt of the server reply, then use only newly captured
            # frames for route recovery. Delayed heartbeats cannot disarm it.
            self._tick_locked(now)
            if not self._state['running']:
                raise RuntimeError(self._state['reason'])
            self._resume_confirmation = None
            self._heartbeat = now
            self._state['armed'] = False
            self._line_wait_since = now
            self._hold_for_line(now)
            return self._status()
        self._heartbeat = now
        self._state['armed'] = False
        self._tick_locked(now)
        return self._status()

    @staticmethod
    def _straight_arm_error():
        return ObservationError('straight_arm_timeout', '제한 시간 안에 새 영상과 관제 신호를 확인하지 못해 시험을 취소했습니다.')

    def _expired(self, now):
        if self._camera_wait_since is not None and now - self._camera_wait_since >= self.CAMERA_TIMEOUT:
            self._halt('카메라 응답이 10초 동안 없어 이동을 취소했습니다.', cause='camera_timeout')
            return True
        if (self._run_timeout is not None and self._line_wait_since is not None
                and now - self._line_wait_since >= self.LINE_REACQUIRE_TIMEOUT):
            self._halt('{:g}초 동안 같은 주행 경로를 찾지 못해 이동을 종료했습니다.'.format(
                self.LINE_REACQUIRE_TIMEOUT), cause='line_reacquire_timeout')
            return True
        command_started = self._started
        if self._direction != 'follow':
            command_started = self._straight_command_at
            if command_started is None and now >= self._straight_arm_deadline:
                error = self._straight_arm_error()
                self._halt(str(error), cause=error.cause)
                return True
        if self._run_timeout is not None and command_started is not None and now - command_started >= self._run_timeout:
            self._halt('{:g}초 이동 제한으로 정지했습니다. 다시 시작할 수 있습니다.'.format(self._run_timeout),
                       cause='run_timeout')
            return True
        silence = now - self._heartbeat
        if self._run_timeout is None and silence >= self.CONTROL_RECONNECT_TIMEOUT:
            self._halt('25초 동안 관제 연결이 복구되지 않아 이동을 취소했습니다.', cause='control_reconnect_timeout')
            return True
        if self._resume_confirmation is not None:
            return (now - self._confirmation_started >= self.HEARTBEAT_TIMEOUT
                    and not self._hold_for_control())
        if silence >= self.HEARTBEAT_TIMEOUT:
            if self._run_timeout is None:
                return not self._hold_for_control()
            self._halt('5초 동안 관제 신호가 없어 정지했습니다.', cause='heartbeat_timeout')
            return True
        return False

    def _tick_locked(self, now):
        if self._jog_until is not None:
            if now >= self._jog_until:
                self._halt('적재 수동 이동 완료 · 바퀴 정지', cause='jog_complete')
            return
        if not self._state['running'] or self._expired(now):
            return
        previous_fork = self._fork_side, self._fork_trace
        try:
            line = self._sample(now)
            if self._state['waiting_for_control']:
                self._state['reason'] = '바퀴를 멈추고 관제 연결을 기다리는 중입니다.'
                return
            if self._resume_confirmation is not None:
                self._state['reason'] = '관제 연결 확인 중'
                return
            if self._line_wait_since is None:
                geometry = self._observe_line(line)
            else:
                try:
                    geometry = self._observe_line(line)
                    track = _recovery_trace(self._observed_line, geometry)
                    if not self._confirm_line_recovery(track, previous_fork[0]):
                        geometry = None
                except ObservationError as exc:
                    if exc.cause not in ('line_lost', 'fork_lost', 'fork_changed'):
                        raise
                    self._reset_recovery_frames()
                    geometry = None
                if geometry is None:
                    # Candidate validation cannot commit or consume a fork
                    # before the full recovery streak is confirmed.
                    self._fork_side, self._fork_trace = previous_fork
                    if self._recovery_count:
                        self._parked_candidate = None
                    else:
                        geometry = self._parked_route(line, now)
                if geometry is None:
                    self._state['reason'] = '바퀴를 멈추고 같은 주행 경로를 다시 찾는 중입니다.'
                    return
                self._clear_line_wait()
            self._remember_track(geometry)
            if self._state['armed']:
                self._state['reason'] = '이동 연결 확인 중'
                return
            if self._straight_start_frame is not None and self._frame_id == self._straight_start_frame:
                self._state['reason'] = '직선 시험을 시작하기 전에 새 카메라 영상을 확인하는 중입니다.'
                return
            if self._robot is None:
                self._prepare_robot()
                now = self._clock()
                if self._expired(now):
                    return
                geometry = self._observe_line(self._sample(now))
                self._remember_track(geometry)
        except ObservationError as exc:
            if self._direction != 'follow':
                self._halt(str(exc), cause=exc.cause)
            elif exc.cause == 'camera_stale' and (self._fork_side is None or self._run_timeout is None):
                if (self._run_timeout is None and self._last_good_track is not None
                        and not self._state['waiting_for_control']):
                    self._hold_for_line(now)
                    if not self._state['running']:
                        return
                self._hold_for_camera(now)
            elif (exc.cause in ('line_lost', 'fork_lost') and self._last_good_track is not None
                  or exc.cause == 'fork_changed' and self._last_good_track is not None
                  and (self._line_wait_since is not None or self._run_timeout is None)):
                self._hold_for_line(now)
            else:
                self._halt(str(exc), cause=exc.cause)
            return
        except Exception as exc:
            if self._state['running']:
                self._halt(str(exc), cause='camera_error')
            return
        commands = self._wheel_commands(geometry, now)
        if commands is None:
            return
        left, right = commands
        straight = self._direction != 'follow'
        if straight:
            command_time = self._clock()
            if self._expired(command_time):
                return
            if command_time - self._frame_time > self.FRAME_TIMEOUT:
                self._halt('새 카메라 영상이 없어 정지했습니다.', cause='camera_stale')
                return
        try:
            self._robot.set_motors(left, right)
            if straight and self._straight_command_at is None:
                self._straight_command_at = self._clock()
            self._last_command = (left, right)
            label = {'left': '왼쪽 갈래를 따라 이동 중', 'right': '오른쪽 갈래를 따라 이동 중'}
            reason = ('카메라로 확인한 급커브를 도는 중' if self._pivot_step is not None
                      else label.get(self._fork_side, '선을 따라 이동 중'))
            if self._direction == 'straight_forward':
                reason = '검은 선을 따라 직진 시험 중'
            elif self._direction == 'straight_reverse':
                reason = '검은 선을 따라 후진 시험 중'
            self._state.update(left_speed=left, right_speed=right,
                               line=self._observed_line, line_frame_id=self._frame_id,
                               stop_confirmed=False, reason=reason)
        except Exception as exc:
            self._latched_error = '모터 제어 실패: ' + str(exc)
            self._halt('모터 오류로 이동을 중단했습니다.', self._latched_error, cause='motor_error')

    def _wheel_commands(self, geometry, now):
        if self._direction != 'follow':
            lateral, heading, _ = geometry
            sign = 1 if self._direction == 'straight_forward' else -1
            # When reversing, travel changes the sign of lateral correction.
            # Heading feedback still turns the nose toward the observed line.
            correction = sign * 0.18 * lateral + 0.13 * heading
            limit = self.STRAIGHT_MAX_TURN
            turn = max(-limit, min(limit, correction))
            base = sign * self.STRAIGHT_SPEED
            return round(base + turn, 4), round(base - turn, 4)

        hint = None
        trace = None
        if self._fork_side is None and 'turn_hint' in self._observed_line:
            try:
                trace = _line_trace(self._observed_line)
                hint = _verified_turn_hint(self._observed_line, trace)
            except ObservationError:
                pass
        turn = hint if hint is not None and _corner_is_near(self._observed_line, trace, hint) else None
        if self._pivot_step is not None:
            side, deadline, previous = self._pivot_step
            if turn is not None and (turn != side or not _trace_is_continuous(previous, trace)):
                self._last_good_track = previous
                self._hold_for_line(now)
                return None
            if now >= deadline or turn is None:
                if self._pause_motors():
                    self._state['reason'] = '바퀴를 멈추고 급커브를 새 영상에서 확인하는 중입니다.'
                return None
            self._pivot_step = side, deadline, trace
            return side * self.PIVOT_OUTPUT, -side * self.PIVOT_OUTPUT
        if self._pivot_frame_id == self._frame_id:
            return None
        if turn is not None:
            side, anchor, steps = self._pivot_window or (turn, trace, 0)
            if side != turn or not _trace_is_continuous(anchor, trace):
                self._last_good_track = anchor
                self._hold_for_line(now)
                return None
            if _turn_has_progress(anchor, trace, turn):
                anchor, steps = trace, 0
            if steps >= self.PIVOT_STEPS_WITHOUT_PROGRESS:
                self._state['reason'] = '바퀴를 멈추고 카메라에서 급커브의 이동을 확인하는 중입니다.'
                return None
            self._pivot_window = turn, anchor, steps + 1
            self._pivot_step = turn, now + self.PIVOT_SECONDS, trace
            return turn * self.PIVOT_OUTPUT, -turn * self.PIVOT_OUTPUT
        self._pivot_window = None

        # Use near offset to center the robot and heading to anticipate a turn.
        lateral, heading, curvature = geometry
        bend = max(abs(heading), curvature, 0.40 if hint is not None else 0.0)
        heading_gain = 0.35 + 0.55 * bend
        anticipation = 0.18 * hint if hint is not None else 0.0
        steering = max(-1.0, min(1.0, lateral + heading_gain * heading + anticipation))
        base = min(self.MAX_SPEED, 0.16 - 0.06 * max(abs(steering), abs(lateral), bend))
        # Bound the turn before mixing so it cannot reverse either track or
        # push the average command above the reduced speed in a curve.
        turn = math.copysign(min(0.16 * abs(steering), base, self.MAX_SPEED - base), steering)
        return round(base + turn, 4), round(base - turn, 4)

    def _tick(self):
        with self._lock:
            self._tick_locked(self._clock())

    def _watch(self):
        while not self._closed.wait(0.05):
            self._tick()

    def shutdown(self):
        self._closed.set()
        with self._lock:
            self._halt('이동 서버를 종료했습니다.', cause='shutdown',
                       preserve_reason=not self._state['running'] and self._state['last_stop'] is not None)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1)
