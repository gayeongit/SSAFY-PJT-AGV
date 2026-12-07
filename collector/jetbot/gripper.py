"""Bounded, feedback-checked control of JETANK gripper servo 4."""
import collections
import sys
import threading
import time


def load_hardware():
    if '/workspace/JETANK' not in sys.path:
        sys.path.insert(0, '/workspace/JETANK')
    from servo_bus import ServoBus
    from servo_joint_test import JointTester
    from camera_servos import position_to_angle, angle_to_position
    return ServoBus, JointTester, position_to_angle, angle_to_position


class RequestError(ValueError):
    pass


class PreconditionError(RuntimeError):
    pass


class GripperController:
    def __init__(self, hardware_factory=None):
        self._factory = hardware_factory or load_hardware
        self._lock = threading.RLock()
        self._bus = None
        self._tester = None
        self._position_to_angle = None
        self._angle_to_position = None
        self._limits = None
        self._cancel = threading.Event()
        self._requests = collections.OrderedDict()
        self._state = dict(connected=False, busy=False, position=None,
                           angle=None, error=None, last_result=None)

    @staticmethod
    def _valid_position(value):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 1023:
            raise RuntimeError('집게 위치 응답이 유효하지 않습니다.')
        return value

    def _read_position(self):
        position = self._valid_position(self._bus.read2(4, 56))
        self._state.update(position=position, angle=round(self._position_to_angle(position), 2))
        return position

    def _close_bus(self):
        try:
            if self._bus is not None:
                self._bus.close()
        finally:
            self._bus = None
            self._tester = None
            self._limits = None
            self._state.update(connected=False, busy=False)

    def _fault(self, error):
        self._cancel.set()
        message = str(error)
        try:
            if self._tester is not None:
                self._tester.halt()
        except Exception as stop_error:
            message += ' / 정지 확인 실패: ' + str(stop_error)
        try:
            self._close_bus()
        except Exception as close_error:
            message += ' / 연결 해제 실패: ' + str(close_error)
        self._state['error'] = message
        return RuntimeError(message)

    def get_status(self):
        with self._lock:
            if self._state['connected']:
                try:
                    self._read_position()
                except Exception as error:
                    self._fault(error)
            return dict(self._state)

    def _connect(self):
        if self._state['connected']:
            self._read_position()
            return
        bus_type, tester_type, to_angle, to_position = self._factory()
        self._position_to_angle, self._angle_to_position = to_angle, to_position
        self._bus = bus_type((4,))
        self._bus.open()
        self._tester = tester_type(self._bus)
        self._tester.connect()
        lower = self._valid_position(self._bus.read2(4, 9))
        upper = self._valid_position(self._bus.read2(4, 11))
        if lower >= upper:
            raise RuntimeError('집게 EEPROM의 위치 제한값이 유효하지 않습니다.')
        lower_angle = max(-90.0, float(to_angle(lower)))
        upper_angle = min(0.0, float(to_angle(upper)))
        if lower_angle >= upper_angle:
            raise RuntimeError('집게 EEPROM 제한과 시험 범위가 겹치지 않습니다.')
        self._limits = (max(lower, to_position(lower_angle)), min(upper, to_position(upper_angle)))
        if self._limits[0] >= self._limits[1]:
            raise RuntimeError('집게 시험 위치 범위가 유효하지 않습니다.')
        self._tester.bounds[4] = (lower_angle, upper_angle)
        self._read_position()
        self._state.update(connected=True, busy=False, error=None, last_result=None)

    def _step(self, payload):
        degrees = payload.get('degrees')
        request_id = payload.get('request_id')
        if isinstance(degrees, bool) or degrees not in (-3, 3):
            raise RequestError('degrees는 -3 또는 3이어야 합니다.')
        if not isinstance(request_id, str) or not request_id or len(request_id) > 100:
            raise RequestError('100자 이내의 request_id가 필요합니다.')
        if request_id in self._requests:
            if self._requests[request_id] != degrees:
                raise RequestError('같은 request_id에 다른 각도를 사용할 수 없습니다.')
            return
        if not self._state['connected']:
            raise PreconditionError('먼저 집게에 연결해 주세요.')
        if self._state['busy']:
            raise PreconditionError('집게가 움직이는 중입니다.')
        position = self._read_position()
        goal = self._angle_to_position(self._position_to_angle(position) + degrees)
        if not self._limits[0] <= position <= self._limits[1]:
            raise PreconditionError('현재 집게 위치가 시험 범위를 벗어났습니다.')
        if not self._limits[0] <= goal <= self._limits[1]:
            raise PreconditionError('요청한 3도 이동이 집게의 시험 제한을 넘습니다.')
        self._cancel = threading.Event()
        self._state.update(busy=True, error=None, last_result=None)
        self._requests[request_id] = degrees
        if len(self._requests) > 64:
            self._requests.popitem(last=False)
        result = self._tester.begin_move(4, degrees)
        if result is not None:
            self._complete(result)
            return
        thread = threading.Thread(target=self._poll, args=(self._cancel,), daemon=True)
        thread.start()

    def _complete(self, result):
        if not isinstance(result, dict):
            raise RuntimeError('집게 이동 결과가 유효하지 않습니다.')
        for key in ('before', 'after', 'goal'):
            if key in result:
                self._valid_position(result[key])
        self._read_position()
        self._state.update(busy=False, last_result=dict(result))

    def _poll(self, cancel):
        deadline = time.monotonic() + 1.6
        while not cancel.wait(0.03):
            with self._lock:
                if cancel.is_set() or cancel is not self._cancel or not self._state['busy']:
                    return
                try:
                    result = self._tester.poll_move()
                    if result is not None:
                        self._complete(result)
                        return
                    if time.monotonic() >= deadline:
                        raise RuntimeError('집게 이동 확인 시간이 초과되었습니다.')
                except Exception as error:
                    self._fault(error)
                    return

    def submit(self, action, payload=None):
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise RequestError('요청 본문은 JSON 객체여야 합니다.')
        with self._lock:
            if action not in ('connect', 'step', 'stop', 'disconnect'):
                raise RequestError('지원하지 않는 집게 명령입니다.')
            try:
                if action == 'connect':
                    self._connect()
                elif action == 'step':
                    self._step(payload)
                else:
                    self._cancel.set()
                    if self._tester is not None:
                        self._tester.halt()
                        self._read_position()
                    self._state['busy'] = False
                    if action == 'disconnect':
                        self._close_bus()
            except (RequestError, PreconditionError):
                raise
            except Exception as error:
                raise self._fault(error)
            return dict(self._state)

    def shutdown(self):
        with self._lock:
            self._cancel.set()
            try:
                if self._tester is not None:
                    self._tester.halt()
            except Exception as error:
                self._state['error'] = str(error)
            finally:
                try:
                    self._close_bus()
                except Exception as error:
                    self._state['error'] = str(error)
