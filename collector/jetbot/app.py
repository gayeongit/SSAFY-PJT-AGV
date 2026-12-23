#!/usr/bin/env python3
"""Camera dashboard and bounded gripper tests for Jetson Nano (Python 3.6+)."""
import argparse
import base64
import builtins
import importlib.util
import json
import os
import signal
import secrets
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

import cv2
from stacking_alignment import COMMANDS as STACK_COMMANDS, StackingAlignment
import numpy as np
from camera_motion import CameraMotion
from gripper import GripperController
from grasp_api import GraspError
from grasp_kinematics import ArmModel
from color_grab import ColorGraspController
from line_vision import detect_line
from line_follow import LineFollower
from look_around import LookAround, load_view_left, load_view_tilt
from look_hardware import chassis_ownership, new_pan_bus, new_servo_bus, new_warehouse_bus
from shoulder_control import ShoulderControl


from cube_detector import detect_cubes
from cube_transfer_jobs import CubeTransferJobs
from collector_bridge_api import environment, valid_cube, valid_job


# These routes are for external clients. Peer restrictions apply only to
# dashboard controls. Listen and the command token are checked on real calls.
EXTERNAL_METHODS = {
    '/api/place-cube': 'POST',
    '/api/place-cube/stop': 'POST',
    '/api/place-cube/status': 'GET',
}


def detect_blue(frame):
    """Compatibility for callers expecting the first blue detection."""
    return next((item for item in detect_cubes(frame) if item['color'] == 'blue'), None)


class DashboardCubeDetector:
    """Read the same perception code as the active transfer job."""
    def __init__(self, release_link):
        self.link=Path(release_link)
        self.loaded=None
        self.shared=None

    @staticmethod
    def load_release_module(name,path,release_imports=None):
        spec=importlib.util.spec_from_file_location(name,str(path))
        mod=importlib.util.module_from_spec(spec)
        if release_imports is not None:
            # Scope imports to this detector only. Existing threads and
            # already-loaded release code keep their own module instances.
            def release_import(module,globals=None,locals=None,fromlist=(),level=0):
                if level==0 and module in release_imports:
                    dependency=release_imports[module]
                    if dependency is None:
                        raise ImportError('Missing detector release dependency: '+module)
                    return dependency
                return builtins.__import__(module,globals,locals,fromlist,level)
            mod.__dict__['__builtins__']=dict(vars(builtins),__import__=release_import)
        spec.loader.exec_module(mod)
        return mod

    def observe(self, frame, jpeg):
        path=self.link.resolve()/'cube_instances.py'
        if path!=self.loaded:
            shared=None
            if path.is_file():
                # Both files use the same resolved release directory even if
                # the active symlink changes again while they are loading.
                diagnostics=path.with_name('control_diagnostics.py')
                module=(self.load_release_module('_active_dashboard_control_diagnostics',diagnostics)
                        if diagnostics.is_file() else None)
                mod=self.load_release_module('_active_dashboard_cube_instances',path,
                                             release_imports={'control_diagnostics':module})
                shared=mod.detect_dashboard_cubes
            self.loaded,self.shared=path,shared
        if self.shared is None:
            return detect_cubes(frame),'legacy'
        # The transfer process sees the published JPEG, rather than the
        # uncompressed frame. Run the same detector on the same pixels.
        published=cv2.imdecode(jpeg,cv2.IMREAD_COLOR)
        if published is None:
            raise RuntimeError('감지 표시용 영상을 읽지 못했습니다.')
        return self.shared(published),'warehouse_instances'


class CameraWorker:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.updated = None
        self.raw_frame = None
        self.captured_at = None
        self.capture_started_at = None
        self.drive = None
        self.drive_frame = None
        self.cube_detector = DashboardCubeDetector(Path(__file__).resolve().parent/'loading-mission-current')
        self.state = dict(frame_id=0, width=640, height=360, jpeg=None,
                          detection=None, detections=[], line=None, fps=0, camera=dict(ok=False, message='카메라 연결 중'))
        self.thread = threading.Thread(target=self.run, daemon=True)

    def snapshot(self):
        with self.lock:
            result = dict(self.state)
            result['age_ms'] = (round((time.monotonic() - self.updated) * 1000)
                                if self.updated is not None else None)
        if result['age_ms'] is not None and result['age_ms'] > 2000:
            result.update(jpeg=None, detection=None, detections=[], line=None,
                          camera=dict(ok=False, message='카메라 프레임 수신이 지연되고 있습니다'))
        return result

    def error(self, message):
        with self.lock:
            self.raw_frame = None
            self.drive_frame = None
            self.state.update(jpeg=None, detection=None, detections=[], detector=None, line=None, fps=0,
                              camera=dict(ok=False, message=message))

    def drive_snapshot(self):
        # Publish line observations before expensive cube processing. Age is
        # measured from capture, never from completion of image analysis.
        with self.lock:
            if self.drive_frame is None:
                return dict(camera=dict(ok=False), age_ms=None, line=None)
            result = dict(self.drive_frame)
            result['age_ms'] = (time.monotonic() - result.pop('captured_at')) * 1000
            return result

    def grasp_frame(self):
        with self.lock:
            if self.raw_frame is None or self.captured_at is None:
                return None
            return {'frame':self.raw_frame.copy(), 'frame_id':self.state['frame_id'],
                    'capture_started_at':self.capture_started_at, 'captured_at':self.captured_at,
                    'age_ms':(time.monotonic()-self.captured_at)*1000.}

    def display_frame(self):
        """Decode the exact JPEG published to the dashboard with its capture metadata."""
        with self.lock:
            jpeg = self.state['jpeg']
            captured = self.captured_at
            if not jpeg or captured is None:
                return None
            started, frame_id = self.capture_started_at, self.state['frame_id']
        frame = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        return dict(frame=frame, frame_id=frame_id, capture_started_at=started, captured_at=captured,
                    age_ms=(time.monotonic() - captured) * 1000.)

    def open_camera(self):
        if self.args.camera == 'usb':
            cap = cv2.VideoCapture(self.args.device, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        pipeline = (
            'nvarguscamerasrc sensor-id=0 ! '
            'video/x-raw(memory:NVMM), width=(int)1280, height=(int)720, '
            'format=(string)NV12, framerate=(fraction)30/1 ! '
            'nvvidconv flip-method={flip} ! '
            'video/x-raw, width=(int)640, height=(int)360, format=(string)BGRx ! '
            'videoconvert ! video/x-raw, format=(string)BGR ! '
            'appsink max-buffers=1 drop=true sync=false'
        ).format(flip=self.args.flip)
        return cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

    def run(self):
        while not self.stop_event.is_set():
            cap = None
            try:
                cap = self.open_camera()
                if not cap.isOpened():
                    raise RuntimeError('카메라를 열 수 없습니다. 연결 상태와 다른 카메라 사용 프로그램을 확인하세요.')
                while not self.stop_event.is_set():
                    started = time.monotonic()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError('카메라에서 영상을 읽지 못했습니다. 자동으로 다시 연결합니다.')
                    captured_at = time.monotonic()
                    if frame.shape[1] != 640:
                        frame = cv2.resize(frame, (640, round(frame.shape[0] * 640.0 / frame.shape[1])))
                    line = detect_line(frame)
                    with self.lock:
                        self.drive_frame = dict(frame_id=self.state['frame_id'] + 1,
                                                captured_at=captured_at,
                                                camera=dict(ok=True), line=line)
                    steering_priority = self.drive is not None and self.drive.prioritizes_frames
                    encoded_ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
                    if not encoded_ok:
                        raise RuntimeError('영상 인코딩에 실패했습니다.')
                    # Keep publishing line observations during motor preparation
                    # and movement, including while motor operations hold a lock.
                    detections, detector = ([], None) if steering_priority else self.cube_detector.observe(frame,jpeg)
                    detection = next((item for item in detections if item['color'] == 'blue'), None)
                    elapsed = time.monotonic() - started
                    with self.lock:
                        self.updated = time.monotonic()
                        self.raw_frame = frame.copy()
                        self.captured_at = captured_at
                        self.capture_started_at = started
                        self.state = dict(
                            frame_id=self.state['frame_id'] + 1,
                            width=frame.shape[1], height=frame.shape[0],
                            jpeg=base64.b64encode(jpeg.tobytes()).decode('ascii'),
                            detection=detection, detections=detections, detector=detector, line=line,
                            mode='line_follow' if steering_priority else 'cube_detection',
                            fps=round(min(self.args.fps, 1.0 / max(elapsed, 0.001)), 1),
                            camera=dict(ok=True, message='카메라 연결됨'))
                    self.stop_event.wait(max(0, 1.0 / self.args.fps - elapsed))
            except Exception as exc:
                print('Camera:', str(exc), flush=True)
                self.error(str(exc))
            finally:
                if cap is not None:
                    cap.release()
            self.stop_event.wait(3)


class DashboardServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def require_stationary(drive, gripper):
    motion = drive.get_status()
    if motion.get('running') or motion.get('armed') or motion.get('stop_confirmed') is False:
        raise GraspError('DRIVE_ACTIVE', '주행 정지를 확인한 뒤 다시 시도하세요.')
    grip = gripper.get_status()
    if grip.get('connected') or grip.get('busy'):
        raise GraspError('GRIPPER_ACTIVE', '수동 집게 연결을 해제한 뒤 다시 시도하세요.')


def require_grasp_clear(grasp):
    with grasp.lock:
        if grasp.state['busy'] or grasp.state['phase'] in ('HOLDING_UNVERIFIED', 'PREGRASP_REACHED'):
            raise GraspError('GRASP_ACTIVE', '잡기 동작을 마치거나 잡기 정지를 누른 뒤 다시 시도하세요.')

def require_jog_clearance():
    from center_alignment import at_travel_height
    bus = new_servo_bus(())
    bus.open()
    try:
        if (not at_travel_height(bus.read2(2,56), bus.read2(3,56))
                or any(bus.read1(axis,40)!=1 for axis in (2,3))):
            raise GraspError('JOG_ARM_LOW', '수동 전후진 전에 중앙 정렬로 팔을 벽보다 높은 자세에 올려 주세요.')
    finally:
        bus.close()


def make_handler(worker, index, gripper, control_token, grasp=None, drive=None, look=None, shoulder=None, cube_jobs=None,
                 *, bridge_token='', dashboard_ips=(), screen_token_ips=()):
    dashboard_hosts={'127.0.0.1','::1'}.union(dashboard_ips)
    # Legacy controllers read the current key from the home page. Register
    # the socket peer separately so this never grants local motor controls.
    screen_token_hosts=frozenset(screen_token_ips)
    ready=threading.Event()
    def initialized():
        if cube_jobs is None:
            return False
        if not ready.is_set() and (worker is None or worker.snapshot()['camera']['ok']):
            ready.set()
        return ready.is_set()

    def wheels_stopped():
        d=drive.get_status()
        return d.get('stop_confirmed') is True and not d.get('running') and not d.get('armed')

    if cube_jobs is not None:
        cube_jobs.stationary=wheels_stopped

    def available():
        require_stationary(drive,gripper)
        require_grasp_clear(grasp)
        if look is not None and look.status()['busy']:
            raise GraspError('CAMERA_BUSY','카메라가 움직이는 중입니다.')
        if not wheels_stopped() or (worker is not None and not worker.snapshot()['camera']['ok']):
            raise RuntimeError('차체 정지와 카메라 준비 상태를 확인하세요.')

    def local_only():
        if cube_jobs is not None and cube_jobs.local_blocked() is True:
            raise GraspError('LISTEN_ACTIVE','Listen을 끄고 현장 확인을 마친 뒤 조작하세요.')

    # Serialize admission only; stop and heartbeat requests always bypass it.
    admission = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def external_path(self):
            path = self.path.partition('?')[0].rstrip('/')
            return path if path in EXTERNAL_METHODS else None

        def do_OPTIONS(self):
            path = self.external_path()
            if not path:
                return self.send_error(404)
            self.send_body(204, b'')

        def send_body(self, status, body, content_type='application/json; charset=utf-8'):
            self.send_response(status)
            external = self.external_path()
            if external and self.command in ('OPTIONS', EXTERNAL_METHODS[external]):
                self.send_header('Access-Control-Allow-Origin', '*')
                if self.command == 'OPTIONS':
                    self.send_header('Access-Control-Allow-Methods', EXTERNAL_METHODS[external])
                    self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Cube-Control')
            self.send_header('Content-Type', content_type)
            if status != 204:
                self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, status, data):
            path=self.external_path()
            public_query=(self.command=='GET' and path=='/api/place-cube/status'
                          and self.client_address[0] not in ('127.0.0.1','::1'))
            if cube_jobs is not None and (public_query or
                    (self.command=='POST' and EXTERNAL_METHODS.get(path)=='POST')):
                try:
                    cube_jobs.record_external(self.client_address[0],self.command,path,status,data,
                                              getattr(self,'requested_cube',None))
                except Exception as error:
                    # A diagnostic failure must not alter a command's HTTP receipt.
                    print('Listen monitor:',type(error).__name__,flush=True)
            self.send_body(status, json.dumps(data, ensure_ascii=False).encode('utf-8'))

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if self.external_path()=='/api/place-cube/status':
                if not initialized():
                    self.send_json(503,{'error':'젯봇 초기화 중입니다.'})
                elif (self.client_address[0] not in dashboard_hosts or self.headers.get('Origin')) and not cube_jobs.dashboard_status()['listen']:
                    self.send_json(403,{'error':'Listen이 꺼져 있습니다.'})
                else:
                    self.send_json(200,cube_jobs.bridge_status())
                return
            if path in ('/', '/index.html') and self.client_address[0] in screen_token_hosts:
                return self.send_body(200,index,'text/html; charset=utf-8')
            if self.client_address[0] not in dashboard_hosts:
                self.send_json(403,{'error':'등록된 관제 기기에서만 사용할 수 있습니다.'})
                return
            if path=='/api/local/place-cube/status' and cube_jobs is not None:
                status=cube_jobs.dashboard_status(include_activity=self.path.endswith('?activity=1'))
                self.send_json(200,dict(status,configured=bool(bridge_token)))
                return
            if path == '/api/frame':
                body = json.dumps(worker.snapshot(), ensure_ascii=False).encode('utf-8')
                content_type = 'application/json; charset=utf-8'
            elif path == '/api/gripper/status':
                self.send_json(200, gripper.get_status())
                return
            elif path == '/api/grasp/status' and grasp is not None:
                self.send_json(200, grasp.status())
                return
            elif path == '/api/drive/status' and drive is not None:
                self.send_json(200, drive.get_status())
                return
            elif path in ('/api/look-around/status', '/api/loading-view/status') and look is not None:
                self.send_json(200, look.status())
                return
            elif path in ('/api/warehouse-view/status',
                          '/api/loading-zone/approach/status') and cube_jobs is not None:
                self.send_json(200, cube_jobs.status())
                return
            elif path in ('/', '/index.html'):
                body, content_type = index, 'text/html; charset=utf-8'
            else:
                self.send_error(404)
                return
            self.send_body(200, body, content_type)

        def read_json(self):
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=16384:
                raise ValueError('요청 크기가 올바르지 않습니다.')
            self.connection.settimeout(3)
            payload=json.loads(self.rfile.read(length).decode('utf-8'))
            if not isinstance(payload,dict):
                raise ValueError('JSON 객체가 필요합니다.')
            return payload

        def authenticated(self,token):
            provided=self.headers.get_all('X-Cube-Control') or []
            return bool(token and len(provided)==1 and
                        secrets.compare_digest(provided[0].encode('utf-8'),token.encode('utf-8')))

        def bridge_post(self, path):
            self.requested_cube=None
            if not (self.authenticated(bridge_token) or
                    (self.client_address[0] in screen_token_hosts and self.authenticated(control_token))):
                return self.send_json(403,{'error':'외부 제어 인증에 실패했습니다.'})
            if cube_jobs is None:
                return self.send_json(503,{'error':'젯봇 초기화 중입니다.'})
            if not cube_jobs.dashboard_status()['listen']:
                return self.send_json(403,{'error':'Listen이 꺼져 있습니다.'})
            try:
                body=self.read_json()
                if path.endswith('/stop'):
                    if not valid_job(body):
                        raise ValueError('job_id 문자열이 필요합니다.')
                    result=cube_jobs.stop_external(body)
                else:
                    if not valid_cube(body):
                        raise ValueError('color는 red, green, blue 중 하나, zone과 layer는 1~3 정수여야 합니다.')
                    self.requested_cube=body
                    if not initialized():
                        return self.send_json(503,{'error':'젯봇 초기화 중입니다.'})
                    if not admission.acquire(blocking=False):
                        return self.send_json(409,{'error':'다른 제어 요청을 처리하고 있습니다.'})
                    try:
                        if not cube_jobs.dashboard_status()['listen']:
                            return self.send_json(403,{'error':'Listen이 꺼져 있습니다.'})
                        if cube_jobs.status()['busy']:
                            raise RuntimeError('작업 중입니다.')
                        available()
                        if look is not None:
                            look.chassis_moved()
                        result=cube_jobs.start_external(body)
                    finally:
                        admission.release()
                self.send_json(202,dict(job_id=result['job_id'],status='running'))
            except (ValueError, UnicodeError):
                self.send_json(422,{'error':'요청 필드나 값이 올바르지 않습니다.'})
            except (GraspError,RuntimeError) as exc:
                self.send_json(409,{'error':str(exc)})
            except Exception:
                self.send_json(503,{'error':'장비와 작업 상태를 확인하세요.'})

        def do_POST(self):
            external = self.external_path()
            if EXTERNAL_METHODS.get(external)=='POST':
                return self.bridge_post(external)
            if self.client_address[0] not in dashboard_hosts or not self.authenticated(control_token):
                return self.send_json(403,{'error':'등록된 관제 기기에서 화면을 새로고침하세요.'})
            grasp_actions = {'/api/object-detection':'object_detection',
                             '/api/select-target':'select_target',
                             '/api/move-optimization':'move_optimization',
                             '/api/grab':'grab','/api/grasp/stop':'stop'}
            actions = {('/api/gripper/' + name): name
                       for name in ('connect', 'step', 'stop', 'disconnect')}
            action = actions.get(self.path)
            grasp_action = grasp_actions.get(self.path) if grasp is not None else None
            drive_actions = {('/api/drive/' + name): name for name in ('start', 'heartbeat', 'stop', 'jog')}
            drive_action = drive_actions.get(self.path) if drive is not None else None
            look_actions = {'/api/look-around/start':'start', '/api/look-around/stop':'stop',
                            '/api/loading-view':'start'}
            loading_view = self.path == '/api/loading-view'
            look_action = look_actions.get(self.path) if look is not None else None
            shoulder_step = self.path == '/api/arm/step' and shoulder is not None
            shoulder_stop = self.path == '/api/arm/stop' and shoulder is not None
            cube_actions={'/api/local/place-cube':'start','/api/local/place-cube/stop':'stop',
                          '/api/local/listen':'listen','/api/local/confirm-exit':'confirm_exit',
                          '/api/loading-zone/approach':'loading_approach','/api/loading-zone/approach/stop':'stop',
                          '/api/warehouse-view':'warehouse_view','/api/warehouse-view/stop':'stop'}
            if self.client_address[0]=='127.0.0.1':
                cube_actions['/api/local/resume-lift']='resume_lift'
            cube_action=cube_actions.get(self.path) if cube_jobs is not None else None
            if not any((action, grasp_action, drive_action, look_action, shoulder_step, shoulder_stop, cube_action)):
                self.send_json(404, {'error': '지원하지 않는 API입니다.'})
                return
            try:
                payload=self.read_json()
                if cube_action=='resume_lift':
                    with admission:
                        if not bridge_token or not initialized():
                            return self.send_json(503,{'error':'관제 연결 상태를 확인하세요.'})
                        available()
                        result=cube_jobs.resume_lift(payload)
                        if look is not None:
                            look.chassis_moved()
                    return self.send_json(202,result)
                if cube_action in ('listen','confirm_exit'):
                    with admission:
                        if cube_action=='listen':
                            if set(payload)!={'listen'} or type(payload['listen']) is not bool:
                                raise ValueError('listen은 true 또는 false여야 합니다.')
                            if payload['listen']:
                                if not bridge_token or not initialized():
                                    return self.send_json(503,{'error':'외부 토큰과 젯봇 준비 상태를 확인하세요.'})
                                available()
                            cube_jobs.set_listen(payload['listen'])
                        else:
                            if not valid_job(payload):
                                raise ValueError('확인할 작업을 지정하세요.')
                            cube_jobs.confirm_exit(payload)
                        result=dict(cube_jobs.dashboard_status(),configured=bool(bridge_token))
                    return self.send_json(200,result)
                if loading_view:
                    if set(payload) != {'request_id'}:
                        raise ValueError('적재장소 보기에는 요청 ID만 전달해 주세요.')
                    payload = dict(payload, direction='loading_view')
                if cube_action == 'stop':
                    self.send_json(200, cube_jobs.stop(payload))
                    return
                if cube_action in ('start','warehouse_view','loading_approach'):
                    with admission:
                        local_only()
                        require_stationary(drive, gripper)
                        require_grasp_clear(grasp)
                        if look is not None and look.status()['busy']:
                            raise GraspError('CAMERA_BUSY', '카메라가 움직이는 중입니다.')
                        start=getattr(cube_jobs,{'start':'start','warehouse_view':'start_warehouse',
                                                'loading_approach':'start_loading_approach'}[cube_action])
                        result=start(payload)
                        if look is not None:
                            look.chassis_moved()
                    self.send_json(202, result)
                    return
                if shoulder_stop:
                    if cube_jobs is not None:
                        cube_jobs.stop()
                    if look is not None:
                        view = look.status()
                        if view.get('busy') and view.get('direction') == 'center':
                            look.stop({'request_id':view['request_id']})
                    self.send_json(200, shoulder.stop())
                    return
                if shoulder_step:
                    if not admission.acquire(blocking=False):
                        raise GraspError('CONTROL_BUSY', '다른 제어가 진행 중입니다. 완료된 뒤 다시 누르세요.')
                    try:
                        local_only()
                        if cube_jobs is not None and cube_jobs.status()['busy']:
                            raise GraspError('CONTROL_BUSY', '큐브를 옮기는 중입니다.')
                        require_stationary(drive, gripper)
                        require_grasp_clear(grasp)
                        if look.status()['busy']:
                            raise GraspError('CAMERA_BUSY', '카메라가 방향을 잡는 중입니다.')
                        result = shoulder.step(payload)
                    finally:
                        admission.release()
                    self.send_json(200, result)
                    return
                def dispatch():
                    if look_action:
                        return (202 if look_action == 'start' else 200), getattr(look, look_action)(payload)
                    if drive_action:
                        if drive_action == 'jog':
                            require_stationary(drive, gripper)
                        if drive_action == 'stop' and payload.get('cause', 'user') == 'user':
                            if cube_jobs is not None:
                                cube_jobs.stop()
                            if look is not None:
                                view = look.status()
                                if view.get('busy') and (view.get('direction') in ('center', 'warehouse', 'loading_view', 'carry_raise', 'carry_return')
                                                         or view.get('direction') in STACK_COMMANDS):
                                    look.stop({'request_id':view['request_id']})
                            if grasp is not None and grasp.state.get('phase') == 'COLOR_GRAB_RUNNING':
                                grasp.stop()
                        result = drive.submit(drive_action, payload)
                        if look is not None and (drive_action == 'jog' or drive_action == 'start' and result.get('running')):
                            look.chassis_moved()
                        return 200, result
                    if grasp_action:
                        status = getattr(grasp, grasp_action)(payload)
                        if (look is not None and grasp_action == 'grab' and status.get('requires_reposition')
                                and not status.get('auto_lift')
                                and not status.get('duplicate')):
                            look.chassis_moved()
                        return (202 if status.get('job_id') else 200), status
                    return (202 if action == 'step' else 200), gripper.submit(action, payload)

                needs_admission = (look_action == 'start' or drive_action in ('start', 'jog')
                                   or action in ('connect', 'step')
                                   or grasp_action in ('grab', 'move_optimization', 'select_target', 'object_detection'))
                if needs_admission:
                    with admission:
                        local_only()
                        if cube_jobs is not None and cube_jobs.status()['busy']:
                            raise GraspError('CONTROL_BUSY', '큐브를 옮기는 중입니다.')
                        if look is not None and not look_action and look.status()['busy']:
                            raise GraspError('CAMERA_BUSY', '카메라가 방향을 잡는 중입니다. 완료되거나 정지한 뒤 다시 시도하세요.')
                        if grasp is not None and (drive_action in ('start', 'jog') or action in ('connect', 'step')):
                            require_grasp_clear(grasp)
                        response = dispatch()
                else:
                    response = dispatch()
                self.send_json(*response)
            except GraspError as exc:
                self.send_json(409, exc.as_dict())
            except (ValueError, UnicodeError) as exc:
                self.send_json(400, {'error': str(exc)})
            except RuntimeError as exc:
                self.send_json(409, {'error': str(exc)})
            except Exception as exc:
                print('Control request:', str(exc), flush=True)
                self.send_json(503, {'error': '제어 요청을 처리하지 못했습니다. 서버 상태를 확인하세요.'})

        def log_message(self, format_string, *args):
            pass
    return Handler


def main():
    from carry_return import CarryReturn
    from center_alignment import CenterAlignment
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--camera', choices=['csi', 'usb'], default='csi')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--flip', type=int, choices=range(8), default=0)
    parser.add_argument('--fps', type=int, choices=range(1, 16), default=8)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'index.html'), 'rb') as source:
        index = source.read()
    worker = CameraWorker(args)
    control_token = secrets.token_urlsafe(24)
    index = index.replace(b'__CONTROL_TOKEN__', control_token.encode('ascii'))
    gripper = GripperController()
    grasp = ColorGraspController(worker.grasp_frame)
    shoulder = ShoulderControl(ArmModel(grasp.config))
    drive = LineFollower(worker.drive_snapshot, ownership_factory=chassis_ownership, jog_guard=require_jog_clearance)
    worker.drive = drive
    grasp.activity_guard = lambda: require_stationary(drive, gripper)
    def camera_can_move():
        require_stationary(drive, gripper)
        require_grasp_clear(grasp)
    warehouse_path = Path(__file__).resolve().with_name('warehouse_reference.json')
    def previous_warehouse_reference():
        try:
            reference = json.loads(warehouse_path.read_text())
        except (OSError, ValueError):
            return None
        return reference if isinstance(reference, dict) else None
    def previous_warehouse_angles():
        reference = previous_warehouse_reference()
        return reference.get('angles') if reference is not None else None
    look = LookAround(worker.display_frame, camera_can_move, chassis_ownership, new_pan_bus,
                      motion_factory=partial(CameraMotion, warehouse_view_provider=previous_warehouse_angles,
                                             left_pan_provider=load_view_left),
                      warehouse_bus_factory=new_warehouse_bus, warehouse_reference_path=warehouse_path,
                      center_tilt_provider=load_view_tilt, carry_return=CarryReturn(shoulder.model),
                      stacking_alignment=StackingAlignment(),
                      center_alignment=CenterAlignment(shoulder.model))
    grasp.warehouse_provider = look.status
    grasp.warehouse_reference_provider = previous_warehouse_reference
    grasp.on_base_motion = look.chassis_moved
    bridge_token,dashboard_ips,screen_token_ips=environment()
    cube_jobs = CubeTransferJobs(Path(__file__).resolve().parent)
    server = DashboardServer((args.host, args.port),
                             make_handler(worker, index, gripper, control_token, grasp, drive, look, shoulder, cube_jobs,
                                          bridge_token=bridge_token,dashboard_ips=dashboard_ips,
                                          screen_token_ips=screen_token_ips))
    worker.thread.start()
    def stop_server(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_server)
    print('Cube Vision running on port {}'.format(args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cube_jobs.shutdown()
        shoulder.stop()
        look.shutdown()
        worker.stop_event.set()
        drive.shutdown()
        grasp.shutdown()
        gripper.shutdown()
        server.server_close()
        worker.thread.join(timeout=3)


if __name__ == '__main__':
    main()
