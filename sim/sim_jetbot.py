# -*- coding: utf-8 -*-
"""실제 jetank_dispatch 서버를 '실물 모드(--hardware)'로 띄우되,
jetbot / SCSCtrl 대신 가상 세계(fake_hw)를 연결한다.
+ 월드 화면(위에서 본 맵, 카메라, 조작 버튼)을 별도 포트로 띄운다."""
import argparse
import json
import math
import os
import runpy
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'fake_hw'))

import cv2  # noqa: E402
import simworld  # noqa: E402
import jetbot  # noqa: E402,F401  (가짜 모듈을 먼저 올려 둔다)
from SCSCtrl import TTLServo  # noqa: E402,F401

PAGE = os.path.join(HERE, 'world_view.html')
CONTROL = os.path.join(HERE, 'logs', 'control.json')
KEYS = os.path.join(HERE, 'logs', 'keys.json')


def read_control():
    try:
        return json.load(open(CONTROL, encoding='utf-8'))
    except Exception:
        return {'collector': 'normal', 'bridge': 'on'}


def read_keys():
    try:
        return json.load(open(KEYS, encoding='utf-8'))
    except Exception:
        return {}


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def make_handler(world):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, kind):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/':
                self.send(200, open(PAGE, 'rb').read(), 'text/html; charset=utf-8')
            elif path == '/top.jpg':
                img = world.top_view(int(world.cfg.get('top_view_px', 620)))
                self.send(200, bytes(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]), 'image/jpeg')
            elif path == '/cam.jpg':
                img = cv2.resize(world.frame, (480, 360), interpolation=cv2.INTER_NEAREST)
                self.send(200, bytes(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]), 'image/jpeg')
            elif path.startswith('/api/relpose/'):
                _, _, _, st, d = path.split('/')
                self.send(200, json.dumps(world.relative_pose(st, d)).encode('utf-8'), 'application/json')
            elif path == '/api/world':
                body = dict(world.status(), control=read_control(), keys=read_keys())
                self.send(200, json.dumps(body, ensure_ascii=False).encode('utf-8'), 'application/json')
            else:
                self.send(404, b'{}', 'application/json')

        def do_POST(self):
            path = self.path.split('?')[0]
            n = int(self.headers.get('Content-Length') or 0)
            try:
                body = json.loads(self.rfile.read(n) or b'{}')
                if path == '/api/place-robot':
                    # 12/08: 월드 화면 [로봇 옮기기] (사람이 들어서 선 위에 다시 놓기). 든 블록은 그대로.
                    world.place_robot(body['station'], body['direction'], 'arrival' if body.get('pose') == 'arrival' else 'start')
                elif path == '/api/reset-cubes':
                    world.place_cubes(mode=body.get('mode'), seed=body.get('seed'))
                elif path == '/api/cube-mode':
                    world.place_cubes(mode=body['mode'])
                elif path == '/api/clear-drop':
                    world.clear_drop_zone()
                elif path == '/api/take-carried':
                    world.take_carried()
                elif path == '/api/remove-cube':
                    world.remove_cube(int(body['index']))
                elif path == '/api/fail-grip':
                    with world.lock:
                        world.fail_grips = max(0, int(body.get('count', 1)))
                    world.events.append((time.time(), '설정: 다음 집기 {}회 실패'.format(world.fail_grips)))
                elif path == '/api/control':
                    control = read_control()
                    for k in ('collector', 'bridge'):
                        if k in body:
                            control[k] = body[k]
                    json.dump(control, open(CONTROL, 'w', encoding='utf-8'))
                    world.events.append((time.time(), '설정: 쌓기 측 {} · 연결 프로그램 {}'.format(
                        {'normal': '정상', 'hold': '수거 보류', 'offline': '통신 끊김', 'fail': '다음 1개 실패'}.get(control.get('collector', 'normal'), control.get('collector')),
                        '켜짐' if control.get('bridge', 'on') == 'on' else '꺼짐')))
                else:
                    self.send(404, b'{}', 'application/json'); return
                self.send(200, json.dumps(world.status(), ensure_ascii=False).encode('utf-8'), 'application/json')
            except Exception as error:
                self.send(400, json.dumps({'error': str(error)}, ensure_ascii=False).encode('utf-8'), 'application/json')
    return Handler


def watch_collector(world, central_url, cred_path):
    """쌓기 쪽(시뮬레이터)이 놓기 칸 블록을 가져가면(인계 → 다음 상태) 가상 세계에서도 치운다."""
    prev = {}
    while True:
        time.sleep(1.0)
        try:
            key = json.load(open(cred_path, encoding='utf-8'))['operator']
            req = urllib.request.Request(central_url.rstrip('/') + '/api/v1/state', headers={'Authorization': 'Bearer ' + key})
            snap = json.load(urllib.request.urlopen(req, timeout=3))
        except Exception:
            continue
        now = {}
        for job in snap.get('jobs') or []:
            for u in job.get('units') or []:
                now[(job.get('id'), u.get('slot'))] = u.get('state')
        if any(prev.get(k) == 'handoff' and v != 'handoff' for k, v in now.items()):
            world.clear_drop_zone()
        prev = now


def hook_jetbot(world):
    """젯봇 코드 파일은 그대로 두고, 젯봇 화면에서 한 설정을 가상 세계가 따라가게 함수 몇 개를 감싼다.
    (실물에서 사람이 손으로 하던 일: 로봇을 출발 칸에 올려 두기, 블록 놓기, 테두리 등록 때 놓기 칸으로 옮기기)"""
    import controller as C
    import hardware as H
    box = {}

    orig_init = C.MissionController.__init__
    def init(self, *a, **k):
        orig_init(self, *a, **k)
        box['ctl'] = self
        try:   # 시뮬레이터를 다시 켜도 저장된 칸별 재고대로 블록을 놓는다
            world.place_cubes(inventory=inventory_of(self.store.snapshot().get('stations') or {}), direction=direction(self))
        except Exception as error:
            world.events.append((time.time(), '블록 배치 실패: ' + str(error)))
    C.MissionController.__init__ = init

    def direction(self):
        return (self.settings or {}).get('physical_heading') or 'clockwise'

    orig_start = C.MissionController.set_start_station
    def set_start_station(self, station):
        orig_start(self, station)
        world.place_robot(station, direction(self), 'start')
    C.MissionController.set_start_station = set_start_station

    orig_cfg = C.MissionController.configure
    def configure(self, stations):
        orig_cfg(self, stations)
        world.place_cubes(inventory=inventory_of(self.store.snapshot().get('stations') or {}), direction=direction(self))
    C.MissionController.configure = configure

    orig_scan = H.JetankRobot.scan_border
    def scan_border(self, progress):
        ctl = box.get('ctl')
        stations = ctl.store.snapshot().get('stations') if ctl else {}
        drop = next((k for k, v in (stations or {}).items() if v.get('role') == 'dropoff'), 'orange')
        before = world.pose()
        world.place_robot(drop, direction(ctl) if ctl else 'clockwise', 'arrival')
        time.sleep(0.5)
        try:
            return orig_scan(self, progress)
        finally:
            world.set_pose(before)
            world.events.append((time.time(), '테두리 등록 끝 · 원래 자리로 되돌림'))
    H.JetankRobot.scan_border = scan_border

    def watch_direction():
        """방향만 바꾸면 사람이 로봇을 제자리에서 돌려 놓는 것처럼 180도 돌린다."""
        last = None
        while True:
            time.sleep(0.5)
            ctl = box.get('ctl')
            if not ctl:
                continue
            d = direction(ctl)
            busy = ctl.worker is not None and ctl.worker.is_alive()
            if last is not None and d != last and not busy:
                x, y, th = world.pose()
                world.set_pose((x, y, th + math.pi))
                world.events.append((time.time(), '방향 변경 · 로봇을 제자리에서 돌려 놓음'))
                world.place_cubes(direction=d, seed=getattr(world, 'cube_seed', None))
            last = d
    threading.Thread(target=watch_direction, daemon=True).start()


def inventory_of(stations):
    return {k: dict(v.get('inventory') or {}) for k, v in stations.items() if v.get('role') == 'pickup'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code', required=True, help='jetank_dispatch 폴더')
    p.add_argument('--world', default=os.path.join(HERE, 'world.json'))
    p.add_argument('--port', type=int, default=8890)
    p.add_argument('--view-port', type=int, default=8899)
    p.add_argument('--central-url', default='')
    p.add_argument('--central-cred', default='')
    args = p.parse_args()

    world = simworld.get_world(args.world)
    view = ThreadingHTTPServer(('127.0.0.1', args.view_port), make_handler(world))
    threading.Thread(target=view.serve_forever, daemon=True).start()
    print('월드 화면 http://127.0.0.1:{}'.format(args.view_port), flush=True)
    if args.central_url and args.central_cred:
        threading.Thread(target=watch_collector, args=(world, args.central_url, args.central_cred), daemon=True).start()

    code = os.path.abspath(args.code)
    os.chdir(code)
    sys.path.insert(0, code)
    hook_jetbot(world)
    sys.argv = [os.path.join(code, 'server.py'), '--hardware', '--host', '127.0.0.1', '--port', str(args.port)]
    runpy.run_path(os.path.join(code, 'server.py'), run_name='__main__')


if __name__ == '__main__':
    main()
