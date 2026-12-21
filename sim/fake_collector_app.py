# -*- coding: utf-8 -*-
"""가짜 쌓기 앱: 쌓기팀 젯봇 앱(collector/jetbot/app.py)의 큐브 옮기기 API 를 흉내 낸다.

실제 연결 프로그램(central/agv-central/collector_bridge.py)이 이 앱에 붙어서, 실물과 같은 방식으로 동작한다.
  GET  /                        화면 (제어 토큰이 실제 앱과 같은 모양으로 들어 있음)
  POST /api/place-cube          {color, zone, layer} -> 202 (뒤에서 단계 진행)
  GET  /api/place-cube/status   status/busy/job_id/stage/reason
  POST /api/place-cube/stop     {job_id}
쌓기 측 상태는 control.json 의 "collector" 값 (월드 화면에서 바꿈):
  normal  : 단계마다 약 2초, 한 블록 약 14초 (공급보다 빠름)
  hold    : 앱은 응답하지만 첫 단계에서 멈춰 있음 -> '쌓기 측이 늦게 가져감'
  offline : 모든 요청에 503 -> 연결 프로그램이 '쌓기 앱 연결 안 됨' 으로 보고
  fail    : 다음 작업 1개를 색을 찾은 뒤 not_found 로 실패시키고 normal 로 돌아감
"""
import argparse
import json
import secrets
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

STAGES = ['창고 주시를 시작합니다', '창고에서 선택한 색을 찾는 중', '선택한 색을 찾았습니다', '큐브를 집는 중',
          '큐브를 들어 올렸습니다', '적재 구역으로 이동 중', '요청한 층에 내려놓는 중', '큐브를 놓았습니다']


class Jobs:
    def __init__(self, control, step_s):
        self.control, self.step_s = control, step_s
        self.lock = threading.Lock()
        self.state = dict(status='idle', busy=False)
        self.cancel = threading.Event()

    def mode(self):
        try:
            return json.load(open(self.control, encoding='utf-8')).get('collector', 'normal')
        except Exception:
            return 'normal'

    def set_mode(self, value):
        try:
            data = json.load(open(self.control, encoding='utf-8'))
        except Exception:
            data = {}
        data['collector'] = value
        json.dump(data, open(self.control, 'w', encoding='utf-8'))

    def status(self):
        with self.lock:
            return dict(self.state)

    def start(self, payload):
        if set(payload) != {'color', 'zone', 'layer'}:
            raise ValueError('색·적재 구역·층만 지정해 주세요.')
        if payload['zone'] not in (1, 2, 3) or payload['layer'] not in (1, 2, 3):
            raise ValueError('구역과 층은 1~3 중에서 선택하세요.')
        with self.lock:
            if self.state['busy']:
                raise RuntimeError('이미 큐브를 옮기는 중입니다.')
            fail = self.mode() == 'fail'
            self.state = dict(status='running', busy=True, job_id=uuid.uuid4().hex[:12], stage=STAGES[0], **payload)
            self.cancel.clear()
        if fail:
            self.set_mode('normal')
        threading.Thread(target=self.run, args=(fail,), daemon=True).start()
        print('START', payload, 'fail' if fail else '', flush=True)
        return self.status()

    def run(self, fail):
        for i, stage in enumerate(STAGES):
            while self.mode() == 'hold' and i == 0 and not self.cancel.is_set():
                time.sleep(0.5)
            if self.cancel.wait(self.step_s):
                with self.lock:
                    self.state.update(status='cancelled', busy=False, reason='큐브 옮기기를 멈췄습니다.')
                return
            with self.lock:
                self.state['stage'] = stage
            if fail and stage == '선택한 색을 찾았습니다':
                with self.lock:
                    self.state.update(status='not_found', busy=False, code='COLOR_NOT_FOUND',
                                      reason='창고에서 선택한 색의 큐브를 찾지 못했습니다. (시뮬레이터 실패 설정)')
                print('FAIL not_found', flush=True)
                return
        with self.lock:
            self.state.update(status='placed', busy=False)
        print('PLACED', flush=True)

    def stop(self, payload):
        with self.lock:
            if self.state.get('busy'):
                if (payload or {}).get('job_id', self.state['job_id']) != self.state['job_id']:
                    raise RuntimeError('이전 작업의 정지 요청입니다.')
                self.state.update(status='stopping', stage='큐브 옮기기를 멈추는 중')
                self.cancel.set()
            return dict(self.state)


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def make_handler(jobs, token):
    page = ("<!doctype html><meta charset=utf-8><title>가짜 쌓기 앱</title>"
            "<h3>가짜 쌓기 앱 (시뮬레이터)</h3><pre id=s></pre><script>"
            "const options={}; options.headers = {'Content-Type':'application/json','X-Cube-Control':'" + token + "'};"
            "setInterval(async()=>{document.getElementById('s').textContent="
            "JSON.stringify(await (await fetch('/api/place-cube/status')).json(),null,1)},1000)</script>").encode('utf-8')

    class H(BaseHTTPRequestHandler):
        def send(self, code, body, ctype='application/json; charset=utf-8'):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def js(self, code, data):
            self.send(code, json.dumps(data, ensure_ascii=False).encode('utf-8'))

        def offline(self):
            if jobs.mode() == 'offline':
                self.js(503, {'error': '쌓기 앱 응답 없음 (시뮬레이터 통신 끊김 설정)'})
                return True
            return False

        def do_GET(self):
            if self.offline():
                return
            path = self.path.split('?')[0]
            if path in ('/', '/index.html'):
                self.send(200, page, 'text/html; charset=utf-8')
            elif path == '/api/place-cube/status':
                self.js(200, jobs.status())
            else:
                self.js(404, {'error': '지원하지 않는 API입니다.'})

        def do_POST(self):
            if self.offline():
                return
            if self.path not in ('/api/place-cube', '/api/place-cube/stop'):
                self.js(404, {'error': '지원하지 않는 API입니다.'})
                return
            if not secrets.compare_digest(self.headers.get('X-Cube-Control', ''), token):
                self.js(403, {'error': '웹 화면을 새로 고침한 뒤 다시 시도하세요.'})
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
                if self.path.endswith('/stop'):
                    self.js(200, jobs.stop(payload))
                else:
                    self.js(202, jobs.start(payload))
            except ValueError as exc:
                self.js(400, {'error': str(exc)})
            except RuntimeError as exc:
                self.js(409, {'error': str(exc)})

        def log_message(self, *a):
            pass
    return H


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8081)
    p.add_argument('--control', required=True)
    p.add_argument('--step', type=float, default=2.0, help='단계 하나 걸리는 시간(초)')
    args = p.parse_args()
    jobs = Jobs(args.control, args.step)
    token = secrets.token_urlsafe(24)
    print('fake collector app on :{}'.format(args.port), flush=True)
    Server(('127.0.0.1', args.port), make_handler(jobs, token)).serve_forever()


if __name__ == '__main__':
    main()
