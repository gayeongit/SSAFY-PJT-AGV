"""쌓기 AGV 연결 프로그램 (통합 서버 <-> 쌓기팀 젯봇 앱).

쌓기팀 앱(collector/jetbot/app.py, 기본 포트 8080)의 큐브 옮기기 API를 그대로 사용한다.
  POST /api/place-cube        {color, zone(1~3), layer(1~3)}  -> 202, 뒤에서 창고(=인계 칸)에서 집어 적재
  GET  /api/place-cube/status -> status running/placed/not_found/stopped/cancelled, stage(한글), job_id
  POST /api/place-cube/stop   {job_id}
  POST 요청에는 X-Cube-Control 토큰이 필요하다 (앱 화면 HTML 에 들어 있음, --app-token 으로 직접 줄 수도 있음).

블록 하나 순서:
  서버 후보(인계 칸 블록) -> 수거 예약 -> 인계 칸 사용권·진입 -> 앱에 place-cube
  -> 앱이 '들어 올림' 단계에 오면 collect 보고 -> placed 면 인계 칸 퇴장 + stack 보고
실패(not_found/stopped/cancelled): 서버에 fault 보고(작업 일시정지). 운영자가 현장 확인 후 재개하면
  아직 안 집은 블록은 인계 칸에서 나온 것으로 정리하고 같은 블록을 다시 시도한다.
  이미 집은 뒤 실패하면 복구 기능이 없으므로 '작업 종료 필요'로 계속 막는다.

칸 번호: 서버 slot = 층(0~2)*3 + 열(0~2, 운영 화면 왼쪽부터). 앱 구역 = --zone-order 의 열 번째 값.
  기본 1,2,3 (화면 왼쪽 열 = 구역 1). 실물에서 반대면 --zone-order 3,2,1.
표준 라이브러리만 사용한다.
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from dispatch.client import APIError, Client

LIFT_TEXT = ('큐브를 들어 올렸습니다', '적재 구역으로 이동 중', '요청한 층에 내려놓는 중', '큐브를 놓았습니다')
LIFT_EVENTS = ('lift_verified', 'transport_height_verified', 'seat_verified', 'placement_verified')
LEFT_TEXT = ('적재 구역으로 이동 중', '요청한 층에 내려놓는 중', '큐브를 놓았습니다')
LEFT_EVENTS = ('transport_height_verified', 'seat_verified', 'placement_verified')
FAILED = ('not_found', 'stopped', 'cancelled')


class AppError(Exception):
    pass


class CollectorApp:
    """쌓기팀 젯봇 앱 클라이언트."""

    def __init__(self, url, token=None, timeout=4):
        self.url, self.token, self.fixed_token, self.timeout = url.rstrip('/'), token, bool(token), timeout

    def _open(self, req):
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except (OSError, ValueError) as exc:
            raise AppError('쌓기 앱 연결 안 됨 ({})'.format(exc))

    def load_token(self):
        status, body = self._open(urllib.request.Request(self.url + '/'))
        m = re.search(r"X-Cube-Control['\"]\s*:\s*['\"]([A-Za-z0-9_\-]{8,})['\"]", body.decode('utf-8', 'replace'))
        if status != 200 or not m:
            raise AppError('쌓기 앱 화면에서 제어 토큰을 찾지 못함')
        self.token = m.group(1)

    def status(self):
        status, body = self._open(urllib.request.Request(self.url + '/api/place-cube/status'))
        if status != 200:
            raise AppError('쌓기 앱 상태 조회 실패 ({})'.format(status))
        return json.loads(body.decode('utf-8'))

    def post(self, path, payload):
        if not self.token:
            self.load_token()
        for retry in (0, 1):
            data = json.dumps(payload).encode('utf-8')
            req = urllib.request.Request(self.url + path, data=data, method='POST', headers={
                'Content-Type': 'application/json', 'X-Cube-Control': self.token})
            status, body = self._open(req)
            if status == 403 and not retry and not self.fixed_token:
                self.load_token()          # 앱을 다시 켜면 토큰이 바뀜
                continue
            try:
                reply = json.loads(body.decode('utf-8'))
            except ValueError:
                reply = {}
            return status, reply
        return status, reply


class CollectorBridge:
    def __init__(self, central, app, state_path, zone_order=(1, 2, 3), mode='hardware', exit_at='placed'):
        self.central, self.app, self.path = central, app, Path(state_path)
        self.zone_order, self.mode, self.exit_at = tuple(zone_order), mode, exit_at
        self.state = json.loads(self.path.read_text()) if self.path.exists() else dict(session=None, seq=0, pending=None, cur=None)

    # ---------- 저장 ----------
    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding='utf-8')
        tmp.replace(self.path)

    # ---------- 서버 ----------
    def connect(self):
        if self.state['session'] is None:
            self.state['session'] = self.central.call('/robots/me/session', {})['session']
            self.state['seq'] = 0
            self.save()

    def beat(self, ready, reason):
        self.state['seq'] += 1
        self.save()
        self.central.call('/robots/me/status', dict(session=self.state['session'], seq=self.state['seq'],
                          ready=ready, mode=self.mode, reason=reason), 'PUT')

    def report(self, kind, **fields):
        # 이벤트 ID 는 보내기 전에 저장: 응답을 못 받아도 같은 ID 로 다시 보내 중복 처리 안 됨
        self.state['pending'] = dict(event_id=uuid.uuid4().hex, session=self.state['session'], kind=kind, **fields)
        self.save()
        self.flush()

    def flush(self):
        if self.state['pending']:
            self.central.call('/robots/me/events', self.state['pending'])
            self.state['pending'] = None
            self.save()

    def zone_exit(self, cur):
        if cur.get('token') and not cur.get('exited'):
            try:
                self.central.call('/robots/me/zone/exit', dict(token=cur['token'], exit_confirmed=True))
            except APIError as exc:
                if exc.body.get('error') != 'zone_token':    # 이미 풀린 사용권이면 정리된 것
                    raise
            cur['exited'] = True
            self.save()

    # ---------- 칸 번호 ----------
    def target(self, slot):
        layer, col = divmod(slot, 3)
        return self.zone_order[col], layer + 1

    # ---------- 한 번 돌기 ----------
    def tick(self):
        try:
            st = self.app.status()
            app_ok, why = True, ''
        except AppError as exc:
            st, app_ok, why = None, False, str(exc)
        cur = self.state['cur']
        if app_ok and st.get('busy') and not (cur and cur.get('app_job') == st.get('job_id')):
            app_ok, why = False, '쌓기 앱이 다른 작업 중 (앱 화면에서 직접 실행 중)'
        self.beat(app_ok, why or '쌓기 앱 연결·대기 중')
        self.flush()
        snap = self.central.call('/state')
        job = snap.get('job')
        if cur:
            self.advance(cur, st, job)
            return
        if not app_ok:
            return
        command = self.central.call('/robots/me/commands')
        j, cands = command['job'], [u for u in command['candidates'] if u['state'] == 'handoff']
        if not j or not cands:
            return
        u = cands[0]
        fields = dict(job_id=j['id'], slot=u['slot'], attempt=u['attempt'])
        self.central.call('/robots/me/reserve', fields)
        z = self.central.call('/robots/me/zone/acquire', dict(job_id=j['id']))
        if z['state'] == 'granted':
            self.central.call('/robots/me/zone/enter', dict(token=z['token']))
        zone_n, layer = self.target(u['slot'])
        cur = dict(fields, color=u['color'], zone=zone_n, layer=layer, token=z['token'], app_job=None,
                   collected=False, exited=False, fault=False)
        self.state['cur'] = cur
        self.save()
        code, reply = self.app.post('/api/place-cube', dict(color=u['color'], zone=zone_n, layer=layer))
        if code != 202:
            cur['fault'] = True
            self.save()
            self.central.call('/robots/me/fault', dict(job_id=j['id'], reason='쌓기 앱이 작업을 받지 않음 · '
                              + str(reply.get('error') or reply.get('message') or code)))
            return
        cur['app_job'] = reply.get('job_id')
        self.save()
        print('START slot {} -> 구역 {} {}층 {} (앱 작업 {})'.format(u['slot'], zone_n, layer, u['color'], cur['app_job']), flush=True)

    def advance(self, cur, st, job):
        fields = dict(job_id=cur['job_id'], slot=cur['slot'], attempt=cur['attempt'])
        running = bool(job and job['id'] == cur['job_id'] and job['status'] == 'running')
        gone = not job or job['id'] != cur['job_id'] or job['status'] in ('ended', 'completed')
        mine = bool(st and cur.get('app_job') and st.get('job_id') == cur['app_job'])
        # 운영자 정지·작업 종료면 앱 작업도 멈춤 (상대 쪽 문제로 멈춘 건 지금 블록을 끝까지)
        if mine and st.get('busy') and (gone or (job and job['status'] == 'paused' and str(job.get('reason', '')).startswith('운영자'))):
            self.app.post('/api/place-cube/stop', dict(job_id=cur['app_job']))
        if cur['fault']:
            if gone:                                 # 운영자가 작업을 끝냄 -> 정리
                self.zone_exit(cur)
                self.state['cur'] = None
                self.save()
                return
            if not running:
                return
            if cur['collected']:
                # 집은 뒤 실패: 블록 위치를 알 수 없어 복구 불가 (낙하·보충 기능 없음)
                self.central.call('/robots/me/fault', dict(job_id=cur['job_id'], reason='쌓기 · 블록을 든 뒤 실패 · 작업 종료 필요'))
                return
            # 운영자가 현장 확인 후 재개함 -> 같은 블록 다시 시도
            self.zone_exit(cur)
            self.state['cur'] = None
            self.save()
            print('RETRY slot {}'.format(cur['slot']), flush=True)
            return
        if st is None:
            return                                   # 앱 연결 끊김: 상태는 하트비트로 서버에 알림
        if not mine and cur.get('app_job'):
            st = dict(status='stopped', reason='쌓기 앱이 다시 시작되어 작업 결과를 알 수 없음')
        stage, event = st.get('stage', ''), st.get('event', '')
        if not cur['collected'] and (stage in LIFT_TEXT or event in LIFT_EVENTS or st.get('status') == 'placed'):
            self.report('collect', zone_token=cur['token'], **fields)
            cur['collected'] = True
            self.save()
            print('COLLECT slot {}'.format(cur['slot']), flush=True)
        if self.exit_at == 'transport' and cur['collected'] and (stage in LEFT_TEXT or event in LEFT_EVENTS):
            self.zone_exit(cur)
        if st.get('status') == 'placed':
            self.zone_exit(cur)
            self.report('stack', stable_confirmed=True, **fields)
            self.state['cur'] = None
            self.save()
            print('STACK slot {}'.format(cur['slot']), flush=True)
        elif st.get('status') in FAILED:
            cur['fault'] = True
            self.save()
            # 앱 작업이 끝났으니 인계 칸 사용권을 돌려줌 (서버는 사용권이 남아 있으면 재개를 막음).
            # 실제로 칸이 비었는지는 운영자가 현장을 보고 [재개] 로 확인한다.
            self.zone_exit(cur)
            reason = '쌓기 실패 · {} · 현장 확인 후 재개'.format(st.get('reason') or st.get('code') or st.get('status'))
            if not gone:
                self.central.call('/robots/me/fault', dict(job_id=cur['job_id'], reason=reason))
            else:
                self.zone_exit(cur)
                self.state['cur'] = None
                self.save()
            print('FAIL slot {} {}'.format(cur['slot'], reason), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--url', default='http://127.0.0.1:8900', help='통합 서버 주소')
    p.add_argument('--app', required=True, help='쌓기 앱 주소 (예: http://젯봇IP:8080)')
    p.add_argument('--app-token', help='쌓기 앱 제어 토큰 (없으면 앱 화면에서 읽음)')
    p.add_argument('--data-dir', default=str(Path(__file__).parent / 'data'))
    p.add_argument('--zone-order', default='1,2,3', help='운영 화면 왼쪽·가운데·오른쪽 열에 해당하는 앱 구역 번호')
    p.add_argument('--mode', choices=('hardware', 'simulation'), default='hardware')
    p.add_argument('--exit-at', choices=('placed', 'transport'), default='placed',
                   help='인계 칸에서 나왔다고 알리는 시점: 적재 완료(기본) 또는 적재 구역으로 이동 시작')
    p.add_argument('--interval', type=float, default=1.0)
    args = p.parse_args()
    order = tuple(int(x) for x in args.zone_order.split(','))
    if sorted(order) != [1, 2, 3]:
        p.error('--zone-order 는 1,2,3 의 순서여야 합니다')
    data = Path(args.data_dir)
    keys = json.loads((data / 'credentials.json').read_text())
    bridge = CollectorBridge(Client(args.url, keys['collector']), CollectorApp(args.app, args.app_token),
                             data / 'collector-bridge.json', order, args.mode, args.exit_at)
    bridge.connect()
    print('collector bridge: 서버 {} <-> 쌓기 앱 {} (구역 순서 {})'.format(args.url, args.app, args.zone_order), flush=True)
    while True:
        try:
            bridge.tick()
        except APIError as exc:
            print('WAIT ' + str(exc), flush=True)
        except AppError as exc:
            print('APP ' + str(exc), flush=True)
        except (OSError, ValueError) as exc:
            print('NETWORK/STATE ' + str(exc), flush=True)
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
