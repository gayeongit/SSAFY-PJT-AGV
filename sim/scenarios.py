# -*- coding: utf-8 -*-
"""통합 시나리오 자동 실행기. 매 시나리오마다 시뮬레이터 전체를 새로 켜고(run_sim.py --fresh),
라즈베리파이 운영 화면에서 사람이 하던 조작(요청 등록·시작·재개)을 API 로 똑같이 한 뒤 결과를 판정한다.
사용: py scenarios.py            (전부)
      py scenarios.py S3 S6      (골라서)
결과: sim/logs/scenarios_<시각>.md"""
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid

SIM = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SIM)
PI_DATA = os.path.join(ROOT, 'central', 'agv-central', 'data', 'sim')
JET_KEY = os.path.join(ROOT, 'supplier', 'jetank_dispatch', 'data', 'admin-key.txt')
OUT = []


def say(text=''):
    print(text, flush=True)
    OUT.append(text)


def call(url, body=None, key=None, headers=None, timeout=10):
    h = {'Content-Type': 'application/json'}
    if key:
        h['Authorization'] = 'Bearer ' + key
    h.update(headers or {})
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode('utf-8'), headers=h,
                                 method='GET' if body is None else 'POST')
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as error:
        try:
            data = json.load(error)
        except Exception:
            data = {}
        return dict(http_error=error.code, message=data.get('message') or data.get('error') or str(error.code))


class Stack:
    def __init__(self):
        self.proc = None

    def up(self):
        log = open(os.path.join(SIM, 'logs', 'scenario_stack.log'), 'a', encoding='utf-8')
        self.proc = subprocess.Popen([sys.executable, os.path.join(SIM, 'run_sim.py'), '--fresh', '--no-browser', '--auto'],
                                     cwd=SIM, stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, PYTHONIOENCODING='utf-8'))
        end = time.time() + 120
        while time.time() < end:
            time.sleep(2)
            try:
                keys = json.load(open(os.path.join(SIM, 'logs', 'keys.json'), encoding='utf-8'))
                if os.path.getmtime(os.path.join(SIM, 'logs', 'keys.json')) > self.started:
                    self.op, self.jk = keys['operator'], keys['jetbot']
                    break
            except Exception:
                pass
        time.sleep(4)   # 연결 프로그램·쌓기 시뮬레이터 첫 보고

    def down(self):
        if self.proc:
            open(os.path.join(SIM, 'logs', 'stop.flag'), 'w').close()
            try:
                self.proc.wait(25)
            except Exception:
                self.proc.kill()
        # 자식 프로세스까지 정리 (윈도우/리눅스 공통으로 포트가 비워질 때까지 대기)
        for _ in range(20):
            try:
                urllib.request.urlopen('http://127.0.0.1:8900/health', timeout=1)
                time.sleep(1)
            except Exception:
                break

    # ---- 화면 조작과 같은 API ----
    def central(self, path, body=None, headers=None):
        return call('http://127.0.0.1:8900/api/v1' + path, body, self.op, headers)

    def jet(self, path, body=None):
        return call('http://127.0.0.1:8890/api' + path, body, self.jk)

    def world(self, path, body=None):
        return call('http://127.0.0.1:8899/api' + path, body)

    def request(self, layout):
        j = self.central('/requests', {'layout': layout, 'destination': 'orange'}, {'Idempotency-Key': uuid.uuid4().hex})
        if 'http_error' in j:
            say('  작업 시작 실패: ' + j['message'])
            return None
        say('  작업 시작: ' + j.get('status', ''))
        return j['id']

    def job(self, jid):
        snap = self.central('/state')
        return snap, next((j for j in snap.get('jobs', []) if j['id'] == jid), None)

    def resume(self, jid):
        snap, j = self.job(jid)
        r = self.central('/requests/{}/resume'.format(jid), {'version': j['version']})
        return r.get('message') or ('재개됨' if r.get('status') == 'running' else r.get('status'))


class Watch:
    """상태가 바뀔 때만 한 줄씩 기록."""

    def __init__(self, stack, jid):
        self.s, self.jid, self.t0, self.last, self.wseen, self.jseen = stack, jid, time.time(), {}, None, 0

    def poll(self):
        s = self.s
        snap, j = s.job(self.jid)
        local = s.jet('/state')
        w = s.world('/world')
        t = time.time() - self.t0
        if j:
            units = ' '.join('{}{}:{}'.format(u['slot'], u['color'][0], u['state']) for u in j['units'])
            row = '중앙 {} | {} | 구역 {}{} | {}'.format(j['status'], units, snap['zone']['owner'] or '비어있음',
                                                     '(현장확인 필요)' if snap['zone']['review'] else '', j['reason'] or '')
            if row != self.last.get('c'):
                say('  {:4.0f}s {}'.format(t, row)); self.last['c'] = row
        robots = ' '.join('{} {}'.format(r['id'], ('준비' if r['ready'] else '미준비:' + r['reason'][:40])) for r in snap.get('robots', []))
        if robots != self.last.get('r'):
            say('  {:4.0f}s 장비 {}'.format(t, robots)); self.last['r'] = robots
        if 'phase' in local:
            row = '젯봇 {}{}{}'.format(local['phase'], ' 운반중' if local.get('carrying') else '',
                                     ' · ' + local['alert'] if local.get('alert') else '')
            if row != self.last.get('j'):
                say('  {:4.0f}s {}'.format(t, row)); self.last['j'] = row
        if 'events' in w:
            evs = [e['t'] + ' ' + e['msg'] for e in w['events']]
            if self.wseen is None:
                self.wseen = set(evs)
            for e in evs:
                if e not in self.wseen:
                    self.wseen.add(e)
                    if '집게' in e or '치움' in e or '설정' in e:
                        say('  {:4.0f}s 월드 {}'.format(t, e[9:]))
        return snap, j, local, w

    def until(self, cond, seconds, every=2):
        end = time.time() + seconds
        while time.time() < end:
            snap, j, local, w = self.poll()
            if cond(snap, j, local, w):
                return True
            time.sleep(every)
        return False


def done(snap, j, local, w):
    return j and j['status'] in ('completed', 'ended')


def stuck_check(watch, seconds):
    """seconds 동안 아무 진행이 없으면 True (교착)."""
    before = None
    end = time.time() + seconds
    while time.time() < end:
        snap, j, local, w = watch.poll()
        key = (j['status'], tuple(u['state'] for u in j['units']), local.get('phase'))
        if done(snap, j, local, w):
            return False
        if before is None:
            before = key
        elif key != before:
            before, end = key, time.time() + seconds
        time.sleep(2)
    return True


L = lambda *rows: [list(r) for r in rows] + [[None, None, None]] * (3 - len(rows))


def S1(s):
    say('정상 3블록 (2층): 1층 빨강·파랑, 2층 빨강')
    jid = s.request(L(('red', 'blue', None), ('red', None, None)))
    w = Watch(s, jid)
    ok = w.until(done, 420)
    snap, j = s.job(jid)
    return ok and j['status'] == 'completed', '완료' if ok else '시간 초과'


def S2(s):
    say('집기 1회 실패 후 재시도: 빨강 1개, 첫 집기에서 블록이 미끄러짐')
    s.world('/fail-grip', {'count': 1})
    jid = s.request(L(('red', None, None)))
    w = Watch(s, jid)
    ok = w.until(done, 300)
    return ok, '재시도 후 완료' if ok else '완료 못함'


def S3(s):
    say('운반 중 연결 프로그램이 25초 꺼졌다가 다시 켜짐: 빨강 1개')
    jid = s.request(L(('red', None, None)))
    w = Watch(s, jid)
    w.until(lambda sn, j, l, ww: j and any(u['state'] == 'supplier_carry' for u in j['units']), 200)
    s.world('/control', {'bridge': 'off'})
    w.until(lambda *a: False, 25)
    s.world('/control', {'bridge': 'on'})
    return recover_and_finish(s, w, jid)


def S4(s):
    say('블록이 없어 한 바퀴 실패: 빨강 1개 요청, 맵에서 빨강 블록을 모두 치움')
    world = s.world('/world')
    for i in reversed([i for i, c in enumerate(world['cubes']) if c['color'] == 'red']):
        s.world('/remove-cube', {'index': i})
    jid = s.request(L(('red', None, None)))
    w = Watch(s, jid)
    w.until(lambda sn, j, l, ww: j and j['status'] != 'running', 300)
    snap, j = s.job(jid)
    local = s.jet('/state')
    say('  중앙 표시 이유: ' + (j['reason'] or '(없음)'))
    say('  젯봇 실제 이유: ' + str(local.get('alert')))
    right = bool(j['reason']) and ('수거' in j['reason'] or '찾지' in j['reason'] or (local.get('alert') or '#') in j['reason'])
    return right, '이유 일치' if right else '이유가 다름'


def S5(s):
    say('집는 도중 쌓기 측 통신 끊김 (20초 뒤 복구): 빨강 1개')
    jid = s.request(L(('red', None, None)))
    w = Watch(s, jid)
    w.until(lambda sn, j, l, ww: l.get('phase') == 'picking', 200, every=0.5)
    s.world('/control', {'collector': 'offline'})
    w.until(lambda *a: False, 20)
    snap, j, local, ww = w.poll()
    held = any(c['state'] == 'held' for c in ww['cubes']) or any(c['in_drop'] for c in ww['cubes'])
    say('  끊긴 동안 결과: 젯봇 {} · 블록 {}'.format(local.get('phase'), '잡았거나 놓음' if held else '못 잡음'))
    s.world('/control', {'collector': 'normal'})
    ok, msg = recover_and_finish(s, w, jid)
    return ok and held, msg + (' · 집기 동작은 끝까지 마침' if held else ' · 집는 도중 멈춤')


def S6(s):
    say('쌓기 측이 느림 (연결 유지, 150초 동안 수거 안 함): 1층 빨강·파랑')
    s.world('/control', {'collector': 'hold'})
    jid = s.request(L(('red', 'blue', None)))
    w = Watch(s, jid)
    w.until(lambda sn, j, l, ww: j and any(u['state'] == 'handoff' for u in j['units']), 240)
    seen = {'two': False, 'carry': False, 'wait': False}
    def check(sn, j, l, ww):
        states = [u['state'] for u in j['units']] if j else []
        if states.count('handoff') > 1:
            seen['two'] = True
        if 'handoff' in states and 'supplier_carry' in states:
            seen['carry'] = True
        if l.get('phase') == 'waiting_handoff':
            seen['wait'] = True
        return False
    w.until(check, 150)
    # 12/08: 놓은 뒤 바로 다음 블록을 가지러 가고, 인계 칸이 안 비었으면 들고 대기. 인계 칸 블록은 1개까지.
    say('  첫 블록이 놓기 칸에 있는 동안: 두 번째 블록 {} · 놓는 칸에서 {} · 놓기 칸 블록 2개 {}'.format(
        '가지러 감' if seen['carry'] else '안 가지러 감', '들고 대기함' if seen['wait'] else '대기 안 함',
        '있었음' if seen['two'] else '없음'))
    s.world('/control', {'collector': 'normal'})
    ok, msg = recover_and_finish(s, w, jid)
    good = seen['carry'] and seen['wait'] and not seen['two']
    return ok and good, msg + (' · 미리 가져와서 대기' if good else ' · 대기 방식이 다름')


def operator_fix(s, ops):
    """운영자가 화면에 보이는 이유를 보고 할 법한 조치. 한 번에 하나씩 하고 횟수를 센다."""
    snap = s.central('/state')
    sup = next((r for r in snap.get('robots', []) if r['id'] == 'supplier'), {})
    local = s.jet('/state')
    if not sup.get('ready') and '출발' in (sup.get('reason') or '') and local.get('current_station'):
        r = s.jet('/start-station', {'station': local['current_station']})
        ops['젯봇 화면'] += 1
        say('  운영자(젯봇 화면): 출발 칸 {} 적용 · {}'.format(local['current_station'], r.get('error') or '완료'))
        return True
    checks = [k for k, v in (local.get('stations') or {}).items() if v.get('needs_check')]
    if checks and not local.get('busy') and not snap.get('stock', {}).get('trusted', True):
        stations = {k: dict(role=v['role'], inventory=v['inventory']) for k, v in local['stations'].items()}
        r = s.jet('/configure', {'stations': stations})
        ops['젯봇 화면'] += 1
        say('  운영자(젯봇 화면): 칸 재고 확인 후 저장 ({}) · {}'.format(','.join(checks), r.get('error') or '완료'))
        return True
    if local.get('needs_robot_review') and not local.get('busy'):
        ops['막힘'] += 1
        say('  운영자: 젯봇 물건 상태 확인 필요 (실물 확인이 필요한 단계라 자동으로 하지 않음)')
        return False
    return None


def recover_and_finish(s, w, jid, ops=None):
    """멈추면 운영자처럼 이유를 보고 조치 → 중앙 '재개'. 몇 번 손댔는지 센다."""
    ops = ops if ops is not None else {'중앙 재개': 0, '젯봇 화면': 0, '막힘': 0}
    end = time.time() + 480
    tries = 0
    while time.time() < end:
        if w.until(lambda sn, j, l, ww: done(sn, j, l, ww) or (j and j['status'] in ('paused', 'waiting_stock')), 60):
            snap, j = s.job(jid)
            if j['status'] in ('completed', 'ended'):
                return j['status'] == 'completed', '완료 · 운영자 조작 {}'.format(fmt(ops))
            time.sleep(3)
            fixed = operator_fix(s, ops)
            if fixed is False:
                return False, '실물 확인 없이는 진행 불가 · 운영자 조작 {}'.format(fmt(ops))
            if fixed:
                time.sleep(4)
            r = s.resume(jid)
            ops['중앙 재개'] += 1
            say('  운영자(중앙): 재개 → {}'.format(r))
            tries += 1
            if tries >= 5:
                return False, '재개해도 풀리지 않음 (교착): {} · 운영자 조작 {}'.format(r, fmt(ops))
        elif stuck_check(w, 60):
            return False, '진행 없음 (교착) · 운영자 조작 {}'.format(fmt(ops))
    return False, '시간 초과 · 운영자 조작 {}'.format(fmt(ops))


def fmt(ops):
    return ', '.join('{} {}회'.format(k, v) for k, v in ops.items() if v) or '없음'


def S7(s):
    say('실패한 작업을 종료하고 새 작업 시작 (사용자 보고): 빨강 1개 요청이 한 바퀴 실패 → 종료 → 파랑 1개 새 요청')
    s.world('/fail-grip', {'count': 20})
    jid = s.request(L(('red', None, None)))
    w = Watch(s, jid)
    w.until(lambda sn, j, l, ww: j and j['status'] != 'running', 360)
    s.world('/fail-grip', {'count': 0})
    snap, j = s.job(jid)
    r = s.central('/requests/{}/end'.format(jid), {'version': j['version']})
    ops = {'중앙 재개': 0, '젯봇 화면': 0, '막힘': 0, '중앙 시작': 0}
    say('  운영자(중앙): 작업 종료 → ' + (r.get('message') or r.get('status', '')))
    time.sleep(6)
    for attempt in range(5):
        snap = s.central('/state')
        listed = [x['id'][:8] + ':' + x['status'] for x in snap['jobs'] if not x.get('deleted')]
        say('  열린 작업: {} · 시작 막힘 {}'.format(listed or '없음', [b['text'] for b in snap.get('start_blockers', [])] or '없음'))
        j2 = s.central('/requests', {'layout': L(('blue', None, None)), 'destination': 'orange'}, {'Idempotency-Key': uuid.uuid4().hex})
        ops['중앙 시작'] += 1
        if 'http_error' not in j2:
            say('  운영자(중앙): 새 작업 시작 → ' + j2.get('status', ''))
            return recover_and_finish(s, Watch(s, j2['id']), j2['id'], ops)
        say('  운영자(중앙): 새 작업 시작 → ' + j2['message'])
        fixed = operator_fix(s, ops)
        if fixed is False:
            break
        time.sleep(5)
    return False, '새 작업을 시작하지 못함 · 운영자 조작 {}'.format(fmt(ops))


def S8(s):
    say('못 잡는 위치 (월드 블록 위치: 못 잡는 위치 포함): 파랑 1개가 팔이 안 닿는 곳 → 한 바퀴 실패 → 종료 → 빨강 1개 새 작업')
    for seed in range(1, 60):
        w = s.world('/reset-cubes', {'mode': 'unreachable', 'seed': seed})
        if any(c['color'] == 'blue' and c['kind'] == 'unreachable' for c in w.get('cubes', [])):
            break
    say('  블록 배치 번호 {} · 파랑 블록 못 잡는 위치'.format(seed))
    jid = s.request(L(('blue', None, None)))
    w = Watch(s, jid)
    w.until(lambda sn, j, l, ww: j and j['status'] != 'running', 360)
    snap, j = s.job(jid)
    say('  중앙 표시 이유: ' + (j['reason'] or '(없음)')[:160])
    shown = '수거' in (j['reason'] or '')
    s.world('/cube-mode', {'mode': 'basic'})
    r = s.central('/requests/{}/end'.format(jid), {'version': j['version']})
    say('  운영자(중앙): 작업 종료 → ' + (r.get('message') or r.get('status', '')))
    ops = {'중앙 재개': 0, '젯봇 화면': 0, '막힘': 0, '중앙 시작': 0}
    time.sleep(6)
    for attempt in range(5):
        j2 = s.central('/requests', {'layout': L(('red', None, None)), 'destination': 'orange'}, {'Idempotency-Key': uuid.uuid4().hex})
        ops['중앙 시작'] += 1
        if 'http_error' not in j2:
            ok, msg = recover_and_finish(s, Watch(s, j2['id']), j2['id'], ops)
            return ok and shown, ('실패 이유 표시됨 · ' if shown else '실패 이유 안 보임 · ') + msg
        say('  운영자(중앙): 새 작업 시작 → ' + j2['message'])
        if operator_fix(s, ops) is False:
            break
        time.sleep(5)
    return False, '새 작업을 시작하지 못함 · 운영자 조작 {}'.format(fmt(ops))


def S9(s):
    say('쌓기 측 실패 (창고에서 색을 못 찾음) → 현장 확인 후 재개: 빨강 1개')
    s.world('/control', {'collector': 'fail'})
    jid = s.request(L(('red', None, None)))
    w = Watch(s, jid)
    w.until(lambda sn, j, l, ww: j and j['status'] != 'running', 400)
    snap, j = s.job(jid)
    say('  중앙 표시 이유: ' + (j['reason'] or '(없음)'))
    reason_ok = '쌓기 실패' in (j['reason'] or '')
    ok, msg = recover_and_finish(s, w, jid)
    return ok and reason_ok, msg + (' · 쌓기 실패 이유 표시' if reason_ok else ' · 이유가 다름')


def S10(s):
    say('한 바퀴 실패 → 블록 다시 놓고 젯봇 화면에서 이어서 시작 → 중앙도 자동 재개 (12/08): 빨강 1개')
    world = s.world('/world')
    for i in reversed([i for i, c in enumerate(world['cubes']) if c['color'] == 'red']):
        s.world('/remove-cube', {'index': i})
    jid = s.request(L(('red', None, None)))
    w = Watch(s, jid)
    w.until(lambda sn, j, l, ww: j and j['status'] != 'running' and not l.get('busy'), 300)
    s.world('/reset-cubes', {'mode': 'basic', 'seed': 1})
    local = s.jet('/state')
    stations = {k: dict(role=v['role'], inventory=v['inventory']) for k, v in local['stations'].items()}
    say('  운영자(젯봇 화면): 블록 다시 놓고 칸 재고 저장 · ' + (s.jet('/configure', {'stations': stations}).get('error') or '완료'))
    time.sleep(3)
    r = s.jet('/resume', {})
    say('  운영자(젯봇 화면): 멈춘 작업 이어서 시작 · ' + (r.get('error') or '완료'))
    resumed = w.until(lambda sn, j, l, ww: j and j['status'] == 'running', 30, every=1)
    say('  중앙 자동 재개: ' + ('됨' if resumed else '안 됨'))
    ok = w.until(done, 400)
    snap, j = s.job(jid)
    ok = ok and j['status'] == 'completed'
    return ok and resumed, ('완료' if ok else '완료 못함') + (' · 중앙 재개 버튼 없이 진행' if resumed else ' · 중앙이 멈춤 상태로 남음')


ALL = dict(S1=S1, S2=S2, S3=S3, S4=S4, S5=S5, S6=S6, S7=S7, S8=S8, S9=S9, S10=S10)


def main():
    names = sys.argv[1:] or list(ALL)
    os.makedirs(os.path.join(SIM, 'logs'), exist_ok=True)
    results = []
    for name in names:
        say('')
        say('## ' + name)
        s = Stack()
        s.started = time.time()
        try:
            s.up()
            ok, msg = ALL[name](s)
        except Exception as error:
            ok, msg = False, '실행 오류: {}'.format(error)
        finally:
            s.down()
        say('  => {} {}'.format('통과' if ok else '실패', msg))
        results.append((name, ok, msg))
    say('')
    say('| 시나리오 | 결과 |')
    say('|---|---|')
    for name, ok, msg in results:
        say('| {} | {} {} |'.format(name, '통과' if ok else '**실패**', msg))
    path = os.path.join(SIM, 'logs', 'scenarios_{}.md'.format(time.strftime('%m%d_%H%M%S')))
    open(path, 'w', encoding='utf-8').write('\n'.join(OUT))
    print('결과 저장: ' + path)


if __name__ == '__main__':
    main()
