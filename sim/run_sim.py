# -*- coding: utf-8 -*-
"""통합 시뮬레이터 실행기.
  1) 젯봇 서버 (실제 jetank_dispatch 코드, 가상 바퀴·서보·카메라)  :8890
     + 월드 화면                                                     :8899
  2) 라즈베리파이 중앙 서버 (실제 agv-central 코드)                  :8900
  3) 젯봇 연결 프로그램 (실제 jetbot_supplier.py)
  4) 쌓기 연결 프로그램(실제 collector_bridge.py) + 가짜 쌓기 앱(fake_collector_app.py, :8081)
로그는 sim/logs, 젯봇 주행 사진·기록은 실물과 같은 supplier/jetank_dispatch/data 에 저장."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser

SIM = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SIM)
JET = os.path.join(ROOT, 'supplier', 'jetank_dispatch')   # 저장소의 실제 젯봇 코드
PI = os.path.join(ROOT, 'central', 'agv-central')         # 저장소의 실제 통합 서버 코드
PI_DATA = os.path.join(PI, 'data', 'sim')
LOGS = os.path.join(SIM, 'logs')
CONTROL = os.path.join(LOGS, 'control.json')
STOP = os.path.join(LOGS, 'stop.flag')   # 이 파일이 생기면 전체 종료 (시나리오 실행기용)
PY = sys.executable


def say(msg):
    print(msg, flush=True)


def http(url, body=None, key=None, timeout=10):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode('utf-8'),
                                 headers=headers, method='GET' if body is None else 'POST')
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as error:
        try:
            return dict(error=json.load(error).get('error') or str(error.code))
        except Exception:
            return dict(error=str(error.code))


def wait_http(url, seconds):
    end = time.time() + seconds
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except urllib.error.HTTPError:
            return True
        except Exception:
            time.sleep(0.5)
    return False


def auto_setup(world_cfg, key):
    """실물에서 화면으로 하던 준비를 자동으로: 방향 · 출발 칸 · 칸 역할/재고 · 초기화 + 테두리 등록."""
    base = 'http://127.0.0.1:8890'
    start = dict(world_cfg['start'], **world_cfg.get('auto_setup', {}))
    steps = [
        ('방향', '/api/direction', {'direction': start['direction']}),
        ('출발 칸', '/api/start-station', {'station': start['station']}),
    ]
    inv = {c: {'role': 'pickup', 'inventory': {'red': 0, 'blue': 0, 'green': 0}}
           for c in ('red', 'blue', 'purple', 'green', 'orange', 'yellow')}
    inv[start['station']]['role'] = 'dropoff'
    for station, colors in start.get('inventory', {}).items():
        if station in inv and station != start['station']:
            inv[station]['inventory'].update(colors)
    steps.append(('칸 역할·재고', '/api/configure', {'stations': inv}))
    if start.get('place_slots'):
        steps.append(('놓기 자리 수 {}칸'.format(start['place_slots']), '/api/place-slots', {'slots': start['place_slots']}))
    for name, path, body in steps:
        r = http(base + path, body, key)
        say('  - {}: {}'.format(name, r.get('error') or '완료'))
    say('  - 초기화 + 검은 테두리 자동 등록 (가상 카메라로 실제 코드가 찾음)...')
    r = http(base + '/api/register-border', {}, key)
    if r.get('error'):
        say('    실패: ' + r['error']); return
    for _ in range(90):
        time.sleep(1)
        s = http(base + '/api/state', key=key)
        m = s.get('marker_registration') or {}
        if m.get('status') and m.get('status') != 'running':
            say('    ' + (m.get('message') or m['status']))
            return
    say('    시간 초과 (젯봇 화면에서 확인하세요)')


# 12/09: 화면 3개를 시뮬레이터 전용 브라우저 창(별도 프로필)으로 열고, 끝낼 때 그 창만 닫는다.
# 평소 쓰는 브라우저 창·탭은 건드리지 않는다. Edge/Chrome 을 못 찾으면 예전처럼 기본 브라우저 탭(끝낼 때 안 닫힘).
BROWSER_PROFILE = os.path.join(LOGS, 'browser')


def find_browser():
    if os.name == 'nt':
        bases = [os.environ.get(k, '') for k in ('ProgramFiles(x86)', 'ProgramFiles', 'LOCALAPPDATA')]
        for rel in (r'Microsoft\Edge\Application\msedge.exe', r'Google\Chrome\Application\chrome.exe'):
            for b in bases:
                if b and os.path.exists(os.path.join(b, rel)):
                    return os.path.join(b, rel)
        return None
    for name in ('microsoft-edge', 'google-chrome', 'chromium', 'chromium-browser'):
        path = shutil.which(name)
        if path:
            return path
    return None


def close_browser():
    # 전용 프로필로 뜬 브라우저만 닫는다: 먼저 창 닫기(정상 종료) -> 3초 뒤 남은 것 강제 종료
    if os.name == 'nt':
        ps = ("$p = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*" + BROWSER_PROFILE + "*' };"
              "$p | Where-Object { $_.CommandLine -notlike '*--type=*' } | ForEach-Object { (Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue).CloseMainWindow() | Out-Null };"
              "Start-Sleep -Seconds 3;"
              "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*" + BROWSER_PROFILE + "*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }")
        subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, timeout=20)
    else:
        subprocess.run(['pkill', '-f', BROWSER_PROFILE], capture_output=True)


def open_pages(urls):
    exe = find_browser()
    if not exe:
        for url in urls:
            webbrowser.open(url)
        say('[알림] Edge/Chrome 을 못 찾아 기본 브라우저로 열었습니다. 끝낼 때 탭은 직접 닫아 주세요.')
        return False
    close_browser()   # 지난번에 안 닫힌 전용 창이 있으면 정리
    os.makedirs(BROWSER_PROFILE, exist_ok=True)
    subprocess.Popen([exe, '--user-data-dir=' + BROWSER_PROFILE, '--new-window', '--no-first-run',
                      '--no-default-browser-check', '--hide-crash-restore-bubble'] + list(urls),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fresh', action='store_true', help='이전 시뮬레이션 기록(상태·키 제외 데이터) 지우고 시작')
    p.add_argument('--auto', action='store_true', help='젯봇 화면 준비(방향·출발 칸·칸 재고·테두리 등록)를 world.json auto_setup 값으로 자동 진행 (시나리오 실행기용)')
    p.add_argument('--no-browser', action='store_true')
    p.add_argument('--old-collector', action='store_true', help='예전 쌓기 시뮬레이터(서버에 직접 보고) 사용')
    p.add_argument('--world', default=os.path.join(SIM, 'world.json'))
    args = p.parse_args()

    if not os.path.isdir(JET) or not os.path.isdir(PI):
        say('[오류] 실제 코드 폴더가 없습니다: {} / {}'.format(JET, PI))
        say('       sim 폴더는 저장소(SSAFY-PJT-AGV) 안에 있어야 합니다.')
        sys.exit(1)
    map_file = json.load(open(args.world, encoding='utf-8'))['map_file']
    if not os.path.exists(os.path.join(SIM, map_file)) and os.path.exists(os.path.join(ROOT, map_file)):
        shutil.copy(os.path.join(ROOT, map_file), SIM)
    if args.fresh:
        say('[준비] 이전 시뮬레이션 상태 지우기')
        for path in (os.path.join(JET, 'data', 'state.sqlite3'), os.path.join(JET, 'data', 'state.sqlite3-wal'),
                     os.path.join(JET, 'data', 'state.sqlite3-shm'), os.path.join(JET, 'data', 'settings.json'),
                     os.path.join(JET, 'data', 'border-profiles.json')):
            if os.path.exists(path):
                os.remove(path)
        shutil.rmtree(PI_DATA, ignore_errors=True)
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(PI_DATA, exist_ok=True)
    world_cfg = json.load(open(args.world, encoding='utf-8'))
    json.dump({'collector': 'normal', 'bridge': 'on'}, open(CONTROL, 'w', encoding='utf-8'))
    if os.path.exists(STOP):
        os.remove(STOP)
    try:
        import signal
        signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    except Exception:
        pass
    stamp = time.strftime('%m%d_%H%M%S')
    procs = []

    def start(name, cmd, cwd):
        log = open(os.path.join(LOGS, '{}_{}.log'.format(stamp, name)), 'a', encoding='utf-8')
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        procs.append((name, subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)))
        say('[실행] {}'.format(name))

    start('pi_central', [PY, 'server.py', '--host', '127.0.0.1', '--port', '8900', '--data-dir', PI_DATA], PI)
    start('jetbot', [PY, os.path.join(SIM, 'sim_jetbot.py'), '--code', JET, '--world', args.world,
                     '--central-url', 'http://127.0.0.1:8900', '--central-cred', os.path.join(PI_DATA, 'credentials.json')], SIM)
    ok = wait_http('http://127.0.0.1:8890/', 30) and wait_http('http://127.0.0.1:8900/health', 30)
    if not ok:
        say('[오류] 서버가 30초 안에 뜨지 않았습니다. sim\\logs 폴더의 최신 로그를 확인하세요.')
    jet_key_file = os.path.join(JET, 'data', 'admin-key.txt')
    jet_key = open(jet_key_file, encoding='ascii').read().strip()
    shutil.copy(jet_key_file, os.path.join(PI_DATA, 'jetbot-key.txt'))
    creds = json.load(open(os.path.join(PI_DATA, 'credentials.json'), encoding='utf-8'))

    if args.auto:
        say('[자동 준비] 실물에서 화면으로 하던 준비 단계')
        auto_setup(world_cfg, jet_key)

    bridge_cmd = [PY, 'jetbot_supplier.py', '--data-dir', PI_DATA, '--destination', world_cfg['start']['station'],
                            '--jetbot-url', 'http://127.0.0.1:8890', '--central-url', 'http://127.0.0.1:8900',
                            '--jetbot-key-file', os.path.join(PI_DATA, 'jetbot-key.txt')]
    start('jetbot_bridge', bridge_cmd, PI)
    if args.old_collector:
        start('collector_sim', [PY, os.path.join(SIM, 'sim_collector.py'), '--pi', PI, '--url', 'http://127.0.0.1:8900',
                                '--data-dir', PI_DATA, '--control', CONTROL], SIM)
    else:
        # 12/07: 실물과 같은 구성 = 실제 쌓기 연결 프로그램 + 가짜 쌓기 앱 (쌓기팀 앱의 place-cube API 흉내)
        start('collector_app', [PY, os.path.join(SIM, 'fake_collector_app.py'), '--port', '8081', '--control', CONTROL], SIM)
        wait_http('http://127.0.0.1:8081/', 10)
        start('collector_bridge', [PY, 'collector_bridge.py', '--url', 'http://127.0.0.1:8900', '--app', 'http://127.0.0.1:8081',
                                   '--data-dir', PI_DATA], PI)

    keys = ('젯봇 관리 화면  http://127.0.0.1:8890   관리자 키: {}\n'
            '라즈베리파이 운영 화면  http://127.0.0.1:8900   운영자 키: {}\n'
            '운영 기록 확인  http://127.0.0.1:8900/records   (운영자 키 그대로)\n'
            '월드 화면  http://127.0.0.1:8899   (키 없음)\n').format(jet_key, creds['operator'])
    open(os.path.join(LOGS, '접속키.txt'), 'w', encoding='utf-8').write(keys)
    json.dump({'jetbot': jet_key, 'operator': creds['operator']}, open(os.path.join(LOGS, 'keys.json'), 'w', encoding='utf-8'))
    say('')
    say('=' * 70)
    say(keys)
    say('주행 사진·기록: ' + os.path.join(JET, 'data', 'drive'))
    say('프로그램 로그: ' + LOGS)
    say('끝내려면 이 창에서 Ctrl+C')
    say('=' * 70)
    own_browser = False
    if not args.no_browser:
        own_browser = open_pages(('http://127.0.0.1:8899', 'http://127.0.0.1:8890', 'http://127.0.0.1:8900'))
    try:
        while True:
            time.sleep(1)
            if os.path.exists(STOP):
                os.remove(STOP)
                break
            try:
                want_bridge = json.load(open(CONTROL, encoding='utf-8')).get('bridge', 'on') == 'on'
            except Exception:
                want_bridge = True
            running = [p for n, p in procs if n == 'jetbot_bridge']
            if not want_bridge and running:
                say('[테스트] 연결 프로그램 끄기')
                running[0].terminate(); running[0].wait(5)
                procs[:] = [(n, p) for n, p in procs if n != 'jetbot_bridge']
            elif want_bridge and not running:
                say('[테스트] 연결 프로그램 다시 켜기')
                start('jetbot_bridge', bridge_cmd, PI)
            for name, proc in procs:
                if proc.poll() is not None:
                    say('[경고] {} 이(가) 종료됨 (코드 {}). sim\\logs 의 {}_{}.log 확인'.format(name, proc.returncode, stamp, name))
                    procs.remove((name, proc))
                    if name == 'jetbot_bridge':
                        json.dump(dict(json.load(open(CONTROL, encoding='utf-8')), bridge='off'), open(CONTROL, 'w', encoding='utf-8'))
                    break
    except KeyboardInterrupt:
        say('종료 중...')
    finally:
        if own_browser:
            say('시뮬레이터 화면 창 닫는 중...')
            try:
                close_browser()
            except Exception as e:
                say('[알림] 화면 창을 못 닫았습니다: {}'.format(e))
        for name, proc in procs:
            proc.terminate()
        for name, proc in procs:
            try:
                proc.wait(5)
            except Exception:
                proc.kill()


if __name__ == '__main__':
    main()
