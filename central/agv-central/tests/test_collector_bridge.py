"""쌓기 연결 프로그램(collector_bridge) 테스트: 실제 서버 앱 + 모의 공급 + 가짜 쌓기 앱."""
from fastapi.testclient import TestClient

from collector_bridge import CollectorApp, CollectorBridge
from dispatch.app import create_app
from dispatch.client import APIError
from simulator import Simulator


class API:
    def __init__(self, c, role):
        self.c, self.role = c, role

    def call(self, path, body=None, method=None):
        r = self.c.request(method or ('GET' if body is None else 'POST'), '/api/v1' + path, json=body,
                           headers={'Authorization': 'Bearer ' + self.role})
        if r.status_code >= 400:
            raise APIError(r.status_code, r.json())
        return r.json()


class FakeApp:
    """쌓기팀 앱의 place-cube API 흉내 (status / post)."""
    STAGES = ['창고 주시를 시작합니다', '선택한 색을 찾았습니다', '큐브를 집는 중', '큐브를 들어 올렸습니다',
              '적재 구역으로 이동 중', '요청한 층에 내려놓는 중', '큐브를 놓았습니다']

    def __init__(self):
        self.st, self.starts, self.stops, self.plan = dict(status='idle', busy=False), [], [], []

    def status(self):
        return dict(self.st)

    def post(self, path, payload):
        if path == '/api/place-cube':
            if self.st['busy']:
                return 409, dict(error='이미 큐브를 옮기는 중입니다.')
            self.starts.append(dict(payload))
            self.st = dict(status='running', busy=True, job_id='app%d' % len(self.starts), stage=self.STAGES[0], **payload)
            return 202, dict(self.st)
        if path == '/api/place-cube/stop':
            self.stops.append(payload)
            self.st.update(status='cancelled', busy=False)
            return 200, dict(self.st)
        return 404, {}

    def step(self, to=None):
        """다음 단계로 (to='placed'/'not_found' 등으로 끝낼 수 있음)."""
        if not self.st['busy']:
            return
        if to:
            self.st.update(status=to, busy=False, reason='테스트 ' + to)
            return
        i = self.STAGES.index(self.st['stage'])
        if i + 1 < len(self.STAGES):
            self.st['stage'] = self.STAGES[i + 1]
        else:
            self.st.update(status='placed', busy=False)


def setup(tmp_path, layout, order=(1, 2, 3)):
    now = [1000]
    app = create_app(tmp_path, tokens={x: x for x in ('operator', 'supplier', 'collector')}, clock=lambda: now[0])
    c = TestClient(app)
    sup = Simulator(API(c, 'supplier'), 'supplier', tmp_path / 'sup.json')
    sup.connect()
    s = app.state.store
    s.supplier_config({'destination': 'handoff-orange'})
    s.stock_update('supplier', dict(counts=dict(red=3, blue=3, green=2), needs_check=False,
                                    session=sup.state['session'], seq=sup.state['seq'] + 1))
    fake = FakeApp()
    br = CollectorBridge(API(c, 'collector'), fake, tmp_path / 'bridge.json', order)
    br.connect()
    br.tick()
    jid = s.create_job(dict(destination='handoff-orange', layout=layout), 'collector-bridge-test-' + str(order))['id']
    return now, s, sup, br, fake, jid


def run(now, s, sup, br, fake, jid, n=200, finish=None):
    for _ in range(n):
        for t in (sup.tick, br.tick):          # 실제 프로그램처럼 '대기' 응답은 넘어감
            try:
                t()
            except APIError:
                pass
            now[0] += 1
        fake.step(finish(fake) if finish else None)
        snap = s.snapshot()['job']
        if snap['id'] == jid and snap['status'] in ('completed', 'paused', 'ended'):
            return snap
    return s.snapshot()['job']


LAYOUT = [['red', None, 'blue'], [None, None, 'green'], [None] * 3]


def test_full_job_and_zone_mapping(tmp_path):
    now, s, sup, br, fake, jid = setup(tmp_path, LAYOUT)
    j = run(now, s, sup, br, fake, jid)
    assert j['status'] == 'completed' and j['placed'] == 3
    # 왼쪽 열 = 구역 1, 오른쪽 열 = 구역 3, 1층부터
    assert fake.starts == [dict(color='red', zone=1, layer=1), dict(color='blue', zone=3, layer=1),
                           dict(color='green', zone=3, layer=2)]
    assert s.snapshot()['zone']['owner'] is None


def test_zone_order_reversed(tmp_path):
    now, s, sup, br, fake, jid = setup(tmp_path, [['red', None, None], [None] * 3, [None] * 3], order=(3, 2, 1))
    j = run(now, s, sup, br, fake, jid)
    assert j['status'] == 'completed' and fake.starts == [dict(color='red', zone=3, layer=1)]


def test_failure_before_lift_pauses_then_retries_same_block(tmp_path):
    now, s, sup, br, fake, jid = setup(tmp_path, [['red', None, None], [None] * 3, [None] * 3])
    j = run(now, s, sup, br, fake, jid, finish=lambda f: 'not_found' if f.st.get('stage') == '선택한 색을 찾았습니다' else None)
    assert j['status'] == 'paused' and '쌓기 실패' in j['reason']
    assert [u['state'] for u in j['units']] == ['handoff']           # 아직 안 집음
    s.operator(jid, 'resume', dict(version=j['version']))           # 운영자 현장 확인 후 재개
    j = run(now, s, sup, br, fake, jid)
    assert j['status'] == 'completed' and len(fake.starts) == 2 and fake.starts[0] == fake.starts[1]


def test_failure_after_lift_needs_end(tmp_path):
    now, s, sup, br, fake, jid = setup(tmp_path, [['red', None, None], [None] * 3, [None] * 3])
    j = run(now, s, sup, br, fake, jid, finish=lambda f: 'stopped' if f.st.get('stage') == '적재 구역으로 이동 중' else None)
    assert j['status'] == 'paused' and [u['state'] for u in j['units']] == ['collector_carry']
    s.operator(jid, 'resume', dict(version=j['version']))
    for _ in range(3):
        br.tick()
    j = s.snapshot()['job']
    assert j['status'] == 'paused' and '작업 종료 필요' in j['reason'] and len(fake.starts) == 1
    s.operator(jid, 'end', dict(version=j['version']))           # 운영자 종료 -> 연결 프로그램도 정리
    br.tick()
    assert br.state['cur'] is None and s.snapshot()['zone']['owner'] is None


def test_operator_stop_stops_app(tmp_path):
    now, s, sup, br, fake, jid = setup(tmp_path, [['red', None, None], [None] * 3, [None] * 3])
    for _ in range(60):
        for t in (sup.tick, br.tick):
            try:
                t()
            except APIError:
                pass
            now[0] += 1
        if fake.st['busy']:
            break
    assert fake.st['busy']
    j = s.snapshot()['job']
    s.operator(jid, 'pause', dict(version=j['version']))
    br.tick()
    assert fake.stops and not fake.st['busy']


def test_app_offline_is_not_ready(tmp_path):
    now, s, sup, br, fake, jid = setup(tmp_path, [['red', None, None], [None] * 3, [None] * 3])

    def down():
        from collector_bridge import AppError
        raise AppError('쌓기 앱 연결 안 됨 (테스트)')
    fake.status = down
    br.tick()
    r = next(r for r in s.snapshot()['robots'] if r['id'] == 'collector')
    assert not r['ready'] and '연결 안 됨' in r['reason']


def test_token_read_from_app_page(monkeypatch):
    app = CollectorApp('http://x')
    html = b"options.headers = {'Content-Type':'application/json','X-Cube-Control':'AbC_def-123456789'};"
    monkeypatch.setattr(app, '_open', lambda req: (200, html))
    app.load_token()
    assert app.token == 'AbC_def-123456789'
