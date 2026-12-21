"""12/21: operation-records chatbot (read only).

The model never computes or invents numbers. The code sorts the question (route()): a control request gets a
fixed answer with no model call; a records question runs the matching read-only tools here (records.py /
Store.snapshot) and the model only words the answer from those Korean facts. Only a question the code cannot
sort goes to the model with the tools (one it calls, or writes out as JSON text, is run the same way).
No tool can start, stop or change anything. (PJT12: a 1.7B model is weak at choosing tools, so code does that.)

LLM settings, read on every question (so they can change without a restart):
  data/llm.json  {"provider": "ollama"|"openai", "url": "...", "model": "...", "key": "..."}
  or env AGV_LLM_PROVIDER / AGV_LLM_URL / AGV_LLM_MODEL / AGV_LLM_KEY
  default: Ollama on this machine, qwen3:1.7b (the model chosen in the PJT12 comparison).
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

from . import records as rec
from .domain import Conflict

COLORS = dict(red='빨강', blue='파랑', green='초록', purple='보라', orange='주황', yellow='노랑')
ROBOTS = dict(supplier='공급 AGV', collector='적재 AGV', operator='운영자')
STATUS = dict(running='진행 중', paused='멈춤', completed='완료', ended='종료')
PICK = dict(picked='성공', not_found='블록 못 찾음', missed='못 집음', no_distance='거리 계산 불가',
            out_of_reach='팔이 안 닿음', empty='집었는데 빈손', no_stop='집게 확인 실패', interrupted='정지로 중단',
            error='오류', lap_fail='한 바퀴 실패')
PAUSE = dict(user_stop='운영자 정지', link_lost='통신 끊김', server_restart='서버 재시작', reconnect='장비 재연결',
             lap_fail='한 바퀴 실패', carrying='블록 든 채 멈춤', stock_shortage='재고 부족',
             stock_unknown='재고 확인 필요', not_ready='준비 해제', robot_error='로봇 오류', other='기타')
PERIODS = dict(today='오늘', hour='최근 1시간', all='전체')

GUIDE = {
    '실행 순서': '1) 젯봇 시계를 맞추고 젯봇 서버를 켠다. 2) 라즈베리파이 중앙 서버를 켠다. 3) LCD 앱을 켠다. '
             '4) 젯봇 화면에서 칸별 재고 저장, 출발 칸 적용, 방향 선택, 자세 초기화를 한다. 5) 운영 화면에서 작업을 등록하고 시작한다.',
    '멈춤 후 재개': '운영 화면이나 젯봇 화면에 멈춘 이유가 나온다. 블록 위치와 재고를 확인하고, 확인이 필요한 칸은 확인 완료를 누른 뒤 '
               '멈춘 작업 이어서 시작을 누른다. 블록을 든 채 멈췄다면 로봇을 주행선 위에 두고 주행선 확인 후 운반 재개를 누른다.',
    '실패 이유 뜻': '블록 못 찾음: 칸에서 요청한 색 블록을 카메라로 찾지 못함. 팔이 안 닿음: 블록이 팔 최대 거리(약 200mm)보다 멂. '
               '못 집음: 블록은 보였지만 집지 못함. 집었는데 빈손: 집게를 닫았는데 블록이 없음. 조준 실패: 팔을 맞추다 블록을 놓침. '
               '한 바퀴 실패: 한 바퀴를 도는 동안 요청한 블록을 하나도 집지 못함.',
    'QA 지표 뜻': '집기 성공률은 블록 하나를 집으려고 한 횟수 중 집은 비율이다(집기 성공 ÷ 집기 시도, 정지로 중단된 시도 제외). '
               '전체 성공률(작업 완료율)은 등록한 작업이 끝까지 완료된 비율이다(완료 ÷ 끝난 작업). '
               '그래서 집기에 몇 번 실패해도 다시 집어 작업을 끝내면 작업은 완료로 센다. '
               '사람 개입 없이 완료 = 멈춤 없이 완료한 작업 비율. 평균 작업 시간 = 완료한 작업의 시작부터 끝까지 평균.',
}

# 12/21: tuned on qwen3:1.7b (PC Ollama). A softer rule 2 ("only what the results say") and the results put
# before the question made it stop answering "기록에 없습니다" when the facts were there.
SYSTEM = (
    '너는 공급 AGV 운영 기록을 알려 주는 도우미다. 규칙:\n'
    '1. 한국어로 3문장 이내로 답한다.\n'
    '2. 숫자·시각·원인은 [조회 결과]나 도구 결과에 있는 것만 쓴다. 계산하거나 추측하지 않는다.\n'
    '3. 장비 제어(작업 시작·정지·재개)는 할 수 없다. 요청받으면 운영 화면에서 하라고 안내한다.\n'
    '4. 기록·상태·통계·사진·사용법 질문에 [조회 결과]가 없으면 알맞은 도구를 부른다. period를 말하지 않으면 today다.'
)

PERIOD_ARG = {'type': 'string', 'enum': list(PERIODS), 'description': 'today=오늘, hour=최근 1시간, all=전체'}
TOOLS = [
    dict(name='get_status', description='지금 상태: 진행 중인 작업, 공급 AGV 위치·연결, 칸별 재고, 시작을 막는 이유',
         parameters={'type': 'object', 'properties': {}}),
    dict(name='get_jobs', description='작업 기록과 작업 지표: 작업 수, 작업 완료율, 사람 개입 없이 완료, 평균 작업 시간, 최근 작업 목록',
         parameters={'type': 'object', 'properties': {'period': PERIOD_ARG}}),
    dict(name='get_pick_stats', description='집기 기록: 집기 시도·성공 수, 집기 성공률, 칸별 성공률, 실패 이유별 횟수, 최근 실패',
         parameters={'type': 'object', 'properties': {
             'period': PERIOD_ARG,
             'station': {'type': 'string', 'enum': list(COLORS), 'description': '칸 색 (없으면 전체)'}}}),
    dict(name='get_pauses', description='멈춤 기록: 멈춘 횟수, 원인별 횟수, 재개까지 평균 시간, 최근 멈춤',
         parameters={'type': 'object', 'properties': {'period': PERIOD_ARG}}),
    dict(name='get_photos', description='실패 사진: 최근 집기 실패·한 바퀴 실패의 시각, 칸, 이유와 사진',
         parameters={'type': 'object', 'properties': {'period': PERIOD_ARG,
                                                      'count': {'type': 'integer', 'minimum': 1, 'maximum': 3}}}),
    dict(name='get_guide', description='사용 안내: 실행 순서, 멈춤 후 재개 방법, 실패 이유 뜻, QA 지표 뜻',
         parameters={'type': 'object', 'properties': {'topic': {'type': 'string', 'enum': list(GUIDE)}},
                     'required': ['topic']}),
]
TOOL_LABELS = dict(get_status='현재 상태', get_jobs='작업 기록', get_pick_stats='집기 기록', get_pauses='멈춤 기록',
                   get_photos='실패 사진', get_guide='사용 안내')

MAX_ROUNDS = 3          # tool rounds before the model must answer
MAX_TURNS = 8           # earlier messages kept from the conversation


def _pct(v):
    return '-' if v is None else '%.1f%%' % (v * 100)


def _dur(s):
    if s is None:
        return '-'
    return '%.0f초' % s if s < 60 else '%d분 %d초' % (s // 60, round(s % 60))


def _hm(t):
    return time.strftime('%H:%M:%S', time.localtime(t)) if t else '-'


def _since(period, now):
    if period == 'hour':
        return now - 3600
    if period == 'all':
        return None
    lt = time.localtime(now)
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))


def _color(c):
    return COLORS.get(c, c or '-')


def _wanted(row):
    if row.get('color'):
        return _color(row['color'])
    return '/'.join(_color(c) for c in (row.get('wanted') or '').split(',') if c) or '-'


def _pick(code):
    if code and code.startswith('aim_'):
        return '조준 실패(%s)' % code[4:]
    return PICK.get(code, code or '-')


class Tools:
    """The read-only tools. Each returns a short dict of Korean facts (what the model may say)."""

    def __init__(self, store, clock=time.time):
        self.store, self.clock = store, clock
        self.photos = []        # photo groups shown with the answer

    def run(self, name, args):
        fn = getattr(self, name, None) if name in TOOL_LABELS else None
        if fn is None:
            return {'오류': '없는 도구: %s' % name}
        args = args if isinstance(args, dict) else {}
        period = args.get('period') if args.get('period') in PERIODS else 'today'
        try:
            if name == 'get_status':
                return fn()
            if name == 'get_guide':
                return fn(args.get('topic'))
            if name == 'get_pick_stats':
                return fn(period, args.get('station') if args.get('station') in COLORS else None)
            if name == 'get_photos':
                count = args.get('count') if isinstance(args.get('count'), int) else 1
                return fn(period, max(1, min(3, count)))
            return fn(period)
        except Conflict as exc:
            return {'오류': str(exc)}

    def _period(self, period):
        return _since(period, self.clock()), PERIODS[period]

    def get_status(self):
        s = self.store.snapshot()
        job = s['job']
        out = {}
        if job:
            out['작업'] = '%s · 블록 %d개 중 %d개 완료' % (
                STATUS.get(job['status'], job['status']), len(job.get('units') or []),
                sum(u.get('state') == 'placed' for u in job.get('units') or []))
            if job['status'] in ('paused', 'ended') and job.get('reason'):
                out['멈춘 이유'] = job['reason'].split('\n')[0][:120]
        else:
            out['작업'] = '없음'
        for r in s['robots']:
            if r.get('role') not in ROBOTS:
                continue
            where = _color(r.get('station')) + ' 칸' if r.get('station') else '위치 모름'
            out[ROBOTS[r['role']]] = '%s · %s · %s' % ('연결됨' if r['online'] else '연결 끊김',
                                                     '준비됨' if r['ready'] else '준비 안 됨', where)
        stock = s.get('stock') or {}
        counts = stock.get('counts') if isinstance(stock, dict) else None
        if counts:
            out['칸에 남은 블록(색별 재고)'] = ', '.join('%s %d개' % (_color(c), n) for c, n in counts.items())
            out['쓰는 블록 색'] = ', '.join(_color(c) for c in counts)
        if s.get('start_blockers'):
            out['시작을 막는 이유'] = [b.get('text') for b in s['start_blockers'][:3]]
        return out

    def get_jobs(self, period):
        since, label = self._period(period)
        sm = rec.summary(self.store, since)['jobs']
        recent = rec.jobs(self.store, since, limit=5)['jobs']
        ids = [j['id'] for j in rec.jobs(self.store, since, limit=500)['jobs']]
        asked, moved = {}, {}
        with self.store.tx() as db:
            for jid in ids:
                for u in db.execute('SELECT color,state FROM units WHERE job_id=?', (jid,)):
                    asked[u['color']] = asked.get(u['color'], 0) + 1
                    if u['state'] == 'placed':
                        moved[u['color']] = moved.get(u['color'], 0) + 1
        by_count = lambda d: {_color(c): '%d개' % n for c, n in sorted(d.items(), key=lambda kv: -kv[1])} or '없음'
        return {'기간': label, '작업 수': sm['total'], '완료': sm['completed'], '중단': sm['ended'], '진행 중': sm['open'],
                '작업 완료율(전체 성공률)': _pct(sm['completion_rate']), '사람 개입 없이 완료': '%d개 (%s)' % (sm['unattended'], _pct(sm['unattended_rate'])),
                '평균 작업 시간': _dur(sm['avg_duration_s']), '블록당 평균 시간': _dur(sm['avg_block_s']),
                '색별로 옮긴 블록(많은 순)': by_count(moved), '색별로 요청한 블록': by_count(asked),
                '최근 작업': ['%s 시작 · %s · %s · 블록 %d/%d · 멈춤 %d회' % (
                    _hm(j['started']), STATUS.get(j['status'], j['status']), _dur(j['duration_s']), j['placed'],
                    j['blocks'], j['pauses']) for j in recent]}

    def get_pick_stats(self, period, station=None):
        since, label = self._period(period)
        p = rec.picks(self.store, since, station=station, limit=50)
        failed = [r for r in p['rows'] if r['result'] not in ('picked',) + rec.NOT_ATTEMPTS][:3]
        out = {'기간': label, '칸': _color(station) if station else '전체', '집기 시도': p['attempts'], '집기 성공': p['picked'],
               '집기 성공률': _pct(p['rate']), '평균 집기 시간': _dur(p['avg_duration_s']),
               '실패 원인별 횟수': {_pick(k): n for k, n in p['by_reason'].items()} or '실패 없음',
               '최근 실패(시각·칸·찾던 색·원인)': ['%s · %s 칸 · %s · %s' % (_hm(r['ts']), _color(r['station']), _wanted(r),
                                                              _pick(r['reason_code'])) for r in failed] or '없음'}
        if not station:
            out['칸별 성공'] = {_color(k): '%d/%d (%s)' % (v['picked'], v['attempts'], _pct(v['rate']))
                          for k, v in p['by_station'].items()}
        return out

    def get_pauses(self, period):
        since, label = self._period(period)
        p = rec.pauses(self.store, since, limit=3)
        return {'기간': label, '멈춘 횟수': p['count'], '지금 멈춰 있음': p['open'],
                '원인별': {PAUSE.get(k, k): n for k, n in p['by_code'].items()} or '멈춤 없음',
                '재개까지 평균': _dur(p['avg_resume_s']),
                '최근 멈춤': ['%s · %s · %s' % (_hm(r['started']), PAUSE.get(r['reason_code'], r['reason_code']),
                                            _dur(r['duration_s']) if r['duration_s'] is not None else '아직 멈춤')
                          for r in p['rows']] or '없음'}

    def get_photos(self, period, count=1):
        since, label = self._period(period)
        groups = rec.photos(self.store, since, limit=count)['failures']
        self.photos += groups
        if not groups:
            return {'기간': label, '실패 사진': '없음'}
        line = lambda g: '%s · %s 칸 · %s' % (_hm(g['ts']), _color(g.get('station')),
                                             '한 바퀴 실패' if g['kind'] == 'lap_fail' else _pick(g.get('reason_code')))
        out = {'기간': label, '가장 최근 실패': line(groups[0]), '사진': '%d건을 화면에 띄움' % len(groups)}
        if len(groups) > 1:
            out['다른 실패'] = [line(g) for g in groups[1:]]
        return out

    def get_guide(self, topic):
        return {'안내': GUIDE.get(topic) or '안내 주제: ' + ', '.join(GUIDE)}


KO_COLORS = {'빨강': 'red', '빨간': 'red', '파랑': 'blue', '파란': 'blue', '초록': 'green', '보라': 'purple',
             '주황': 'orange', '노랑': 'yellow', '노란': 'yellow'}
CONTROL_ANSWER = '장비 제어(작업 등록·시작·정지·재개)는 할 수 없어요. 운영 화면이나 LCD에서 해 주세요.'
CONTROL = re.compile(r'(시작|정지|멈춰|멈추|중지|재개|취소|이어서|등록|출발|가져와|옮겨|움직여)\S*\s*(해|해줘|해 줘|시켜|하자|해라|해주세요|부탁|좀)')
HOW = ('어떻게', '방법', '뜻', '의미', '뭐야', '무슨', '순서', '알려줘 방법', '달라', '다른', '다르', '차이', '뭐가')


def _has(q, *words):
    return any(w in q for w in words)


NO_DATA_ANSWER = ('기록에서 그 답을 찾지 못했어요. 이렇게 물어보세요: 오늘 집기 성공률, 전체 성공률(작업 완료율), '
                  '실패 원인, 마지막 실패 사진, 몇 번 멈췄는지, 색별로 옮긴 블록, 지금 상태, 멈췄을 때 다시 시작하는 방법.')
SMALL_TALK = ('안녕', '고마', '감사', '반가', '누구', '뭐할수', '뭘할수', '할수있', '도와', '잘가', 'ㅎㅇ', 'hi', 'hello')


def _small_talk(question):
    q = question.replace(' ', '').lower()
    return len(q) <= 20 and _has(q, *SMALL_TALK)


def route(question):
    """Sort a question with keywords. Returns ('control', []), ('tools', [(name, args)]) or ('model', [])."""
    q = question.replace(' ', '')
    # '전체 성공률' means all stations, not all time: only these words widen the period
    period = ('hour' if _has(q, '1시간', '한시간', '방금') else 'today' if '오늘' in q
              else 'all' if _has(q, '전체기간', '전체기록', '지금까지', '누적', '모든기록', '처음부터') else 'today')
    station = next((v for k, v in KO_COLORS.items() if k + '칸' in q or k + '색칸' in q), None)
    how = _has(q, *[h.replace(' ', '') for h in HOW])
    if CONTROL.search(question) and not how and '?' not in question:
        return 'control', []
    if how:
        if _has(q, '켜', '실행', '처음', '시작순서', '준비'):
            return 'tools', [('get_guide', {'topic': '실행 순서'})]
        if _has(q, '재개', '다시', '이어', '멈췄', '멈추면', '정지되'):
            return 'tools', [('get_guide', {'topic': '멈춤 후 재개'})]
        if _has(q, '지표', '성공률', '완료율', '계산', '개입'):
            return 'tools', [('get_guide', {'topic': 'QA 지표 뜻'})]
        if _has(q, '실패', '이유', '못찾', '안닿', '빈손', '조준'):
            return 'tools', [('get_guide', {'topic': '실패 이유 뜻'})]
    calls = []
    if _has(q, '요약', '정리해', '총정리', '어땠'):
        return 'tools', [('get_jobs', {'period': period}), ('get_pick_stats', {'period': period}), ('get_pauses', {'period': period})]
    if '사진' in q:
        calls.append(('get_photos', {'period': period, 'count': 3 if _has(q, '사진들', '전부', '모두', '최근사진') else 1}))
    # 12/21: '성공률' alone is ambiguous (pick success vs. whole jobs): give both, each named
    # '전체 성공률' = whole jobs (작업 완료율), as the team uses it
    vague_rate = '성공률' in q and not _has(q, '집기', '집은', '작업', '전체')
    if (_has(q, '집기', '집은', '집었', '실패', '못집', '못찾', '안닿', '거리', '빈손') or vague_rate) and '완료율' not in q:
        if not calls:
            args = {'period': period}
            if station:
                args['station'] = station
            calls.append(('get_pick_stats', args))
    if vague_rate or _has(q, '옮긴', '운반한', '날랐', '나른', '가져간', '많이옮', '완료율', '작업성공', '전체성공', '작업시간', '평균시간', '걸린시간', '작업수', '몇개', '작업몇', '사람개입', '작업기록',
                          '오늘작업', '작업은'):
        calls.append(('get_jobs', {'period': period}))
    if _has(q, '멈춘', '멈춤', '멈췄', '정지횟수', '재개까지', '끊김', '끊겼'):
        calls.append(('get_pauses', {'period': period}))
    if _has(q, '지금', '현재', '상태', '어디', '재고', '연결', '준비', '가진', '보유', '남은', '남아', '블록색', '무슨색', '어떤색'):
        calls.append(('get_status', {}))
    return ('tools', calls[:3]) if calls else ('model', [])


def settings(data_dir):
    cfg = dict(provider=os.environ.get('AGV_LLM_PROVIDER', 'ollama'),
               url=os.environ.get('AGV_LLM_URL', 'http://127.0.0.1:11434'),
               model=os.environ.get('AGV_LLM_MODEL', 'qwen3:1.7b'),
               key=os.environ.get('AGV_LLM_KEY', ''), timeout=float(os.environ.get('AGV_LLM_TIMEOUT', '90')))
    path = os.path.join(str(data_dir), 'llm.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            cfg.update({k: v for k, v in json.load(f).items() if k in cfg})
    cfg['url'] = cfg['url'].rstrip('/')
    return cfg


class LLMError(Exception):
    pass


def _post(url, body, key, timeout):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    req = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'), headers=headers, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return json.load(res)
    except urllib.error.HTTPError as exc:
        raise LLMError('AI 서버 오류 %d' % exc.code)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise LLMError('AI 서버에 연결할 수 없습니다 (%s)' % getattr(exc, 'reason', exc))


def _strip_think(text):
    text = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S).strip()
    # the model sometimes echoes the prompt's label: "[조회 결과]에 따르면, ..." -> "..."
    return re.sub(r'^\[?조회 결과\]?(에 따르면|에 의하면|를 보면|에서)?[,:]?\s*', '', text).strip()


def _text_calls(text):
    """{"name": "get_jobs", "arguments": {...}} written as text (maybe inside <tool_call> tags) -> calls."""
    calls = []
    for m in re.finditer(r'\{[^{}]*"name"\s*:\s*"(get_[a-z_]+)"[^{}]*(\{[^{}]*\})?[^{}]*\}', text or ''):
        if m.group(1) not in TOOL_LABELS:
            continue
        try:
            args = json.loads(m.group(2)) if m.group(2) else {}
        except ValueError:
            args = {}
        calls.append(dict(id=None, name=m.group(1), args=args if isinstance(args, dict) else {}))
    return calls


class Client:
    """One chat turn against Ollama (/api/chat, thinking off) or an OpenAI-compatible API (/chat/completions)."""

    def __init__(self, cfg, post=_post):
        self.cfg, self.post = cfg, post

    def chat(self, messages, tools):
        c = self.cfg
        specs = [{'type': 'function', 'function': t} for t in tools]
        if c['provider'] == 'openai':
            body = dict(model=c['model'], messages=messages, temperature=0)
            if specs:
                body['tools'] = specs
            data = self.post(c['url'] + '/chat/completions', body, c['key'], c['timeout'])
            msg = (data.get('choices') or [{}])[0].get('message') or {}
            calls = [dict(id=t.get('id'), name=t['function']['name'], args=t['function'].get('arguments'))
                     for t in msg.get('tool_calls') or []]
        else:
            body = dict(model=c['model'], messages=messages, stream=False, think=False, keep_alive='30m',
                        options=dict(temperature=0, num_ctx=4096))
            if specs:
                body['tools'] = specs
            data = self.post(c['url'] + '/api/chat', body, c['key'], c['timeout'])
            msg = data.get('message') or {}
            calls = [dict(id=None, name=t['function']['name'], args=t['function'].get('arguments'))
                     for t in msg.get('tool_calls') or []]
        content = _strip_think(msg.get('content'))
        if not calls:
            calls = _text_calls(content)        # small models often write the call out as JSON text
            if calls:
                content = ''
                msg = dict(msg, content='', tool_calls=[{'type': 'function', 'id': None,
                                                         'function': dict(name=k['name'], arguments=k['args'])} for k in calls])
        for call in calls:
            if isinstance(call['args'], str):
                try:
                    call['args'] = json.loads(call['args'] or '{}')
                except ValueError:
                    call['args'] = {}
        return content, calls, msg

    def tool_message(self, call, result):
        content = json.dumps(result, ensure_ascii=False)
        if self.cfg['provider'] == 'openai':
            return dict(role='tool', tool_call_id=call['id'], content=content)
        return dict(role='tool', tool_name=call['name'], content=content)

    def assistant_message(self, msg):
        out = dict(role='assistant', content=msg.get('content') or '')
        if msg.get('tool_calls'):
            out['tool_calls'] = msg['tool_calls']
        return out


_busy = threading.Lock()


def answer(store, data_dir, history, clock=time.time, post=_post):
    """history: [{role: user|assistant, content}], the last one the question.
    Returns {answer, tools: [labels], photos: [failure groups], model, seconds}."""
    if not _busy.acquire(blocking=False):
        raise Conflict('다른 질문에 답하는 중입니다. 잠시 뒤 다시 물어보세요.', 'busy', status=429)
    try:
        cfg = settings(data_dir)
        client, tools = Client(cfg, post), Tools(store, clock)
        started = time.monotonic()
        messages = [dict(role='system', content=SYSTEM)] + [
            dict(role=m['role'], content=m['content']) for m in history[-MAX_TURNS:]]
        used = []
        kind, routed = route(history[-1]['content'])
        if kind == 'control':
            return dict(answer=CONTROL_ANSWER, tools=[], photos=[], model=cfg['model'], seconds=0.0, routed='control')
        if kind == 'tools':
            facts = {}
            for name, args in routed:
                facts[TOOL_LABELS[name]] = tools.run(name, args)
                used.append(TOOL_LABELS[name])
            messages[-1] = dict(role='user', content='[조회 결과]\n%s\n\n질문: %s' % (
                json.dumps(facts, ensure_ascii=False), history[-1]['content']))
            text = client.chat(messages, [])[0]
            if not text:
                text = '답을 만들지 못했습니다. 질문을 조금 바꿔서 다시 물어보세요.'
            return dict(answer=text, tools=used, photos=tools.photos[:3], model=cfg['model'],
                        seconds=round(time.monotonic() - started, 1), routed='code')
        small_talk = _small_talk(history[-1]['content'])
        for round_ in range(MAX_ROUNDS + 1):
            last = round_ == MAX_ROUNDS
            text, calls, msg = client.chat(messages, [] if last else TOOLS)
            if not calls:
                if round_ == 0 and not small_talk:
                    # no tool was looked at: anything specific in the text would be made up
                    text = NO_DATA_ANSWER
                break
            messages.append(client.assistant_message(msg))
            for call in calls[:3]:
                result = tools.run(call['name'], call['args'])
                used.append(TOOL_LABELS.get(call['name'], call['name']))
                messages.append(client.tool_message(call, result))
        else:
            text = ''
        if not text:
            text = '답을 만들지 못했습니다. 질문을 조금 바꿔서 다시 물어보세요.'
        return dict(answer=text, tools=list(dict.fromkeys(used)), photos=tools.photos[:3], model=cfg['model'],
                    seconds=round(time.monotonic() - started, 1), routed='model')
    except LLMError as exc:
        raise Conflict(str(exc) + '. AI 서버(Ollama)가 켜져 있는지 확인하세요.', 'llm_unavailable', status=503)
    finally:
        _busy.release()
