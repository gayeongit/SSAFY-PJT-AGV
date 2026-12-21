"""12/21: operation-records chatbot (/api/v1/chat) with a fake model."""
import hashlib
import json

import pytest

from dispatch import chat
from dispatch.chat import LLMError
from test_records_api import rig  # noqa: F401  (fixture)


def ask(c, text, role='viewer', history=()):
    msgs = list(history) + [dict(role='user', content=text)]
    r = c.post('/api/v1/chat', json=dict(messages=msgs), headers={'Authorization': 'Bearer ' + role})
    return r.status_code, r.json()


class FakeModel:
    """Scripted replies. Each reply is (content, [(tool, args)])."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, url, body, key, timeout):
        self.calls.append(dict(url=url, body=body, key=key))
        content, tools = self.replies.pop(0)
        if '/chat/completions' in url:
            calls = [dict(id='call_%d' % i, type='function', function=dict(name=n, arguments=json.dumps(a)))
                     for i, (n, a) in enumerate(tools)]
            return dict(choices=[dict(message=dict(role='assistant', content=content, tool_calls=calls or None))])
        return dict(message=dict(role='assistant', content=content,
                                 tool_calls=[dict(function=dict(name=n, arguments=a)) for n, a in tools]))


def seed(s):
    job = s.snapshot()['job']
    for i, (res, why) in enumerate([('missed', 'out_of_reach'), ('picked', 'picked')]):
        s.record('supplier', dict(event_id='pick-%04d-xxxx' % i, kind='pick_attempt', run_id='run-00000001', job_id=job['id'],
                                  ts=1010.0 + i, data=dict(station='yellow', wanted=['blue'], result=res, reason_code=why,
                                                           duration_s=4.0)))
    jpg = b'\xff\xd8\xff' + b'a' * 30
    s.store_photo('supplier', 'pick-0000-xxxx', '1.jpg', hashlib.sha256(jpg).hexdigest(), jpg)
    return job


def test_code_routes_the_question_and_the_model_only_words_the_answer(rig):
    now, s, collector, jet, bridge, c = rig
    seed(s)
    model = FakeModel(('집기 성공률은 50.0%입니다.', []))
    c.app.state.llm_post = model
    code, out = ask(c, '전체 집기 성공률 알려줘')
    assert code == 200, out
    assert out['answer'] == '집기 성공률은 50.0%입니다.' and out['tools'] == ['집기 기록'] and out['routed'] == 'code'
    (only,) = model.calls                                        # one model call, no tools offered
    assert only['url'] == 'http://127.0.0.1:11434/api/chat' and only['body']['think'] is False and 'tools' not in only['body']
    prompt = only['body']['messages'][-1]['content']
    facts = json.loads(prompt.split('[조회 결과]\n')[1].split('\n\n질문: ')[0])['집기 기록']
    assert prompt.endswith('질문: 전체 집기 성공률 알려줘')
    assert facts['집기 시도'] == 2 and facts['집기 성공률'] == '50.0%'
    assert facts['실패 원인별 횟수'] == {'팔이 안 닿음': 1} and facts['칸별 성공'] == {'노랑': '1/2 (50.0%)'}
    assert facts['최근 실패(시각·칸·찾던 색·원인)'][0].endswith('노랑 칸 · 파랑 · 팔이 안 닿음')


def test_control_requests_never_reach_the_model(rig):
    now, s, collector, jet, bridge, c = rig
    model = FakeModel()
    c.app.state.llm_post = model
    for q in ('작업 시작해줘', '정지해', '작업 정지 시켜줘'):
        code, out = ask(c, q)
        assert code == 200 and out['routed'] == 'control' and '운영 화면' in out['answer']
    assert model.calls == []
    assert s.snapshot()['job']['status'] == 'running'


def test_routing_table():
    cases = {'오늘 집기 성공률은?': [('get_pick_stats', {'period': 'today'})],
             '노랑 칸 집기 성공률': [('get_pick_stats', {'period': 'today', 'station': 'yellow'})],
             '방금 실패한 거 사진': [('get_photos', {'period': 'hour', 'count': 1})],
             '오늘 작업 완료율이랑 평균 작업 시간': [('get_jobs', {'period': 'today'})],
             '오늘 몇 번 멈췄어?': [('get_pauses', {'period': 'today'})],
             '로봇 지금 어디 있어?': [('get_status', {})],
             '멈췄을 때 어떻게 다시 시작해?': [('get_guide', {'topic': '멈춤 후 재개'})],
             '실패 이유 뜻이 뭐야?': [('get_guide', {'topic': '실패 이유 뜻'})]}
    for q, calls in cases.items():
        assert chat.route(q) == ('tools', calls), q
    assert chat.route('전체 기록 요약해줘')[1][0] == ('get_jobs', {'period': 'all'})
    # '성공률' alone: both numbers, each named; '집기'/'작업' picks one; '뭐가 달라' explains
    assert chat.route('오늘 전체 성공률') == ('tools', [('get_jobs', {'period': 'today'})])      # whole jobs
    assert chat.route('성공률 어때?') == ('tools', [('get_pick_stats', {'period': 'today'}), ('get_jobs', {'period': 'today'})])
    assert chat.route('작업 성공률은?') == ('tools', [('get_jobs', {'period': 'today'})])
    assert chat.route('집기 성공률이랑 전체 성공률이랑 뭐가 달라') == ('tools', [('get_guide', {'topic': 'QA 지표 뜻'})])
    assert chat._strip_think('[조회 결과]에 따르면 오늘 집기 성공률은 68.2%입니다.') == '오늘 집기 성공률은 68.2%입니다.'
    assert chat.route('안녕') == ('model', [])


def test_failure_photos_come_back_with_the_answer(rig):
    now, s, collector, jet, bridge, c = rig
    seed(s)
    c.app.state.llm_post = FakeModel(('마지막 실패 사진입니다.', []))
    code, out = ask(c, '전체에서 마지막 실패 사진 보여줘')
    assert code == 200 and out['tools'] == ['실패 사진']
    assert len(out['photos']) == 1 and out['photos'][0]['station'] == 'yellow'
    assert out['photos'][0]['photos'][0]['name'] == '1.jpg'


def test_tool_call_written_as_text_is_run(rig):
    now, s, collector, jet, bridge, c = rig
    model = FakeModel(('{"name": "get_pauses", "arguments": {"period": "today"}}', []), ('멈춤은 없습니다.', []))
    c.app.state.llm_post = model
    code, out = ask(c, '뭐가 문제였지')
    assert code == 200 and out['answer'] == '멈춤은 없습니다.' and out['tools'] == ['멈춤 기록'] and out['routed'] == 'model'
    tool_msg = model.calls[1]['body']['messages'][-1]
    assert tool_msg['role'] == 'tool' and json.loads(tool_msg['content'])['멈춘 횟수'] == 0


def test_status_guide_and_bad_tool_calls(rig):
    now, s, collector, jet, bridge, c = rig
    model = FakeModel(('', [('get_status', {}), ('get_guide', {'topic': '멈춤 후 재개'}), ('start_job', {}),
                            ('get_jobs', {'period': 'yesterday'})]),
                      ('정리했습니다.', []))
    c.app.state.llm_post = model
    code, out = ask(c, '이것저것 알려줘')
    assert code == 200 and out['tools'] == ['현재 상태', '사용 안내', 'start_job']
    results = [json.loads(m['content']) for m in model.calls[1]['body']['messages'] if m['role'] == 'tool']
    assert results[0]['작업'].startswith('진행 중') and '공급 AGV' in results[0]
    assert '확인 완료' in results[1]['안내']
    assert results[2] == {'오류': '없는 도구: start_job'}       # unknown tool: told, nothing run
    assert len(results) == 3                                     # at most 3 tools a round


def test_model_must_answer_after_three_rounds(rig):
    now, s, collector, jet, bridge, c = rig
    loop = ('', [('get_status', {})])
    model = FakeModel(loop, loop, loop, ('마지막 답', []))
    c.app.state.llm_post = model
    code, out = ask(c, '음')
    assert code == 200 and out['answer'] == '마지막 답'
    assert 'tools' not in model.calls[-1]['body']               # last round: no tools offered


def test_openai_compatible_provider_from_llm_json(rig, tmp_path):
    now, s, collector, jet, bridge, c = rig
    (tmp_path/'llm.json').write_text(json.dumps(dict(provider='openai', url='https://api.example/v1/', model='gpt-x',
                                                     key='k-123')), encoding='utf-8')
    model = FakeModel(('', [('get_pauses', {})]), ('<think>음</think>멈춤은 없습니다.', []))
    c.app.state.llm_post = model
    code, out = ask(c, '뭐 할 수 있어?')
    assert code == 200 and out['answer'] == '멈춤은 없습니다.' and out['model'] == 'gpt-x'
    assert model.calls[0]['url'] == 'https://api.example/v1/chat/completions' and model.calls[0]['key'] == 'k-123'
    tool_msg = model.calls[1]['body']['messages'][-1]
    assert tool_msg['tool_call_id'] == 'call_0' and json.loads(tool_msg['content'])['멈춘 횟수'] == 0
    code, cfg = c.get('/api/v1/chat/model', headers={'Authorization': 'Bearer viewer'}).status_code, None
    assert code == 200


def test_errors_roles_and_input(rig):
    now, s, collector, jet, bridge, c = rig

    def down(*a):
        raise LLMError('AI 서버에 연결할 수 없습니다 (refused)')
    c.app.state.llm_post = down
    code, out = ask(c, '안녕')
    assert code == 503 and out['error'] == 'llm_unavailable' and 'Ollama' in out['message']
    c.app.state.llm_post = FakeModel(('안녕하세요.', []))
    assert ask(c, '안녕', role='operator')[0] == 200
    assert ask(c, '안녕', role='supplier')[0] == 403
    assert ask(c, '안녕', role='collector')[0] == 403
    assert ask(c, 'x' * 1001)[0] == 422
    r = c.post('/api/v1/chat', json=dict(messages=[dict(role='assistant', content='hi')]),
               headers={'Authorization': 'Bearer viewer'})
    assert r.status_code == 422
    assert chat._busy.acquire(blocking=False)
    try:
        assert ask(c, '안녕')[0] == 429
    finally:
        chat._busy.release()


def test_no_tool_no_made_up_facts(rig):
    now, s, collector, jet, bridge, c = rig
    c.app.state.llm_post = FakeModel(('주황색입니다.', []))
    code, out = ask(c, '주황색 블록 없는데?')                    # not sorted by code, model looked at nothing
    assert code == 200 and out['answer'] == chat.NO_DATA_ANSWER
    c.app.state.llm_post = FakeModel(('안녕하세요! 운영 기록을 물어보세요.', []))
    assert ask(c, '안녕')[1]['answer'] == '안녕하세요! 운영 기록을 물어보세요.'   # small talk keeps its reply


def test_colors_moved_and_in_stock(rig):
    now, s, collector, jet, bridge, c = rig
    model = FakeModel(('파랑이 가장 많아요.', []))
    c.app.state.llm_post = model
    code, out = ask(c, '오늘 가장 많이 옮긴 블록 색은?')
    assert code == 200 and out['tools'] == ['작업 기록', '현재 상태']
    facts = json.loads(model.calls[0]['body']['messages'][-1]['content'].split('[조회 결과]\n')[1].split('\n\n질문: ')[0])
    assert facts['작업 기록']['색별로 요청한 블록'] == {'파랑': '1개'}
    assert facts['작업 기록']['색별로 옮긴 블록(많은 순)'] == '없음'
    assert '파랑' in facts['현재 상태']['쓰는 블록 색']
