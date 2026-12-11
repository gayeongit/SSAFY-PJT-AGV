"""12/11: read-only records API (QA numbers for the dashboard / chatbot)."""
import pytest
from fastapi.testclient import TestClient

from test_real_supplier import setup


def get(client, path, role='viewer', **params):
    r = client.get('/api/v1/records/' + path, params=params, headers={'Authorization': 'Bearer ' + role})
    return r.status_code, r.json()


def finish_one_block(now, s, collector, jet, bridge):
    bridge.tick(); jet.confirmed('pick'); bridge.tick()
    jet.arrive(); bridge.tick(); jet.confirmed('drop')
    try:
        bridge.tick()
    except Exception:
        pass
    now[0] += 3; bridge.tick(); collector.tick(); collector.tick()


@pytest.fixture
def rig(tmp_path):
    now, s, collector, jet, bridge = setup(tmp_path)
    app_client = bridge.central.c
    return now, s, collector, jet, bridge, app_client


def test_summary_numbers(rig):
    now, s, collector, jet, bridge, c = rig
    job = s.snapshot()['job']
    # job 1: one pause by the operator, then completed
    now[0] = 1002; j = s.operator(job['id'], 'pause', dict(version=job['version']))
    now[0] = 1004; s.operator(job['id'], 'resume', dict(version=j['version']))
    for i, (res, why) in enumerate([('missed', 'out_of_reach'), ('picked', 'picked')]):
        s.record('supplier', dict(event_id='pick-%04d-xxxx' % i, kind='pick_attempt', run_id='run-00000001', job_id=job['id'],
                                  ts=1010.0 + i, data=dict(station='yellow', wanted=['blue'], result=res, reason_code=why, duration_s=4.0)))
    s.record('supplier', dict(event_id='pick-stop-xxxx', kind='pick_attempt', run_id='run-00000001', job_id=job['id'],
                              ts=1012.0, data=dict(station='yellow', wanted=['blue'], result='interrupted', duration_s=1.0)))
    now[0] = 1005; finish_one_block(now, s, collector, jet, bridge)
    assert s.snapshot()['jobs'][0]['status'] == 'completed'

    code, out = get(c, 'summary')
    assert code == 200
    assert out['jobs']['completed'] == 1 and out['jobs']['completion_rate'] == 1.0
    assert out['jobs']['unattended'] == 0                      # it was paused once
    assert out['jobs']['avg_duration_s'] == 8.0                 # 1000 -> 1008
    assert out['picks']['attempts'] == 2 and out['picks']['rate'] == 0.5   # operator stop is not a pick result
    assert out['picks']['by_reason'] == {'out_of_reach': 1}
    assert out['pauses']['count'] == 1 and out['pauses']['avg_resume_s'] == 2.0
    assert out['pauses']['by_code'] == {'user_stop': 1}

    code, out = get(c, 'picks', station='yellow', result='missed')
    assert [r['reason_code'] for r in out['rows']] == ['out_of_reach']
    assert out['by_station']['yellow']['attempts'] == 1

    code, out = get(c, 'jobs')
    assert out['jobs'][0]['duration_s'] == 8.0 and out['jobs'][0]['blocks'] == 1 and out['jobs'][0]['pauses'] == 1

    code, out = get(c, 'summary', since=2000)                  # nothing in that period
    assert out['jobs']['total'] == 0 and out['picks']['rate'] is None


def test_read_roles_and_page(rig):
    now, s, collector, jet, bridge, c = rig
    assert get(c, 'summary', role='operator')[0] == 200
    assert get(c, 'summary', role='supplier')[0] == 403
    assert get(c, 'summary', role='nobody')[0] == 401
    assert get(c, 'pauses', since=5, until=1)[0] == 422
    assert get(c, 'jobs', limit=9999)[0] == 422
    page = c.get('/records')
    assert page.status_code == 200 and '운영 기록' in page.text


def test_viewer_key_added_to_old_credentials(tmp_path):
    import json
    from dispatch.app import credentials
    (tmp_path/'credentials.json').write_text(json.dumps(dict(operator='a', supplier='b', collector='c')))
    keys = credentials(tmp_path)
    assert keys['operator'] == 'a' and len(keys['viewer']) > 20
    assert json.loads((tmp_path/'credentials.json').read_text())['viewer'] == keys['viewer']


def test_failure_photos_list_and_file(rig, tmp_path):
    import hashlib
    now, s, collector, jet, bridge, c = rig
    job = s.snapshot()['job']
    s.record('supplier', dict(event_id='pick-fail-xxxx', kind='pick_attempt', run_id='run-00000001', job_id=job['id'], ts=1010.0,
                              data=dict(station='yellow', wanted=['blue'], result='missed', reason_code='aim_lost', detail='aim_lost')))
    s.record('supplier', dict(event_id='lap-fail-xxxx', kind='lap_fail', run_id='run-00000001', job_id=job['id'], ts=1020.0,
                              data=dict(station='orange', wanted=['blue'])))
    jpg = b'\xff\xd8\xff' + b'a' * 30
    for event, name in (('pick-fail-xxxx', '2.jpg'), ('pick-fail-xxxx', '1.jpg'), ('lap-fail-xxxx', '1.jpg')):
        s.store_photo('supplier', event, name, hashlib.sha256(jpg).hexdigest(), jpg)
    code, body = get(c, 'photos')
    assert code == 200
    lap, pick = body['failures']
    assert (pick['kind'], pick['station'], pick['reason_code'], [p['name'] for p in pick['photos']]) == \
        ('pick_attempt', 'yellow', 'aim_lost', ['1.jpg', '2.jpg'])
    assert (lap['kind'], lap['station'], lap['ts'], len(lap['photos'])) == ('lap_fail', 'orange', 1020.0, 1)
    assert get(c, 'photos', job_id='nope')[1]['failures'] == []
    r = c.get('/api/v1/records/photos/%d' % pick['photos'][0]['id'], headers={'Authorization': 'Bearer viewer'})
    assert r.status_code == 200 and r.content == jpg and r.headers['content-type'] == 'image/jpeg'
    assert c.get('/api/v1/records/photos/999', headers={'Authorization': 'Bearer viewer'}).status_code == 404
    assert c.get('/api/v1/records/photos/1', headers={'Authorization': 'Bearer supplier'}).status_code == 403
    assert get(c, 'photos', role='collector')[0] == 403
