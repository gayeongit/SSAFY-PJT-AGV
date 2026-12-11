"""12/11: read-only queries over the operation records (dashboard, chatbot tools, QA).

Nothing here writes. Numbers are computed here (SQL), never by the chatbot model.
Periods are [since, until) in server epoch seconds; None = no bound.
"""
import json

from .domain import require

INF = float('inf')
RESUMERS = ('operator', 'supplier', 'collector')     # a pause someone actually resumed
NOT_ATTEMPTS = ('interrupted',)                      # operator stop during a pick: not a pick result


def _period(since, until):
    lo = 0.0 if since is None else since
    hi = INF if until is None else until
    require(lo <= hi, '기간이 잘못됐습니다.', status=422)
    return lo, hi


def _rate(n, d):
    return round(n / d, 4) if d else None


def _avg(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def _jobs(db, lo, hi):
    rows = [dict(r) for r in db.execute(
        'SELECT id,status,reason,created,started,finished,layout FROM jobs '
        'WHERE COALESCE(started,created)>=? AND COALESCE(started,created)<? ORDER BY COALESCE(started,created) DESC', (lo, hi))]
    for j in rows:
        j['started'] = j['started'] or j['created']
        j['blocks'] = db.execute('SELECT COUNT(*) FROM units WHERE job_id=?', (j['id'],)).fetchone()[0]
        j['placed'] = db.execute("SELECT COUNT(*) FROM units WHERE job_id=? AND state='placed'", (j['id'],)).fetchone()[0]
        j['supplied'] = db.execute("SELECT COUNT(*) FROM events WHERE job_id=? AND kind='drop'", (j['id'],)).fetchone()[0]
        j['pauses'] = db.execute('SELECT COUNT(*) FROM pauses WHERE job_id=?', (j['id'],)).fetchone()[0]
        j['duration_s'] = round(j['finished'] - j['started'], 1) if j['finished'] else None
        j['layout'] = json.loads(j['layout'])
        del j['created']
    return rows


def jobs(store, since=None, until=None, limit=50):
    lo, hi = _period(since, until)
    with store.tx() as db:
        return dict(jobs=_jobs(db, lo, hi)[:limit])


def picks(store, since=None, until=None, station=None, color=None, result=None, limit=100):
    lo, hi = _period(since, until)
    sql, args = 'SELECT * FROM pick_attempts WHERE ts>=? AND ts<?', [lo, hi]
    for col, val in (('station', station), ('color', color), ('result', result)):
        if val:
            sql += ' AND %s=?' % col
            args.append(val)
    with store.tx() as db:
        rows = [dict(r) for r in db.execute(sql + ' ORDER BY ts DESC', args)]
    counted = [r for r in rows if r['result'] not in NOT_ATTEMPTS]
    failed = [r for r in counted if r['result'] != 'picked']
    by_station = {}
    for r in counted:
        s = by_station.setdefault(r['station'] or '?', dict(attempts=0, picked=0))
        s['attempts'] += 1
        s['picked'] += r['result'] == 'picked'
    for s in by_station.values():
        s['rate'] = _rate(s['picked'], s['attempts'])
    by_reason = {}
    for r in failed:
        by_reason[r['reason_code']] = by_reason.get(r['reason_code'], 0) + 1
    return dict(attempts=len(counted), picked=len(counted) - len(failed), rate=_rate(len(counted) - len(failed), len(counted)),
                by_station=by_station, by_reason=dict(sorted(by_reason.items(), key=lambda kv: -kv[1])),
                avg_duration_s=_avg([r['duration_s'] for r in counted]), rows=rows[:limit])


def pauses(store, since=None, until=None, limit=100):
    lo, hi = _period(since, until)
    with store.tx() as db:
        rows = [dict(r) for r in db.execute('SELECT * FROM pauses WHERE started>=? AND started<? ORDER BY started DESC', (lo, hi))]
    for p in rows:
        p['duration_s'] = round(p['ended'] - p['started'], 1) if p['ended'] else None
    by_code = {}
    for p in rows:
        by_code[p['reason_code']] = by_code.get(p['reason_code'], 0) + 1
    resumed = [p['duration_s'] for p in rows if p['resumed_by'] in RESUMERS]
    return dict(count=len(rows), by_code=dict(sorted(by_code.items(), key=lambda kv: -kv[1])),
                avg_resume_s=_avg(resumed), open=sum(p['ended'] is None for p in rows), rows=rows[:limit])


def links(store, since=None, until=None, limit=100):
    lo, hi = _period(since, until)
    with store.tx() as db:
        rows = [dict(r) for r in db.execute('SELECT * FROM links WHERE back>=? AND back<? ORDER BY back DESC', (lo, hi))]
    for r in rows:
        r['duration_s'] = round(r['back'] - r['lost'], 1)
    return dict(count=len(rows), total_s=round(sum(r['duration_s'] for r in rows), 1), rows=rows[:limit])


def runs(store, since=None, until=None, limit=50):
    lo, hi = _period(since, until)
    with store.tx() as db:
        rows = [dict(r) for r in db.execute('SELECT * FROM runs WHERE COALESCE(started,0)>=? AND COALESCE(started,0)<? '
                                            'ORDER BY started DESC', (lo, hi))]
        for r in rows:
            r['drive_dirs'] = json.loads(r['drive_dirs'] or '[]')
            r['duration_s'] = round(r['ended'] - r['started'], 1) if r['ended'] and r['started'] else None
            r['picks'] = db.execute('SELECT COUNT(*) FROM pick_attempts WHERE run_id=?', (r['run_id'],)).fetchone()[0]
    return dict(rows=rows[:limit])


def summary(store, since=None, until=None):
    """The QA numbers in one call. Jobs still running are not counted in the rates."""
    lo, hi = _period(since, until)
    with store.tx() as db:
        all_jobs = _jobs(db, lo, hi)
    done = [j for j in all_jobs if j['status'] in ('completed', 'ended')]
    completed = [j for j in done if j['status'] == 'completed']
    unattended = [j for j in completed if j['pauses'] == 0]
    blocks = sum(j['blocks'] for j in completed)
    p, s, l = picks(store, since, until, limit=0), pauses(store, since, until, limit=0), links(store, since, until, limit=0)
    return dict(
        period=dict(since=since, until=until),
        jobs=dict(total=len(all_jobs), finished=len(done), completed=len(completed), ended=len(done) - len(completed),
                  open=len(all_jobs) - len(done), completion_rate=_rate(len(completed), len(done)),
                  unattended=len(unattended), unattended_rate=_rate(len(unattended), len(done)),
                  avg_duration_s=_avg([j['duration_s'] for j in completed]),
                  avg_block_s=round(sum(j['duration_s'] for j in completed) / blocks, 1) if blocks else None),
        picks={k: p[k] for k in ('attempts', 'picked', 'rate', 'by_reason', 'avg_duration_s')},
        pauses={k: s[k] for k in ('count', 'by_code', 'avg_resume_s', 'open')},
        links={k: l[k] for k in ('count', 'total_s')})


def photos(store, since=None, until=None, job_id=None, limit=30):
    """Failure photos grouped by the failure they belong to (newest first)."""
    lo, hi = _period(since, until)
    sql, args = 'SELECT * FROM photos WHERE ts>=? AND ts<?', [lo, hi]
    if job_id:
        sql += ' AND job_id=?'
        args.append(job_id)
    with store.tx() as db:
        rows = [dict(r) for r in db.execute(sql + ' ORDER BY ts DESC, event_id, name', args)]
        groups = {}
        for r in rows:
            g = groups.get(r['event_id'])
            if g is None:
                if len(groups) >= limit:
                    continue
                g = groups[r['event_id']] = dict(event_id=r['event_id'], kind=r['kind'], job_id=r['job_id'],
                                                 robot=r['robot'], ts=r['ts'], photos=[])
                pick = db.execute('SELECT station,result,reason_code,detail,ts FROM pick_attempts WHERE event_id=?',
                                  (r['event_id'],)).fetchone()
                if pick:
                    g.update(station=pick['station'], result=pick['result'], reason_code=pick['reason_code'],
                             detail=pick['detail'], ts=pick['ts'])
                else:
                    event = db.execute('SELECT fingerprint FROM events WHERE event_id=?', (r['event_id'],)).fetchone()
                    body = json.loads(event['fingerprint']) if event else {}
                    g.update(station=(body.get('data') or {}).get('station'), result=r['kind'], reason_code=r['kind'],
                             detail='', ts=body.get('ts') or r['ts'])
            g['photos'].append(dict(id=r['id'], name=r['name'], size=r['size']))
    for g in groups.values():
        g['photos'].sort(key=lambda p: p['name'])
    return dict(failures=list(groups.values()))


def photo_file(store, photo_id):
    with store.tx() as db:
        row = db.execute('SELECT file,name FROM photos WHERE id=?', (photo_id,)).fetchone()
    require(row is not None, '사진이 없습니다.', 'not_found', status=404)
    path = store.photo_dir()/row['file']
    require(path.is_file(), '사진 파일이 없습니다.', 'not_found', status=404)
    return path, 'image/png' if row['name'].endswith('.png') else 'image/jpeg'
