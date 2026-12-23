"""Transactional request, stock, handoff-zone and assembly state machine."""
import hashlib
import json
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

COLORS = ('red', 'blue', 'green')
ROLE_NAMES = dict(supplier='공급 AGV', collector='수거·적재 AGV')
HANDOFF_CAPACITY = 1   # 12/01: blocks allowed to wait in the handoff square at once
NAMES = dict(red='빨강', blue='파랑', green='초록')
ACTIVE = ('running', 'paused')   # 12/02: 낙하·보충 대기(waiting_stock) 없음
RECORD_KINDS = ('run_started', 'run_ended', 'pick_attempt', 'lap_fail')

def pause_cause(reason):
    """12/11: (robot, code) for a pause reason text. Codes are fixed so the chatbot / dashboard can count them."""
    t = reason or ''
    robot = next((role for role, name in ROLE_NAMES.items() if name in t), None)
    if '운영자' in t:
        return 'operator', 'user_stop'
    for key, code in (('서버 재시작', 'server_restart'), ('재연결', 'reconnect'), ('연결 끊김', 'link_lost'),
                      ('연결 재개', 'link_lost'), ('한 바퀴', 'lap_fail'), ('물건은 잡았', 'carrying'),
                      ('물건을 잡은', 'carrying'), ('부족', 'stock_shortage'), ('재고', 'stock_unknown'), ('준비 해제', 'not_ready')):
        if key in t:
            return robot, code
    return robot, 'robot_error' if robot and t.startswith(ROLE_NAMES[robot]) else 'other'



class Conflict(Exception):
    def __init__(self, message, code='conflict', detail=None, status=409):
        super().__init__(message)
        self.message, self.code, self.detail, self.status = message, code, detail, status


def require(condition, message, code='conflict', detail=None, status=409):
    if not condition:
        raise Conflict(message, code, detail, status)


def parse_layout(layout):
    """Rows are ordered bottom to top; API never accepts generated stages as input."""
    require(isinstance(layout, list) and len(layout) == 3 and
            all(isinstance(row, list) and len(row) == 3 for row in layout),
            '격자는 가로 3칸 × 3층이어야 합니다.', 'layout', status=422)
    cells, invalid = [], []
    for row in range(3):
        for col in range(3):
            color = layout[row][col]
            require(color is None or color in COLORS, '빨강·파랑·초록 또는 빈 칸만 허용됩니다.', 'color', status=422)
            if color is not None:
                if row and layout[row-1][col] is None:
                    invalid.append(dict(row=row, col=col))
                cells.append(dict(slot=row*3+col, row=row, col=col, color=color))
    require(not invalid, '아래에 받침이 없는 블록이 있습니다. 표시된 칸 아래를 채우거나 배치를 변경해 주세요.',
            'unsupported', invalid, 422)
    require(cells, '블록을 하나 이상 배치해 주세요.', 'empty', status=422)
    stages = [dict(priority=row+1, items=[dict(color=c, quantity=sum(x['row'] == row and x['color'] == c for x in cells))
              for c in COLORS if any(x['row'] == row and x['color'] == c for x in cells)])
              for row in range(3) if any(x['row'] == row for x in cells)]
    return cells, stages


class Store:
    def __init__(self, path, max_age=15, clock=time.time):
        self.path, self.max_age, self.clock = str(path), max_age, clock
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.tx() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS robots (
              id TEXT PRIMARY KEY, role TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'unconfigured',
              ready INTEGER NOT NULL DEFAULT 0, reason TEXT NOT NULL DEFAULT '장비 연결 대기',
              last_seen REAL NOT NULL DEFAULT 0, session TEXT, seq INTEGER NOT NULL DEFAULT -1);
            CREATE TABLE IF NOT EXISTS source_stock (
              color TEXT PRIMARY KEY, quantity INTEGER NOT NULL CHECK(quantity>=0));
            CREATE TABLE IF NOT EXISTS stock_meta (
              id INTEGER PRIMARY KEY CHECK(id=1), initialized INTEGER NOT NULL DEFAULT 0,
              needs_check INTEGER NOT NULL DEFAULT 1, last_seen REAL NOT NULL DEFAULT 0,
              session TEXT, seq INTEGER NOT NULL DEFAULT -1);
            CREATE TABLE IF NOT EXISTS supplier_config (id INTEGER PRIMARY KEY CHECK(id=1), destination TEXT);
            CREATE TABLE IF NOT EXISTS jobs (
              id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL, fingerprint TEXT NOT NULL,
              layout TEXT NOT NULL, destination TEXT NOT NULL, status TEXT NOT NULL,
              reason TEXT NOT NULL DEFAULT '', version INTEGER NOT NULL DEFAULT 1,
              acknowledged INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS units (
              job_id TEXT NOT NULL REFERENCES jobs(id), slot INTEGER NOT NULL, color TEXT NOT NULL,
              layer INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'demand', attempt INTEGER NOT NULL DEFAULT 1,
              reserved_by TEXT, PRIMARY KEY(job_id,slot));
            CREATE TABLE IF NOT EXISTS events (
              event_id TEXT PRIMARY KEY, actor TEXT NOT NULL, fingerprint TEXT NOT NULL,
              job_id TEXT, kind TEXT NOT NULL, created REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS zone (
              id INTEGER PRIMARY KEY CHECK(id=1), owner TEXT, token TEXT,
              job_id TEXT, state TEXT NOT NULL DEFAULT 'free', review INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS supply_cycles (
              id TEXT PRIMARY KEY, job_id TEXT NOT NULL, units TEXT NOT NULL, session TEXT NOT NULL);
            -- 12/11: operation records for the dashboard / chatbot / QA (read only; never used for dispatch)
            CREATE TABLE IF NOT EXISTS runs (
              run_id TEXT PRIMARY KEY, robot TEXT NOT NULL, job_id TEXT, started REAL, ended REAL,
              end_reason TEXT, resumed INTEGER NOT NULL DEFAULT 0, drive_dirs TEXT NOT NULL DEFAULT '[]',
              upload_status TEXT NOT NULL DEFAULT 'none');
            CREATE TABLE IF NOT EXISTS pick_attempts (
              event_id TEXT PRIMARY KEY, robot TEXT NOT NULL, run_id TEXT, job_id TEXT, station TEXT,
              wanted TEXT NOT NULL DEFAULT '', color TEXT, result TEXT NOT NULL, reason_code TEXT NOT NULL,
              detail TEXT NOT NULL DEFAULT '', duration_s REAL, ts REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS pauses (
              id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, started REAL NOT NULL, ended REAL,
              robot TEXT, reason_code TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', resumed_by TEXT);
            CREATE TABLE IF NOT EXISTS links (
              id INTEGER PRIMARY KEY AUTOINCREMENT, robot TEXT NOT NULL, lost REAL NOT NULL, back REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS positions (
              id INTEGER PRIMARY KEY AUTOINCREMENT, robot TEXT NOT NULL, station TEXT NOT NULL, at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS pick_attempts_job ON pick_attempts(job_id);
            CREATE INDEX IF NOT EXISTS pauses_job ON pauses(job_id);
            CREATE TABLE IF NOT EXISTS photos (
              id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL, robot TEXT NOT NULL, kind TEXT NOT NULL,
              job_id TEXT, run_id TEXT, name TEXT NOT NULL, file TEXT NOT NULL, size INTEGER NOT NULL,
              sha256 TEXT NOT NULL, ts REAL NOT NULL, UNIQUE(event_id, name));
            CREATE INDEX IF NOT EXISTS photos_ts ON photos(ts);
            ''')
            if 'available_at' not in {r['name'] for r in db.execute('PRAGMA table_info(units)')}:
                db.execute('ALTER TABLE units ADD COLUMN available_at REAL NOT NULL DEFAULT 0')
            if 'deleted' not in {r['name'] for r in db.execute('PRAGMA table_info(jobs)')}:
                db.execute('ALTER TABLE jobs ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0')
            if 'position' not in {r['name'] for r in db.execute('PRAGMA table_info(robots)')}:
                db.execute('ALTER TABLE robots ADD COLUMN position TEXT')
            cols = {r['name'] for r in db.execute('PRAGMA table_info(jobs)')}
            for col in ('started', 'finished'):
                if col not in cols:
                    db.execute('ALTER TABLE jobs ADD COLUMN %s REAL' % col)
            if 'run_id' not in {r['name'] for r in db.execute('PRAGMA table_info(events)')}:
                db.execute('ALTER TABLE events ADD COLUMN run_id TEXT')
            db.execute("UPDATE jobs SET deleted=1 WHERE status='completed' AND deleted=0")
            for role in ('supplier', 'collector'):
                db.execute('INSERT OR IGNORE INTO robots(id,role) VALUES(?,?)', (role, role))
            for color in COLORS:
                db.execute('INSERT OR IGNORE INTO source_stock VALUES(?,0)', (color,))
            db.execute('INSERT OR IGNORE INTO stock_meta(id) VALUES(1)')
            db.execute('INSERT OR IGNORE INTO supplier_config(id) VALUES(1)')
            db.execute('INSERT OR IGNORE INTO zone(id) VALUES(1)')
            # A restarted control plane cannot assert that the physical scene is still ready.
            db.execute("UPDATE robots SET ready=0,last_seen=0,reason='서버 재시작 후 준비 확인 필요'")
            db.execute('UPDATE stock_meta SET last_seen=0')
            db.execute("UPDATE jobs SET status='paused',reason='서버 재시작 · 상태 재확인 필요',version=version+1 WHERE status='running'")
            db.execute('UPDATE zone SET review=1 WHERE owner IS NOT NULL')

    @contextmanager
    def tx(self, by=None):
        # by: who caused a resume in this transaction (operator / supplier / collector), for the pause record
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('BEGIN IMMEDIATE')
        try:
            try:
                before = {r['id']: r['status'] for r in db.execute("SELECT id,status FROM jobs WHERE status IN ('running','paused')")}
            except sqlite3.OperationalError:   # first start: tables not created yet
                before = None
            yield db
            if before is not None:
                self._log_transitions(db, before, by)
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _log_transitions(self, db, before, by):
        """12/11: job start/finish and every pause/resume, wherever in this module the status changed.
        Records only; nothing here feeds back into dispatch decisions."""
        now = self.clock()
        ids = list(before)
        rows = db.execute("SELECT id,status,reason FROM jobs WHERE status IN ('running','paused') OR id IN (%s)"
                          % ','.join('?' * len(ids)), ids).fetchall()
        for r in rows:
            old, new = before.get(r['id']), r['status']
            if old == new:
                continue
            if old is None:
                if new == 'running':
                    db.execute('UPDATE jobs SET started=? WHERE id=? AND started IS NULL', (now, r['id']))
                continue
            if new == 'paused':
                robot, code = pause_cause(r['reason'])
                db.execute('INSERT INTO pauses(job_id,started,robot,reason_code,reason) VALUES(?,?,?,?,?)',
                           (r['id'], now, robot, code, (r['reason'] or '')[:500]))
            elif new == 'running':
                db.execute('UPDATE pauses SET ended=?,resumed_by=? WHERE job_id=? AND ended IS NULL', (now, by or 'unknown', r['id']))
            else:   # completed / ended
                db.execute('UPDATE pauses SET ended=?,resumed_by=? WHERE job_id=? AND ended IS NULL', (now, 'job_' + new, r['id']))
                db.execute('UPDATE jobs SET finished=? WHERE id=? AND finished IS NULL', (now, r['id']))

    def _robot(self, db, actor):
        r = db.execute('SELECT * FROM robots WHERE id=?', (actor,)).fetchone()
        require(r is not None, '등록되지 않은 로봇입니다.', 'robot', status=403)
        return dict(r)

    def _fresh(self, timestamp):
        return timestamp > 0 and 0 <= self.clock()-timestamp <= self.max_age

    def heartbeat(self, actor, body):
        require(type(body.get('ready')) is bool, 'ready는 참/거짓이어야 합니다.', status=422)
        require(body.get('mode') in ('simulation', 'hardware', 'inventory_only'), '장비 모드 오류', status=422)
        with self.tx() as db:
            r = self._robot(db, actor)
            require(body.get('session') == r['session'], '먼저 세션을 발급받으세요.', 'session')
            require(type(body.get('seq')) is int and body['seq'] > r['seq'], '오래된 상태 보고입니다.', 'sequence')
            require(body['mode'] != 'inventory_only' or not body['ready'], '재고 조회 연결만으로 장비 준비를 승인할 수 없습니다.')
            if not body['ready'] or (r['last_seen'] and not self._fresh(r['last_seen'])):
                # 12/01: name the robot and pass on its own reason (e.g. JetBot alert) instead of a generic text.
                why = str(body.get('reason') or '').strip()
                self._pause_for_review(db, ROLE_NAMES[actor]+' 준비 해제'+(' · '+why[:300] if why and not body['ready'] else ' · 연결 재개됨')+' · 확인 후 재개')
            if r['last_seen'] and not self._fresh(r['last_seen']):
                # 12/11: record the outage once, when the robot is heard again
                db.execute('INSERT INTO links(robot,lost,back) VALUES(?,?,?)', (actor, r['last_seen'], self.clock()))
            db.execute('UPDATE robots SET mode=?,ready=?,reason=?,last_seen=?,seq=? WHERE id=?',
                       (body['mode'], body['ready'], str(body.get('reason', ''))[:500], self.clock(), body['seq'], actor))
            position = self._position(body.get('position'))
            if position is not None:
                db.execute('UPDATE robots SET position=? WHERE id=?', (json.dumps(position), actor))
                previous = json.loads(r['position'] or '{}').get('station')
                if position['station'] and position['station'] != previous:
                    db.execute('INSERT INTO positions(robot,station,at) VALUES(?,?,?)', (actor, position['station'], self.clock()))
        return {'ok': True}

    def _position(self, pos):
        # 12/08: display only (LCD map). Never used for dispatch decisions; a bad value is dropped, not rejected,
        # so it can never make a heartbeat (and robot readiness) fail.
        if not isinstance(pos, dict):
            return None
        def name(v):
            return v if isinstance(v, str) and 0 < len(v) <= 40 and v.replace('_', '').replace('-', '').isalnum() else None
        def age(v):
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 86400 else 0.0
        def count(v):
            return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 99 else 0
        stations = {}
        # 12/09: per-station stock from the JetBot screen (LCD detail map / NEXT guess only). Bad entries are skipped.
        if isinstance(pos.get('stations'), dict):
            for k, v in list(pos['stations'].items())[:12]:
                if name(k) and isinstance(v, dict):
                    inv = v.get('inventory') if isinstance(v.get('inventory'), dict) else {}
                    stations[k] = dict(role=name(v.get('role')), needs_check=v.get('needs_check') is True,
                                       inventory={c: count(inv.get(c)) for c in ('red', 'blue', 'green')})
        now = self.clock()
        heading = pos.get('heading')
        return dict(station=name(pos.get('station')), phase=name(pos.get('phase')),
                    heading=heading if heading in ('clockwise', 'counterclockwise') else None,
                    station_since=now - age(pos.get('station_age')), phase_since=now - age(pos.get('phase_age')),
                    stations=stations)

    def _pause_for_review(self, db, reason):
        db.execute("UPDATE jobs SET status='paused',reason=?,version=version+1 WHERE status='running'", (reason,))
        # 12/01: a reservation that was never entered needs no site check; only a robot that is
        # (or may be) inside the square does. The grant itself is kept for its own job.
        db.execute("UPDATE zone SET review=1 WHERE owner IS NOT NULL AND state='occupied'")

    def _expire(self, db):
        stale = [ROLE_NAMES[r['id']] for r in db.execute('SELECT id,last_seen FROM robots') if not self._fresh(r['last_seen'])]
        if stale and db.execute("SELECT 1 FROM jobs WHERE status='running'").fetchone():
            self._pause_for_review(db, ', '.join(stale)+' 연결 끊김(15초 이상 보고 없음) · 연결되면 재개')

    def new_session(self, actor):
        with self.tx() as db:
            r = self._robot(db, actor)
            if r['last_seen'] and not self._fresh(r['last_seen']):
                db.execute('INSERT INTO links(robot,lost,back) VALUES(?,?,?)', (actor, r['last_seen'], self.clock()))
            session = uuid.uuid4().hex
            db.execute("UPDATE robots SET session=?,seq=-1,ready=0,last_seen=0,reason='재연결 후 준비 확인 필요' WHERE id=?", (session, actor))
            db.execute("UPDATE jobs SET status='paused',reason='장비 재연결 · 상태 재확인 필요',version=version+1 WHERE status='running'")
            db.execute("UPDATE zone SET review=1 WHERE owner=? AND state='occupied'", (actor,))
            if actor == 'supplier':
                db.execute('UPDATE stock_meta SET session=?,seq=-1,last_seen=0', (session,))
        return {'session': session}

    def stock_update(self, actor, body):
        require(actor == 'supplier', '공급 측만 공급 재고를 보고할 수 있습니다.', status=403)
        counts = body.get('counts')
        require(isinstance(counts, dict) and set(counts) == set(COLORS) and
                all(type(v) is int and 0 <= v <= 9999 for v in counts.values()), '색별 재고는 0 이상의 정수입니다.', status=422)
        require(type(body.get('needs_check')) is bool, 'needs_check를 지정하세요.', status=422)
        with self.tx() as db:
            r = self._robot(db, actor)
            meta = db.execute('SELECT * FROM stock_meta').fetchone()
            require(body.get('session') == r['session'] == meta['session'], '재고 보고 세션 오류', 'session')
            require(type(body.get('seq')) is int and body['seq'] > meta['seq'], '오래된 재고 보고입니다.', 'sequence')
            # Full snapshots cannot overwrite stock already changed by central confirmed events.
            in_use = db.execute("SELECT 1 FROM jobs WHERE status IN ('running','paused')").fetchone()
            unchanged = counts == {r['color']: r['quantity'] for r in db.execute('SELECT * FROM source_stock')}
            require(not in_use or unchanged or (r["mode"]=="hardware" and body.get("events_drained") is True),
                    '진행/정지된 작업이 있어 전체 재고 덮어쓰기를 막았습니다. 작업을 끝내거나 종료한 뒤 다시 저장하세요.', 'stock_in_use')
            for c in COLORS:
                db.execute('UPDATE source_stock SET quantity=? WHERE color=?', (counts[c], c))
            db.execute('UPDATE stock_meta SET initialized=1,needs_check=?,last_seen=?,seq=? WHERE id=1',
                       (body['needs_check'], self.clock(), body['seq']))
        return {'ok': True}

    def supplier_config(self, body):
        destination = body.get('destination')
        require(isinstance(destination, str) and 1 <= len(destination.strip()) <= 80, '목적지 ID 오류', status=422)
        with self.tx() as db:
            require(not db.execute("SELECT 1 FROM jobs WHERE status IN ('running','paused')").fetchone(), '작업 중 목적지를 바꿀 수 없습니다.')
            db.execute('UPDATE supplier_config SET destination=? WHERE id=1', (destination.strip(),))
        return {'ok': True}

    def _stock(self, db):
        counts = {r['color']: r['quantity'] for r in db.execute('SELECT * FROM source_stock')}
        reserved = {c: 0 for c in COLORS}
        for r in db.execute("SELECT color,COUNT(*) n FROM units WHERE state='demand' GROUP BY color"):
            reserved[r['color']] = r['n']
        meta = dict(db.execute('SELECT * FROM stock_meta').fetchone())
        supplier = self._robot(db, 'supplier')
        # Once a source session is authenticated, heartbeat proves that its event stream is alive.
        fresh = meta['initialized'] and not meta['needs_check'] and self._fresh(supplier['last_seen']) and meta['last_seen'] > 0
        return dict(counts=counts, allocated=reserved, available={c: max(0, counts[c]-reserved[c]) for c in COLORS},
                    trusted=bool(fresh), updated_at=meta['last_seen'], needs_check=bool(meta['needs_check']),
                    initialized=bool(meta['initialized']), source_seq=meta['seq'])

    def _validate(self, db, layout):
        cells, stages = parse_layout(layout)
        stock = self._stock(db)
        requested = {c: sum(x['color'] == c for x in cells) for c in COLORS}
        shortage = {c: max(0, requested[c]-stock['available'][c]) for c in COLORS}
        return dict(cells=cells, stages=stages, stock=stock, requested=requested, shortage=shortage,
                    valid=stock['trusted'] and not any(shortage.values()))

    def validate(self, layout):
        with self.tx() as db:
            return self._validate(db, layout)

    def create_job(self, body, request_key):
        require(isinstance(request_key, str) and 8 <= len(request_key) <= 128, '요청 중복 방지 키가 필요합니다.', status=422)
        require(isinstance(body.get('destination'), str) and body['destination'].strip() and len(body['destination']) <= 80,
                '공급 측에서 지정한 인계 장소 ID가 필요합니다.', status=422)
        fingerprint = json.dumps(body, sort_keys=True)
        with self.tx() as db:
            old = db.execute('SELECT * FROM jobs WHERE request_key=?', (request_key,)).fetchone()
            if old:
                require(old['fingerprint'] == fingerprint, '같은 키에 다른 요청을 등록할 수 없습니다.', 'idempotency')
                return self._job(db, old['id'])
            destination = db.execute('SELECT destination FROM supplier_config').fetchone()[0]
            require(destination and body['destination'].strip() == destination, '공급 측이 지정한 목적지와 일치하지 않습니다.', 'destination')
            check = self._validate(db, body.get('layout'))
            require(check['stock']['trusted'], '공급 재고가 최신인지 확인할 수 없습니다.', 'stock_unknown')
            require(check['valid'], '공급 재고가 부족해 작업을 시작할 수 없습니다.', 'stock_shortage', check['shortage'])
            # 12/02: one job at a time. A request is accepted only when it can start right now
            # (both robots ready, zone clear, no other job); otherwise nothing is stored.
            self._prepared(db)
            jid = uuid.uuid4().hex
            db.execute('INSERT INTO jobs(id,request_key,fingerprint,layout,destination,status,created,started) VALUES(?,?,?,?,?,?,?,?)',
                       (jid, request_key, fingerprint, json.dumps(body['layout']), body['destination'].strip(), 'running', self.clock(), self.clock()))
            for c in check['cells']:
                db.execute('INSERT INTO units(job_id,slot,color,layer) VALUES(?,?,?,?)', (jid, c['slot'], c['color'], c['row']))
            return self._job(db, jid)

    def _job(self, db, jid):
        row = db.execute('SELECT * FROM jobs WHERE id=?', (jid,)).fetchone()
        require(row is not None, '작업을 찾을 수 없습니다.', 'not_found', status=404)
        j = dict(row)
        for key in ('fingerprint', 'request_key'):
            j.pop(key)
        j['layout'] = json.loads(j['layout'])
        j['units'] = [dict(r) for r in db.execute('SELECT * FROM units WHERE job_id=? ORDER BY slot', (jid,))]
        j['placed'] = sum(u['state'] == 'placed' for u in j['units'])
        j['supplied'] = db.execute("SELECT COUNT(*) FROM events WHERE job_id=? AND kind='drop'", (jid,)).fetchone()[0]
        j['stage'] = min((u['layer'] for u in j['units'] if u['state'] not in ('placed', 'cancelled')), default=None)
        return j

    def snapshot(self):
        with self.tx() as db:
            self._expire(db)
            robots = [dict(r) for r in db.execute('SELECT * FROM robots')]
            for r in robots:
                r['online'] = self._fresh(r['last_seen'])
                r['ready'] = bool(r['ready'] and r['online'])
                r.pop('session')
                # 12/08: flatten the display position (station / phase / heading / *_since in server time)
                r.update(json.loads(r.pop('position') or '{}'))
            return dict(server_time=self.clock(), robots=robots, stock=self._stock(db),
                        start_blockers=self._next_blockers(db),
                        zone=dict(db.execute('SELECT id,owner,job_id,state,review FROM zone').fetchone()),
                        # 12/02: at most one job is ever open; 'job' is it (or the last one, to show its result)
                        job=self._current(db),
                        jobs=[self._job(db, r['id']) for r in db.execute('SELECT id FROM jobs ORDER BY created DESC LIMIT 20')],
                        source_mode=self._robot(db, 'supplier')['mode'],
                        destination=db.execute('SELECT destination FROM supplier_config').fetchone()[0])

    def _current(self, db):
        row = (db.execute("SELECT id FROM jobs WHERE deleted=0 AND status IN ('running','paused') ORDER BY created DESC LIMIT 1").fetchone()
               or db.execute('SELECT id FROM jobs ORDER BY created DESC LIMIT 1').fetchone())
        return self._job(db, row['id']) if row else None

    def _prepared(self, db, jid=None):
        blockers = self._blockers(db, jid)
        if blockers:
            raise Conflict(blockers[0]['text'], blockers[0]['code'], blockers)

    def _next_blockers(self, db):
        """What stops the next operator start/resume right now (empty while a job runs)."""
        if db.execute("SELECT 1 FROM jobs WHERE status='running'").fetchone():
            return []
        held = db.execute("SELECT id FROM jobs WHERE status='paused' ORDER BY created LIMIT 1").fetchone()
        return self._blockers(db, held['id'] if held else None)

    def _blockers(self, db, jid=None):
        """12/01: everything that stops a start/resume, each with who has to do what."""
        out = []
        def add(code, text, fix):
            out.append(dict(code=code, text=text, fix=fix))
        for actor in ('supplier', 'collector'):
            r = self._robot(db, actor)
            if not self._fresh(r['last_seen']):
                add('not_ready', ROLE_NAMES[actor]+' 연결 끊김', '젯봇 연결 프로그램(jetbot_supplier)과 젯봇 서버가 켜져 있는지 확인' if actor == 'supplier' else '수거·적재 AGV 프로그램이 켜져 있는지 확인')
            elif not r['ready']:
                why = r['reason'] or ''
                fix = ('젯봇 화면에서 로봇이 지금 있는 칸을 출발 칸으로 적용' if '출발' in why else
                       '젯봇 화면에서 실제 물건 상태 확인(운반 상태 정리)' if '물건 상태' in why else
                       '젯봇 화면에서 자세 초기화' if '초기화' in why else
                       '젯봇 화면에서 테두리 자동 등록' if '테두리' in why else
                       '젯봇 화면의 개별 작업을 정지' if '독립 작업' in why else
                       '표시된 이유를 해당 장비 화면에서 해결')
                add('not_ready', ROLE_NAMES[actor]+' 준비 미완료 · '+why, fix)
        z = dict(db.execute('SELECT * FROM zone').fetchone())
        same = jid is not None and z['job_id'] == jid
        if z['review']:
            add('zone_review', '인계 구역 현장 확인 필요 ('+ROLE_NAMES.get(z['owner'], '?')+'가 구역 안에 있었음)',
                '해당 로봇이 구역을 나오면 자동 해제. 작업을 종료하면 장비 정리 뒤 해제')
        elif z['owner'] and not (same and z['state'] == 'granted'):
            add('zone_busy', '인계 구역 사용 중 · '+ROLE_NAMES.get(z['owner'], z['owner'])+(' (이전 작업)' if not same else ''),
                '사용 중인 로봇이 끝내면 자동 해제. 이전 작업이면 그 작업을 종료')
        stock = self._stock(db)
        if not stock['trusted']:
            add('stock_unknown', '공급 재고 확인 필요', '젯봇 화면의 칸별 재고 확인(확인 필요 표시 해제)')
        elif not all(stock['counts'][c] >= stock['allocated'][c] for c in COLORS):
            add('stock_shortage', '할당된 공급 재고 부족', '젯봇 화면에서 재고 보충 또는 요청 수정')
        other = db.execute("SELECT id FROM jobs WHERE status IN ('running','paused') AND id<>?", (jid or '',)).fetchone()
        if other:
            add('busy', '다른 작업이 진행/정지 중 ('+other['id'][:8]+')', '그 작업을 끝까지 진행하거나 종료')
        # 12/23: the stacking AGV has no recovery after a failure, so its block of an ended job stays
        # 'collector_carry' forever. The operator already ended that job; it must not block the next one.
        carry = db.execute("""SELECT u.job_id FROM units u JOIN jobs j ON j.id=u.job_id WHERE u.job_id<>? AND
                              (u.state='supplier_carry' OR (u.state='collector_carry' AND j.status<>'ended'))""", (jid or '',)).fetchone()
        if carry:
            add('carrying', '이전 작업('+carry['job_id'][:8]+') 운반 중 기록이 남아 있음',
                '젯봇 화면에서 물건을 내려놓고 \'물건 내려놓음 · 운반 상태 정리\' → 빈손 확인 뒤 자동 정리'
                if self._job(db, carry['job_id'])['status'] == 'ended' else
                '이전 작업을 종료하면 공급 AGV가 빈손인지 확인 뒤 자동 정리')
        return out
        stock = self._stock(db)
        require(stock['trusted'], '공급 재고 확인이 필요합니다.', 'stock_unknown')
        require(all(stock['counts'][c] >= stock['allocated'][c] for c in COLORS), '할당된 공급 재고가 부족합니다.', 'stock_shortage')

    def operator(self, jid, action, body):
        with self.tx(by='operator') as db:
            j = self._job(db, jid)
            require(type(body.get('version')) is int and body['version'] == j['version'], '작업 상태가 바뀌었습니다. 새로 확인하세요.', 'version')
            if action == 'delete':
                db.execute("UPDATE units SET state='cancelled' WHERE job_id=? AND state='demand'", (jid,))
                db.execute("UPDATE jobs SET status='ended',deleted=1,reason='작업 삭제 · 장비 정리 대기',version=version+1 WHERE id=?", (jid,))
                return self._job(db, jid)
            require(not j['deleted'], '삭제된 작업입니다.')
            if action == 'resume':
                # 12/02: 낙하·보충 복구 없음 -> 현장 확인 체크·알림 확인 없이, 막는 것이 없으면 재개
                require(j['status'] == 'paused', '현재 상태에서는 재개할 수 없습니다.')
                self._prepared(db, jid)
                require(j['destination'] == db.execute('SELECT destination FROM supplier_config').fetchone()[0],
                        '공급 측 목적지가 변경됐습니다. 요청을 다시 확인하세요.', 'destination')
                db.execute("UPDATE jobs SET status='running',reason='',version=version+1 WHERE id=?", (jid,))
            elif action == 'pause':
                require(j['status'] == 'running', '진행 중인 작업이 아닙니다.')
                db.execute("UPDATE jobs SET status='paused',reason='운영자 정지',version=version+1 WHERE id=?", (jid,))
            elif action == 'end':
                require(j['status'] in ACTIVE, '종료할 수 없는 작업입니다.')
                db.execute("UPDATE units SET state='cancelled' WHERE job_id=? AND state='demand'", (jid,))
                # 12/01: ended jobs also go through the supplier cleanup (empty-hand check, unentered grant
                # release) so their records stop blocking the next request.
                db.execute("UPDATE jobs SET status='ended',deleted=1,reason='운영자 종료 · 장비 정리 대기',version=version+1 WHERE id=?", (jid,))
            else:
                raise Conflict('지원하지 않는 작업 명령입니다.', status=404)
            return self._job(db, jid)

    def delete_ack(self, body):
        with self.tx() as db:
            r=self._robot(db,'supplier')
            require(body.get('session')==r['session'], '삭제 확인 세션 오류', 'session')
            require(r['mode']=='hardware' and self._fresh(r['last_seen']), '공급 장비 연결 확인 필요')
            j=self._job(db,body.get('job_id'))
            require(j['deleted'], '삭제 요청이 없습니다.')
            # Only a stable, initialized hardware snapshot may reconcile an old
            # load record. Never infer empty hands from deletion or a timeout.
            if body.get('empty_confirmed') is True:
                old=list(db.execute("SELECT slot FROM units WHERE job_id=? AND state='supplier_carry'",(j['id'],)))
                db.execute("UPDATE units SET state='cancelled' WHERE job_id=? AND state='supplier_carry'", (j['id'],))
                if old:
                    db.execute('INSERT INTO events(event_id,actor,fingerprint,job_id,kind,created) VALUES(?,?,?,?,?,?)', (uuid.uuid4().hex,'supplier',json.dumps(body),j['id'],'load_reconciled',self.clock()))
            z=dict(db.execute('SELECT * FROM zone').fetchone())
            # Cancel the supplier's never-entered grant even if restart marked it for
            # review; an occupied zone remains intact. 12/08: not limited to a simulated
            # collector - the grant is the supplier's own and nobody is inside.
            if (body.get('empty_confirmed') is True and z['job_id']==j['id'] and
                z['owner']=='supplier' and z['state']=='granted'):
                db.execute("UPDATE zone SET owner=NULL,token=NULL,job_id=NULL,state='free',review=0 WHERE id=1")
            db.execute("UPDATE jobs SET deleted=2,reason='양쪽 작업 삭제 완료',version=version+1 WHERE id=? AND deleted=1", (j['id'],))
        return {'ok':True}

    def zone(self, actor, action, body):
        with self.tx() as db:
            r = self._robot(db, actor)
            z = dict(db.execute('SELECT * FROM zone').fetchone())
            if action == 'acquire':
                j = self._job(db, body.get('job_id'))
                require(j['status'] == 'running' and r['ready'] and self._fresh(r['last_seen']), '진입 가능한 작업·장비 상태가 아닙니다.')
                require(not z['review'], '구역 현장 확인이 필요합니다.', 'zone_review')
                if z['owner'] == actor and z['job_id'] == j['id']:
                    return z
                require(z['owner'] is None, '다른 로봇이 구역을 사용 중입니다. 구역 밖에서 대기하세요.', 'zone_busy')
                if actor == 'supplier':
                    # 12/22: only this job's blocks. A block left on the square by an ended job stayed 'handoff'
                    # forever and kept every later delivery waiting (the JetBot itself refuses an occupied square).
                    waiting = db.execute("SELECT COUNT(*) FROM units WHERE state='handoff' AND job_id=?", (j['id'],)).fetchone()[0]
                    require(waiting < HANDOFF_CAPACITY, '놓기 칸에 아직 수거되지 않은 블록이 있습니다. 수거 후 공급합니다.', 'handoff_full')
                # Check both peers before any new entry, not only the entrant.
                for peer in ('supplier', 'collector'):
                    p = self._robot(db, peer)
                    require(p['ready'] and self._fresh(p['last_seen']), '양쪽 연결·준비 확인이 필요합니다.', 'not_ready')
                token = secrets.token_urlsafe(24)
                db.execute("UPDATE zone SET owner=?,job_id=?,token=?,state='granted' WHERE id=1", (actor, j['id'], token))
            else:
                require(z['owner'] == actor and body.get('token') == z['token'], '구역 사용권이 일치하지 않습니다.', 'zone_token')
                # 12/01: the robot inside may still report leaving; that is what clears the site check.
                require(not z['review'] or action in ('exit', 'simulation-handoff'), '점유 상태 재확인 후 운영자 복구가 필요합니다.', 'zone_review')
                if action == 'enter':
                    require(r['ready'] and self._fresh(r['last_seen']), '장비 연결 확인이 필요합니다.')
                    j = self._job(db, z['job_id'])
                    require(j['status'] == 'running', '작업이 정지됐습니다. 진입하지 마세요.')
                    db.execute("UPDATE zone SET state='occupied' WHERE id=1")
                elif action == 'exit':
                    require(body.get('exit_confirmed') is True, '완전 퇴장 확인이 필요합니다.', 'exit')
                    db.execute("UPDATE zone SET owner=NULL,token=NULL,job_id=NULL,state='free',review=0 WHERE id=1")
                elif action == 'simulation-handoff':
                    require(actor=='supplier' and self._robot(db,'collector')['mode']=='simulation',
                            '3초 인계는 모의 적재 연결에서만 허용됩니다.',status=403)
                    j=self._job(db,z['job_id'])
                    require(body.get('arm_clear_confirmed') is True and
                            not any(u['state']=='supplier_carry' for u in j['units']), '공급 작업 종료·팔 복귀 확인이 필요합니다.')
                    handed=[u for u in j['units'] if u['state']=='handoff']
                    require(handed and all(self.clock()>=u['available_at'] for u in handed),
                            '내려놓기 확인 후 3초 대기 중입니다.','handoff_delay')
                    db.execute("UPDATE zone SET owner=NULL,token=NULL,job_id=NULL,state='free',review=0 WHERE id=1")
                elif action == 'cancel':
                    require(z['state']=='granted','진입된 구역은 예약 취소로 해제할 수 없습니다.')
                    db.execute("UPDATE zone SET owner=NULL,token=NULL,job_id=NULL,state='free' WHERE id=1")
                else:
                    raise Conflict('구역 명령 오류', status=404)
            return dict(db.execute('SELECT * FROM zone').fetchone())

    def commands(self, actor):
        with self.tx() as db:
            self._expire(db)
            r = self._robot(db, actor)
            row = db.execute("SELECT id FROM jobs WHERE status='running' ORDER BY created LIMIT 1").fetchone()
            if not row or not r['ready'] or not self._fresh(r['last_seen']):
                return dict(job=None, candidates=[])
            # Stale peer means hold position, including holding any object. Never auto-unlock.
            peer = self._robot(db, 'collector' if actor == 'supplier' else 'supplier')
            if not peer['ready'] or not self._fresh(peer['last_seen']):
                return dict(job=None, candidates=[])
            j = self._job(db, row['id'])
            if actor == 'supplier':
                # 12/08: the supplier fetches the next block right after a drop, even from the next layer
                # (bottom to top). Whether the handoff square is free is checked only before dropping
                # (zone acquire); a full square means waiting there with the block in hand.
                layer = self._supply_layer(j)
                candidates = [u for u in j['units'] if u['layer'] == layer and u['state'] in ('demand', 'supplier_carry')]
            else:
                candidates = [u for u in j['units'] if u['layer'] == j['stage'] and u['state'] in ('handoff', 'collector_carry') and
                              (u['state']!='handoff' or self.clock()>=u['available_at'])]
            # One object at a time per robot; do not start another pickup while carrying.
            carry = [u for u in candidates if u['state'].endswith('_carry')]
            return dict(job=j, candidates=carry or candidates)

    @staticmethod
    def _supply_layer(j):
        return min((u['layer'] for u in j['units'] if u['state'] in ('demand', 'supplier_carry')), default=None)

    def reserve(self, actor, jid, slot, attempt):
        require(actor == 'collector', '적재 측만 수거를 예약할 수 있습니다.', status=403)
        with self.tx() as db:
            j = self._job(db, jid)
            require(j['status'] == 'running', '작업이 정지 상태입니다.')
            u = next((u for u in j['units'] if u['slot'] == slot), None)
            require(u and u['state'] == 'handoff' and u['attempt'] == attempt and u['layer'] == j['stage'], '수거 가능한 물건이 아닙니다.')
            require(self.clock()>=u['available_at'],'내려놓기 후 3초 대기 중입니다.','handoff_delay')
            db.execute('UPDATE units SET reserved_by=? WHERE job_id=? AND slot=?', (actor, jid, slot))
        return {'ok': True}

    def supply_cycle(self,actor,body):
        require(actor=='supplier','공급 측 전용입니다.',status=403)
        cycle_id=body.get('cycle_id');require(isinstance(cycle_id,str) and 8<=len(cycle_id)<=128,'실행 주기 ID 오류',status=422)
        with self.tx() as db:
            j=self._job(db,body.get('job_id'))
            require(j['status']=='running','작업이 정지됐습니다.')
            r=self._robot(db,actor)
            require(body.get('session')==r['session'],'실행 세션 오류')
            units=[dict(slot=u['slot'],color=u['color'],attempt=u['attempt']) for u in j['units']
                   if u['state']=='demand' and u['layer']==self._supply_layer(j)]
            previous=db.execute('SELECT * FROM supply_cycles WHERE id=?',(cycle_id,)).fetchone()
            if previous:
                require(previous['job_id']==j['id'] and previous['session']==r['session'],'실행 주기 충돌')
                return dict(cycle_id=cycle_id,units=json.loads(previous['units']))
            require(units,'현재 공급할 블록이 없습니다.')
            require(not any(u['state']=='supplier_carry' for u in j['units']),'이미 공급 운반 중인 블록이 있습니다.')
            # 12/08: no handoff grant at the start any more; the supplier acquires it right before dropping.
            db.execute('INSERT INTO supply_cycles VALUES(?,?,?,?)',(cycle_id,j['id'],json.dumps(units),r['session']))
            return dict(cycle_id=cycle_id,units=units)

    def robot_fault(self,actor,body):
        with self.tx() as db:
            j=self._job(db,body.get('job_id'))
            require(actor in ('supplier','collector'),'로봇 권한이 필요합니다.',status=403)
            require(isinstance(body.get('reason'),str) and body['reason'],'실패 이유가 필요합니다.',status=422)
            if j['status']=='running':
                db.execute("UPDATE jobs SET status='paused',reason=?,version=version+1 WHERE id=?",
                           (ROLE_NAMES.get(actor,actor)+' · '+body['reason'][:500],j['id']))   # 12/07: 화면에 한글 로봇 이름
        return {'ok':True}

    def robot_resume(self, actor, body):
        """12/08: a robot that stopped the job by its own failure resumes it after the problem was
        handled on the robot itself (e.g. 'continue' on the JetBot screen). Operator stops and
        pauses caused by the other robot still need the operator's [재개]."""
        require(actor in ROLE_NAMES, '로봇 권한이 필요합니다.', status=403)
        other = 'collector' if actor == 'supplier' else 'supplier'
        with self.tx(by=actor) as db:
            j = self._job(db, body.get('job_id'))
            require(not j['deleted'] and j['status'] == 'paused', '정지된 작업이 아닙니다.')
            reason = j['reason'] or ''
            require(reason.startswith(ROLE_NAMES[actor]) and ROLE_NAMES[other] not in reason,
                    '이 로봇 때문에 멈춘 작업이 아닙니다. 운영 화면에서 재개하세요.', 'not_own_pause')
            self._prepared(db, j['id'])
            require(j['destination'] == db.execute('SELECT destination FROM supplier_config').fetchone()[0],
                    '공급 측 목적지가 변경됐습니다. 요청을 다시 확인하세요.', 'destination')
            db.execute("UPDATE jobs SET status='running',reason='',version=version+1 WHERE id=?", (j['id'],))
            return self._job(db, j['id'])

    def report(self, actor, body):
        event_id, kind = body.get('event_id'), body.get('kind')
        require(isinstance(event_id, str) and 8 <= len(event_id) <= 128, '이벤트 ID 오류', status=422)
        # 12/02: 낙하(loss)·보충(restock) 보고 없음 (복구 기능 미지원)
        expected = {'pick': 'supplier', 'drop': 'supplier', 'collect': 'collector', 'stack': 'collector'}
        require(kind in expected and actor == expected[kind], '역할에 허용되지 않은 이벤트입니다.', status=403)
        payload = json.dumps(body, sort_keys=True)
        with self.tx() as db:
            old = db.execute('SELECT * FROM events WHERE event_id=?', (event_id,)).fetchone()
            if old:
                require(old['actor'] == actor and old['fingerprint'] == payload, '같은 이벤트 ID의 내용이 다릅니다.', 'idempotency')
                return {'ok': True, 'duplicate': True}
            r = self._robot(db, actor)
            require(body.get('session') == r['session'], '이벤트 세션 오류', 'session')
            jid = body.get('job_id')
            j = self._job(db, jid)
            slot, attempt = body.get('slot'), body.get('attempt')
            require(type(slot) is int and type(attempt) is int, '물건 위치·시도 번호가 필요합니다.', status=422)
            u = next((u for u in j['units'] if u['slot'] == slot), None)
            require(u is not None and u['attempt'] == attempt, '현재 물건 시도와 다른 결과입니다.', 'attempt')
            cycle=db.execute('SELECT * FROM supply_cycles WHERE id=?',(body.get('cycle_id'),)).fetchone()
            physical=bool(cycle and actor=='supplier' and cycle['job_id']==jid and cycle['session']==r['session'] and
                          any(x['slot']==slot and x['attempt']==attempt for x in json.loads(cycle['units'])))
            if kind == 'drop' and physical:
                # 12/01: the block is physically in the square (durable JetBot record of a registered
                # cycle). Accept it even if the grant was reset while the bridge was down, and record
                # the supplier as the one inside so its exit/handoff closes the zone normally.
                z = db.execute('SELECT * FROM zone').fetchone()
                require(z['owner'] in (None, actor), '다른 로봇이 인계 구역을 사용 중입니다.', 'zone_busy')
                require(isinstance(body.get('zone_token'), str) and body['zone_token'], '구역 사용권이 필요합니다.', 'zone_token')
                db.execute("UPDATE zone SET owner=?,job_id=?,token=?,state='occupied' WHERE id=1", (actor, jid, body['zone_token']))
            elif kind in ('drop', 'collect'):
                z = db.execute('SELECT * FROM zone').fetchone()
                require(z['owner'] == actor and z['job_id'] == jid and z['token'] == body.get('zone_token') and
                        z['state'] == 'occupied' and not z['review'],
                        '인계 구역 진입 확인이 필요합니다.', 'zone_token')
            before, after = {'pick': ('demand','supplier_carry'), 'drop': ('supplier_carry','handoff'),
                             'collect': ('handoff','collector_carry'), 'stack': ('collector_carry','placed')}[kind]
            if kind=='pick' and physical and j['status']=='ended' and u['state']=='cancelled':
                # A confirmed physical result may arrive after cancellation; keep
                # the real load and debit, without restarting the ended request.
                before='cancelled'
            if kind == 'pick':
                require((j['status']=='running' and u['layer']==self._supply_layer(j)) or physical,
                        '현재 적재 단계의 물건만 집을 수 있습니다.', 'stage')
                require(physical or (r['ready'] and self._fresh(r['last_seen'])), '장비 준비 확인이 필요합니다.')
                if r['mode']=='hardware':
                    require(physical,'실물 공급 실행 주기 확인이 필요합니다.')
                require(not db.execute("SELECT 1 FROM units WHERE state='supplier_carry'").fetchone(), '이미 공급 운반 중입니다.')
                stock = db.execute('SELECT quantity FROM source_stock WHERE color=?', (u['color'],)).fetchone()[0]
                require(stock > 0, '실제 공급 재고가 부족합니다.', 'stock_shortage')
                require(u['state'] == before, '물건 상태가 맞지 않습니다.', 'unit_state')
                db.execute('UPDATE source_stock SET quantity=quantity-1 WHERE color=?', (u['color'],))
            elif kind == 'collect':
                require(j['status'] == 'running' and u['reserved_by'] == actor and u['layer'] == j['stage'], '수거 예약·현재 단계 확인이 필요합니다.')
                require(not db.execute("SELECT 1 FROM units u JOIN jobs j ON j.id=u.job_id WHERE u.state='collector_carry' AND j.status<>'ended'").fetchone(), '이미 적재 운반 중입니다.')
            elif kind == 'stack':
                require(body.get('stable_confirmed') is True, '안정적 적재 성공 확인이 필요합니다.')
                if u['layer']:
                    lower = db.execute('SELECT state FROM units WHERE job_id=? AND slot=?', (jid, slot-3)).fetchone()
                    require(lower and lower['state'] == 'placed', '아래 받침 블록이 확인되지 않았습니다.', 'support')
            require(u['state'] == before, '물건 상태가 맞지 않습니다.', 'unit_state')
            db.execute('UPDATE units SET state=?,reserved_by=NULL WHERE job_id=? AND slot=?', (after, jid, slot))
            if kind=='drop':
                db.execute('UPDATE units SET available_at=? WHERE job_id=? AND slot=?',(self.clock()+3,jid,slot))
            if kind == 'stack':
                remaining = db.execute("SELECT 1 FROM units WHERE job_id=? AND state<>'placed'", (jid,)).fetchone()
                if not remaining and j['status'] != 'ended':
                    db.execute("UPDATE jobs SET status='completed',deleted=1,reason='작업 완료 · 자동 정리 대기' WHERE id=?", (jid,))
            db.execute('UPDATE jobs SET version=version+1 WHERE id=?', (jid,))
            db.execute('INSERT INTO events(event_id,actor,fingerprint,job_id,kind,created) VALUES(?,?,?,?,?,?)', (event_id, actor, payload, jid, kind, self.clock()))
            return {'ok': True, 'duplicate': False}

    def record(self, actor, body):
        """12/11: operation records from a robot (run start/end, every pick attempt, lap failure).
        Idempotent by event_id like report(), but never changes jobs, units, stock or the zone,
        so a late or repeated record cannot affect dispatch. No session check: records may arrive
        after a reconnect and must still be kept."""
        def text(v, n):
            return v[:n] if isinstance(v, str) else None
        def number(v):
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
        event_id, kind = body.get('event_id'), body.get('kind')
        require(isinstance(event_id, str) and 8 <= len(event_id) <= 128, '이벤트 ID 오류', status=422)
        require(kind in RECORD_KINDS, '지원하지 않는 기록 종류입니다.', status=422)
        run_id, job_id, ts = body.get('run_id'), body.get('job_id'), number(body.get('ts'))
        require(run_id is None or (isinstance(run_id, str) and 8 <= len(run_id) <= 128), '실행 ID 오류', status=422)
        require(job_id is None or (isinstance(job_id, str) and 0 < len(job_id) <= 128), '작업 ID 오류', status=422)
        require(ts is not None and ts > 0, '기록 시각이 필요합니다.', status=422)
        data = body.get('data') if body.get('data') is not None else {}
        require(isinstance(data, dict), '기록 내용 오류', status=422)
        payload = json.dumps(body, sort_keys=True)
        require(len(payload) <= 8000, '기록이 너무 깁니다.', status=422)
        with self.tx() as db:
            self._robot(db, actor)
            old = db.execute('SELECT * FROM events WHERE event_id=?', (event_id,)).fetchone()
            if old:
                require(old['actor'] == actor and old['fingerprint'] == payload, '같은 이벤트 ID의 내용이 다릅니다.', 'idempotency')
                return {'ok': True, 'duplicate': True}
            db.execute('INSERT INTO events(event_id,actor,fingerprint,job_id,kind,created,run_id) VALUES(?,?,?,?,?,?,?)',
                       (event_id, actor, payload, job_id, kind, self.clock(), run_id))
            if kind in ('run_started', 'run_ended') and run_id:
                db.execute('INSERT OR IGNORE INTO runs(run_id,robot,job_id) VALUES(?,?,?)', (run_id, actor, job_id))
                if kind == 'run_started':
                    db.execute('UPDATE runs SET started=?,resumed=? WHERE run_id=?', (ts, int(data.get('resumed') is True), run_id))
                else:
                    dirs = [d[:80] for d in (data.get('drive_dirs') or []) if isinstance(d, str)][:50]
                    db.execute('UPDATE runs SET ended=?,end_reason=?,drive_dirs=? WHERE run_id=?',
                               (ts, text(data.get('end_reason'), 40) or 'unknown', json.dumps(dirs), run_id))
            elif kind == 'pick_attempt':
                wanted = [c for c in (data.get('wanted') or []) if isinstance(c, str)][:6]
                db.execute('INSERT INTO pick_attempts(event_id,robot,run_id,job_id,station,wanted,color,result,reason_code,detail,duration_s,ts)'
                           ' VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                           (event_id, actor, run_id, job_id, text(data.get('station'), 40), ','.join(c[:20] for c in wanted),
                            text(data.get('color'), 20), text(data.get('result'), 40) or 'unknown',
                            text(data.get('reason_code'), 40) or text(data.get('result'), 40) or 'unknown',
                            text(data.get('detail'), 300) or '', number(data.get('duration_s')), ts))
        return {'ok': True, 'duplicate': False}

    PHOTO_MAX_BYTES = 1_000_000
    PHOTO_KINDS = ('pick_attempt', 'lap_fail')

    def photo_dir(self):
        return Path(self.path).parent/'photos'

    def store_photo(self, actor, event_id, name, sha256, data):
        """12/11: one failure photo for a record already received (pick attempt or lap failure).
        The file is written under photos/<day>/ before its row, so a listed photo always exists.
        Idempotent by (event_id, name) + checksum."""
        require(isinstance(event_id, str) and 8 <= len(event_id) <= 128, '이벤트 ID 오류', status=422)
        require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,40}\.(jpg|png)', name or ''), '사진 이름 오류', status=422)
        require(isinstance(sha256, str) and re.fullmatch(r'[0-9a-f]{64}', sha256 or ''), '체크섬 형식 오류', status=422)
        require(0 < len(data) <= self.PHOTO_MAX_BYTES, '사진 크기 오류', status=422)
        require(hashlib.sha256(data).hexdigest() == sha256, '체크섬이 맞지 않습니다.', 'checksum', status=422)
        png = name.endswith('.png')
        require(data[:4] == b'\x89PNG' if png else data[:3] == b'\xff\xd8\xff', '사진 형식 오류', status=422)
        with self.tx() as db:
            event = db.execute('SELECT actor,kind,job_id,run_id FROM events WHERE event_id=?', (event_id,)).fetchone()
            require(event is not None, '기록이 아직 없습니다.', 'record_missing', status=409)
            require(event['actor'] == actor and event['kind'] in self.PHOTO_KINDS, '사진을 붙일 수 없는 기록입니다.', status=422)
            old = db.execute('SELECT sha256 FROM photos WHERE event_id=? AND name=?', (event_id, name)).fetchone()
            if old:
                require(old['sha256'] == sha256, '같은 사진 이름의 내용이 다릅니다.', 'idempotency')
                return {'ok': True, 'duplicate': True}
            now = self.clock()
            rel = '%s/%s_%s' % (time.strftime('%Y%m%d', time.localtime(now)), event_id, name)
            target = self.photo_dir()/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix('.part')
            tmp.write_bytes(data)
            tmp.replace(target)
            db.execute('INSERT INTO photos(event_id,robot,kind,job_id,run_id,name,file,size,sha256,ts) VALUES(?,?,?,?,?,?,?,?,?,?)',
                       (event_id, actor, event['kind'], event['job_id'], event['run_id'], name, rel, len(data), sha256, now))
        return {'ok': True, 'duplicate': False}
