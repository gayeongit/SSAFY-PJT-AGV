"""Durable mission state. A single transaction commits inventory and progress."""
import copy
import json
import os
import sqlite3
import threading
import time

COLORS = ("red", "blue", "purple", "green", "orange", "yellow")
OBJECT_COLORS = ("red", "blue", "green")


def initial_state():
    return {
        "stations": {c: {"role": "pickup", "inventory": {k: 0 for k in OBJECT_COLORS},
                          "needs_check": False, "note": ""} for c in COLORS},
        "mission": None, "phase": "idle", "current_station": None,
        "carrying": None, "alert": None, "events": [], "revision": 0,
    }


class Store:
    def __init__(self, path):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        # 12/11: operation-record outbox for the central dashboard. Kept out of the state JSON so the
        # state stays small; the bridge reads the oldest ones and acknowledges them.
        self.db.execute("CREATE TABLE IF NOT EXISTS records (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "event_id TEXT UNIQUE NOT NULL, body TEXT NOT NULL)")
        # 12/11: failure-photo outbox (copies under data/record_photos; deleted once central has them)
        self.db.execute("CREATE TABLE IF NOT EXISTS photos (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "event_id TEXT NOT NULL, name TEXT NOT NULL, path TEXT NOT NULL, "
                        "size INTEGER NOT NULL, sha256 TEXT NOT NULL, UNIQUE(event_id, name))")
        row = self.db.execute("SELECT body FROM state WHERE id=1").fetchone()
        self.state = json.loads(row[0]) if row else initial_state()
        self.change(lambda s: None)

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.state)

    def change(self, fn):
        with self.lock:
            candidate = copy.deepcopy(self.state)
            fn(candidate)
            candidate["revision"] += 1
            body = json.dumps(candidate, ensure_ascii=False, allow_nan=False)
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO state(id,body) VALUES(1,?)", (body,))
            self.state = candidate
            return copy.deepcopy(candidate)

    RECORD_LIMIT = 2000   # oldest records are dropped past this (central unreachable for a long time)

    def add_record(self, body):
        with self.lock:
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO records(event_id,body) VALUES(?,?)",
                                (body["event_id"], json.dumps(body, ensure_ascii=False, allow_nan=False)))
                self.db.execute("DELETE FROM records WHERE seq <= (SELECT MAX(seq) FROM records) - ?", (self.RECORD_LIMIT,))

    def pending_records(self, limit=20):
        with self.lock:
            rows = self.db.execute("SELECT body FROM records ORDER BY seq LIMIT ?", (limit,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def ack_records(self, event_ids):
        with self.lock:
            with self.db:
                self.db.executemany("DELETE FROM records WHERE event_id=?", [(i,) for i in event_ids])

    PHOTO_LIMIT = 200    # oldest photo copies are dropped past this (central unreachable for a long time)

    def add_photo(self, event_id, name, path, size, sha256):
        dropped = []
        with self.lock:
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO photos(event_id,name,path,size,sha256) VALUES(?,?,?,?,?)",
                                (event_id, name, str(path), int(size), sha256))
                limit = "SELECT MAX(id) - ? FROM photos"
                dropped = [r[0] for r in self.db.execute("SELECT path FROM photos WHERE id <= (" + limit + ")", (self.PHOTO_LIMIT,))]
                self.db.execute("DELETE FROM photos WHERE id <= (" + limit + ")", (self.PHOTO_LIMIT,))
        self._remove_files(dropped)

    def pending_photos(self, limit=5):
        with self.lock:
            rows = self.db.execute("SELECT id,event_id,name,size,sha256 FROM photos ORDER BY id LIMIT ?", (limit,)).fetchall()
        return [dict(id=r[0], event_id=r[1], name=r[2], size=r[3], sha256=r[4]) for r in rows]

    def photo_path(self, photo_id):
        with self.lock:
            row = self.db.execute("SELECT path FROM photos WHERE id=?", (photo_id,)).fetchone()
        return row[0] if row else None

    def ack_photos(self, ids):
        with self.lock:
            with self.db:
                paths = [r[0] for i in ids for r in self.db.execute("SELECT path FROM photos WHERE id=?", (i,))]
                self.db.executemany("DELETE FROM photos WHERE id=?", [(i,) for i in ids])
        self._remove_files(paths)

    @staticmethod
    def _remove_files(paths):
        for path in paths:
            try:
                os.remove(path)
            except OSError:
                pass

    @staticmethod
    def event(state, text):
        state["events"].append({"time": time.time(), "message": text})
        state["events"] = state["events"][-200:]


def validate_stations(stations):
    if not isinstance(stations, dict) or set(stations) != set(COLORS):
        raise ValueError("여섯 칸의 역할과 재고를 입력하세요")
    clean = {}
    for color in COLORS:
        row = stations[color]
        if row.get("role") not in ("pickup", "dropoff"):
            raise ValueError("칸 역할 오류")
        counts = row.get("inventory", {})
        if set(counts) != set(OBJECT_COLORS):
            raise ValueError("물건 색별 재고를 입력하세요")
        if any(type(v) is not int or not 0 <= v <= 999 for v in counts.values()):
            raise ValueError("재고는 0~999 정수입니다")
        clean[color] = dict(role=row["role"], inventory=counts.copy(), needs_check=False, note="")
    return clean
