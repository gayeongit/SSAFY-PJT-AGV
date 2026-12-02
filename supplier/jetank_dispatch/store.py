"""Durable mission state. A single transaction commits inventory and progress."""
import copy
import json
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
