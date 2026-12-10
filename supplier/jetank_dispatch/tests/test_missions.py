import copy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from controller import MissionController
from simulation import SimRobot
from store import Store, initial_state


class FastRobot(SimRobot):
    def wait(self,seconds):
        if self.cancel.is_set():
            raise InterruptedError("정지")


class Missions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "state.db"
        self.store = Store(self.path)
        self.robot = FastRobot()
        self.controller = MissionController(self.store,self.robot,{})
        self.stations = initial_state()["stations"]
        self.stations["yellow"]["role"] = "dropoff"
        self.stations["blue"]["inventory"]["blue"] = 2
        self.controller.configure(self.stations)
        self.controller.initialize("clockwise")
        self.controller.worker.join(2)
        self.request = dict(destination="yellow",color="blue",quantity=2,direction="clockwise")

    def tearDown(self):
        self.controller.stop()
        if self.controller.worker:
            self.controller.worker.join(3)
        self.store.db.close()
        self.temp.cleanup()

    def complete(self):
        self.controller.start(self.request)
        self.controller.worker.join(3)
        self.assertFalse(self.controller.worker.is_alive())
        return self.store.snapshot()

    def test_success_and_persistence(self):
        s = self.complete()
        self.assertEqual(s["phase"],"completed")
        self.assertEqual(s["mission"]["delivered"],2)
        self.assertEqual(s["stations"]["blue"]["inventory"]["blue"],0)
        self.assertEqual(s["stations"]["yellow"]["inventory"]["blue"],2)
        reopened = Store(self.path)
        self.assertEqual(reopened.snapshot()["mission"]["delivered"],2)
        reopened.db.close()

    def test_initialization_is_required_and_failure_not_ready(self):
        self.controller.initialized=False
        with self.assertRaises(ValueError):
            self.controller.start(self.request)
        def fail(direction):
            raise RuntimeError("arrival failed")
        self.robot.initialize=fail
        self.controller.initialize("clockwise")
        self.controller.worker.join(2)
        self.assertFalse(self.controller.initialized)
        self.assertEqual(self.store.snapshot()["phase"],"error")

    def test_missing_inventory_retained_and_warning_persistent(self):
        self.robot.missing.add("blue")
        s = self.complete()
        self.assertEqual(s["phase"],"error")
        self.assertTrue(s["stations"]["blue"]["needs_check"])
        self.assertEqual(s["stations"]["blue"]["inventory"]["blue"],2)
        self.store.change(lambda state:state.update(alert=None))
        self.assertTrue(self.store.snapshot()["stations"]["blue"]["needs_check"])

    def test_start_refused_when_registered_stock_is_short(self):
        before = self.store.snapshot()
        self.request["quantity"] = 3
        with self.assertRaises(ValueError) as caught:
            self.controller.start(self.request)
        self.assertIn("파랑: 요청 3개", str(caught.exception))
        self.assertIn("등록 재고 2개", str(caught.exception))
        self.assertEqual(self.store.snapshot()["mission"], before["mission"])

    def test_resume_continues_with_progress(self):
        self.stations["purple"]["inventory"]["blue"] = 1
        self.controller.configure(self.stations)
        self.robot.missing.add("purple")
        self.request["quantity"] = 3
        s = self.complete()
        self.assertEqual(s["phase"],"error")
        self.assertEqual(s["mission"]["delivered"],2)
        mission_id = s["mission"]["id"]
        self.robot.missing.clear()
        self.controller.resume()
        self.controller.worker.join(3)
        s = self.store.snapshot()
        self.assertEqual(s["phase"],"completed")
        self.assertEqual(s["mission"]["id"],mission_id)
        self.assertEqual(s["mission"]["delivered"],3)
        self.assertEqual(s["stations"]["purple"]["inventory"]["blue"],0)
        self.assertTrue(any("이어서 시작" in e["message"] for e in s["events"]))

    def test_central_resume_waits_for_stock_check(self):
        # 12/10: 중앙 연동 작업은 '확인 필요' 칸이 남으면 이어서 시작 불가 (중앙도 재개를 막음) -> 확인 완료 후 가능
        self.stations["purple"]["inventory"]["blue"] = 1
        self.controller.configure(self.stations)
        self.robot.missing.add("purple")
        self.request["quantity"] = 3
        s = self.complete()
        self.assertEqual(s["phase"],"error")
        self.assertTrue(s["stations"]["purple"]["needs_check"])
        self.store.change(lambda st: st["mission"].update(external=dict(cycle_id="c"*8,job_id="j"*8,units=[])))
        self.robot.missing.clear()
        with self.assertRaises(ValueError) as e:
            self.controller.resume()
        self.assertIn("보라 칸", str(e.exception))
        self.controller.clear_check("purple")
        s = self.store.snapshot()
        self.assertFalse(s["stations"]["purple"]["needs_check"])
        self.assertEqual(s["stations"]["purple"]["inventory"]["blue"],1)   # 재고 숫자는 그대로
        self.controller.resume()   # 이제는 막히지 않음 (중앙 연동 작업이라 이후 진행은 중앙 허가를 기다림)
        self.assertTrue(any("이어서 시작" in e["message"] for e in self.store.snapshot()["events"]))

    def test_resume_refused_while_carrying_or_completed(self):
        s = self.complete()
        self.assertEqual(s["phase"],"completed")
        with self.assertRaises(ValueError):
            self.controller.resume()
        self.store.change(lambda state: state.update(phase="error", carrying=dict(color="blue",source="blue")))
        with self.assertRaises(ValueError):
            self.controller.resume()

    def test_unseen_cube_asks_for_stock_check(self):
        self.robot.missing.add("blue")
        s = self.complete()
        self.assertTrue(s["stations"]["blue"]["note"].startswith("재고 확인 필요"))

    def test_seen_but_not_grasped_asks_for_position_reset(self):
        original = self.robot.pick
        self.robot.pick = lambda color, station: "missed" if station == "blue" else original(color, station)
        s = self.complete()
        self.assertTrue(s["stations"]["blue"]["needs_check"])
        self.assertTrue(s["stations"]["blue"]["note"].startswith("큐브 위치 재설정 필요"))
        self.assertEqual(s["stations"]["blue"]["inventory"]["blue"],2)

    def test_delivery_failure_keeps_carrying_and_source_decrement(self):
        self.robot.place = lambda destination:False
        s = self.complete()
        self.assertEqual(s["phase"],"error")
        self.assertEqual(s["stations"]["blue"]["inventory"]["blue"],1)
        self.assertEqual(s["stations"]["yellow"]["inventory"]["blue"],0)
        self.assertIsNotNone(s["carrying"])
        with self.assertRaises(ValueError):
            self.controller.start(self.request)

    def test_stop_after_pick_preserves_inventory(self):
        def pick(color,station):
            self.controller.cancel.set()
            return "picked"
        self.robot.pick = pick
        s = self.complete()
        self.assertEqual(s["phase"],"stopped")
        self.assertEqual(s["stations"]["blue"]["inventory"]["blue"],1)
        self.assertIsNotNone(s["carrying"])

    def test_stop_after_place_commits_delivery(self):
        def place(destination):
            self.controller.cancel.set()
            return True
        self.robot.place = place
        s = self.complete()
        self.assertEqual(s["phase"],"stopped")
        self.assertEqual(s["mission"]["delivered"],1)
        self.assertIsNone(s["carrying"])

    def test_reject_invalid_and_parallel_jobs(self):
        for field,value in (("quantity",0),("quantity",True),("direction","reverse"),("destination","blue")):
            request = dict(self.request)
            request[field] = value
            with self.assertRaises(ValueError):
                self.controller.start(request)
        entered,release = threading.Event(),threading.Event()
        def prepare(direction):
            entered.set()
            release.wait(2)
        self.robot.prepare = prepare
        self.controller.start(self.request)
        self.assertTrue(entered.wait(1))
        try:
            with self.assertRaises(ValueError):
                self.controller.start(self.request)
            with self.assertRaises(ValueError):
                self.controller.configure(self.stations)
        finally:
            self.controller.cancel.set()
            release.set()
            self.controller.worker.join(2)

    def test_remaining_quantity_shortage(self):
        # registered stock covers 3, but the purple cube is physically missing
        self.stations["purple"]["inventory"]["blue"] = 1
        self.controller.configure(self.stations)
        self.robot.missing.add("purple")
        self.request["quantity"] = 3
        s = self.complete()
        self.assertEqual(s["phase"],"error")
        self.assertEqual(s["mission"]["delivered"],2)
        self.assertIn("한 바퀴",s["alert"])

    def test_counterclockwise(self):
        self.request["direction"] = "counterclockwise"
        self.assertEqual(self.complete()["phase"],"completed")

    def test_empty_lap_popup_at_start_preserves_stage_and_can_resume(self):
        self.controller.set_start_station('orange')
        self.robot.missing.add('blue')
        before=self.store.snapshot()['stations']['blue']['inventory']['blue']
        s=self.complete()
        self.assertIn('출발 칸(주황)으로 돌아와 정지',s['alert'])
        self.assertIn('1순위 · 파랑 2개',s['alert'])
        self.assertIn('멈춘 작업 이어서 시작',s['alert'])
        self.assertEqual(s['mission']['delivered'],0)
        self.assertEqual(s['stations']['blue']['inventory']['blue'],before)
        self.robot.missing.clear()
        self.controller.resume()
        self.controller.worker.join(3)
        self.assertEqual(self.store.snapshot()['phase'],'completed')

    def test_lap_message_does_not_claim_return_to_start_at_another_station(self):
        self.robot.missing.add('blue')
        s=self.complete()
        self.assertIn('현재 정지 칸:',s['alert'])
        self.assertNotIn('출발 칸(',s['alert'])

    def test_failed_commit_rolls_back_memory(self):
        before = self.store.snapshot()
        with self.assertRaises(ValueError):
            self.store.change(lambda s:s.update(invalid=float("nan")))
        self.assertEqual(self.store.snapshot(),before)


if __name__ == "__main__":
    unittest.main()
