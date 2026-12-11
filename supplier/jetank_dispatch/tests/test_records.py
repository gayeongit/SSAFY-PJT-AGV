"""12/11: operation records for the central dashboard (run start/end, pick attempts, lap failure)."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from controller import MissionController
from simulation import SimRobot
from store import Store, initial_state


class FastRobot(SimRobot):
    def wait(self,seconds):
        if self.cancel.is_set():
            raise InterruptedError("정지")


class Records(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.store=Store(Path(self.temp.name)/"state.db")
        self.robot=FastRobot()
        self.controller=MissionController(self.store,self.robot,{})
        stations=initial_state()["stations"]
        stations["yellow"]["role"]="dropoff"
        stations["blue"]["inventory"]["blue"]=2
        self.controller.configure(stations)
        self.controller.initialize("clockwise")
        self.controller.worker.join(2)
        self.request=dict(destination="yellow",color="blue",quantity=2,direction="clockwise")

    def tearDown(self):
        self.controller.stop()
        if self.controller.worker:
            self.controller.worker.join(3)
        self.store.db.close()
        self.temp.cleanup()

    def run_job(self):
        self.controller.start(self.request)
        self.controller.worker.join(3)
        self.assertFalse(self.controller.worker.is_alive())
        return self.store.pending_records(200)

    def test_successful_run_records_start_picks_and_end(self):
        recs=self.run_job()
        kinds=[r["kind"] for r in recs]
        self.assertEqual(kinds[0],"run_started")
        self.assertEqual(kinds[-1],"run_ended")
        picks=[r for r in recs if r["kind"]=="pick_attempt"]
        self.assertEqual([p["data"]["result"] for p in picks],["picked","picked"])
        self.assertEqual(picks[0]["data"]["station"],"blue")
        self.assertEqual(picks[0]["data"]["color"],"blue")
        self.assertEqual(len({r["run_id"] for r in recs}),1)
        self.assertEqual(recs[-1]["data"]["end_reason"],"completed")

    def test_lap_failure_and_missed_pick_are_recorded(self):
        self.robot.missing.add("blue")
        recs=self.run_job()
        kinds=[r["kind"] for r in recs]
        self.assertIn("lap_fail",kinds)
        pick=next(r for r in recs if r["kind"]=="pick_attempt")
        self.assertEqual(pick["data"]["result"],"not_found")
        self.assertEqual(pick["data"]["reason_code"],"not_found")
        self.assertEqual(recs[-1]["data"]["end_reason"],"error")

    def test_reason_code_from_pick_log(self):
        root=Path(self.temp.name)/"robot"
        (root/"data").mkdir(parents=True)
        log=root/"data"/"pick_log.csv"
        log.write_text("time,station,color,result,reach_mm,arm_x,pan,cx,bottom_y\n01:00,blue,blue,picked,120,,,,\n",encoding="utf-8")
        self.robot.root=root
        original=self.robot.pick
        def pick(color,station):
            with open(str(log),"a",encoding="utf-8") as f:
                f.write("02:00,{},{},aim_lost,,,,,\n02:01,{},{},out_of_reach,185.3,,,,\n".format(station,color,station,color))
            return "missed"
        self.robot.pick=pick
        recs=self.run_job()
        self.robot.pick=original
        pick_rec=next(r for r in recs if r["kind"]=="pick_attempt")
        self.assertEqual(pick_rec["data"]["reason_code"],"out_of_reach")    # older rows in the file are ignored
        self.assertEqual(pick_rec["data"]["detail"],"aim_lost > out_of_reach")
        self.assertEqual(pick_rec["data"]["reach_mm"],"185.3")

    def test_drive_folders_are_listed_on_run_end(self):
        class Folder:
            def __init__(self,name):self.name=name
        self.robot.drive_dir=Folder("1211_090000")
        recs=self.run_job()
        self.assertEqual(recs[-1]["data"]["drive_dirs"],["1211_090000"])

    def test_previous_run_folder_is_not_listed_again(self):
        class Folder:
            def __init__(self,name):self.name=name
        self.robot.drive_dir=Folder("1211_080000")       # left over from the previous run
        original=self.robot.prepare
        def prepare(direction):
            self.robot.drive_dir=Folder("1211_090000")   # the driving code opens a new folder
            return original(direction)
        self.robot.prepare=prepare
        recs=self.run_job()
        self.assertEqual(recs[-1]["data"]["drive_dirs"],["1211_090000"])

    def test_ack_removes_and_limit_drops_oldest(self):
        recs=self.run_job()
        self.store.ack_records([recs[0]["event_id"]])
        self.assertNotIn(recs[0]["event_id"],[r["event_id"] for r in self.store.pending_records(200)])
        self.store.RECORD_LIMIT=3
        for i in range(5):
            self.store.add_record(dict(event_id="extra-{:04d}".format(i),kind="lap_fail",data={}))
        left=[r["event_id"] for r in self.store.pending_records(200)]
        self.assertEqual(left,["extra-0002","extra-0003","extra-0004"])

    def test_record_failure_never_breaks_the_mission(self):
        def broken(body):
            raise OSError("disk full")
        self.store.add_record=broken
        self.run_job()
        self.assertEqual(self.store.snapshot()["phase"],"completed")


if __name__=="__main__":
    unittest.main()
