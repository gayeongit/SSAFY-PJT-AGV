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

    # ---------- 12/11: failure photos ----------
    def scan_folder(self, root, started_ms):
        import cv2, numpy as np
        folder=root/"data"/"scans"/str(started_ms)
        diag=folder/"diagnostics"/"abc123"
        diag.mkdir(parents=True)
        image=np.zeros((480,960,3),np.uint8)
        for name in ("left_00_debug.png","left_01_debug.png","right_00_debug.png"):
            cv2.imwrite(str(diag/name),image)
        cv2.imwrite(str(folder/"left_0.jpg"),image)
        cv2.imwrite(str(folder/"target_aim0.png"),image)
        cv2.imwrite(str(folder/"target_aim1_lost.png"),image)
        return folder

    def test_failed_pick_sends_scan_overlays_and_last_aim(self):
        import time as clock
        root=Path(self.temp.name)/"robot"
        (root/"data").mkdir(parents=True)
        self.robot.root=root
        def pick(color,station):
            self.scan_folder(root,int(clock.time()*1000))
            return "missed"
        self.robot.pick=pick
        recs=self.run_job()
        failed=[r["event_id"] for r in recs if r["kind"]=="pick_attempt"]
        photos=self.store.pending_photos(50)
        self.assertEqual({p["event_id"] for p in photos},{failed[0]})
        first=[p for p in photos if p["event_id"]==failed[0]]
        self.assertEqual([p["name"] for p in first],["1.jpg","2.jpg","3.jpg"])   # 2 side overlays + last aim
        import cv2, numpy as np
        path=self.store.photo_path(first[0]["id"])
        image=cv2.imdecode(np.frombuffer(open(path,"rb").read(),np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(image.shape[1],640)                                   # scaled down for sending
        self.assertTrue(path.startswith(str(root/"data"/"record_photos")))

    def test_successful_pick_sends_no_photos(self):
        root=Path(self.temp.name)/"robot"
        (root/"data"/"scans"/"1").mkdir(parents=True)
        self.robot.root=root
        self.run_job()
        self.assertEqual(self.store.pending_photos(50),[])

    def test_lap_failure_sends_current_camera_view(self):
        root=Path(self.temp.name)/"robot"
        (root/"data").mkdir(parents=True)
        self.robot.root=root
        self.robot.missing.add("blue")
        self.robot.camera_jpeg=lambda:b"\xff\xd8\xff\xe0 fake jpeg"
        recs=self.run_job()
        lap=next(r for r in recs if r["kind"]=="lap_fail")
        photos=[p for p in self.store.pending_photos(50) if p["event_id"]==lap["event_id"]]
        self.assertEqual([p["name"] for p in photos],["1.jpg"])
        self.assertEqual(open(self.store.photo_path(photos[0]["id"]),"rb").read(),b"\xff\xd8\xff\xe0 fake jpeg")

    def test_photo_ack_deletes_copy_and_limit_drops_oldest(self):
        folder=Path(self.temp.name)/"copies"
        folder.mkdir()
        for i in range(4):
            (folder/str(i)).write_bytes(b"x")
            self.store.add_photo("event-{}".format(i),"1.jpg",str(folder/str(i)),1,"0"*64)
        first=self.store.pending_photos(50)[0]
        self.store.ack_photos([first["id"]])
        self.assertFalse((folder/"0").exists())
        self.store.PHOTO_LIMIT=2
        (folder/"9").write_bytes(b"x")
        self.store.add_photo("event-9","1.jpg",str(folder/"9"),1,"0"*64)
        self.assertEqual([p["event_id"] for p in self.store.pending_photos(50)],["event-3","event-9"])
        self.assertFalse((folder/"1").exists() or (folder/"2").exists())

    def test_photo_failure_never_breaks_the_mission(self):
        root=Path(self.temp.name)/"robot"
        (root/"data").mkdir(parents=True)
        self.robot.root=root
        self.robot.missing.add("blue")
        self.robot.camera_jpeg=lambda:b"jpeg"
        def broken(*args):
            raise OSError("disk full")
        self.store.add_photo=broken
        recs=self.run_job()
        self.assertIn("lap_fail",[r["kind"] for r in recs])
        self.assertEqual(self.store.snapshot()["phase"],"error")   # the lap failure itself, nothing else


class PhotoRoutes(unittest.TestCase):
    def setUp(self):
        import threading
        from server import App, Handler, ThreadingHTTPServer
        self.temp=tempfile.TemporaryDirectory()
        self.app=App(Path(self.temp.name))
        self.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.server.app=self.app
        threading.Thread(target=self.server.serve_forever,daemon=True).start()
        self.url="http://127.0.0.1:{}".format(self.server.server_address[1])

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.app.store.db.close()
        self.temp.cleanup()

    def call(self, path, body=None):
        import json, urllib.request
        req=urllib.request.Request(self.url+path,data=None if body is None else json.dumps(body).encode(),
                                   headers={"Authorization":"Bearer "+self.app.key,"Content-Type":"application/json"},
                                   method="GET" if body is None else "POST")
        return urllib.request.urlopen(req,timeout=3)

    def test_bridge_lists_fetches_and_acks_photos(self):
        import json, urllib.error
        copy=Path(self.temp.name)/"photo.jpg"
        copy.write_bytes(b"\xff\xd8\xffjpeg")
        self.app.store.add_photo("event-0001","1.jpg",str(copy),7,"a"*64)
        state=json.load(self.call("/api/state"))
        self.assertTrue(state["dispatch_capabilities"]["photos"])
        photo=state["photo_events"][0]
        self.assertEqual((photo["event_id"],photo["name"],photo["size"]),("event-0001","1.jpg",7))
        res=self.call("/api/record-photo?id={}".format(photo["id"]))
        self.assertEqual((res.headers["Content-Type"],res.read()),("image/jpeg",b"\xff\xd8\xffjpeg"))
        self.call("/api/photo-ack",dict(ids=[photo["id"]]))
        self.assertEqual(json.load(self.call("/api/state"))["photo_events"],[])
        self.assertFalse(copy.exists())
        with self.assertRaises(urllib.error.HTTPError) as missing:
            self.call("/api/record-photo?id={}".format(photo["id"]))
        self.assertEqual(missing.exception.code,404)


if __name__=="__main__":
    unittest.main()
