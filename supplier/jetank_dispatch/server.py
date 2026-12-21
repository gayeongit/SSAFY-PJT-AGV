#!/usr/bin/env python3
"""Run on Jetson. Open http://JETSON_IP:8890 from the Windows browser."""
import argparse
import base64
import hmac
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
import mimetypes
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import parse_qs, urlsplit

from controller import MissionController
from simulation import SimRobot
from store import Store

ROOT = Path(__file__).resolve().parent
DEFAULT_SETTINGS = {
    "physical_heading": "clockwise",
    "start_pose_confirmed": False,
    "marker": {"verified": False, "hsv": None,
               "image_points": [], "ground_points_mm": []},
}


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class App:
    def __init__(self, root, hardware=False):
        self.root = root
        (root / "data").mkdir(exist_ok=True)
        self.settings_path = root / "data/settings.json"
        self.settings = json.loads(self.settings_path.read_text(encoding="utf-8")) if self.settings_path.exists() else DEFAULT_SETTINGS.copy()
        self.store = Store(root / "data/state.sqlite3")
        if hardware:
            from hardware import JetankRobot
            robot = JetankRobot(root)
        else:
            robot = SimRobot()
            robot.station = self.store.snapshot()["current_station"]
        self.controller = MissionController(self.store,robot,self.settings)
        self.profiles_path = root / "data/border-profiles.json"
        self.border_profiles = json.loads(self.profiles_path.read_text(encoding="utf-8")) if self.profiles_path.exists() else {}
        # Older scans searched both sides. Require re-registration if the saved side conflicts.
        self.border_profiles = {direction: marker for direction, marker in self.border_profiles.items()
            if direction in ("clockwise", "counterclockwise") and
            marker.get("shape") == "black_border" and
            isinstance(marker.get("pose", {}).get("pan"), (int, float)) and
            marker["pose"]["pan"] * (-1 if direction == "clockwise" else 1) > 0}
        self.controller.border_profiles = self.border_profiles
        saved=self.store.snapshot()
        if saved.get("location_source")=="manual" and saved.get("current_station"):
            robot.set_start_station(saved["current_station"])
        keyfile = root / "data/admin-key.txt"
        if not keyfile.exists():
            keyfile.write_text(secrets.token_urlsafe(24),encoding="ascii")
            keyfile.chmod(0o600)
        self.key = keyfile.read_text(encoding="ascii").strip()
        self.mode = robot.mode
        if hardware:
            robot.start_preview()

    def status(self):
        state = self.store.snapshot()
        state.update(mode=self.mode,server_time=time.time(),settings=self.settings,
                     busy=bool(self.controller.worker and self.controller.worker.is_alive()),
                     needs_robot_review=bool(getattr(self.controller.robot,"uncertain",False)))
        state["location"] = self.controller.robot.location() if self.mode == "simulation" else None
        state["camera"] = self.controller.robot.preview_status() if self.mode == "hardware" else {
            "state":"disabled","message":"모의 모드 · 영상 없음"}
        state["initialized"]=self.controller.initialized
        state["servos_released"]=bool(getattr(self.controller.robot,"servos_released",False))
        direction = self.settings["physical_heading"]
        state["preparation"] = dict(start_confirmed=self.controller.start_confirmed,
            border_registered=bool(self.border_profiles.get(direction) and
                self.border_profiles[direction] == self.settings["marker"]),
            border_sides=dict(left=bool(self.border_profiles.get("clockwise")),
                              right=bool(self.border_profiles.get("counterclockwise"))),
            registered_directions=list(self.border_profiles))
        state["place_slots"]=self.place_slots()
        state["place_align"]=self.place_align()
        state["dispatch_capabilities"]={"version":1,"single_delivery_candidates":True,"durable_events":True,"drop_gate":True,"records":True,"photos":True}
        state["record_events"]=self.store.pending_records(20)   # 12/11: oldest operation records for the bridge
        state["photo_events"]=self.store.pending_photos(5)      # 12/11: failure photos waiting for the bridge
        state["dispatch_capabilities"]["continuation_ready"]=(
            ((state.get("mission") or {}).get("external") or {}).get("cycle_id") in self.controller.dispatch_completed_here)
        if not state.get("dispatch_destination"):
            dropoffs=[c for c,row in state["stations"].items() if row["role"]=="dropoff"]
            state["dispatch_destination"]=dropoffs[0] if len(dropoffs)==1 else None
        return state

    # 11/19: number of drop slots (1, 2 or 4), stored in config/pick.json pick.place.slots
    def place_slots(self):
        try:
            config=json.loads((Path(__file__).resolve().parent/"config/pick.json").read_text(encoding="utf-8-sig"))
            return int(config["pick"].get("place",{}).get("slots",4))
        except Exception:
            return 4

    # 12/01: forward/back aiming before placing (pick.json pick.place.align.enabled), switchable on the UI
    def place_align(self):
        try:
            config=json.loads((Path(__file__).resolve().parent/"config/pick.json").read_text(encoding="utf-8-sig"))
            return bool(config["pick"].get("place",{}).get("align",{}).get("enabled",True))
        except Exception:
            return True

    def set_place_align(self,enabled):
        with self.controller.lock:
            if self.controller.worker and self.controller.worker.is_alive():
                raise ValueError("작업 중에는 놓을 때 전후진 보정 설정을 바꿀 수 없습니다")
            if type(enabled) is not bool:
                raise ValueError("전후진 보정 사용 여부는 참/거짓입니다")
            path=Path(__file__).resolve().parent/"config/pick.json"
            config=json.loads(path.read_text(encoding="utf-8-sig"))
            config["pick"].setdefault("place",{}).setdefault("align",{})["enabled"]=enabled
            path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
            ns=getattr(self.controller.robot,"ns",None)
            if ns:
                ns["PICK"].setdefault("place",{}).setdefault("align",{})["enabled"]=enabled
            self.controller._note("놓을 때 전후진 보정을 {}".format("켰습니다" if enabled else "껐습니다"))

    def set_place_slots(self,slots):
        with self.controller.lock:
            if self.controller.worker and self.controller.worker.is_alive():
                raise ValueError("작업 중에는 놓기 자리 수를 바꿀 수 없습니다")
            if slots not in (1,2,4):
                raise ValueError("놓기 자리 수는 1, 2 또는 4입니다")
            path=Path(__file__).resolve().parent/"config/pick.json"
            config=json.loads(path.read_text(encoding="utf-8-sig"))
            config["pick"].setdefault("place",{})["slots"]=slots
            path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
            ns=getattr(self.controller.robot,"ns",None)
            if ns:
                ns["PICK"].setdefault("place",{})["slots"]=slots
            self.controller._note("놓기 자리 수를 {}칸으로 바꿨습니다".format(slots))

    def set_direction(self,direction):
        with self.controller.lock:
            self.controller._idle()
            if direction not in ("clockwise","counterclockwise"):
                raise ValueError("주행 방향 오류")
            settings=json.loads(json.dumps(self.settings))
            settings["physical_heading"]=direction
            changed = direction != self.settings["physical_heading"]
            if changed or direction in self.border_profiles:
                settings["marker"] = json.loads(json.dumps(self.border_profiles.get(direction, DEFAULT_SETTINGS["marker"])))
            self.update_settings(settings)
            if changed:
                self.controller.initialized = False

    def save_auto_border(self,marker):
        if marker.get("shape") != "black_border":
            raise ValueError("검은 사각 테두리 자동 등록 결과만 저장할 수 있습니다")
        settings=json.loads(json.dumps(self.settings))
        settings["marker"]=marker
        self.update_settings(settings,marker_only=True,marker_worker=True)
        profiles = dict(self.border_profiles)
        profiles[settings["physical_heading"]] = json.loads(json.dumps(marker))
        temporary = self.profiles_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(profiles,ensure_ascii=False,indent=2),encoding="utf-8")
        temporary.replace(self.profiles_path)
        self.border_profiles = profiles
        self.controller.border_profiles = profiles

    def update_settings(self, body, marker_only=False, marker_worker=False):
        with self.controller.lock:
            if marker_only:
                if self.controller.worker and self.controller.worker.is_alive() and not (
                    marker_worker and threading.current_thread() is self.controller.worker):
                    raise ValueError("작업을 정지한 뒤 표식 색을 등록하세요")
                if any(body.get(k) != self.settings[k] for k in DEFAULT_SETTINGS if k != "marker"):
                    raise ValueError("표식 색만 변경할 수 있습니다")
            else:
                self.controller._idle()
            if set(body) != set(DEFAULT_SETTINGS):
                raise ValueError("설정 필드 오류")
            if body["physical_heading"] not in ("clockwise","counterclockwise") or type(body["start_pose_confirmed"]) is not bool:
                raise ValueError("진행 방향 또는 시작 자세 설정 오류")
            if not isinstance(body["marker"],dict) or not set(DEFAULT_SETTINGS["marker"]).issubset(body["marker"]) or set(body["marker"])-set(DEFAULT_SETTINGS["marker"])-{"pose","method","shape"}:
                raise ValueError("표식 설정 필드 오류")
            if body["marker"].get("shape","color") not in ("color","black_border"):
                raise ValueError("표식 종류 오류")
            if type(body["marker"]["verified"]) is not bool:
                raise ValueError("표식 확인값 오류")
            if body["marker"].get("method","measured") not in ("measured","estimated"):
                raise ValueError("놓기 좌표 방식 오류")
            if body["marker"].get("pose"):
                pose=body["marker"]["pose"]
                if set(pose)!={"pan","tilt","width","height"}:
                    raise ValueError("카메라 보정 자세 필드 오류")
                if not all(type(pose[k]) in (float,int) and math.isfinite(pose[k]) for k in pose):
                    raise ValueError("카메라 보정 자세 숫자 오류")
                if not -90<=pose["pan"]<=95 or not -40<=pose["tilt"]<=65 or pose["width"]<=0 or pose["height"]<=0:
                    raise ValueError("카메라 보정 자세 범위 오류")
            if body["marker"]["verified"]:
                from calibration import validate_plane
                validate_plane(body["marker"]["image_points"],body["marker"]["ground_points_mm"])
            json.dumps(body,allow_nan=False)
            temporary = self.settings_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding="utf-8")
            temporary.replace(self.settings_path)
            self.settings = body
            self.controller.settings = body

    def calibration_frame(self, marker_only=False):
        with self.controller.lock:
            if marker_only:
                if self.controller.worker and self.controller.worker.is_alive():
                    raise ValueError("작업을 정지한 뒤 표식 색을 등록하세요")
            else:
                self.controller._idle()
            if self.mode!="hardware":
                raise ValueError("실물 카메라에서 보정 영상을 촬영하세요")
            robot=self.controller.robot
            pose=robot.preview_pose()
            photo=robot.camera_jpeg()
            after=robot.preview_pose()
            if not photo:
                raise ValueError("카메라 영상이 없습니다")
            if max(abs(pose[k]-after[k]) for k in ("pan","tilt"))>1:
                raise ValueError("촬영 중 카메라가 움직였습니다. 멈춘 뒤 다시 촬영하세요")
            (self.root/"data/calibration-frame.jpg").write_bytes(photo)
            return dict(image="data:image/jpeg;base64,"+base64.b64encode(photo).decode("ascii"),pose=pose)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def reply(self,code,body,mime="application/json; charset=utf-8"):
        data = json.dumps(body,ensure_ascii=False).encode("utf-8") if isinstance(body,(dict,list)) else body
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; connect-src 'self'")
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        expected = "Bearer " + self.server.app.key
        return hmac.compare_digest(self.headers.get("Authorization",""),expected)

    def do_GET(self):
        path = urlsplit(self.path).path
        static = {"/":"index.html","/app.js":"app.js","/style.css":"style.css","/map.png":"map.png"}
        if path in static:
            file = self.server.app.root / "static" / static[path]
            self.reply(200,file.read_bytes(),mimetypes.guess_type(str(file))[0] or "application/octet-stream")
            return
        if not self.authorized():
            self.reply(401,{"error":"관리자 연결 키를 확인하세요"})
            return
        if path == "/api/state":
            self.reply(200,self.server.app.status())
        elif path == "/api/record-photo":
            # 12/11: one failure photo for the bridge (by outbox id)
            try:
                photo_id=int(parse_qs(urlsplit(self.path).query).get("id",[""])[0])
            except ValueError:
                self.reply(400,{"error":"사진 ID 오류"})
                return
            file=self.server.app.store.photo_path(photo_id)
            try:
                data=open(file,"rb").read() if file else None
            except OSError:
                data=None
            if data is None:
                self.reply(404,{"error":"사진이 없습니다"})
            else:
                self.reply(200,data,"image/png" if file.endswith(".png") else "image/jpeg")
        elif path == "/api/camera":
            try:
                image = self.server.app.controller.robot.camera_jpeg()
                if image:
                    self.reply(200,image,"image/jpeg")
                else:
                    self.reply(503,{"error":"모의 모드이거나 아직 카메라 연결 전입니다"})
            except Exception as error:
                self.reply(503,{"error":str(error)})
        else:
            self.reply(404,{"error":"없는 경로"})

    def do_POST(self):
        if not self.authorized():
            self.reply(401,{"error":"관리자 연결 키를 확인하세요"})
            return
        try:
            length = int(self.headers.get("Content-Length","0"))
            if not 0 < length <= 65536:
                raise ValueError("요청 크기 오류")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body,dict):
                raise ValueError("요청은 JSON 객체여야 합니다")
            path = urlsplit(self.path).path
            app = self.server.app
            if path == "/api/configure":
                app.controller.configure(body["stations"])
            elif path == "/api/start-station":
                app.controller.set_start_station(body["station"])
            elif path == "/api/station-check":
                app.controller.clear_check(body.get("station"))
            elif path == "/api/register-border":
                if app.mode!="hardware":
                    raise ValueError("실물 모드에서 테두리 자동 등록을 실행하세요")
                app.controller.register_border(app.save_auto_border)
            elif path == "/api/settings":
                app.update_settings(body)
            elif path == "/api/calibration-frame":
                self.reply(200,app.calibration_frame())
                return
            elif path == "/api/marker-frame":
                result=app.calibration_frame(marker_only=True)
                if body.get("shape")=="black_border":
                    import cv2
                    import numpy as np
                    from marker_target import border_mask
                    frame=cv2.imdecode(np.frombuffer(base64.b64decode(result["image"].split(",",1)[1]),np.uint8),1)
                    mask=border_mask(frame)
                    if cv2.countNonZero(mask)==0:
                        raise ValueError("닫힌 검은 사각 테두리를 찾지 못했습니다")
                    frame[mask>0]=(frame[mask>0]*.55+np.array([0,220,0])*.45).astype(np.uint8)
                    ok,encoded=cv2.imencode(".jpg",frame)
                    if not ok:
                        raise ValueError("테두리 미리보기 생성 실패")
                    result["image"]="data:image/jpeg;base64,"+base64.b64encode(encoded).decode("ascii")
                self.reply(200,result)
                return
            elif path == "/api/marker-view-left":
                with app.controller.lock:
                    if app.status()["busy"]:
                        raise ValueError("작업을 정지한 뒤 카메라를 이동하세요")
                    robot=app.controller.robot
                    if app.mode!="hardware":
                        raise ValueError("실물 모드에서만 카메라를 이동할 수 있습니다")
                    app.controller.cancel.clear()
                    robot._load()
                    robot.ns["_run"]["on"]=True
                    with robot.bus:
                        for sid in (1,5):
                            raw=robot.ns["read_raw"](sid)
                            if raw is None:
                                raise ValueError("카메라 관절 위치 읽기 실패")
                            comm,err=robot.ttl.packetHandler.write2ByteTxRx(
                                robot.ttl.portHandler,sid,robot.ttl.ADDR_STS_GOAL_POSITION,raw)
                            if comm!=robot.ttl.COMM_SUCCESS or err:
                                raise ValueError("카메라 관절 목표 설정 실패")
                            comm,err=robot.ttl.packetHandler.write1ByteTxRx(
                                robot.ttl.portHandler,sid,robot.ttl.ADDR_SCS_TORQUE_ENABLE,1)
                            if comm!=robot.ttl.COMM_SUCCESS or err:
                                raise ValueError("카메라 관절 토크 설정 실패")
                    robot.ns["move_camera"](-85,50)
                self.reply(200,app.calibration_frame(marker_only=True))
                return
            elif path == "/api/marker-raise-arm":
                with app.controller.lock:
                    if app.status()["busy"]:
                        raise ValueError("작업 중에는 팔을 수동 이동할 수 없습니다")
                    if app.mode!="hardware":
                        raise ValueError("실물 모드가 필요합니다")
                    robot=app.controller.robot
                    app.controller.cancel.clear()
                    robot._load()
                    robot.ns["_run"]["on"]=True
                    # Restore Cartesian position only after measured joints match
                    # a recorded pose. A server restart resets ARM's software value.
                    paths=list((app.root/"data/logs").glob("*.json"))
                    raw={str(i):robot.ns["read_raw"](i) for i in (2,3)}
                    matched=[]
                    for p in paths:
                        try:
                            record=json.loads(p.read_text(encoding="utf-8"))
                            if all(raw[str(i)] is not None and
                                   abs(raw[str(i)]-record["servo"][str(i)])<=10 for i in (2,3)):
                                matched.append((p.stat().st_mtime,record))
                        except (ValueError,KeyError,TypeError):
                            pass
                    if not matched:
                        raise ValueError("현재 팔 관절과 일치하는 기록이 없어 이동하지 않았습니다")
                    arm=max(matched,key=lambda item:item[0])[1]["arm"]
                    robot.ns["ARM"].update(arm)
                    robot.robot.stop()
                    robot.go(arm["x"],arm["y"]+30)
                    robot.snapshot("marker_raised")
                    app.controller._note("테두리 확인을 위해 팔을 30mm 들어 올렸습니다. 집게 명령은 유지")
                self.reply(200,app.status())
                return
            elif path == "/api/marker-color":
                with app.controller.lock:
                    spec=body["hsv"]
                    if set(spec)!={"lower","upper"} or any(
                        not isinstance(spec[k],list) or len(spec[k])!=3 or
                        any(type(v) is not int or not 0<=v<=(179 if i==0 else 255)
                            for i,v in enumerate(spec[k])) for k in ("lower","upper")):
                        raise ValueError("표식 색 범위 오류")
                    if any(spec["lower"][i]>spec["upper"][i] for i in (1,2)):
                        raise ValueError("표식 색 범위 오류")
                    settings=json.loads(json.dumps(app.settings))
                    settings["marker"]={"verified":False,"hsv":spec,
                        "image_points":[],"ground_points_mm":[],
                        "pose":body["pose"],"method":"estimated","shape":body.get("shape","color")}
                    if not settings["marker"]["pose"]:
                        raise ValueError("고정 영상의 카메라 자세가 필요합니다")
                    app.update_settings(settings,marker_only=True)
            elif path == "/api/dispatch-delete":
                jid=body.get("job_id")
                if not isinstance(jid,str) or not jid:
                    raise ValueError("작업 ID가 필요합니다")
                with app.controller.lock:
                    if app.controller.worker and app.controller.worker.is_alive():
                        raise ValueError("작업 정지 완료 대기 중입니다")
                    snap=app.store.snapshot()
                    if any(e.get("job_id")==jid for e in snap.get("dispatch_events",[])):
                        raise ValueError("실제 재고 이벤트 동기화 대기 중입니다")
                    mission=snap.get("mission") or {}
                    if (mission.get("external") or {}).get("job_id")==jid:
                        app.store.change(lambda s:s.update(mission=None,phase="carrying_recovery" if s.get("carrying") else "idle",alert=None))
            elif path == "/api/dispatch-status":
                jobs=body.get("jobs")
                if not isinstance(jobs,list) or len(jobs)>10 or not all(isinstance(j,dict) and isinstance(j.get("id"),str) and isinstance(j.get("layout"),list) for j in jobs):
                    raise ValueError("중앙 요청 표시 데이터 오류")
                app.store.change(lambda s:s.update(dispatch_managed=True,dispatch_status={"jobs":jobs,"received_at":time.time()}))
            elif path == "/api/dispatch-destination":
                destination=body.get("destination")
                with app.controller.lock:
                    app.controller._idle()
                    if destination not in app.store.snapshot()["stations"] or app.store.snapshot()["stations"][destination]["role"]!="dropoff":
                        raise ValueError("목적지는 내려놓기용 칸을 선택하세요")
                    app.store.change(lambda s:s.update(dispatch_destination=destination))
            elif path == "/api/dispatch-start":
                if "external" not in body:
                    raise ValueError("중앙 요청 정보가 필요합니다")
                with app.controller.lock:
                    # Direction comes from existing supplier settings; a retry must not
                    # call set_direction() and invalidate an already running cycle.
                    if body.get("direction")!=app.settings.get("physical_heading"):
                        raise ValueError("공급 UI의 주행 방향과 일치하지 않습니다")
                    app.controller.start(body)
            elif path == "/api/dispatch-ack":
                ids=body.get("event_ids")
                if not isinstance(ids,list) or not all(isinstance(i,str) for i in ids) or len(ids)>50:
                    raise ValueError("이벤트 확인 ID 오류")
                with app.controller.lock:
                    app.store.change(lambda s:s.update(dispatch_events=[e for e in s.get("dispatch_events",[]) if e["event_id"] not in ids]))
            elif path == "/api/record-ack":
                ids=body.get("event_ids")
                if not isinstance(ids,list) or not all(isinstance(i,str) for i in ids) or len(ids)>50:
                    raise ValueError("기록 확인 ID 오류")
                app.store.ack_records(ids)
            elif path == "/api/photo-ack":
                ids=body.get("ids")
                if not isinstance(ids,list) or not all(isinstance(i,int) and not isinstance(i,bool) for i in ids) or len(ids)>50:
                    raise ValueError("사진 확인 ID 오류")
                app.store.ack_photos(ids)
            elif path == "/api/dispatch-heartbeat":
                app.controller.renew_dispatch(body.get("cycle_id"))
            elif path == "/api/dispatch-drop-permit":
                app.controller.permit_drop(body.get("cycle_id"))
            elif path == "/api/start":
                if app.store.snapshot().get("dispatch_managed"):
                    raise ValueError("운반 요청 등록·시작은 라즈베리파이 관제에서 진행하세요")
                with app.controller.lock:
                    app.set_direction(body.get("direction"))
                    app.controller.start(body)
            elif path == "/api/direction":
                app.set_direction(body.get("direction"))
            elif path == "/api/initialize":
                with app.controller.lock:
                    app.set_direction(body.get("direction"))
                    app.controller.initialize(body.get("direction"))
            elif path == "/api/stop":
                app.controller.stop()
            elif path == "/api/retry-place":
                app.controller.retry_place()
            elif path == "/api/resume":
                app.controller.resume()
            elif path == "/api/resume-transport":
                app.controller.resume_carrying()
            elif path == "/api/place-slots":
                app.set_place_slots(body.get("slots"))
            elif path == "/api/place-align":
                app.set_place_align(body.get("enabled"))
            elif path == "/api/test-pick-current":
                app.controller.test_pick_current(body["color"])
            elif path == "/api/camera-connect":
                if app.mode != "hardware":
                    raise ValueError("실물 모드에서 카메라를 연결할 수 있습니다")
                app.controller.robot.start_preview()
            elif path == "/api/release-servos":
                app.controller.release_servos()
            elif path == "/api/resolve-carrying":
                app.controller.resolve_carrying()
            elif path == "/api/ack-alert":
                app.store.change(lambda s:s.update(alert=None))
            else:
                self.reply(404,{"error":"없는 경로"})
                return
            self.reply(200,app.status())
        except (ValueError,KeyError,TypeError) as error:
            self.reply(400,{"error":str(error)})
        except Exception as error:
            self.reply(500,{"error":str(error)})


def main():
    parser = argparse.ArgumentParser(description="JETANK 물류 관리자")
    parser.add_argument("--hardware",action="store_true",help="실제 카메라·모터 사용. 생략 시 모의 장비")
    parser.add_argument("--host",default="0.0.0.0")
    parser.add_argument("--port",type=int,default=8890)
    args = parser.parse_args()
    app = App(ROOT,args.hardware)
    server = ThreadingHTTPServer((args.host,args.port),Handler)
    server.daemon_threads = True
    server.app = app
    print("JETANK {} http://0.0.0.0:{}".format(app.mode,args.port),flush=True)
    print("Admin key is stored in data/admin-key.txt",flush=True)
    try:
        server.serve_forever()
    finally:
        app.controller.stop()
        if app.controller.worker:
            app.controller.worker.join(timeout=5)
        server.server_close()


if __name__ == "__main__":
    main()
