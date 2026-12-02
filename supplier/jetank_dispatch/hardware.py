"""One camera / one servo bus owner. No notebook UI cells are executed."""
import csv
import copy
from scan_diagnostics import ScanDiagnostics
from road_path import select_straight_path, limit_steer
from pick_approach import DEFAULTS as APPROACH_DEFAULTS, next_motion, return_commands, same_road_pose, scan_order
import importlib.util
import json
import math
import os
from pathlib import Path
import threading
import time


class JetankRobot:
    mode = "hardware"

    def __init__(self, root):
        self.root = Path(root)
        self.cancel = None
        self.bus = threading.RLock()
        self.ns = None
        self.robot = None
        self.camera = None
        self.frame_lock = threading.Lock()
        self.frame_time = 0
        self.carry_raw = None
        self.uncertain = False
        self.settings = None
        self.servos_released = False
        self.departing = None
        self.drive_ready = False
        self.preview_lock = threading.Lock()
        self.preview_thread = None
        self.preview_error = None

    def start_preview(self):
        if self.preview_thread and self.preview_thread.is_alive():
            return
        def connect():
            try:
                self._open_camera()
                self.preview_error = None
            except Exception as error:
                self.preview_error = "카메라 연결 실패: {}. 다른 노트북의 카메라 사용 여부를 확인하세요.".format(error)
        self.preview_thread = threading.Thread(target=connect,daemon=True)
        self.preview_thread.start()

    def _open_camera(self):
        # Camera ownership is independent of motor/servo initialization and calibration.
        with self.preview_lock:
            if self.camera is not None:
                return
            from jetbot import Camera, bgr8_to_jpeg
            config = json.loads((self.root / "config/road.json").read_text(encoding="utf-8-sig"))
            camera = Camera.instance(**config["camera"])
            camera.observe(self._on_frame,names="value")
            self.jpeg_encode = bgr8_to_jpeg
            self.camera = camera
            if camera.value is not None and getattr(camera.value,"size",0):
                with self.frame_lock:
                    self.frame_time = time.monotonic()

    def preview_status(self):
        if self.preview_error:
            return dict(state="error",message=self.preview_error)
        if self.camera is not None:
            fresh = time.monotonic()-self.frame_time <= 2
            return dict(state="ready" if fresh else "stale",
                        message="실시간" if fresh else "새 카메라 프레임이 없습니다. 카메라 사용 상태를 확인하세요.")
        if self.preview_thread and self.preview_thread.is_alive():
            return dict(state="connecting",message="카메라 연결 중")
        return dict(state="idle",message="카메라 연결 대기")

    def preview_pose(self):
        import sys
        sys.path.insert(0,"/workspace/JETANK")
        from SCSCtrl import TTLServo
        config = json.loads((self.root / "config/pick.json").read_text(encoding="utf-8-sig"))
        angles = {}
        with self.bus:
            for sid,name in ((1,"pan"),(5,"tilt")):
                value,comm,error = TTLServo.packetHandler.read4ByteTxRx(
                    TTLServo.portHandler,sid,TTLServo.ADDR_SCS_PRESENT_POSITION)
                time.sleep(.01)
                raw = TTLServo.SCS_LOWORD(value)
                if comm != TTLServo.COMM_SUCCESS or error or not 0<=raw<=1023:
                    raise ValueError("카메라 서보 위치 읽기 실패")
                angles[name] = (raw-TTLServo.returnOffset(sid,0,1))*180./850
        angles["pan"] -= config["calib"]["pan_center"]
        angles["width"],angles["height"] = config["camera"]["width"],config["camera"]["height"]
        return angles

    def bind(self, cancel, log):
        self.cancel, self.log = cancel, log

    def clear_load(self):
        self.carry_raw = None
        self.uncertain = False

    def check(self):
        if self.cancel.is_set():
            raise InterruptedError("관리자 정지")

    def wait(self, seconds):
        if self.cancel.wait(seconds):
            raise InterruptedError("관리자 정지")

    def preflight(self, settings, destination, direction):
        if self.uncertain:
            raise ValueError("이전 동작의 물건 상태 확인 필요. 서버 재시작 전 실제 물건을 내려놓으세요")
        marker = settings.get("marker", {})
        estimated=marker.get("method")=="estimated"
        if not marker.get("hsv") or (estimated and not marker.get("pose")) or (not estimated and (not marker.get("verified") or not marker.get("image_points") or not marker.get("ground_points_mm"))):
            raise ValueError("놓을 판 색과 촬영 자세를 등록하고, 실측 보정 또는 색 영역 추정 방식을 선택하세요")
        points, ground = marker["image_points"], marker["ground_points_mm"]
        if not estimated and (len(points) != 4 or len(ground) != 4):
            raise ValueError("카메라 보정은 4개 픽셀 좌표와 대응 바닥 좌표가 필요합니다")
        for pair in points + ground:
            if len(pair) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pair):
                raise ValueError("보정 좌표 오류")
        hsv = marker["hsv"]
        if set(hsv) != {"lower", "upper"} or any(len(hsv[k]) != 3 for k in hsv):
            raise ValueError("표식 HSV lower/upper는 각각 숫자 3개입니다")
        for key, triple in hsv.items():
            if any(type(v) is not int or not 0 <= v <= (179 if i == 0 else 255) for i,v in enumerate(triple)):
                raise ValueError("HSV 범위 오류")
        self.settings = json.loads(json.dumps(settings))

    def _load(self):
        if self.ns is not None:
            return
        import sys
        sys.path.insert(0, os.path.expanduser("~/JETANK"))
        sys.path.insert(0, "/workspace/JETANK")
        import cv2
        import numpy as np
        from jetbot import Robot
        from SCSCtrl import TTLServo
        spec = importlib.util.spec_from_file_location("dispatch_vision", str(self.root / "vendor/line_vision.py"))
        vision = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vision)
        road = vision.load_config(str(self.root / "config/road.json"))
        pick = vision.load_config(str(self.root / "config/pick.json"))
        cfg = dict(pick)
        # Preserve Copy5's calibrated road camera, line and station recognition settings.
        cfg["vision"], cfg["drive_pose"] = road["vision"], road["drive_pose"]
        cfg["colors"] = road["colors"]
        cfg["stations"] = road.get("stations", {})
        cfg["stop"] = road.get("stop", {})
        cfg["camera"] = road["camera"]
        if cfg["camera"] != pick["camera"]:
            raise RuntimeError("두 기준 노트북의 카메라 해상도가 다릅니다")
        self.cv2, self.np, self.ttl = cv2, np, TTLServo
        self._open_camera()
        self.robot = Robot()
        owner = self
        class ServoBus:
            def __getattr__(self, name):
                original = getattr(TTLServo,name)
                if name not in ("servoAngleCtrl","syncCtrl","xyInput"):
                    return original
                def guarded(*args,**kwargs):
                    with owner.bus:
                        owner.check()
                        return original(*args,**kwargs)
                return guarded
        servo = ServoBus()
        from source_settings import apply_pick_settings
        scan,pick_config=apply_pick_settings(cfg)
        stop = cfg["stop"]
        for key,value in dict(approach_speed=.22,min_frac=.015,confirm=3,gone_frames=5,
                              extra_s=0,cooldown_s=2,min_progress=.35,ramp_to=.6).items():
            stop.setdefault(key,value)
        self.ns = dict(cv2=cv2,np=np,math=math,time=time,os=os,csv=csv,TTLServo=TTLServo,lv=vision,
                       CFG=cfg,V=cfg["vision"],SCAN=scan,PICK=pick_config,S=stop,
                       SERVO_DELAY=.002,DEG_PER_UNIT=180./850,_expected={},
                       _run={"on":True},ARM=dict(x=cfg["drive_pose"]["arm_x"],y=cfg["drive_pose"]["arm_y"]),
                       OBJECT_COLORS={"red":((0,10),(170,179)),"blue":((100,118),),"green":((40,85),)},
                       DRAW_BGR={"red":(0,0,255),"blue":(255,0,0),"green":(0,200,0)})
        self.ns["TTLServo"] = servo
        class ImageSink:
            value = b""
        self.ns["image_w"] = ImageSink()
        self.ns["bgr8_to_jpeg"] = self.jpeg_encode
        self.ns["DEMO_DIR"] = str(self.root / "data/scans")
        for name in ("road_core.py", "pick_core.py"):
            exec(compile((self.root / "vendor" / name).read_text(encoding="utf-8"), name, "exec"), self.ns)
        # 11/18: vendor CAD_GEOM says 15mm (old 3cm cube). Cubes are 40mm now -> front face to centre = 20mm.
        # Without this every grasp lands ~5mm short of the cube centre (front edge).
        self.ns["CAD_GEOM"]["cube_half"]=float(self.ns["SCAN"]["cube_mm"])/2.
        self.ns["fresh_frame"] = self.fresh_frame
        self.ns["interruptible_wait"] = self.wait
        missing = set(("red","blue","purple","green","orange","yellow"))-set(cfg["colors"])
        if missing:
            raise RuntimeError("기준 주행 설정에 칸 색 보정이 없습니다: "+str(sorted(missing)))
        self.holder = self.ns["BoxHold"](list(cfg["colors"]))
        self.previous = [None] * len(cfg["vision"]["bands"])
        self.last_error = 0
        self.last_seen = time.monotonic()
        self.last_station = None
        self._started = False
        self.road_control = road.get("controller",dict(base=.30,kp=.50,kd=.05,lost_s=.5,hz=20))

    def _on_frame(self, change):
        with self.frame_lock:
            self.frame_time = time.monotonic()

    def fresh_frame(self):
        with self.frame_lock:
            before = self.frame_time
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            self.check()
            with self.frame_lock:
                if self.frame_time > before:
                    return self.camera.value.copy()
            self.wait(.01)
        raise RuntimeError("카메라 새 프레임 수신 실패")

    def camera_jpeg(self):
        if self.camera is None:
            return None
        with self.frame_lock:
            if time.monotonic() - self.frame_time > 2:
                return None
            frame = self.camera.value.copy()
        return bytes(self.jpeg_encode(frame))

    def initialize(self, direction):
        self._load()
        self._servo_torque(True)
        self.ns["_run"]["on"] = True
        self.check()
        self.robot.stop()
        if not self._started:
            self.ns["set_drive_pose"](wait=.1)
            self.wait(.3)
            self._wait_arm()
            self._started = True
        self.home()

    def set_start_station(self,station):
        # Logical origin only. Suppress counting the tile already under us.
        self.departing=station
        self.last_station=station
        if self.ns is not None:
            self.holder=self.ns["BoxHold"](list(self.ns["CFG"]["colors"]))

    def prepare(self, direction):
        if self.ns is None or not self._started:
            raise RuntimeError("장비 초기화를 먼저 완료하세요")
        self.ns["_run"]["on"] = True
        self.holder = self.ns["BoxHold"](list(self.ns["CFG"]["colors"]))
        self.previous = [None] * len(self.ns["V"]["bands"])
        self.last_error = 0
        self._drive_close()   # new drive log folder per mission
        self.home()

    def _wait_arm(self):
        until = time.monotonic() + 3
        while time.monotonic() < until:
            self.check()
            errors = [self.ns["read_raw"](i) for i in (2,3)]
            if all(v is not None and abs(v-self.ns["_expected"][i])*180./850 <= 3
                   for i,v in zip((2,3),errors)):
                return
            self.wait(.05)
        raise RuntimeError("팔 도착 확인 실패")

    def go(self, x, y):
        p = self.ns["PICK"]
        if not all(math.isfinite(v) for v in (x,y)) or self.ns["arm_safe"](x,y) != (x,y):
            raise RuntimeError("팔 목표가 설정 범위 밖입니다")
        if math.hypot(x,y) > p["arm_r_max"]:
            raise RuntimeError("팔 링크 도달 범위 밖입니다")
        arm = self.ns["ARM"]
        x0,y0 = arm["x"],arm["y"]
        steps = max(1,int(math.ceil(math.hypot(x-x0,y-y0)/3)))
        for index in range(1,steps+1):
            with self.bus:
                self.check()
                self.ns["arm_cmd"](x0+(x-x0)*index/steps,y0+(y-y0)*index/steps)
            self.wait(.04)
        self._wait_arm()

    def retract_arm(self):
        """Retract the arm without changing camera pan/tilt or enabling road following."""
        arm,p = self.ns["ARM"],self.ns["CFG"]["drive_pose"]
        self.go(arm["x"], max(arm["y"],p["arm_y"]))
        self.go(p["arm_x"],p["arm_y"])

    def home(self):
        self.retract_arm()
        p = self.ns["CFG"]["drive_pose"]
        with self.bus:
            self.check()
            self.ns["set_pan"](p["pan"])
            self.ns["set_tilt"](p["tilt"])
        self.ns["wait_camera_pose"]()
        self.last_seen = time.monotonic()
        self.last_steer = 0.0
        self.steer_time = time.monotonic()
        self.drive_ready = True

    def stop_at_station(self):
        self.robot.stop()

    def confirm_road_line(self):
        self.check()
        self.robot.stop()
        self.home()
        valid = 0
        for _ in range(3):
            self.check()
            self.wait(.1)
            road = self.ns["lv"].analyze(self.fresh_frame(),self.ns["V"])
            if road["map_ratio"] >= .5 and sum(bool(v) for v in road["line_found"]) >= 2:
                valid += 1
        if valid < 2:
            self.drive_ready = False
            raise RuntimeError("주행선을 확인하지 못했습니다. 현재 위치에서 정지합니다")   # 11/26: shared by pick miss, place correction, transport resume
        self.check()

    def finish_pose(self):
        self.check()
        self.robot.stop()
        self.home()

    def verify_carried_load(self, carrying):
        self.check()
        baseline=carrying.get("hold_raw")
        if type(baseline) not in (int,float) or not math.isfinite(baseline) or not 0<=baseline<=1023:
            raise RuntimeError("기존 잡힘 기준값이 없어 자동 운반을 재개할 수 없습니다")
        enabled,comm,error=self.ttl.packetHandler.read1ByteTxRx(self.ttl.portHandler,4,self.ttl.ADDR_SCS_TORQUE_ENABLE)
        raw=self.ns["read_raw"](4)
        if (comm!=self.ttl.COMM_SUCCESS or error or enabled!=1 or raw is None or not 0<=raw<=1023 or abs(raw-baseline)>14):
            raise RuntimeError("집게의 잡힘 유지 상태를 확인하지 못했습니다. 물건 상태를 확인하세요")
        self.carry_raw=baseline
        self.uncertain=False

    def prepare_loaded_transport(self, settings, direction, carrying, station):
        self._load()
        self.robot.stop()
        self.verify_carried_load(carrying)
        self.preflight(settings, "", direction)
        self._servo_torque(True)
        self.ns["_run"]["on"]=True
        self._started=True
        if station:
            self.set_start_station(station)
        self.prepare(direction)
        self.confirm_road_line()
        self.verify_carried_load(carrying)
        self.check()

    def next_station(self):
        self.last_steer = 0.0
        self.steer_time = time.monotonic()
        if not self.drive_ready:
            self.home()
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            tick_started=time.monotonic()
            self.check()
            if self.carry_raw is not None:
                raw = self.ns["read_raw"](4)
                if raw is None or raw < self.carry_raw - 14:
                    raise RuntimeError("운반 중 집게 위치 변화: 물건 상태 확인 필요")
            with self.frame_lock:
                if time.monotonic()-self.frame_time>2:
                    raise RuntimeError("주행 카메라 프레임 수신이 중단됐습니다")
                frame=self.camera.value.copy()
            res = self.ns["lv"].analyze(frame, self.ns["V"])
            # Suppress the departure station until it has disappeared from view.
            if self.departing is not None:
                cfg = self.ns["CFG"]
                spec = cfg.get("stations",{}).get(self.departing) or cfg["colors"][self.departing]
                if self.ns["find_box"](res,spec,self.ns["S"]["min_frac"]) is None:
                    self.departing = None
                else:
                    self.holder.until[self.departing] = time.time() + 2
            event,color = self.holder.step(res,time.time())
            if event == "stop":
                self._drive_row(frame,res,[],None,None,None,"stop",color)
                try:
                    self.log("칸 인식: "+str(color))
                except Exception:
                    pass
                self.holder.finish(color,time.time())
                self.departing = color
                self.last_station = color
                return color
            xs = select_straight_path(res["bands"], self.previous)
            got = [(w,x) for w,x in zip(self.road_control.get("band_weights", self.ns["_band_weights"](len(xs))),xs) if x is not None]
            if res["map_ratio"] < .3:
                got = []
            now = time.monotonic()
            if got:
                error = sum(w*x for w,x in got)/sum(w for w,x in got)
                self.last_seen = now
            elif now-self.last_seen > self.road_control["lost_s"]:
                raise RuntimeError("주행 선을 놓쳤습니다")
            else:
                error = self.last_error
            self.previous = [v if v is not None else old for v,old in zip(xs,self.previous)]
            speed = self.holder.speed(self.road_control["base"])
            steer = self.road_control["kp"]*error + self.road_control["kd"]*(error-self.last_error)
            steer_now = time.monotonic()
            steer = limit_steer(steer, getattr(self, "last_steer", 0.0), speed,
                                steer_now-getattr(self, "steer_time", steer_now-.05))
            self.last_steer, self.steer_time = steer, steer_now
            with self.bus:
                self.check()
                self.robot.set_motors(max(-1,min(1,speed+steer)),max(-1,min(1,speed-steer)))
            self._drive_row(frame,res,xs,error,max(-1,min(1,speed+steer)),max(-1,min(1,speed-steer)))
            self.last_error = error
            self.wait(max(0,1./self.road_control["hz"]-(time.monotonic()-tick_started)))
        raise RuntimeError("다음 칸 탐색 시간 초과")

    def _drive_close(self):
        f = getattr(self, "drive_file", None)
        if f:
            try:
                f.close()
            except Exception:
                pass
        self.drive_file = None
        self.drive_dir = None

    def _drive_row(self, frame, res, xs, error, left, right, event=None, color=None):
        """11/16: drive log like Copy5 auto_lap -> data/drive/<start>/log.csv + a photo every 0.3 s.
        Logging must never stop the robot: any error just turns it off for this mission."""
        if getattr(self, "drive_dir", None) is False:
            return
        try:
            now = time.monotonic()
            if getattr(self, "drive_dir", None) is None:
                self.drive_dir = self.root / "data/drive" / time.strftime("%m%d_%H%M%S")
                self.drive_dir.mkdir(parents=True, exist_ok=True)
                self.drive_file = open(str(self.drive_dir / "log.csv"), "a", encoding="utf-8", newline="")
                self.drive_csv = csv.writer(self.drive_file)
                self.drive_csv.writerow(["i", "t", "file", "map", "leak", "line", "blobs", "xs", "err", "left", "right",
                                         "mode", "target", "box_top", "event"])
                self.drive_i, self.drive_t0, self.drive_saved = 0, now, -1e9
            name = ""
            if event == "stop":
                name = "stop_{}_{:05d}.jpg".format(color, self.drive_i)
            elif now - self.drive_saved >= 0.3:
                name = "f{:05d}.jpg".format(self.drive_i)
                self.drive_saved = now
            if name:
                self.cv2.imwrite(str(self.drive_dir / name), frame, [self.cv2.IMWRITE_JPEG_QUALITY, 95])
            holder = self.holder
            box = getattr(holder, "box", None)
            num = lambda v, d=3: "" if v is None else round(float(v), d)
            self.drive_csv.writerow([self.drive_i, num(now - self.drive_t0), name, num(res.get("map_ratio")),
                                     num(res.get("leak"), 4), "".join("O" if v else "X" for v in res.get("line_found", [])),
                                     res.get("max_blobs", ""),
                                     " ".join("-" if v is None else "{:+.3f}".format(v) for v in xs),
                                     num(error), num(left), num(right), getattr(holder, "mode", ""),
                                     getattr(holder, "target", "") or "", box.get("top", "") if box else "", event or ""])
            if event or self.drive_i % 20 == 0:
                self.drive_file.flush()
            self.drive_i += 1
        except Exception:
            self._drive_close()
            self.drive_dir = False

    def snapshot(self, name):
        folder = self.root / "data/logs"
        folder.mkdir(parents=True,exist_ok=True)
        stamp = str(time.time_ns()) if hasattr(time,"time_ns") else str(int(time.time()*1000000))
        stem = folder / (stamp + "_" + name)
        frame = self.fresh_frame()
        if not self.cv2.imwrite(str(stem)+".jpg", frame):
            raise RuntimeError("사진 저장 실패")
        record = dict(arm=dict(self.ns["ARM"]),servo={str(i):self.ns["read_raw"](i) for i in range(1,6)})
        Path(str(stem)+".json").write_text(json.dumps(record),encoding="utf-8")

    def pick(self, color, station):
        return self.pick_any([color],station)[0]

    def pick_any(self, colors, station):
        """11/17: look for any requested color at this station; returns (result, color)"""
        n = self.ns
        # Save the road view before scanning, without swinging back to it
        # during range correction.
        self.pick_road_reference=self.fresh_frame()
        self.drive_ready = False
        folder = self.root / "data/scans" / str(int(time.time()*1000))
        folder.mkdir(parents=True,exist_ok=True)
        attempted=False
        heading=(self.settings or {}).get("physical_heading","clockwise")
        order=scan_order(heading,n["SCAN"])
        diagnostics=ScanDiagnostics(folder,n,station,colors,heading,order,self.log)
        try:
            seen=[]
            tried=None
            for side in order:
                pan = n["move_camera"](n["SCAN"].get(side,0),n["SCAN"]["tilt"])
                self.wait(n["SCAN"]["settle_s"])
                try:
                    diagnostics.event("side_pose",side=side,command_pan=pan,
                                      command_tilt=n["SCAN"]["tilt"],actual_pose=self.preview_pose())
                except Exception as error:
                    diagnostics.event("side_pose_read_error",side=side,error=str(error))
                frames=[]
                for index in range(int(n["SCAN"]["frames"])):
                    frame=self.fresh_frame()
                    self.cv2.imwrite(str(folder / (side+"_"+str(index)+".jpg")),frame)
                    candidates=n["find_cubes"](frame,n["SCAN"]["tilt"])
                    raw_candidates=copy.deepcopy(candidates)
                    if n["PICK"].get("base_approach",{}).get("enabled",True):
                        for candidate in candidates:
                            if candidate.get("why")!="far" or candidate.get("dist") is None:
                                continue
                            reach=n["SCAN"]["cam_fwd_mm"]+candidate["dist"]+n["SCAN"]["cube_mm"]/2.
                            expected=n["SCAN"]["cube_px_150"]*150./max(reach,1)
                            if 80<=reach<=APPROACH_DEFAULTS["detect_max_mm"] and .5*expected<=candidate["w"]<=2*expected:
                                candidate["ok"]=True
                    diagnostics.frame(side,index,frame,raw_candidates,copy.deepcopy(candidates),pan,n["SCAN"]["tilt"])
                    frames.append(candidates)
                voted=n["_vote"](frames)
                found=[c for c in voted if c["color"] in colors]
                diagnostics.vote(side,copy.deepcopy(frames),copy.deepcopy(voted),copy.deepcopy(found))
                seen.extend((pan,c) for c in found)
                if found:
                    break      # 11/17: one-way loop -> cubes sit on one side; skip the other sides
            dmax=n["PICK"].get("dist_max_mm",float("inf"))
            seen.sort(key=lambda item:(not (item[1]["dist"] is not None and item[1]["dist"]<=dmax),-item[1]["area"]))
            if not seen:
                self._pick_note(dict(station=station,color="/".join(colors)),"not_found","탐색에서 큐브를 못 찾음")
            for candidate_index,(pan,c) in enumerate(seen[:3]):
                color=tried=c["color"]
                n["move_camera"](pan,n["SCAN"]["tilt"])
                info = n["aim_at"](color,pan,c["cx"],c["cy"],n["SCAN"]["tilt"],str(folder),"target")
                diagnostics.event("aim_result",candidate=copy.deepcopy(c),info=copy.deepcopy(info))
                if info.get("result") != "aimed":
                    self._pick_note(dict(info,station=station,color=color),"aim_"+str(info.get("result")),"조준 실패 ("+str(info.get("result"))+")")
                    continue
                info.update(color=color,station=station)
                for attempt in range(1+int(n["PICK"].get("reaim_tries",1))):
                    result=self._pick_once(info)
                    diagnostics.event("pick_attempt",color=color,attempt=attempt,result=result,info=copy.deepcopy(info))
                    if result=="picked":
                        diagnostics.event("result",result=result,color=color)
                        return result,color
                    if result=="out_of_reach":
                        if n["PICK"].get("base_approach",{}).get("enabled",True):
                            # 11/18 (E): grasps already made count toward the max of 2 attempts
                            total=1+int(n["PICK"].get("reaim_tries",1))
                            adjusted=self._adjust_range_and_pick(info,folder,grasps=total-attempt)
                            diagnostics.event("result",result=adjusted,color=color)
                            return adjusted,color
                        break
                    attempted=True
                    if attempt>=int(n["PICK"].get("reaim_tries",1)) or not n["_reaim"](info):
                        break
            self.home()
            # 11/18: a cube that was seen in the scan but not grasped is a position problem, not stock
            result="missed" if (attempted or seen) else "not_found"
            diagnostics.event("result",result=result,color=tried)
            return result,tried
        except Exception as error:
            diagnostics.event("error",error_type=type(error).__name__,message=str(error))
            if self.carry_raw is not None:
                self.uncertain = True
            raise

    def _approach_note(self, folder, event, **values):
        record=dict(event=event,time=time.time(),**values)
        with open(str(folder/"base_approach.jsonl"),"a",encoding="utf-8") as stream:
            stream.write(json.dumps(record,ensure_ascii=False)+"\n")
        self.log("거리 보정 · "+event+" "+json.dumps(values,ensure_ascii=False))

    def _base_pulse(self,left,right,duration):
        # The caller retracts the arm once; keep the camera on the target.
        started=time.monotonic()
        try:
            with self.bus:
                self.check()
                self.robot.set_motors(left,right)
            while time.monotonic()-started<duration:
                self.check()
                if self.carry_raw is not None:
                    raw=self.ns["read_raw"](4)
                    if raw is None or raw<self.carry_raw-14:
                        self.uncertain=True
                        raise RuntimeError("거리 보정 복귀 중 물건 잡힘 확인 실패")
                self.wait(min(.02,max(0,duration-(time.monotonic()-started))))
        finally:
            self.robot.stop()
        elapsed=time.monotonic()-started
        if elapsed>duration+.08:
            raise RuntimeError("차체 이동 시간 초과: 위치 확인 후 재개하세요")
        self.wait(.2)
        return elapsed

    def _adjust_range_and_pick(self,info,folder,grasps=2):
        """11/16 rev: one computed move along the line (+ re-measure/correct, max_steps),
        then ALWAYS drive back and re-acquire the line, picked or not.
        11/18 (E): up to `grasps` grasp attempts in total (first one included): after an empty
        grasp, re-aim (camera keeps looking), move again if needed, grasp again."""
        n=self.ns
        settings=dict(APPROACH_DEFAULTS)
        settings.update(n["PICK"].get("base_approach",{}))
        rate=settings.get("move_mm_per_s")
        if not (0<settings["speed"]<=.25 and 0<settings["yaw_speed"]<=.35 and 0<settings["move_pulse_s"]<=settings["move_pulse_max_s"]<=.5 and
                0<settings["yaw_pulse_s"]<=settings["yaw_pulse_max_s"]<=.5 and 0<settings["max_move_s"]<=8 and
                0<settings["max_yaw_s"]<=4 and 1<=settings["max_steps"]<=40 and
                140<=settings["target_min_mm"]<settings["target_max_mm"]<=200 and
                (rate is None or 5<=rate<=100)):
            raise RuntimeError("차체 거리 보정 설정 범위 오류")
        # Retract only the arm, preserving pan/tilt and target view.
        arm=n["ARM"]
        self.go(arm["x"],max(arm["y"],n["PICK"]["home_y"]))
        self.go(n["PICK"]["home_x"],n["PICK"]["home_y"])
        reference=self.pick_road_reference
        self.cv2.imwrite(str(folder/"base_origin.jpg"),reference)
        history=[]
        used=dict(move=0.,yaw=0.)
        outcome="not_found"
        reach=None
        grasps=max(1,int(grasps))
        for step in range(settings["max_steps"]+grasps-1):
            self.check()
            # 11/18 (E): one single-frame re-aim miss must not end the attempt.
            # step 0: the cube was aimed a moment ago -> keep that aim if the re-check fails.
            # later steps: try the re-aim once more before giving up.
            if not n["_reaim"](info):
                if step==0 and (info.get("cx") is not None or info.get("reach_mm") is not None):
                    self._approach_note(folder,"재조준 실패: 방금 조준한 값으로 진행",step=step)
                elif not n["_reaim"](info):
                    self._approach_note(folder,"물체를 놓침: 주행선으로 복귀",step=step)
                    outcome="missed" if outcome=="missed" else "not_found"
                    break
            reach=n["reach_from_info"](info)
            self._approach_note(folder,"재측정",step=step,reach_mm=reach,pan=info.get("pan"))
            target=n["grasp_target"](info)
            can_grasp=False
            if target is not None:
                gx,gy,offset,grasp_reach,_=target
                pan_lo,pan_hi=n["pan_limits"]()
                can_grasp=(grasp_reach<=min(settings["target_max_mm"],200,n["PICK"]["reach_max_mm"]) and
                           pan_lo<=info["pan"]+offset<=pan_hi and
                           n["PICK"]["x_near"]<=gx<=n["PICK"].get("grasp_x_cap",gx) and
                           n["reachable"](gx,gy) and n["arm_safe"](gx,gy)==(gx,gy))
            if can_grasp:
                self._approach_note(folder,"팔 도달 확인: 집기 시도",reach_mm=reach,left=grasps)
                outcome=self._pick_once(info)
                if outcome=="missed":
                    grasps-=1
                    if grasps>0:
                        self._approach_note(folder,"빈손: 다시 조준해서 재시도",left=grasps)
                        continue
                break
            try:
                motion=next_motion(reach,info.get("pan"),settings)
            except RuntimeError as error:
                self._approach_note(folder,"이동으로 해결 불가",reason=str(error))
                outcome="out_of_reach"
                break
            if motion is None:
                outcome=self._pick_once(info)
                if outcome=="missed":
                    grasps-=1
                    if grasps>0:
                        self._approach_note(folder,"빈손: 다시 조준해서 재시도",left=grasps)
                        continue
                break
            kind,left,right,duration=motion
            duration=min(duration,settings["max_"+kind+"_s"]-used[kind])
            if duration<.05:
                self._approach_note(folder,"이동 한도 도달",kind=kind)
                outcome="out_of_reach"
                break
            elapsed=self._base_pulse(left,right,duration)
            history.append((left,right,elapsed))
            used[kind]+=elapsed
            self._approach_note(folder,"차체 이동",kind=kind,left=left,right=right,seconds=elapsed)
        if outcome=="out_of_reach":
            self._pick_note(info,"out_of_reach","전후진 보정 후에도 팔이 안 닿음",reach)
        self._approach_note(folder,"주행선 복귀 시작",result=outcome,moves=len(history))
        for left,right,duration in return_commands(history):
            self._base_pulse(left,right,duration)
        self.home()
        current=self.fresh_frame()
        self.cv2.imwrite(str(folder/"base_return.jpg"),current)
        try:
            same,evidence=same_road_pose(reference,current)     # record only (too strict to gate)
        except Exception as error:
            same,evidence=False,dict(reason=str(error))
        road=n["lv"].analyze(current,n["V"])
        found=sum(1 for v in road["line_found"] if v)
        line_ok=road["map_ratio"]>=.5 and found>=2
        self._approach_note(folder,"복귀 확인",line_ok=line_ok,bands=found,same_pose=same,evidence=evidence)
        if not line_ok:
            raise RuntimeError("차체 거리 보정 후 주행선을 다시 찾지 못했습니다. 자동 주행 중단")
        self._approach_note(folder,"주행선 재확인 완료: 주행 재개",result=outcome)
        if outcome=="picked" and self.carry_raw is not None:
            return "picked"
        # 11/18: the cube was seen before the body moved -> position problem, never "stock"
        return "missed"
    def _pick_note(self, info, result, message, reach=None, x=None):
        """11/16: why a pick attempt ended (activity list + data/pick_log.csv)"""
        station, color = info.get("station"), info.get("color")
        try:
            self.log("{} {}: {}".format(station, color, message))
        except Exception:
            pass
        try:
            path = self.root / "data/pick_log.csv"
            new = not path.exists()
            num = lambda v: "" if v is None else round(float(v), 1)
            with open(str(path), "a", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                if new:
                    writer.writerow(["time", "station", "color", "result", "reach_mm", "arm_x", "pan", "cx", "bottom_y"])
                writer.writerow([time.strftime("%m%d_%H%M%S"), station, color, result, num(reach), num(x),
                                 num(info.get("pan")), num(info.get("cx")), num(info.get("bottom_y"))])
        except Exception:
            pass

    def _pick_once(self,info):
        n=self.ns
        target=n["grasp_target"](info)
        if target is None:
            self._pick_note(info,"no_distance","거리 계산 불가")
            return "out_of_reach"
        x,y,offset,reach,_=target
        x=min(x,n["PICK"].get("grasp_x_cap",x))
        limit=min(200,n["PICK"]["reach_max_mm"])
        approach=n["PICK"].get("base_approach",{})
        if approach.get("enabled",True):
            # 11/17: same limit as the range correction (default 185 mm). Beyond it the arm is
            # almost straight and grasps mostly fail -> move closer along the line first
            limit=min(limit,approach.get("target_max_mm",limit))
        if reach>limit or not n["reachable"](x,y):
            why="팔이 안 닿음" if reach>min(200,n["PICK"]["reach_max_mm"]) or not n["reachable"](x,y) else "{:.0f}mm 초과: 가까이 이동 후 집기".format(limit)
            self._pick_note(info,"out_of_reach","계산 거리 {:.0f}mm (팔 x {:.0f}): {}".format(reach,x,why),reach,x)
            return "out_of_reach"
        n["move_camera"](info["pan"]+offset,n["SCAN"]["tilt"])
        n["Gripper"]().open()
        self.wait(.5)
        for point in n["_approach"](x,y):
            self.go(*point)
        self.snapshot("before_grasp")
        grip=n["Gripper"]()
        self.uncertain=True
        grip.close()
        deadline=time.monotonic()+2.5
        state=None
        while time.monotonic()<deadline:
            self.check()
            state=grip.poll()
            if state:
                break
            self.wait(.05)
        if state!="hold":
            self._pick_note(info,"empty" if state=="empty" else "no_stop","빈손 (집게 {}) 계산 거리 {:.0f}mm".format(state,reach),reach,x)
            grip.open()
            self.wait(.5)
            self.retract_arm()
            self.uncertain=False
            return "missed"
        self.carry_raw=grip.hold_raw
        self.go(x,y+60)
        self.wait(1.8)
        raw=n["read_raw"](4)
        if raw is None or raw<self.carry_raw-14:
            raise RuntimeError("들기 후 잡힘 확인 실패")
        self.uncertain=False
        notify=getattr(self,"on_pick_confirmed",None)
        if notify is not None:
            notify(info["color"],info["station"],self.carry_raw)
        self.snapshot("picked")
        self._pick_note(info,"picked","집기 성공 계산 거리 {:.0f}mm".format(reach),reach,x)
        self.home()
        self.uncertain=False
        return "picked"

    def verify_border(self, marker):
        """Check the registered view before enabling road following. Never drives the base."""
        from marker_target import border_mask
        self.check()
        if marker.get("shape") != "black_border" or not marker.get("pose"):
            raise RuntimeError("선택한 방향의 검은 사각 테두리를 자동 등록하세요")
        if self.ns is None or not self._started:
            raise RuntimeError("장비 초기화를 먼저 완료하세요")
        self.robot.stop()
        with self.bus:
            self.check()
            self.ns.setdefault("_run", {})["on"] = True
        pose = marker["pose"]
        camera = self.ns["CFG"]["camera"]
        if [pose["width"], pose["height"]] != [camera["width"], camera["height"]]:
            raise RuntimeError("카메라 해상도가 바뀌었습니다. 테두리를 다시 등록하세요")
        self.ns["move_camera"](pose["pan"], pose["tilt"])
        self.wait(.4)
        masks = []
        for _ in range(3):
            self.check()
            self.wait(.4)
            mask = border_mask(self.fresh_frame())
            if self.cv2.countNonZero(mask) < 2000:
                raise RuntimeError("출발 전 검은 테두리 확인 실패 · 위치와 가림을 확인하고 다시 시작하세요")
            masks.append(mask)
        common = masks[0] & masks[1] & masks[2]
        area = self.cv2.countNonZero(common)
        if area < 2000 or area < .7 * max(self.cv2.countNonZero(m) for m in masks):
            raise RuntimeError("출발 전 테두리가 안정적으로 보이지 않습니다. 다시 등록하세요")
        self.check()

    def scan_border(self,progress):
        from marker_target import border_mask, estimate_target
        n=self.ns
        folder=self.root/"data/marker_scan"/str(int(time.time()*1000))
        folder.mkdir(parents=True,exist_ok=True)
        options=[]
        # Drop zones are on the inside of the selected circuit direction.
        heading=(self.settings or {}).get("physical_heading")
        if heading not in ("clockwise","counterclockwise"):
            raise RuntimeError("순환 방향을 먼저 선택하세요")
        side="좌측" if heading=="clockwise" else "우측"
        pans=(-85,-60) if heading=="clockwise" else (85,60)
        poses=[(pan,tilt) for pan in pans for tilt in (40,50)]
        for index,(pan,tilt) in enumerate(poses):
            self.check()
            progress("{} 테두리 탐색 {}/{} · 팬 {}° 틸트 {}°".format(side,index+1,len(poses),pan,tilt))
            try:
                n["move_camera"](pan,tilt)
            except RuntimeError as error:
                if "팬/틸트 도착 시간 초과" not in str(error) or "통신" in str(error):
                    raise
                with self.bus:
                    for sid in (1,5):
                        self.ttl.servoStop(sid)
                progress("도착하지 못한 자세 건너뜀 · 팬 {}° 틸트 {}°".format(pan,tilt))
                with open(str(folder/"skipped_poses.jsonl"),"a",encoding="utf-8") as stream:
                    stream.write(json.dumps(dict(pan=pan,tilt=tilt,error=str(error)),ensure_ascii=False)+"\n")
                continue
            self.wait(.25)
            pose=self.preview_pose()
            frames=[self.fresh_frame() for _ in range(3)]
            masks=[]
            for frame in frames:
                try:
                    masks.append(border_mask(frame))
                except RuntimeError:
                    masks=[]
                    break
            self.cv2.imwrite(str(folder/"view_{:02d}.jpg".format(index)),frames[-1])
            if len(masks)!=3:
                continue
            safe=masks[0]&masks[1]&masks[2]
            area=int(self.cv2.countNonZero(safe))
            maximum=max(self.cv2.countNonZero(mask) for mask in masks)
            if area<2000 or area<maximum*.7:
                continue
            moment=self.cv2.moments(safe)
            cx,cy=moment["m10"]/moment["m00"],moment["m01"]/moment["m00"]
            bearing=pose["pan"]+n["pixel_azimuth"](cx,cy,pose["tilt"])
            reachable=False
            try:
                estimate_target(n,frames,pose,{},"black_border")
                reachable=True
            except RuntimeError:
                pass
            options.append(dict(area=area,pose=pose,bearing=bearing,reachable=reachable))
        if not options:
            self.home()
            raise RuntimeError("{}에서 검은 사각 테두리를 찾지 못했습니다. 반대쪽은 탐색하지 않습니다. 기존 등록값은 유지됩니다".format(side))
        options.sort(key=lambda item:(item["reachable"],item["area"]),reverse=True)
        best=options[0]
        if any(abs(item["bearing"]-best["bearing"])>35 and item["area"]>best["area"]*.7 for item in options[1:]):
            self.home()
            raise RuntimeError("서로 다른 방향에 사각 테두리가 여러 개 보입니다. 기존 등록값은 유지됩니다")
        progress("검은 테두리 재확인 중")
        n["move_camera"](best["pose"]["pan"],best["pose"]["tilt"])
        self.wait(.3)
        frames=[self.fresh_frame() for _ in range(3)]
        masks=[border_mask(frame) for frame in frames]
        safe=masks[0]&masks[1]&masks[2]
        if self.cv2.countNonZero(safe)<2000:
            raise RuntimeError("선택한 테두리 재확인 실패. 기존 등록값은 유지됩니다")
        pose=self.preview_pose()
        overlay=frames[-1].copy()
        overlay[safe>0]=(overlay[safe>0]*.55+self.np.array([0,220,0])*.45).astype(self.np.uint8)
        self.cv2.imwrite(str(self.root/"data/marker_scan/auto-border-preview.jpg"),overlay)
        return dict(verified=False,hsv={"lower":[0,0,0],"upper":[179,255,100]},
                    image_points=[],ground_points_mm=[],pose=pose,method="estimated",shape="black_border")

    def place(self, destination):
        self.home()
        marker = self.settings["marker"]
        pose = marker.get("pose")
        if pose:
            if [pose["width"],pose["height"]] != [self.ns["CFG"]["camera"]["width"],self.ns["CFG"]["camera"]["height"]]:
                raise RuntimeError("표식 보정 영상 해상도가 변경됐습니다")
            self.ns["move_camera"](pose["pan"],pose["tilt"])
        cv,np,n = self.cv2,self.np,self.ns
        if marker.get("method")=="estimated":
            return self._place_estimated(marker,pose)
        # Restore the exact camera pose used for the plane calibration.
        H = cv.getPerspectiveTransform(np.float32(marker["image_points"]),np.float32(marker["ground_points_mm"]))
        if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-10:
            raise RuntimeError("바닥 좌표 보정 행렬 오류")
        # Ground grid in millimetres: X lateral [-250,250), Y forward [0,350).
        translate = np.float64([[1,0,250],[0,1,0],[0,0,1]])
        safe = None
        for _ in range(3):
            frame = self.fresh_frame()
            hsv = cv.cvtColor(frame,cv.COLOR_BGR2HSV)
            mask = n["lv"].color_mask(hsv,marker["hsv"])
            # Project the entire detected obstacle silhouette conservatively.
            obstacles = np.zeros(mask.shape,dtype=np.uint8)
            for candidate in n["find_cubes"](frame,n["CFG"]["drive_pose"]["tilt"]):
                if candidate["area"] >= n["SCAN"]["min_area"] and candidate["solid"] >= .8:
                    cx,cy,cw,ch = (candidate[k] for k in ("x","y","w","h"))
                    cv.rectangle(obstacles,(cx,cy),(cx+cw,cy+ch),255,-1)
            mask = cv.bitwise_and(mask,cv.bitwise_not(obstacles))
            floor = cv.warpPerspective(mask,translate.dot(H),(500,350),flags=cv.INTER_NEAREST)
            # Erode a full object footprint plus positioning margin.
            radius = 30
            free = cv.erode(floor,cv.getStructuringElement(cv.MORPH_ELLIPSE,(radius*2+1,radius*2+1)))
            safe = free if safe is None else cv.bitwise_and(safe,free)
        points = cv.findNonZero(safe)
        if points is None:
            raise RuntimeError("표식 안에 물건을 내려놓을 빈자리가 없습니다")
        options = []
        for px,py in points[:,0,:][::20]:
            lateral,forward = float(px)-250,float(py)
            reach = math.hypot(lateral,forward)
            pan = math.degrees(math.atan2(lateral,forward))
            lo,hi = n["pan_limits"]()
            model = n["PICK"].get("model",{})
            x = reach + model.get("c",n["PICK"]["grasp_c_default"])
            y = model.get("y",n["PICK"]["grasp_y_default"])
            if lo<=pan<=hi and reach<=n["PICK"]["reach_max_mm"] and n["reachable"](x,y) and n["arm_safe"](x,y)==(x,y):
                options.append((abs(reach-170),x,y,pan))
        if not options:
            raise RuntimeError("표식의 빈자리가 팔 도달 범위 밖입니다")
        _,x,y,pan = min(options)
        return self._release_at(x,y,pan)

    def _place_estimated(self, marker, pose):
        from marker_target import estimate_target, estimate_slot_target
        n=self.ns
        place=n["PICK"].get("place",{})
        slots_mode=place.get("mode","slots")=="slots" and marker.get("shape")=="black_border"
        history=[]
        used=0.
        # 11/27: forward/back chassis alignment before placing. Driving along the line moves the
        # target left/right in the camera view (its angle); it cannot change the sideways distance.
        # - an empty slot the arm cannot reach (angle limit) -> drive so it sits at the goal angle
        # - 1-slot mode -> always bring the centre to the goal angle so every release uses the same arm pose
        align=dict(enabled=True,goal_pan_deg=72.,tolerance_deg=6.,lateral_max_mm=215.,max_moves=2,
                   max_s=4.,speed=.22,min_move_mm=5.,center_always=True)
        align.update(place.get("align") or {})
        rate=n["PICK"].get("base_approach",{}).get("move_mm_per_s") or 22
        speed=align["speed"]
        if (type(rate) not in (int,float) or not math.isfinite(rate) or not 5<=rate<=100
                or type(speed) not in (int,float) or not .05<=speed<=.4):
            raise RuntimeError("놓기 전 전후진 보정 속도 설정 오류")
        mm_per_s=float(rate)*float(speed)/.22
        max_s=float(align["max_s"])
        max_moves=int(align["max_moves"])
        def plan(slot):
            # mm to drive forward (+) / backward (-) so the slot sits at the goal angle; None = sideways too far
            reach=float(slot.get("reach",0))
            ang=math.radians(float(slot.get("pan",0)))
            fx=float(slot.get("fx",reach*math.sin(ang)))
            fy=float(slot.get("fy",reach*math.cos(ang)))
            lateral=abs(fx)
            if lateral>float(align["lateral_max_mm"]):
                return None
            goal=math.radians(min(89.,max(30.,float(align["goal_pan_deg"]))))
            return fy-lateral/math.tan(goal)
        try:
            for step in range(max_moves+1):
                self.check()
                n["move_camera"](pose["pan"],pose["tilt"])
                self.wait(.2)
                frames=[self.fresh_frame() for _ in range(3)]
                debug={}
                failure=None
                try:
                    if slots_mode:
                        x,y,pan,pixel=estimate_slot_target(n,frames,pose,debug=debug)
                    else:
                        x,y,pan,pixel=estimate_target(n,frames,pose,marker["hsv"],marker.get("shape","color"),debug=debug)
                except RuntimeError as error:
                    failure=error
                    self._place_diagnostics(frames[-1],pose,debug,str(error))
                distance=None
                if failure is not None:
                    free=[s for s in debug.get("slots",[]) if not s.get("occupied") and not s.get("reachable")]
                    if not slots_mode or not free or not align["enabled"] or self.carry_raw is None:
                        raise failure
                    plans=[d for d in (plan(s) for s in free) if d is not None and abs(d)>=float(align["min_move_mm"])]
                    if not plans:
                        raise RuntimeError(str(failure)+" · 전후진 보정으로 해결할 수 없습니다 (옆으로 먼 자리)")
                    if step>=max_moves or used>=max_s-.05:
                        raise RuntimeError(str(failure)+" · 놓기 전 전후진 보정 한도에 도달했습니다")
                    distance=plans[0]
                else:
                    self._place_diagnostics(frames[-1],pose,debug,"X={:.1f} Y={:.1f} pan={:.1f}".format(x,y,pan))
                    best=debug.get("best") or {}
                    if (slots_mode and align["enabled"] and align["center_always"] and self.carry_raw is not None
                            and (debug.get("stats") or {}).get("slots")==1 and best
                            and abs(abs(float(best.get("pan",0)))-float(align["goal_pan_deg"]))>float(align["tolerance_deg"])
                            and step<max_moves and used<max_s-.05):
                        d=plan(best)
                        if d is not None and abs(d)>=float(align["min_move_mm"]):
                            distance=d
                if distance is not None:
                    sign=1 if distance>0 else -1
                    duration=min(abs(distance)/mm_per_s,max_s-used)
                    self.verify_carried_load({"hold_raw":self.carry_raw})
                    elapsed=self._base_pulse(sign*speed,sign*speed,duration)
                    history.append((sign*speed,sign*speed,elapsed));used+=elapsed
                    self.verify_carried_load({"hold_raw":self.carry_raw})
                    self.log("놓기 전 전후진 보정 · {} {:.0f}mm · {:.2f}초 · 누적 {:.2f}/{:.0f}초 · 다시 인식".format(
                        "전진" if sign>0 else "후진",abs(distance),elapsed,used,max_s))
                    continue
                if slots_mode:
                    best=debug.get("best") or {}
                    self.log("놓기 자리 {}번 (자리 {}개 · 사용 중 {}개) · X={:.1f} Y={:.1f} pan={:.1f}".format(
                        best.get("index",-1)+1,debug["stats"]["slots"],debug["stats"]["occupied"],x,y,pan))
                if self.carry_raw is not None:
                    self.verify_carried_load({"hold_raw":self.carry_raw})
                return self._release_at(x,y,pan)
            raise RuntimeError("놓기 전 전후진 보정 한도에 도달했습니다")
        finally:
            if history:
                self.check()
                for left,right,duration in return_commands(history):
                    self._base_pulse(left,right,duration)
                self.confirm_road_line()

    def _place_diagnostics(self,frame,pose,debug,message):
        """11/18: data/place/<stamp>/ frame + overlay (free=green, candidates=yellow, far row=cyan, chosen=magenta)"""
        try:
            cv=self.cv2
            folder=self.root/"data/place"/str(int(time.time()*1000))
            folder.mkdir(parents=True,exist_ok=True)
            cv.imwrite(str(folder/"frame.jpg"),frame)
            vis=frame.copy()
            safe=debug.get("safe")
            if safe is not None:
                vis[safe>0]=(vis[safe>0]*.6+self.np.array([0,180,0])*.4).astype(self.np.uint8)
            for c in debug.get("candidates",[]):
                cv.circle(vis,(c["u"],c["v"]),1,(0,255,255),-1)
            for c in debug.get("row",[]):
                cv.circle(vis,(c["u"],c["v"]),2,(255,255,0),-1)
            for slot in debug.get("slots",[]):
                colour=(0,0,255) if slot.get("occupied") else ((128,128,128) if not slot.get("reachable",True) else (255,255,255))
                cv.circle(vis,(slot["u"],slot["v"]),7,colour,2)
                cv.putText(vis,str(slot["index"]+1),(slot["u"]-4,slot["v"]+4),cv.FONT_HERSHEY_SIMPLEX,.4,colour,1)
            for cube in debug.get("cubes",[]):
                cv.drawMarker(vis,(cube["u"],cube["v"]),(0,0,255),cv.MARKER_TILTED_CROSS,8,2)
            best=debug.get("best")
            if best:
                cv.circle(vis,(best["u"],best["v"]),5,(255,0,255),2)
            cv.imwrite(str(folder/"overlay.jpg"),vis)
            info=dict(message=message,pose=pose,stats=debug.get("stats"),
                      best=best,candidates=len(debug.get("candidates",[])),
                      slots=debug.get("slots"),cubes=debug.get("cubes"))
            (folder/"result.json").write_text(json.dumps(info,ensure_ascii=False,default=float),encoding="utf-8")
        except Exception as error:
            self.log("놓기 진단 저장 실패: {}".format(error))

    def _release_at(self,x,y,pan):
        n=self.ns
        self.drive_ready = False
        n["move_camera"](pan,n["SCAN"]["tilt"])
        self.go(x,y+35)
        self.go(x,y)
        self.snapshot("before_release")
        self.uncertain = True
        grip = n["Gripper"]()
        grip.open()
        target = n["TTLServo"].returnOffset(4,n["PICK"]["grip_open_deg"],1)
        end = time.monotonic()+2
        while time.monotonic()<end:
            self.check()
            raw = n["read_raw"](4)
            if raw is not None and abs(raw-target)<=7:
                self.carry_raw = None
                self.uncertain = False
                notify=getattr(self,"on_place_confirmed",None)
                if notify is not None:
                    notify()
                return True
            self.wait(.05)
        raise RuntimeError("집게 열림 확인 실패")

    def _servo_torque(self, enabled):
        """Torque register 40; servoStop only holds the present position."""
        if not getattr(self, "ttl", None):
            import sys
            sys.path.insert(0, "/workspace/JETANK")
            sys.path.insert(0, os.path.expanduser("~/JETANK"))
            from SCSCtrl import TTLServo
            self.ttl = TTLServo
        ttl = self.ttl
        self.servos_released = False  # True only after every channel confirms torque off.
        errors = []
        with self.bus:
            for sid in (1,2,3,4,5):
                try:
                    if enabled:
                        self.check()
                        active, comm, error = ttl.packetHandler.read1ByteTxRx(ttl.portHandler, sid, ttl.ADDR_SCS_TORQUE_ENABLE)
                        if comm != ttl.COMM_SUCCESS or error:
                            raise RuntimeError("토크 상태 읽기 실패")
                        if not active:
                            # Hold the current pose first; never re-enable an old target after manual movement.
                            raw, comm, error = ttl.packetHandler.read2ByteTxRx(ttl.portHandler, sid, ttl.ADDR_SCS_PRESENT_POSITION)
                            if comm != ttl.COMM_SUCCESS or error or not 0 <= raw <= 1023:
                                raise RuntimeError("현재 위치 읽기 실패")
                            comm, error = ttl.packetHandler.write2ByteTxRx(ttl.portHandler, sid, ttl.ADDR_STS_GOAL_POSITION, raw)
                            if comm != ttl.COMM_SUCCESS or error:
                                raise RuntimeError("현재 위치 유지 설정 실패")
                        self.check()
                    comm, error = ttl.packetHandler.write1ByteTxRx(ttl.portHandler, sid, ttl.ADDR_SCS_TORQUE_ENABLE, int(enabled))
                    if comm != ttl.COMM_SUCCESS or error:
                        raise RuntimeError("토크 설정 통신 실패")
                    actual, comm, error = ttl.packetHandler.read1ByteTxRx(ttl.portHandler, sid, ttl.ADDR_SCS_TORQUE_ENABLE)
                    if comm != ttl.COMM_SUCCESS or error or actual != int(enabled):
                        raise RuntimeError("토크 설정 확인 실패")
                except InterruptedError:
                    raise
                except Exception as error:
                    errors.append("{}번: {}".format(sid,error))
        if errors:
            raise RuntimeError("서보 힘 {} 일부 실패 · ".format("복구" if enabled else "해제") + " / ".join(errors))
        self.servos_released = not enabled

    def release_servos(self):
        if self.robot:
            self.robot.stop()
        if self.ns:
            self.ns["_run"]["on"] = False
        self._servo_torque(False)

    def emergency_stop(self):
        if self.ns:
            self.ns["_run"]["on"] = False
        with self.bus:
            if self.robot:
                self.robot.stop()
            if self.ns and self.cancel.is_set():
                # Halt arm axes while retaining the gripper's holding command.
                for sid in (1,2,3,5):
                    self.ttl.servoStop(sid)
