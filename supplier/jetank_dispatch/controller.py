import threading
import uuid
import copy
import csv
import hashlib
import os
import time

from store import COLORS, OBJECT_COLORS, Store, validate_stations


class MissionController:
    def __init__(self, store, robot, settings):
        self.store, self.robot, self.settings = store, robot, settings
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.worker = None
        self.initialized = False
        self.start_confirmed = False
        self.border_profiles = {}
        self.dispatch_deadline=0
        self.dispatch_completed_here=set()
        self.drop_permit=None   # 12/08: central cycle allowed to drop into the handoff square
        self._run_info=None     # 12/11: the current run (one start/resume until it stops) for operation records
        old = store.snapshot()
        if old["phase"] not in ("idle", "completed", "stopped", "error"):
            self._status("error", "서버 재시작으로 작업이 중단됐습니다. 실제 물건 상태를 확인하세요")
        robot.bind(self.cancel, self._note)

    # ---------- 12/11: operation records (central dashboard / chatbot / QA) ----------
    # Records only. They never change the mission, stock or carrying state, and never raise into the mission.
    def _record(self, kind, job_id=None, **data):
        try:
            add=getattr(self.store,"add_record",None)
            if add is None:
                return
            run=self._run_info or {}
            event_id=uuid.uuid4().hex
            add(dict(event_id=event_id,kind=kind,run_id=run.get("id"),
                     job_id=job_id if job_id is not None else run.get("job_id"),ts=time.time(),data=data))
            return event_id
        except Exception:
            return None

    def _run_begin(self, mission, resumed):
        external=mission.get("external") or {}
        # robot.drive_dir still names the previous run's folder until the driving code opens a new one
        before=getattr(self.robot,"drive_dir",None)
        self._run_info=dict(id=uuid.uuid4().hex,job_id=external.get("job_id"),dirs=[],
                            before=(getattr(before,"name",None) or os.path.basename(str(before))) if before else None)
        self._record("run_started",resumed=bool(resumed),cycle_id=external.get("cycle_id"))

    def _run_end(self):
        info=self._run_info
        if not info:
            return
        self._track_drive()
        dirs=list(info["dirs"])
        if len(dirs)>1 and dirs[0]==info["before"]:
            dirs.pop(0)          # a new folder was opened: the old one belongs to the previous run
        self._record("run_ended",end_reason=self.store.snapshot().get("phase") or "unknown",drive_dirs=dirs)
        self._run_info=None

    def _track_drive(self):
        # The driving code names its log folder itself (robot.drive_dir); only read it here.
        info=self._run_info
        folder=getattr(self.robot,"drive_dir",None) if info else None
        if folder:
            name=getattr(folder,"name",None) or os.path.basename(str(folder))
            if name not in info["dirs"]:
                info["dirs"].append(name)

    def _pick_log_path(self):
        root=getattr(self.robot,"root",None)
        return None if root is None else os.path.join(str(root),"data","pick_log.csv")

    def _pick_log_size(self):
        path=self._pick_log_path()
        if path is None:
            return None
        try:
            return os.path.getsize(path)
        except OSError:
            return 0

    def _pick_log_rows(self, offset):
        # Rows the vision/grasp code appended to data/pick_log.csv during this attempt.
        path=self._pick_log_path()
        if path is None or offset is None:
            return []
        try:
            with open(path,"rb") as f:
                f.seek(offset)
                text=f.read().decode("utf-8","replace")
        except OSError:
            return []
        return [r for r in csv.reader(text.splitlines()) if len(r)>=4 and r[0]!="time"]

    def _record_pick(self, station, colors, outcome, started, log_at):
        rows=self._pick_log_rows(log_at)
        result=outcome["result"]
        failures=[r[3] for r in rows if r[3]!="picked"]
        if result=="picked":
            reason="picked"
        elif failures:
            reason=failures[-1]
        else:
            reason=result
        data=dict(station=station,wanted=list(colors),color=outcome["color"] if result=="picked" else None,
                  result=result,reason_code=reason,detail=" > ".join(r[3] for r in rows)[:300],
                  duration_s=round(time.time()-started,2))
        if rows and rows[-1][4:5] and rows[-1][4]:
            data["reach_mm"]=rows[-1][4]
        event_id=self._record("pick_attempt",**data)
        if event_id and result not in ("picked","interrupted"):
            self._save_photos(event_id,self._scan_photos(started))

    # ---------- 12/11: failure photos (copies of what the vision code already saved) ----------
    PHOTO_MAX=4          # per failure
    PHOTO_WIDTH=640      # larger frames are scaled down before sending

    def _data_dir(self):
        root=getattr(self.robot,"root",None)
        return None if root is None else os.path.join(str(root),"data")

    def _scan_photos(self, started):
        """The scan folder this attempt opened (data/scans/<ms>): per-side candidate overlays + the last aim view."""
        data=self._data_dir()
        if data is None:
            return []
        try:
            scans=os.path.join(data,"scans")
            names=[n for n in os.listdir(scans) if n.isdigit() and int(n)>=int(started*1000)-1000]
            if not names:
                return []
            folder=os.path.join(scans,max(names,key=int))
            def by_time(paths):
                return sorted(paths,key=os.path.getmtime)
            sides=[]
            diag=os.path.join(folder,"diagnostics")
            if os.path.isdir(diag):
                for sub in os.listdir(diag):
                    path=os.path.join(diag,sub)
                    if os.path.isdir(path):
                        sides+=[os.path.join(path,n) for n in os.listdir(path) if n.endswith("_00_debug.png")]
            if not sides:
                sides=[os.path.join(folder,n) for n in os.listdir(folder) if n.endswith("_0.jpg")]
            aims=[os.path.join(folder,n) for n in os.listdir(folder) if n.startswith("target_aim") and n.endswith(".png")]
            picked=by_time(sides)[:self.PHOTO_MAX-(1 if aims else 0)]
            if aims:
                picked.append(by_time(aims)[-1])
            return picked
        except OSError:
            return []

    def _camera_photo(self):
        """Current camera view (lap failure: the station the robot stopped at)."""
        try:
            image=self.robot.camera_jpeg() if hasattr(self.robot,"camera_jpeg") else None
            if image:
                return [bytes(image)]
        except Exception:
            pass
        folder=getattr(self.robot,"drive_dir",None)
        try:
            if folder:
                frames=[os.path.join(str(folder),n) for n in os.listdir(str(folder)) if n.endswith(".jpg")]
                if frames:
                    return [max(frames,key=os.path.getmtime)]
        except OSError:
            pass
        return []

    def _save_photos(self, event_id, sources):
        # Never raises: a photo problem must not change the mission.
        data=self._data_dir()
        add=getattr(self.store,"add_photo",None)
        if data is None or add is None or not sources:
            return
        try:
            folder=os.path.join(data,"record_photos")
            os.makedirs(folder,exist_ok=True)
            for index,source in enumerate(sources[:self.PHOTO_MAX]):
                try:
                    body=self._photo_bytes(source)
                    if not body:
                        continue
                    name="{}.{}".format(index+1,"png" if body[:4]==b"\x89PNG" else "jpg")
                    path=os.path.join(folder,event_id+"_"+name)
                    with open(path,"wb") as f:
                        f.write(body)
                    add(event_id,name,path,len(body),hashlib.sha256(body).hexdigest())
                except Exception:
                    continue
        except Exception:
            pass

    def _photo_bytes(self, source):
        """JPEG bytes, scaled to PHOTO_WIDTH. Without OpenCV the file is sent as it is."""
        raw=source if isinstance(source,bytes) else open(source,"rb").read()
        try:
            import cv2
            import numpy as np
        except Exception:
            return raw
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            return raw
        if image.shape[1]>self.PHOTO_WIDTH:
            scale=self.PHOTO_WIDTH/float(image.shape[1])
            image=cv2.resize(image,(self.PHOTO_WIDTH,int(image.shape[0]*scale)),interpolation=cv2.INTER_AREA)
        ok,encoded=cv2.imencode(".jpg",image,[int(cv2.IMWRITE_JPEG_QUALITY),80])
        return bytes(encoded) if ok else raw

    def _note(self, text):
        self.store.change(lambda s: Store.event(s, text))

    def _status(self, phase, alert=None):
        def update(s):
            s["phase"], s["alert"] = phase, alert
            s.pop("pick_failure", None)
            if alert:
                Store.event(s, alert)
        self.store.change(update)

    def _idle(self):
        if self.worker and self.worker.is_alive():
            raise ValueError("진행 중에는 설정을 변경할 수 없습니다")
        if self.store.snapshot()["carrying"]:
            raise ValueError("운반 물건이 있습니다. 실제 상태 확인 후 운반 상태를 정리하세요")

    def set_start_station(self,station):
        with self.lock:
            self._idle()
            if station not in COLORS:
                raise ValueError("출발 위치는 여섯 색 칸 중 하나를 선택하세요")
            if getattr(self.robot,"uncertain",False):
                raise ValueError("물건 상태를 먼저 확인하세요")
            self.robot.set_start_station(station)
            self.start_confirmed = True
            def update(s):
                s.update(current_station=station,start_station=station,location_source="manual")
                Store.event(s,"운영자가 출발 위치를 "+station+" 칸으로 설정했습니다")
            self.store.change(update)

    def configure(self, stations):
        with self.lock:
            self._idle()
            clean = validate_stations(stations)
            self.store.change(lambda s: s.update(stations=clean))

    def clear_check(self, station):
        # 12/10: 현장에서 그 칸의 블록·재고를 확인했다는 표시. 재고 숫자는 그대로 두고 '확인 필요'만 지운다.
        # 들고 있는 물건이 있어도 할 수 있다(초기 설정 저장은 운반 중에 막혀 있음).
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("진행 중에는 확인 완료를 누를 수 없습니다. 정지 후 확인하세요")
            if station not in COLORS:
                raise ValueError("칸 이름 오류")
            def update(s):
                if not s["stations"][station]["needs_check"]:
                    return
                s["stations"][station].update(needs_check=False, note="")
                Store.event(s, "{} 재고 확인 완료".format(station))
            self.store.change(update)

    def _unchecked_sources(self, state, mission):
        # 12/10: 중앙과 같은 기준(수거 칸 중 재고가 있는데 '확인 필요'인 칸). 중앙 연동 작업에서만 이어서 시작을 막는다.
        if not mission.get("external"):
            return []
        return [name for name, row in state["stations"].items()
                if row["role"] == "pickup" and name != mission["destination"] and row.get("needs_check")
                and any(row["inventory"].values())]

    def _require_checked(self, state, mission):
        names = dict(red="빨강", blue="파랑", green="초록", purple="보라", orange="주황", yellow="노랑")
        left = self._unchecked_sources(state, mission)
        if left:
            raise ValueError("재고 확인이 남은 칸이 있어 이어서 시작할 수 없습니다: {}. "
                             "칸의 블록·재고를 확인하고 '확인 완료'를 누른 뒤 다시 시작하세요"
                             .format(", ".join(names.get(n, n) + " 칸" for n in left)))

    def register_border(self,save_marker):
        with self.lock:
            self._idle()
            if self.robot.mode == "hardware" and not self.start_confirmed:
                raise ValueError("실제 출발 칸을 먼저 선택하고 적용하세요")
            if getattr(self.robot,"uncertain",False):
                raise ValueError("물건 상태를 먼저 확인하세요")
            self.cancel.clear()
            self.initialized=False
            self.robot.settings=copy.deepcopy(self.settings)
            self._status("registering_marker")
            def progress(message):
                self.store.change(lambda s:s.update(marker_registration={"status":"running","message":message}))
            progress("자세 초기화 중")
            def job():
                try:
                    self.robot.initialize(self.settings["physical_heading"])
                    self._check()
                    self.initialized=True
                    marker=self.robot.scan_border(progress)
                    self._check()
                    save_marker(marker)
                    message="검은 사각 테두리 자동 등록 완료"
                    self.store.change(lambda s:s.update(marker_registration={"status":"completed","message":message}))
                    self._note(message)
                    self._status("idle")
                except InterruptedError:
                    message="테두리 탐색 중단 · 기존 등록값 유지"
                    self.store.change(lambda s:s.update(marker_registration={"status":"stopped","message":message}))
                    self._status("stopped",message)
                except Exception as error:
                    self._trace()
                    self.store.change(lambda s:s.update(marker_registration={"status":"error","message":str(error)}))
                    self._status("error",str(error))
                finally:
                    self.robot.emergency_stop()
            self.worker=threading.Thread(target=job,daemon=True)
            self.worker.start()

    def initialize(self, direction):
        with self.lock:
            self._idle()
            if direction not in ("clockwise","counterclockwise"):
                raise ValueError("주행 방향 오류")
            self.cancel.clear()
            self.initialized=False
            self.robot.settings=copy.deepcopy(self.settings)
            self._status("initializing")
            def job():
                try:
                    self.robot.initialize(direction)
                    self._check()
                    self.initialized=True
                    self._status("idle")
                    self._note("장비 초기화 완료")
                except InterruptedError:
                    self._status("stopped","장비 초기화가 중단됐습니다")
                except Exception as error:
                    self._trace()
                    self._status("error",str(error))
                finally:
                    self.robot.emergency_stop()
            self.worker=threading.Thread(target=job,daemon=True)
            self.worker.start()

    def release_servos(self):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("먼저 작업을 정지한 뒤 서보 힘을 해제하세요")
            self.initialized = False
            self.start_confirmed = False
            self.cancel.set()
            if self.store.snapshot()["carrying"] or getattr(self.robot, "carry_raw", None) is not None:
                self.robot.uncertain = True
            try:
                self.robot.release_servos()
                self._note("팔·집게·팬·틸트 서보 힘 해제 완료 · 운반 기록 유지 · 사용 전 출발 칸 적용 및 자세 초기화 필요")
            except Exception as error:
                self._status("error", str(error))
                raise

    def resolve_carrying(self):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("먼저 작업을 정지하세요")
            def update(s):
                # Inventory remains at its committed value. Operator must reset it separately.
                s["carrying"] = None
                Store.event(s, "관리자가 실제 물건을 내려놓고 운반 상태를 정리했습니다. 재고 재설정 필요")
            self.store.change(update)
            self.robot.clear_load()

    def start(self, request):
        with self.lock:
            external=request.get("external")
            if external is not None:
                if (not isinstance(external,dict) or set(external)!={"cycle_id","job_id","units"} or
                        not all(isinstance(external.get(k),str) and 8<=len(external[k])<=128 for k in ("cycle_id","job_id")) or
                        not isinstance(external.get("units"),list) or not 1<=len(external["units"])<=9):
                    raise ValueError("중앙 요청 식별 정보 오류")
                slots=set()
                for unit in external["units"]:
                    if (not isinstance(unit,dict) or set(unit)!={"slot","color","attempt"} or
                            type(unit["slot"]) is not int or not 0<=unit["slot"]<9 or unit["slot"] in slots or
                            unit["color"] not in OBJECT_COLORS or type(unit["attempt"]) is not int or unit["attempt"]<1):
                        raise ValueError("중앙 요청 블록 정보 오류")
                    slots.add(unit["slot"])
                old=self.store.snapshot().get("mission") or {}
                if (old.get("external") or {}).get("cycle_id")==external["cycle_id"]:
                    if old["external"]!=external or old.get("destination")!=request.get("destination"):
                        raise ValueError("같은 중앙 요청 ID의 내용이 다릅니다")
                    return old
                state=self.store.snapshot()
                if (not self.start_confirmed and old.get("external") and state.get("phase")=="completed" and
                        old["external"]["cycle_id"] in self.dispatch_completed_here and
                        state.get("location_source")=="detected" and state.get("current_station") in COLORS):
                    self.start_confirmed=True
                    self.store.change(lambda s:s.update(start_station=s["current_station"]))
            self._idle()
            if not self.initialized:
                raise ValueError("장비 초기화를 먼저 완료하세요")
            destination, direction = request.get("destination"), request.get("direction")
            if destination not in COLORS:
                raise ValueError("목적지 오류")
            # 11/18: priority stages. "stages": [[{color,quantity},...], ...]; "items" = one stage
            if "stages" in request:
                raw_stages=request.get("stages")
            elif "items" in request:
                raw_stages=[request.get("items")]
            else:
                raw_stages=[[{"color":request.get("color"),"quantity":request.get("quantity")}]]
            if not isinstance(raw_stages,list) or not 1<=len(raw_stages)<=20:
                raise ValueError("우선순위 단계는 1~20개입니다")
            items=[]
            for stage,requested in enumerate(raw_stages):
                if not isinstance(requested,list) or not 1<=len(requested)<=len(OBJECT_COLORS):
                    raise ValueError("{}순위: 옮길 물건 색과 수량을 하나 이상 입력하세요".format(stage+1))
                colors=set()
                for item in requested:
                    if not isinstance(item,dict) or set(item)!={"color","quantity"}:
                        raise ValueError("물건 항목에는 색과 수량만 입력하세요. 목적지는 한 곳입니다")
                    color,quantity=item["color"],item["quantity"]
                    if color not in OBJECT_COLORS or color in colors:
                        raise ValueError("물건 색 오류 또는 같은 단계 안에 중복된 색입니다")
                    if type(quantity) is not int or not 1<=quantity<=999:
                        raise ValueError("색별 수량은 1~999 정수입니다")
                    colors.add(color)
                    items.append(dict(stage=stage,color=color,quantity=quantity,delivered=0))
            if external:
                expected={c:sum(u["color"]==c for u in external["units"]) for c in OBJECT_COLORS}
                actual={c:sum(u["quantity"] for u in items if u["color"]==c) for c in OBJECT_COLORS}
                if len(raw_stages)!=1 or actual!=expected:
                    raise ValueError("중앙 요청 후보와 수량이 다릅니다")
            if direction not in ("clockwise", "counterclockwise"):
                raise ValueError("주행 방향 오류")
            state = self.store.snapshot()
            if self.robot.mode == "hardware":
                if not self.start_confirmed or not state.get("start_station"):
                    raise ValueError("실제 출발 칸을 먼저 선택하고 적용하세요")
                profile = self.border_profiles.get(direction)
                if (direction != self.settings.get("physical_heading") or
                        not profile or profile != self.settings.get("marker") or
                        profile.get("shape") != "black_border"):
                    raise ValueError("선택한 순환 방향의 검은 사각 테두리를 자동 등록하세요")
            if state["stations"][destination]["role"] != "dropoff":
                raise ValueError("목적지는 내려놓기용 칸이어야 합니다")
            # 11/18: refuse to start when registered pickup stock cannot cover the request
            korean=dict(red="빨강",blue="파랑",green="초록")
            stock={c:sum(row["inventory"][c] for name,row in state["stations"].items()
                         if row["role"]=="pickup" and name!=destination) for c in OBJECT_COLORS}
            short=[]
            for color in OBJECT_COLORS:
                rows=[row for row in items if row["color"]==color]
                need=sum(row["quantity"] for row in rows)
                if need>stock[color]:
                    stages=", ".join("{}순위 {}".format(row["stage"]+1,row["quantity"]) for row in rows)
                    short.append("{}: 요청 {}개 ({}), 등록 재고 {}개".format(korean.get(color,color),need,stages,stock[color]))
            if short:
                raise ValueError("등록 재고가 부족해 시작할 수 없습니다. 칸별 재고를 확인하세요 · "+" / ".join(short))
            self.robot.preflight(self.settings, destination, direction)
            mission = dict(id=uuid.uuid4().hex, destination=destination, color=items[0]["color"],
                           quantity=sum(row["quantity"] for row in items), delivered=0,
                           direction=direction,items=items,active_item=0,stage=0,stage_count=len(raw_stages),
                           start_station=state.get("start_station"),preparation_verified=False)
            if external:
                mission["external"]=copy.deepcopy(external)
            self.cancel.clear()
            self.store.change(lambda s: s.update(mission=mission, phase="preparing", alert=None))
            self.worker = threading.Thread(target=self._run, args=(mission, True), daemon=True)
            self._start_dispatch_worker(mission)
            return mission

    def _start_dispatch_worker(self,mission):
        if mission.get("external"):
            self.dispatch_deadline=time.monotonic()+10
        self.worker.start()
        if mission.get("external"):
            threading.Thread(target=self._watch_dispatch,args=(self.worker,),daemon=True).start()

    def renew_dispatch(self,cycle_id):
        with self.lock:
            mission=self.store.snapshot().get("mission") or {}
            if (mission.get("external") or {}).get("cycle_id")!=cycle_id:
                raise ValueError("중앙 실행 주기가 일치하지 않습니다")
            self.dispatch_deadline=time.monotonic()+10

    def permit_drop(self,cycle_id):
        """12/08: the bridge got the handoff square for this cycle; the waiting worker may place."""
        with self.lock:
            mission=self.store.snapshot().get("mission") or {}
            if not cycle_id or (mission.get("external") or {}).get("cycle_id")!=cycle_id:
                raise ValueError("중앙 실행 주기가 일치하지 않습니다")
            self.drop_permit=cycle_id

    def _wait_drop_permit(self,mission):
        # 12/08: fetch the next block right after a drop; wait here (block in hand) only if the
        # handoff square is still taken. The bridge keeps the dispatch lease alive meanwhile.
        external=mission.get("external")
        if not external or self.drop_permit==external["cycle_id"]:
            return
        self._status("waiting_handoff")
        self._note("인계 칸이 비기를 기다리는 중 · 블록을 든 채 대기")
        while self.drop_permit!=external["cycle_id"]:
            self._check()
            time.sleep(.2)
        self._note("인계 칸 사용 허가 · 내려놓기 시작")
        self._status("placing")

    def _watch_dispatch(self,worker):
        # Development lease: bridge refreshes every second. A bridge/network failure
        # must stop the local hardware too, rather than only changing the central UI.
        while self.worker is worker and worker.is_alive():
            if time.monotonic()>self.dispatch_deadline:
                self.stop()
                return
            time.sleep(.2)

    def _pending(self):
        mission=self.store.snapshot()["mission"]
        items=mission.get("items") or [dict(stage=0,color=mission["color"],quantity=mission["quantity"],delivered=mission["delivered"])]
        return [row for row in items if row["delivered"]<row["quantity"]]

    def _current_stage(self):
        """11/18: lowest priority stage that still has requested quantity"""
        pending=self._pending()
        return min(row.get("stage",0) for row in pending) if pending else None

    def _wanted(self):
        """11/18: colors still to deliver in the CURRENT stage only (later stages wait)"""
        stage=self._current_stage()
        return [row["color"] for row in self._pending() if row.get("stage",0)==stage]

    def _enter_stage(self):
        stage=self._current_stage()
        if stage is None:
            return None
        def update(s):
            mission=s["mission"]
            if mission.get("stage",0)!=stage or not mission.get("stage_announced"):
                mission.update(stage=stage,stage_announced=True)
                wanted=[r["color"]+" "+str(r["quantity"]-r["delivered"]) for r in mission.get("items",[])
                        if r.get("stage",0)==stage and r["delivered"]<r["quantity"]]
                Store.event(s,"{}순위 단계 시작 · 남은 물건: {}".format(stage+1,", ".join(wanted)))
        self.store.change(update)
        return stage

    def _activate_item(self,mission):
        current=self.store.snapshot()["mission"]
        items=current.get("items")
        if not items:
            return
        index=next((i for i,row in enumerate(items) if row["delivered"]<row["quantity"]),None)
        if index is None:
            raise RuntimeError("완료 수량과 색별 진행 수량이 일치하지 않습니다")
        color=items[index]["color"]
        mission["color"]=color
        def update(s):
            previous=s["mission"]["color"]
            s["mission"].update(color=color,active_item=index)
            if previous!=color:
                Store.event(s,"다음 물건 색으로 전환: "+color)
        self.store.change(update)

    def _commit_delivery(self,destination,color,delivery_id=None):
        def update(s):
            mission=s["mission"]
            if delivery_id and mission.get("last_delivery_id")==delivery_id:
                return
            if not s["carrying"] or s["carrying"]["color"]!=color:
                raise RuntimeError("운반 물건 색과 완료 기록이 일치하지 않습니다")
            if mission.get("items"):
                stage=s["carrying"].get("stage")
                rows=[row for row in mission["items"] if row["color"]==color and row["delivered"]<row["quantity"]
                      and (stage is None or row.get("stage",0)==stage)]
                if not rows:
                    raise RuntimeError("색별 요청 수량을 초과했습니다")
                row=min(rows,key=lambda r:r.get("stage",0))
                row["delivered"]+=1
            s["stations"][destination]["inventory"][color]+=1
            mission["delivered"]+=1
            if delivery_id:
                mission["last_delivery_id"]=delivery_id
            external=mission.get("external")
            if external and s["carrying"].get("central_unit"):
                unit=s["carrying"]["central_unit"]
                s.setdefault("dispatch_events",[]).append(dict(event_id=delivery_id,kind="drop",
                    cycle_id=external["cycle_id"],job_id=external["job_id"],slot=unit["slot"],attempt=unit["attempt"]))
            s["carrying"]=None
            Store.event(s,destination+" "+color+" 내려놓기 확인 · 완료 수량 +1")
        self.store.change(update)

    def _commit_pick(self, mission, station, color, stage, pick_id, hold_raw=None):
        """Commit a physically confirmed grasp before arm/road recovery can fail."""
        def update(s):
            carrying=s.get("carrying")
            if carrying:
                if (carrying.get("pick_id")==pick_id and carrying.get("color")==color and
                        carrying.get("source")==station and carrying.get("mission_id")==mission.get("id")):
                    return
                raise RuntimeError("이미 운반 중인 물건이 있어 집기 기록을 추가할 수 없습니다")
            if s["stations"][station]["inventory"][color]<1:
                raise RuntimeError("집기 확인 후 수거 재고를 차감할 수 없습니다")
            external=mission.get("external")
            unit=next((u for u in external["units"] if u["color"]==color),None) if external else None
            if external and unit is None:
                raise RuntimeError("중앙 요청과 잡은 물건이 다릅니다")
            s["stations"][station]["inventory"][color]-=1
            s["carrying"]=dict(color=color,source=station,stage=stage,quantity=1,
                pick_id=pick_id,mission_id=mission.get("id"),hold_raw=hold_raw,grasp_confirmed=True)
            if s.get("mission") and s["mission"].get("id")==mission.get("id"):
                items=s["mission"].get("items") or []
                s["mission"].update(color=color,active_item=next((i for i,row in enumerate(items)
                    if row["color"]==color and row.get("stage",0)==stage),0))
                if external:
                    # Candidate colors are alternatives: the first physically found cube wins.
                    # End this local cycle after exactly one confirmed delivery.
                    s["mission"].update(quantity=1,items=[dict(stage=0,color=color,quantity=1,delivered=0)],active_item=0)
                    s["carrying"]["stage"]=0
                    s["carrying"]["central_unit"]=copy.deepcopy(unit)
                    s.setdefault("dispatch_events",[]).append(dict(event_id=pick_id,kind="pick",
                        cycle_id=external["cycle_id"],job_id=external["job_id"],slot=unit["slot"],attempt=unit["attempt"]))
            Store.event(s,station+" "+color+" 잡힘 확인 · 수거 재고 -1 · 운반 중 1개")
        self.store.change(update)
        mission["color"]=color
        if mission.get("external"):
            mission.update(quantity=1,items=[dict(stage=0,color=color,quantity=1,delivered=0)],active_item=0)

    def _pick_with_commit(self, mission, colors, station, stage, single=False):
        pick_id=uuid.uuid4().hex
        previous=getattr(self.robot,"on_pick_confirmed",None)
        def confirmed(color, source, raw):
            if color not in colors or source!=station:
                raise RuntimeError("실제 집기 색·수거 칸과 작업 기록이 다릅니다")
            self._commit_pick(mission,station,color,stage,pick_id,raw)
        self.robot.on_pick_confirmed=confirmed
        started,log_at=time.time(),self._pick_log_size()
        outcome=dict(result="error",color=None)
        try:
            if not single and hasattr(self.robot,"pick_any"):
                result,color=self.robot.pick_any(colors,station)
            else:
                color=colors[0]
                result=self.robot.pick(color,station)
            outcome.update(result=result,color=color)
            if result=="picked":
                confirmed(color,station,getattr(self.robot,"carry_raw",None))
            elif (self.store.snapshot().get("carrying") or {}).get("pick_id")==pick_id:
                raise RuntimeError("잡힘 기록과 집기 결과가 다릅니다. 물건을 보유한 채 정지합니다")
            return result,color
        except InterruptedError:
            outcome["result"]="interrupted"
            raise
        finally:
            self.robot.on_pick_confirmed=previous
            self._record_pick(station,colors,outcome,started,log_at)

    def resume_carrying(self):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("작업 진행 중입니다")
            state=self.store.snapshot()
            mission=state.get("mission")
            carrying=state.get("carrying") or {}
            if (not mission or not carrying.get("grasp_confirmed") or
                    carrying.get("mission_id")!=mission.get("id") or
                    mission.get("ended_by_operator") or mission["delivered"]>=mission["quantity"]):
                raise ValueError("현재 작업에서 잡힘이 확인된 운반 물건이 없습니다")
            if state["stations"][mission["destination"]]["role"]!="dropoff":
                raise ValueError("목적지 설정을 확인하세요")
            self._require_checked(state, mission)
            self.cancel.clear()
            self._status("recovering_transport")
            self._note("주행선·잡힘 확인 후 기존 목적지 운반 재개 요청")
            self.worker=threading.Thread(target=self._run,
                args=(copy.deepcopy(mission),False,True),daemon=True)
            self._start_dispatch_worker(mission)

    def _deliver_carried(self, mission):
        carrying=self.store.snapshot().get("carrying")
        if not carrying or carrying["color"]!=mission["color"]:
            raise RuntimeError("운반 물건과 작업 색을 확인할 수 없습니다")
        self._status("transporting")
        visited=set()
        while self.store.snapshot().get("current_station")!=mission["destination"]:
            self._check()
            station=self.robot.next_station()
            self._check()
            self.store.change(lambda s:s.update(current_station=station,location_source="detected"))
            if station==mission["destination"]:
                break
            if station in visited:
                raise RuntimeError("목적지 칸을 찾지 못했습니다")
            visited.add(station)
        self.robot.stop_at_station()
        self._check()
        self._status("placing")
        self._place_with_commit(mission)
        self._check()

    def _place_with_commit(self, mission):
        self._wait_drop_permit(mission)
        delivery_id=uuid.uuid4().hex
        previous=getattr(self.robot,"on_place_confirmed",None)
        def confirmed():
            self._commit_delivery(mission["destination"],mission["color"],delivery_id)
        self.robot.on_place_confirmed=confirmed
        try:
            if not self.robot.place(mission["destination"]):
                raise RuntimeError("내려놓기를 확인하지 못했습니다. 운반 상태와 목적지를 확인하세요")
            confirmed()
        finally:
            self.robot.on_place_confirmed=previous

    def test_pick_current(self,color):
        with self.lock:
            self._idle()
            if not self.initialized:
                raise ValueError("장비 초기화가 필요합니다")
            state=self.store.snapshot()
            station=state.get("current_station")
            if color not in OBJECT_COLORS or station not in COLORS:
                raise ValueError("현재 칸과 물건 색을 확인하세요")
            row=state["stations"][station]
            if row["role"]!="pickup" or row["inventory"][color]<1:
                raise ValueError("현재 칸에 등록된 수거 재고가 없습니다")
            mission=state.get("mission") or {}
            destination=mission.get("destination")
            if destination not in COLORS:
                raise ValueError("작업 목적지가 없습니다")
            direction=self.settings["physical_heading"]
            self.robot.preflight(self.settings,destination,direction)
            self.cancel.clear()
            def job():
                try:
                    self._status("picking")
                    self.robot.prepare(direction)
                    result,_=self._pick_with_commit(mission,[color],station,self._current_stage(),single=True)
                    if result!="picked":
                        raise RuntimeError("현재 위치 집기 테스트 실패: "+str(result))
                    self._note("전후진 보정 집기 테스트 완료 · 자동 운반은 시작하지 않음")
                    self._status("stopped")
                except Exception as error:
                    self._trace()
                    self._preserve_uncertain_load({"color":color})
                    self._status("error",str(error))
                finally:
                    self.robot.emergency_stop()
            self.worker=threading.Thread(target=job,daemon=True)
            self.worker.start()

    def retry_place(self):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("작업 진행 중입니다")
            state=self.store.snapshot()
            mission=state.get("mission")
            if not mission or not state.get("carrying") or state["current_station"]!=mission["destination"]:
                raise ValueError("목적지에서 물건을 운반 중일 때만 내려놓기를 재시도할 수 있습니다")
            if state["carrying"]["color"]!=mission["color"]:
                raise ValueError("운반 물건과 작업 색이 다릅니다")
            self.robot.preflight(self.settings,mission["destination"],mission["direction"])
            self.cancel.clear()
            def job():
                try:
                    if self.robot.mode=="hardware":
                        self.robot._load()
                        self.robot.ns["_run"]["on"]=True
                        raw=self.robot.ns["read_raw"](4)
                        if raw is None:
                            raise RuntimeError("집게 위치를 읽지 못했습니다")
                        self.robot.carry_raw=raw
                    self.robot.stop_at_station()
                    self._status("placing")
                    self._place_with_commit(mission)
                    self._status("completed" if self.store.snapshot()["mission"]["delivered"]>=mission["quantity"] else "stopped")
                except InterruptedError:
                    self._status("stopped","내려놓기 재시도가 정지됐습니다. 물건 상태를 확인하세요")
                except Exception as error:
                    self._trace()
                    self._preserve_uncertain_load(mission)
                    self._status("error",str(error))
                finally:
                    self.robot.emergency_stop()
            self.worker=threading.Thread(target=job,daemon=True)
            self._start_dispatch_worker(mission)

    def resume(self):
        """11/18: continue the stopped/failed mission with its progress (stages, per-color counts)."""
        with self.lock:
            self._idle()
            if not self.initialized:
                raise ValueError("장비 초기화를 먼저 완료하세요")
            state=self.store.snapshot()
            mission=state.get("mission")
            if not mission:
                raise ValueError("이어서 할 작업이 없습니다")
            if mission.get("ended_by_operator"):
                raise ValueError("운영자가 종료한 작업입니다. 새 작업을 등록하세요")
            # "idle": re-initializing the device after a stop must not lose the mission
            if state["phase"] not in ("stopped","error","idle"):
                raise ValueError("정지 또는 오류로 멈춘 작업만 이어서 시작할 수 있습니다")
            if mission["delivered"]>=mission["quantity"]:
                raise ValueError("이미 완료된 작업입니다")
            if state.get("needs_robot_review") or getattr(self.robot,"uncertain",False):
                raise ValueError("물건 상태를 먼저 확인하세요")
            if not state.get("current_station"):
                raise ValueError("현재 위치를 모릅니다. 출발 위치를 먼저 설정하세요")
            if state["stations"][mission["destination"]]["role"]!="dropoff":
                raise ValueError("목적지는 내려놓기용 칸이어야 합니다")
            korean=dict(red="빨강",blue="파랑",green="초록")
            items=mission.get("items") or [dict(stage=0,color=mission["color"],quantity=mission["quantity"],delivered=mission["delivered"])]
            short=[]
            for color in OBJECT_COLORS:
                need=sum(r["quantity"]-r["delivered"] for r in items if r["color"]==color)
                stock=sum(row["inventory"][color] for name,row in state["stations"].items()
                          if row["role"]=="pickup" and name!=mission["destination"])
                if need>stock:
                    short.append("{}: 남은 요청 {}개, 등록 재고 {}개".format(korean.get(color,color),need,stock))
            if short:
                raise ValueError("등록 재고가 부족해 이어서 시작할 수 없습니다. 칸별 재고를 확인하세요 · "+" / ".join(short))
            self._require_checked(state, mission)
            self.robot.preflight(self.settings,mission["destination"],mission["direction"])
            resumed=copy.deepcopy(mission)
            def update(s):
                s["mission"]["stage_announced"]=False
                s.update(phase="preparing",alert=None)
                Store.event(s,"멈춘 작업 이어서 시작 · 완료 {}/{}개".format(mission["delivered"],mission["quantity"]))
            self.cancel.clear()
            self.store.change(update)
            self.worker=threading.Thread(target=self._run,args=(resumed, resumed.get("preparation_verified") is False),
                                         kwargs=dict(resumed=True),daemon=True)
            self._start_dispatch_worker(resumed)
            return resumed

    def stop(self):
        self.cancel.set()
        self.robot.emergency_stop()
        self._note("관리자 정지 요청")

    def _trace(self):
        """11/16: full traceback of a failed job -> data/errors.log"""
        root = getattr(self.robot, "root", None)
        if root is None:
            return
        try:
            import os, time, traceback
            with open(os.path.join(str(root), "data", "errors.log"), "a", encoding="utf-8") as f:
                f.write("==== {}\n{}\n".format(time.strftime("%Y-%m-%d %H:%M:%S"), traceback.format_exc()))
        except Exception:
            pass

    def _finish_pose(self):
        """11/17: job finished -> back to the driving pose (never turns a finished job into an error)"""
        finish = getattr(self.robot, "finish_pose", None)
        if finish is None:
            return
        try:
            finish()
            self._note("작업 완료 · 주행 자세로 초기화")
        except InterruptedError:
            raise
        except Exception as error:
            self._trace()
            self._note("작업 완료 후 자세 초기화 실패: " + str(error))

    def _check(self):
        if self._run_info:
            self._track_drive()
        if self.cancel.is_set():
            raise InterruptedError("관리자 정지")

    def _preserve_uncertain_load(self, mission):
        if getattr(self.robot,"uncertain",False):
            self.store.change(lambda s:s.update(carrying=s["carrying"] or {
                "color":mission["color"],"source":s["current_station"],"uncertain":True}))

    def _collection_lap_message(self, mission, stage, station):
        names=dict(red="빨강",blue="파랑",green="초록",purple="보라",orange="주황",yellow="노랑")
        pending=[row for row in self._pending() if row.get("stage",0)==stage]
        remaining=", ".join("{} {}개".format(names[row["color"]],row["quantity"]-row["delivered"]) for row in pending)
        location=names.get(station,station)
        if station==mission.get("start_station"):
            position="출발 칸({})으로 돌아와 정지했습니다.".format(location)
        else:
            position="현재 정지 칸: {}.".format(location)
        return ("현재 단계의 물건을 한 바퀴 동안 수거하지 못해 작업을 정지했습니다.\n"
                "{}\n남은 요청: {}순위 · {}\n"
                "다음 순위로 넘어가지 않으며, 완료 수량과 재고는 유지됩니다.\n"
                "수거 칸의 재고와 블록 위치를 확인하고, 확인 필요 칸은 ‘확인 완료’를 누른 뒤 ‘멈춘 작업 이어서 시작’을 눌러주세요.").format(position,stage+1,remaining)

    def _run(self, mission, verify_preparation=False, resume_load=False, resumed=False):
        self._run_begin(mission,resumed or resume_load)
        try:
            if resume_load:
                state=self.store.snapshot()
                carrying=state["carrying"]
                self.robot.prepare_loaded_transport(self.settings,mission["direction"],carrying,state.get("current_station"))
                self._check()
                self.initialized=True
                mission["color"]=carrying["color"]
                self._note("주행선·잡힘 확인 완료 · 재집기 없이 기존 목적지 운반 재개")
            if verify_preparation and self.robot.mode == "hardware":
                # Registration is checked by start()/resume(). The drop zone may
                # be at a different station; inspect it only when placing there.
                self._check()
                self.store.change(lambda s:s["mission"].update(preparation_verified=True))
                self.start_confirmed = False
                self._note("등록된 테두리 설정 사용 · 현장 인식은 목적지 도착 후 진행")
            if not resume_load:
                self.robot.prepare(mission["direction"])
            while self.store.snapshot()["mission"]["delivered"] < mission["quantity"]:
                self._check()
                if self.store.snapshot().get("carrying"):
                    self._deliver_carried(mission)
                    continue
                stage=self._enter_stage()
                wanted=self._wanted()
                if not wanted:
                    raise RuntimeError("완료 수량과 색별 진행 수량이 일치하지 않습니다")
                self._status("searching")
                seen = set()
                # 11/17: a full lap ends when we are back at the station this search started from
                # (unless that station itself still has requested stock: then check it first)
                origin = self.store.snapshot().get("current_station")
                origin_row = self.store.snapshot()["stations"].get(origin) if origin else None
                if origin_row and not (origin_row["role"] == "pickup" and any(origin_row["inventory"][c] > 0 for c in wanted)):
                    seen.add(origin)
                while True:
                    self._check()
                    station = self.robot.next_station()
                    self._check()
                    self.store.change(lambda s: s.update(current_station=station,location_source="detected"))
                    if station in seen:
                        self.robot.stop_at_station()
                        event_id=self._record("lap_fail",station=station,wanted=list(wanted),stage=stage)
                        if event_id:
                            self._save_photos(event_id,self._camera_photo())
                        raise RuntimeError(self._collection_lap_message(mission,stage,station))
                    seen.add(station)
                    row = self.store.snapshot()["stations"][station]
                    # 11/17: any requested color with stock here; stations without one are passed
                    colors = [c for c in wanted if row["inventory"][c] > 0] if row["role"] == "pickup" else []
                    if not colors:
                        continue
                    self.robot.stop_at_station()
                    self._status("picking")
                    result,color=self._pick_with_commit(mission,colors,station,stage)
                    if result not in ("picked", "not_found", "missed"):
                        raise RuntimeError("집기 결과를 확인할 수 없습니다")
                    if result != "picked":
                        # 11/18: not seen at all -> stock check; seen but not grasped -> cube position reset
                        if result == "not_found":
                            label, detail = "재고 확인 필요", "탐색에서 요청 색 큐브를 찾지 못함"
                        else:
                            label, detail = "큐브 위치 재설정 필요", "큐브는 보였지만 집지 못함"
                        def mismatch(s):
                            s["stations"][station].update(needs_check=True, note=label + " · " + detail)
                            Store.event(s, "{} {} ({})".format(station, label, detail))
                        self.store.change(mismatch)
                        if result == "missed":
                            self.robot.confirm_road_line()
                            self._check()
                            self._note("집기 실패 · 주행선 확인 완료 · 팝업 없이 다음 수거 칸 탐색")
                        self._status("searching")
                        continue
                    self._check()
                    break
                self._deliver_carried(mission)
            self._finish_pose()
            self._check()
            self._status("completed")
            if mission.get("external"):
                self.dispatch_completed_here.add(mission["external"]["cycle_id"])
        except InterruptedError:
            self._preserve_uncertain_load(mission)
            self._status("stopped", "작업이 정지됐습니다. 운반 중이면 물건 상태를 확인하세요")
        except Exception as error:
            self._trace()
            self._preserve_uncertain_load(mission)
            state=self.store.snapshot()
            if (state.get("carrying") or {}).get("grasp_confirmed") and state["phase"] in ("picking","recovering_transport"):
                self._status("carrying_recovery",
                    "물건은 잡았지만 주행선 복귀 또는 운반 준비에 실패했습니다.\n원인: "+str(error)+"\n물건을 잡은 상태로 정지했습니다. 로봇을 인근 주행선 위에 정렬한 뒤 ‘주행선 확인 후 운반 재개’를 눌러주세요.")
            else:
                self._status("error", str(error))
        finally:
            try:
                self.robot.emergency_stop()
            finally:
                self._run_end()
