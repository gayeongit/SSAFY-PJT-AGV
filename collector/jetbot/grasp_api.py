"""Detection -> selection -> constrained approach -> grasp, with explicit states."""
import copy
import base64
import json
import math
import threading
import time
import uuid
from pathlib import Path
import numpy as np
import cv2
from grasp_vision import detect_hat,fingerprint,locate_selected
from grasp_kinematics import ArmModel,finite_vector,ray_to_height


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class GraspError(RuntimeError):
    def __init__(self,code,message,details=None):
        super().__init__(message);self.code=code;self.details=details or {}
    def as_dict(self):return {'error':str(self),'code':self.code,'details':self.details}


class GraspController:
    def __init__(self,frame_provider,config_path=None,pose_provider=None,executor_factory=None):
        self.frame_provider=frame_provider
        path=Path(config_path or Path(__file__).with_name('grasp_calibration.json'))
        self.config=json.loads(path.read_text(encoding='utf-8'))
        if pose_provider is None:
            from grasp_hardware import read_pose
            pose_provider=read_pose
        self.pose_provider=pose_provider
        if executor_factory is None:
            from grasp_hardware import Executor
            executor_factory=Executor
        self.executor_factory=executor_factory
        self.lock=threading.RLock();self.cancel=threading.Event();self.thread=None
        self.objects={};self.selection=None;self.plan=None;self.requests={}
        self.state={'phase':'IDLE','busy':False,'error':None,'verified_grasp':False,'contact':None}

    def fresh_frame(self):
        item=self.frame_provider()
        if item is None or item.get('frame') is None or not math.isfinite(float(item.get('age_ms',float('inf')))) or not 0<=item['age_ms']<=self.config['limits']['maximum_frame_age_ms']:
            raise GraspError('STALE_CAMERA','새 카메라 프레임이 필요합니다.')
        return item

    def missing(self,hardware=False):
        missing=[k for k,v in self.config['verified'].items() if v is not True]
        c=self.config['camera'];g=self.config['gripper'];limits=self.config['limits']
        if c.get('intrinsics') is None or c.get('base_from_camera') is None:missing.append('camera_matrices')
        if any(v is None for v in c.get('pose_ticks',{}).values()):missing.append('fixed_camera_pose')
        if g.get('max_opening_mm') is None or len(g.get('gap_angle_table',[]))<2:missing.append('gripper_opening_measurement')
        if any(x is None for x in [g.get('contact_load_raw'),g.get('maximum_load_raw'),limits.get('maximum_servo_load_raw')]):missing.append('load_limits')
        if hardware and self.config.get('hardware_enabled') is not True:missing.append('hardware_enabled')
        return sorted(set(missing))

    def status(self):
        with self.lock:
            return dict(self.state,selection=self.public_selection(),plan=self.public_plan(),
                        missing_calibration=self.missing(True),model=self.config['model_source'],
                        hardware_enabled=self.config['hardware_enabled'])

    def public_selection(self):
        if self.selection is None:return None
        return {k:v for k,v in self.selection.items() if k!='fingerprint'}

    def public_plan(self):
        if self.plan is None:return None
        p=copy.deepcopy(self.plan)
        for segment in p.get('segments',{}).values():
            samples=segment.pop('samples',[])
            segment['sample_count']=len(samples)
            segment['preview_q_deg']=[s['q_deg'] for s in samples[::max(1,len(samples)//12)]]
            if samples:segment['end_q_deg']=samples[-1]['q_deg']
        return p

    def idle(self):
        if self.state['busy']:raise GraspError('BUSY','현재 동작이 끝나거나 정지한 후 요청하세요.')

    def require_contact(self, plan_id):
        contact = self.state.get('contact')
        if (not isinstance(contact, dict) or contact.get('contact_candidate') is not True
                or contact.get('plan_id') != plan_id):
            raise GraspError('NO_GRIP_CONTACT', '이번 잡기에서 집게와 물체의 접촉을 감지하지 못했습니다.')

    def record_contact(self, result, plan_id):
        with self.lock:
            self.state['contact'] = dict(result, plan_id=plan_id) if isinstance(result, dict) else None
            self.require_contact(plan_id)

    def object_detection(self,payload):
        with self.lock:
            self.idle();query=payload.get('target','hat')
            if query not in ('hat','모자'):
                raise GraspError('UNSUPPORTED_TARGET','현재 검출 프로필은 화면의 베이지색 모자용입니다.')
            image=self.fresh_frame();objects=detect_hat(image['frame']);self.objects={}
            for obj in objects:
                obj.update(object_id=uuid.uuid4().hex,frame_id=image['frame_id'],detected_at=time.time())
                self.objects[obj['object_id']]=copy.deepcopy(obj)
            preview=image['frame'].copy()
            for obj in objects:
                x,y,w,h=obj['body_bbox_px']
                cv2.rectangle(preview,(x,y),(x+w,y+h),(40,230,80),2)
                cv2.putText(preview,'hat body candidate',(x,max(18,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.45,(40,230,80),1)
            ok,encoded=cv2.imencode('.jpg',preview,[cv2.IMWRITE_JPEG_QUALITY,75])
            return {'objects':objects,'frame_id':image['frame_id'],'age_ms':image['age_ms'],
                    'preview_jpeg':base64.b64encode(encoded.tobytes()).decode('ascii') if ok else None,
                    'scope':'beige_hat_candidate_profile','requires_target_confirmation':True}

    def select_target(self,payload):
        with self.lock:
            self.idle()
            self.plan=None
            self.state['contact']=None
            if payload.get('target') not in ('hat','모자'):
                raise GraspError('TARGET_REQUIRED','target에 집을 대상인 hat 또는 모자를 넣으세요.')
            obj_id=payload.get('object_id')
            if obj_id is None:
                if len(self.objects)!=1:raise GraspError('AMBIGUOUS_TARGET','검출 후 object_id로 대상을 선택하세요.')
                obj_id=next(iter(self.objects))
            if obj_id not in self.objects:raise GraspError('UNKNOWN_OBJECT','현재 검출 목록의 object_id가 아닙니다.')
            original=self.objects[obj_id]
            if time.time()-original['detected_at']>60:raise GraspError('OLD_DETECTION','다시 검출한 뒤 선택하세요.')
            image=self.fresh_frame()
            # Re-detect at selection time rather than selecting a stale cached box.
            candidates=detect_hat(image['frame'])
            from grasp_vision import iou
            matches=[o for o in candidates if iou(o['bbox_px'],original['bbox_px'])>.65]
            if len(matches)!=1:raise GraspError('TARGET_CHANGED','대상이 이동했거나 모호합니다. 다시 검출하세요.')
            region=payload.get('grasp_region','body')
            if region!='body':raise GraspError('UNSUPPORTED_REGION','현재 집기 영역은 모자 몸통(body)입니다.')
            size=payload.get('dimensions_mm',{'width':50.})
            if not isinstance(size,dict):raise ValueError('dimensions_mm must be an object')
            width=float(size.get('width',50.))
            if not math.isfinite(width) or not 5<=width<=200:raise ValueError('width must be 5..200 mm')
            self.selection=dict(matches[0],object_id=obj_id,selection_id=uuid.uuid4().hex,
                grasp_region='body',dimensions_mm={'width':width,'height':size.get('height')},
                selected_frame_id=image['frame_id'],selected_at=time.time(),
                fingerprint=fingerprint(image['frame'],matches[0]['bbox_px']))
            self.plan=None;self.state.update(phase='TARGET_SELECTED',error=None,verified_grasp=False)
            return {'selection':self.public_selection(),'phase':self.state['phase']}

    def verify_target(self):
        if self.selection is None:raise GraspError('NO_TARGET','먼저 select_target으로 대상을 확정하세요.')
        image=self.fresh_frame()
        try:return locate_selected(image['frame'],self.selection)
        except ValueError as e:raise GraspError('TARGET_CHANGED',str(e))

    def move_optimization(self,payload):
        with self.lock:
            self.idle()
            if payload.get('mode','plan')=='execute':return self.start_job('approach',payload)
            if payload.get('mode','plan')!='plan':raise ValueError('mode must be plan or execute')
            self.plan=None # Failed replanning must not leave an older executable plan.
            self.state['contact']=None
            observed=self.verify_target()
            simulation=payload.get('simulation',False)
            if not isinstance(simulation,bool):raise ValueError('simulation must be boolean')
            config=copy.deepcopy(self.config)
            if simulation:
                target=finite_vector(payload.get('target_xyz_mm'),3,'simulation target_xyz_mm')
                current=finite_vector(payload.get('current_q_deg'),2,'simulation current_q_deg')
                gap=float(payload.get('simulation_max_opening_mm',0))
                if not math.isfinite(gap) or not 1<=gap<=150:raise ValueError('Specify simulation_max_opening_mm (1..150)')
                config['gripper']['max_opening_mm']=gap
                pose={'positions':{},'q_deg':current.tolist()}
            else:
                missing=self.missing()
                if missing:raise GraspError('CALIBRATION_REQUIRED','실제 좌표를 계산하기 위한 보정값이 없습니다.',{'missing':missing})
                frame=self.fresh_frame()['frame']
                if list(frame.shape[1::-1])!=config['camera']['image_size']:
                    raise GraspError('CAMERA_SIZE_CHANGED','카메라 해상도가 보정 당시와 다릅니다.')
                if payload.get('grasp_height_mm') is None:
                    raise ValueError('grasp_height_mm is required for a calibrated plan')
                height=float(payload['grasp_height_mm'])
                if not math.isfinite(height):raise ValueError('Invalid grasp height')
                pose=self.pose_provider();current=pose['q_deg']
                self.validate_camera_pose(pose)
                target=ray_to_height(observed['body_center_px'],config['camera'],height)
            model=ArmModel(config)
            try:plan=model.optimize(current,target,self.selection['dimensions_mm']['width'])
            except ValueError as e:raise GraspError('NO_FEASIBLE_GRASP',str(e))
            plan.update(plan_id=uuid.uuid4().hex,selection_id=self.selection['selection_id'],
                        created_at=time.time(),simulation_only=simulation,
                        current_q_deg=list(current),pose_positions=pose['positions'],
                        calibrated=not bool(self.missing()),
                        notes=['CAD TCP is an arc-center approximation until contact calibration',
                               'Yaw is held fixed; target must be inside the arm plane',
                               'Grasp contact is not inferred from reaching the joint target'])
            self.plan=plan;self.state.update(phase='PLAN_READY',error=None)
            return {'plan':self.public_plan(),'missing_calibration':self.missing(True)}

    def validate_camera_pose(self,pose):
        for sid,expected in self.config['camera']['pose_ticks'].items():
            if expected is None or abs(pose['positions'][sid]-expected)>self.config['camera']['pose_tolerance_ticks']:
                raise GraspError('CAMERA_POSE_CHANGED','카메라/회전축 자세가 보정 당시와 다릅니다.')

    def validate_execution_config(self):
        g=self.config['gripper']
        table=np.asarray(g.get('gap_angle_table'),dtype=float)
        if table.ndim!=2 or table.shape[1]!=2 or len(table)<2 or not np.all(np.isfinite(table)):
            raise GraspError('INVALID_CALIBRATION','집게 폭-각도 보정표가 유효하지 않습니다.')
        if not np.all(np.diff(table[:,0])>0) or not (np.all(np.diff(table[:,1])>0) or np.all(np.diff(table[:,1])<0)):
            raise GraspError('INVALID_CALIBRATION','집게 보정표는 단조 증가/감소해야 합니다.')
        max_opening = g.get('max_opening_mm')
        if table[0,0]<0 or not finite_number(max_opening) or not 0<max_opening<=table[-1,0] or np.max(np.abs(table[:,1]))>108:
            raise GraspError('INVALID_CALIBRATION','집게 보정 범위가 유효하지 않습니다.')
        compression, closing_speed = g.get('max_compression_mm'), g.get('closing_speed_deg_s')
        if not all(map(finite_number, (compression, closing_speed))) or not 0<=compression<=2 or not 0<closing_speed<=5:
            raise GraspError('INVALID_CALIBRATION','집게 닫힘 설정이 허용 범위를 넘습니다.')
        self.validate_lift_limits()

    def validate_lift_limits(self):
        g, limits = self.config['gripper'], self.config['limits']
        contact, maximum, servo_max = g.get('contact_load_raw'), g.get('maximum_load_raw'), limits.get('maximum_servo_load_raw')
        if not all(map(finite_number, (contact, maximum, servo_max))) or not 0 < contact < maximum <= servo_max < 1024:
            raise GraspError('INVALID_CALIBRATION','검증된 접촉/부하 한계가 필요합니다.')
        if 'observed_empty_peak_raw' in g:
            peak = g['observed_empty_peak_raw']
            if not finite_number(peak) or not 0 <= peak <= 1023:
                raise GraspError('INVALID_CALIBRATION', '빈 집게의 측정 기록에서 최대 모터 출력값을 확인하세요.')
            if contact <= peak:
                raise GraspError('INVALID_CALIBRATION', '접촉 기준이 빈 집게의 최대 출력과 겹칩니다. 큐브에 닿았을 때의 출력을 따로 측정하세요.')
        speed, acceleration = limits.get('joint_speed_deg_s'), limits.get('joint_acceleration_deg_s2')
        if not all(map(finite_number, (speed, acceleration))) or not 0<speed<=15 or not 0<acceleration<=40:
            raise GraspError('INVALID_CALIBRATION','관절 속도/가속도 설정이 허용 범위를 넘습니다.')

    def grab(self,payload):
        with self.lock:
            self.idle()
            if payload.get('mode','preview')=='preview':
                if self.plan is None:raise GraspError('NO_PLAN','먼저 move_optimization으로 경로를 계산하세요.')
                return {'plan_id':self.plan['plan_id'],'simulation_only':self.plan['simulation_only'],
                        'sequence':['open_to_object_width_plus_margin','approach_with_both_joints',
                                    'descend_to_body_contact_point','close_slowly_until_calibrated_limit',
                                    'hold_and_verify_contact','lift_only_after_explicit_contact_confirmation'],
                        'verified_grasp':False,'missing_calibration':self.missing(True)}
            if payload.get('mode')!='execute':raise ValueError('mode must be preview or execute')
            phase='lift' if payload.get('confirm_grasp') is True else 'grasp'
            return self.start_job(phase,payload)

    def start_job(self,kind,payload):
        self.idle()
        rid=payload.get('request_id')
        if not isinstance(rid,str) or not 1<=len(rid)<=100:raise ValueError('A unique request_id is required')
        if rid in self.requests:
            old=self.requests[rid]
            if old['kind']!=kind or old['plan_id']!=payload.get('plan_id'):raise GraspError('REQUEST_ID_CONFLICT','request_id를 재사용할 수 없습니다.')
            return {'duplicate':True,'job_id':old['job_id'],'status':dict(self.state)}
        if self.plan is None or payload.get('plan_id')!=self.plan['plan_id']:raise GraspError('NO_PLAN','유효한 plan_id가 필요합니다.')
        if self.plan['simulation_only']:raise GraspError('SIMULATION_ONLY','시뮬레이션 경로는 실제 실행할 수 없습니다.')
        missing=self.missing(True)
        if missing:raise GraspError('CALIBRATION_REQUIRED','하드웨어 보정이 완료되지 않았습니다.',{'missing':missing})
        self.validate_execution_config()
        if time.time()-self.plan['created_at']>self.config['limits']['plan_valid_seconds']:raise GraspError('PLAN_EXPIRED','경로를 다시 계산하세요.')
        if kind=='approach' and self.state['phase']!='PLAN_READY':raise GraspError('INVALID_PHASE','계획 완료 상태에서만 접근할 수 있습니다.')
        if kind=='grasp' and self.state['phase']!='PREGRASP_REACHED':raise GraspError('INVALID_PHASE','먼저 접근 자세로 이동해야 합니다.')
        if kind=='lift':
            if self.state['phase']!='HOLDING_UNVERIFIED':raise GraspError('INVALID_PHASE','집기를 시도한 뒤 실제 파지를 확인해야 합니다.')
            self.require_contact(self.plan['plan_id'])
        if kind!='lift':self.verify_target()
        pose=self.pose_provider();self.validate_camera_pose(pose)
        expected=self.plan['current_q_deg'] if kind=='approach' else self.plan['segments']['approach' if kind=='grasp' else 'descend']['samples'][-1]['q_deg']
        if max(abs(a-b) for a,b in zip(expected,pose['q_deg']))>1.2:raise GraspError('POSE_CHANGED','팔 자세가 계획과 다릅니다.')
        self.cancel=threading.Event();job=uuid.uuid4().hex
        self.requests[rid]={'kind':kind,'plan_id':self.plan['plan_id'],'job_id':job}
        # Color grabs and relative lifts must remain idempotent for this session.
        legacy_ids = [key for key, request in self.requests.items()
                      if request['kind'] in ('approach', 'grasp', 'lift')]
        if len(legacy_ids) > 100:
            del self.requests[legacy_ids[0]]
        self.state.update(phase=kind.upper()+'_RUNNING',busy=True,error=None,error_code=None,job_id=job)
        if kind!='lift':self.state['contact']=None
        self.thread=threading.Thread(target=self._run_job,args=(kind,copy.deepcopy(self.plan),expected,self.cancel),daemon=True)
        self.thread.start()
        return {'job_id':job,'status':dict(self.state)}

    def _run_job(self,kind,plan,expected,cancel):
        controller=None;failure=None;failure_code=None;final=None
        def emit(stage):
            with self.lock:self.state['stage']=stage
        try:
            controller=self.executor_factory(self.config,ArmModel(self.config),cancel,emit,self.fresh_frame)
            controller.open(expected,plan)
            if kind=='approach':
                controller.gap(plan['opening_mm']);controller.segment('approach',plan['segments']['approach'])
                final='PREGRASP_REACHED'
            elif kind=='grasp':
                controller.segment('descend',plan['segments']['descend'])
                result=controller.gap(self.selection['dimensions_mm']['width']-self.config['gripper']['max_compression_mm'],closing=True)
                self.record_contact(result,plan['plan_id'])
                final='HOLDING_UNVERIFIED'
            else:
                controller.segment('lift',plan['segments']['lift']);final='LIFT_FINISHED_OPERATOR_CONFIRMED'
        except BaseException as exc:
            failure=str(exc)
            failure_code=getattr(exc,'code','EXECUTION_FAILED')
        finally:
            if controller:
                try:controller.close()
                except Exception as exc:
                    failure=(failure+'; ' if failure else '')+str(exc)
                    failure_code=failure_code or 'EXECUTION_FAILED'
            with self.lock:
                self.state.update(phase='STOPPED' if cancel.is_set() else ('FAULT' if failure else final),
                                  busy=False,error=failure,error_code=failure_code,verified_grasp=False)

    def stop(self,payload=None):
        self.cancel.set()
        with self.lock:
            if not self.state['busy']:self.state['phase']='STOPPED'
            return {'stop_requested':True,'status':dict(self.state)}

    def shutdown(self):
        self.cancel.set()
        if self.thread:self.thread.join(timeout=5)
