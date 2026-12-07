"""One autonomous, color-selected move using the nine taught lipless poses."""
import argparse
import json
import signal
import threading
import time
import uuid
from pathlib import Path

# Initialize the board driver's module path before loading the adapter.
from loading_mission import JawLateralTrim, NoLift, PickTargetLost, Slot, Stop, pick_from_source, transfer
from loading_motion import Live, far_pick_reach, near_pick_reach, settings, solve, tip, vis
from loading_vision import projected_tilt_pixels
from lipless_zone2 import cube_pose, project_floor
from warehouse_midface import (FloorReference, WAREHOUSE_PROBE_CENTER_X_MM, anchored_floor_reference, contour_landmarks, foreground_floor_yaw,
                               isolated_face_landmarks, landmarks)
from cube_instances import detect_dashboard_cubes, foreground_rim_image, tracking_view
from center_alignment import at_travel_height

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROFILE = HERE / 'loading_profile.json'


class RaisedFaceCorrection(Stop):
    """Measured yaw from an exposed floor edge, before any arm descent."""
    def __init__(self,box,tilt,yaw):
        super().__init__('CUBE_FACE_NEEDS_TURN','앞 큐브의 옆면에 맞춰 팔 방향을 확인합니다.')
        self.box,self.tilt,self.yaw=box,tilt,yaw


class ContactFluctuation(Stop):
    """A marginal sample before the first lift, eligible for stationary remeasurement."""


def parameters(color, zone, layer):
    names = {'r': 'red', 'g': 'green', 'b': 'blue',
             '빨강': 'red', '초록': 'green', '파랑': 'blue'}
    if not isinstance(color, str) or type(zone) is not int or type(layer) is not int:
        raise ValueError('색과 구역·층을 지정해 주세요.')
    color = color.strip().lower()
    color = names.get(color, color)
    if color not in ('red', 'green', 'blue') or zone not in (1, 2, 3) or layer not in (1, 2, 3):
        raise ValueError('색은 R·G·B, 구역과 층은 1~3 중에서 선택하세요.')
    return color, Slot(zone, layer)


def select_candidate(frame, geom, excluded=(), *, isolated_only=False, prefer_framed=False):
    """Rank visible instances separately from their eligibility for pickup."""
    rows = vis.warehouse_objects(frame, geom, instances=True)
    def eligible(b):
        provisional=(b.get('occluded') and b['y']>=105 and b['width']>=75 and b['height']>=64)
        if (b.get('unresolved') or (b['bottom']<219 and not provisional) or not 65<=b['width']<=166
                or not .68<=b['height']/b['width']<=1.76):
            return False
        if any(abs(b['cx']-old['cx'])<30. and abs(b['bottom']-old['bottom'])<26.
               for old in excluded):
            return False
        if isolated_only:
            return not b['clipped'] and not b.get('partitioned') and vis.top_face(frame,b) is not None
        return True

    choices=[b for b in rows if eligible(b)]
    if prefer_framed:
        # Prefer an ordinary, fully measured reach band. A partitioned
        # detection can still guide alignment, never jaw closure.
        choices.sort(key=lambda b:(not b['clipped'] and not b.get('partitioned') and
                                   245<=b['bottom']<=352,
                                   not b.get('occluded'),not b['clipped'],
                                   not b.get('partitioned'),b['bottom']),reverse=True)
    return (choices[0] if choices else None),len(rows)


def warehouse_alignment_entry(frame,geom,box,camera,tilt,*,tracking=False):
    """Check whether straight travel can bring an off-axis floor cube into reach."""
    if (geom is None or not geom[2] or not 612<=tilt<=626 or
            box['clipped'] or box.get('partitioned') or box.get('occluded') or box.get('unresolved') or
            not 175<=box['bottom']<219 or not 65<=box['width']<=125 or
            not .75<=box['height']/box['width']<=1.5 or
            not (6. if tracking else 18.)<=abs(box['cx']-331.)<=215):
        return None
    if box not in vis.warehouse_objects(frame,geom,instances=True):
        return None
    try:
        top=vis.top_face(frame,box)
        yaw=None if top is None else vis.top_yaw(top,camera,vis.warehouse_basis(tilt))
        edge=None if yaw is None else vis.warehouse_floor_front(frame,box,camera,tilt,yaw,wide_yaw=True)
        if edge is None or abs(yaw)>23. or abs(np.degrees(edge[1])-yaw)>5.:
            return None
        anchors=vis.warehouse_planar_points(geom[0],camera,tilt)
        axis=anchors[1]-anchors[0]
        length=np.linalg.norm(axis)
        if not 95.<=length<=195.:
            return None
        axis/=length
        if axis[0]<.95:
            return None
        pt=edge[0]
        along=(WAREHOUSE_PROBE_CENTER_X_MM-pt[0])/axis[0]
        if not (1. if tracking else 5.)<=abs(along)<=100. or np.sign(along)!=np.sign(331.-box['cx']):
            return None
        projected=np.r_[pt+along*axis,86.81]@vis.warehouse_basis(tilt).T
        k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
        uv=cv2.projectPoints(projected[None],np.zeros(3),np.zeros(3),k,d)[0].ravel()
        # This is only a prediction for the wheels. The arm still requires
        # a fresh centered observation and the actual calibrated reach test.
        return float(uv[1]) if 318.<=uv[0]<=344. and (213. if tracking else 219.)<=uv[1]<=344. else None
    except (ValueError,KeyError,TypeError,cv2.error):
        return None


def projected_tilt_box(box, camera, old, new):
    """Predict the same stationary cube after changing only camera pitch."""
    x,y,w,h=(box[k] for k in ('x','y','width','height'))
    uv=np.float64([[x,y],[x+w,y],[x,y+h],[x+w,y+h]])
    q=projected_tilt_pixels(uv,camera,old,new)
    lo,hi=q.min(axis=0),q.max(axis=0)
    return dict(cx=float((hi[0]+lo[0])*.5),y=float(lo[1]),bottom=float(hi[1]),width=float(hi[0]-lo[0]))


def load_target(profile, data, slot):
    spec = dict(data['cube_transfer_targets']['{}:{}'.format(*slot)])
    ref = data[spec['ref']] if 'ref' in spec else spec
    if 'ref' in spec and (not ref['approved'] or (ref['zone'], ref['layer']) != tuple(slot)):
        raise ValueError('요청한 구역의 적재 기준을 찾을 수 없습니다.')
    path = profile.parent / ref['image']
    picture = cv2.imread(str(path))
    if picture is None or picture.shape != (360, 640, 3):
        raise ValueError('적재 기준 사진을 읽을 수 없습니다.')
    spec['reference'] = picture
    # 2:2 records a verified pose plus the operator's 2 mm deeper adjustment.
    offset = float(ref.get('toward_rear_wall_mm', 0.))
    spec['depth_correction_mm'] = offset
    return spec


class Wall:
    """Register both sides of the taught board, excluding the cube stack."""
    def __init__(self, picture):
        self.picture = picture
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        self.banks = []
        for lo, hi in ((35, 214), (450, 609)):
            mask = np.zeros_like(gray)
            mask[28:269, lo:hi] = 255
            points = cv2.goodFeaturesToTrack(gray, 24, .018, 22, mask=mask)
            if points is None:
                raise ValueError('적재판의 양옆 기준점이 부족합니다.')
            self.banks.append([(int(x)-13, int(y)-12, 27, 25) for x, y in points[:, 0]])

    def read(self, frame):
        sides = [vis.register(self.picture, frame, bank, 45) for bank in self.banks]
        if any(v is None for v in sides) or np.max(np.abs(sides[0] - sides[1])) > 4.1:
            return None
        x, y = np.mean(sides, axis=0)
        return dict(cx=float(x), bottom=float(y))


def held_patch(frame, face, shift):
    """The middle of the carried cube's face, not a lower cube or the fingers."""
    dx, dy = shift['cx'], shift['bottom']
    x0, y0, x1, y1 = np.rint(np.asarray(face) + np.tile([dx, dy], 2)).astype(int)
    if not (2 < x0 < x1 < 638 and 2 < y0 < y1 < 359):
        return None
    cut = frame[y0:y1, x0:x1]
    h, s, v = cv2.split(cv2.cvtColor(cut, cv2.COLOR_BGR2HSV))
    color = ((h < 11) | (h >= 171)) & (s >= 100) & (v >= 55)
    if np.mean(color) < .64:
        return None
    # Stay off the seams so the result is independent of layer occupancy.
    return tuple(map(int, (x0+6, y0+8, x1-6, y1-8)))


def move_pose(bot, goal, radial, vertical, held, clearance=False):
    q = bot.q()
    if max(abs(a-b) for a, b in zip(q[1:3], goal)) <= 3:
        return
    try:
        bot.arm(goal, radial, vertical, held, empty_recovery=not held,
                seat_precision=not clearance)
    except Stop as e:
        actual = np.asarray(tip(bot.model, bot.q()[1:3]))
        target = np.asarray(tip(bot.model, goal))
        if e.code != 'ARM_STALLED' or np.max(np.abs(actual-target)) > 2.2:
            raise


class TransferRobot(Live):
    synchronized_descent = True
    recover_pick_target = True
    adaptive_warehouse_jaws = True
    warehouse_face_trigger_deg = 7.5
    warehouse_face_bottom_limit_px = 339
    warehouse_alignment_tolerance_px = 6.

    def __init__(self, profile, cancel, emit, evidence, *, color, slot):
        super().__init__(profile, cancel, emit, evidence)
        self.color, self.destination = color, slot
        self.target = load_target(profile, self.p, slot)
        self.wall = Wall(self.target['reference'])
        # Use the existing metric midface + far pickup paths for every destination.
        self.single_cube_recipe = {'mode': 'stack_third'}
        self.p['zones'][str(slot.zone)] = dict(pan=self.target['release'][0],
                                               guide_x=self.target['guide_x'])

    def fresh(self, timeout=2.6):
        f, a = super().fresh(timeout)
        return f, tracking_view(a, self.color)

    def pick_from_warehouse(self,dest,emit,selected=None):
        retryable={'JAW_CENTER_NOT_VERIFIED','JAW_CUBE_3D','JAW_3D_UNCERTAIN','JAW_3D_ALIGNMENT',
                   'JAW_3D_RANGE','JAW_3D_LIMIT','PICK_TARGET_LOST','WAREHOUSE_REALIGN_LIMIT',
                   'WAREHOUSE_NO_PICK_CANDIDATE','NO_REACHABLE_CUBE','NEAR_NOT_FRAMED','NEAR_GEOMETRY',
                   'OUT_OF_REACH','OUT_OF_REACH_NEAR','ALIGN_PICK','BASE_STALL','BASE_TRACKING',
                   'WAREHOUSE_BOUNDARY_UNKNOWN','FAR_CUBE_POSE','CUBE_FACE_UNALIGNED'}
        pending=None
        for attempt in range(1,5):
            try:
                if pending is not None:
                    self.retry_warehouse_view(attempt-1,pending.code)
                elif selected is None:
                    self.view('warehouse')
                target=selected if selected is not None else self.find('warehouse')
                emit('target_selected',source='warehouse',dest=dest)
                # Recompute both the face and the reach after the base/camera
                # move. The old camera reference does not describe this pose.
                plan=self.plan_pick('warehouse',target)
                emit('pick_start',source='warehouse',dest=dest,attempt=attempt)
                try:
                    return self.pick(plan)
                except NoLift as error:
                    emit('lift_failed',source='warehouse',dest=dest,attempt=attempt,reason=str(error))
                    self.leave_failed_pick(plan)
                    raise
            except Stop as error:
                if self.held is not None or not (error.code in retryable or isinstance(error,NoLift)):
                    raise
                if self.drive is not None:
                    self.drive.stop()
                if attempt==4:
                    emit('warehouse_pick_retry_exhausted',retries=3,last_code=error.code)
                    raise Stop('PICK_RETRY_EXHAUSTED','집기를 세 번 더 시도했지만 완료하지 못했습니다. '+str(error)) from error
                pending=error
                selected=None

    def retry_warehouse_view(self,retry,reason):
        q=self.guard(force=True)
        if not (self.region=='warehouse' and self.held is None and 925<=q[0]<=984 and
                608<=q[4]<=647 and 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                464<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK and (self.bus.read2(4,60)&1023)<=85):
            raise Stop('WAREHOUSE_RESAMPLE_POSE','집게가 열린 빈 팔 상태를 확인하지 못해 재시도를 멈췄습니다.')
        if not at_travel_height(*q[1:3]):
            self.validate_start_pose(q)
            self.to_high(startup=True)
        q=self.guard(force=True)
        self.axis(1,self.p['warehouse_pan'],False)
        tilt=self.p['warehouse_tilt']+(12,-10,16)[retry-1]
        self.warehouse_scan_reference=None
        self.axis(5,tilt,False)
        pose=self.guard(force=True)
        if (abs(pose[4]-tilt)>5 or abs(pose[0]-self.p['warehouse_pan'])>5 or
                not at_travel_height(*pose[1:3]) or abs(pose[3]-q[3])>3):
            raise Stop('WAREHOUSE_RESAMPLE_POSE','다시 촬영할 창고 자세를 확인하지 못했습니다.')
        self.emit('warehouse_pick_retry',retry=retry,reason=reason,tilt=pose[4])
        def stationary(frame):
            if max(abs(a-b) for a,b in zip(self.q(),pose))<=2:
                return self._warehouse_observation(frame)
        try:
            _,_,observed=self.stable(stationary,(3.,3.),timeout=2.2)
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            observed=None
        target=observed['target'] if observed else None
        if target is not None:
            actual=self.guard(force=True)
            if max(abs(a-b) for a,b in zip(actual,pose))>2 or (self.bus.read2(4,60)&1023)>85:
                raise Stop('WAREHOUSE_RESAMPLE_POSE','카메라 확인 뒤 빈 팔의 정지 자세가 바뀌었습니다.')
            error=331.-target['cx']
            sign=(1 if error>0 else -1) if abs(error)>6. else (-1,1,-1)[retry-1]
            self.pulse(sign,min(11.,abs(error)),False,precision=True)
            self.emit('warehouse_pick_retry_base',retry=retry,direction=sign,
                      target_px=[target['cx'],target['bottom']])
        else:
            self.emit('warehouse_pick_retry_stationary',retry=retry,reason='no_verified_target')
        self.view('warehouse')
        if target is not None:
            self.last_warehouse_align_sign=sign

    def check_hold(self):
        q=self.q()
        load=self.bus.read2(4,60)&1023
        goal=self.bus.read2(4,42)
        expected=self.held['tick'] if self.held is not None else None
        geometry=expected is not None and abs(q[3]-expected)<=3 and goal==392
        early=self.held is not None and self.held.get('source')=='warehouse' and not self.held.get('lift_proven')
        if geometry and not early and 93<=load<108:
            load=int(np.median([load,self.bus.read2(4,60)&1023,self.bus.read2(4,60)&1023]))
        if not geometry or not 108<=load<=218:
            self.emit('hold_changed_measurement',pose=q,tick=q[3],expected_tick=expected,goal=goal,load=load)
            if (early and not self.held.get('contact_rechecked') and goal==392 and
                    393<=q[3]<=412 and abs(q[3]-expected)<=6 and load<=218):
                raise ContactFluctuation('HOLD_CHANGED','접촉 직후 집게 폭 또는 압력을 다시 확인합니다.')
            raise Stop('HOLD_CHANGED','운반 중 집게 폭이나 압력이 변했습니다.')
        return q

    def contact_hold(self,before):
        try:
            return self.check_hold()
        except ContactFluctuation:
            return self.recheck_contact(before)

    def recheck_contact(self,before):
        # Called with the arm stationary. A failed arm() freezes its joints
        # before the exception reaches proof_lift().
        self.held['contact_rechecked']=True
        anchor=self.guard(force=True)
        expected=self.held['tick']
        samples=[]
        for attempt in range(1,6):
            self.cancel.wait(.06)
            f,frame=self.fresh()
            q=self.guard(force=True)
            goal=self.bus.read2(4,42)
            load=self.bus.read2(4,60)&1023
            boxes=[b for b in vis.red_boxes(frame) if abs(b['cx']-before['cx'])<=24
                   and before['bottom']-47<=b['bottom']<=before['bottom']+7
                   and .69<=b['width']/before['width']<=1.32]
            edge=vis.transport_cube_edge(frame,boxes[0]) if len(boxes)==1 else None
            self.emit('contact_recheck_sample',attempt=attempt,pose=q,tick=q[3],expected_tick=expected,
                      goal=goal,load=load,edge=edge)
            if (goal!=392 or load>218 or not 393<=q[3]<=412 or abs(q[3]-expected)>6 or
                    any(abs(q[j]-anchor[j])>limit for j,limit in ((0,1),(1,3),(2,3),(4,1)))):
                break
            if edge is None or abs(q[3]-expected)>3 or load<108:
                samples.clear()
                continue
            samples=(samples+[edge])[-3:]
            if len(samples)==3 and all(np.ptp([s[k] for s in samples])<=tol
                                       for k,tol in (('cx',3.),('bottom',3.),('tilt',4.))):
                self.emit('contact_recheck_verified',pose=q,load=load,image=self.capture('contact-recheck',f))
                return q
        raise Stop('HOLD_CHANGED','재측정에서 집게 압력과 같은 큐브의 안정된 자세를 함께 확인하지 못했습니다.')

    def recover_proof_move(self,contact,dest_z):
        for attempt in range(3):
            q=self.check_hold()
            x,z=tip(self.model,q[1:3])
            rise=dest_z-z
            if rise<=1.8 or (rise<=3.5 and z-contact[1]>=7.):
                return
            if rise>13.8 or abs(x-contact[0])>12.:
                raise Stop('LIFT_UNCERTAIN','짧은 확인 상승 범위를 벗어났습니다.')
            # After an under-travel, lift from the measured radius. Asking
            # for both lost extension and height again loads the shoulder.
            dest_x=max(x-2.2,contact[0]-4.8) if attempt==0 else x
            goal=solve(self.model,dest_x,dest_z,q[1:3])
            self.emit('proof_recovery_started',pose=q,target=goal,attempt=attempt+1)
            try:
                self.arm(goal,(max(123.,min(x,dest_x)-9.),min(190.,max(x,dest_x)+13.)),
                         (max(27.2,z-3.2),min(57.,dest_z+9.)),gripped=True,proof_raise=True)
                return
            except Stop as error:
                if error.code!='ARM_STALLED':
                    raise
                actual_x,actual_z=tip(self.model,self.check_hold()[1:3])
                if abs(actual_x-contact[0])>12.:
                    raise
                # Hand off to the independent three-frame cube lift check
                # when the measured short rise is already large enough.
                if dest_z-actual_z<=1.8 or (dest_z-actual_z<=3.5 and actual_z-contact[1]>=7.):
                    return
                if actual_z-z<1.:
                    raise
                if attempt==2:
                    raise

    def proof_lift(self,plan,up,before,baseline,radial,vertical):
        far=plan['source']=='warehouse' and plan.get('far')
        contact_pose=self.contact_hold(before) if far else None
        move=(plan,up,before,baseline,radial,vertical,contact_pose)
        try:
            return self.move_for_proof(*move)
        except ContactFluctuation:
            q=self.recheck_contact(before)
            x,z=tip(self.model,q[1:3])
            gx,gz=tip(self.model,up)
            if z-self.held['contact'][1]>=7. and abs(x-gx)<=4. and abs(z-gz)<=4.:
                # The pending short movement already took effect. The caller
                # still requires independent visual proof of the lift.
                return
            if gz<=z or abs(x-gx)>12.:
                raise Stop('LIFT_UNCERTAIN','현재 위치에서 짧은 상승을 이어갈 수 없습니다.')
            self.emit('proof_resume_after_contact',pose=q,target=up)
            return self.move_for_proof(*move)

    def move_for_proof(self,plan,up,before,baseline,radial,vertical,contact_pose):
        try:
            return super().proof_lift(plan,up,before,baseline,radial,vertical)
        except Stop as e:
            if e.code!='ARM_STALLED' or plan['source']!='warehouse':
                raise
            q=self.contact_hold(before)
            x,measured_z=tip(self.model,q[1:3])
            if contact_pose is not None:
                self.guard(force=True)
                contact_x,contact_z=tip(self.model,contact_pose[1:3])
                goal_x,goal_z=tip(self.model,up)
                if (measured_z-contact_z<4. or abs(x-contact_x)>6. or
                        abs(goal_z-measured_z)>6. or abs(goal_x-x)>4. or
                        max(abs(v-g) for v,g in zip(q[1:3],up))>12):
                    raise
                self.emit('warehouse_proof_recheck',pose=q,target=up,
                          remaining_height_mm=round(goal_z-measured_z,2))
                try:
                    return self.verify_proof_lift('warehouse',before,baseline,plan['target']['box'].get('near_tilt'),
                                                  fixed_view=(contact_pose[0],contact_pose[4]))
                except NoLift as check:
                    # The arm did rise with a loaded jaw; opening to retry
                    # requires separate evidence that the cube is on the floor.
                    raise Stop('LIFT_UNCERTAIN','집게에 하중이 있지만 영상에서 큐브의 상승을 확인하지 못했습니다.') from check
            if measured_z-self.held['contact'][1]>=4.:
                try:
                    return self.verify_proof_lift('warehouse',before,baseline,plan['target']['box'].get('near_tilt'))
                except Stop as check:
                    if check.code not in ('NO_VISUAL_LIFT','LIFT_UNCERTAIN'):
                        raise
            z=tip(self.model,up)[1]
            self.recover_proof_move(self.held['contact'],min(z+2.8,measured_z+13.,max(48.,z)))

    def zone2_floor_measurement(self,frame,shift):
        camera=self.cfg['camera']
        corners,_=project_floor(camera)
        corners=corners+[shift['cx'],shift['bottom']]
        return cube_pose(camera,corners,frame,self.target['guide_x'],minimum_bottom=228)

    def refine_zone2_floor(self,seat,board):
        goal=self.zone2_floor_measurement(self.target['reference'],dict(cx=0.,bottom=0.))
        if goal is None:
            raise Stop('SEAT_GEOMETRY','2번 1층의 저장된 바닥 기준을 복원하지 못했습니다.')
        x0,z0=tip(self.model,seat)
        for _ in range(7):
            def observe(a):
                shift=board(a)
                return None if shift is None else self.zone2_floor_measurement(a,shift)
            f,_,actual=self.stable(observe,(2.1,2.1),timeout=3.2)
            depth=actual['xy'][1]-goal['xy'][1]
            gap=actual['gap_mm']-goal['gap_mm']
            lateral=actual['xy'][0]-goal['xy'][0]
            self.emit('floor_seat_geometry',front_error_mm=round(depth,2),
                      height_error_mm=round(gap,2),lateral_mm=round(lateral,2))
            if abs(lateral)>3.6 or not -3.<=depth<=10. or not -2.8<=gap<=14.:
                raise Stop('SEAT_GEOMETRY','큐브가 2번 1층에 닿을 위치와 높이로 확인되지 않았습니다.')
            if abs(depth)<=3. and gap<=2.7:
                return self.check_hold()[1:3]
            q=self.check_hold()
            x,z=tip(self.model,q[1:3])
            nx=x+float(np.clip(depth,-2.2,2.8)) if abs(depth)>3. else x
            nz=z-min(2.8,max(0.,gap-1.3)) if gap>2.7 else z
            if not (x0-7.<=nx<=x0+9. and max(25.,z0-9.)<=nz<=z0+3.):
                raise Stop('SEAT_GEOMETRY','저장된 적재 경로에서 바닥이나 벽을 건드리지 않고 더 맞출 수 없습니다.')
            move_pose(self,solve(self.model,nx,nz,q[1:3]),
                      (x0-8.,x0+10.),(max(24.8,z0-10.),z0+9.),True)
        raise Stop('SEAT_GEOMETRY','2번 1층이 바닥에 가깝게 닿을 때까지 맞추지 못했습니다.')

    def raise_for_transport(self,hold):
        q=self.check_hold()
        x,z=tip(self.model,q[1:3])
        if (hold.get('lift_proven') and 136.<=x<=175. and 36.<=z<62.
                and 929<=q[0]<=984 and 611<=q[4]<=646):
            x1=min(160.,max(141.,x-1.))
            goal=solve(self.model,x1,67.,q[1:3])
            self.arm(goal,(max(124.,min(x,x1)-14.),min(185.,max(x,x1)+20.)),
                     (max(35.5,z-2.8),77.),gripped=True,warehouse_raise=True)
        q=self.check_hold()
        _,z=tip(self.model,q[1:3])
        if hold.get('lift_proven') and 929<=q[0]<=984 and 62.<=z<81.:
            try:
                self.axis(5,590,True)
            except RuntimeError as error:
                if str(error)!='Camera 5 stalled':
                    raise
                actual=self.check_hold()
                if abs(actual[4]-590)>7 or max(abs(a-b) for a,b in zip(actual[:4],q[:4]))>2:
                    raise
                # This is an intermediate cargo-visibility angle, not a
                # navigation target. The final marker angle is still checked.
                self.ensure_visible(high=False)
                self.emit('transport_intermediate_tilt_verified',requested=590,actual=actual[4])
        return super().raise_for_transport(hold)

    def startup_has_cargo(self, frame, q):
        # A fully open, unloaded jaw cannot be carrying a 30 mm cube. On the
        # left, an already stacked cube would otherwise look like high cargo.
        if 22 <= q[0] <= 78 and 465 <= q[3] <= 490 and (self.bus.read2(4,60)&1023) <= 85:
            return False
        if 925<=q[0]<=984 and 490<q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and (self.bus.read2(4,60)&1023)<=85:
            return False
        return super().startup_has_cargo(frame,q)

    def validate_start_pose(self, q):
        x, z = tip(self.model, q[1:3])
        if 925<=q[0]<=984 and z<27.:
            raise Stop('START_POSE','팔이 확인된 창고 바닥 보정 범위보다 아래에 있습니다.')
        try:
            super().validate_start_pose(q)
        except Stop as error:
            open_goal = self.bus.read2(4, 42)
            # After an interrupted empty approach the pan may still be at the
            # angle selected for the cube face, not the nominal warehouse pan.
            empty = (465 <= q[3] <= 490 and 464 <= open_goal <= 490
                     and (self.bus.read2(4,60) & 1023) <= 85)
            left_raised = (22 <= q[0] <= 78 and 595 <= q[4] <= 634
                           and 115 <= x <= 170 and 95 <= z <= 129)
            left_clearance = self.zone2_empty_departure(q, x, z)
            right_approach = (925 <= q[0] <= 984 and 612 <= q[4] <= 647
                              and 125 <= x <= 178 and 27. <= z <= 88
                              and 740 <= q[1] <= 943 and 444 <= q[2] <= 630
                              and (z>=33. or 133.<=x<=175.))
            # The empty far-hover path also runs with the downward camera
            # view. Its raised 61–85 mm section has a checked travel recovery.
            right_approach |= (959<=q[0]<=975 and 611<=q[4]<=646 and
                               178.<x<=197. and 51.<=z<=85. and
                               770<=q[1]<=890 and 500<=q[2]<=660)
            right_approach |= self.low_far_warehouse_pose(q,x,z)
            right_high=(925<=q[0]<=984 and 611<=q[4]<=646 and at_travel_height(*q[1:3]))
            wide_empty=(465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and 464<=open_goal<=vis.WAREHOUSE_MAX_OPEN_TICK
                        and max(q[3],open_goal)>490 and (self.bus.read2(4,60)&1023)<=85)
            if error.code in ('START_POSE','START_JAW') and wide_empty and (right_approach or right_high):
                return
            if error.code != 'START_POSE' or not (empty and (left_raised or left_clearance or right_approach)):
                raise

    def zone2_empty_departure(self, q, x, z):
        # Before a new warehouse request, clear the floor with a vertical
        # move of the empty fingers. Never pick or inspect a cube here.
        return (26<=q[0]<=39 and 612<=q[4]<=646 and 465<=q[3]<=490
                and 464<=self.bus.read2(4,42)<=490 and (self.bus.read2(4,60)&1023)<=85
                and 135.<=x<=163. and 25.<=z<=63.)

    @staticmethod
    def low_far_warehouse_pose(q,x,z):
        return (959<=q[0]<=975 and 611<=q[4]<=646 and 178.<x<=197. and 32.<=z<51.)

    def to_high(self, hold=None, startup=False):
        if startup and hold is None:
            q = self.q()
            x,z = tip(self.model,q[1:3])
            if (self.low_far_warehouse_pose(q,x,z)
                    and self.held is None and 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                    and (self.bus.read2(4,60)&1023)<=85):
                self.arm(solve(self.model,x-2.,57.,q[1:3]),
                         (x-9.,min(205.,x+10.)),(z-2.5,68.),empty_recovery=True)
                q=self.guard(force=True)
                x,z=tip(self.model,q[1:3])
            if self.zone2_empty_departure(q,x,z):
                x1=x-1.
                self.arm(solve(self.model,x1,67.,q[1:3]),
                         (max(125.,x-9.),min(174.,x+10.)),(max(24.8,z-2.8),78.),
                         empty_recovery=True)
            elif (959<=q[0]<=975 and 611<=q[4]<=646 and 178.<x<=197. and 51.<=z<=85.
                  and 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and (self.bus.read2(4,60)&1023)<=85):
                # Clear the cube by retracting and rising together. A vertical
                # lift at this extension leaves too little lead for the elbow.
                self.arm(solve(self.model,160.,88.,q[1:3]),(145.,min(205.,x+12.)),
                         (z-3.,100.),empty_recovery=True)
            elif (925 <= q[0] <= 984 and 612 <= q[4] <= 647 and 465 <= q[3] <= vis.WAREHOUSE_MAX_OPEN_TICK
                    and 125 <= x <= 178 and 27. <= z < 82.
                    and (z>=33. or 133.<=x<=175.)):
                self.emit('warehouse_open_recovery',pose=q)
                # Move up in the same direction first; rotation/driving is
                # still locked until the standard high pose is confirmed.
                x1=min(164.,max(139.,x))
                # Clear the upper transition with the same checked empty
                # recovery move. A separate 83-to-86 mm command can leave
                # the shoulder inside its deadband after the elbow moves.
                self.arm(solve(self.model,x1,88.,q[1:3]),
                         (min(123.,x-8.),min(196.,max(x,x1)+16.)),
                         (max(26.8,z-3.),99.),empty_recovery=True)
        result=super().to_high(hold,startup)
        if startup and hold is None and self.q()[3]>490:
            self.open_jaw()
        return result

    def axis(self,id,target,holding=False):
        q=self.q()
        try:
            return super().axis(id,target,holding)
        except RuntimeError as e:
            if (str(e)!='Camera 5 stalled' or id!=5 or holding or self.region!='warehouse'
                    or self.held is not None or not 611<=target<=646
                    or not at_travel_height(*q[1:3]) or not 925<=q[0]<=984 or not 465<=q[3]<=490):
                raise
            return self.settle_empty_warehouse_tilt(target,q)

    def settle_empty_warehouse_tilt(self,target,initial):
        # After the normal servo path stalls, rehold the real position and
        # allow one bounded lead within the known warehouse camera window.
        self.freeze((5,))
        q=self.guard(force=True)
        lo,hi=self.bounds[5]
        a=q[4]
        if (max(abs(q[j]-initial[j]) for j in range(4))>3 or
                not (max(lo,608)<=a<=min(hi,647)) or (self.bus.read2(4,60)&1023)>85):
            raise Stop('WAREHOUSE_CAMERA_STALLED','카메라 재정렬 전에 팔과 집게의 정지 자세를 확인하지 못했습니다.')
        if abs(a-target)<=4:
            return
        sign=1 if target>a else -1
        lead=int(np.clip(target+sign*9,max(lo,608),min(hi,647)))
        if not 0<sign*(lead-a)<=27:
            raise Stop('WAREHOUSE_CAMERA_STALLED','카메라 보정량이 확인한 이동 범위를 벗어났습니다.')
        self.cam.guard({1:q[0],5:lead})
        self.emit('warehouse_tilt_recover',actual=a,target=target,lead=lead)
        achieved=False
        try:
            self.write(5,lead)
            deadline=time.monotonic()+1.8
            while time.monotonic()<deadline:
                f=self.guard()
                if (max(abs(f[j]-q[j]) for j in range(4))>3 or
                        not max(lo,608,min(a,lead)-2)<=f[4]<=min(hi,647,max(a,lead)+2)):
                    raise Stop('WAREHOUSE_CAMERA_STALLED','카메라를 다시 맞추는 중 확인 범위를 벗어났습니다.')
                if abs(f[4]-target)<=4:
                    achieved=True
                    break
                self.cancel.wait(.035)
        finally:
            self.freeze((5,))
        self.cancel.wait(.15)
        actual=self.guard(force=True)[4]
        if not achieved or abs(actual-target)>5:
            raise Stop('WAREHOUSE_CAMERA_STALLED','카메라 기울기가 움직이지 않아 다시 집지 않았습니다.')
        self.emit('warehouse_tilt_recovered',requested=target,actual=actual)

    def can_frame_near(self,q):
        if super().can_frame_near(q):
            return True
        # A verified face-angle correction can leave a fully raised empty
        # arm at a warehouse pan other than the nominal warehouse direction.
        p=getattr(self,'verified_warehouse_face_pan',None)
        return (p is not None and self.region=='warehouse' and self.held is None
                and 929<=q[0]<=984 and abs(q[0]-p)<=3 and
                at_travel_height(*q[1:3]) and abs(q[4]-self.p['warehouse_tilt'])<=9
                and 465<=q[3]<=490 and (self.bus.read2(4,60)&1023)<=85)

    def warehouse_near_measure(self,frame,box,tilt,fit=None):
        view=frame
        if box.get('rim_supported'):
            view=foreground_rim_image(frame,{k:v for k,v in box.items() if k!='near_tilt'})
            if view is None or self.near_floor_edge(frame,box,tilt) is None:
                raise Stop('NEAR_GEOMETRY','앞 큐브의 모서리와 실제 밑면을 함께 확인하지 못했습니다.')
        try:
            return super().warehouse_near_measure(view,box,tilt)
        except Stop as error:
            if error.code!='NEAR_GEOMETRY' or not 631<=tilt<=646 or box['clipped']:
                raise
            camera=self.cfg['camera']
            try:
                data=fit if fit is not None else (landmarks(view,box,camera,tilt)
                                                  or contour_landmarks(view,box,camera,tilt))
                if data is None:
                    raise ValueError('No metric face')
                marks,observed=data
                edge=self.near_floor_edge(frame,box,tilt)
                if (edge is None or edge[4]>2.7 or observed['rms_px']>2.35 or
                        observed['tilt_deg']>7.5 or abs(observed['yaw_deg'])>9. or
                        abs(box['cx']-331.)>12.):
                    raise ValueError('No consistent independent floor edge')
                fb=np.mean(marks[2:4],axis=0)
                rays=vis.warehouse_planar_points([fb,edge[:2],[box['cx'],box['bottom']-.5]],camera,tilt)
                if np.linalg.norm(rays[0]-rays[1])>3.2 or abs(rays[2,1]-rays[0,1])>3.8:
                    raise ValueError('Measured face and floor do not agree')
                depth=float(np.mean(rays[:2,1]))
                (y0,x0),(y1,x1)=self.p['pickup_bands'][-2:]
                d0=vis.warehouse_point((331.,y0),camera)[1]
                d1=vis.warehouse_point((331.,y1),camera)[1]
                radius=float(x1+(x0-x1)*(d1-depth)/(d1-d0))
                if not self.p['warehouse_near_min_radial_mm']<=radius<=self.p['pick_radial_range_mm'][1]:
                    raise Stop('OUT_OF_REACH_NEAR','실측 밑변이 근거리 집기 범위 안에 있지 않습니다.')
                return radius,observed['yaw_deg'],float(np.linalg.norm(rays[0]-rays[1]))
            except ValueError:
                raise error

    def warehouse_tracking_boxes(self,frame):
        return [b for b in vis.warehouse_instances(frame) if not b.get('unresolved')]

    def frame_close_warehouse_target(self,f,a,box):
        if box.get('rim_supported') and not box.get('occluded'):
            # The overlap-aware metric scan works on the front cube, while
            # the standard third-party view must see an isolated silhouette.
            return f,a,box
        if (getattr(self,'verified_warehouse_face_pan',None) is not None and
                not box.get('partitioned') and not box['clipped'] and box['bottom']<=352):
            tilt=self.q()[4]
            if 631<=tilt<=646:
                return f,a,dict(box,near_tilt=tilt)
        return super().frame_close_warehouse_target(f,a,box)

    def frame_near(self,original):
        q0=self.guard(force=True)
        high_view=(631<=q0[4]<=646 and getattr(self,'verified_warehouse_face_pan',None) is not None
                   and abs(q0[0]-self.verified_warehouse_face_pan)<=3)
        if (self.region!='warehouse' or self.held is not None or
                not (self.can_frame_near(q0) or high_view and at_travel_height(*q0[1:3]))
                or not 465<=q0[3]<=490 or (self.bus.read2(4,60)&1023)>85):
            raise Stop('NEAR_VIEW_POSE','창고에서 빈 팔을 올린 자세로만 근거리 카메라를 조정합니다.')
        attempted=set()
        if self.drive is not None:
            self.drive.stop()
        for goal in ((None,643,646) if high_view else (639,643,646)):
            if goal is not None:
                self.axis(5,goal,False)
            q=self.guard(force=True)
            tilt=q[4]
            if any(abs(q[j]-q0[j])>3 for j in range(4)):
                raise Stop('JAW_CUBE_MOVED','카메라를 맞추는 동안 팔 또는 집게 위치가 달라졌습니다.')
            if not 631<=tilt<=646 or tilt in attempted:
                continue
            attempted.add(tilt)
            self.emit('warehouse_near_frame_retry',tilt_tick=tilt)

            def observe(frame):
                if abs(self.q()[4]-tilt)>2:
                    return None
                expected=projected_tilt_box(original,self.cfg['camera'],q0[4],tilt)
                hits=[b for b in self.warehouse_tracking_boxes(frame)
                      if not (b['clipped'] or b.get('partitioned') or b.get('occluded'))
                      and 205<=b['bottom']<=352
                      and abs(b['cx']-expected['cx'])<=13.
                      and abs(b['y']-expected['y'])<=15.
                      and .79<=b['width']/expected['width']<=1.24
                      and (-25. if original['clipped'] else -13.)
                          <=b['bottom']-expected['bottom']
                          <=(40. if original['clipped'] else 13.)]
                return hits[0] if len(hits)==1 else None
            try:
                f,a,b=self.stable(observe,(3.,3.),timeout=2.)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                continue
            self.emit('near_bottom_visible',tilt_tick=tilt,bottom_px=b['bottom'],
                      image=self.capture('near-floor-{}'.format(self.sequence),f))
            return f,a,dict(b,near_tilt=tilt)
        raise Stop('NEAR_NOT_FRAMED','카메라를 내려도 같은 큐브의 밑면이 다 보이지 않습니다.')

    def same_floor(self,a,target):
        box=target['box']
        if not box.get('rim_supported') or box.get('occluded'):
            return super().same_floor(a,target)
        ref=target.get('metric_view_reference')
        if ref is None or not ref.unchanged(a):
            return None
        edge=self.near_floor_edge(a,box,ref.tilt)
        return box if edge is not None and abs(edge[1]-box['bottom'])<=7. else None

    def same_warehouse_tracking_target(self,prior,box):
        if not (prior.get('occluded') or box.get('occluded')):
            return super().same_warehouse_tracking_target(prior,box)
        # An occluder can move the visible bottom without moving the cube.
        # Track the still-visible top and width instead of that artificial edge.
        return (abs(box['cx']-prior['cx'])<=56 and abs(box['y']-prior['y'])<=15
                and .74<=box['width']/prior['width']<=1.29)

    def _current_warehouse_geometry(self,frame,q,tilt):
        saved=getattr(self,'warehouse_scan_reference',None)
        if saved is not None and q is not None and max(abs(a-b) for a,b in zip(q,saved[0]))<=2:
            rear,left,right=vis.warehouse_tape_support(frame,saved[1])
            if rear>=.54 and max(left,right)>=.53:
                return saved[1]
        return vis.warehouse(frame,self.wref,camera=self.cfg['camera'],tilt=tilt)

    def _warehouse_observation(self,frame,excluded=(),allow_partial=False):
        q=self.q() if getattr(self,'bus',None) is not None else None
        tilt=q[4] if q is not None else self.p['warehouse_tilt']
        geom=self._current_warehouse_geometry(frame,q,tilt)
        if geom is None or (not geom[2] and not allow_partial):
            return None
        first,seen=select_candidate(frame,geom,excluded,prefer_framed=True)
        if first is None and seen and geom[2]:
            candidates=[]
            for box in vis.warehouse_objects(frame,geom,instances=True):
                if any(abs(box['cx']-old['cx'])<30. and abs(box['bottom']-old['bottom'])<26. for old in excluded):
                    continue
                if (208<=box['bottom']<219 and abs(box['cx']-331.)<=5. and
                        not any(box.get(k) for k in ('clipped','partitioned','occluded','unresolved'))):
                    try:
                        far_pick_reach(self.p,box,self.cfg['camera'],tilt)
                    except Stop:
                        pass
                    else:
                        return dict(cx=box['cx'],bottom=box['bottom'],target=box,seen=seen)
                expected=warehouse_alignment_entry(frame,geom,box,self.cfg['camera'],tilt)
                if expected is not None:
                    candidates.append(dict(box,alignment_only=True,expected_centered_bottom=expected))
            if candidates:
                first=max(candidates,key=lambda box:box['expected_centered_bottom'])
        return dict(cx=first['cx'] if first else 0.,bottom=first['bottom'] if first else 0.,
                    target=first,seen=seen)

    def warehouse_range_alignment_possible(self,frame,box):
        q=self.guard(force=True)
        if (self.held is not None or not at_travel_height(*q[1:3]) or not 945<=q[0]<=982
                or not 465<=q[3]<=481 or (self.bus.read2(4,60)&1023)>85):
            return False
        geom=self._current_warehouse_geometry(frame,q,q[4])
        return warehouse_alignment_entry(frame,geom,box,self.cfg['camera'],q[4],tracking=True) is not None

    def pulse(self,*args,**kwargs):
        # A floor registration is valid only while the chassis stays still.
        self.warehouse_scan_reference=None
        return super().pulse(*args,**kwargs)

    def _align_warehouse_candidate(self,first):
        if first.get('alignment_only'):
            self.emit('warehouse_range_alignment',target_px=[first['cx'],first['bottom']],
                      expected_centered_bottom=round(first['expected_centered_bottom'],1))
        f,a,box=self.align_pick(initial=first)
        try:
            return self._measure_aligned_warehouse_cube(f,a,box)
        except Stop as error:
            if not hasattr(error,'aligned_box'):
                error.aligned_box=box
            raise

    def _measure_aligned_warehouse_cube(self,f,a,box):
        if box.get('partitioned'):
            # A severed color mask is sufficient to follow a cube while the
            # arm is raised. Obtain a real top and floor edge before planning.
            try:
                measured,ref=self.read_pick_from_new_tilt(dict(box=box,frame=f,pic=a),overlap=True)
            except RaisedFaceCorrection as correction:
                f,a,box=self._turn_raised_front_rim(correction)
                measured,ref=self.read_pick_from_new_tilt(dict(box=box,frame=f,pic=a),
                                                        overlap=True,allow_turn=False)
            measured['metric_view_reference']=ref
            return measured
        f,a,box=self.align_taught_cube_face(f,a,box)
        if 'near_tilt' not in box:
            f,a,box=self._center_warehouse_contact_before_lowering(f,a,box)
        target=dict(box=box,frame=f,pic=a)
        if 'near_tilt' in box:
            try:
                target,ref=self.read_pick_from_new_tilt(target)
            except RaisedFaceCorrection as correction:
                f,a,box=self._turn_raised_front_rim(correction)
                if 'near_tilt' not in box:
                    q=self.q()
                    if not 631<=q[4]<=646 or box['clipped'] or box.get('partitioned'):
                        raise Stop('NEAR_NOT_FRAMED','회전 뒤 가까운 큐브의 밑면을 확인하지 못했습니다.')
                    box=dict(box,near_tilt=q[4])
                try:
                    target,ref=self.read_pick_from_new_tilt(dict(box=box,frame=f,pic=a),allow_turn=False)
                except Stop as error:
                    if not hasattr(error,'aligned_box'):
                        error.aligned_box=box
                    raise
            target['metric_view_reference']=ref
        return target

    def _center_warehouse_contact_before_lowering(self,f,a,box,reference=None):
        """Match the floor center to the measured closing axis before lowering."""
        q=self.guard(force=True)
        final_view=reference is not None
        if (self.held is not None or not at_travel_height(*q[1:3]) or not 925<=q[0]<=984
                or not (611 if final_view else 612)<=q[4]<=(646 if final_view else 626) or not 465<=q[3]<=481
                or box['clipped'] or box.get('partitioned') or
                not (208 if final_view else 245)<=box['bottom']<=(344 if final_view else 321)):
            return f,a,box
        c=self.cfg['camera']
        tilt=q[4]
        def center(pic,b):
            if b['clipped'] or b.get('partitioned') or b.get('occluded'):
                return None
            g=self._current_warehouse_geometry(pic,self.q(),tilt)
            if g is None or not g[2]:
                return None
            if final_view:
                inside=[v for v in vis.warehouse_objects(pic,g,instances=True)
                        if abs(v['cx']-b['cx'])<=5 and abs(v['bottom']-b['bottom'])<=5]
                if len(inside)!=1 or abs(reference.tilt-tilt)>2:
                    return None
                edge=reference._floor_edge(pic,b,float(np.degrees(reference.floor_edge[1])))
                if edge is None:
                    return None
            else:
                yaw=vis.warehouse_yaw(pic,b,c,tilt)
                if yaw is None or abs(yaw)>10.:
                    return None
                try:
                    edge=vis.warehouse_floor_front(pic,b,c,tilt,yaw,wide_yaw=True)
                except ValueError:
                    return None
                if edge is None or abs(np.degrees(edge[1])-yaw)>4.:
                    return None
            return edge[0]+15.*np.array([np.sin(edge[1]),-np.cos(edge[1])])
        point=center(a,box)
        if point is None:
            return f,a,box
        still=0
        last_sign=getattr(self,'last_warehouse_align_sign',None)
        recent_rate=None
        for attempt in range(5 if final_view else 6):
            error=float(WAREHOUSE_PROBE_CENTER_X_MM-point[0])
            if abs(error)<=(.85 if final_view else 1.1):
                return f,a,box
            if abs(error)>6.8 or abs(box['cx']-331.)>17.:
                break
            sign=1 if error>0. else -1
            prev=box
            reversing=last_sign is not None and sign!=last_sign
            duration=.05+.006*abs(error)
            if recent_rate is not None:
                duration=min(duration,.83*abs(error)/recent_rate)
            if reversing:
                duration=min(duration,.061)
                still=0
            else:
                duration+=.014*min(still,2)
            duration=float(np.clip(duration,.05,.095))
            # The short command may be entirely consumed by track take-up.
            # Increase it only after a measured no-motion step in the same direction.
            takeup=min(still,2) if final_view and abs(error)>1.65 and not reversing and recent_rate is None else 0
            if takeup:
                duration=(.135,.17)[takeup-1]
            self.emit('warehouse_contact_centering',error_mm=round(error,2),attempt=attempt+1,
                      direction=sign,reverse=reversing,pulse_ms=round(1000.*duration),final_view=final_view,
                      stationary_samples=takeup)
            if takeup:
                self.pulse(sign,min(11.,3.6*abs(error)),False,precision=True,stationary_samples=takeup)
            else:
                self.pulse(sign,min(11.,3.6*abs(error)),False,precision=True,trim_duration=duration)
            def observe(pic):
                actual=self.q()
                if abs(actual[0]-q[0])>3 or abs(actual[4]-tilt)>2:
                    return None
                matches=[b for b in self.warehouse_tracking_boxes(pic)
                         if -3.<=sign*(b['cx']-prev['cx'])<=19. and abs(b['bottom']-prev['bottom'])<=9.
                         and .88<=b['width']/prev['width']<=1.13]
                if len(matches)!=1:
                    return None
                found=matches[0]
                p=center(pic,found)
                if p is not None:
                    return dict(cx=found['cx'],bottom=found['bottom'],box=found,point=p)
            try:
                f,a,obs=self.stable(observe,(3.,3.),timeout=2.5)
            except Stop as error:
                if error.code=='VISION_UNSTABLE':
                    raise PickTargetLost(prev,sign) from error
                raise
            shift=float(obs['point'][0]-point[0])
            still=still+1 if abs(shift)<.55 else 0
            if abs(shift)>=.55:
                recent_rate=abs(shift)/duration
            self.emit('warehouse_contact_center_measured',moved_mm=round(shift,2),
                      error_mm=round(float(WAREHOUSE_PROBE_CENTER_X_MM-obs['point'][0]),2))
            last_sign=sign
            box,point=obs['box'],obs['point']
        if abs(WAREHOUSE_PROBE_CENTER_X_MM-point[0])>1.65:
            raise Stop('JAW_CENTER_NOT_VERIFIED','팔을 내리기 전에 큐브 중심을 집게 중심축에 맞추지 못했습니다.')
        return f,a,box

    def _turn_raised_front_rim(self,measurement):
        q=self.guard(force=True)
        if (self.region!='warehouse' or self.held is not None or
                not 957<=q[0]<=977 or not at_travel_height(*q[1:3]) or not 465<=q[3]<=490
                or not 631<=q[4]<=646 or abs(q[4]-measurement.tilt)>2
                or (self.bus.read2(4,60)&1023)>85):
            raise Stop('CUBE_FACE_UNALIGNED','빈 팔을 올린 창고 자세에서만 방향을 보정할 수 있습니다.')
        pan=int(np.clip(q[0]+round(measurement.yaw*3.2),933,984))
        self.emit('warehouse_front_rim_turn',yaw_deg=round(measurement.yaw,1),target_pan=pan,
                  isolated=not measurement.box.get('partitioned',False))
        self.axis(1,pan,False)
        actual=self.guard(force=True)
        if abs(actual[0]-pan)>5 or abs(actual[4]-q[4])>2:
            raise Stop('CUBE_FACE_UNALIGNED','확인된 방향으로 카메라와 팔이 함께 움직이지 않았습니다.')
        self.verified_warehouse_face_pan=actual[0]
        sign=1 if pan<q[0] else -1
        old=measurement.box
        def same(a):
            rows=[b for b in self.warehouse_tracking_boxes(a) if not b.get('occluded')
                  and 5.<=sign*(b['cx']-old['cx'])<=125.
                  and abs(b['y']-old['y'])<=28. and .75<=b['width']/old['width']<=1.28]
            return rows[0] if len(rows)==1 else None
        try:
            _,_,first=self.stable(same,(3.,3.),timeout=3.8)
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            # Directions have changed, so the old pixels cannot identify a
            # substitute. The caller can resurvey from a stationary pose.
            raise PickTargetLost(old,None) from error
        return self.align_pick(initial=first)

    def find(self, source, same=None, count=1):
        if same is not None or source!='warehouse':
            matched=super().find(source,same,count)
            if same is not None and 'metric_range_box' in same:
                matched.update(metric_range_box=same['metric_range_box'],
                               metric_range_tilt=same['metric_range_tilt'])
            return matched
        try:
            _,_,observed=self.stable(self._warehouse_observation,timeout=5.)
        except Stop as error:
            if error.code=='VISION_UNSTABLE':
                raise Stop('WAREHOUSE_BOUNDARY_UNKNOWN','창고 테두리를 확인하지 못해 색상 판정을 중단했습니다.') from error
            raise
        first=observed['target']
        if first is None:
            if observed['seen']:
                raise Stop('NO_REACHABLE_CUBE','색은 보이지만 차체를 정렬한 뒤에도 집을 수 있는 후보를 확인하지 못했습니다.')
            raise Stop('COLOR_NOT_FOUND','확인된 창고 안에서 선택한 색의 큐브를 찾지 못했습니다.')
        self.emit('color_found',color=self.color,target_px=[first['cx'],first['bottom']],
                  instances=observed['seen'])
        for attempt in (1,2):
            try:
                return self._align_warehouse_candidate(first)
            except Stop as error:
                if isinstance(error,PickTargetLost):
                    pivot,direction=error.box,error.direction
                    skip=None  # A tracking failure does not disqualify the cube.
                elif error.code in ('JAW_CUBE_3D','NEAR_GEOMETRY','OUT_OF_REACH','OUT_OF_REACH_NEAR','NEAR_NOT_FRAMED'):
                    pivot,direction=getattr(error,'aligned_box',first),None
                    skip=pivot
                else:
                    raise
                if attempt==2:
                    if self.drive is not None:
                        self.drive.stop()
                    raise Stop('WAREHOUSE_REALIGN_LIMIT','다시 탐색했지만 집을 큐브의 위치를 확인하지 못했습니다.') from error
                try:
                    first=self.search_warehouse_again(pivot,direction,error.code,skip=skip)
                except Stop as search:
                    if search.code=='WAREHOUSE_NO_PICK_CANDIDATE' and skip is not None:
                        raise error from search
                    raise

    def search_warehouse_again(self,lost,direction,reason,skip=None):
        # No searching by driving. Only a stable new identification may
        # authorize the next bounded alignment pulse, including the old cube.
        if self.drive is not None:
            self.drive.stop()
        q0=self.guard(force=True)
        if not (at_travel_height(*q0[1:3]) and 925<=q0[0]<=984 and 608<=q0[4]<=647
                and self.held is None and 465<=q0[3]<=490
                and (self.bus.read2(4,60)&1023)<=85):
            raise Stop('WAREHOUSE_RESAMPLE_POSE','열린 집게와 정지 자세를 확인하지 못해 다시 탐색하지 않았습니다.')
        self.emit('warehouse_target_lost',reason=reason,previous=[lost['cx'],lost['bottom']],
                  direction=direction,wheel_stopped=True)
        self.cancel.wait(.22)
        self.guard(force=True)
        if q0[4]>629:
            self.axis(5,self.p['warehouse_tilt'],False)
            if skip is not None and all(k in skip for k in ('x','y','width','height')):
                prior_tilt=skip.get('near_tilt',skip.get('observation_tilt',self.p['warehouse_tilt']))
                skip=projected_tilt_box(skip,self.cfg['camera'],prior_tilt,self.q()[4])
        excluded=(skip,) if skip is not None else ()
        near_loss=(skip is None and reason=='PICK_TARGET_LOST' and
                   (lost.get('bottom',0)>=300 or q0[4]>=631))
        try:
            _,_,observed=self.stable(lambda a:self._warehouse_observation(a,excluded,allow_partial=True),
                                     (4.,4.),timeout=4.)
        except Stop as error:
            if not near_loss or error.code!='VISION_UNSTABLE':
                raise
            observed=dict(target=None,seen=0)
        if observed['target'] is None and near_loss:
            observed=self._rescan_close_warehouse()
        chosen=observed['target']
        if chosen is None:
            raise Stop('WAREHOUSE_NO_PICK_CANDIDATE','정지 후 다시 탐색했지만 집기 후보를 확인하지 못했습니다.')
        self.emit('warehouse_reselected',reason=reason,color=self.color,instances=observed['seen'],
                  target_px=[chosen['cx'],chosen['bottom']],partitioned=bool(chosen.get('partitioned')))
        return chosen

    def _rescan_close_warehouse(self):
        """Find a fresh warehouse candidate after loss at the face-alignment angle."""
        self.warehouse_scan_reference=None
        self.verified_warehouse_face_pan=None
        self.axis(1,self.p['warehouse_pan'],False)
        overview=self.p['warehouse_tilt']

        def visible(frame):
            obs=self._warehouse_observation(frame)
            return obs if obs is not None and obs['target'] is not None else None

        for goal in (overview,*self.p['warehouse_near_tilts']):
            self.axis(5,goal,False)
            pose=self.guard(force=True)
            self.emit('warehouse_stationary_rescan',pan=pose[0],tilt=pose[4])
            try:
                _,_,obs=self.stable(visible,(3.,3.),timeout=2.4)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                continue
            if goal==overview:
                return obs
            # The normal pickup planner consumes overview pixels. Match
            # the measured cube again after undoing only the camera pitch.
            b=obs['target']
            self.axis(5,overview,False)
            actual=self.guard(force=True)
            if abs(actual[0]-pose[0])>2 or abs(actual[4]-overview)>5:
                raise Stop('WAREHOUSE_CAMERA_STALLED','창고 기준 시점 복귀를 확인하지 못했습니다.')
            expected=projected_tilt_box(b,self.cfg['camera'],pose[4],actual[4])
            def same(frame):
                matches=[v for v in self.warehouse_tracking_boxes(frame)
                         if not v.get('occluded') and abs(v['cx']-expected['cx'])<=12.
                         and abs(v['y']-expected['y'])<=14.
                         and .82<=v['width']/expected['width']<=1.20
                         and abs(v['bottom']-min(360.,expected['bottom']))<=15.]
                return matches[0] if len(matches)==1 else None
            try:
                _,_,box=self.stable(same,(3.,3.),timeout=2.4)
                return dict(target=box,seen=obs['seen'])
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
        self.axis(5,overview,False)
        return dict(target=None,seen=0)

    def plan_pick(self, source, target, retry=False):
        try:
            return self._plan_candidate(source,target,retry)
        except Stop as error:
            if (source!='warehouse' or retry or error.code not in
                    ('OUT_OF_REACH','OUT_OF_REACH_NEAR','FAR_CUBE_POSE','CUBE_FACE_UNALIGNED','JAW_CUBE_3D')):
                raise
            box=getattr(error,'aligned_box',target['box'])
            try:
                other=self.search_warehouse_again(box,None,error.code,skip=box)
            except Stop as search:
                if search.code=='WAREHOUSE_NO_PICK_CANDIDATE':
                    raise error from search
                raise
            new_target=self._align_warehouse_candidate(other)
            plan=self._plan_candidate(source,new_target)
            target.clear()
            target.update(new_target)
            plan['target']=target
            return plan

    def _plan_candidate(self, source, target, retry=False):
        if (source=='warehouse' and self.p.get('warehouse_use_metric_midface') and
                target.get('metric_view_reference') is None and 'near_tilt' not in target['box']):
            q=self.q()
            if 925<=q[0]<=984 and at_travel_height(*q[1:3]) and 465<=q[3]<=490 and self.held is None:
                shot=target.get('pic')
                if shot is not None:
                    box=target['box']
                    camera=self.cfg['camera']
                    def proof(a,b):
                        measured=isolated_face_landmarks(a,b,camera,q[4])
                        if measured is not None and abs(measured[1]['yaw_deg'])>9.:
                            try:
                                return FloorReference(a,b,*measured,q[4],camera=camera)
                            except ValueError:
                                return None
                    ref=proof(shot,box)
                    visual_yaw=vis.warehouse_yaw(shot,box,camera,q[4])
                    if (ref is None and visual_yaw is not None and 12.<=abs(visual_yaw)<=21.
                            and 245<=box['bottom']<=315 and not (box['clipped'] or box.get('partitioned'))):
                        # Allow a briefly noisy corner to resolve in another
                        # stationary frame without rejecting the only cube.
                        def observe(a):
                            if max(abs(t-s) for t,s in zip(self.q(),q))>2:
                                return None
                            rows=[b for b in self.warehouse_tracking_boxes(a)
                                  if abs(b['cx']-box['cx'])<=4. and abs(b['bottom']-box['bottom'])<=4.
                                  and abs(b['width']-box['width'])<=5]
                            if len(rows)!=1:
                                return None
                            current=proof(a,rows[0])
                            return dict(cx=rows[0]['cx'],bottom=rows[0]['bottom'],ref=current) if current else None
                        try:
                            _,reframed,found=self.stable(observe,(2.5,2.5),timeout=1.8)
                        except Stop as error:
                            if error.code!='VISION_UNSTABLE':
                                raise
                        else:
                            ref=found['ref']
                            target.update(pic=reframed,box=ref.box)
                    if ref is not None:
                        target['metric_view_reference']=ref
        b=target['box']
        if (source=='warehouse' and self.p.get('warehouse_use_metric_midface') and
                'metric_range_box' not in target and 'near_tilt' not in b and
                208<=b['bottom']<245 and target.get('metric_view_reference') is None):
            q=self.guard(force=True)
            camera=self.cfg['camera']
            def floor_pose(pic):
                if max(abs(v-w) for v,w in zip(self.q(),q))>2:
                    return None
                rows=[v for v in self.warehouse_tracking_boxes(pic) if not v.get('partitioned')
                      and not v['clipped'] and abs(v['cx']-b['cx'])<=3. and abs(v['bottom']-b['bottom'])<=3.]
                if len(rows)!=1:
                    return None
                box=rows[0]
                fit=contour_landmarks(pic,box,camera,q[4])
                if not fit or abs(fit[1]['yaw_deg'])>15.:
                    return None
                try:
                    ref=FloorReference(pic,box,*fit,q[4],camera=camera)
                except ValueError:
                    return None
                if ref.floor_edge is None or abs(np.degrees(ref.floor_edge[1])-fit[1]['yaw_deg'])>4.:
                    return None
                return dict(cx=box['cx'],bottom=box['bottom'],box=box,ref=ref)
            try:
                f,pic,sample=self.stable(floor_pose,(2.5,2.5),timeout=3.3)
            except Stop as err:
                if err.code!='VISION_UNSTABLE':
                    raise
            else:
                target.update(pic=pic,frame=f,box=sample['box'],metric_view_reference=sample['ref'])
        plan=super().plan_pick(source,target,retry)
        if source!='warehouse' or not self.p.get('warehouse_use_metric_midface'):
            return plan
        ready=target.get('metric_view_reference')
        if ready is not None and abs(self.q()[4]-ready.tilt)<=2:
            plan['metric_midface_reference']=ready
            if ready.fit.get('isolated_faces'):
                self.emit('warehouse_isolated_faces_verified',tilt_tick=ready.tilt,
                          yaw_deg=round(ready.fit['yaw_deg'],1),reprojection_px=round(ready.fit['rms_px'],2))
            return plan
        try:
            ref=self.metric_grip_reference(target)
            plan['metric_midface_reference']=ref
            target['metric_view_reference']=ref
            self.emit('warehouse_metric_reference',tilt_tick=ref.tilt,fit=ref.fit,box=ref.box)
            return plan
        except Stop as e:
            if e.code!='JAW_CUBE_3D':
                raise
        if plan.get('far'):
            q=self.q()
            box=target['box']
            fit=contour_landmarks(target['pic'],box,self.cfg['camera'],q[4])
            if fit is not None and abs(fit[1]['yaw_deg']-plan['midface_yaw'])<=4.:
                try:
                    ref=FloorReference(target['pic'],box,*fit,q[4],camera=self.cfg['camera'])
                except ValueError:
                    pass
                else:
                    if ref.floor_edge is not None:
                        target['metric_view_reference']=ref
                        plan['metric_midface_reference']=ref
                        self.emit('warehouse_far_contour_verified',tilt_tick=q[4],rms_px=fit[1]['rms_px'])
                        return plan
        if not plan.get('far') and 'near_tilt' not in target['box'] and target.get('pic') is not None:
            current=self.q()[4]
            ref=anchored_floor_reference(target['pic'],target['box'],self.cfg['camera'],current)
            if ref is not None:
                target['metric_view_reference']=ref
                plan['metric_midface_reference']=ref
                self.emit('warehouse_floor_only_reference',tilt_tick=current,yaw_deg=round(ref.fit['yaw_deg'],1))
                return plan
        origin=target['box']
        revised,ref=self.read_pick_from_new_tilt(target)
        # Preserve the pre-scan floor-distance measurement for nominal and
        # far pickups. The new pixel row is from a different camera angle.
        # For a calibrated near pickup, recheck range at its new live angle.
        if 'near_tilt' in origin:
            plan=super().plan_pick(source,revised,retry)
        else:
            revised.update(metric_range_box=target.get('metric_range_box',origin),
                           metric_range_tilt=target.get('metric_range_tilt',revised['scan_origin_tilt']))
        target.update(revised)
        plan.update(target=target,metric_midface_reference=ref)
        return plan

    def pick(self,plan):
        try:
            self._position_warehouse_for_grip(plan)
        except PickTargetLost as lost:
            first=self.search_warehouse_again(lost.box,lost.direction,lost.code)
            target=self._align_warehouse_candidate(first)
            fresh_plan=self.plan_pick('warehouse',target)
            self._position_warehouse_for_grip(fresh_plan)
            plan.clear()
            plan.update(fresh_plan)
        if plan.get('source')=='warehouse' and self.p.get('warehouse_use_metric_midface'):
            plan['warehouse_wide_approach']=True
        try:
            return super().pick(plan)
        except JawLateralTrim as error:
            ref=plan.get('metric_midface_reference')
            if (self.held is not None or plan['source']!='warehouse' or plan.get('far')
                    or 'near_tilt' in plan['target']['box'] or getattr(ref,'floor_edge',None) is None):
                raise
            return self._realign_open_pick(plan,ref,error.mm)

    def _position_warehouse_for_grip(self,plan):
        """Trim the base against the grip center in the final, measured view."""
        target=plan.get('target',{})
        ref=plan.get('metric_midface_reference')
        if (plan.get('source')!='warehouse' or target.get('metric_view_reference') is None or
                getattr(ref,'floor_edge',None) is None or self.held is not None):
            return
        q=self.guard(force=True)
        if not (at_travel_height(*q[1:3]) and abs(q[4]-ref.tilt)<=2 and 465<=q[3]<=481 and
                (self.bus.read2(4,60)&1023)<=85):
            return
        f,initial=self.fresh()
        match=ref.floor_match(initial)
        if match is None:
            return
        old=match[0]
        f,a,b=self._center_warehouse_contact_before_lowering(f,initial,old,reference=ref)
        if a is initial:
            return
        edge=ref._floor_edge(a,b,float(np.degrees(ref.floor_edge[1])))
        if edge is None:
            raise PickTargetLost(b,None)
        box=dict(b)
        if 'near_tilt' in target['box']:
            box['near_tilt']=q[4]
        renewed=ref.with_floor_match(box,edge)
        updated=dict(target,box=box,frame=f,pic=a,metric_view_reference=renewed)
        if 'metric_range_box' in target:
            # Keep prior pitch calibration, but update range by the change
            # actually observed during wheel alignment in the final view.
            base=target['metric_range_box']
            previous_tilt=target.get('metric_range_tilt',q[4])
            old_pixel,new_pixel=projected_tilt_pixels(np.float64([[old['cx'],old['bottom']],
                                      [box['cx'],box['bottom']]]),self.cfg['camera'],q[4],previous_tilt)
            updated['metric_range_box']=dict(base,cx=base['cx']+new_pixel[0]-old_pixel[0],
                                              bottom=base['bottom']+new_pixel[1]-old_pixel[1])
        revised=super().plan_pick('warehouse',updated)
        revised['metric_midface_reference']=renewed
        self.emit('warehouse_final_pose_replanned',target_px=[b['cx'],b['bottom']],
                  prior_radial_mm=round(plan['x'],2),radial_mm=round(revised['x'],2))
        plan.update(revised)

    def _realign_open_pick(self,plan,ref,error):
        # The narrowed probe did not close on the cube. Reopen, verify it is
        # still on the same floor, and only move the base with the arm raised.
        q=self.guard(force=True)
        if not (465<=q[3]<=481 and (self.bus.read2(4,60)&1023)<=85):
            raise Stop('JAW_CENTER_NOT_VERIFIED','빈 집게가 열린 상태를 확인하지 못했습니다.')
        def on_original_floor(a):
            found=ref.floor_match(a)
            if found is not None:
                box,edge=found
                return dict(box=box,edge=edge,cx=box['cx'],bottom=box['bottom'])
        _,_,baseline=self.stable(on_original_floor,(2.5,2.5),timeout=3.1)
        self.to_high(startup=True)
        f,a,current=self.stable(on_original_floor,(2.5,2.5),timeout=3.1)
        stalled=0
        for it in range(4):
            if abs(error)<=1.15:
                break
            if abs(error)>3.6:
                raise Stop('JAW_CENTER_NOT_VERIFIED','한 번의 안전한 차체 보정으로 중앙을 맞출 수 없습니다.')
            sign=1 if error>0 else -1
            before=current
            self.emit('warehouse_probe_lateral_realign',attempt=it+1,error_mm=round(error,2))
            self.pulse(sign,min(11.,3.6*abs(error)),False,precision=True)
            def adjusted(pic):
                pose=self.q()
                if abs(pose[0]-q[0])>3 or abs(pose[4]-ref.tilt)>2:
                    return None
                options=[b for b in self.warehouse_tracking_boxes(pic)
                         if not (b['clipped'] or b.get('partitioned') or b.get('occluded'))
                         and -3.<=sign*(b['cx']-before['cx'])<=16.
                         and abs(b['bottom']-before['bottom'])<=6.
                         and .90<=b['width']/before['box']['width']<=1.11]
                if len(options)!=1:
                    return None
                b=options[0]
                edge=ref._floor_edge(pic,b,np.degrees(baseline['edge'][1]))
                if (edge is None or abs(edge[0][1]-before['edge'][0][1])>2.4 or
                        abs(np.degrees(edge[1]-baseline['edge'][1]))>4.):
                    return None
                return dict(box=b,edge=edge,cx=b['cx'],bottom=b['bottom'])
            f,a,current=self.stable(adjusted,(2.5,2.5),timeout=3.)
            delta=current['edge'][0]-before['edge'][0]
            # Convert the floor edge movement into the cube's lateral axis.
            yaw=current['edge'][1]
            moved=float(delta[0]*np.cos(yaw)+delta[1]*np.sin(yaw))
            stalled=stalled+1 if sign*moved<.20 else 0
            error-=moved
            if stalled>=2:
                break
        if abs(error)>1.6:
            raise Stop('JAW_CENTER_NOT_VERIFIED','차체를 다시 맞췄지만 양쪽 면 중앙은 확인되지 않았습니다.')
        target=plan['target']
        target.clear()
        target.update(box=current['box'],frame=f,pic=a)
        revised=self.plan_pick('warehouse',target)
        plan.clear()
        plan.update(revised)
        plan['warehouse_wide_approach']=bool(self.p.get('warehouse_use_metric_midface'))
        return super().pick(plan)

    def read_pick_from_new_tilt(self, target, overlap=False, allow_turn=True):
        if self.drive is not None:
            self.drive.stop()
        q0=self.guard(force=True)
        if not (at_travel_height(*q0[1:3]) and 925<=q0[0]<=984 and 608<=q0[4]<=647
                and self.held is None and 465<=q0[3]<=490
                and (self.bus.read2(4,60)&1023)<=85):
            raise Stop('JAW_CUBE_3D','팔과 바퀴를 멈춘 집기 준비 자세에서만 카메라를 다시 맞출 수 있습니다.')
        old=target['box']
        near=overlap or 'near_tilt' in old
        camera=self.cfg['camera']
        attempted=set()
        # Folded arm and stationary chassis; vary only vertical camera pitch.
        goals=((None,639,646,632) if near and 631<=q0[4]<=646 else
               (639,646,632) if near else (639,631,646,611))
        for goal in goals:
            if goal is not None:
                if abs(self.q()[4]-goal)<=4:
                    continue
                self.axis(5,goal,False)
            q=self.guard(force=True)
            tilt=q[4]
            if (max(abs(q[j]-q0[j]) for j in (0,1,2,3))>3 or
                    not (631 if near else 611)<=tilt<=646):
                if max(abs(q[j]-q0[j]) for j in (0,1,2,3))>3:
                    raise Stop('JAW_CUBE_MOVED','카메라 각도를 바꾸는 동안 팔 또는 집게 위치가 달라졌습니다.')
                continue
            if any(abs(tilt-v)<=2 for v in attempted):
                continue
            attempted.add(tilt)
            projected=projected_tilt_box(old,camera,q0[4],tilt)
            self.emit('warehouse_pick_view_retry', tilt_tick=tilt, target_px=[old['cx'],old['bottom']])

            def observe(frame):
                actual=self.q()
                if max(abs(actual[j]-q[j]) for j in (0,1,2,3,4))>2:
                    return None
                rows=[b for b in self.warehouse_tracking_boxes(frame) if 315<=b['cx']<=347
                      and not b['clipped'] and
                      (not b.get('partitioned') or overlap and old.get('rim_supported')
                       and not old.get('occluded') and b.get('rim_supported') and not b.get('occluded'))
                      and (min(205.,projected['bottom']-10.) if not near and old['bottom']<245 else 205.)<=b['bottom']<=352
                      and abs(b['cx']-projected['cx'])<=9.
                      and abs(b['y']-projected['y'])<=14.
                      and -13.<=b['bottom']-projected['bottom']<=(39. if old.get('occluded') or old['clipped'] else 13.)
                      and .81<=b['width']/projected['width']<=1.19]
                if len(rows)!=1:
                    return None
                box=rows[0]
                view=foreground_rim_image(frame,box) if box.get('rim_supported') else frame
                if view is None:
                    return None
                fit=landmarks(view,box,camera,actual[4])
                if fit is None:
                    fit=contour_landmarks(view,box,camera,actual[4])
                if not near and (fit is None or abs(fit[1]['yaw_deg'])>9.):
                    fit=isolated_face_landmarks(frame,box,camera,actual[4]) or fit
                if (allow_turn and near and 957<=actual[0]<=977 and
                        (fit is None or abs(fit[1]['yaw_deg'])>8.)):
                    yaw=foreground_floor_yaw(frame,view,box,camera,actual[4])
                    if yaw is not None:
                        return dict(cx=box['cx'],bottom=box['bottom'],yaw=yaw,box=box)
                if fit is None:
                    return None
                try:
                    ref=FloorReference(frame,box,*fit,actual[4],camera=camera)
                    if near:
                        self.warehouse_near_measure(frame,box,actual[4],fit)
                except (ValueError,Stop):
                    return None
                center=ref.fit['body_center_mm']
                return dict(cx=center[0],bottom=center[1],ref=ref,box=box)

            try:
                f,a,value=self.stable(observe,(2.2,2.4),timeout=2.8)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':
                    raise
                if overlap:
                    evidence,_=self.fresh()
                    self.emit('overlap_view_unresolved',tilt_tick=tilt,
                              image=self.capture('overlap-view-{}-{}'.format(tilt,self.sequence),evidence))
                else:
                    self.emit('warehouse_pick_view_unresolved',tilt_tick=tilt)
                continue
            if 'yaw' in value:
                raise RaisedFaceCorrection(value['box'],tilt,value['yaw'])
            ref=value['ref']
            box=dict(value['box'])
            if near:
                box['near_tilt']=ref.tilt
            self.emit('warehouse_pick_view_verified',tilt_tick=ref.tilt,
                      reprojection_px=round(ref.fit['rms_px'],2),target_px=[box['cx'],box['bottom']])
            return dict(box=box,frame=f,pic=a,scan_origin_tilt=q0[4]),ref
        error=Stop('JAW_CUBE_3D','카메라 각도를 바꿔도 같은 큐브의 윗면과 밑면을 함께 확인하지 못했습니다.')
        error.aligned_box=dict(old,observation_tilt=q0[4])
        raise error

    def ensure_visible(self, high):
        if self.held is not None and self.region == self.destination and not high:
            self.check_hold()
            _, a = self.fresh()
            x0, y0, x1, y1 = self.target['face']
            # A held third-layer cube can enter from above at the floor angle.
            cap = int(np.clip(y0+32, 42, 284))
            patch = a[:cap, max(0,x0-39):min(640,x1+41)]
            h,s,v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
            mask = (((h<11)|(h>=171))&(s>=102)&(v>=53)).astype('uint8')
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            if any(62 <= w <= 165 and n >= 520 for x,y,w,k,n in stats[1:]):
                return dict(cx=(x0+x1)/2., bottom=cap)
        return super().ensure_visible(high)

    def _warehouse_outline_sample(self,a,tilt,*,survey=False):
        quality={}
        geom=vis.warehouse(a,self.wref,camera=self.cfg['camera'],tilt=tilt,diagnostics=quality)
        if geom is None or not geom[2]:
            return None
        rear,left,right=vis.warehouse_tape_support(a,geom)
        if survey:
            if min(rear,left,right)<.42:
                return None
        elif rear<.54 or max(left,right)<.53:
            return None
        anchors=geom[0]
        return dict(cx=float(anchors[0,0]),bottom=float(anchors[1,0]),anchors=anchors.tolist(),
                    method=quality.get('method'),geom=geom,stability_coordinates=anchors.ravel())

    def _survey_warehouse(self,origin):
        def stationary():
            q=self.guard(force=True)
            if (self.held is not None or not at_travel_height(*q[1:3]) or
                    not 938<=q[0]<=986 or not 607<=q[4]<=647 or not 465<=q[3]<=481 or
                    max(abs(q[j]-origin[j]) for j in (1,2,3))>3 or (self.bus.read2(4,60)&1023)>85):
                raise Stop('WAREHOUSE_BOUNDARY_UNKNOWN','빈 집게와 차체 정지를 확인하지 못해 창고를 둘러보지 않았습니다.')
            return q
        stationary()
        _,initial=self.fresh()
        camera=self.cfg['camera']
        # Two short horizontal looks and one alternate tilt. Keep the base
        # fixed and restore the original camera before selecting a cube.
        poses=((max(942,origin[0]-19),origin[4]),
               (min(982,origin[0]+15),origin[4]),
               (origin[0],635 if origin[4]<628 else 612))
        views=[]
        def look(axis,goal,tolerance):
            try:
                self.axis(axis,goal,False)
            except RuntimeError as error:
                if str(error)!=('Camera {} stalled'.format(axis)) and getattr(error,'code',None)!='WAREHOUSE_CAMERA_STALLED':
                    raise
            return abs(stationary()[axis-1]-goal)<=tolerance
        try:
            for pan,tilt in poses:
                stationary()
                if not look(1,pan,5) or not look(5,tilt,5):
                    continue
                actual=stationary()
                if abs(actual[0]-pan)>5 or abs(actual[4]-tilt)>5 or max(abs(actual[j]-origin[j]) for j in (0,4))<7:
                    continue
                self.emit('warehouse_boundary_survey_view',pan_tick=actual[0],tilt_tick=actual[4])
                try:
                    frame,a,seen=self.stable(lambda pic:self._warehouse_outline_sample(pic,actual[4],survey=True),
                                          (4.,4.,4.,4.),timeout=1.9)
                except Stop as error:
                    if error.code=='VISION_UNSTABLE':
                        frame,_=self.fresh()
                        evidence=self.capture('warehouse-survey-unresolved-{}-{}'.format(actual[0],actual[4]),frame) if frame else None
                        self.emit('warehouse_boundary_survey_unresolved',pan_tick=actual[0],tilt_tick=actual[4],image=evidence)
                        continue
                    raise
                if max(abs(self.q()[j]-actual[j]) for j in (0,4))>2:
                    continue
                views.append((a,seen['geom']))
                registered=vis.warehouse_survey_outline(initial,views,camera,origin[4]) is not None
                evidence=self.capture('warehouse-survey-{}-{}'.format(actual[0],actual[4]),frame) if frame else None
                self.emit('warehouse_boundary_survey_observed',pan_tick=actual[0],tilt_tick=actual[4],
                          anchors=seen['anchors'],matched_native=registered,image=evidence)
                if registered:
                    break
        finally:
            stationary()
            pan_home=look(1,origin[0],4)
            tilt_home=look(5,origin[4],6)
        actual=stationary()
        # Backlash can leave the pitch a few ticks away from the requested
        # home. Use measured pitch, but only inside the existing pick window.
        if (not pan_home or not tilt_home or abs(actual[0]-origin[0])>4 or abs(actual[4]-origin[4])>6
                or not 612<=actual[4]<=626 or not views):
            return None
        _,native=self.fresh()
        geom=vis.warehouse_survey_outline(native,views,camera,actual[4])
        if geom is None:
            self.emit('warehouse_boundary_registration_failed',pan_tick=actual[0],tilt_tick=actual[4],
                      alternate_views=len(views))
            return None
        def verify(a):
            if max(abs(q-p) for q,p in zip(self.q(),actual))>2:
                return None
            rear,left,right=vis.warehouse_tape_support(a,geom)
            if rear<.54 or max(left,right)<.53:
                return None
            return dict(cx=geom[0][0,0],bottom=geom[0][1,0])
        try:
            self.stable(verify,(4.,4.),timeout=2.)
        except Stop as error:
            if error.code=='VISION_UNSTABLE':
                return None
            raise
        self.warehouse_scan_reference=(actual,geom)
        return dict(anchors=geom[0].tolist(),method='survey_registered_tape',views=len(views)+1)

    def confirm_warehouse_view(self):
        origin=self.guard(force=True)
        tilt=origin[4]
        anchor=None
        def native(a):
            nonlocal anchor
            found=self._warehouse_outline_sample(a,tilt)
            if found is None or max(abs(v-w) for v,w in zip(self.guard(),origin))>2:
                anchor=None
                return None
            if (anchor is None or np.max(np.abs(found['geom'][0]-anchor['geom'][0]))>8. or
                    min(vis.warehouse_tape_support(a,anchor['geom']))<.60):
                anchor=found
            # A fitted corner can wander along a thick tape junction.
            # Check the registered edges on every new image at a fixed pose.
            return anchor
        try:
            _,_,found=self.stable(native,(4.,4.,4.,4.),timeout=4.)
            self.warehouse_scan_reference=(origin,found['geom'])
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            found=self._survey_warehouse(self.guard(force=True)) if self.held is None else None
            if found is None:
                raise Stop('WAREHOUSE_BOUNDARY_UNKNOWN','주변을 확인했지만 창고 테두리를 확정하지 못했습니다.') from error
        info={k:found[k] for k in ('method','anchors','views') if k in found}
        self.emit('warehouse_boundary_verified',**info)

    def view(self, location, hold=None):
        self.warehouse_scan_reference=None
        if location == 'warehouse':
            self.verified_warehouse_face_pan=None
            self.last_warehouse_align_sign=None
            q=self.guard(force=True)
            if (hold is None and self.held is None and 925<=q[0]<=984
                    and at_travel_height(*q[1:3]) and 465<=q[3]<=490
                    and (self.bus.read2(4,60)&1023)<=85):
                self.region='warehouse'
                # Already on the warehouse side. Return within that sector
                # at the warehouse tilt instead of visiting the distant
                # marker angle, which can overshoot before a short restart.
                self.axis(5,self.p['warehouse_tilt'],False)
                actual=self.guard(force=True)
                if abs(actual[4]-self.p['warehouse_tilt'])>5:
                    self.settle_empty_warehouse_tilt(self.p['warehouse_tilt'],q)
                self.axis(1,self.p['warehouse_pan'],False)
            return super().view(location, hold)
        self.region = location
        pan, _, _, tilt = self.target['release']
        self.axis(5, self.p['marker_tilt'], True)
        self.axis(1, max(20, pan-4), True)
        self.align_slot(location.zone, True)
        self.axis(5, tilt+4, True)

        # Match the position at teaching time before ever lowering the arm.
        for step in range(7):
            _, _, shift = self.stable(self.wall.read, (3., 3.), timeout=4.5)
            q = self.q()
            if abs(q[0]-pan) > 6 or abs(q[4]-tilt) > 6 or abs(shift['bottom']) > 10:
                raise Stop('BOARD_POSE', '적재 기준과 카메라 자세가 맞지 않습니다.')
            if abs(shift['cx']) <= 5.:
                self.emit('view_ready', location=dict(zone=location.zone, layer=location.level),
                          wall_shift_px=[shift['cx'], shift['bottom']])
                return
            if step == 6:
                break
            self.pulse(1 if shift['cx'] > 0 else -1, abs(shift['cx']), True, True, precision=True)
        raise Stop('BOARD_ALIGNMENT', '가르친 적재 위치와 차체 중심을 맞추지 못했습니다.')

    def place(self, dest, hold):
        pan, shoulder, elbow, tilt = self.target['release']
        q = self.check_hold()
        seat = (shoulder, elbow)
        x, z = tip(self.model, seat)
        correction = self.target['depth_correction_mm']
        if correction:
            x += correction
            seat = solve(self.model, x, z, seat)
            x, z = tip(self.model, seat)
        if not (130. <= x <= 168. and 26. <= z <= 91.):
            raise Stop('SEAT_RECIPE', '가르친 적재 좌표가 확인 범위를 벗어납니다.')

        def board(a):
            shift = self.wall.read(a)
            return shift if shift is not None and abs(shift['cx']) <= 6.5 and abs(shift['bottom']) <= 10. else None

        f, _, _ = self.stable(board)
        self.capture('board', f)
        # Initial descent at the marker angle keeps the carried cube visible.
        self.axis(5, self.p['marker_tilt'], True)
        hover_z = max(86., z+22.)
        q = self.check_hold()
        move_pose(self, solve(self.model, x, hover_z, q[1:3]),
                  (105., x+16.), (hover_z-6., 133.), True, clearance=True)
        self.axis(5, tilt+4, True)
        for rise in (13., 6., 0.):
            self.stable(board)
            q = self.check_hold()
            goal = seat if not rise else solve(self.model, x, z+rise, q[1:3])
            current = tip(self.model, q[1:3])
            move_pose(self, goal, (x-8., x+7.), (max(25., z+rise-2.7), max(hover_z+5., current[1]+4.)), True)
        if dest==Slot(2,1):
            seat=self.refine_zone2_floor(seat,board)
            x,z=tip(self.model,seat)
        f, before, shift = self.stable(board)
        self.check_hold()
        if held_patch(before, self.target['face'], shift) is None:
            raise Stop('SEAT_VIEW', '가르친 위치에서 들고 있는 큐브의 앞면을 확인하지 못했습니다.')
        actual = self.q()
        if not (abs(actual[0]-pan) <= 6 and abs(actual[4]-tilt) <= 6 and
                np.max(np.abs(np.asarray(tip(self.model, actual[1:3]))-[x,z])) <= 2.4):
            raise Stop('SEAT_POSE', '집게를 열기 전 적재 자세를 확인하지 못했습니다.')
        self.emit('seat_verified', pose=actual, image=self.capture('seated', f))
        return self.release_at_target(x,z,hover_z)

    def release_at_target(self,x,z,hover_z):
        """Finish at jaw release. Do not inspect or pick a delivered cube."""
        for release_goal, threshold, max_load in ((414,405,169),(437,425,169),(478,465,85)):
            try:
                actual_jaw = self.jaw(release_goal, lambda t,l:threshold<=t<=489 and l<=max_load)
            finally:
                self.freeze((4,))
            if actual_jaw is None:
                raise Stop('JAW_RELEASE', '집게가 필요한 폭까지 열리지 않았습니다.')
            self.held = None
            self.emit('jaw_open', tick=actual_jaw)

        q = self.guard(force=True)
        if not (465 <= q[3] <= 489 and (self.bus.read2(4,60)&1023) <= 85):
            raise Stop('JAW_NOT_CLEAR', '집게가 비어 있는 상태로 열렸는지 확인하지 못했습니다.')
        self.emit('cube_released', pose=q)
        try:
            move_pose(self, solve(self.model,x,hover_z,q[1:3]),
                      (x-9.,x+7.), (max(24.8,z-2.8), hover_z+7.), False, clearance=True)
            self.to_high(startup=True)
        except (Stop, InterruptedError, OSError, RuntimeError, ValueError) as e:
            self.emit('park_stopped', code=getattr(e,'code','PARK_STOPPED'), reason=str(e))
            return dict(parked=False)
        return dict(parked=True)


def transfer_json(payload):
    def measurement(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        return str(value)
    return json.dumps(payload, ensure_ascii=False, default=measurement)


def execute(color, zone, layer, profile=PROFILE, log=None, robot_factory=TransferRobot,
            cancel=None, progress=None, *, pick_only=False):
    color, slot = parameters(color, zone, layer)
    profile = Path(profile)
    cancel = cancel if cancel is not None else threading.Event()
    log = Path(log) if log else profile.parent / 'runs' / ('transfer-'+uuid.uuid4().hex[:12]+'.jsonl')
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log.open('x', encoding='utf-8', buffering=1) as stream:
        def emit(event, **data):
            row = dict(event=event, seconds=round(time.monotonic()-started,3), **data)
            stream.write(transfer_json(row)+'\n')
            if progress is not None:
                progress(row)
        emit('started', color=color, zone=zone, layer=layer)
        try:
            with robot_factory(profile, cancel, emit, log.with_suffix(''), color=color, slot=slot) as robot:
                if pick_only:
                    hold=pick_from_source(robot,'warehouse',slot,emit)
                    if not hold.get('lift_proven'):
                        raise Stop('LIFT_UNCERTAIN','영상으로 큐브 상승을 확인하지 못했습니다.')
                    emit('picked',pose=robot.check_hold())
                    return dict(status='picked',color=color,log=log.name)
                evidence = transfer(robot,'warehouse',slot,emit)
            return dict(status='placed', color=color, zone=zone, layer=layer, log=log.name, evidence=evidence)
        except (Stop, OSError, ValueError, RuntimeError, InterruptedError) as e:
            code = getattr(e,'code','CANCELLED' if isinstance(e,InterruptedError) else 'STOPPED')
            status = ('not_found' if code == 'COLOR_NOT_FOUND' else
                      'cancelled' if code == 'CANCELLED' else 'stopped')
            emit(status, code=code, reason=str(e))
            return dict(status=status, color=color, zone=zone, layer=layer, code=code, reason=str(e), log=log.name)


def preflight(profile=PROFILE):
    data, cfg, _ = settings(profile)
    from grasp_kinematics import ArmModel
    model = ArmModel(cfg)
    expected = {'{}:{}'.format(z,l) for z in (1,2,3) for l in (1,2,3)}
    if set(data['cube_transfer_targets']) != expected:
        raise ValueError('Missing taught placement coordinates')
    # Exercise instance separation with the installed OpenCV and NumPy
    # before switching the live release pointer. No camera or motors needed.
    sample=np.full((360,640,3),220,np.uint8)
    sample[130:247,150:248]=(22,34,198)
    sample[170:286,255:355]=(22,34,198)
    sample[204:213,248:255]=(22,34,198)
    props=vis.warehouse_instances(sample)
    if len(props)!=2 or not all(b.get('partitioned') for b in props):
        raise ValueError('The installed cube detector did not separate touching candidates')
    overlay=detect_dashboard_cubes(sample)
    if len(overlay)!=2 or not all(b['color']=='red' and b.get('partitioned') for b in overlay):
        raise ValueError('Dashboard overlay does not match instance separation')
    sample[:]=220
    cv2.fillConvexPoly(sample,np.int32([[252,130],[328,130],[340,158],[338,224],[254,230]]),(29,36,145))
    cv2.fillConvexPoly(sample,np.int32([[202,230],[299,217],[339,278],[331,359],[220,359]]),(32,48,205))
    cv2.fillConvexPoly(sample,np.int32([[215,303],[339,278],[331,359],[220,359]]),(29,41,164))
    overlap=detect_dashboard_cubes(sample)
    if len(overlap)!=2 or sum(bool(b.get('occluded')) for b in overlap)!=1:
        raise ValueError('The installed detector did not recover the occluded cube')
    for z in (1,2,3):
        for l in (1,2,3):
            target = load_target(profile, data, Slot(z,l))
            wall = Wall(target['reference'])
            if wall.read(target['reference']) is None:
                raise ValueError('Missing independent wall features for {}:{}'.format(z,l))
            if held_patch(target['reference'],target['face'],dict(cx=0,bottom=0)) is None:
                raise ValueError('The taught face is not visible for {}:{}'.format(z,l))
            pan, s, e, tilt = target['release']
            x, h = tip(model,(s,e))
            if not (22<=pan<=75 and 598<=tilt<=627 and 130<=x<=168 and 26<=h<=91):
                raise ValueError('Unexpected calibrated pose {}:{} {}'.format(z,l,(x,h)))
            for dz in (0,6,13,22):
                tip(model,solve(model,x+target['depth_correction_mm'],h+dz,(s,e)))
    return dict(status='preflight_ok',targets=len(expected), hardware_commanded=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--log', type=Path)
    parser.add_argument('color', nargs='?')
    parser.add_argument('zone', nargs='?', type=int)
    parser.add_argument('layer', nargs='?', type=int)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(),ensure_ascii=False))
        return
    cancel=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,lambda *_:cancel.set())
    def progress(event):
        print(transfer_json(dict(progress=event)),flush=True)
    result=execute(args.color,args.zone,args.layer,log=args.log,cancel=cancel,progress=progress)
    print(transfer_json(dict(result=result)),flush=True)


if __name__ == '__main__':
    main()
