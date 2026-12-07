"""Checked physical adapter for loading_mission. Uses the installed JetBot drivers."""
import base64
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from camera_motion import CameraMotion
from center_alignment import at_travel_height
from grasp_hardware import Executor, angle, ticks
from grasp_kinematics import ArmModel
from line_follow import load_robot
from loading_mission import JawLateralTrim, NoLift, PickTargetLost, Slot, Stop
import loading_vision as vis
from look_hardware import chassis_ownership, new_servo_bus
from shoulder_peak import api_status, check_station_idle
from warehouse_red_pilot import image

HERE = Path(__file__).resolve().parent
CONFIG = (HERE.parent/'grasp_calibration.json' if (HERE.parent/'grasp_calibration.json').exists()
          else HERE.parent/'look-around'/'app'/'grasp_calibration.json')
LOAD = (260,345,265,218,218)
ZONE2_FLOOR = Slot(2,1)
ZONE2_DEPTH_TOL = 1.
ZONE2_WALL_MIN = 1.


def elbow_reach_limits(radial,x,nx,clearance):
    # Taking up elbow slack can briefly retract the fingertip by one tick.
    # Preserve the tight start boundary for an approach near a corner.
    recoil=1.2 if clearance>=1.25 else .4
    return max(radial[0],x-recoil),min(radial[1],nx+1.25)


def transport_goals(start,end,actual,led,trim=None):
    """Pace each joint from the other encoder's fraction of this lift segment."""
    travel=[abs(b-a) for a,b in zip(start,end)]
    direction=[1 if b>a else -1 for a,b in zip(start,end)]
    done=[(a-s)*sign for a,s,sign in zip(actual,start,direction)]
    fraction=[min(1.,max(0.,n/total)) if total else 1. for n,total in zip(done,travel)]
    for lead in (max(led),16,10,6,3):
        goal=[]
        for j in (0,1):
            step=min(lead,led[j])
            ahead=done[j]-fraction[1-j]*travel[j]
            if trim is not None:
                # Keep the measured take-up while settling. Dropping it as
                # soon as the encoder moves would recreate the under-travel.
                offset=trim[j] if done[j]<=travel[j]+1 else 0
                demand=end[j]+direction[j]*offset
            elif abs(end[j]-actual[j])<=3 or done[j]>=travel[j]:
                goal.append(end[j])
                continue
            else:
                # A small position lead near the endpoint takes up gear play.
                demand=end[j]+direction[j]*(4 if abs(end[j]-actual[j])>5 else 0)
            # Use the slow joint to set the pace. Once ahead, hold this
            # joint at its measured position until the other catches up.
            if min(travel)>=6 and ahead>2 and (demand-actual[j])*direction[j]>0:
                step=min(step,max(0,int(8-ahead)))
            goal.append(int(np.clip(demand,actual[j]-step,actual[j]+step)))
        yield tuple(goal)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def settings(path):
    p=load_json(path)
    if p['schema']!=1 or p['station']!='fixed-55mm-road-1cm-loading-floor':
        raise ValueError('This program requires the surveyed loading station')
    cfg=load_json(CONFIG)
    refs={}
    for zone in (1,2):
        v=p['zones'][str(zone)]
        refs[zone]=cv2.imread(str(path.parent/'fixtures'/v['template']))
        if refs[zone] is None or refs[zone].shape!=(360,640,3):
            raise ValueError('The surveyed placement reference is missing')
        vis.Pad(cfg['camera'],v['pad'])
    zone2_floor_depth(p['zones']['2'])
    if p['wall_mm']!=55 or p['road_sweep_margin_mm']<15 or p['high']!=[598,344]:
        raise ValueError('The previously exercised travel posture has changed')
    if p['warehouse_near_tilts']!=[639,643] or p['warehouse_near_min_radial_mm']!=133:
        raise ValueError('Near-pick calibration is outside its station envelope')
    return p,cfg,refs


def tip(model,q):
    x,_,z=model.check_pose([angle(v) for v in q])
    return float(x),float(z)


def solve(model,x,z,prev):
    branches=model.inverse([x,0.,z])
    return tuple(map(ticks,min(branches,key=lambda q:np.linalg.norm(np.asarray(q)-[angle(v) for v in prev]))))


def pick_reach(profile,box):
    marks=profile['pickup_bands']
    if box['clipped'] or not marks[0][0]<=box['bottom']<=marks[-1][0]:
        raise Stop('OUT_OF_REACH','큐브가 검증된 집기 거리 범위 밖에 있어요.')
    x=float(np.interp(box['bottom'],[v[0] for v in marks],[v[1] for v in marks]))
    if not profile['pick_radial_range_mm'][0]<=x<=profile['pick_radial_range_mm'][1]:
        raise Stop('OUT_OF_REACH','팔이 닿는지 먼저 확인했으며, 검증 범위 밖입니다.')
    return x


def far_pick_reach(profile,box,camera,tilt):
    """Extend only as far as the previously exercised, isolated rear pocket."""
    if (not 612<=tilt<=626 or box['clipped'] or not 208<=box['bottom']<245 or
            abs(box['cx']-331.)>13. or not 72<=box['width']<=106 or
            not 83<=box['height']<=120):
        raise Stop('FAR_CUBE_POSE','멀리 있는 큐브의 중심과 밑면을 확인하지 못했습니다.')
    rows=profile['pickup_bands'][:2]
    planes=vis.warehouse_planar_points([[331.,r[0]] for r in rows]+[[box['cx'],box['bottom']]],camera,tilt)
    slope=(rows[0][1]-rows[1][1])/(planes[1,1]-planes[0,1])
    depth=rows[0][1]+slope*(planes[0,1]-planes[2,1])
    if not 174.<=depth<=197.:
        raise Stop('OUT_OF_REACH','실측으로 확인한 창고 안쪽 집기 범위를 벗어납니다.')
    return float(depth)


def too_close_for_pick(profile,box):
    return abs(box['cx']-331.)<=19. and box['bottom']>profile['pickup_bands'][-1][0]


def warehouse_reach_step(observation, x, limit):
    """Return a bounded open-jaw advance or None when already at mid-face."""
    if (not np.all(np.isfinite([observation[k] for k in
                                ('forward_mm','lateral_mm','tip_height_mm')])) or
            abs(observation['lateral_mm'])>5. or not 8.<=observation['tip_height_mm']<=22.):
        raise Stop('JAW_GEOMETRY','열린 집게가 큐브 옆면 중앙의 높이·좌우 범위를 벗어났습니다.')
    short=observation['forward_mm']
    if -3.<=short<=3.:
        return None
    if short< -3.:
        raise Stop('JAW_GEOMETRY','집게가 큐브 옆면 중앙보다 더 안쪽으로 들어가 있어 닫지 않았습니다.')
    nxt=x+min(7.,max(3.,short-1.))
    if nxt>limit:
        raise Stop('OUT_OF_REACH','팔의 확인된 도달 범위에서 집게가 큐브 옆면 중앙까지 닿지 않습니다.')
    return nxt


def warehouse_jaw_clearance(observation):
    yaw=math.radians(observation['floor_yaw_deg'])
    half_cube_width=15.*(abs(math.cos(yaw))+abs(math.sin(yaw)))
    return float(observation['inner_gap_mm']*.5-half_cube_width-abs(observation['lateral_mm']))


def warehouse_centered_jaws(observation):
    """A 30 mm cube must be bracketed near the middle of both side faces."""
    heights=observation['jaw_heights_mm']
    return (abs(observation['forward_mm'])<=3.2 and abs(observation['lateral_mm'])<=2.8 and
            abs(observation['floor_yaw_deg'])<=8. and all(11.5<=h<=18.5 for h in heights) and
            abs(observation['tip_height_mm']-15.)<=2.8 and np.ptp(heights)<=3.)


def placement_step(slot, target, current, depth, gap):
    x,z=target
    rx,rz=current
    fine=slot==Slot(1,1) and 4.2<gap<=9. and abs(depth)<=4.7
    low=max(36.5,z-5.5) if fine else max(31.,z-3.)
    nx=rx if fine else rx+float(np.clip(depth*.55,-3.2,4.2))
    nz=rz-float(np.clip(gap-2.2,0.,1.9 if fine else 7.))
    if fine:
        nz=max(low,nz)
        if nz>=rz-.6:
            raise Stop('PLACE_CORRIDOR','마지막 하강의 바닥 여유가 확인되지 않았습니다.')
    if not x-8.<=nx<=x+7. or nz<low:
        raise Stop('PLACE_CORRIDOR','더 내리려면 검증된 팔 또는 벽 여유를 벗어납니다.')
    return nx,nz,(max(31.,low-.9),z+23.)


def zone2_floor_depth(zone):
    inset=float(zone['floor_inset_mm'])
    target=float(zone['front_depth_mm'])-inset
    if not 0.<inset <= 2. or not math.isfinite(target) or target < 32.:
        raise ValueError('Zone 2 floor inset is outside the surveyed pad')
    return target


def zone2_level_face(pose):
    return pose is not None and abs(pose['yaw_deg'])<=4. and pose['tilt_deg']<=8.


def zone2_floor_step(target,current,depth,gap,pose):
    x,z=target
    rx,rz=current
    nx=rx
    nz=rz
    upright=zone2_level_face(pose)
    if gap<=18. and not upright:
        raise Stop('ZONE2_LEVEL','큐브가 반듯한지 확인되지 않아 집게를 열지 않았습니다.')
    if upright and pose['rear_clearance_mm']<ZONE2_WALL_MIN and gap>=12.:
        # Only back out at this height. Do not rotate the cube downward or
        # advance based on a marginal wall reading.
        nx=max(x-10.,rx-2.5)
        nz=min(z+22.5,rz+6.)
        if rx-nx<1.5 or nz-rz<3.:
            raise Stop('ZONE2_WALL','2번 뒤벽에서 물러날 여유를 확인하지 못했습니다.')
    elif gap>6. and abs(depth)>ZONE2_DEPTH_TOL:
        shift=float(np.clip(depth,-2.5,2.5))
        if shift<0.:
            nx+=shift
            if upright and pose['rear_clearance_mm']>=ZONE2_WALL_MIN and gap>=12.:
                # A small radial-only target can sit inside the servo's
                # stopping tolerance. Pair the retreat with a short descent
                # while still above the lip, never with a step toward the wall.
                nz-=min(3.5,gap-8.)
        elif upright:
            nx+=max(0.,min(shift,pose['rear_clearance_mm']-ZONE2_WALL_MIN))
            if nx-rx>=.8 and gap>=10.:
                nz+=2.5
        if abs(nx-rx)<.8:
            # Do not creep towards the wall based on a tilted face or a
            # sub-millimetre servo target. Check the pose again lower down.
            nx=rx
    if nx==rx:
        if gap<=6. and abs(depth)>ZONE2_DEPTH_TOL:
            raise Stop('ZONE2_DEPTH','2번 바닥 안쪽 목표에 맞지 않아 집게를 열지 않았습니다.')
        if upright and pose['rear_clearance_mm']<ZONE2_WALL_MIN:
            raise Stop('ZONE2_WALL','2번 뒤벽과의 여유가 확인되지 않아 멈췄습니다.')
        step=float(np.clip(gap-1.,1.2,2.7 if gap<=9. else 6.))
        nz-=step if upright else min(step,gap-18.)
    low=max(31.,z-3.)
    if not x-10.5<=nx<=x+7. or nz<low:
        raise Stop('PLACE_CORRIDOR','2번 바닥과 뒤벽의 여유를 확인하지 못했습니다.')
    return nx,nz,(max(31.,low-.9),z+23.)


def near_pick_reach(profile,frame,box,camera,tilt):
    if not 631<=tilt<=647:
        raise Stop('NEAR_TILT','카메라가 가까운 집기용 측정 각도에 있지 않습니다.')
    try:
        depth,yaw,error=vis.near_cube_floor(frame,box,camera,tilt)
    except ValueError as e:
        raise Stop('NEAR_GEOMETRY','가까운 큐브의 바닥 위치와 두 면을 함께 확인하지 못했습니다. ({})'.format(e)) from e
    (y0,x0),(y1,x1)=profile['pickup_bands'][-2:]
    d0=vis.warehouse_point((331.,y0),camera)[1]
    d1=vis.warehouse_point((331.,y1),camera)[1]
    x=float(x1+(x0-x1)*(d1-depth)/(d1-d0))
    if not profile['warehouse_near_min_radial_mm']<=x<=profile['pick_radial_range_mm'][1]:
        raise Stop('OUT_OF_REACH_NEAR','카메라를 내려 실측했지만 큐브가 집기 경로 범위를 벗어납니다.')
    return x,yaw,error


def preflight(path):
    p,cfg,refs=settings(path)
    m=ArmModel(cfg)
    allowed=[]
    for d in p['pick_radial_range_mm']:
        for z in (34.,44.,63.):
            q=solve(m,d,z,(875,550))
            tip(m,q)
        allowed.append(d)
    for h in (35.5,46.5,55.5,67.,84.):
        tip(m,solve(m,p['warehouse_near_min_radial_mm'],h,(875,550)))
    recipes=p.get('single_cube_recipes',{})
    if '1:2' in recipes:
        ref=recipes['1:1']['floor_reference']
        frame=cv2.imread(str(path.parent/ref['image']))
        if (frame is None or frame.shape!=(360,640,3) or abs(ref['wall_yaw_deg'])>6. or
                not all(map(math.isfinite,ref['front_pad_xy_mm']))):
            raise ValueError('The measured zone-1 floor reference is unavailable')
        for h in recipes['1:2']['hover_z_mm']+[recipes['1:2']['minimum_z_mm']]:
            tip(m,solve(m,recipes['1:2']['radial_mm'],h,(800,480)))
    if '1:3' in recipes:
        from stack_zone1_third import support_top
        ref=recipes['1:2']['approved_reference'];a=cv2.imread(str(path.parent/ref['image']))
        if a is None or support_top(vis.Pad(cfg['camera'],ref['pad_corners_px']),a) is None:
            raise ValueError('The approved two-layer reference does not show a square support')
        for h in recipes['1:3']['hover_z_mm']+[recipes['1:3']['minimum_z_mm']]:
            tip(m,solve(m,recipes['1:3']['radial_mm'],h,(760,460)))
    poses={k:tip(m,p['zones'][k]['floor']) for k in ('1','2')}
    return dict(outcome='offline_preflight_ok',profile=p['station'],pick_range_mm=allowed,
                near_radial_min_mm=p['warehouse_near_min_radial_mm'],
                zone2_floor_front_mm=zone2_floor_depth(p['zones']['2']),
                release_model=poses, hardware_commanded=False)



def descent_goal(start, end, actual, allowed, *, extra=False, elbow_takeup=False, paired=False):
    """Use encoder progress on both joints before advancing the faster one."""
    span = np.asarray(end, float)-start
    # Both joints run forward during the taught vertical descent.
    if np.min(span) <= 0:
        return None
    scale = span.max()/span
    ds, de = (np.asarray(actual)-start)*scale
    s, e = actual
    # The elbow controls the inward drift. Give it a small head start, then
    # hold whichever axis is ahead of the measured path on the other axis.
    elbow_started=(de>=3. or (elbow_takeup and e-start[1]>=2 and de>=2. and ds<=de))
    shoulder = s if not elbow_started or ds > de+4. else max(s,min(end[0], s+10,
                int(start[0]+(de+6.)/scale[0])))
    elbow = e if de > ds+10. else max(e,min(end[1], e+15,
                int(start[1]+(ds+17.)/scale[1])))
    if extra:
        # A near-end goal can fall inside the servo dead band. Small lead
        # is still subject to the same axis and wall checks as normal.
        if de >= 3. and ds <= de+4. and 0 < end[0]-s <= 8:
            shoulder = max(shoulder,min(s+9,end[0]+3))
        if de <= ds+10. and 0 < end[1]-e <= 8:
            elbow = max(elbow,min(e+11,end[1]+3))
    if elbow_takeup and de<3. and ds<=4. and end[1]-e>=11:
        # At the start, path ratio can reduce the elbow command to a
        # handful of ticks. Give only the lagging elbow enough lead to
        # break static friction; allowed() still checks all swept corners.
        elbow=max(elbow,min(e+12,end[1]))
    if paired:
        # Move both endpoints on the same normalized path. An axis can take
        # up play at the endpoint only while its partner is on that path.
        if ds<=de+3.:
            shoulder=max(shoulder,min(end[0]+(4 if extra else 0),s+12,
                                      int(start[0]+(de+15.)/scale[0])))
        if de<=ds+3.:
            elbow=max(elbow,min(end[1]+(5 if extra else 0),e+15,
                                int(start[1]+(ds+17.)/scale[1])))
    candidates = []
    for ss in range(shoulder,s-1,-1):
        for ee in range(elbow,e-1,-1):
            if (ss,ee)==actual:
                continue
            d1,d2 = (ss-s)*scale[0],(ee-e)*scale[1]
            # Prefer a coupled command and the correcting direction over
            # simply maximizing output. Never trade the physical corridor.
            preference = (2.*min(d1,d2) + d1+d2 - .23*abs(ds+d1-de-d2)
                          + .10*d2)
            candidates.append((preference,ss,ee))
    for _,ss,ee in sorted(candidates,reverse=True):
        if allowed((ss,ee)):
            return ss,ee
    return None


def descent_unload_shoulder(actual,end,allowed_at,clear_height):
    """Find a short inward shoulder move that makes room for the elbow."""
    s,e=actual
    if end[1]-e<12:
        return None
    for step in (10,12,14):
        shoulder=s+step
        if shoulder>end[0]-6:
            break
        settled=(shoulder-2,e)
        if (clear_height(settled) and allowed_at(actual,(shoulder,e)) and
                allowed_at(settled,(settled[0],e+12))):
            return shoulder,e
    return None


class Live:
    def __init__(self,path,cancel,emit,evidence,resume=None):
        self.p,self.cfg,self.refs=settings(path)
        self.model=ArmModel(self.cfg)
        self.cancel=cancel
        self.emit=emit
        self.evidence=evidence
        self.used=set()
        self.placements={}
        self.returns=0
        self.sequence=-1
        self.last_guard=-100.
        self.deadline=time.monotonic()+720.
        self.region='warehouse'
        self.held=None
        self.drive=None
        self.bus=None
        self.resume=resume
        self.resume_floor_pending=False
        self.resume_hover_pending=False
        self.resume_release_pending=False
        self.wing_verified=False
        self.single_cube_recipe=None
        self.stack=ExitStack()
        self.wref=None
        reference=CONFIG.parent/'warehouse_reference.json'
        if reference.is_file():
            self.wref=load_json(reference)

    def __enter__(self):
        try:
            self.stack.enter_context(chassis_ownership())
            # This query checks ownership/idle. Its boolean return is the
            # legacy general-purpose grasp API enable bit, not the board's
            # motion permission. Leave that independent controller disabled.
            check_station_idle()
            self.gen=api_status('drive')['stop_generation']
            self.bus=new_servo_bus((1,2,3,4,5))
            self.bus.open()
            self.stack.callback(self.bus.close)
            self.bounds={i:(self.bus.read2(i,9),self.bus.read2(i,11)) for i in range(1,6)}
            self.executor=Executor(self.cfg,self.model,self.cancel,lambda *_:None,image)
            self.executor.bus=self.bus
            self.executor.bounds=self.bounds
            self.cam=CameraMotion(cancel=self.cancel,emit=lambda *_:None)
            self.cam.bus,self.cam.bounds=self.bus,self.bounds
            q=self.q()
            if self.resume is not None:
                if self.resume.get('third_bay'):
                    self.resume_third_bay(q,self.resume)
                elif self.resume.get('zone2_floor'):
                    self.resume_zone2_floor(q,self.resume['zone2_floor'])
                elif self.resume.get('far_retracted'):
                    self.resume_far_retracted(q,self.resume)
                elif self.resume.get('far_lifted'):
                    self.resume_far_lifted(q,self.resume)
                elif self.resume.get('far_retry'):
                    x,z=tip(self.model,q[1:3])
                    if not (960<=q[0]<=975 and 612<=q[4]<=626 and 177.<=x<=197. and
                            39.<=z<=52. and 396<=q[3]<=409 and self.bus.read2(4,42)==392):
                        raise Stop('RESUME_POSE','첫 집기 확인에서 멈춘 창고 자세와 일치하지 않습니다.')
                    self.held=dict(tick=q[3],source='warehouse',far_pick=True)
                    self.guard(force=True)
                    self.check_hold()
                elif self.resume.get('far_approach'):
                    x,z=tip(self.model,q[1:3])
                    if not (960<=q[0]<=975 and 612<=q[4]<=626 and 178.<=x<=197. and
                            33.<=z<=59. and 465<=q[3]<=488 and (self.bus.read2(4,60)&1023)<=45):
                        raise Stop('RESUME_POSE','창고 안쪽 큐브 앞의 열린 집게 자세가 아닙니다.')
                    self.guard(force=True)
                elif self.resume.get('held_depth_seat') or self.resume.get('held_depth_lifted'):
                    x,z=tip(self.model,q[1:3])
                    low,high=(65.,74.) if self.resume.get('held_depth_lifted') else (57.,65.)
                    if not (66<=q[0]<=72 and 620<=q[4]<=628 and 141.<=x<=151. and low<=z<=high and
                            396<=q[3]<=410 and self.bus.read2(4,42)==392):
                        raise Stop('RESUME_POSE','윗 큐브를 잡은 2층 미세 이동 자세가 아닙니다.')
                    self.region=Slot(1,2)
                    self.held=dict(tick=q[3],source=Slot(1,2))
                    self.guard(force=True)
                    self.check_hold()
                elif self.resume.get('empty_stack_hover') or self.resume.get('empty_stack_seat'):
                    x,z=tip(self.model,q[1:3])
                    seat=self.resume.get('empty_stack_seat')
                    pose=(66<=q[0]<=72 and 141.<=x<=149. and 57.<=z<=63. and q[3]>=470) if seat else (
                          63<=q[0]<=68 and 124.<=x<=166. and 87.<=z<=130. and q[3]>=474)
                    if not (pose and 620<=q[4]<=628 and (self.bus.read2(4,60)&1023)<=35):
                        raise Stop('RESUME_POSE','빈 집게가 2층 위의 확인된 접근 구간에 있지 않습니다.')
                    self.region=Slot(1,2)
                    self.guard(force=True)
                elif self.resume.get('stack_hover') or self.resume.get('stack_release'):
                    self.resume_stack_hover(q,self.resume)
                elif self.resume.get('stack_bay'):
                    self.resume_stack_bay(q,self.resume)
                elif self.resume.get('stack_raise'):
                    self.resume_stack_raise(q,self.resume)
                elif self.resume.get('stack_short'):
                    self.resume_stack_short(q,self.resume)
                elif self.resume.get('single_lift'):
                    self.resume_single_lift(q,self.resume)
                else:
                    self.resume_first_near(q,self.resume)
                return self
            self.validate_start_pose(q)
            fresh_item,a=image()
            if self.startup_has_cargo(a,q):
                raise Stop('START_NOT_EMPTY','시작 자세에 든 물체가 없는지 확인하지 못했습니다.')
            self.sequence=fresh_item['frame_id']
            self.activate_holds(q)
            self.guard(force=True)
            # Low historical warehouse pose is allowed to move upward only,
            # after independently confirming the fingers are open.
            self.emit('preparing_travel', pose=q)
            self.to_high(startup=True)
            return self
        except BaseException:
            self.shutdown()
            raise

    def startup_has_cargo(self,frame,q):
        return at_travel_height(*q[1:3]) and vis.cargo(frame,high=True) is not None

    def validate_start_pose(self,q):
        if not 465<=q[3]<=490 or not 464<=self.bus.read2(4,42)<=490:
            raise Stop('START_JAW','시작 전에 빈 집게가 열린 것을 확인해야 합니다.')
        x,z=tip(self.model,q[1:3])
        if not (at_travel_height(*q[1:3]) or
                (959<=q[0]<=975 and 610<=q[4]<=628 and
                 ((850<=q[1]<=972 and 550<=q[2]<=742) or
                  (594<=q[1]<850 and 342<=q[2]<600 and 105<=x<=198 and 55<=z<=132)))):
            raise Stop('START_POSE','확인된 높은 시작 자세나 창고 쪽 빈 팔 자세가 아닙니다.')

    def __exit__(self,*unused):
        self.shutdown()

    def shutdown(self):
        try:
            if self.drive is not None:
                self.drive.stop()
        finally:
            try:
                # Do not replace the regulated jaw goal with encoder position
                # while a verified or possibly suspended load is still held.
                self.freeze(self.used-{4} if self.held is not None else self.used)
            finally:
                self.used.clear()
                self.stack.close()
                self.bus=None

    def q(self):
        return tuple(self.bus.read2(i,56) for i in range(1,6))

    def activate_holds(self, measured):
        '''After a power cycle, enable hold at present feedback, not a saved goal.'''
        for i in range(1,6):
            d=api_status('drive')
            if self.cancel.is_set() or d['stop_generation']!=self.gen or d['running'] or d['armed']:
                raise InterruptedError('정지 요청 또는 다른 주행 제어가 감지됐습니다.')
            actual=self.bus.read2(i,56)
            torque=self.bus.read1(i,40)
            if abs(actual-measured[i-1])>3 or torque not in (0,1) or self.bus.read1(i,65):
                raise Stop('START_SERVO','재부팅 직후 관절 상태를 확인하지 못했습니다.')
            if torque==0:
                self.write(i,actual)
                self.bus.write1(i,40,1)

    def guard(self,force=False,health=()):
        if self.cancel.is_set() or time.monotonic()>=self.deadline:
            raise InterruptedError('취소됐거나 실행 시간 한도를 넘겼습니다.')
        now=time.monotonic()
        if force or now-self.last_guard>.37:
            d=api_status('drive')
            self.last_guard=now
            if (d.get('stop_generation')!=self.gen or d.get('running') or d.get('armed')
                    or d.get('stop_confirmed') is not True):
                raise InterruptedError('관제 정지 또는 다른 주행 명령이 감지됐습니다.')
            health=(1,2,3,4,5)
        for i in health:
            if self.bus.read1(i,65) or self.bus.read1(i,40)!=1:
                raise Stop('SERVO_FEEDBACK','관절 {}의 부하 또는 응답이 검증 범위를 벗어났습니다.'.format(i))
            load=self.bus.read2(i,60)&1023
            if load>LOAD[i-1]:
                if i==4 and self.held is not None:
                    self.emit('hold_overload',tick=self.bus.read2(4,56),expected_tick=self.held['tick'],
                              goal=self.bus.read2(4,42),load=load)
                raise Stop('SERVO_FEEDBACK','관절 {}의 부하가 검증 범위를 벗어났습니다.'.format(i))
        return self.q()

    def freeze(self,axes):
        if self.bus is None:
            return
        for i in sorted(axes):
            try:
                self.bus.write2(i,42,self.bus.read2(i,56))
            except Exception as e:
                self.emit('hold_unconfirmed', axis=i, reason=str(e))

    def write(self,i,g):
        if not self.bounds[i][0]<=g<=self.bounds[i][1]:
            raise Stop('SERVO_LIMIT','설치된 관절 범위를 벗어나는 명령입니다.')
        self.used.add(i)
        self.bus.write2(i,42,int(g))
        if self.bus.read2(i,42)!=g and self.bus.read2(i,42)!=g:
            raise Stop('SERVO_GOAL','관절 명령을 확인할 수 없습니다.')

    def fresh(self,timeout=2.6):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            self.guard()
            try:
                f,a=image()
            except OSError:
                self.cancel.wait(.08)
                continue
            if f['frame_id']>self.sequence:
                self.sequence=f['frame_id']
                return f,a
            self.cancel.wait(.045)
        raise Stop('STALE_CAMERA','새 영상이 도착하지 않아 움직임을 멈췄습니다.')

    def stable(self,read, tolerance=(4.,5.), timeout=3.7):
        end=time.monotonic()+timeout
        tail=[]
        while time.monotonic()<end:
            f,a=self.fresh()
            v=read(a)
            if v is None:
                tail=[]
                continue
            tail.append((f,a,v))
            if len(tail)<3:
                continue
            tail=tail[-3:]
            nums=np.asarray([r[2].get('stability_coordinates', [r[2]['cx'],r[2].get('bottom',0.)])
                             for r in tail])
            if np.all(np.ptp(nums,axis=0)<=tolerance):
                return tail[-1]
        raise Stop('VISION_UNSTABLE','연속 영상에서 같은 위치를 확인하지 못했습니다.')

    def capture(self,name,f):
        p=self.evidence.with_name(self.evidence.name+'-'+name+'.jpg')
        p.write_bytes(base64.b64decode(f['jpeg']))
        return str(p)

    def transport_cube_edge(self):
        _,frame=self.fresh()
        edge=vis.transport_cube_edge(frame)
        if edge is not None:
            return edge
        raise Stop('CARGO_ATTITUDE','집게에 든 큐브의 밑변 기울기를 확인하지 못했습니다.')

    def stationary_transport_feedback(self,actual,command,fixed,*,measure_edge=False):
        boxes=[]
        for _ in range(2):
            self.check_hold()
            box=self.transport_cube_edge() if measure_edge else self.ensure_visible(high=False)
            p=self.guard(force=True)
            if (max(abs(p[j]-fixed[k]) for k,j in enumerate((0,3,4)))>3
                    or max(abs(v-w) for v,w in zip(p[1:3],actual))>2):
                return None
            boxes.append(box)
        if any(abs(boxes[0][key]-boxes[1][key])>4 for key in boxes[0] if key in ('cx','bottom','tilt')):
            return None
        if any(abs(self.bus.read2(j+2,42)-c)>2 for j,c in enumerate(command)):
            return None
        return p[1:3],boxes[-1]

    def transport_endpoint_trim(self,start,end,actual,command,fixed):
        """Estimate steady servo under-travel from a stationary, held cube."""
        if command is None or max(abs(v-g) for v,g in zip(actual,end))>12:
            return None
        feedback=self.stationary_transport_feedback(actual,command,fixed)
        if feedback is None:
            return None
        measured,_=feedback
        offset=[]
        for s,g,v,c in zip(start,end,measured,command):
            sign=int(np.sign(g-s))
            offset.append(min(10,max(0,(c-v)*sign)) if (g-v)*sign>0 else 0)
        return (measured,tuple(offset)) if any(offset) else None

    def arm(self,end,radial=(106.,182.),vertical=(31.,132.),gripped=False,
            empty_recovery=False,seat_raise=False,seat_precision=False,warehouse_raise=False,
            monitor=None,far_proof=False,angled_warehouse_lift=False,proof_raise=False,
            floor_pick_entry=False,contact_precision=False,transport_raise=False,level_reach=False,
            before_travel_height=False):
        """Overlapping joint setpoints with checked asynchronous lead and measured completion."""
        from arm_limits import clip_arm_goal
        q0=self.guard(force=True)
        start=q0[1:3]
        end=tuple(end)
        d=max(abs(a-b) for a,b in zip(start,end))
        if d<=2:
            if not contact_precision:
                return start
            delta=np.abs(np.subtract(tip(self.model,start),tip(self.model,end)))
            if delta[0]<=.7 and delta[1]<=.65:
                return start
        pts=[tuple(int(round(a+(b-a)*k/max(1,d))) for a,b in zip(start,end))
             for k in range(d+1)]
        recovery_bounds=None
        def ok(q):
            try:
                x,z=tip(self.model,q)
            except ValueError:
                return False
            return (radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1]
                    and (recovery_bounds is None or x<=recovery_bounds[0] and z>=recovery_bounds[1]))
        if not all(ok(p) for p in pts):
            raise Stop('ARM_PATH','시작 전에 팔 경로와 바닥·벽 여유를 확인하지 못했습니다.')
        if (getattr(self,'synchronized_descent',False) and
                min(b-a for a,b in zip(start,end))>=4 and
                tip(self.model,start)[1]-tip(self.model,end)[1] >= 2.):
            return self.arm_descent(q0,end,radial,vertical,gripped,seat_precision,monitor,
                                    floor_pick_entry=floor_pick_entry,contact_precision=contact_precision)
        # The shoulder needs a longer position lead than the elbow to move
        # against gravity. Every commanded corner is still bounded below.
        extended=not gripped and (radial[1]>200. or empty_recovery)
        if seat_raise and (not gripped or end[0]>=start[0] or vertical[0]<35.4 or
                           radial[1]>161 or tip(self.model,end)[1]<43.):
            raise Stop('ARM_PATH','추가 어깨 구동은 확인된 적재장 상승 경로에서만 사용할 수 있습니다.')
        offset_far_hold=(self.held is not None and self.held.get('source')=='warehouse' and
                         self.held.get('offset_far_pick') is True and 946<=q0[0]<=954 and
                         615<=q0[4]<=622 and 188.<=tip(self.model,start)[0]<=201. and
                         33.<=tip(self.model,start)[1]<=64.)
        far_hold=(self.held is not None and self.held.get('far_pick') and
                  (955<=q0[0]<=975 or offset_far_hold))
        start_z=tip(self.model,start)[1]
        angled_hold=(self.held is not None and self.held.get('angled_pick') and 843<=q0[0]<=858 and
                     ((613<=q0[4]<=621 and 53.<=start_z<=84.) or
                      (abs(q0[4]-self.p['marker_tilt'])<=7 and 80.<=start_z<=128.)))
        alternate_hold=(self.held is not None and self.held.get('alternate_face_pick') and
                        self.held.get('source')=='warehouse' and 732<=q0[0]<=809 and
                        ((613<=q0[4]<=623 and 42.5<=start_z<=88.) or
                         (abs(q0[4]-self.p['marker_tilt'])<=7 and 78.<=start_z<=128.)))
        early_verified_raise=(gripped and self.held is not None and self.held.get('lift_proven')
                              and self.held.get('source')=='warehouse' and 929<=q0[0]<=984
                              and 611<=q0[4]<=646 and 36.<=start_z<=65.
                              and 136.<=tip(self.model,start)[0]<=175.
                              and 65.<=tip(self.model,end)[1]<=69. and radial[1]<=185.
                              and vertical[0]>=35.5 and vertical[1]<=77. and end[0]<start[0])
        if warehouse_raise and not early_verified_raise and (not gripped or not (925<=q0[0]<=975 or angled_hold or alternate_hold) or
                                end[0]>=start[0] or vertical[0]<38. or radial[1]>(205. if far_hold else 191.) or
                                tip(self.model,end)[1]<80.):
            raise Stop('ARM_PATH','창고에서 검증된 상승 구간으로만 이동할 수 있습니다.')
        if far_proof and (not gripped or not far_hold or radial[1]>(211. if offset_far_hold else 205.) or vertical[0]<31. or
                          end[0]>=start[0] or not 42.<=tip(self.model,end)[1]<=57.):
            raise Stop('ARM_PATH','창고 안쪽 집기의 확인 상승 구간이 아닙니다.')
        if angled_warehouse_lift:
            sx,sz=tip(self.model,start)
            ex,ez=tip(self.model,end)
            if not (gripped and self.held is not None and self.held.get('source')=='warehouse' and
                    843<=q0[0]<=858 and 613<=q0[4]<=621 and 174.<=sx<=186. and 42.<=sz<=54. and
                    166.<=ex<=183. and 55.<=ez<=67. and end[0]<start[0] and
                    163.<=radial[0]<=ex<=radial[1]<=191. and 41.<=vertical[0]<=sz and vertical[1]<=77.):
                raise Stop('ARM_PATH','방향을 맞춘 창고 큐브의 짧은 확인 상승 구간이 아닙니다.')
        if proof_raise:
            sx,sz=tip(self.model,start)
            ex,ez=tip(self.model,end)
            if not (gripped and self.held is not None and self.held.get('source')=='warehouse'
                    and 929<=q0[0]<=984 and 611<=q0[4]<=646 and 133.<=sx<=177.
                    and 27.2<=sz<=48. and 0.<ez-sz<=14. and abs(ex-sx)<=5.
                    and radial[0]>=123. and radial[1]<=190. and vertical[0]>=27.2
                    and vertical[1]<=57. and end[0]<start[0]):
                raise Stop('ARM_PATH','재확인 상승은 창고에서 잡은 큐브의 짧은 상승에만 사용합니다.')
        boost=extended or seat_raise or warehouse_raise or far_proof or angled_warehouse_lift or proof_raise
        start_x,_=tip(self.model,start)
        end_x,end_z=tip(self.model,end)
        retract=transport_raise and end_x<start_x-2. and end_z>=start_z-1. and end[0]<start[0] and end[1]<start[1]
        paced=bool((warehouse_raise or transport_raise) and gripped and self.held
                   and self.held.get('source')=='warehouse' and self.held.get('lift_proven')
                   and (end_z>start_z or retract))
        led=(29 if extended else 24 if boost else 15,21)
        last_picture=-100.
        endpoint=np.asarray(tip(self.model,end))
        old={j:self.bus.read2(j,46) for j in (2,3)}
        fixed=(q0[0],q0[3],q0[4])
        now=time.monotonic();deadline=now+min(30.,6+d*.10)
        last_progress=now;best=-1;last=None;index=0;stable=0;seen=False
        readback_retry=False
        transport_trim=None
        recovery_edge=self.held.get('transport_edge') if paced else None
        try:
            for j,speed in ((2,65 if boost else 53),(3,49)):
                self.bus.write2(j,46,speed)
            while time.monotonic()<deadline:
                p=self.guard()
                if monitor is not None:
                    monitor(p)
                a=p[1:3]
                if max(abs(p[j]-fixed[k]) for k,j in enumerate((0,3,4)))>3 or not ok(a):
                    self.emit('arm_tracking_stop',actual=p,start=start,target=end,
                              fixed=fixed,radial=radial,vertical=vertical,command=last)
                    raise Stop('ARM_TRACKING','팔이 확인한 경로를 벗어나거나 카메라/집게가 움직였습니다.')
                if gripped:
                    self.check_hold()
                    if recovery_edge is not None:
                        if time.monotonic()-last_picture>.15 or stable:
                            edge=self.transport_cube_edge()
                            if (abs(edge['tilt']-recovery_edge['tilt'])>7 or
                                    fixed[2]==recovery_edge['camera_tick'] and abs(edge['cx']-recovery_edge['cx'])>22):
                                raise Stop('CARGO_ATTITUDE','몸통 쪽으로 당기는 동안 큐브 자세가 달라졌습니다.')
                            last_picture=time.monotonic()
                    elif time.monotonic()-last_picture>.48:
                        self.ensure_visible(high=False)
                        last_picture=time.monotonic()
                search=range(len(pts)) if paced else range(max(0,index-8),min(len(pts),index+36))
                index=min(search,
                          key=lambda k:sum((pts[k][j]-a[j])**2 for j in (0,1)))
                if max(abs(pts[index][j]-a[j]) for j in (0,1))>(26 if boost else 20):
                    self.emit('arm_tracking_stop',actual=p,start=start,target=end,
                              waypoint=pts[index],command=last,transport_pacing=paced)
                    raise Stop('ARM_TRACKING','어깨와 팔꿈치가 함께 이동하지 못했습니다.')
                progress=sum(abs(a[j]-start[j]) for j in (0,1))
                if progress>best:
                    best=progress;last_progress=time.monotonic()
                reached=max(abs(a[j]-end[j]) for j in (0,1))<=5
                if contact_precision:
                    separation=np.abs(np.asarray(tip(self.model,a))-endpoint)
                    reached=separation[0]<=.7 and separation[1]<=.65
                elif seat_precision:
                    separation=np.abs(np.asarray(tip(self.model,a))-endpoint)
                    reached=separation[0]<=1.7 and separation[1]<=1.5
                elif not reached and end!=tuple(self.p['high']):
                    separation=np.abs(np.asarray(tip(self.model,a))-endpoint)
                    reached=(max(abs(a[j]-end[j]) for j in (0,1))<=9 and
                             separation[0]<=2.5 and separation[1]<=(4.4 if endpoint[1]>49 else 2.2))
                if paced and end==tuple(self.p['high']):
                    reached=reached and at_travel_height(*a)
                elif transport_trim is not None:
                    error=np.abs(endpoint-np.asarray(tip(self.model,a)))
                    reached=reached and error[0]<=2.5 and error[1]<=2.
                if not reached and time.monotonic()-last_progress>2.8:
                    remaining=endpoint-np.asarray(tip(self.model,a))
                    if (paced and retract and recovery_bounds is None and last is not None
                            and a[0]-last[0]>=10 and abs(a[1]-last[1])<=3 and a[0]-end[0]>5
                            and start[1]-a[1]-(start[0]-a[0])*(start[1]-end[1])/(start[0]-end[0])>=5):
                        feedback=self.stationary_transport_feedback(a,last,fixed,measure_edge=True)
                        if feedback is not None:
                            measured,edge=feedback
                            if recovery_edge is None:
                                recovery_edge=dict(edge,camera_tick=fixed[2])
                                self.held['transport_edge']=recovery_edge
                            recovery_bounds=(start_x+4.,tip(self.model,measured)[1]-1.5)
                            # The paired planner holds the leading elbow. Only
                            # the shoulder gets additional position lead, within
                            # the same 24-tick envelope as the loaded lift.
                            led=(24,led[1])
                            self.emit('transport_shoulder_recovery',actual=measured,target=end,
                                      previous_command=last,cube_tilt_deg=round(recovery_edge['tilt'],2))
                            last_progress=time.monotonic()
                            deadline=max(deadline,last_progress+3.5)
                            continue
                    if (paced and transport_trim is None and abs(remaining[0])<=4.
                            and abs(remaining[1])<=6. and best>0):
                        retry=self.transport_endpoint_trim(start,end,a,last,fixed)
                        if retry is not None:
                            measured,transport_trim=retry
                            self.emit('transport_endpoint_correction',actual=measured,target=end,
                                      previous_command=last,takeup_ticks=transport_trim,
                                      remaining_height_mm=round(float(remaining[1]),2))
                            last_progress=time.monotonic()
                            stable=0
                            deadline=max(deadline,last_progress+3.5)
                            # Repeat all path, grip and load checks on a new
                            # encoder sample before issuing the correction.
                            continue
                    if (before_travel_height and paced and transport_trim is not None and
                            last is not None and np.max(np.abs(remaining))<=4.):
                        # Only hand off inside the transport corridor. The
                        # next leg reads both encoders again after freeze.
                        feedback=self.stationary_transport_feedback(a,last,fixed,measure_edge=True)
                        if feedback is not None:
                            measured,edge=feedback
                            x,z=tip(self.model,measured)
                            if (ok(measured) and 105.<=x<=185. and 80.<=z<=132. and
                                    abs(x-end_x)<=4. and abs(z-end_z)<=4. and
                                    max(abs(v-g) for v,g in zip(measured,end))<=12):
                                if recovery_edge is not None and (abs(edge['tilt']-recovery_edge['tilt'])>7 or
                                        fixed[2]==recovery_edge['camera_tick'] and abs(edge['cx']-recovery_edge['cx'])>22):
                                    raise Stop('CARGO_ATTITUDE','운반을 이어가기 전에 큐브 기울기가 달라졌습니다.')
                                if recovery_edge is None:
                                    self.held['transport_edge']=dict(edge,camera_tick=fixed[2])
                                self.emit('transport_continue_from_measured',actual=measured,target=end,
                                          remaining_radial_mm=round(end_x-x,2),remaining_height_mm=round(end_z-z,2),
                                          cube_tilt_deg=round(edge['tilt'],2))
                                return measured
                    self.emit('arm_stall',start=start,target=end,actual=a,command=last,
                              remaining_radial_mm=round(float(remaining[0]),2),
                              remaining_height_mm=round(float(remaining[1]),2))
                    reason=('팔은 움직였지만 목표까지 남은 거리가 줄지 않았습니다.' if best>0 else
                            '팔 관절이 목표 쪽으로 움직이지 않았습니다.')
                    raise Stop('ARM_STALLED',reason)
                if reached:
                    stable+=1
                    if stable>=3:
                        if transport_trim is not None:
                            self.emit('transport_endpoint_verified',actual=a,target=end)
                        return a
                else:
                    stable=0
                if paced:
                    commands=transport_goals(start,end,a,led,transport_trim)
                else:
                    commands=[]
                    lead_choices=(35,27,23,16,10,6) if boost else (23,16,10,6)
                    if level_reach:
                        # On a horizontal move, either axis alone can cross
                        # the height boundary before its partner responds.
                        lead_choices+=(4,3,2,1)
                    for k in (min(d,index+n) for n in lead_choices):
                        g=tuple(int(np.clip(pts[k][j],a[j]-led[j],a[j]+led[j])) for j in (0,1))
                        if k==d:
                            extra=tuple(int(np.clip(end[j]+(6 if end[j]>a[j] else -6),
                                                    a[j]-led[j],a[j]+led[j]))
                                        if abs(end[j]-a[j])>5 else end[j] for j in (0,1))
                            if (contact_precision and not gripped and not reached and
                                    time.monotonic()-last_progress>.45 and max(abs(v-w) for v,w in zip(end,a))<=5):
                                # A short position lead takes up joint play; actual
                                # endpoint and the full asynchronous path stay checked.
                                lead=tuple(v+int(np.sign(v-w))*2 for v,w in zip(end,a))
                                offset=np.abs(np.asarray(tip(self.model,lead))-endpoint)
                                if offset[0]<=1.5 and offset[1]<=1.3:
                                    commands.append(lead)
                            commands.append(extra)
                        commands.extend((g,(g[0],a[1]),(a[0],g[1])))
                    if far_proof or (extended and tip(self.model,start)[0]>178. and end[0]<start[0]):
                        # Prefer a smaller paired setpoint to a large single-axis
                        # setpoint when only the latter leaves the radial corridor.
                        # If the elbow acting alone would dip too low, keep the
                        # checked shoulder lead and shorten only the elbow lead.
                        # The next cycle replans from both measured encoders.
                        paired=[]
                        for ss,ee in commands:
                            if ss<a[0] and ee<a[1]:
                                paired.append((ss,ee))
                                paired.extend((ss,a[1]-step) for step in (14,10,7,4)
                                              if ee<a[1]-step)
                        commands=paired+commands
                for s,e in commands:
                    if recovery_bounds is not None and e<a[1]:
                        shoulder_fraction=(start[0]-a[0])/(start[0]-end[0])
                        if start[1]-a[1]-shoulder_fraction*(start[1]-end[1])>=3:
                            e=a[1]
                    if (s,e)==a or not all(ok(r) for r in ((s,a[1]),(a[0],e),(s,e))):
                        continue
                    if any(not self.bounds[j][0]<=v<=self.bounds[j][1] or
                           clip_arm_goal(j,a[j-2],v,a[3-j],p[4])[0]!=v for j,v in ((2,s),(3,e))):
                        continue
                    # Keep the selected command long enough to break static
                    # friction; do not alternate two nearly identical goals.
                    if (s,e)!=last:
                        self.used.update((2,3))
                        seen=True
                        try:
                            self.executor.grouped_arm_goal({2:s,3:e})
                        except RuntimeError as err:
                            if (str(err)!='Goal register was not confirmed' or readback_retry or
                                    not (seat_raise or seat_precision or warehouse_raise or far_proof or angled_warehouse_lift or proof_raise or
                                         ((gripped or empty_recovery) and self.single_cube_recipe is not None))):
                                raise
                            readback_retry=True
                            self.cancel.wait(.04)
                            feedback=self.guard(force=True)
                            ns,ne=feedback[1:3]
                            if (max(abs(feedback[j]-fixed[k]) for k,j in enumerate((0,3,4)))>3 or
                                    not all(ok(v) for v in ((ns,ne),(s,ne),(ns,e),(s,e)))):
                                raise
                            if gripped:
                                self.check_hold()
                            actual_goals=tuple(self.bus.read2(i,42) for i in (2,3))
                            self.emit('servo_goal_recheck',requested=(s,e),reported=actual_goals)
                            if actual_goals!=(s,e):
                                if any(clip_arm_goal(i,feedback[i-1],g,feedback[4-i],feedback[4])[0]!=g
                                       for i,g in ((2,s),(3,e))):
                                    raise
                                self.executor.grouped_arm_goal({2:s,3:e})
                        last=(s,e);seen=True
                    break
                self.cancel.wait(.043)
            raise Stop('ARM_DEADLINE','팔 이동의 시간 한도를 넘겼습니다.')
        finally:
            if seen:
                self.freeze((2,3))
            for j,v in old.items():
                if 1<=v<=1500:
                    self.bus.write2(j,46,v)

    def arm_descent(self,q0,end,radial,vertical,gripped,seat_precision,monitor=None,
                    floor_pick_entry=False,contact_precision=False):
        """Lower under feedback; a sync-write packet alone does not align motion."""
        from arm_limits import clip_arm_goal
        start=q0[1:3]
        fixed=(q0[0],q0[3],q0[4])
        endpoint=np.asarray(tip(self.model,end))
        _, start_z=tip(self.model,start)
        # This is a handoff to a visual correction, not a declaration that
        # the jaws reached their final position. Never use it to seat cargo.
        far_entry=(seat_precision and 174.<=endpoint[0]<=197. and 955<=q0[0]<=975)
        visual_entry=(floor_pick_entry and not gripped and (not seat_precision or far_entry) and
                      self.held is None and self.region=='warehouse' and
                      925<=q0[0]<=984 and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and 611<=q0[4]<=646 and
                      51.<=start_z<=65. and (143.<=endpoint[0]<=176. or far_entry) and
                      34.<=endpoint[1]<=37. and vertical[0]>=31. and
                      radial[1]<=endpoint[0]+7.)
        empty_overhead=(not gripped and getattr(self,'adaptive_warehouse_jaws',False)
                        and self.region=='warehouse' and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                        and 54.<=start_z<=70. and endpoint[1]<=40.
                        and 140.<=endpoint[0]<=169. and radial[1]<=endpoint[0]+8.)
        far_pair=(not gripped and self.held is None and self.region=='warehouse' and
                  getattr(self,'adaptive_warehouse_jaws',False) and 955<=q0[0]<=975 and
                  611<=q0[4]<=646 and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                  174.<=endpoint[0]<=197. and 34.<=endpoint[1]<=75.)
        overhead_enabled=False
        def ok(a):
            try:
                x,z=tip(self.model,a)
            except ValueError:
                return False
            hi=radial[1]
            if overhead_enabled and z>=51.:
                hi=min(182.,hi+5.)
            return radial[0]<=x<=hi and vertical[0]<=z<=vertical[1]
        speeds={j:self.bus.read2(j,46) for j in (2,3)}
        now=time.monotonic()
        deadline=now+min(26.,8.+.12*max(end[0]-start[0],end[1]-start[1]))
        best=-float('inf')
        progress_at=now
        last_picture=-100.
        last=None
        last_report=None
        stable=0
        visual_stable=0
        retries=0
        balance=None
        balance_attempts=0
        path_start=start
        touched=False
        self.emit('arm_descent_started',start=start,target=end,radial=radial,vertical=vertical,far_paired=far_pair)
        try:
            self.bus.write2(2,46,37)
            self.bus.write2(3,46,56)
            while time.monotonic()<deadline:
                p=self.guard()
                a=p[1:3]
                if max(abs(p[j]-fixed[k]) for k,j in enumerate((0,3,4)))>3 or not ok(a):
                    self.emit('arm_tracking_stop',actual=p,start=start,target=end,
                              fixed=fixed,radial=radial,vertical=vertical,command=last)
                    raise Stop('ARM_TRACKING','하강 중 팔이 확인한 경로를 벗어났습니다.')
                if monitor is not None:
                    monitor(p)
                now=time.monotonic()
                if gripped:
                    self.check_hold()
                    if now-last_picture>.5:
                        self.ensure_visible(high=False)
                        last_picture=now
                tip_delta=np.asarray(tip(self.model,a))-endpoint
                delta=np.abs(tip_delta)
                ticks_error=max(abs(v-g) for v,g in zip(a,end))
                reached=(ticks_error<=7 and delta[0]<=(.7 if contact_precision else 1.7 if seat_precision else 2.1)
                         and delta[1]<=(.65 if contact_precision else 1.5 if seat_precision else 2.0))
                if (far_pair and now-progress_at>2.2 and 51.<=endpoint[1]<=75. and not contact_precision and
                        ticks_error<=8 and delta[0]<=3.2 and delta[1]<=3.2 and
                        tip(self.model,a)[1]>=49. and (self.bus.read2(4,60)&1023)<=85):
                    # This waypoint remains above the cube. The following
                    # leg checks its entire path from these actual encoders.
                    reached=True
                stable=stable+1 if reached else 0
                if stable>=3:
                    self.emit('arm_descent_verified',start=start,target=end,actual=a)
                    return a
                in_visual_entry=(visual_entry and ticks_error<=12
                                 and abs(tip_delta[0])<=2.8 and -.5<=tip_delta[1]<=2.8
                                 and (self.bus.read2(4,60)&1023)<=85)
                visual_stable=visual_stable+1 if in_visual_entry else 0
                if visual_stable>=3:
                    self.emit('arm_descent_visual_entry',target=end,actual=a,
                              remaining_radial_mm=round(float(-tip_delta[0]),2),
                              above_target_mm=round(float(tip_delta[1]),2))
                    return a
                # Report and time actual encoder feedback, not the requested goals.
                progress=min((a[0]-path_start[0])/max(1,end[0]-path_start[0]),
                             (a[1]-path_start[1])/max(1,end[1]-path_start[1]))
                if progress>best+1e-5:
                    best=progress
                    progress_at=now
                def allowed_at(actual,g):
                    if any(not self.bounds[j][0]<=v<=self.bounds[j][1]
                           or clip_arm_goal(j,actual[j-2],v,actual[3-j],p[4])[0]!=v
                           for j,v in zip((2,3),g)):
                        return False
                    # The earlier stop showed shoulder run-on and elbow recoil.
                    # Check corners that include a small real-motion reserve.
                    s,e=actual
                    ss,ee=g
                    s_high=ss+4 if ss>s else s+1
                    e_high=ee+2 if ee>e else e+1
                    return all(ok((u,v)) for u in (s,s_high) for v in (e-2,e_high))

                def allowed(g):
                    return allowed_at(a,g)

                lag=now-progress_at>1.1
                takeup=(lag and not gripped and getattr(self,'adaptive_warehouse_jaws',False)
                        and self.region=='warehouse' and 465<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK)
                def clear_height(pose):
                    try:
                        return 58.<=tip(self.model,pose)[1]<=91.
                    except ValueError:
                        return False

                far_empty_hover=(seat_precision and 174.<=endpoint[0]<=197. and vertical[0]>=31.
                                 and radial[1]<=endpoint[0]+6.)
                recovery_safe=(not gripped and (not seat_precision or far_empty_hover) and not contact_precision and
                               self.held is None and getattr(self,'adaptive_warehouse_jaws',False)
                               and self.region=='warehouse' and 925<=p[0]<=984 and
                               611<=p[4]<=646 and 465<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                               51.<=endpoint[1]<=65. and clear_height(a))
                goal=None
                if balance is not None:
                    phase,origin,requested,until=balance
                    if not recovery_safe or (self.bus.read2(4,60)&1023)>85 or now>until:
                        balance=None
                    elif phase=='shoulder' and a[0]>=requested[0]-2:
                        elbow=(a[0],min(a[1]+13,end[1]))
                        if elbow[1]-a[1]>=11 and allowed(elbow):
                            balance=('elbow',a,elbow,now+1.25)
                            goal=elbow
                            self.emit('arm_descent_rebalance_elbow',actual=a,goal=elbow)
                        else:
                            balance=None
                    elif phase=='elbow' and a[1]-origin[1]>=5:
                        self.emit('arm_descent_rebalanced',actual=a,prior_origin=path_start)
                        path_start=tuple(min(v,g-1) for v,g in zip(a,end))
                        best=0.
                        progress_at=now
                        balance=None
                    elif allowed(requested):
                        goal=requested
                    else:
                        balance=None
                if (balance is None and goal is None and not reached and lag and recovery_safe and
                        balance_attempts<1 and (self.bus.read2(4,60)&1023)<=85):
                    offset=descent_unload_shoulder(a,end,allowed_at,clear_height)
                    if offset is not None:
                        balance_attempts+=1
                        balance=('shoulder',a,offset,now+1.25)
                        goal=offset
                        self.emit('arm_descent_rebalance_shoulder',actual=a,goal=offset)
                if not reached and balance is None and now-progress_at>3.4:
                    self.emit('arm_descent_stalled',start=start,target=end,actual=a,command=last,
                              balance_attempts=balance_attempts)
                    raise Stop('ARM_STALLED','관절을 다시 맞춰도 하강 자세가 확인되지 않았습니다.')
                if (takeup and empty_overhead and not overhead_enabled and
                        a[0]-start[0]<=2 and a[1]-start[1]<=2):
                    # The elbow swings outward while taking up slack. Permit
                    # that small extra arc only well above the cube, while the
                    # fingers are open. Below 51 mm the original range applies.
                    overhead_enabled=True
                    self.emit('arm_descent_overhead_recover',actual=a,radial_limit_mm=min(182.,radial[1]+5.))
                if goal is None and not reached:
                    goal=descent_goal(path_start,end,a,allowed,extra=lag,elbow_takeup=takeup,paired=far_pair)
                if goal is None:
                    goal=a
                if goal[0]==a[0] and goal[1]>a[1] and last_report!='elbow':
                    self.emit('arm_descent_wait',waiting_for='elbow',actual=a)
                    last_report='elbow'
                elif goal[1]==a[1] and goal[0]>a[0] and last_report!='shoulder':
                    self.emit('arm_descent_wait',waiting_for='shoulder',actual=a)
                    last_report='shoulder'
                if goal!=last:
                    if takeup and last is not None and goal[0]==a[0] and goal[1]-a[1]>=10:
                        self.emit('arm_descent_elbow_recover',actual=a,goal=goal)
                    self.used.update((2,3))
                    touched=True
                    try:
                        self.executor.grouped_arm_goal({2:goal[0],3:goal[1]})
                    except RuntimeError as e:
                        if str(e)!='Goal register was not confirmed' or retries:
                            raise
                        retries+=1
                        self.freeze((2,3))
                        last=None
                        self.cancel.wait(.045)
                        continue
                    last=goal
                self.cancel.wait(.038)
            raise Stop('ARM_DEADLINE','하강 중 팔이 확인 시간 안에 목표 위치에 도달하지 못했습니다.')
        finally:
            if touched:
                self.freeze((2,3))
            for j,v in speeds.items():
                if 1<=v<=1500:
                    self.bus.write2(j,46,v)

    def arm_at(self,x,z,radial,vertical,gripped=False,**options):
        return self.arm(solve(self.model,x,z,self.q()[1:3]),radial,vertical,gripped,**options)

    def arm_seat_at(self,x,z,radial,vertical):
        return self.arm(solve(self.model,x,z,self.q()[1:3]),radial,vertical,True,seat_precision=True)

    def to_high(self,hold=None,startup=False):
        q=self.q()
        s,e=q[1:3]
        if at_travel_height(s,e):
            if hold is not None:
                self.ensure_visible(high=True)
            return
        loaded=hold is not None
        transport=dict(transport_raise=True) if loaded else {}
        waypoint=dict(transport_raise=True,before_travel_height=True) if loaded else {}
        x,z=tip(self.model,(s,e))
        near_route=loaded and hold.get('near_pick') and x<=152. and z>=42.
        if x>185:
            if loaded or not (x<=213 and z>=34 and 959<=q[0]<=975 and q[3]>=465):
                raise Stop('NO_TRAVEL_PATH','현재 위치에서 벽을 넘길 수 있는 상승 경로가 없습니다.')
            # Only the known last warehouse pocket may use extended empty
            # recovery. Rise first, then retract before any yaw or drive.
            rg=(171.,214.)
            zg=(33.,99.)
            for xx,zz in ((min(x,207.),max(z+8,51.)),(197.,58.),(183.,65.)):
                self.arm_at(xx,zz,rg,zg)
            x,z=tip(self.model,self.q()[1:3])
        if near_route and z<83.:
            # The nearby cube starts further inward. Lift through one
            # checked corridor instead of imposing a nearly radial stop
            # at 67 mm that leaves no lead for the shoulder under load.
            self.arm_at(max(136.,x),86.,(126.,161.),(max(36.,min(60.,z-4.)),103.),True,**waypoint)
            x,z=tip(self.model,self.q()[1:3])
        if z<(64. if loaded else 61.):
            rr=(min(x-6.,140.),min(185.,x+7.))
            self.arm_at(x-1.5,67.,rr,(max(30.,z-2.5),83.),loaded,**transport)
            x,z=tip(self.model,self.q()[1:3])
        # Near the left wall the first movement above the load is upward,
        # with tightly limited forward reach. Retract only after it clears.
        if z<86. and not (startup and not loaded and x<=164. and z>=81.):
            if startup and not loaded and x>171. and z>=61.:
                # Give both axes room to lead within the warehouse pocket.
                self.arm(solve(self.model,159.,86.,self.q()[1:3]),
                         (120.,198.),(55.,105.),empty_recovery=True)
            else:
                self.arm_at(min(x,159.),86.,(120.,min(185.,x+14.)),
                            (61. if loaded else min(61.,z-1.),100.),loaded,**waypoint)
        if loaded:
            self.axis(5,self.p['marker_tilt'],True)
        self.arm(tuple(self.p['high']),(105.,185.),(80.,132.),loaded,
                 empty_recovery=startup and not loaded,**transport)
        if not at_travel_height(*self.q()[1:3]):
            raise Stop('TRAVEL_HEIGHT','실측 운반 높이까지 올라가지 않았습니다.')

    def check_hold(self):
        q=self.q()
        if (self.held is None or abs(q[3]-self.held['tick'])>3 or self.bus.read2(4,42)!=392
                or not 108<=self.bus.read2(4,60)&1023<=218):
            raise Stop('HOLD_CHANGED','운반 중 집게 폭이나 압력이 변했습니다.')
        return q

    def ensure_visible(self,high):
        f,a=self.fresh()
        b=vis.cargo(a,high)
        if b is None and not high:
            b=vis.cargo(a,True)
        if (b is None and not high and self.region=='warehouse' and self.single_cube_recipe is not None
                and self.single_cube_recipe.get('mode') in ('stack','stack_third') and self.held is not None):
            self.check_hold()
            b=vis.warehouse_occluded_cargo(a)
        if b is None:
            raise Stop('CUBE_NOT_VISIBLE','새 영상에서 집게에 든 큐브가 확인되지 않았습니다.')
        return b

    def axis(self,id,target,holding=False):
        q=self.guard(force=True)
        if id==1 and not at_travel_height(*q[1:3]):
            raise Stop('TRAVEL_HEIGHT','벽 넘김 높이에서만 팔을 돌릴 수 있습니다.')
        if holding:
            self.check_hold()
        if abs(q[id-1]-target)<=4:
            return
        self.used.add(id)
        g={1:q[0],5:q[4]}
        g[id]=target
        def watch():
            r=self.guard()
            if max(abs(r[j]-q[j]) for j in (1,2))>3:
                raise Stop('ARM_TRACKING','카메라 조정 중 팔 높이가 바뀌었습니다.')
            if holding:
                self.check_hold()
        self.cam._prepare((id,),[('loading_station',g)],speed=113 if id==1 else 92)
        self.cam.move('loading_station',g,(id,),monitor=watch,rate_deg_s=15 if id==1 else 18)
        if holding and id==1:
            self.ensure_visible(True)

    def pulse(self,sign,error,left,holding=False,precision=False,stationary_samples=0,trim_duration=None):
        q=self.guard(force=True)
        if not at_travel_height(*q[1:3]):
            raise Stop('TRAVEL_HEIGHT','바퀴를 움직이기 전에 팔을 올려야 합니다.')
        if holding:
            self.check_hold()
        if trim_duration is not None and (left or holding or self.region!='warehouse'
                                          or not .05<=trim_duration<=.10):
            raise Stop('WHEEL_TIMING','짧은 차체 보정 범위를 벗어났습니다.')
        if self.drive is None:
            self.drive=load_robot()
        step=.43 if error>75 else .32 if error>32 else .21 if error>15 else .15
        speed=.22 if error>23 else .20
        if precision:
            step=.095 if error<=11 else .135 if error<=18 else step
            speed=.22
        if stationary_samples and precision and not left and not holding:
            # A 95 ms command can be consumed by track take-up. Give it a
            # little more time only after the same target has not moved.
            step=max(step,.135 if stationary_samples==1 else .17)
        if trim_duration is not None:
            step=float(trim_duration)
        start=time.monotonic()
        try:
            self.drive.set_motors(sign*speed,sign*speed)
            self.cancel.wait(max(0.,start+step-time.monotonic()))
        finally:
            self.drive.stop()
        if time.monotonic()-start>step+.095:
            raise Stop('WHEEL_TIMING','바퀴 정지 응답이 늦었습니다.')
        self.cancel.wait(.18)
        self.guard(force=True)
        if self.region=='warehouse' and not left and not holding:
            self.last_warehouse_align_sign=sign

    def profile(self,slot):
        return self.p['zones'][str(slot.zone)]

    def view(self,location,hold=None):
        self.region=location
        self.drive_time=0.
        self.last_pad=None
        self.wing_verified=False
        carrying=hold is not None
        if location=='warehouse':
            if abs(self.q()[0]-self.p['warehouse_pan'])>4:
                self.axis(5,self.p['marker_tilt'],carrying)
                self.axis(1,self.p['warehouse_pan'],carrying)
            self.axis(5,self.p['warehouse_tilt'],carrying)
            confirm=getattr(self,'confirm_warehouse_view',None)
            if confirm is not None:
                confirm()
        else:
            self.axis(5,self.p['marker_tilt'],carrying)
            p=self.profile(location)
            third=location==Slot(1,3) and self.single_cube_recipe is not None and self.single_cube_recipe.get('mode')=='stack_third'
            pan=(self.p['single_cube_recipes']['1:2']['approved_reference']['camera_pan_tick'] if third else
                 self.p['single_cube_recipes']['1:1']['floor_reference']['camera_pan_tick']
                 if location==Slot(1,2) and self.single_cube_recipe is not None and
                 self.single_cube_recipe.get('mode')=='stack' else p['pan'])
            self.axis(1,pan,carrying)
            if self.resume_floor_pending and carrying and location==Slot(1,1):
                # This checkpoint is admitted only at the measured floor
                # angle after the zone-1 marker pass already completed.
                self.resume_floor_pending=False
            else:
                try:
                    self.align_slot(location.zone,carrying)
                except Stop as e:
                    if not third or e.code not in ('VISION_UNSTABLE','BAY_NOT_VISIBLE'):
                        raise
                    self.emit('stack3_marker_partial',reason=str(e))
            self.axis(5,self.p['floor_tilt'],carrying)
            try:
                if not third:self.align_pad(location,carrying)
            except Stop as e:
                if not (e.code=='VISION_UNSTABLE' and location==Slot(1,2) and
                        self.single_cube_recipe is not None and self.single_cube_recipe.get('mode')=='stack'):
                    raise
                from stack_zone1 import auto_support_alignment
                auto_support_alignment(self)
        self.emit('view_ready', location=location)

    def align_slot(self,zone,holding):
        # A distant bay may not be in frame. Follow a positively identified
        # adjacent lane toward the requested lane; do not drive if no lane is known.
        carry=self.held is not None and holding
        previous=None
        stalled=0
        for _ in range(30):
            def detect(a):
                marks,lanes=vis.slot_lanes(a)
                if zone in marks:
                    pick=marks[zone];z=zone
                elif marks:
                    z=min(marks,key=lambda m:abs(m-zone));pick=marks[z]
                elif previous is not None:
                    z=previous['z']
                    options=[d for d in lanes if abs(d['x']-previous['cx'])<47
                             and abs(d['y']-previous['y'])<=13 and .62<=d['w']/previous['w']<=1.5]
                    if len(options)!=1:
                        return None
                    pick=options[0]
                else:
                    return None
                if carry and vis.cargo(a,True) is None:
                    raise Stop('CUBE_NOT_VISIBLE','주행 중 집게에 든 물체가 보이지 않습니다.')
                return dict(cx=pick['x'],bottom=pick['y'],y=pick['y'],w=pick['w'],z=z)
            _,_,v=self.stable(detect)
            if previous is not None and previous['z']==v['z']:
                signed=(previous['cx']-v['cx'])*sign
                if not -7<=signed<=57:
                    raise Stop('BASE_TRACKING','적재 유도선이 예상한 방향과 다르게 움직였습니다.')
                stalled=stalled+1 if signed<1.8 else 0
                if stalled>=3:
                    raise Stop('BASE_STALL','차체가 유도선을 따라 움직이지 않습니다.')
            goal=self.p['zones'][str(zone)]['guide_x'] if v['z']==zone else (543. if zone<v['z'] else 104.)
            error=v['cx']-goal
            if abs(error)<=6. and v['z']==zone:
                return
            if abs(error)<=8. and v['z']!=zone:
                raise Stop('BAY_NOT_VISIBLE','인접 유도선은 확인했지만 요청한 적재 구역을 확인하지 못했습니다.')
            sign=1 if error>0 else -1
            self.pulse(sign,abs(error),True,holding)
            previous=v
        raise Stop('BASE_LIMIT','확인된 적재 구역 이동 범위 안에서 정렬하지 못했습니다.')

    def align_pad(self,slot,holding):
        p=self.profile(slot)
        before=None
        stagnant=0
        for _ in range(7):
            def detect(a):
                guide=vis.floor_guide_shift(a,p['pad'])
                anchors=vis.register(self.refs[slot.zone],a,p['anchors'])
                if guide is not None and anchors is not None and np.any(np.abs(guide-anchors)>[7.,5.]):
                    raise Stop('PAD_GUIDE_CONFLICT','바닥 유도선과 벽 기준점이 같은 위치를 가리키지 않습니다.')
                shift=guide if guide is not None else anchors
                return None if shift is None else dict(cx=float(shift[0]),bottom=float(shift[1]),
                                                       guide=guide is not None,anchors=anchors)
            f,a,d=self.stable(detect,(3.,3.))
            delta=d['cx']
            if abs(delta)<=5.:
                self.last_pad=vis.Pad(self.cfg['camera'],np.asarray(p['pad'])+[delta,d['bottom']])
                self.pad_shift=np.array([delta,d['bottom']])
                self.pad_reference=a
                self.pad_anchor_reference=d['anchors']
                self.pad_patches=vis.floor_guard_patches(a,np.asarray(p['pad'])+self.pad_shift)
                self.pad_wings=vis.floor_wing_patches(a,np.asarray(p['pad'])+self.pad_shift)
                self.emit('pad_aligned',slot=slot,mode='floor_guide' if d['guide'] else 'anchors',
                          shift_px=self.pad_shift.tolist(),image=self.capture(
                              'pad-zone{}-{}'.format(slot.zone,self.sequence),f))
                return
            if before is not None:
                if (before-delta)*np.sign(before)<-2.5:
                    raise Stop('PAD_ALIGNMENT','적재장 바닥선이 예상한 방향과 다르게 움직였습니다.')
                stagnant=stagnant+1 if abs(delta)>=abs(before)-1. else 0
                if stagnant>=3:
                    raise Stop('PAD_ALIGNMENT','바닥 위치의 미세 정렬이 진행되지 않았습니다.')
            before=delta
            self.emit('pad_adjust',slot=slot,shift_px=round(delta,1))
            self.pulse(1 if delta>0 else -1,abs(delta),True,holding,precision=True)
        raise Stop('PAD_ALIGNMENT','적재판이 기준 위치에 맞지 않았습니다.')

    def confirm_pad(self,slot,a,allow_unknown=False):
        p=self.profile(slot)
        wings=vis.floor_wing_shift(self.pad_reference,a,self.pad_wings)
        if wings is not None:
            if np.max(np.abs(wings))<=3.5:
                if not self.wing_verified:
                    self.emit('pad_wings_verified',slot=slot,shift_px=wings.tolist())
                    self.wing_verified=True
                return True
            raise Stop('WALL_SHIFT','적재판 양옆 기준점이 함께 움직였습니다.')
        fixed=vis.register(self.refs[slot.zone],a,p['anchors'],radius=14)
        baseline=self.pad_anchor_reference
        if fixed is not None and baseline is not None:
            if np.max(np.abs(fixed-baseline))<=3.5:
                return True
            raise Stop('WALL_SHIFT','벽과 적재판 기준점이 움직였습니다.')
        moved=vis.floor_guard_shift(self.pad_reference,a,self.pad_patches)
        if moved is not None:
            if np.max(np.abs(moved))<=3.5:
                return True
            raise Stop('WALL_SHIFT','벽과 적재판 기준점이 움직였습니다.')
        d=vis.floor_guide_shift(a,p['pad'])
        if d is not None and np.max(np.abs(d-self.pad_shift))<=3.5 and (
                vis.floor_guard_agrees_with_visible_guide(
                    self.pad_reference,a,self.pad_patches,d-self.pad_shift)):
            return True
        if slot==ZONE2_FLOOR:
            # A change of shadow can hide the saved patches. Match each
            # side independently against this run's pre-descent image.
            anchors=p['anchors']
            left,right=(vis._anchor_matches(self.pad_reference,a,side,12)
                        for side in (anchors[:2],anchors[2:]))
            pairs=[(u,v) for u in left for v in right if min(u[2],v[2])>=.81
                   and max(abs(u[j]-v[j]) for j in (0,1))<=2]
            if pairs:
                if all(max(abs(u[0]),abs(u[1]),abs(v[0]),abs(v[1]))<=3 for u,v in pairs):
                    return True
                raise Stop('WALL_SHIFT','적재판 양옆 기준점이 정렬 뒤 움직였습니다.')
        if self.single_cube_recipe is not None and slot.zone==1:
            edge=vis.zone1_board_edge_shift(self.pad_reference,a,np.asarray(p['pad'])+self.pad_shift)
            if edge is not None:
                if np.max(np.abs(edge))<=3.5:
                    return True
                raise Stop('WALL_SHIFT','1번 적재판 양쪽 모서리가 움직였습니다.')
        if allow_unknown:
            return False
        raise Stop('WALL_SHIFT','벽과 적재판 기준점이 고정됐는지 확인할 수 없습니다.')

    def warehouse_sample(self,a,full=False):
        geom=vis.warehouse(a,self.wref)
        if geom is None or (full and not geom[2]):
            return []
        return vis.warehouse_objects(a,geom)

    def check_destination(self,slot):
        # The single-bay diagnostic retains its independent preflight.
        self.view(slot)
        _,a=self.fresh()
        b=self.slot_box(a,slot,allow_absent=True,level_check=False)
        if (slot.level==1 and b is not None) or (slot.level==2 and b is None):
            raise Stop('INITIAL_LAYOUT','적재 구역의 시작 층이 요청과 맞지 않습니다.')

    def reframe_warehouse(self):
        """Recover only the observed left-clipped warehouse, without blind drive."""
        previous=None
        slow=0
        for _ in range(15):
            def observe(a):
                boxes=self.warehouse_sample(a)
                corner=vis.warehouse_right_corner(a)
                ready=bool(boxes and (not boxes[0]['clipped'] or too_close_for_pick(self.p,boxes[0])))
                if corner is None and previous is not None and 'side_slope' in previous:
                    corner=vis.warehouse_track_leg(a,dict(previous,side=1),1)
                if corner is not None:
                    return dict(corner,corner=True,red=ready)
                if ready:
                    return dict(boxes[0],corner=False,red=True)
                return None
            try:
                _,_,v=self.stable(observe)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':
                    raise
                raise Stop('WAREHOUSE_NOT_VISIBLE','창고에서 큐브나 확인 가능한 테이프 모서리가 보이지 않습니다.') from e
            if previous is None:
                if v['red']:
                    return
                if not v['corner'] or v['cx']>249:
                    break
            elif v['corner']:
                dx=v['cx']-previous['cx']
                if not -5.<=dx<=54. or abs(v['bottom']-previous['bottom'])>12.:
                    raise Stop('WAREHOUSE_REFRAME_TRACKING','창고 모서리가 예상한 방향으로 움직이지 않았습니다.')
                slow=slow+1 if dx<1.8 else 0
                if slow>=3:
                    raise Stop('BASE_STALL','창고 모서리를 따라 차체가 이동하지 않았습니다.')
            if v['red']:
                return
            if not v['corner'] or v['cx']>370:
                break
            self.emit('warehouse_reframe',right_edge_px=round(v['cx'],1))
            self.pulse(1,40.,False)
            previous=v
        raise Stop('WAREHOUSE_CUBES_NOT_VISIBLE','확인된 창고 범위에서 빨간 큐브가 보이지 않습니다.')

    def survey_warehouse(self,count):
        """Center the taped area, not any one cube, until the inventory is visible."""
        previous=None
        sign=None
        stall=0
        for _ in range(18):
            def observe(a):
                boxes=self.warehouse_sample(a,full=True)
                visible=vis.red_boxes(a)
                possible=self.warehouse_sample(a) if not boxes else boxes
                if possible and too_close_for_pick(self.p,possible[0]):
                    # One centered foreground cube is already identified.
                    # A side cube may be clipped at this pose, so confirm each
                    # remaining target during its own trip.
                    return dict(possible[0],ready=True,count=len(visible),inventory_full=False)
                if len(boxes)>=count and not any(b['clipped'] for b in boxes[:count]):
                    return dict(boxes[0],ready=True,count=len(boxes),inventory_full=True)
                corners={i:vis.warehouse_corner(a,i) for i in (0,1)}
                if previous is not None and corners[previous['side']] is None:
                    corners[previous['side']]=vis.warehouse_track_leg(a,previous,sign)
                # Correct either clipped side from a physically observed
                # corner, without treating a cube's shadow as an edge.
                choices={}
                if corners[0] is not None and corners[0]['cx']>125.:
                    choices[0]=112.
                if corners[1] is not None and corners[1]['cx']<362.:
                    choices[1]=396.
                if choices:
                    k=max(choices,key=lambda i:abs(choices[i]-corners[i]['cx']))
                    return dict(corners[k],ready=False,side=k,goal=choices[k],
                                seen=len(visible))
                return None
            try:
                f,a,v=self.stable(observe)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':
                    raise
                raise Stop('WAREHOUSE_INVENTORY','창고 테두리 안에서 빨간 큐브 세 개를 확인하지 못했습니다.') from e
            if v['ready']:
                return f,a,v
            if previous is not None:
                if v['side']!=previous['side']:
                    raise Stop('WAREHOUSE_INVENTORY','창고를 한 방향으로 정렬한 뒤에도 큐브 세 개가 확인되지 않았습니다.')
                dx=(v['cx']-previous['cx'])*sign
                if not -5.<=dx<=56. or abs(v['bottom']-previous['bottom'])>13.:
                    raise Stop('WAREHOUSE_REFRAME_TRACKING','창고 테이프가 예상한 방향과 다르게 움직였습니다.')
                stall=stall+1 if dx<1.8 else 0
                if stall>=3:
                    raise Stop('BASE_STALL','창고 모서리를 따라 차체가 이동하지 않았습니다.')
            error=v['goal']-v['cx']
            sign=1 if error>0 else -1
            self.emit('warehouse_survey_align',side='left' if v['side']==0 else 'right',
                      edge_px=round(v['cx'],1),red_regions=v['seen'])
            self.pulse(sign,abs(error),False)
            previous=v
        raise Stop('WAREHOUSE_INVENTORY','확인된 창고 범위에서 빨간 큐브 세 개가 보이지 않습니다.')

    def select_taught_warehouse_cube(self):
        """Get to the taught sight line before committing to one red cube."""
        previous=None
        for _ in range(15):
            def measure(a):
                # A cube already placed at the taught pick center needs no
                # warehouse-edge search. Check its own isolated silhouette.
                centered=[b for b in vis.red_boxes(a)
                          if abs(b['cx']-331.)<=13 and not b['clipped'] and
                          69<=b['width']<=148 and 72<=b['height']<=179 and
                          self.p['pickup_bands'][0][0]<=b['bottom']<=352]
                if len(centered)==1:
                    return dict(centered[0],candidate=True)
                geom=vis.warehouse(a,self.wref)
                if (self.single_cube_recipe is not None and self.single_cube_recipe.get('mode')=='stack_third'
                        and geom is not None and geom[2]):
                    far=[b for b in vis.warehouse_objects(a,geom) if not b['clipped'] and
                         208<=b['bottom']<245 and abs(b['cx']-331.)<=13 and 72<=b['width']<=106 and
                         83<=b['height']<=120]
                    if len(far)==1:
                        return dict(far[0],candidate=True)
                right=vis.warehouse_right_corner(a)
                if right is None and geom is not None and geom[2]:
                    right=dict(cx=float(geom[0][1,0]),bottom=float(geom[0][1,1]))
                if right is None and previous is not None and 'side_slope' in previous:
                    right=vis.warehouse_track_leg(a,dict(previous,side=1),1)
                if right is None:
                    return None
                boxes=[b for b in vis.warehouse_objects(a,geom)
                       if 66<=b['width']<=151 and 68<=b['height']<=178 and
                       not b['clipped'] and b['bottom']>=247 and 116<=b['cx']<=529]
                if boxes and (right['cx']>=273. or abs(boxes[0]['cx']-331.)<18.):
                    return dict(boxes[0],candidate=True)
                return dict(right,candidate=False)
            _,_,v=self.stable(measure)
            if v['candidate']:
                return v
            if previous is not None and not -5.<=v['cx']-previous['cx']<=57.:
                raise Stop('WAREHOUSE_REFRAME_TRACKING','창고 테이프가 예상과 다르게 움직였습니다.')
            if v['cx']>=410.:
                break
            self.emit('warehouse_find_single',right_edge_px=round(v['cx'],1))
            self.pulse(1,85. if v['cx']<273. else 39.,False)
            previous=v
        raise Stop('NO_REACHABLE_CUBE','정해진 창고 범위에서 분리되어 보이는 빨간 큐브를 확인하지 못했습니다.')

    def warehouse_tracking_boxes(self,frame):
        return vis.red_boxes(frame)

    def same_warehouse_tracking_target(self,prior,box):
        return (abs(box['cx']-prior['cx'])<=56 and abs(box['bottom']-prior['bottom'])<=19
                and .58<=box['width']/prior['width']<=1.53)

    def frame_close_warehouse_target(self,f,a,box):
        return self.frame_near(box)

    def align_pick(self,initial=None):
        prior=initial
        range_only=bool(initial and initial.get('alignment_only'))
        sign=None
        stall=0
        tolerance=getattr(self,'warehouse_alignment_tolerance_px',10.)
        for _ in range(12 if range_only else 24):
            def measure(a):
                # After an independently identified target, keep tracking its
                # red silhouette rather than letting a new edge fit swap it.
                rows=self.warehouse_tracking_boxes(a) if prior is not None else self.warehouse_sample(a)
                if prior is not None:
                    rows=[b for b in rows if self.same_warehouse_tracking_target(prior,b)]
                    if len(rows)!=1:
                        return None
                if not rows:
                    return None
                return dict(rows[0])
            try:
                f,a,b=self.stable(measure,(4,4))
            except Stop as e:
                if (e.code=='VISION_UNSTABLE' and prior is not None and
                        getattr(self,'recover_pick_target',False)):
                    # pulse() stopped the wheels before the stationary image
                    # check. Report the last identity without restarting motors.
                    raise PickTargetLost(prior,sign) from e
                raise
            if sign is not None:
                move=(b['cx']-prior['cx'])*sign
                if not -6<=move<=58:
                    raise Stop('BASE_TRACKING','선택한 창고 큐브가 예상과 다르게 이동했습니다.')
                stall=stall+1 if move<1.8 else 0
                if stall>=3:
                    raise Stop('BASE_STALL','창고에서 차체 정렬이 진행되지 않았습니다.')
            if too_close_for_pick(self.p,b) and (tolerance>=10. or abs(b['cx']-331.)<=tolerance):
                return self.frame_close_warehouse_target(f,a,b)
            if not b['clipped'] and abs(b['cx']-331.)<=tolerance:
                if range_only and b['bottom']<208:
                    raise Stop('OUT_OF_REACH','차체를 맞춘 뒤에도 큐브가 팔의 도달 범위 밖에 있습니다.')
                return f,a,b
            if range_only and b['bottom']<219:
                if not self.warehouse_range_alignment_possible(a,b):
                    raise Stop('OUT_OF_REACH','같은 큐브를 다시 측정했지만 차체 이동으로 도달할 위치가 확인되지 않았습니다.')
            elif not b['clipped'] and not b.get('occluded') and 190<=b['cx']<=466 and b['bottom']<219:
                raise Stop('OUT_OF_REACH','영상에서 먼 큐브로 확인돼 팔이나 집게를 움직이지 않았습니다.')
            error=331-b['cx']
            sign=1 if error>0 else -1
            self.emit('warehouse_align',target_px=[round(b['cx'],1),b['bottom']],
                      clipped=b['clipped'])
            if tolerance<10. and abs(error)<=20.:
                if stall and getattr(self,'recover_pick_target',False):
                    self.emit('warehouse_base_recover', stationary_samples=stall,
                              error_px=round(error,1), measured_step_px=round(move,1))
                    self.pulse(sign,abs(error),False,precision=True,stationary_samples=stall)
                else:
                    self.pulse(sign,abs(error),False,precision=True)
            else:
                self.pulse(sign,min(62.,abs(error)) if range_only else abs(error),False)
            prior=b
        raise Stop('ALIGN_PICK','선택한 큐브를 집게 가운데에 맞추지 못했습니다.')

    def align_taught_cube_face(self,f,a,b):
        """One empty-arm yaw correction, then reacquire the same cube."""
        if 'near_tilt' in b:
            return f,a,b
        q=self.guard(force=True)
        yaw=vis.warehouse_yaw(a,b,self.cfg['camera'],q[4])
        if yaw is not None and 611<=q[4]<=627 and 245<=b['bottom']<=282:
            floor=vis.warehouse_floor_front(a,b,self.cfg['camera'],q[4],yaw)
            if floor is not None:
                yaw=math.degrees(floor[1])
        if yaw is None or abs(yaw)<=getattr(self,'warehouse_face_trigger_deg',10.) or abs(yaw)>23.:
            return f,a,b
        if not (at_travel_height(*q[1:3]) and 963<=q[0]<=976 and 611<=q[4]<=628 and
                q[3]>=465 and not b['clipped'] and
                245<=b['bottom']<=getattr(self,'warehouse_face_bottom_limit_px',330)):
            return f,a,b
        goal=int(np.clip(q[0]+round(yaw*3.2),933,984))
        if abs(goal-q[0])<10:
            return f,a,b
        self.emit('warehouse_face_alignment',measured_yaw_deg=round(yaw,1),new_pan_tick=goal)
        self.axis(1,goal)
        actual=self.guard(force=True)
        expected=1 if goal<q[0] else -1
        def same(a2):
            rows=[v for v in self.warehouse_tracking_boxes(a2) if (not v['clipped'] and
                  7.<expected*(v['cx']-b['cx'])<125. and
                  abs(v['bottom']-b['bottom'])<=31 and .72<=v['width']/b['width']<=1.31)]
            return rows[0] if len(rows)==1 else None
        try:
            _,_,matched=self.stable(same)
        except Stop as e:
            if e.code=='VISION_UNSTABLE' and getattr(self,'recover_pick_target',False):
                raise PickTargetLost(b,None) from e
            raise
        if abs(actual[0]-goal)<=6:
            self.verified_warehouse_face_pan=actual[0]
        return self.align_pick(initial=matched)

    def can_frame_near(self,q):
        return (at_travel_height(*q[1:3]) and 965<=q[0]<=975 and
                abs(q[4]-self.p['warehouse_tilt'])<=9 and 465<=q[3]<=490)

    def warehouse_near_measure(self,frame,box,tilt):
        return near_pick_reach(self.p,frame,box,self.cfg['camera'],tilt)

    def frame_near(self,original):
        q=self.guard(force=True)
        if not self.can_frame_near(q):
            raise Stop('NEAR_VIEW_POSE','창고에서 빈 팔을 올린 자세로만 근거리 카메라를 조정합니다.')
        for goal in self.p['warehouse_near_tilts']:
            self.axis(5,goal)
            observed=self.q()[4]
            shift=observed-q[4]
            def same(a):
                rows=[b for b in self.warehouse_tracking_boxes(a) if abs(b['cx']-original['cx'])<=15.
                      and .78<=b['width']/original['width']<=1.27
                      and -2.7*shift-5.<=b['y']-original['y']<=-.8*shift+5.]
                return rows[0] if len(rows)==1 else None
            try:
                f,a,b=self.stable(same)
            except Stop as e:
                if e.code=='VISION_UNSTABLE' and getattr(self,'recover_pick_target',False):
                    continue
                raise
            if not b['clipped'] and not b.get('partitioned') and b['bottom']<=352:
                self.emit('near_bottom_visible',tilt_tick=observed,
                          bottom_px=b['bottom'],image=self.capture('near-floor-{}'.format(self.sequence),f))
                return f,a,dict(b,near_tilt=observed)
        raise Stop('NEAR_NOT_FRAMED','카메라를 내려도 같은 큐브의 밑면이 다 보이지 않습니다.')

    def slot_box(self,a,slot,allow_absent=False,level_check=True):
        p=self.profile(slot)
        tx,ty=np.asarray(p['standing'])+self.pad_shift
        rows=[b for b in vis.red_boxes(a) if not b['clipped'] and
              abs(b['cx']-tx)<=31 and ty-30<=b['bottom']<=ty+15]
        if not rows and allow_absent:
            return None
        if len(rows)!=1:
            raise Stop('BAY_OCCUPANCY','해당 구역에서 받침 큐브를 하나로 확인하지 못했습니다.')
        b=rows[0]
        if level_check:
            height=(b['height']-125.)/100.
            level=1 if height<.47 else 2
            if level!=slot.level:
                raise Stop('BAY_LEVEL','적재된 층이 요청과 다릅니다.')
        return b

    def find(self,source,same=None,count=1):
        if source=='warehouse':
            if same is None:
                first=None
                if count>1:
                    _,_,first=self.survey_warehouse(count)
                    event='warehouse_inventory_verified' if first['inventory_full'] else 'warehouse_candidates'
                    self.emit(event,cubes=first['count'],
                              target_px=[round(first['cx'],1),first['bottom']])
                else:
                    if self.single_cube_recipe is None:
                        self.reframe_warehouse()
                    else:
                        first=self.select_taught_warehouse_cube()
                # Keep the warehouse survey's candidate while centering.
                f,a,b=self.align_pick(initial=first)
                if self.single_cube_recipe is not None:
                    f,a,b=self.align_taught_cube_face(f,a,b)
            else:
                f,a,b=self.stable(lambda a:self.same_floor(a,same),(5.,5.))
                if 'near_tilt' in same['box']:
                    b=dict(b,near_tilt=same['box']['near_tilt'])
            return dict(box=b, frame=f, pic=a)
        def floor(a):
            return self.slot_box(a,source,allow_absent=True)
        f,a,b=self.stable(floor)
        return dict(box=b,frame=f,pic=a)

    def same_floor(self,a,target):
        b=target['box']
        rows=[v for v in vis.red_boxes(a) if abs(v['cx']-b['cx'])<=18
              and abs(v['bottom']-b['bottom'])<=11 and .72<=v['width']/b['width']<=1.30]
        return rows[0] if len(rows)==1 else None

    def near_floor_edge(self,a,b,tilt):
        from warehouse_return_vision import fit_cube_bottom
        rows=fit_cube_bottom(a,self.cfg['camera'],b['cx'],tilt,minbottom=207)
        rows=[v for v in rows if abs(v[0]-b['cx'])<=15. and
              abs(v[1]-b['bottom'])<=10. and v[4]<=4.]
        return rows[0] if len(rows)==1 else None

    def near_lift_measure(self,a,before,floor_edge,tilt,max_px=75.):
        rows=[v for v in self.warehouse_tracking_boxes(a) if not v['clipped'] and not v.get('occluded') and
              abs(v['cx']-before['cx'])<=35. and .72<=v['width']/before['width']<=1.27 and
              -6.<=before['bottom']-v['bottom']<=max_px]
        if len(rows)!=1:
            return None
        edge=self.near_floor_edge(a,rows[0],tilt)
        if edge is None:
            return None
        return dict(rows[0],rise_mm=edge[3]-floor_edge[3],rise_px=before['bottom']-rows[0]['bottom'])

    def resume_single_lift(self,q,resume):
        x,z=tip(self.model,q[1:3])
        low=609<=q[4]<=628 and 154.<=x<=181. and 40.<=z<=92.
        mid=abs(q[4]-self.p['marker_tilt'])<=5 and 147.<=x<=164. and 81.<=z<=102.
        if not (926<=q[0]<=974 and (low or mid) and 396<=q[3]<=409 and
                self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','짧게 들어 올렸던 큐브와 팔 자세를 확인하지 못했습니다.')
        self.guard(force=True)
        self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
        self.check_hold()
        saved=cv2.imread(str(resume['photo']))
        before=vis.cargo(saved,False) if saved is not None else None
        if before is None:
            raise Stop('RESUME_LOG','들기 확인 영상에 큐브가 보이지 않습니다.')
        def proof(a):
            self.check_hold()
            b=vis.cargo(a,False)
            min_delta,max_delta=(-65.,65.) if mid else (-8.,100.)
            if b is None or abs(b['cx']-before['cx'])>28. or not (
                    not b['clipped'] and .68<=b['width']/before['width']<=1.42 and
                    min_delta<=before['bottom']-b['bottom']<=max_delta):
                return None
            return b
        f,_,_=self.stable(proof)
        self.emit('single_lift_resumed',image=self.capture('single-lift-held',f))

    def resume_stack_short(self,q,resume):
        x,z=tip(self.model,q[1:3])
        if not (926<=q[0]<=974 and 609<=q[4]<=628 and
                143.<=x<=155. and abs(x-resume['radial'])<=4. and 40.<=z<=52. and
                396<=q[3]<=409 and self.bus.read2(4,42)==392 and
                max(abs(a-b) for a,b in zip(q[1:3],resume['pose']))<=5):
            raise Stop('RESUME_POSE','창고에서 짧게 들어 올리다 멈춘 자세와 일치하지 않습니다.')
        self.guard(force=True)
        self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
        self.check_hold()
        def observe(a):
            self.check_hold()
            v=vis.cargo(a,False)
            if v is not None and not v['clipped'] and 84<=v['width']<=152:
                return v
        _,_,before=self.stable(observe)
        end=solve(self.model,max(143.,x-1.),87.,q[1:3])
        self.arm(end,(124.,172.),(max(38.,z-4.),104.),True,warehouse_raise=True)
        f,_,after=self.stable(observe)
        if (not 15.<=before['bottom']-after['bottom']<=150. or
                abs(after['cx']-before['cx'])>32. or not .61<=after['width']/before['width']<=1.44):
            raise Stop('LIFT_UNCERTAIN','큐브가 집게와 함께 오른 것을 확인하지 못했습니다.')
        self.emit('stack_lift_resumed',rise_px=before['bottom']-after['bottom'],
                  image=self.capture('stack-lift-resumed',f))

    def resume_stack_raise(self,q,resume):
        x,z=tip(self.model,q[1:3])
        if not (925<=q[0]<=975 and abs(q[4]-self.p['marker_tilt'])<=5 and 131.<=x<=153. and
                80.<=z<=101. and 396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','들어 올리던 창고 위치와 자세가 맞지 않습니다.')
        self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
        self.guard(force=True)
        def observe(a):
            self.check_hold()
            return vis.cargo(a,False) or vis.warehouse_occluded_cargo(a)
        f,_,_=self.stable(observe)
        self.emit('stack_raise_resumed',image=self.capture('stack-raise-resumed',f))

    def resume_stack_bay(self,q,resume):
        from stack_zone1 import auto_support_alignment
        saved=self.p['single_cube_recipes']['1:1']['floor_reference']
        if not (at_travel_height(*q[1:3]) and abs(q[0]-saved['camera_pan_tick'])<=6 and
                abs(q[4]-self.p['floor_tilt'])<=6 and 396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','큐브를 든 채 1번 적재판 앞에서 멈춘 자세가 아닙니다.')
        self.region=Slot(1,2)
        self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
        self.guard(force=True)
        self.axis(5,self.p['marker_tilt'],True)
        self.ensure_visible(True)
        self.axis(5,self.p['floor_tilt'],True)
        auto_support_alignment(self)

    def resume_stack_hover(self,q,resume):
        from stack_zone1 import auto_support_alignment
        saved=self.p['single_cube_recipes']['1:1']['floor_reference'];x,z=tip(self.model,q[1:3])
        released=resume.get('stack_release')
        goal=self.bus.read2(4,42)
        grip_ok=(406<=q[3]<=480 and 406<=goal<=480 and abs(q[3]-goal)<=5 and
                 (self.bus.read2(4,60)&1023)<=35) if released else (396<=q[3]<=409 and goal==392)
        if not (abs(q[0]-saved['camera_pan_tick'])<=6 and abs(q[4]-self.p['floor_tilt'])<=7 and
                137.<=x<=167. and 57.5<=z<=89. and grip_ok):
            raise Stop('RESUME_POSE','2층 하강 중의 검증된 집게 자세와 일치하지 않습니다.')
        self.region=Slot(1,2)
        self.guard(force=True)
        if not released:
            self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
            self.check_hold()
        auto_support_alignment(self,resume['photo'])
        self.stack_hover_pending=not released
        self.stack_release_pending=bool(released)

    def resume_zone2_floor(self,q,resume):
        p=self.profile(ZONE2_FLOOR)
        x,z=tip(self.model,q[1:3])
        tx,tz=tip(self.model,p['floor'])
        if not (abs(q[0]-p['pan'])<=7 and abs(q[4]-self.p['floor_tilt'])<=6 and
                tx-10.5<=x<=tx+7. and max(31.,tz-3.)<=z<=tz+23. and
                396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','2번 적재장 위에서 잡고 멈춘 자세가 아닙니다.')
        self.region=ZONE2_FLOOR
        self.held={'tick':q[3],'source':'warehouse'}
        self.guard(force=True)
        self.check_hold()
        reference=cv2.imread(str(resume['photo']))
        shift=np.array(resume['shift'],float)
        real=vis.floor_guide_shift(reference,p['pad']) if reference is not None else None
        if (real is None or shift.shape!=(2,) or not np.all(np.isfinite(shift)) or
                np.max(np.abs(shift))>10. or np.max(np.abs(real-shift))>2.):
            raise Stop('RESUME_LOG','멈추기 직전의 2번 적재판 기준 사진이 맞지 않습니다.')
        pad=np.asarray(p['pad'])+shift
        self.pad_shift=shift
        self.last_pad=vis.Pad(self.cfg['camera'],pad)
        self.pad_reference=reference
        self.pad_anchor_reference=vis.register(self.refs[2],reference,p['anchors'])
        self.pad_patches=vis.floor_guard_patches(reference,pad)
        self.pad_wings=vis.floor_wing_patches(reference,pad)
        if self.slot_box(reference,ZONE2_FLOOR,allow_absent=True,level_check=False) is not None:
            raise Stop('BAY_OCCUPIED','기준 사진의 2번 바닥이 비어 있지 않습니다.')
        f,_,_=self.stable(lambda a:self.placement_observation(ZONE2_FLOOR,a,1),(3.,3.))
        self.emit('resumed_zone2_floor',pose=q,image=self.capture('zone2-held-start',f))

    def resume_first_near(self,q,resume):
        radial=resume['radial']
        if resume.get('bay')=='hover':
            x,z=tip(self.model,q[1:3])
            p=self.p['zones']['1']
            slot_x,slot_z=tip(self.model,tuple(p['floor']))
            partial=resume.get('partial_release',False)
            jaw_goal=self.bus.read2(4,42)
            is_verified_hover=(79.<=z<=90. or
                               (slot_x-7.<=x<=slot_x+9. and max(35.7,slot_z-6.2)<=z<=slot_z+22.))
            jaw_is_expected=(406<=q[3]<=416 and 406<=jaw_goal<=416) if partial else (
                396<=q[3]<=409 and jaw_goal==392)
            if resume.get('release_only'):
                jaw_is_expected=(406<=q[3]<=480 and 406<=jaw_goal<=480 and
                                 abs(q[3]-jaw_goal)<=5 and self.bus.read2(4,60)&1023<=35)
            if not (145.<=x<=slot_x+9. and is_verified_hover and abs(q[0]-p['pan'])<=5 and
                    abs(q[4]-self.p['floor_tilt'])<=5 and jaw_is_expected):
                raise Stop('RESUME_POSE','들고 있는 첫 큐브의 적재장 공중 자세를 확인하지 못했습니다.')
            self.guard(force=True)
            reference=cv2.imread(str(resume['pad_photo']))
            if reference is None:
                raise Stop('RESUME_LOG','하강 전 적재판 기준 영상을 읽지 못했습니다.')
            self.pad_shift=np.asarray(resume['pad_shift'],float)
            self.last_pad=vis.Pad(self.cfg['camera'],np.asarray(p['pad'])+self.pad_shift)
            self.pad_reference=reference
            self.pad_anchor_reference=vis.register(self.refs[1],reference,p['anchors'])
            self.pad_patches=vis.floor_guard_patches(reference,np.asarray(p['pad'])+self.pad_shift)
            self.pad_wings=vis.floor_wing_patches(reference,np.asarray(p['pad'])+self.pad_shift)
            if partial:
                if resume.get('release_only'):
                    self.resume_release_pending=True
                    return
                self.recover_partial_first_release(radial,(slot_x,slot_z))
                self.resume_hover_pending=True
                return
            self.held={'tick':q[3],'source':'warehouse','contact':[radial,35.5],'near_pick':True}
            self.check_hold()
            def proof(a):
                self.check_hold()
                self.confirm_pad(Slot(1,1),a)
                return vis.cargo(a,False)
            f,_,_=self.stable(proof)
            self.resume_hover_pending=True
            self.emit('near_hover_resumed',image=self.capture('resumed-first-hover',f))
            return
        if resume.get('bay'):
            is_floor=resume['bay']=='floor'
            target_tilt=self.p['floor_tilt'] if is_floor else self.p['marker_tilt']
            if not (at_travel_height(*q[1:3]) and abs(q[0]-self.p['zones']['1']['pan'])<=5 and
                    abs(q[4]-target_tilt)<=5 and 396<=q[3]<=409 and
                    self.bus.read2(4,42)==392):
                raise Stop('RESUME_POSE','첫 큐브를 든 채 1번 앞에서 멈춘 자세와 맞지 않습니다.')
            self.guard(force=True)
            self.held={'tick':q[3],'source':'warehouse','contact':[radial,35.5],'near_pick':True}
            self.check_hold()
            if is_floor:
                self.axis(5,self.p['marker_tilt'],True)
            def proof(a):
                self.check_hold()
                return vis.cargo(a,True)
            f,_,_=self.stable(proof)
            self.resume_floor_pending=is_floor
            self.emit('near_bay_resumed',image=self.capture('resumed-first-bay',f))
            return
        tilt=resume['tilt']
        x,z=tip(self.model,q[1:3])
        if not (965<=q[0]<=975 and abs(q[4]-tilt)<=2 and
                396<=q[3]<=409 and self.bus.read2(4,42)==392 and
                abs(x-radial)<=4. and 42.5<=z<=69.):
            raise Stop('RESUME_POSE','실측 팔 자세나 집게 위치가 이전 짧은 상승 기록과 맞지 않습니다.')
        self.guard(force=True)
        base=cv2.imread(str(resume['photo']))
        if base is None:
            raise Stop('RESUME_LOG','집기 전 영상을 읽지 못했습니다.')
        rows=[b for b in vis.red_boxes(base) if not b['clipped'] and abs(b['cx']-331.)<=16.]
        if len(rows)!=1:
            raise Stop('RESUME_LOG','집기 전 영상에서 대상 큐브를 하나로 확인하지 못했습니다.')
        before=rows[0]
        planned,_,_=near_pick_reach(self.p,base,before,self.cfg['camera'],tilt)
        edge=self.near_floor_edge(base,before,tilt)
        if edge is None or abs(planned-radial)>1.:
            raise Stop('RESUME_LOG','현재 보정으로 계산한 큐브 위치가 이전 기록과 맞지 않습니다.')
        self.held={'tick':q[3],'source':'warehouse','contact':[radial,35.5],'near_pick':True}
        self.check_hold()
        def proof(a):
            self.check_hold()
            b=self.near_lift_measure(a,before,edge,tilt,max_px=130.)
            return b if b is not None and b['rise_mm']>=7. and b['rise_px']>=9. and (
                abs(b['rise_mm']-(z-35.5))<=9.) else None
        f,_,obs=self.stable(proof)
        image=self.capture('resumed-first-lift',f)
        self.emit('near_lift_resumed',rise_mm=round(obs['rise_mm'],1),
                  rise_px=obs['rise_px'],image=image)

    def recover_partial_first_release(self,radial,target):
        slot=Slot(1,1)
        p=self.profile(slot)
        if self.bus.read2(4,60)&1023>70:
            raise Stop('RELEASE_STILL_LOADED','큐브가 바닥에 안정적으로 받쳐 있는지 확인되지 않았습니다.')
        def observe(a):
            self.confirm_pad(slot,a)
            b=vis.cargo(a,False)
            if b is None:
                return None
            try:
                v=self.last_pad.front(a,b)
            except ValueError:
                return None
            return dict(v,cx=v['x'],box=b)
        f,a,b=self.stable(observe)
        yaw=self.last_pad.yaw(a,b['box'])
        if yaw is None:
            yaw=self.last_pad.upright_edge_yaw(a,b['box'])
        if (not -3.8<=b['height']-p['pad_zero_mm']<=3. or yaw is None or abs(yaw)>6. or
                abs(b['cx']-(p['standing'][0]+self.pad_shift[0]))>8. or
                not 1.<=b['xy'][1]-p['front_depth_mm']<=9.):
            raise Stop('PARTIAL_SEAT_UNCERTAIN','바닥에 놓인 큐브를 한 번 더 안쪽에 놓을 수 있는 자세인지 확인하지 못했습니다.')
        tick=self.jaw(392,lambda t,l:396<=t<=409 and 108<=l<=196,closing=True)
        if tick is None:
            raise Stop('REGRIP_CONTACT','적재판 위 큐브의 두 면을 다시 잡았는지 확인하지 못했습니다.')
        self.held={'tick':tick,'source':'warehouse','contact':[radial,35.5],'near_pick':True}
        _,_,closed=self.stable(observe)
        if abs(closed['cx']-b['cx'])>3. or abs(closed['bottom']-b['bottom'])>4.:
            raise Stop('REGRIP_SHIFT','집게를 닫는 동안 큐브가 움직여 상승하지 않습니다.')
        x,z=target
        rx,rz=tip(self.model,self.q()[1:3])
        raised=max(z+9.,rz+12.)
        vertical=(35.4,z+16.)
        self.arm(solve(self.model,rx,raised,self.q()[1:3]),(x-8.,min(160.5,x+12.5)),
                 vertical,True,seat_raise=True)
        _,_,lifted=self.stable(observe)
        if lifted['height']-closed['height']<7. or lifted['height']-p['pad_zero_mm']<8.:
            raise Stop('LIFT_UNCERTAIN','적재판에서 큐브가 충분히 떨어졌는지 확인하지 못했습니다.')
        self.emit('partial_cube_lift_verified',rise_mm=round(lifted['height']-closed['height'],1))
        self.arm_seat_at(x+7.,max(z+1.,raised-7.),(x-8.,x+10.5),(z-1.5,z+16.))
        self.confirm_pad(slot,self.fresh()[1])

    def plan_pick(self,source,target,retry=False):
        b=target['box']
        range_box=target.get('metric_range_box',b)
        near=source=='warehouse' and 'near_tilt' in b
        far=False
        if source=='warehouse':
            if near:
                if abs(self.q()[4]-b['near_tilt'])>2:
                    raise Stop('NEAR_TILT','가까운 큐브를 측정한 뒤 카메라 각도가 바뀌었습니다.')
                x,yaw,error=self.warehouse_near_measure(target['pic'],b,b['near_tilt'])
                self.emit('near_range_verified',radial_mm=round(x,1),depth_check_mm=round(error,1))
            elif (range_box['bottom']<self.p['pickup_bands'][0][0] and self.single_cube_recipe is not None and
                    self.single_cube_recipe.get('mode')=='stack_third'):
                q0=self.guard(force=True)
                a=target['pic']
                camera=self.cfg['camera']
                region=vis.warehouse(a,self.wref,camera=camera,tilt=q0[4])
                matches=[v for v in vis.warehouse_objects(a,region,instances=True)
                         if not (v['clipped'] or v.get('partitioned') or v.get('occluded') or v.get('unresolved'))
                         and abs(v['cx']-b['cx'])<=5 and abs(v['bottom']-b['bottom'])<=5
                         and .90<=v['width']/b['width']<=1.11]
                if (not (955<=q0[0]<=975) or region is None or not region[2] or
                        len(matches)!=1):
                    raise Stop('FAR_CUBE_POSE','테두리 안의 창고 안쪽 큐브를 확인하지 못했습니다.')
                x=far_pick_reach(self.p,range_box,camera,target.get('metric_range_tilt',q0[4]));far=True
                ref=target.get('metric_view_reference')
                yaw=(math.degrees(ref.floor_edge[1]) if ref is not None and ref.floor_edge is not None
                     and abs(ref.tilt-q0[4])<=2 else vis.warehouse_yaw(a,b,camera,q0[4]))
                if yaw is not None:
                    floor=vis.warehouse_floor_front(a,b,camera,q0[4],yaw,wide_yaw=True)
                    if floor is not None and abs(math.degrees(floor[1])-yaw)<=4.:
                        yaw=math.degrees(floor[1])
                self.emit('far_range_verified',radial_mm=round(x,1),bottom_px=b['bottom'],yaw_deg=yaw)
            else:
                x=pick_reach(self.p,range_box)
                ref=target.get('metric_view_reference')
                if ref is not None and ref.fit.get('isolated_faces') and abs(self.q()[4]-ref.tilt)<=2:
                    yaw=ref.fit['yaw_deg']
                else:
                    yaw=vis.warehouse_yaw(target['pic'],b,self.cfg['camera'],self.q()[4])
            isolated=(not near and not far and target.get('metric_view_reference') is not None
                      and target['metric_view_reference'].fit.get('isolated_faces'))
            if yaw is None or abs(yaw)>(15.5 if isolated else 15.):
                raise Stop('CUBE_FACE_UNALIGNED','창고에서 집게와 평행한 두 면을 확인하지 못했습니다.')
            z=35.5
        else:
            record=self.placements.get((source.zone,source.level))
            if not record:
                raise Stop('PLACEMENT_UNKNOWN','회수할 큐브의 실측 적재 위치가 없습니다.')
            x,z=record['contact']
            yaw=0.
        if retry:
            # A single bounded approach adjustment, not a second trip or a
            # larger squeezing force.
            x+=2.
            z-=1.
        if not (self.p['warehouse_near_min_radial_mm'] if near else 140)<=x<=(199. if far else 176.) or z<32.:
            raise Stop('OUT_OF_REACH','재시도를 포함해 확인된 팔 도달 범위를 벗어났습니다.')
        q=self.q()[1:3]
        try:
            poses=[solve(self.model,x,h,q) for h in (z+20.,z,z+11.)]
            for v in poses:
                xx,zz=tip(self.model,v)
                if any(not self.bounds[j][0]<=v[j-2]<=self.bounds[j][1] for j in (2,3)):
                    raise ValueError('Installed limit')
                if abs(xx-x)>1. or not 31<=zz<=110:
                    raise ValueError('Clearance')
        except ValueError as e:
            raise Stop('OUT_OF_REACH','팔의 접근과 짧은 상승 자세를 함께 계산할 수 없습니다.') from e
        self.emit('reach_verified', source=source, radial_mm=round(x,1), yaw_deg=round(yaw,1),
                  retry=retry, arm_ticks=list(poses[1]))
        return dict(source=source,target=target,x=x,z=z,poses=poses,far=far,
                    midface_yaw=yaw if source=='warehouse' and not near and x>=166. else None)

    def jaw(self,goal,when,closing=False,load_limit=None,timeout=2.7,step_limit=None):
        self.used.add(4)
        old=self.bus.read2(4,46)
        try:
            self.bus.write2(4,46,35)
            last=None
            if step_limit is None:
                self.write(4,goal)
                last=goal
            end=time.monotonic()+timeout
            hits=0
            overload=0
            while time.monotonic()<end:
                q=self.guard()
                l=self.bus.read2(4,60)&1023
                if load_limit is not None and l>load_limit:
                    overload+=1
                    if overload>=3 or l>=load_limit+42:
                        self.emit('warehouse_jaw_aperture_load',actual_tick=q[3],goal=goal,load=l)
                        raise Stop('JAW_APERTURE','집게 폭을 바꾸는 동안 부하가 높게 유지됐습니다.')
                    hits=0
                    self.cancel.wait(.058)
                    continue
                overload=0
                if closing and (l>201 or q[3]<393):
                    raise Stop('JAW_CONTACT','집게가 정상 접촉 범위를 벗어났습니다.')
                hits=hits+1 if when(q[3],l) else 0
                if hits>=3:
                    if closing:
                        self.emit('jaw_contact_measured',tick=q[3],goal=self.bus.read2(4,42),load=l,pose=q)
                    return q[3]
                if step_limit is not None and not hits:
                    # Keep a short lead over measured motion. A target far
                    # from the real servo position can create a load spike.
                    next_goal=max(q[3]-step_limit,min(goal,q[3]+step_limit))
                    if next_goal!=last:
                        self.write(4,next_goal)
                        last=next_goal
                self.cancel.wait(.058)
            return None
        finally:
            if 1<=old<=1500:
                self.bus.write2(4,46,old)

    def open_jaw(self):
        if self.jaw(478,lambda tick,load:tick>=466) is None:
            raise Stop('JAW_OPEN','집게가 충분히 열리지 않았습니다.')
        self.held=None

    def settle_open_probe(self,probe_pose):
        # Only a floor-supported cube is present. Do not keep pushing
        # toward a larger aperture once there is room for visual feedback.
        self.open_jaw()
        end=time.monotonic()+1.8
        point=np.asarray(tip(self.model,probe_pose[1:3]))
        recent=[]
        latched=False
        q=probe_pose
        load=None
        goal=None
        drift=None
        while time.monotonic()<end:
            q=self.guard(force=not recent)
            drift=float(np.linalg.norm(np.asarray(tip(self.model,q[1:3]))-point))
            if (max(abs(q[k]-probe_pose[k]) for k in (0,4))>2 or
                    max(abs(q[k]-probe_pose[k]) for k in (1,2))>5 or drift>1.5):
                break
            if not 465<=q[3]<=481:
                recent=[]
            else:
                goal=self.bus.read2(4,42)
                load=self.bus.read2(4,60)&1023
                if not latched and abs(goal-q[3])>3:
                    self.freeze((4,))
                    latched=True
                    recent=[]
                elif abs(goal-q[3])<=3 and load<=85:
                    recent=(recent+[q])[-3:]
                    if len(recent)==3 and max(np.ptp(recent,axis=0))<=2:
                        self.emit('warehouse_probe_open_verified',pose=q,load=load,drift_mm=round(drift,2))
                        return q
                else:
                    recent=[]
            self.cancel.wait(.065)
        self.emit('warehouse_probe_open_unsettled',probe_pose=probe_pose,pose=q,jaw_goal=goal,
                  jaw_load=load,drift_mm=drift)
        raise Stop('JAW_3D_PROBE','다시 연 집게와 팔의 정지 자세를 확인하지 못했습니다.')

    def open_warehouse_pick_wide(self):
        q=self.guard(force=True)
        if (self.region!='warehouse' or self.held is not None or
                not at_travel_height(*q[1:3]) or not 925<=q[0]<=984 or not 611<=q[4]<=646 or
                not 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
            raise Stop('JAW_APERTURE','창고를 보는 빈 집게의 높은 자세에서만 넓게 열 수 있습니다.')
        try:
            tick=self.jaw(502,lambda v,load:vis.WAREHOUSE_WIDE_OPEN_TICK-1<=v<=vis.WAREHOUSE_MAX_OPEN_TICK and load<=85,
                          load_limit=118,timeout=6.,step_limit=8)
        except Stop as error:
            if error.code!='JAW_APERTURE':
                raise
            tick=None
        if tick is not None:
            self.emit('warehouse_pick_wide_open',actual_tick=tick,
                      make_room_mm=round((tick-470)*vis.WAREHOUSE_JAW_MM_PER_TICK,1))
            return tick
        # Stop asking the servo to open farther. If the present aperture is
        # already usable and the jaw is unloaded after holding that position,
        # hand off to visual approach instead of failing solely on extra width.
        self.freeze((4,))
        end=time.monotonic()+.85
        previous=None
        settled=0
        while time.monotonic()<end:
            actual=self.guard(force=True)
            if max(abs(actual[j]-q[j]) for j in (0,1,2,4))>2:
                break
            load=self.bus.read2(4,60)&1023
            usable=(465<=actual[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and load<=85 and
                    abs(self.bus.read2(4,42)-actual[3])<=3)
            settled=settled+1 if usable and previous is not None and abs(actual[3]-previous)<=1 else 0
            previous=actual[3]
            if settled>=2:
                self.emit('warehouse_pick_open_fallback',actual_tick=actual[3],wanted_tick=vis.WAREHOUSE_WIDE_OPEN_TICK,
                          estimated_extra_mm=round((actual[3]-470)*vis.WAREHOUSE_JAW_MM_PER_TICK,1))
                return actual[3]
            self.cancel.wait(.075)
        raise Stop('JAW_APERTURE','집게의 현재 열린 폭과 낮은 부하를 확인하지 못했습니다.')

    def square_warehouse_cube(self,target):
        """Square a floor-supported cube with the stationary jaw, without lifting."""
        q0=self.guard(force=True)
        tilt=q0[4]
        x,z=tip(self.model,q0[1:3])
        if not (self.held is None and 925<=q0[0]<=975 and 615<=tilt<=624 and
                172.<=x<=185. and 34.<=z<=47. and 465<=q0[3]<=481 and
                (self.bus.read2(4,60)&1023)<=65):
            raise Stop('SQUARE_POSE','바닥 큐브만 움직이는 정렬 자세가 아닙니다.')
        anchor=target['box']
        camera=self.cfg['camera']
        def observe(a):
            b=self.same_floor(a,target)
            if b is None or abs(b['cx']-anchor['cx'])>8. or abs(b['bottom']-anchor['bottom'])>7.:
                return None
            edge=vis.warehouse_floor_front(a,b,camera,tilt,None,wide_yaw=True)
            if edge is None:
                return None
            xy,bearing=edge
            centre=xy+15.*np.array([math.sin(bearing),-math.cos(bearing)])
            return dict(box=b,centre=centre,yaw=math.degrees(bearing),
                        cx=math.degrees(bearing),bottom=b['bottom'])
        f,a,start=self.stable(observe,tolerance=(3.,3.),timeout=4.)
        yaw=start['yaw']
        pose=vis.warehouse_open_midface(a,start['box'],camera,tilt,q0[3],yaw,wide_yaw=True)
        if not (pose is not None and 15.<=abs(yaw)<=37. and abs(pose['forward_mm'])<=5. and
                abs(pose['lateral_mm'])<=3. and 11.<=pose['tip_height_mm']<=21.):
            raise Stop('SQUARE_GEOMETRY','두 집게 끝이 기울어진 큐브 양옆에 있는지 확인되지 않았습니다.')
        self.emit('warehouse_squaring',yaw_deg=round(yaw,1),depth_mm=round(pose['forward_mm'],1),
                  image=self.capture('square-start',f))
        old=self.bus.read2(4,46)
        try:
            self.bus.write2(4,46,27)
            for i in range(16):
                q=self.guard()
                if max(abs(q[j]-q0[j]) for j in (0,1,2,4))>3:
                    raise Stop('SQUARE_TRACKING','바닥 정렬 중 팔 위치가 달라져 정지했습니다.')
                load=self.bus.read2(4,60)&1023
                if load>155:
                    raise Stop('SQUARE_LOAD','큐브를 밀어 돌리는 동안 집게 부하가 높아져 정지했습니다.')
                if q[3]<=433:
                    break
                self.write(4,max(433,q[3]-8))
                self.cancel.wait(.14)
                self.guard()
                f,a=self.fresh()
                o=observe(a)
                if o is None or np.linalg.norm(o['centre']-start['centre'])>5.:
                    raise Stop('SQUARE_MOVED','정렬 도중 큐브가 원래 바닥 위치에서 벗어났습니다.')
                self.emit('warehouse_square_step',tick=self.q()[3],yaw_deg=round(o['yaw'],1),load=load)
                if abs(o['yaw'])<=6.:
                    break
                if abs(o['yaw'])>abs(yaw)+6.:
                    raise Stop('SQUARE_DIRECTION','큐브가 반대 방향으로 돌아 더 누르지 않았습니다.')
            else:
                raise Stop('SQUARE_NO_TURN','힘을 더 높이지 않고 바닥 정렬을 종료했습니다.')
        finally:
            if 1<=old<=1500:
                self.bus.write2(4,46,old)
            # The only commanded joint was the jaw and the cube was supported.
            self.guard(force=True)
            self.open_jaw()
        f,a,done=self.stable(observe,tolerance=(3.,3.),timeout=4.)
        if abs(done['yaw'])>7. or np.linalg.norm(done['centre']-start['centre'])>5.:
            raise Stop('SQUARE_NOT_FLAT','집게를 다시 연 뒤에도 평행한 두 면이 확인되지 않았습니다.')
        self.emit('warehouse_squared',yaw_deg=round(done['yaw'],1),image=self.capture('square-done',f))
        return dict(box=done['box'],frame=f,pic=a,square_yaw=done['yaw'])

    def correct_warehouse_reach(self,plan,anchor):
        """Close only after fresh vision confirms both open tips reached mid-face."""
        yaw=plan['midface_yaw']
        q0=self.guard(force=True)
        tilt=q0[4]
        # Hold the already open aperture instead of continuing to push
        # against the opening stop during small arm corrections.
        if not 465<=q0[3]<=481:
            raise Stop('JAW_GEOMETRY','집게가 보정할 수 있는 폭으로 열리지 않았습니다.')
        self.write(4,q0[3])
        limit=min(197. if plan.get('far') else 185.,plan['x']+12.)
        previous=None
        centered=plan.get('centered_grip',False)
        for step in range(3):
            def observe(a):
                q=self.q()
                if abs(q[0]-q0[0])>3 or abs(q[4]-tilt)>1:
                    raise Stop('JAW_GEOMETRY','집게 깊이를 확인하는 중 팔 방향이나 카메라 각도가 바뀌었습니다.')
                b=self.same_floor(a,dict(box=anchor))
                if b is None or abs(b['cx']-anchor['cx'])>4. or abs(b['bottom']-anchor['bottom'])>4.:
                    return None
                current_yaw=vis.warehouse_yaw(a,b,self.cfg['camera'],tilt)
                if current_yaw is not None and abs(current_yaw-yaw)>15.:
                    return dict(cx=b['cx'],bottom=b['bottom'],turned=True,yaw=current_yaw)
                o=vis.warehouse_open_midface(a,b,self.cfg['camera'],tilt,q[3],yaw,
                                             mid_near=centered and b['bottom']>282)
                if o is None:
                    return None
                # The stable-frame helper compares the two reported axes.
                # For this check these are the two measured jaw clearances.
                return dict(o,cx=o['forward_mm'],bottom=o['lateral_mm'],box=b)
            try:
                f,_,o=self.stable(observe,tolerance=(2.,2.),timeout=3.9)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':
                    raise
                raise Stop('JAW_GEOMETRY','연속 영상에서 열린 집게 끝과 큐브 밑면을 함께 확인하지 못해 닫지 않았습니다.') from e
            if o.get('turned'):
                self.emit('warehouse_cube_turned',yaw_deg=round(o['yaw'],1),
                          image=self.capture('jaw-cube-turned',f))
                raise Stop('CUBE_MOVED','접근 도중 큐브 방향이 바뀌어 집게를 닫지 않았습니다.')
            x,z=tip(self.model,self.q()[1:3])
            clearance=warehouse_jaw_clearance(o)
            self.emit('warehouse_jaw_depth',forward_mm=round(o['forward_mm'],1),
                      lateral_mm=round(o['lateral_mm'],1),tip_height_mm=round(o['tip_height_mm'],1),
                      jaw_side_clearance_mm=round(clearance,1),
                      radial_mm=round(x,1),step=step,image=self.capture('jaw-depth-{}'.format(self.sequence),f))
            if clearance<.5:
                raise Stop('CUBE_FACE_UNALIGNED','그 각도에서는 열린 집게가 큐브 모서리에 닿을 수 있어 접근을 멈췄습니다.')
            nxt=warehouse_reach_step(o,x,limit)
            if nxt is None and (not centered or warehouse_centered_jaws(o)):
                self.emit('warehouse_jaw_midface_verified',radial_mm=round(x,1))
                return x,z,o['box']
            if step>=2 or (nxt is not None and previous is not None and
                           previous-o['forward_mm']<(.7 if centered else 1.5)):
                raise Stop('JAW_REACH_SHORT','집게를 더 뻗었지만 큐브 옆면 중앙까지 닿지 않아 닫지 않았습니다.')
            forward_move=nxt is not None
            previous=o['forward_mm'] if forward_move else None
            nxt=x if nxt is None else nxt
            dz=(float(np.clip(15.-o['tip_height_mm'],-3.,4.)) if centered else
                float(np.clip(17.-o['tip_height_mm'],1.,4.)))
            if not forward_move and abs(dz)<1.4:
                raise Stop('JAW_GEOMETRY','두 집게가 같은 높이로 옆면 가운데를 잡을 위치인지 확인하지 못했습니다.')
            try:
                q=solve(self.model,nxt,z+dz,self.q()[1:3])
            except ValueError as e:
                raise Stop('OUT_OF_REACH','집게를 더 뻗는 자세가 확인된 범위를 벗어납니다.') from e
            reach=(x-7.,min(limit+2.,nxt+6.))
            height=(max(31.,z-6.),z+7.)
            try:
                self.arm(q,reach,height,seat_precision=True)
            except Stop as e:
                ax,az=tip(self.model,self.q()[1:3])
                if not (centered and e.code=='ARM_STALLED' and reach[0]<=ax<=reach[1] and
                        height[0]<=az<=height[1] and math.hypot(ax-x,az-z)>=.7):
                    raise
                self.emit('centered_approach_partial',radial_mm=ax,height_mm=az)

    def probe_warehouse_center(self,plan,box):
        """Measure the pad tips a second time at a nearly closed, unloaded width."""
        q0=self.guard(force=True)
        yaw=plan['midface_yaw']
        goal=int(plan.get('center_probe_goal',453))
        if not 445<=goal<=453:
            raise Stop('CENTER_PROBE','실측한 좁힘 폭을 벗어났습니다.')
        if self.jaw(goal,lambda tick,load:goal-6<=tick<=goal+6 and load<=95) is None:
            self.open_jaw()
            raise Stop('CENTER_PROBE','접촉 직전 집게 폭을 확인하지 못했습니다.')
        def observe(a):
            b=self.same_floor(a,dict(box=box))
            if b is None or max(abs(b[k]-box[k]) for k in ('cx','bottom'))>3.:
                return None
            q=self.q()
            if max(abs(q[j]-q0[j]) for j in (0,1,2,4))>3:
                raise Stop('CENTER_PROBE','집게를 좁히는 동안 팔 위치가 달라졌습니다.')
            o=vis.warehouse_open_midface(a,b,self.cfg['camera'],q[4],q[3],yaw,probe=True,
                                         mid_near=b['bottom']>282)
            return None if o is None else dict(o,cx=o['forward_mm'],bottom=o['tip_height_mm'])
        try:
            f,_,o=self.stable(observe,tolerance=(1.7,1.7),timeout=4.)
            self.emit('warehouse_middle_probe',depth_mm=round(o['forward_mm'],1),
                      lateral_mm=round(o['lateral_mm'],1),height_mm=round(o['tip_height_mm'],1),
                      heights_mm=o['jaw_heights_mm'],image=self.capture('center-probe',f))
            if not warehouse_centered_jaws(o):
                raise Stop('CENTER_PROBE','좁힌 뒤 집게 끝이 옆면 한가운데에서 벗어나 닫지 않았습니다.')
        except Stop:
            self.guard(force=True)
            self.open_jaw()
            raise
        return o

    def metric_grip_reference(self,target):
        from warehouse_midface import FloorReference,landmarks
        if target.get('pic') is None:
            raise Stop('JAW_CUBE_3D','입체 중앙을 확인한 집기 전 영상이 없습니다.')
        tilt=self.q()[4]
        b=target['box']
        measurement=landmarks(target['pic'],b,self.cfg['camera'],tilt)
        if measurement is None:
            raise Stop('JAW_CUBE_3D','큐브 자체의 윗면과 밑면을 함께 확인하지 못해 집게를 닫지 않았습니다.')
        marks,fit=measurement
        try:
            return FloorReference(target['pic'],b,marks,fit,tilt,camera=self.cfg['camera'])
        except ValueError as e:
            raise Stop('JAW_CUBE_3D',str(e)) from e

    def recheck_trim_center(self, inspect, target, radial, vertical, fixed):
        """Re-measure the same cube with open jaws after a small trim stalls."""
        from warehouse_midface import centered
        def read(frame):
            q=self.guard()
            x,z=tip(self.model,q[1:3])
            if (not radial[0]<=x<=radial[1] or not vertical[0]<=z<=vertical[1] or
                    abs(x-target[0])>3. or abs(z-target[1])>2.5 or
                    max(abs(q[i]-fixed[i]) for i in (0,3,4))>2 or
                    not 465<=q[3]<=481 or (self.bus.read2(4,60)&1023)>85):
                return None
            sample=inspect(frame)
            if (not centered(sample,True) or not sample.get('floor_relative') or
                    sample['open_clearance_mm']<1.35):
                return None
            return dict(sample,stability_coordinates=[*sample['depth_mm'],*sample['height_mm'],x,z])
        f,a,sample=self.stable(read,(1.45,1.45,1.45,1.45,.9,.9),timeout=3.)
        sample.pop('stability_coordinates')
        self.emit('warehouse_stalled_trim_center_verified',target_mm=target,pose=self.q(),
                  depth_mm=sample['depth_mm'],height_mm=sample['height_mm'],
                  image=self.capture('trim-center-recheck',f))
        return f,a,sample

    def correct_metric_grip(self,plan,reference):
        """Use cube-relative feedback, then recheck each tip just before closing."""
        from warehouse_midface import (centered,centered_for_lift,central_in_both_views,central_after_retreat,confirmed_after_retreat,floor_contact_trim_for_lift,
                                       far_midface_contact,floor_jaw_observation,floor_lateral_trim_for_lift,floor_reach_extension,
                                       floor_visual_feedback_step,jaw_observation,jaw_tip_reference,
                                       warehouse_reach_reserve)
        adaptive=getattr(self,'adaptive_warehouse_jaws',False)
        use_floor=getattr(reference,'floor_edge',None) is not None
        anchor=reference
        isolated=bool(reference.fit.get('isolated_faces')) or use_floor
        gref=None
        visibility=dict(cube_changed=0,jaw_unknown=0,camera_changed=0)
        original=self.guard(force=True)
        near=631<=reference.tilt<=646
        # This is an approach window, not a request to force a stalled joint.
        low=29. if near else 31.
        high=62.
        radial=(132. if near else max(133.,plan['x']-12.),
                min(197.5 if plan.get('far') else 186.,plan['x']+13.))

        def inspect(a,probe=False,open_sample=None,refresh_pose=None):
            q=self.q()
            if abs(q[0]-original[0])>3 or abs(q[4]-reference.tilt)>2:
                visibility['camera_changed']+=1
                return None
            if use_floor:
                match=reference.floor_match(a)
                renewed=False
                if (match is None and refresh_pose is not None and
                        max(abs(v-w) for v,w in zip(q,refresh_pose))<=2 and 466<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
                    match=anchor.floor_reacquire(a)
                    renewed=match is not None
                if match is None:
                    visibility['cube_changed']+=1
                    return None
                live_box,floor_edge=match
                found=floor_jaw_observation(a,live_box,self.cfg['camera'],q[4],q[3],
                                            floor_edge,probe=probe,previous=gref,open_sample=open_sample)
                if found is not None and refresh_pose is not None:
                    xy,yaw=floor_edge
                    found['stability_coordinates']=[found['cx'],found['bottom'],*xy,
                                                    math.degrees(yaw),int(renewed)]
                    if renewed:
                        found['floor_refresh']=match
            elif not reference.unchanged(a):
                visibility['cube_changed']+=1
                return None
            else:
                found=jaw_observation(a,reference.box,self.cfg['camera'],q[4],q[3],reference.fit,
                                      probe=probe,previous=gref)
            if found is None:
                visibility['jaw_unknown']+=1
            return found

        known_tick=plan.get('warehouse_measured_open_tick')
        keep_open=(known_tick is not None and abs(original[3]-known_tick)<=3 and
                   465<=original[3]<=vis.WAREHOUSE_MAX_OPEN_TICK)
        wide=(keep_open or bool(plan.get('warehouse_wide_approach'))) and 481<original[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
        if not wide and not keep_open:
            self.open_jaw()
        widened_for_reach=False
        reopened_for_view=False
        reach_retry=None
        level_target=None
        no_reach_gain=0
        retreat_attempted=False
        for step in range(8 if adaptive else 5):
            refresh_pose=None
            if (adaptive and use_floor and self.held is None and
                    hasattr(reference,'floor_reacquire')):
                q=self.guard(force=True)
                if 466<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and (self.bus.read2(4,60)&1023)<=85:
                    refresh_pose=q
            try:
                if refresh_pose is None:
                    f,a,o=self.stable(inspect,(1.85,1.85),timeout=5.)
                else:
                    f,a,o=self.stable(lambda a:inspect(a,refresh_pose=refresh_pose),
                                      (1.85,1.85,.85,.85,1.25,0.),timeout=5.)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':raise
                q=self.guard(force=True)
                if (adaptive and use_floor and not reopened_for_view and self.held is None and
                        visibility['jaw_unknown']>=3 and visibility['cube_changed']==0 and
                        visibility['camera_changed']==0 and 465<=q[3]<=475 and
                        abs(q[0]-original[0])<=2 and abs(q[4]-reference.tilt)<=1 and
                        (self.bus.read2(4,60)&1023)<=85):
                    # Stationary arm, same camera and cube. A small opening
                    # brings two otherwise ambiguous fasteners into view.
                    reopened_for_view=True
                    if self.jaw(481,lambda tick,load:477<=tick<=481 and load<=85) is not None:
                        actual=self.guard(force=True)
                        if max(abs(actual[j]-q[j]) for j in (0,1,2,4))<=2:
                            self.emit('warehouse_jaw_view_reopened',from_tick=q[3],actual_tick=actual[3])
                            gref=None
                            continue
                f,_=self.fresh()
                self.emit('warehouse_midface_unresolved',pose=self.q(),
                          image=self.capture('unresolved-open-jaws',f),**visibility)
                raise Stop('JAW_3D_UNCERTAIN','양쪽 집게 끝과 큐브 옆면 중앙을 함께 확인하지 못해 닫지 않았습니다.') from e
            renewed=o.pop('floor_refresh',None)
            o.pop('stability_coordinates',None)
            if renewed is not None:
                self.emit('warehouse_floor_reacquired',previous_yaw_deg=round(math.degrees(reference.floor_edge[1]),2),
                          yaw_deg=round(math.degrees(renewed[1][1]),2),
                          remaining_reach_mm=round(o['cx'],2))
                reference=reference.with_floor_match(*renewed)
            self.emit('warehouse_metric_midface',step=step,observation=o,
                      image=self.capture('warehouse-midface-'+str(step),f))
            if adaptive:
                gref=jaw_tip_reference(a,o['tip_px'],self.q()[3])
            if centered(o,isolated) or retreat_attempted and central_after_retreat(o):
                if wide:
                    q=self.guard(force=True)
                    # First come down with the wider fingers. Before the
                    # low-force contact probe, measure again at the original
                    # opening, where the paired depth calibration is known.
                    predicted=o['open_clearance_mm']-max(0.,(q[3]-473)*vis.WAREHOUSE_JAW_MM_PER_TICK*.5)
                    if predicted<.45:
                        if (use_floor and 1.5<abs(o['lateral_mm'])<=3.2 and
                                abs(o['yaw_deg'])<=8.5 and o['open_clearance_mm']>=1.65):
                            self.open_jaw()
                            raise JawLateralTrim(o['lateral_mm'])
                        raise Stop('JAW_APERTURE','넓게 편 집게를 좁히기 전에 양쪽 모서리 여유를 확인하지 못했습니다.')
                    normal=self.jaw(473,lambda v,l:468<=v<=478 and l<=85,load_limit=108,timeout=5.,step_limit=8)
                    actual=self.guard(force=True)
                    if normal is None or max(abs(actual[j]-q[j]) for j in (0,1,2,4))>2:
                        raise Stop('JAW_APERTURE','널찍한 접근 폭에서 접촉 확인 폭으로 바뀐 상태를 확인하지 못했습니다.')
                    self.emit('warehouse_pick_probe_aperture',wide_tick=q[3],actual_tick=actual[3])
                    wide=False
                    continue
                open_sample=o if use_floor and 'jaw_ends_mm' in o else None
                open_pose=self.q()
                break
            q=self.q()
            x,z=tip(self.model,q[1:3])
            if level_target is not None and (level_target[0]-x<.65 or o['cx']<.65):
                level_target=None
            if use_floor and adaptive and self.held is None:
                reserve=warehouse_reach_reserve(plan['x'],x,z,o,far=bool(plan.get('far')))
                if reserve is not None and reserve>radial[1]+.4:
                    self.emit('warehouse_measured_reach_reserve',previous_limit_mm=round(radial[1],2),
                              next_limit_mm=round(reserve,2),remaining_mm=round(o['cx'],2))
                    radial=radial[0],reserve
            planned_extension=(floor_reach_extension(o,radial[1]-x-1.) if use_floor and self.held is None
                               and 143.<=x<=175. and 34.<=z<=44. else None)
            if planned_extension is not None and o['open_clearance_mm']<.55 and not widened_for_reach and not wide:
                widened_for_reach=True
                if self.jaw(481,lambda t,l:477<=t<=481 and l<=85) is None:
                    raise Stop('JAW_REACH_CLEARANCE','팔꿈치를 더 펴기 전에 집게가 충분히 열리지 않았습니다.')
                self.emit('warehouse_reach_jaw_widened',actual_tick=self.q()[3])
                gref=None
                continue
            use_extension=planned_extension is not None and o['open_clearance_mm']>=.3
            if (adaptive and use_floor and not use_extension and self.held is None and not wide and
                    not plan.get('far') and 'near_tilt' not in plan.get('target',{}).get('box',{}) and
                    1.9<abs(o['lateral_mm'])<=3.2 and o['open_clearance_mm']>=1.35 and
                    abs(o['yaw_deg'])<=10.5 and max(map(abs,o['depth_mm']+o['height_mm']))<=5.):
                raise JawLateralTrim(o['lateral_mm'])
            if not use_extension and (o['open_clearance_mm']<.45
                    or abs(o['lateral_mm'])>(1.9 if use_floor else 1.5 if isolated else 3.4)
                    or abs(o['yaw_deg'])>(15.5 if isolated else 10.) or
                    max(abs(v) for v in o['depth_mm']+o['height_mm'])>18.):
                raise Stop('JAW_3D_ALIGNMENT','집게가 모서리를 스치지 않고 양쪽 면 중앙에 닿을 범위가 아닙니다.')
            floor_relative=o.get('floor_relative',False)
            if use_extension and o['open_clearance_mm']<.9:
                # Narrow but measured entrance. Retain the tested
                # elbow-first path without a second axis changing height.
                dx,dz=min(planned_extension,3.6),0.
            elif floor_relative:
                clean_advance=(o['open_clearance_mm']>=1.8 and abs(o['lateral_mm'])<=1.3 and abs(o['yaw_deg'])<=8.)
                advance_cap=min(planned_extension,7. if clean_advance else 5.5) if use_extension else 7.
                dx,dz=floor_visual_feedback_step(o,max(-4.2,radial[0]-x),min(advance_cap,radial[1]-x))
            else:
                dx=float(np.clip(.79*np.mean(o['depth_mm']),-4.2,5.5))
                dz=float(np.clip(.80*np.mean(o['height_mm']),-5.,4.5))
            forward_reach=adaptive and use_floor and self.held is None and dx>=2.5
            coupled_room=(forward_reach and 1.65<=o['open_clearance_mm'] and
                          abs(o['lateral_mm'])<=1.85 and abs(o['yaw_deg'])<=10.5)
            if forward_reach and reach_retry=='short':
                dx=min(dx, max(1.55,dx*.58))
            if level_target is not None:
                # The original goal is absolute. Subtract the live reach
                # and also cap it by the new measurement of the same cube.
                dx,_=floor_visual_feedback_step(o,0.,min(level_target[0]-x,radial[1]-x),keep_height=True)
                if dx<.65 or abs(z-level_target[1])>2. or o['open_clearance_mm']<.9:
                    raise Stop('WAREHOUSE_REACH_STALLED','현재 높이에서 남은 깊이로 접근할 여유를 확인하지 못했습니다.')
                forward_reach=True
            # Positive depth is toward the camera, so extend the arm to close
            # that error. Positive height error means below the cube centre.
            nx=x+dx if abs(dx)>=(.65 if floor_relative else 1.3) else x
            floor=low
            if (adaptive and 611<=reference.tilt<=646 and
                    133.<=x<=175. and 27.2<=z<=36.5 and dz<0. and
                    max(o['height_mm'])<=-2.0 and o['open_clearance_mm']>=1.2 and
                    abs(o['yaw_deg'])<=7.5 and o['tilt_deg']<=7.5 and
                    max(abs(v) for v in o['depth_mm'])<=7. and
                    self.near_floor_edge(a,reference.box,reference.tilt) is not None):
                # The two tips are above the cube's half-height and the
                # bottom is independently visible. Resolve the remaining
                # offset in a short checked step, never a blind floor move.
                floor=27.2
                dz=max(-2.7,dz)
                plan['floor_backed_middle']=True
                self.emit('warehouse_floor_backed_midface',model_height_mm=round(z,2),
                          minimum_tip_floor_mm=round(15.-max(o['height_mm']),2))
            nz=max(floor+.6,z+dz if abs(dz)>=1.3 else z)
            if level_target is not None:
                nz=level_target[1]
            if not (radial[0]<=nx<=radial[1] and floor+.6<=nz<=high and
                    math.hypot(nx-x,nz-z)>=(.65 if floor_relative else .9)):
                raise Stop('JAW_3D_RANGE','확인한 팔 범위 안에서 큐브 옆면 중앙까지 보정하지 못했습니다.')
            if floor_relative:
                self.emit('warehouse_floor_midface_correction',step=step,measured_depth_mm=round(o['cx'],2),
                          extend_mm=round(nx-x,2),height_mm=round(nz-z,2),max_radial_mm=round(radial[1],2))
            try:
                goal=solve(self.model,nx,nz,q[1:3])
                limits=radial
                mode='coupled'
                heights=(floor,high+5.)
                options={}
                if level_target is not None:
                    mode='level'
                    heights=(max(floor,nz-2.),min(high,nz+2.))
                    limits=(max(radial[0],x-1.5),min(radial[1],nx+1.5))
                    options['level_reach']=True
                elif use_extension and (not coupled_room or reach_retry=='elbow'):
                    # Prefer elbow alone when its small upward arc keeps
                    # both tips near the measured mid-height. The shoulder
                    # should not pull the fingers back into the near corner.
                    elbows=[]
                    for ticks in range(2,15):
                        e=q[2]+ticks
                        if not self.bounds[3][0]<=e<=self.bounds[3][1]:
                            continue
                        alternative=(q[1],e)
                        ax,az=tip(self.model,alternative)
                        if (abs(ax-nx)<=.85 and 0.<az-z<=3.
                                and (abs(dz)<1.3 or abs(az-nz)<=1.25)
                                and max(abs(h-(az-z)) for h in o['height_mm'])<=3.5):
                            elbows.append((abs(ax-nx),alternative))
                    if elbows:
                        goal=min(elbows)[1]
                        mode='elbow'
                    if not coupled_room or mode=='elbow':
                        limits=elbow_reach_limits(radial,x,nx,o['open_clearance_mm'])
                    if mode=='elbow':
                        self.emit('warehouse_elbow_reach',palm_clearance_mm=round(o['open_clearance_mm'],2),
                                  elbow_delta=goal[1]-q[2],shoulder_delta=goal[0]-q[1])
                    if goal[1]<=q[2]:
                        raise Stop('JAW_3D_RANGE','팔꿈치를 펴는 확인된 접근 자세를 계산하지 못했습니다.')
                if forward_reach:
                    self.emit('warehouse_reach_strategy',mode=mode,retry=reach_retry,
                              from_mm=round(x,2),goal_mm=round(nx,2),joint_goal=goal)
                retreat_attempted=bool(adaptive and floor_relative and self.held is None and nx<x-.6)
                precise_reach=forward_reach or floor_relative and adaptive
                if forward_reach and level_target is None:
                    def check_depth(p):
                        px,pz=tip(self.model,p[1:3])
                        if px-x<dx*.55 and z-pz>max(2.5,z-nz+1.5):
                            raise Stop('WAREHOUSE_REACH_DRIFT','앞으로 뻗는 동안 집게 높이가 먼저 낮아졌습니다.')
                    options['monitor']=check_depth
                self.arm(goal,limits,heights,seat_precision=True,contact_precision=precise_reach,**options)
                no_reach_gain=0
                reach_retry=None
                level_target=None
            except Stop as e:
                if e.code!='ARM_STALLED' and not (forward_reach and e.code in ('ARM_DEADLINE','WAREHOUSE_REACH_DRIFT')):
                    raise
                actual=self.guard(force=True)
                xx,zz=tip(self.model,actual[1:3])
                if not forward_reach:
                    if retreat_attempted and central_after_retreat(o):
                        continue
                    if math.hypot(xx-x,zz-z)<.65:
                        raise
                    continue
                radial_gain=xx-x
                no_reach_gain=0 if radial_gain>=.65 else no_reach_gain+1
                if no_reach_gain>2:
                    raise Stop('WAREHOUSE_REACH_STALLED','집게를 다시 측정하고 접근 경로를 바꿨지만 더 뻗지 못했습니다.') from e
                if level_target is not None or (nx-xx>=.65 and z-zz>=2.5 and radial_gain<dx*.55):
                    if (self.held is not None or not 465<=actual[3]<=vis.WAREHOUSE_MAX_OPEN_TICK or
                            (self.bus.read2(4,60)&1023)>85 or not floor+.6<=zz<=high or
                            not radial[0]<=xx<=radial[1]):
                        raise
                    if level_target is None:
                        level_target=(nx,zz)
                    self.emit('warehouse_level_reach_remeasure',pose=actual,radial_mm=round(xx,2),
                              hold_height_mm=round(level_target[1],2),
                              remaining_depth_mm=round(level_target[0]-xx,2))
                    gref=None
                    continue
                # A single-axis attempt can stop after taking up only part
                # of the slack. Use the measured pose and new vision rather
                # than issuing the same stalled elbow target again.
                reach_retry=('coupled' if mode=='elbow' and coupled_room else
                             'elbow' if reach_retry=='short' and use_extension and coupled_room else 'short')
                self.emit('warehouse_reach_remeasure',mode=mode,next=reach_retry,
                          radial_gain_mm=round(radial_gain,2),height_change_mm=round(zz-z,2))
        else:
            raise Stop('JAW_3D_LIMIT','정해진 보정 횟수 내에 두 옆면 중앙을 맞추지 못했습니다.')

        squeeze=int(plan.get('center_probe_goal',460 if adaptive else 452))
        if not 445<=squeeze<=(461 if adaptive else 454):
            raise Stop('JAW_3D_PROBE','확인된 집게 검사 폭이 아닙니다.')
        try:
            previous_error=None
            checked_open=None
            repeat_probe=bool(adaptive and use_floor and self.held is None)
            for attempt in range(3 if use_floor and adaptive else 2):
                if attempt and open_sample is not None:
                    _,a,open_sample=checked_open or self.stable(inspect,(1.45,1.45),timeout=3.)
                    checked_open=None
                    open_pose=self.q()
                    gref=jaw_tip_reference(a,open_sample['tip_px'],open_sample['jaw_tick'])
                while True:
                    q0=self.guard(force=True)
                    def probe_width(tick,load):
                        return (squeeze-6<=tick<=squeeze+6 and load<=95 and
                                (open_sample is None or 8<=open_sample['jaw_tick']-tick<=29))
                    actual_probe=self.jaw(squeeze,probe_width)
                    if actual_probe is None:
                        actual=self.guard(force=True)
                        self.emit('warehouse_probe_width_missed',goal=squeeze,actual_tick=actual[3],
                                  jaw_load=self.bus.read2(4,60)&1023,
                                  open_tick=open_sample['jaw_tick'] if open_sample else None)
                        if repeat_probe and open_sample is not None:
                            opened=open_sample['jaw_tick']
                            narrower=max(449,squeeze-5)
                            remaining=open_sample['open_clearance_mm']-(opened-narrower)*vis.WAREHOUSE_JAW_MM_PER_TICK/2
                            if (0<=opened-actual[3]<8 and remaining>=.85 and
                                    (self.bus.read2(4,60)&1023)<=85 and
                                    max(abs(actual[j]-q0[j]) for j in (0,1,2,4))<=1):
                                repeat_probe=False
                                squeeze=narrower
                                self.emit('warehouse_probe_undertravel_retry',goal=squeeze,clearance_mm=round(remaining,2))
                                continue
                        raise Stop('JAW_3D_PROBE','큐브에 힘을 주지 않는 범위에서 집게 폭을 확인하지 못했습니다.')
                    drifted=0
                    previous_visibility=visibility.copy()
                    def paired_probe(a):
                        nonlocal drifted
                        q=self.q()
                        if open_sample is not None and (
                                max(abs(q[j]-open_pose[j]) for j in (0,4))>1 or
                                np.linalg.norm(np.asarray(tip(self.model,q[1:3]))-
                                               tip(self.model,open_pose[1:3]))>1.):
                            drifted+=1
                            return None
                        return inspect(a,True,open_sample)
                    try:
                        f,_,o=self.stable(paired_probe,(1.65,1.65),timeout=3.5 if repeat_probe else 5.)
                        break
                    except Stop as e:
                        if e.code!='VISION_UNSTABLE':raise
                        q=self.guard(force=True)
                        self.emit('warehouse_paired_probe_unstable',attempt=attempt+1,pose=q,
                                  open_pose=open_pose if open_sample is not None else None,
                                  pose_rejections=drifted,probe_tick=actual_probe,
                                  vision_rejections={k:v-previous_visibility[k] for k,v in visibility.items()})
                        if (not repeat_probe or open_sample is None or not 449<=q[3]<=466 or
                                (self.bus.read2(4,60)&1023)>95 or
                                max(abs(q[k]-q0[k]) for k in (0,4))>2 or
                                np.linalg.norm(np.asarray(tip(self.model,q[1:3]))-
                                               tip(self.model,q0[1:3]))>1.5):
                            raise Stop('JAW_3D_PROBE','집게 폭을 바꾸기 전후 영상에서 같은 접촉 위치를 확인하지 못했습니다.') from e
                        repeat_probe=False
                        # Reopen at the same stationary arm pose and require a
                        # fresh pair, rather than reusing a marginal frame.
                        open_pose=self.settle_open_probe(q)
                        _,a,open_sample=self.stable(inspect,(1.45,1.45),timeout=2.8)
                        if (open_sample['open_clearance_mm']<1.2 or
                                max(map(abs,open_sample['depth_mm']+open_sample['height_mm']))>7.):
                            raise Stop('JAW_3D_PROBE','새 영상에서 양쪽 집게의 재확인 여유가 부족합니다.') from e
                        open_pose=self.q()
                        gref=jaw_tip_reference(a,open_sample['tip_px'],open_sample['jaw_tick'])
                        # With both ends identified again, use a second calibrated
                        # aperture if the measured clearance permits the extra travel.
                        narrower=max(449,squeeze-5)
                        if open_sample['open_clearance_mm']-(open_pose[3]-narrower)*vis.WAREHOUSE_JAW_MM_PER_TICK/2>=1.2:
                            squeeze=narrower
                        self.emit('warehouse_paired_probe_retry',attempt=attempt+1,open_pose=open_pose,goal=squeeze)
                self.emit('warehouse_metric_midface_probe',attempt=attempt+1,observation=o,
                          image=self.capture('warehouse-midface-probe{}'.format('-retry' if attempt else ''),f))
                q=self.guard(force=True)
                if max(abs(q[k]-q0[k]) for k in (0,1,2,4))>3:
                    raise Stop('JAW_3D_PROBE','집게 폭을 확인하는 중 팔이나 카메라 위치가 바뀌었습니다.')
                if (centered_for_lift(o) or central_in_both_views(open_sample,o) or
                        plan.get('far') and far_midface_contact(open_sample,o) or
                        retreat_attempted and confirmed_after_retreat(open_sample,o)):
                    self.emit('warehouse_center_grip_verified',depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],lateral_mm=round(o['lateral_mm'],2))
                    break
                # Correct only a visible, improving miss. A second trim is
                # allowed for servo under-travel, never on unchanged feedback.
                error=max(max(map(abs,o['depth_mm']))/3.15,abs(np.mean(o['depth_mm']))/1.2,
                          max(map(abs,o['height_mm']))/2.1,abs(np.mean(o['height_mm']))/1.25,
                          abs(o['lateral_mm'])/1.5)
                can_trim=(use_floor and self.held is None and
                          (attempt==0 or adaptive and attempt==1 and error<=previous_error-.15))
                if (plan.get('far') and adaptive and use_floor and self.held is None and attempt==1
                        and o.get('paired_aperture') and abs(dx)>=1. and abs(o['cx'])<.65
                        and max(map(abs,o['depth_mm']))<=3. and np.ptp(o['height_mm'])<=1.8):
                    # Depth is now centered. Elbow backlash can leave a common
                    # height error even though the previous depth trim succeeded.
                    can_trim=True
                trim=floor_contact_trim_for_lift(o) if can_trim else None
                if trim is None:
                    lateral=floor_lateral_trim_for_lift(o,open_sample) if use_floor and self.held is None else None
                    if lateral is not None:
                        raise JawLateralTrim(lateral)
                    if use_floor:
                        raise Stop('JAW_CENTER_NOT_VERIFIED','양쪽 옆면의 중앙과 높이를 맞추지 못해 들지 않았습니다.')
                    raise Stop('JAW_3D_PROBE','좁힌 뒤 한쪽이라도 옆면 중앙에서 벗어나 집게를 닫지 않았습니다.')
                dx,dz=trim
                probe_x,probe_z=tip(self.model,q[1:3])
                still=self.settle_open_probe(q)
                def opened_probe(a):
                    q=self.q()
                    if (max(abs(q[k]-still[k]) for k in (0,3,4))>2 or
                            np.linalg.norm(np.asarray(tip(self.model,q[1:3]))-
                                           tip(self.model,still[1:3]))>.9):
                        return None
                    return inspect(a)
                _,_,opened=self.stable(opened_probe,(1.85,1.85),timeout=2.8)
                q=self.guard(force=True)
                x,z=tip(self.model,q[1:3])
                tx,tz=probe_x+dx,probe_z+dz
                sweep=abs((tx-x)*np.sin(np.deg2rad(opened['yaw_deg'])))
                if (opened['open_clearance_mm']-sweep<1.2 or not opened.get('floor_relative') or
                        not 465<=q[3]<=481 or (self.bus.read2(4,60)&1023)>85 or
                        max(abs(q[k]-still[k]) for k in (0,3,4))>2 or
                        np.linalg.norm(np.asarray((x,z))-tip(self.model,still[1:3]))>.9 or
                        max(map(abs,opened['depth_mm']+opened['height_mm']))>7.):
                    raise Stop('JAW_3D_PROBE','집게를 다시 연 뒤 작은 보정에 필요한 여유를 확인하지 못했습니다.')
                if not (radial[0]<=tx<=radial[1] and low+.6<=tz<=high):
                    raise Stop('JAW_3D_PROBE','중앙을 다시 맞출 위치가 확인된 팔 범위를 벗어났습니다.')
                self.emit('warehouse_probe_trim',attempt=attempt+1,offset_mm=round(tx-x,2),height_mm=round(tz-z,2),
                          target_radial_mm=round(tx,2))
                try:
                    self.arm(solve(self.model,tx,tz,q[1:3]),radial,(low,high+5.),
                             seat_precision=True,contact_precision=True)
                except Stop as e:
                    if e.code!='ARM_STALLED':
                        raise
                    nx,nz=tip(self.model,self.guard(force=True)[1:3])
                    check_center=(adaptive and attempt<2 and dx>=-.6 and
                                  open_sample is not None and o.get('paired_aperture'))
                    if check_center or abs(nx-tx)>.65 or abs(nz-tz)>1.:
                        if not (adaptive and attempt<2 and opened['open_clearance_mm']>=1.35
                                and abs(nx-tx)<=3. and abs(nz-tz)<=2.5 and
                                radial[0]<=nx<=radial[1] and low+.6<=nz<=high
                                and (dx<-.6 or check_center)):
                            raise
                        self.emit('warehouse_probe_trim_remeasure',target_mm=[tx,tz],actual_mm=[nx,nz])
                        if check_center:
                            gref=None
                            checked_open=self.recheck_trim_center(inspect,(tx,tz),radial,(low+.6,high),q)
                retreat_attempted=retreat_attempted or dx<-.6
                gref=None
                previous_error=error
        except Stop:
            self.open_jaw()
            raise
        return tip(self.model,self.q()[1:3])

    def warehouse_pick_hover(self,pre,down,radial,vertical,down_radial,reference):
        """Resume the empty approach from a measured, verified near-hover pose."""
        start=self.guard(force=True)
        try:
            self.arm(pre,radial,vertical)
            return
        except Stop as error:
            if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                raise
            self.recheck_warehouse_pick_hover(start,pre,down,down_radial,reference,error)

    def recheck_warehouse_pick_hover(self,start,pre,down,down_radial,reference,error):
        q=self.guard(force=True)
        x,z=tip(self.model,q[1:3])
        px,pz=tip(self.model,pre)
        _,dz=tip(self.model,down)
        if not (self.region=='warehouse' and self.held is None and
                925<=q[0]<=984 and 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and 611<=q[4]<=646 and
                abs(q[4]-reference.tilt)<=2 and max(abs(q[j]-start[j]) for j in (0,3,4))<=3 and
                max(abs(q[j]-pre[j-1]) for j in (1,2))<=(10 if 174.<=px<=197. else 8) and
                down_radial[0]<=x<=down_radial[1] and abs(x-px)<=4.2 and
                51.<=z<=65. and -3.5<=z-pz<=2.2 and z-dz>=12. and
                (self.bus.read2(4,60)&1023)<=85):
            raise error
        for fraction in np.linspace(0.,1.,19):
            axes=tuple(int(round(v+(g-v)*fraction)) for v,g in zip(q[1:3],down))
            try:
                rx,rz=tip(self.model,axes)
            except ValueError:
                raise error
            if not (down_radial[0]<=rx<=down_radial[1] and min(z,dz)-.5<=rz<=z+1.):
                raise error

        def same_cube(a):
            actual=self.q()
            if max(abs(v-g) for v,g in zip(actual,q))>2 or (self.bus.read2(4,60)&1023)>85:
                return None
            match=reference.floor_match(a) or reference.floor_reacquire(a)
            if match is None:
                return None
            box,edge=match
            return dict(cx=box['cx'],bottom=box['bottom'],
                        stability_coordinates=[*edge[0],math.degrees(edge[1])])

        # The arm controller has already held both joints at their actual
        # positions. Require three fresh frames of the same floor cube.
        # The next descent still starts from live encoders and checks its path.
        self.stable(same_cube,(.9,.9,1.6),timeout=2.8)
        self.emit('warehouse_hover_reverified',pose=q,goal=pre,
                  remaining_radial_mm=round(px-x,2),height_difference_mm=round(z-pz,2))

    def pick(self,plan):
        src,tar,x,z=plan['source'],plan['target'],plan['x'],plan['z']
        if src=='warehouse' and self.p.get('warehouse_use_metric_midface',False):
            reference=plan.get('metric_midface_reference')
            if reference is None:
                reference=self.metric_grip_reference(tar)
            else:
                f, live=self.fresh()
                if abs(self.q()[4]-reference.tilt)>2 or not reference.unchanged(live):
                    raise Stop('JAW_CUBE_MOVED','카메라를 다시 맞춘 뒤 같은 큐브가 그대로 있는지 확인하지 못했습니다.')
                edge=getattr(reference,'floor_edge',None)
                self.emit('warehouse_pick_anchor',box=reference.box,pose=self.q(),
                          floor_yaw_deg=None if edge is None else round(math.degrees(edge[1]),2),
                          image=self.capture('warehouse-pick-anchor',f))
            plan['metric_midface_reference']=reference
        if src=='warehouse' and plan.get('warehouse_wide_approach'):
            plan['warehouse_measured_open_tick']=self.open_warehouse_pick_wide()
        else:
            self.open_jaw()
        box=tar['box']
        far=plan.get('far',False)
        near_floor=126. if 'near_tilt' in box else 0.
        tilt=box.get('near_tilt')
        baseline=self.near_floor_edge(tar['pic'],box,tilt) if tilt is not None else None
        if tilt is not None and baseline is None:
            raise Stop('NEAR_LOWER_EDGE','들기 전 큐브의 바닥 모서리를 기준으로 확인하지 못했습니다.')
        radial=(109.,max(167.,x+5.))
        vertical=(max(31.,z-2.7),132.)
        pre,down,_=plan['poses']
        if plan.get('resume_far'):
            contact_z=plan.get('far_contact_z',38.)
            target_q=solve(self.model,x,contact_z,self.q()[1:3])
            ax,az=tip(self.model,self.q()[1:3])
            if not (abs(ax-x)<=2.4 and contact_z-3.<=az<=contact_z+2.8):
                self.arm(target_q,(176.,201.),(32.8,62.),seat_precision=True)
            else:
                self.emit('far_open_pose_within_mm',radial_mm=ax,height_mm=az)
        else:
            if tip(self.model,self.q()[1:3])[1]>90.:
                self.arm_at(min(x,150.),84.,radial,vertical)
            if far:
                hover=solve(self.model,min(x,189.),72.,self.q()[1:3])
                self.arm(hover,(128.,max(198.,x+5.)),(57.,93.),empty_recovery=True)
            down_radial=(max(near_floor,x-12. if far else x-8.),x+6.)
            ref=plan.get('metric_midface_reference')
            floor_entry=(src=='warehouse' and not far and getattr(ref,'floor_edge',None) is not None)
            if floor_entry or (far and getattr(ref,'floor_edge',None) is not None):
                self.warehouse_pick_hover(pre,down,radial,vertical,down_radial,ref)
            else:
                self.arm(pre,radial,vertical,seat_precision=far)
            self.stable(lambda a:self.same_floor(a,tar))
            self.arm(down,down_radial,vertical,
                     seat_precision=far,floor_pick_entry=(floor_entry or far and getattr(ref,'floor_edge',None) is not None))
        f,ground_frame,before=self.stable(lambda a:self.same_floor(a,tar))
        if (src=='warehouse' and tilt is None and getattr(self,'adaptive_warehouse_jaws',False)):
            pose=self.q()
            edge=self.near_floor_edge(ground_frame,before,pose[4])
            if edge is not None:
                baseline=dict(edge=edge,pan=pose[0],tilt=pose[4])
        if far and (abs(before['cx']-box['cx'])>4. or abs(before['bottom']-box['bottom'])>4.):
            raise Stop('FAR_CUBE_MOVED','창고 안쪽에서 집게를 닫기 전에 큐브 위치가 변했습니다.')
        if far:
            self.emit('far_open_approach',pose=self.q(),image=self.capture('far-open',f))
        return self.finish_pick(plan,before,baseline)

    def finish_pick(self,plan,before,baseline=None):
        src,tar,x,z=plan['source'],plan['target'],plan['x'],plan['z']
        box=tar['box']
        far=plan.get('far',False)
        tilt=box.get('near_tilt')
        near_floor=126. if tilt is not None else 0.
        vertical=(max(31.,z-2.7),132.)
        up=plan['poses'][2]
        if src=='warehouse' and self.p.get('warehouse_use_metric_midface',False):
            reference=plan.get('metric_midface_reference')
            if reference is None:
                reference=self.metric_grip_reference(tar)
            x,z=self.correct_metric_grip(plan,reference)
            min_z=27.2 if plan.get('floor_backed_middle') else (28.5 if tilt is not None else 31.)
            vertical=(max(min_z,z-3.2),132.)
            up=solve(self.model,x,z+11.,self.q()[1:3])
        elif plan.get('midface_yaw') is not None:
            if abs(before['cx']-box['cx'])>4. or abs(before['bottom']-box['bottom'])>4.:
                raise Stop('JAW_GEOMETRY','큐브가 밀려서 기존 위치 기준으로 집게를 닫지 않았습니다.')
            x,z,before=self.correct_warehouse_reach(plan,before)
            vertical=(max(31.,z-4.),132.)
            try:
                up=solve(self.model,x,z+11.,self.q()[1:3])
                if far and not 42.<=tip(self.model,up)[1]<=57.:
                    raise ValueError('Outside verified far lift band')
            except ValueError as e:
                raise Stop('OUT_OF_REACH','보정한 위치에서 확인 상승 자세를 계산하지 못했습니다.') from e
            if plan.get('centered_grip'):
                self.probe_warehouse_center(plan,before)
        tick=self.jaw(392,lambda t,l:396<=t<=409 and 108<=l<=196,closing=True)
        if tick is None:
            raise NoLift('NO_CONTACT','집게 폭과 압력이 함께 확인되지 않아 잡기로 판정하지 않았습니다.')
        self.held={'tick':tick,'source':src,'contact':[x,z],'near_pick':tilt is not None,'far_pick':far}
        if far and plan.get('metric_midface_reference') is not None:
            # Closing can settle the cube on the floor. Measure its actual
            # bottom and the loaded arm pose at this instant for the lift.
            f,a,before=self.stable(lambda frame:self.same_floor(frame,tar),(2.5,2.5))
            actual=self.contact_hold(before)
            x,z=tip(self.model,actual[1:3])
            self.held['contact']=[x,z]
            edge=self.near_floor_edge(a,before,actual[4])
            baseline=dict(edge=edge,pan=actual[0],tilt=actual[4]) if edge is not None else None
            up=solve(self.model,x,min(z+15.,55.),actual[1:3])
            self.emit('far_grip_contact',pose=actual,contact_mm=[x,z],bottom_px=before['bottom'],
                      image=self.capture('far-contact',f))
        proof=self.proof_lift(plan,up,before,baseline,(max(near_floor,x-(5.5 if plan.get('far_retry') else 9.)),x+7.),vertical)
        if proof is self.held and self.held.get('lift_proven'):
            return proof
        return self.verify_proof_lift(src,before,baseline,tilt)

    def proof_lift(self,plan,up,before,baseline,radial,vertical):
        self.arm(up,radial,vertical,gripped=True,
                 far_proof=plan.get('far',False),seat_precision=plan.get('far_retry',False))

    def contact_hold(self,before):
        return self.check_hold()

    def verify_proof_lift(self,src,before,baseline=None,tilt=None,*,fixed_view=None):
        heights=[]
        metric=[]
        frames=[]
        spatial=[]
        for _ in range(3):
            q=self.contact_hold(before)
            f,a=self.fresh()
            if fixed_view is not None and (abs(q[0]-fixed_view[0])>1 or abs(q[4]-fixed_view[1])>1):
                raise Stop('LIFT_UNCERTAIN','접촉 때와 카메라 방향이 달라 큐브의 상승량을 비교할 수 없습니다.')
            if tilt is not None:
                found=self.near_lift_measure(a,before,baseline,tilt)
                if found is None:
                    raise Stop('LIFT_UNCERTAIN','가까운 큐브의 들린 높이를 확인하지 못했습니다.')
                heights.append(found['rise_px']);metric.append(found['rise_mm'])
                frames.append(f)
                continue
            lateral=24 if src=='warehouse' and getattr(self,'adaptive_warehouse_jaws',False) else 18
            choices=[v for v in vis.red_boxes(a) if abs(v['cx']-before['cx'])<=lateral
                     and .69<=v['width']/before['width']<=1.32 and
                     before['bottom']-47<=v['bottom']<=before['bottom']+7]
            if src!='warehouse':
                # At shelf pickup the lower support can merge with the target.
                # Verify the held upper component independently in that case.
                v=vis.cargo(a,False)
                choices=[v] if v and v['bottom']<=before['bottom']-8 else []
            if len(choices)!=1:
                raise Stop('LIFT_UNCERTAIN','들기 후 큐브 위치가 불확실해서 자동 재시도하지 않습니다.')
            heights.append(before['bottom']-choices[0]['bottom'])
            if isinstance(baseline,dict) and abs(q[0]-baseline['pan'])<=2 and abs(q[4]-baseline['tilt'])<=1:
                edge=self.near_floor_edge(a,choices[0],q[4])
                if edge is not None and max(edge[4],baseline['edge'][4])<=2.8:
                    rise=edge[3]-baseline['edge'][3]
                    arm_rise=tip(self.model,q[1:3])[1]-self.held['contact'][1]
                    if 7.<=rise<=18. and abs(arm_rise-rise)<=3.:
                        spatial.append(rise)
            frames.append(f)
        metric_proof=len(spatial)==3 and np.ptp(spatial)<=2.
        if self.held.get('far_pick'):
            self.emit('far_lift_measurement',pose=q,rise_px=heights,floor_rise_mm=spatial,
                      image=self.capture('far-after-lift',frames[-1]))
        if fixed_view is not None and np.ptp(heights)>4.:
            raise Stop('LIFT_UNCERTAIN','연속 영상에서 큐브가 들린 위치를 안정적으로 유지하지 못했습니다.')
        if min(heights)<9. and not metric_proof:
            if metric and max(metric)>=4.:
                raise Stop('LIFT_UNCERTAIN','큐브가 바닥에 남았는지 확인하지 못했습니다.')
            raise NoLift('NO_VISUAL_LIFT','짧은 상승에서 큐브가 바닥과 떨어지지 않았습니다.')
        if metric and (min(metric)<7. or max(metric)>23.):
            raise Stop('LIFT_UNCERTAIN','근거리 큐브의 실제 상승량이 영상과 일치하지 않습니다.')
        proof=self.capture('pick-{}'.format(self.sequence),frames[-1])
        self.held['lift_proven']=True
        self.emit('lift_verified',source=src,rise_px=round(float(np.median(heights)),1),
                  rise_mm=round(float(np.median(spatial)),1) if metric_proof else None,image=proof)
        return self.held

    def pick_far_after_stop(self,checkpoint):
        def observe(a):
            b=[v for v in vis.red_boxes(a) if not v['clipped'] and abs(v['cx']-331.)<=13. and
               abs(v['bottom']-checkpoint['bottom'])<=4 and 74<=v['width']<=103]
            return b[0] if len(b)==1 else None
        f,a,box=self.stable(observe,timeout=5.)
        x=checkpoint['radial'];q=self.q()
        yaw=vis.warehouse_yaw(a,box,self.cfg['camera'],q[4])
        if yaw is None or abs(yaw)>13.:
            raise Stop('CUBE_FACE_UNALIGNED','창고 안쪽 큐브 양옆을 잡을 방향이 아닙니다.')
        poses=[solve(self.model,x,h,q[1:3]) for h in (55.5,38.,48.5)]
        self.emit('far_approach_resumed',radial_mm=x,pose=q)
        return self.pick(dict(source='warehouse',target=dict(box=box,frame=f,pic=a),x=x,z=38.,
                              poses=poses,far=True,resume_far=True,midface_yaw=yaw))

    def retry_far_after_stop(self,checkpoint):
        original=cv2.imread(str(checkpoint['photo']))
        before=vis.cargo(original,False) if original is not None else None
        if before is None:raise Stop('RESUME_LOG','첫 집기 직전 큐브 사진이 없습니다.')
        q=self.check_hold();tilt=q[4]
        floor=self.near_floor_edge(original,before,tilt)
        if floor is None:raise Stop('FAR_FLOOR','첫 집기 전 바닥 기준선을 읽지 못했습니다.')
        def supported(a):
            self.check_hold()
            b=vis.cargo(a,False)
            if b is None or not (abs(b['cx']-before['cx'])<=13 and abs(b['bottom']-before['bottom'])<=10):
                return None
            edge=self.near_floor_edge(a,b,tilt)
            if edge is None or abs(edge[3]-floor[3])>5.5:return None
            return b
        _,_,at=self.stable(supported,timeout=6.)
        self.open_jaw()
        f,a,b=self.stable(lambda a:self.same_floor(a,dict(box=at)),timeout=6.)
        x=far_pick_reach(self.p,b,self.cfg['camera'],tilt)+1.2
        if not 181.<=x<=196.:
            raise Stop('OUT_OF_REACH','확인된 창고 안쪽 재시도 경로 밖입니다.')
        yaw=vis.warehouse_yaw(a,b,self.cfg['camera'],tilt)
        if yaw is None or abs(yaw)>15.:
            raise Stop('CUBE_FACE_UNALIGNED','재시도 위치에서 양옆 평면을 확인하지 못했습니다.')
        self.emit('far_retry_started',radial_mm=x,previous_depth=checkpoint['radial'])
        poses=[solve(self.model,x,h,self.q()[1:3]) for h in (55.5,35.5,55.5)]
        return self.pick(dict(source='warehouse',target=dict(box=b,frame=f,pic=a),x=x,z=35.5,
                              poses=poses,far=True,resume_far=True,far_retry=True,far_contact_z=35.5,midface_yaw=yaw))

    def resume_far_lifted(self,q,checkpoint):
        x,z=tip(self.model,q[1:3]);ax=checkpoint['radial']
        if not (960<=q[0]<=975 and 612<=q[4]<=626 and 180.<=x<=198. and 47.<=z<=63. and
                abs(x-ax)<=5. and 396<=q[3]<=409 and self.bus.read2(4,42)==392 and
                max(abs(a-b) for a,b in zip(q[1:3],checkpoint['pose']))<=6):
            raise Stop('RESUME_POSE','멀리 있는 큐브가 들린 자세와 맞지 않습니다.')
        self.held=dict(tick=q[3],source='warehouse',far_pick=True,contact=[ax,35.5])
        self.guard(force=True)
        reference=cv2.imread(str(checkpoint['photo']));before=vis.cargo(reference,False) if reference is not None else None
        if before is None:raise Stop('RESUME_LOG','재시도 직전 큐브 사진이 없습니다.')
        def observe(a):
            self.check_hold()
            b=vis.cargo(a,False)
            if (b is not None and not b['clipped'] and abs(b['cx']-before['cx'])<=15. and
                    16<=before['bottom']-b['bottom']<=49 and .77<=b['width']/before['width']<=1.25):
                return b
        f,_,b=self.stable(observe,timeout=6.)
        self.emit('lift_verified',source='warehouse',rise_px=before['bottom']-b['bottom'],
                  image=self.capture('far-lift-resumed',f))

    def resume_far_retracted(self,q,checkpoint):
        x,z=tip(self.model,q[1:3]);ax=checkpoint['radial']
        if not (960<=q[0]<=975 and 612<=q[4]<=626 and 142.<=x<=167. and 62.<=z<=79. and
                396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','큐브를 당겨 올리다 멈춘 창고 자세와 일치하지 않습니다.')
        self.guard(force=True)
        self.held=dict(tick=q[3],source='warehouse',far_pick=True,contact=[ax,35.5])
        reference=cv2.imread(str(checkpoint['photo']));before=vis.cargo(reference,False) if reference is not None else None
        if before is None:raise Stop('RESUME_LOG','들어 올린 마지막 큐브의 사진이 없습니다.')
        def observe(a):
            self.check_hold()
            b=vis.cargo(a,False)
            if (b is not None and not b['clipped'] and abs(b['cx']-before['cx'])<=29. and
                    1.08<=b['width']/before['width']<=1.68):return b
        f,_,_=self.stable(observe,timeout=5.)
        self.emit('far_retracted_verified',pose=q,image=self.capture('far-retracted',f))

    def resume_third_bay(self,q,checkpoint):
        saved=self.p['single_cube_recipes']['1:2']['approved_reference']
        if not (abs(q[0]-saved['camera_pan_tick'])<=6 and abs(q[4]-self.p['marker_tilt'])<=6 and
                at_travel_height(*q[1:3]) and 396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','3층 큐브를 든 채 1번 적재 구역 앞에 있는 자세가 아닙니다.')
        self.region=Slot(1,3)
        self.held=dict(tick=q[3],source='warehouse',far_pick=True,contact=[checkpoint['radial'],35.5])
        self.guard(force=True)
        def paired(a):
            self.check_hold()
            if vis.cargo(a,True) is None:return None
            marks,lanes=vis.slot_lanes(a)
            lane=marks.get(1)
            # An already stacked red column below the left guide also
            # recognizes the bay if the held cube covers the square.
            support=[b for b in vis.red_boxes(a) if 179<=b['y']<=261 and 284<=b['cx']<=374 and b['height']>=92]
            if lane is not None and not 276<=lane['x']<=384:return None
            return support[0] if len(support)==1 else None
        f,_,_=self.stable(paired,timeout=6.)
        self.emit('stack3_bay_resumed',image=self.capture('stack3-bay-resumed',f))
        self.axis(5,self.p['floor_tilt'],True)

    def leave_failed_pick(self,plan):
        # Do not release/retry unless the same cube has been seen back on its
        # original support. A lost/slipped cube with unknown position stops.
        self.stable(lambda a:self.same_floor(a,plan['target']),(4.,4.))
        self.open_jaw()
        if plan.get('far'):
            self.to_high(startup=True)
        else:
            self.to_high()

    def raise_for_transport(self,hold):
        if self.single_cube_recipe is not None:
            q=self.q()
            x,z=tip(self.model,q[1:3])
            if hold.get('far_pick') and x>179. and z<83.:
                self.check_hold()
                high=solve(self.model,174.,85.,q[1:3])
                self.arm(high,(158.,205.),(max(38.,min(52.,z-4.)),107.),True,
                         warehouse_raise=True,before_travel_height=True)
            elif 925<=q[0]<=975 and 143.<=x<=186. and 41.<=z<80.:
                self.check_hold()
                high=solve(self.model,min(157.,max(143.,x-1.)),87.,q[1:3])
                self.arm(high,(124. if x<155. else 141.,190.),(max(38.,min(58.,z-5.)),104.),
                         True,warehouse_raise=True,before_travel_height=True)
        self.to_high(hold)
        self.axis(5,self.p['marker_tilt'],True)
        self.ensure_visible(True)
        hold.pop('transport_edge',None)
        if self.single_cube_recipe is not None:
            self.emit('transport_height_verified',pose=self.q())

    def placement_observation(self,slot,a,level):
        if not self.confirm_pad(slot,a,allow_unknown=self.single_cube_recipe is not None):
            return None
        b=vis.cargo(a,False)
        if b is None:
            return None
        if level==2:
            b=self.upper_box(a,slot)
            if b is None:
                return None
        try:
            o=self.last_pad.front(a,b)
        except ValueError:
            return None
        return dict(o,cx=o['x'],box=b)

    def upper_box(self,a,slot):
        # When red silhouettes meet, use the next lower support as a static
        # background mask. A merged red body alone is not proof of seating.
        if not hasattr(self,'layer_base'):
            return None
        base=self.layer_base
        h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
        red=((h<11)|(h>=171))&(s>105)&(v>57)
        hb,sb,vb=cv2.split(cv2.cvtColor(base,cv2.COLOR_BGR2HSV))
        clear=~(((hb<11)|(hb>=171))&(sb>99)&(vb>53))
        delta=np.linalg.norm(a.astype(np.float32)-base.astype(np.float32),axis=2)
        keep=red & (clear | (delta>18.))
        support=self.layer_support
        keep[int(support['bottom']-30):]=False
        crop=np.zeros_like(a)
        crop[keep]=a[keep]
        rows=[b for b in vis.red_boxes(crop) if abs(b['cx']-support['cx'])<21]
        return min(rows,key=lambda b:b['y']) if len(rows)==1 else None

    def place(self,dest,hold):
        if dest=='warehouse':
            return self.place_return(hold)
        if self.single_cube_recipe is not None:
            if self.single_cube_recipe.get('mode')=='stack_third':
                from stack_zone1_third import place_third
                return place_third(self,dest,self.single_cube_recipe)
            if self.single_cube_recipe.get('mode')=='stack':
                from stack_zone1 import place_stack
                return place_stack(self,dest,self.single_cube_recipe)
            return self.place_taught_cube(dest,hold,self.single_cube_recipe)
        p=self.profile(dest)
        self.check_hold()
        _,base=self.fresh()
        resuming_floor=self.resume_hover_pending and dest==Slot(1,1)
        if resuming_floor:
            # The known held cube can overlap the slot in this late view.
            # Confirm plate continuity, then use its pre-descent empty image.
            self.confirm_pad(dest,base)
        support=self.slot_box(self.pad_reference if resuming_floor else base,dest,
                              allow_absent=True,level_check=False)
        if dest.level==1 and support is not None:
            raise Stop('BAY_OCCUPIED','적재하려는 바닥이 비어 있지 않습니다.')
        if dest.level==2:
            if support is None:
                raise Stop('NO_SUPPORT','2층을 받칠 첫 큐브가 보이지 않습니다.')
            self.layer_base=base.copy()
            self.layer_support=support
        target=tuple(p['floor'] if dest.level==1 else p['upper'])
        x,z=tip(self.model,target)
        now=self.q()
        rx,rz=tip(self.model,now[1:3])
        at_resume_hover=(resuming_floor and x-7.<=rx<=x+9. and max(35.7,z-6.2)<=rz<=z+22.)
        self.resume_hover_pending=False
        if not at_resume_hover:
            if at_travel_height(*now[1:3]):
                # At floor tilt the high-held cube is above the image. Observe
                # it at marker tilt during the first descent, then return to
                # the measured floor tilt before approaching the seat.
                self.axis(5,self.p['marker_tilt'],True)
                self.ensure_visible(True)
            self.arm_at(min(x,150.),84.,(106.,172.),(75.,132.),True)
            self.axis(5,self.p['floor_tilt'],True)
            _,floor_frame=self.fresh()
            self.confirm_pad(dest,floor_frame)
            self.arm_at(x-1.,z+18.,(128.,x+5.),(z+12.,91.),True)
        if dest==ZONE2_FLOOR:
            return self.finish_zone2_floor()
        contact=lambda a:self.placement_observation(dest,a,dest.level)
        goal_height=30.*(dest.level-1)
        goal_x=p['standing'][0]+self.pad_shift[0] if dest.level==1 else support['cx']
        wanted_front=p['front_depth_mm']
        if dest.level==2:
            measured=self.last_pad.front(base,support)
            wanted_front=measured['xy'][1]
        settled=None
        inset_used=False
        for k in range(8):
            f,a,v=self.stable(contact,(3.8,4.))
            depth=v['xy'][1]-wanted_front
            gap=v['height']-p['pad_zero_mm']-goal_height
            row_limit=p['lip_y']+self.pad_shift[1]-5.
            if abs(v['cx']-goal_x)>11. or depth<-9. or depth>12.:
                raise Stop('PLACE_ALIGNMENT','집게와 놓을 위치의 중심이 맞지 않습니다.')
            rx,rz=tip(self.model,self.q()[1:3])
            if (dest==Slot(1,1) and not inset_used and 5.2<=gap<8. and 4.7<depth<=9.
                    and rz>=37.5 and rx<x+3.):
                nx=x+5.8
                nz=max(40.,rz+.75)
                self.emit('seat_inset_above_lip',dest=dest,forward_mm=round(nx-rx,1),
                          gap_mm=round(gap,1))
                self.arm_seat_at(nx,nz,(x-8.,x+9.),(max(35.4,rz-2.),z+12.))
                inset_used=True
                continue
            if (dest==Slot(1,1) and not inset_used and 8.<=gap<=15. and -2.<=depth<=9.
                    and z+1.5<=rz<=z+8. and rx<x+3.):
                # From the verified raised pose, move inward while retaining
                # clearance. Combining the axes avoids a tiny isolated elbow
                # command that does not overcome servo friction.
                nx=x+6.1
                nz=max(z-2.7,rz-6.0)
                self.emit('seat_inset_approach',dest=dest,forward_mm=round(nx-rx,1),
                          remaining_z_mm=round(nz,1))
                self.arm_seat_at(nx,nz,(x-8.,x+9.),(z-4.,z+12.))
                inset_used=True
                continue
            if (dest==Slot(1,1) and -1.0<=gap<=4.2 and
                    (4.7<depth<=9. or (v['bottom']>row_limit and 1.5<depth<=9.))):
                if inset_used:
                    raise Stop('FRONT_LIP','한 번 안쪽으로 보정한 뒤에도 앞 턱을 넘겼는지 확인되지 않았습니다.')
                rx,rz=tip(self.model,self.q()[1:3])
                nx=min(x+6.5,max(x+5.2,rx+float(np.clip(depth*.65,2.4,6.7))))
                if not x-5.<=rx<nx<=x+7.:
                    raise Stop('PLACE_CORRIDOR','안쪽 보정에 필요한 거리 여유를 확인하지 못했습니다.')
                clearance=max(z+4.5,rz+9.5)
                allowed=(x-8.,x+8.)
                height=(35.4,z+12.)
                self.emit('seat_inset',dest=dest,forward_mm=round(nx-rx,1),
                          rise_mm=round(clearance-rz,1))
                initial=solve(self.model,rx,clearance,self.q()[1:3])
                self.arm(initial,(x-8.,min(160.,x+12.)),height,True,seat_raise=True)
                _,a2,v2=self.stable(contact,(3.8,4.))
                if v2['height']-p['pad_zero_mm']<4.3:
                    raise Stop('FRONT_LIP','안쪽으로 옮기기 전에 큐브와 턱의 여유를 확인하지 못했습니다.')
                self.arm_seat_at(nx,max(z-2.7,clearance-7.),(x-8.,x+9.),(z-4.,z+12.))
                inset_used=True
                continue
            if -1.8<=gap<=4.2 and abs(depth)<=4.7:
                if dest.level==1 and v['bottom']>row_limit:
                    raise Stop('FRONT_LIP','큐브 앞모서리가 앞 턱을 넘었는지 확인되지 않았습니다.')
                yaw=self.last_pad.yaw(a,v['box'])
                if yaw is None and dest.level==1:
                    yaw=self.last_pad.upright_edge_yaw(a,v['box'])
                if yaw is None or abs(yaw)>6.:
                    raise Stop('PLACE_YAW','큐브 면이 뒤벽과 평행한지 확인하지 못했습니다.')
                settled=(f,v,yaw)
                break
            if gap<-1.8 or gap>37:
                raise Stop('PLACE_HEIGHT','큐브와 받침 사이 높이가 검증된 범위를 벗어났습니다.')
            rx,rz=tip(self.model,self.q()[1:3])
            nx,nz,window=placement_step(dest,(x,z),(rx,rz),depth,gap)
            self.emit('seat_approach',dest=dest,gap_mm=round(gap,1),
                      front_delta_mm=round(depth,1),target_z_mm=round(nz,1))
            if dest==Slot(1,1) and gap<=9.:
                self.arm_seat_at(nx,nz,(x-10.,x+8.),window)
            else:
                self.arm_at(nx,nz,(x-10.,x+8.),window,True)
        if settled is None:
            raise Stop('PLACE_NOT_SEATED','제한된 하강 안에서 놓을 위치를 확인하지 못했습니다.')
        f,before,yaw=settled
        self.emit('seat_verified',dest=dest,depth_mm=round(before['xy'][1],1),
                  yaw_deg=round(yaw,1),gap_mm=round(before['height']-p['pad_zero_mm']-goal_height,1))
        actual=tip(self.model,self.q()[1:3])
        # After release, verify the stationary polygon and the layer count
        # independently of the held-cube measurement.
        after=self.release_and_clear(dest,goal_x,p,support)
        self.placements[(dest.zone,dest.level)]={'contact':actual,**after}
        return after

    def finish_zone2_floor(self):
        dest=ZONE2_FLOOR
        p=self.profile(dest)
        target=tip(self.model,p['floor'])
        goal_x=p['standing'][0]+self.pad_shift[0]
        wanted_front=zone2_floor_depth(p)
        for _ in range(12):
            observations=[]
            def measure(a):
                o=self.placement_observation(dest,a,1)
                if o is None:
                    observations.clear()
                    return None
                pose=self.last_pad.front_face_pose(a,o['box'])
                observations[:]=observations[-4:]+[(o,pose)]
                return o if len(observations)==5 else None
            f,_,v=self.stable(measure,(3.8,4.))
            depth=float(np.median([o['xy'][1] for o,_ in observations]))-wanted_front
            gap=float(np.median([o['height'] for o,_ in observations]))-p['pad_zero_mm']
            fits=[pose for _,pose in observations if zone2_level_face(pose)]
            pose=None
            if len(fits)>=3:
                pose=dict(yaw_deg=float(np.median([r['yaw_deg'] for r in fits])),
                          tilt_deg=max(r['tilt_deg'] for r in fits),
                          rear_clearance_mm=float(np.median([r['rear_clearance_mm'] for r in fits])))
            rx,rz=tip(self.model,self.q()[1:3])
            if abs(v['cx']-goal_x)>11. or not -9.<=depth<=12.:
                raise Stop('PLACE_ALIGNMENT','집게와 놓을 위치의 중심이 맞지 않습니다.')
            if not -1.8<=gap<=37.:
                raise Stop('PLACE_HEIGHT','2번 바닥까지 남은 높이가 검증 범위를 벗어났습니다.')
            if gap<=2.5 and abs(depth)<=ZONE2_DEPTH_TOL:
                if v['bottom']>p['lip_y']+self.pad_shift[1]-5.:
                    raise Stop('FRONT_LIP','큐브가 2번 앞 턱을 넘었는지 확인하지 못했습니다.')
                if pose is None:
                    raise Stop('ZONE2_LEVEL','큐브가 반듯한지 확인되지 않아 집게를 열지 않았습니다.')
                if len(fits)<4 or sum(r['rear_clearance_mm']>=ZONE2_WALL_MIN for r in fits)<4:
                    raise Stop('ZONE2_WALL','2번 뒤벽과의 여유가 여러 영상에서 확인되지 않아 멈췄습니다.')
                self.emit('seat_verified',dest=dest,depth_mm=round(wanted_front+depth,1),
                          yaw_deg=round(pose['yaw_deg'],1),gap_mm=round(gap,1),
                          rear_clearance_mm=round(pose['rear_clearance_mm'],1),
                          image=self.capture('zone2-before-open',f))
                after=self.release_and_clear(dest,goal_x,p,None)
                self.placements[(dest.zone,dest.level)]={'contact':(rx,rz),**after}
                return after
            nx,nz,window=zone2_floor_step(target,(rx,rz),depth,gap,pose)
            self.emit('seat_approach',dest=dest,gap_mm=round(gap,1),front_delta_mm=round(depth,1),
                      face=pose,goal_mm=[round(nx,1),round(nz,1)])
            reach=(target[0]-10.5,target[0]+7.)
            if nx<rx and nz>rz:
                start=self.q()[1:3]
                self.arm(solve(self.model,nx,nz,start),(reach[0],rx+.6),
                         (max(35.4,rz-2.4),window[1]),True,seat_raise=True,seat_precision=True)
            elif gap<=9. or nx!=rx:
                self.arm_seat_at(nx,nz,reach,window)
            else:
                self.arm_at(nx,nz,reach,window,True)
            after=tip(self.model,self.q()[1:3])
            if math.hypot(after[0]-rx,after[1]-rz)<.65:
                raise Stop('ZONE2_NO_PROGRESS','작은 보정 뒤 팔이 실제로 움직이지 않아 멈췄습니다.')
        raise Stop('PLACE_NOT_SEATED','제한된 하강 안에서 놓을 위치를 확인하지 못했습니다.')

    def place_taught_cube(self,slot,hold,recipe):
        """Follow one measured route. Vision confirms the pad and the release."""
        p=self.profile(slot)
        self.check_hold()
        _,empty=self.fresh()
        self.confirm_pad(slot,empty)
        resume=self.resume_hover_pending
        self.resume_hover_pending=False
        if self.slot_box(self.pad_reference if resume else empty,slot,allow_absent=True,
                         level_check=False) is not None:
            raise Stop('BAY_OCCUPIED','1번 바닥이 비어 있지 않습니다.')
        x=float(recipe['radial_mm'])
        high,pre=recipe['hover_z_mm']
        lane=(x-10.,x+4.)
        if not resume:
            self.axis(5,self.p['marker_tilt'],True)
            self.ensure_visible(True)
            self.arm_at(x,high,(106.,173.),(76.,132.),True)
            self.axis(5,self.p['floor_tilt'],True)
            _,a=self.fresh()
            self.confirm_pad(slot,a)
            self.arm_at(x,pre,lane,(53.,93.),True)
        goal_x=p['standing'][0]+self.pad_shift[0]
        lip=p['lip_y']+self.pad_shift[1]
        seat=None
        heights=recipe['landing_z_mm']
        if resume:
            _,z0=tip(self.model,self.q()[1:3])
            heights=[None]+[z for z in heights if z<z0-.8]
        for z in heights:
            if z is not None:
                self.arm_at(x,z,lane,(36.,65.),True)
            f,a,v=self.stable(lambda img:self.placement_observation(slot,img,slot.level))
            gap=v['height']-p['pad_zero_mm']
            depth=v['xy'][1]-p['front_depth_mm']
            self.emit('fixed_landing_check',slot=slot,z_mm=z,gap_mm=round(gap,1),
                      front_delta_mm=round(depth,1))
            if abs(v['cx']-goal_x)>10. or not -9.<=depth<=8. or gap< -2.:
                raise Stop('PLACE_ALIGNMENT','큐브가 저장한 1번 바닥 경로와 맞지 않습니다.')
            if gap>2.4:
                continue
            if abs(depth)>6. or v['bottom']>lip-5.:
                raise Stop('FRONT_LIP','큐브가 앞 턱을 넘겨 충분히 안쪽에 있지 않습니다.')
            yaw=self.last_pad.yaw(a,v['box'])
            if yaw is None:
                yaw=self.last_pad.upright_edge_yaw(a,v['box'])
            if yaw is None or abs(yaw)>6.:
                raise Stop('PLACE_YAW','집게를 열기 전에 큐브 방향이 평행한지 확인하지 못했습니다.')
            seat=(yaw,gap)
            break
        if seat is None:
            raise Stop('PLACE_NOT_SEATED','저장한 경로 끝에서 바닥 접촉 높이를 확인하지 못했습니다.')
        self.emit('seat_verified',dest=slot,yaw_deg=round(seat[0],1),gap_mm=round(seat[1],1))
        q=self.q()
        result=self.release_and_clear(slot,goal_x,p,None)
        self.placements[(slot.zone,slot.level)]={'contact':tip(self.model,q[1:3]),**result}
        return result

    def finish_taught_release(self,slot):
        p=self.profile(slot)
        goal_x=p['standing'][0]+self.pad_shift[0]
        def dropped(a):
            if self.bus.read2(4,60)&1023>35:
                return None
            v=self.placement_observation(slot,a,1)
            return v if (v is not None and -5.<=v['height']-p['pad_zero_mm']<=2.4 and
                         abs(v['cx']-goal_x)<=9. and
                         v['bottom']<=p['lip_y']+self.pad_shift[1]-3.) else None
        _,_,before=self.stable(dropped,timeout=8.)
        self.emit('resting_before_clearance',slot=slot)
        self.resume_release_pending=False
        return self.release_and_clear(slot,goal_x,p,None,released_box=before['box'])

    def release_and_clear(self,slot,x,p,support,released_box=None):
        candidate=released_box
        already_open=released_box is not None
        stages=((434,424),(478,466)) if already_open else ((411,405),(434,424),(478,466))
        for goal,threshold in stages:
            skip=already_open and self.q()[3]>=threshold and (self.bus.read2(4,60)&1023)<=35
            if not skip and self.jaw(goal,lambda tick,load:tick>=threshold and load<=180) is None:
                raise Stop('RELEASE_JAW','놓기 중 집게 폭을 확인하지 못했습니다.')
            self.held=None
            def measure(a):
                if not self.confirm_pad(slot,a,allow_unknown=self.single_cube_recipe is not None):
                    return None
                b=self.slot_box(a,slot,allow_absent=True)
                if b is None or abs(b['cx']-x)>(9. if already_open else 8.) or b['bottom']>p['lip_y']+self.pad_shift[1]-3.:
                    return None
                if slot.level==2 and abs(b['bottom']-support['bottom'])>4.:
                    return None
                return b
            f,_,b=self.stable(measure,timeout=8. if self.single_cube_recipe is not None else 3.7)
            if candidate is not None and max(abs(b[k]-candidate[k]) for k in ('cx','bottom'))>4.:
                raise Stop('SLID_ON_RELEASE','집게를 여는 동안 큐브가 밀렸습니다.')
            candidate=b
        if self.single_cube_recipe is not None and slot==Slot(1,1):
            q=self.guard(force=True)
            x0,z0=tip(self.model,q[1:3])
            if not (q[3]>=466 and abs(q[0]-p['pan'])<=5 and
                    abs(q[4]-self.p['floor_tilt'])<=5 and 137.<=x0<=163. and 36.<=z0<=91.):
                raise Stop('ARM_PATH','빈 집게가 1번 적재 후 상승 경로에 있지 않습니다.')
            self.emit('released_verified',slot=slot,center_px=[candidate['cx'],candidate['bottom']])
            if z0<84.:
                self.arm(solve(self.model,min(x0,155.),86.,q[1:3]),(128.,169.),
                         (max(35.5,z0-2.),104.),empty_recovery=True)
            self.to_high(startup=True)
        else:
            self.to_high()
        f,a,after=self.stable(measure,timeout=8. if self.single_cube_recipe is not None else 3.7)
        if max(abs(after[k]-candidate[k]) for k in ('cx','bottom'))>4.:
            raise Stop('SLID_ON_WITHDRAW','팔을 뗄 때 큐브 위치가 바뀌었습니다.')
        evidence=self.capture('zone{}-layer{}'.format(slot.zone,slot.level),f)
        yaw=self.last_pad.yaw(a,after) if slot.level==1 else None
        if yaw is None and slot.level==1:
            yaw=self.last_pad.upright_edge_yaw(a,after)
        if slot.level==1 and (yaw is None or abs(yaw)>6.):
            self.emit('released_unverified',dest=slot,image=evidence)
            raise Stop('FINAL_YAW','놓은 후 큐브가 벽과 평행한지는 확인되지 않았습니다.')
        return dict(image=evidence,center_px=[round(after['cx'],1),after['bottom']],
                    wall_yaw_deg=None if yaw is None else round(yaw,1))

    def place_return(self,hold):
        # A return landing location is chosen from a visibly empty 30 mm
        # footprint, rather than reusing the original three pickup locations.
        from warehouse_return_vision import fit_cube_bottom
        self.check_hold()
        camera=self.cfg['camera']
        previous=None
        sign=None
        yy=None
        for _ in range(8):
            def read(a):
                g=vis.warehouse(a,self.wref)
                return None if g is None or not g[2] else dict(cx=float(np.mean(g[0][:,0])),
                                      bottom=float(np.mean(g[0][:,1])),geom=g)
            _,a,v=self.stable(read,(4.,4.))
            (l,r),side,_=v['geom']
            if previous is not None and not 1.4<=(v['cx']-previous)*sign<=52.:
                raise Stop('RETURN_TRACKING','빈 공간을 찾는 중 창고 테두리가 예상대로 움직이지 않았습니다.')
            stationary=[b for b in vis.warehouse_objects(a,v['geom']) if b['y']>105]
            measured=[vis.warehouse_point((b['cx'],b['bottom']),camera) for b in stationary]
            for pixel in (299,273,249):
                edges=np.array([l[0],r[0]])+(pixel-np.array([l[1],r[1]]))*side[:,0]/side[:,1]
                point=vis.warehouse_point((331,pixel),camera)
                if (edges[0]+72<331<edges[1]-72 and pixel>max(l[1],r[1])+95 and
                        all(np.linalg.norm(point-ob)>45. for ob in measured)):
                    yy=pixel
                    break
            if yy is not None:
                break
            # Move only with the tape measured and with proven carry height.
            # A full or partly occluded return area is not an invitation to
            # search past the station bounds.
            if sign is None:
                sign=1 if v['cx']<337. else -1
            if not 210.<=v['cx']<=441.:
                break
            previous=v['cx']
            self.pulse(sign,21.,False,holding=True)
        if yy is None:
            raise Stop('RETURN_FLOOR_OCCUPIED','창고에서 기존 큐브와 45mm 이상 떨어진 빈 위치를 확인하지 못했습니다.')
        x=pick_reach(self.p,dict(clipped=False,bottom=yy))
        self.arm_at(min(x,150.),83.,(106.,max(170.,x+7.)),(73.,132.),True)
        self.arm_at(x,50.,(x-14.,x+8.),(43.,87.),True)
        for _ in range(7):
            f,a=self.fresh()
            rows=fit_cube_bottom(a,self.cfg['camera'],331,self.q()[4])
            rows=[q for q in rows if abs(q[0]-331)<=12 and q[5]<=3.5]
            if len(rows)!=1:
                raise Stop('RETURN_CUBE_UNKNOWN','창고 바로 위 큐브 밑면을 확인하지 못했습니다.')
            obs=rows[0]
            dz=obs[4]-6.43
            if -1.1<=dz<=3.3 and abs(obs[1]-yy)<=13.:
                break
            if not 0<dz<31.:
                raise Stop('RETURN_HEIGHT','창고 내려놓기 높이가 확인 범위를 벗어났습니다.')
            rx,rz=tip(self.model,self.q()[1:3])
            self.arm_at(rx,rz-min(6.,max(1.,dz-2.)),(x-7.,x+8.),(31.,55.),True)
        else:
            raise Stop('RETURN_NOT_SEATED','창고 바닥 위치까지 확인하지 못했습니다.')
        self.open_jaw()
        self.to_high()
        def observe(a):
            rows=[b for b in self.warehouse_sample(a,full=True)
                  if abs(b['cx']-331)<=16 and abs(b['bottom']-yy)<=16]
            return rows[0] if len(rows)==1 else None
        f,_,b=self.stable(observe)
        self.returns+=1
        return dict(image=self.capture('returned-{}'.format(self.returns),f),
                    center_px=[b['cx'],b['bottom']])
