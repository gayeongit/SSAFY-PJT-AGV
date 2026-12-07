"""Raise to the measured road-wall travel pose before centering the camera."""
import time

import cv2
import numpy as np

from camera_motion import (CameraMotion, LIMITS, NEUTRAL_TILT, TOLERANCE,
                           _check_look_start, ticks)
from grasp_hardware import angle
from look_hardware import new_servo_bus


TRAVEL = (598, 344)
TRAVEL_BAND = ((594, 606), (341, 351))
LOAD_CAPS = {1: 270, 2: 365, 3: 275, 4: 230, 5: 220}


def at_travel_height(shoulder, elbow):
    return all(lo <= v <= hi for v, (lo, hi) in zip((shoulder, elbow), TRAVEL_BAND))


def _near_travel(s,e):
    return 591<=s<=612 and 336<=e<=357


def _extended_empty(model, current, empty):
    s,e=current
    if not (empty and 802<=s<=822 and 615<=e<=635):
        return False
    x,_,z=model.check_pose([angle(s),angle(e)])
    return 185<x<=218 and 100<=z<=115


def lift_plan(model, current, empty=False):
    """Reference comes from the measured travel posture, not a modeled wall gap."""
    s, e = current
    if at_travel_height(s, e):
        return []
    if _near_travel(s,e):
        return [TRAVEL]
    if not (595 <= s <= 925 and 325 <= e <= 650):
        raise RuntimeError('현재 팔 자세에서 벽 넘김 높이로 올리는 경로가 확인되지 않았습니다.')
    start_x, _, start_z = model.check_pose([angle(s), angle(e)])
    extended=_extended_empty(model,current,empty)
    if not extended and not (102 <= start_x <= 184 and 31 <= start_z <= 129):
        raise RuntimeError('현재 팔 높이가 기준 상승 경로의 범위를 벗어났습니다.')
    points = [(835,550),TRAVEL] if s >= 881 and e >= 594 else [TRAVEL]
    start=(s,e)
    peak=float(start_z)
    radial_cap=float(start_x)+1. if extended else 185.
    for goal in points:
        for k in range(1,61):
            q=[round(a+(b-a)*k/60.) for a,b in zip(start,goal)]
            x,_,z=model.check_pose([angle(v) for v in q])
            if not (102<=x<=radial_cap and peak-2.<=z<=131):
                raise RuntimeError('벽 넘김 자세까지 계속 올라가는 팔 경로가 확인되지 않았습니다.')
            peak=max(peak,float(z))
        start=goal
    return points


def _red_held(frame, high):
    if not frame or frame.get('frame') is None:
        return False
    image=frame['frame']
    if image.shape[:2]!=(360,640):
        return False
    h,s,v=cv2.split(cv2.cvtColor(image[:,230:449],cv2.COLOR_BGR2HSV))
    mask=(((h<11)|(h>168))&(s>112)&(v>57)).astype(np.uint8)
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if (69<=w<=216 and 292<=230+x+w/2.<=395
                and cv2.contourArea(contour)>= (1000 if high else 3600)
                and ((y<42 and y+h<=160) if high else (h>=58 and y+h<351))):
            return True
    return False


class CenterAlignment:
    """The caller owns the chassis lock; this job never touches wheels or jaw."""

    def __init__(self, model, bus_factory=None, clip=None, clock=time):
        self.model=model
        self.factory=bus_factory or (lambda:new_servo_bus((1,2,3,5)))
        self.clip=clip
        self.clock=clock

    def run(self, front, tilt, other_front, frame, cancel, emit):
        if not LIMITS[5][0]<=tilt<=LIMITS[5][1]:
            raise RuntimeError('중앙 정렬의 카메라 위아래 각도를 확인해 주세요.')
        motion=CameraMotion(bus_factory=self.factory,clock=self.clock,cancel=cancel,emit=lambda _:None)
        with motion._session(recovery_allowed=True) as start:
            targets=motion._fixed_targets(front)
            # The accepted zone-3 release has a separate left angle (tick 32).
            # It is a permitted departure for CENTER only, after the arm is high.
            if not 29<=start[1]<targets['left']:
                _check_look_start(start[1],targets,TOLERANCE,other_front)
            bus=motion.bus
            clip=self.clip
            if clip is None:
                from arm_limits import clip_arm_goal
                clip=clip_arm_goal
            job=_Lift(self.model,motion,clip,frame,emit)
            goal={1:targets['center'],5:ticks(tilt)}
            if any(not motion.bounds[j][0]<=goal[j]<=motion.bounds[j][1] for j in (1,5)):
                raise RuntimeError('저장된 중앙 각도가 설치된 관절 범위를 벗어났습니다.')
            result=job.raise_before_turn(start)
            job.high_guard()
            if job.loaded:
                job.confirm_red(high=True)
            emit('팔 높이 확인 완료 · 카메라를 중앙으로 맞추는 중')
            measured={1:motion.read(1),5:motion.read(5)}
            pan_goal={1:goal[1],5:measured[5]}
            # Leave the grip angle and tilt as they were during the pan.
            motion._prepare((1,),[('center_pan',pan_goal)],speed=125)
            motion.move('center_pan',pan_goal,(1,),monitor=job.high_guard)
            motion._prepare((5,),[('look_center',goal)],speed=90)
            final=motion.move('look_center',goal,(5,),monitor=job.high_guard)
            job.high_guard()
            return dict(final,arm_raised=True,arm_motion=result['moved'],
                        arm_positions={j:motion.read(j) for j in (2,3)},
                        gripping_red_cube=job.loaded)


class _Lift:
    def __init__(self,model,motion,clip,frame,emit):
        self.model,self.m,self.clip,self.frame,self.emit=model,motion,clip,frame,emit
        self.b=motion.bus
        self.clock=motion.clock

    def pose(self):
        self.m.check_cancel()
        return {j:self.m.read(j) for j in (1,2,3,4,5)}

    def feedback(self, axes, allow_disabled=False):
        self.m.check_cancel()
        for j in axes:
            torque=self.b.read1(j,40)
            if (self.b.read1(j,65) or torque not in ((0,1) if allow_disabled else (1,))
                    or self.b.read2(j,60)&1023 > LOAD_CAPS[j]):
                raise RuntimeError('관절 {}의 움직임을 안정적으로 확인하지 못했습니다.'.format(j))
        if self.loaded and (self.b.read1(4,40)!=1 or self.b.read2(4,42)!=392
                            or abs(self.m.read(4)-self.jaw)>3 or self.b.read2(4,60)&1023<108):
            raise RuntimeError('큐브를 잡은 힘이 바뀌어 정렬을 중지했습니다.')

    def high_guard(self):
        self.feedback((2,3))
        if not at_travel_height(self.m.read(2),self.m.read(3)):
            raise RuntimeError('회전 중 팔이 벽 넘김 높이를 벗어났습니다.')

    def confirm_red(self, high=False):
        deadline=self.clock.monotonic()+1.25
        seen=set()
        while self.clock.monotonic()<deadline:
            self.m.check_cancel()
            f=self.frame()
            if (f and f.get('frame_id') not in seen and
                    0<=self.clock.monotonic()-f.get('captured_at',-100.)<=.55
                    and _red_held(f,high)):
                seen.add(f['frame_id'])
                if len(seen)>=2:return
            self.m.pause(.065)
        raise RuntimeError('집게에 들린 빨간 큐브를 새 영상에서 확인하지 못했습니다.')

    def write(self,j,tick):
        self.b.write2(j,42,tick)
        if self.b.read2(j,42)!=tick and self.b.read2(j,42)!=tick:
            raise RuntimeError('관절 {}의 목표 위치를 확인하지 못했습니다.'.format(j))

    def model_point(self,s,e):
        x,_,z=self.model.check_pose([angle(s),angle(e)])
        return float(x),float(z)

    def raise_before_turn(self,start):
        p=self.pose()
        self.jaw=p[4]
        jaw_goal=self.b.read2(4,42)
        self.loaded=398<=self.jaw<=408 and jaw_goal==392
        if not self.loaded and not(468<=self.jaw<=482 and 468<=jaw_goal<=486):
            raise RuntimeError('집게가 비었거나 빨간 큐브를 안정적으로 잡은 상태인지 확인해 주세요.')
        if self.loaded:
            self.feedback((2,3,4))
            # Before moving a low held cube, require independent live evidence.
            if not at_travel_height(p[2],p[3]):self.confirm_red()
        else:
            self.feedback((2,3),allow_disabled=True)
        bounds={j:(self.b.read2(j,9),self.b.read2(j,11)) for j in (2,3)}
        plan=lift_plan(self.model,(p[2],p[3]),empty=not self.loaded)
        extended=_extended_empty(self.model,(p[2],p[3]),empty=not self.loaded)
        if any(not 0<=bounds[j][0]<=v<=bounds[j][1]<=1023
               for s,e in [(p[2],p[3])]+plan for j,v in ((2,s),(3,e))):
            raise RuntimeError('팔 관절 이동 범위가 확인되지 않았습니다.')
        if plan and self.m._needs_tilt_recovery(start):
            # Only tilt away from the low arm; never rotate it at this height.
            recovered=dict(start)
            recovered[5]=NEUTRAL_TILT+TOLERANCE
            self.m._prepare((5,),[('tilt_recovery',recovered)],speed=90)
            self.m.move('tilt_recovery',recovered,(5,),recovering=True)
            p=self.pose()
        # A reboot can leave the empty upper joints relaxed. Set a goal at
        # their measured present angle first, then energize each for holding.
        old={j:self.b.read2(j,46) for j in (2,3)}
        prepared=[]
        start_x,start_z=self.model_point(p[2],p[3])
        try:
            self.emit('벽을 넘는 높이까지 팔을 올리는 중')
            for j in (2,3):
                self.m.check_cancel()
                if plan or self.b.read1(j,40)==0:
                    self.write(j,p[j]);prepared.append(j)
                    self.b.write2(j,46,53 if j==2 else 48)
                    if self.b.read1(j,40)==0:
                        self.m.check_cancel()
                        self.b.write1(j,40,1)
            self.feedback((2,3))
            for i,target in enumerate(plan):
                final=i==len(plan)-1
                q=self.pose()
                if not final or not _near_travel(q[2],q[3]):
                    self._ramp(target,bounds,p,start_x,start_z,final=final,extended=extended)
                if final:
                    self._settle_high(p,bounds)
            self.high_guard()
        except BaseException:
            for j in prepared:
                self.b.write2(j,42,self.m.read(j))
            raise
        finally:
            for j in prepared:
                # Zero is a read-only power-on value on the installed driver.
                # Leave the bounded speed in place if it cannot be restored.
                if 1<=old[j]<=1500:
                    self.b.write2(j,46,old[j])
        # Bring a clipped high cube into view with tilt only, before any pan.
        if self.loaded and self.m.read(5)>560:
            q={1:self.m.read(1),5:556}
            self.m._prepare((5,),[('inspect_held_cube',q)],speed=90)
            self.m.move('inspect_held_cube',q,(5,),monitor=self.high_guard)
        return dict(moved=bool(plan))

    def _settle_high(self,fixed,bounds):
        q=self.pose()
        if not _near_travel(q[2],q[3]):
            raise RuntimeError('팔이 다시 맞출 수 있는 높이까지 도달하지 못했습니다.')
        for j,goal in zip((2,3),TRAVEL):
            if not(bounds[j][0]<=goal<=bounds[j][1] and self.clip(j,q[j],goal,q[5-j],q[5])[0]==goal):
                raise RuntimeError('높은 자세에 설치된 관절 제한이 걸렸습니다.')
        for j,goal in zip((2,3),TRAVEL):
            self.write(j,goal)
        until=self.clock.monotonic()+2.5
        count=0
        while self.clock.monotonic()<until:
            q=self.pose()
            self.feedback((2,3))
            if not(_near_travel(q[2],q[3]) and abs(q[1]-fixed[1])<=2 and abs(q[5]-fixed[5])<=2):
                raise RuntimeError('벽 넘김 높이에 맞추는 동안 다른 움직임이 감지됐습니다.')
            count=count+1 if (596<=q[2]<=604 and 343<=q[3]<=349) else 0
            if count>=3:return
            self.m.pause(.07)
        raise RuntimeError('팔을 벽 넘김 높이에 고정하지 못했습니다.')

    def _ramp(self,target,bounds,fixed,start_x,start_z,final,extended=False):
        p=self.pose();ss,ee=p[2],p[3];ts,te=target
        if ss<=ts:
            if final and at_travel_height(ss,ee):return
            raise RuntimeError('안전한 상승 방향으로 어깨를 움직일 수 없습니다.')
        ratio=float(ee-te)/(ss-ts)
        if not -.65<=ratio<=(1.42 if extended else 1.37):
            raise RuntimeError('어깨와 팔꿈치가 함께 올라갈 수 있는 자세가 아닙니다.')
        lo_e,hi_e=sorted((ee,te))
        deadline=self.clock.monotonic()+20.
        progress_time=self.clock.monotonic()
        best_progress=-1
        e_sign=-1 if te<ee else 1
        previous,last_health={},0.
        while self.clock.monotonic()<deadline:
            self.m.check_cancel()
            s,e=self.m.read(2),self.m.read(3)
            x,z=self.model_point(s,e)
            now=self.clock.monotonic()
            error=e-(ee+ratio*(s-ss))
            near_floor=z<61.
            if extended:
                cap=max(186.,start_x+2.)
            else:
                cap=min(186.,start_x+5.) if near_floor else 186.
            if not (ts-9<=s<=ss+4 and lo_e-10<=e<=hi_e+8 and
                    abs(error)<=13 and 99<=x<=cap and max(30.4,start_z-2.9)<=z<=134.):
                raise RuntimeError('팔이 확인된 상승 범위를 벗어나 회전하지 않았습니다.')
            if now-last_health>=.16:
                self.feedback((2,3))
                if (abs(self.m.read(1)-fixed[1])>2 or abs(self.m.read(5)-fixed[5])>2):
                    raise RuntimeError('팔을 올리는 동안 회전이나 카메라 각도가 변했습니다.')
                last_health=now
            reached=(_near_travel(s,e) and s<=ts+6 if final else
                     s<=ts+6 and abs(e-te)<=5)
            if reached and abs(error)<=6.5:
                if not final:
                    self.write(2,s);self.write(3,e)
                    self.m.pause(.24)
                return
            progress=(ss-s)+abs(ee-e)
            if progress>best_progress:
                best_progress,progress_time=progress,now
            if now-progress_time>1.9:
                raise RuntimeError('팔 관절이 목표 높이로 움직이지 않아 회전하지 않았습니다.')
            us=s if error>3.6 or s<=ts else max(ts-7,s-21)
            edge=te+e_sign*6
            ue=(e if (e_sign*(te-e)<=0 or error*e_sign>3.4) else
                max(edge,e-17) if e_sign<0 else min(edge,e+16))
            for _ in range(30):
                gx,gz=self.model_point(us,ue)
                if gx>cap+4 and us<s:
                    us+=1
                elif gz<max(31.,start_z-2.) and ue<e:
                    ue+=1
                elif gz>134 and us<s:
                    us+=1
                else:break
            gx,gz=self.model_point(us,ue)
            if not (98<=gx<=cap+4 and max(31.,start_z-2.4)<=gz<=134.):
                raise RuntimeError('설치된 범위에서 다음 상승 목표를 만들지 못했습니다.')
            for j,g,pos,other in ((2,us,s,e),(3,ue,e,s)):
                if not (bounds[j][0]<=g<=bounds[j][1] and self.clip(j,pos,g,other,fixed[5])[0]==g):
                    raise RuntimeError('설치된 관절 제한 때문에 회전하지 않았습니다.')
                if previous.get(j)!=g:
                    self.write(j,g)
                    previous[j]=g
            self.m.pause(.019)
        raise RuntimeError('팔 높이를 확인하기 전에 제한 시간이 지났습니다.')
