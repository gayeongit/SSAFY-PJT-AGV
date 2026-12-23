"""Measured low-arm descent shared by all three first-floor loading bays."""
from functools import lru_cache
import time

from loading_mission import Stop
from loading_motion import FEEDBACK_GRACE_S, solve, tip


FLOOR_DEPTH_TOLERANCE_MM = 5.0
FLOOR_DESCENT_MIN_Z_MM = 28.0
FLOOR_ELBOW_MAX_TICK = 600
FLOOR_BOARD_TILT_RANGE = (611,632)
# transfer-f7bf683a6303: the operator confirmed support at (863,532).
# Arm-model Z in mm, not the height of the cube above the board.
FLOOR_SEAT_MAX_MM = 39.51
UPPER_SEAT_HEADROOM_MM = round(FLOOR_SEAT_MAX_MM - 34.42, 2)


class FirstFloorDescent:
    def floor_view_matches(self,pose):
        """Only reuse the actual pitch of this transfer's verified floor view."""
        reference=(self.held or {}).get('checked_floor_seat')
        return (reference is not None and self.region==self.destination and self.destination.level==1
                and max(abs(pose[i]-reference[i]) for i in (0,4))<=2)

    def seat_height_max(self,target_z):
        return FLOOR_SEAT_MAX_MM if self.destination.level==1 else target_z+UPPER_SEAT_HEADROOM_MM

    def first_floor_route(self):
        """Replay the measured zone 2 descent in each bay's own depth corridor."""
        recipe=self.p['first_floor_descent']
        reference=self.p['cube_transfer_targets']['{}:1'.format(recipe['reference_zone'])]['release'][1:3]
        offset=self.floor_depth-round(tip(self.model,reference)[0],1)
        path=[]
        for axes in (*recipe['approach_ticks'],recipe['release_ticks']):
            x,z=tip(self.model,axes)
            path.append(solve(self.model,x+offset,z,axes) if offset else tuple(axes))
        return path

    def lower_from_floor_reference(self,route,*,approach_only):
        """Short paired moves with measured elbow take-up, as on the direct zone 2 run."""
        from arm_limits import clip_arm_goal
        zone=self.destination.zone
        start=self.check_hold()
        pan=self.target['release'][0]
        seat=route[-1]
        sx,sz=tip(self.model,seat)
        # Absolute feedback limit, never a new commanded seat height.
        floor=sz+3.6 if approach_only else FLOOR_DESCENT_MIN_Z_MM
        seat_max=sz+8.4 if approach_only else self.seat_height_max(sz)
        lo,hi=self.floor_depth-9.,self.floor_depth+6.
        elbow_max=min(FLOOR_ELBOW_MAX_TICK,self.bounds[3][1])
        depth_limit=FLOOR_DEPTH_TOLERANCE_MM
        def measurements(q):
            x,z=tip(self.model,q[1:3])
            return dict(actual_mm=(x,z),target_mm=(sx,sz),depth_error_mm=abs(x-sx),
                        depth_error_limit_mm=depth_limit,depth_excess_mm=max(0.,abs(x-sx)-depth_limit),
                        height_delta_mm=z-sz,height_delta_limits_mm=(floor-sz,seat_max-sz),
                        seat_height_limits_mm=(floor,seat_max),height_limits_mm=(floor,54.),
                        elbow_tick=q[2],elbow_target_tick=seat[1],elbow_limit_tick=elbow_max,
                        elbow_configured_max_tick=FLOOR_ELBOW_MAX_TICK,elbow_motor_limits=self.bounds[3])
        if (self.destination.level!=1 or self.region!=self.destination or
                not (self.floor_view_matches(start) or FLOOR_BOARD_TILT_RANGE[0]<=start[4]<=FLOOR_BOARD_TILT_RANGE[1])):
            raise Stop('ARM_PATH','1층 하강 시작 자세가 정렬 범위를 벗어났습니다.',
                       details=dict(pose=start,zone=zone,pan_target=pan,pan_actual=start[0],tilt_limits=list(FLOOR_BOARD_TILT_RANGE)))
        if not approach_only:
            self.arm_floor_touchdown(start,seat)
        else:
            route=route[:2]+[solve(self.model,sx,sz+6.,seat)]
        fixed_tilt=start[4]
        time_limit=32.+FEEDBACK_GRACE_S
        deadline=time.monotonic()+time_limit
        def check(q):
            x,z=tip(self.model,q[1:3])
            if q[2]>elbow_max:
                raise Stop('ARM_TRACKING','1층 하강 팔꿈치 {}눈금이 상한 {}눈금을 초과했습니다.'.format(q[2],elbow_max),
                           details=dict(pose=q,**measurements(q)))
            if (abs(q[0]-start[0])>2 or abs(q[4]-fixed_tilt)>2 or not lo<=x<=hi
                    or not floor<=z<=54.):
                raise Stop('ARM_TRACKING','1층 하강 중 집게가 확인된 경로를 벗어났습니다.',
                           details=dict(pose=q,start=start,fixed_tilt=fixed_tilt,actual_mm=(x,z),depth_limits_mm=(lo,hi),
                                        height_limits_mm=(floor,54.),fixed_axis_limit_ticks=2))
            return x,z
        def rejection(q,u,v):
            s,e=q[1:3]
            if v>elbow_max:
                return dict(reason='elbow_above_upper',requested_tick=v,upper_tick=elbow_max)
            if not (0<=u-s<=10 and 0<=v-e<=17):
                return dict(reason='step_outside_limits',step_ticks=(u-s,v-e),step_limits=((0,10),(0,17)))
            for j,g in ((2,u),(3,v)):
                if not self.bounds[j][0]<=g<=self.bounds[j][1]:
                    return dict(reason='motor_limit',axis=j,requested_tick=g,limits=self.bounds[j])
                clipped=clip_arm_goal(j,q[j-1],g,q[4-j],q[4])
                if clipped[0]!=g:
                    return dict(reason='goal_clipped',axis=j,requested_tick=g,allowed_tick=clipped[0],
                                clip_reason=clipped[1] if len(clipped)>1 else None)
            # Each motor can arrive first. Bound the whole swept rectangle.
            # Keep the taught clearance for new commands. If feedback dipped
            # below it, allow recovery but never plan a further descent.
            planned_min=max(floor,min(sz-1.,point(s,e)[1]))
            for a in range(s,u+1):
                for h in range(e,v+1):
                    x,z=point(a,h)
                    if not lo+.15<=x<=hi-.15 or not planned_min<=z<=54.:
                        return dict(reason='sweep_outside_limits',axes=(a,h),point_mm=(x,z),
                                    depth_limits_mm=(lo+.15,hi-.15),height_limits_mm=(planned_min,54.))
            return None
        point=lru_cache(maxsize=2048)(lambda s,e:tip(self.model,(s,e)))
        def drive(q,u,v,brake,lead):
            nonlocal previous
            if time.monotonic()>=deadline:
                raise Stop('ARM_DEADLINE',f'1층 마지막 하강 시간 상한 {time_limit:g}초에 도달했습니다.',
                           details=dict(pose=q,actual_mm=check(q),target_mm=(sx,sz),limit_s=time_limit))
            p=self.guard(force=True)
            check(p)
            drift=max(abs(p[j]-q[j]) for j in (1,2))
            rejected=(dict(reason='pose_changed',drift_ticks=drift,limit_ticks=1)
                      if drift>1 else rejection(p,u,v))
            detail=dict(zone=zone,origin=q,pose=p,command=(u,v),brake_tick=brake,lead=lead,**measurements(p))
            if rejected:
                previous=None
                self.emit('floor_command_skipped',sent=False,rejection=rejected,**detail)
                return self.check_hold()
            self.check_hold()
            self.executor.grouped_arm_goal({2:u,3:v})
            previous=(q[1:3],u,v)
            self.emit('floor_command_sent',sent=True,**detail)
            until=time.monotonic()+(1. if lead else 1.1)+FEEDBACK_GRACE_S
            caught=False
            while time.monotonic()<until:
                p=self.guard(health=(2,3,4))
                check(p)
                if not caught and p[2]>=brake:
                    self.freeze((3,))
                    caught=True
                if (lead and (caught or abs(p[1]-u)>1)) or (caught and abs(p[1]-u)<=1):
                    break
                self.cancel.wait(.022 if lead else .03)
            self.freeze((2,3))
            self.cancel.wait(.25)
            p=self.check_hold()
            self.emit('floor_elbow_lead' if lead else 'floor_paired_step',zone=zone,origin=q,
                      command=(u,v),brake_tick=brake,pose=p,sent=True,brake_reached=caught,
                      moved_ticks=(p[1]-q[1],p[2]-q[2]),**measurements(p))
            check(p)
            return p
        def verify(q):
            nonlocal fixed_tilt
            x,z=check(q)
            self.emit('floor_pose_check',zone=zone,pose=q,approach_only=approach_only,**measurements(q))
            if not approach_only and abs(x-sx)<=depth_limit and floor<=z<=seat_max:
                self.freeze((2,3))
                (f,frame,reading),new_tilt=self.verify_floor_release_view(q)
                if new_tilt is not None:
                    fixed_tilt=new_tilt
                    q=(*q[:4],fixed_tilt)
                p=self.check_hold()
                px,pz=check(p)
                drift=max(abs(p[i]-q[i]) for i in (0,1,2,4))
                self.emit('floor_release_check',zone=zone,pose=p,**measurements(p),
                          pose_delta_ticks=drift,pose_limit_ticks=2,
                          native_bottom_px=reading.get('native_bottom',reading['bottom']),
                          camera_tilt=p[4],reference_tilt=self._floor_touchdown.get('marker_reference_tilt',p[4]),
                          bottom_px=reading['bottom'],minimum_px=reading['threshold_px'],
                          delta_px=reading['delta_px'],tilt_deg=reading['tilt'],tags=reading['tag_ids'])
                if drift>2 or abs(px-sx)>depth_limit or not floor<=pz<=seat_max:
                    raise Stop('SEAT_POSE','안착 재확인 중 자세 변화 {}눈금(상한 2), 깊이 오차 {:.3f}mm(상한 {}), 높이 {:.3f}mm(하한 {:.3f}, 상한 {:.3f}).'.format(
                        drift,abs(px-sx),depth_limit,pz,floor,seat_max),
                        details=dict(before=q,after=p,pose_delta_ticks=drift,pose_limit_ticks=2,**measurements(p)))
                if reading['delta_px']>=0.:
                    self._floor_touchdown.update(confirmed=True,verified_pose=p)
                    return f,frame,reading
                if pz<=sz+.6:
                    raise Stop('SEAT_VIEW','놓기 높이에서 밑변이 바닥 기준에 미달했습니다.',
                               details=dict(bottom_px=reading['bottom'],minimum_px=reading['threshold_px'],
                                            actual_mm=(px,pz),target_mm=(sx,sz)))
            else:
                self.verify_first_floor_seat_tracking()
            return None
        old=[self.bus.read2(j,46) for j in (2,3)]
        try:
            self.used.update((2,3))
            self.bus.write2(2,46,19)
            self.bus.write2(3,46,37)
            q=start
            self.emit('floor_reference_descent',zone=zone,reference_zone=2,pose=q,route=route,
                      release=seat,depth_limits_mm=(lo,hi),approach_only=approach_only,**measurements(q))
            previous=None
            for _ in range(18):
                result=verify(q)
                if result is not None:
                    return result
                q=self.check_hold()
                x,z=check(q)
                s,e=q[1:3]
                if approach_only and abs(x-sx)<=depth_limit and floor<=z<=seat_max:
                    return None
                # Select from live feedback, never wait on an intermediate height.
                threshold=s+2
                stalled=(previous is not None and max(abs(x-y) for x,y in zip(previous[0],(s,e)))<=1)
                if stalled:
                    # A small intermediate command can sit inside the servo deadband.
                    # Advance the waypoint, keeping the same step and swept-path checks.
                    threshold=max(threshold,previous[1])
                    self.emit('floor_waypoint_replanned',zone=zone,pose=q,previous_goal=previous[1:],
                              release=seat,remaining_height_mm=z-sz)
                u,v=next(((a,h) for a,h in route if a>threshold),route[-1])
                u=min(s+(10 if stalled and previous[1]>=s+8 else 8),max(s,u))
                # If the elbow lagged, take up its dead band with shoulder fixed.
                # Brake at the measured elbow position, not at the lead command.
                lead=x<self.floor_depth-1.7 and e<v-1
                if lead:
                    brake=min(v,e+8)
                    cmd=next((k for k in range(min(brake+6,elbow_max),brake-1,-1) if rejection(q,s,k) is None),None)
                    if cmd is not None:
                        if previous==(q[1:3],s,cmd):
                            raise Stop('ARM_STALLED','팔꿈치 {}눈금 명령 후 실측 {}눈금 그대로, 제동 목표 {}눈금. 깊이 오차 {:.3f}mm(상한 {}).'.format(
                                cmd,e,brake,abs(x-sx),depth_limit),
                                details=dict(pose=q,command=cmd,brake_tick=brake,previous_sent=True,**measurements(q)))
                        q=drive(q,s,cmd,brake,True)
                        continue
                # Reduce the pair if asynchronous arrival would violate clearance.
                command=None
                rejected=None
                for a in range(u,s-1,-1):
                    want=max(e,min(e+11,round(e+(v-e)*(a-s)/max(1,u-s)) if u>s else v))
                    # Do not overshoot the taught seat on a normal paired move.
                    # Only the braked lead above needs extra elbow travel.
                    for k in range(min(want+5,route[-1][1],elbow_max),want-1,-1):
                        if a==s and want==e:
                            break
                        if stalled and a<=previous[1] and k<=previous[2]:
                            continue
                        rejected=rejection(q,a,k)
                        if rejected is None:
                            command=(a,k,want)
                            break
                    if command:
                        break
                if command is None:
                    raise Stop('ARM_PATH','1층에서 벽과 바닥 여유를 유지할 다음 관절 조합이 없습니다.',
                               details=dict(pose=q,next_goal=(u,v),sent=False,rejection=rejected,
                                            depth_limits_mm=(lo,hi),height_min_mm=floor,**measurements(q)))
                q=drive(q,*command,False)
            check(q)
            raise Stop('ARM_STALLED','1층 하강 보정 18회 한도에 도달했습니다.',
                       details=dict(pose=q,previous_sent=previous is not None,max_steps=18,**measurements(q)))
        finally:
            self.freeze((2,3))
            for j,speed in zip((2,3),old):
                self.bus.write2(j,46,speed)
