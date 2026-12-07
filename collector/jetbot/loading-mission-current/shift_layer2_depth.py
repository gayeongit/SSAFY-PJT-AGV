"""Move only the upper zone-1 cube a short distance toward the rear wall."""
import argparse
import json
import signal
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from center_alignment import at_travel_height
from loading_mission import Slot, Stop
from loading_motion import Live, solve, tip
from loading_vision import Pad, red_boxes
from realign_layer2 import registered_map, transform, upper_position
from stack_zone1 import Sight, red_mask


def rear_edge(a,eye):
    """Fit the exposed upper rear edge (the lower cube never crosses this band)."""
    boxes=[b for b in red_boxes(a) if 70<=b['y']<=132 and 272<=b['cx']<=390 and
           b['bottom']>=eye.lower['bottom']-6]
    if len(boxes)!=1:return None
    b=boxes[0];mask=red_mask(a);x0=int(round(eye.center[0]));y0=b['y'];pts=[]
    for x in range(x0-29,x0+30,4):
        t=mask[y0-4:y0+20,x-1:x+2].mean(axis=1)>=.66
        ends=np.flatnonzero(t[:len(t)-4] & t[1:len(t)-3] & t[2:len(t)-2] &
                            t[3:len(t)-1] & t[4:])
        if len(ends):pts.append((x,y0-4+float(ends[0])))
    if len(pts)<12:return None
    xx,yy=np.array(pts).T; slope,b0=np.polyfit(xx,yy,1)
    if abs(slope)>.12 or np.median(abs(yy-(slope*xx+b0)))>1.3:return None
    y=float(slope*x0+b0)
    plane=eye.pad.point((x0,y),60.)
    return float(plane[1]),y


def view_reference(bot,reference,lower,current):
    recipe=bot.p['single_cube_recipes']['1:1']['floor_reference'];p=bot.profile(Slot(1,2))
    M=registered_map(reference,lower);A=registered_map(lower,current)
    if M is None or A is None:return None
    corners=transform(transform(np.asarray(p['pad'])+recipe['pad_shift_px'],M),A)
    warped=cv2.warpAffine(lower,A,(640,360))
    marks=red_boxes(warped)
    if len(marks)!=1:return None
    eye=Sight(Pad(bot.cfg['camera'],corners),warped,marks[0]);b=eye.lower
    # Both wall sides establish the camera transform. Anchor the actual lower
    # face in the current view once, accounting for small perspective error.
    x0,x1=b['x']-10,b['x']+b['width']+10;y0,y1=b['bottom']-46,b['bottom']+3
    real=red_mask(current)[y0:y1,x0:x1];base=eye.base_red[y0:y1,x0:x1]
    if np.count_nonzero(base)<1200 or np.sum(base&real)/np.sum(base)<.93:return None
    r,c=np.where(base);uy,ux=np.where(real)
    if len(ux)<1200 or abs(np.median(c)-np.median(ux))>5. or abs(np.max(r)-np.max(uy))>2.:
        return None
    eye.base_red[y0:y1,x0:x1]=real
    return eye


def run(profile,base_path,out,cancel,prior=None,lift=False,held=False,lifted=None,deeper=False,release=None):
    def emit(e,**k):print(json.dumps(dict(event=e,**k),ensure_ascii=False),flush=True)
    base=cv2.imread(str(base_path));out.parent.mkdir(parents=True,exist_ok=True)
    if base is None:raise ValueError('1층 단독 기준 사진이 없습니다.')
    checkpoint=(dict(held_depth_seat=True) if release else dict(held_depth_lifted=True) if lifted else dict(held_depth_seat=True) if held else
                dict(empty_stack_seat=True) if prior else None)
    with Live(profile,cancel,emit,out,resume=checkpoint) as bot:
        bot.region=Slot(1,2);bot.single_cube_recipe=bot.p['single_cube_recipes']['1:2']
        q0=bot.guard(force=True)
        if not (65<=q0[0]<=72 and 620<=q0[4]<=628 and (prior or at_travel_height(*q0[1:3])) and
                (held or release or q0[3]>=466)):
            raise Stop('START_POSE','1번 적재 구역을 보는 높은 빈 집게에서만 조정할 수 있습니다.')
        path=bot.p['single_cube_recipes']['1:1']['floor_reference']['image']
        ref=cv2.imread(str(profile.resolve().parent/path))
        def measure(a,eye):
            side=upper_position(a,eye,strict=False);rear=rear_edge(a,eye)
            if side is None or rear is None:return None
            return dict(cx=side['cx'],bottom=rear[1],wall_mm=rear[0],side=side['x_mm'],yaw=side['yaw'])
        def initial(a):
            eye=view_reference(bot,ref,base,a)
            if eye is None:return None
            v=measure(a,eye)
            return dict(v,eye=eye) if v is not None else None
        if prior:
            previous=cv2.imread(str(prior));eye=view_reference(bot,ref,base,previous) if previous is not None else None
            if eye is None:raise Stop('REFERENCE','팔을 내리기 전의 1층 기준 사진을 다시 확인하지 못했습니다.')
            f,a,start=bot.stable(lambda a:measure(a,eye),(2.5,2.),timeout=8.)
        else:
            f,a,start=bot.stable(initial,(2.5,2.),timeout=8.)
            eye=start.pop('eye')
        if release:
            before=cv2.imread(str(release));original=measure(before,eye) if before is not None else None
            x,z=tip(bot.model,bot.q()[1:3])
            if (original is None or not 147.0<=x<=150.6 or not 60.1<=z<=62.4 or
                    not .6<=original['wall_mm']-start['wall_mm']<=3.8 or
                    abs(original['side']-start['side'])>1.55 or start['wall_mm']<6.):
                raise Stop('DEPTH_SEAT','실측 깊이와 받침 높이를 확인하지 못해 집게를 열지 않았습니다.')
            emit('depth_seated',toward_wall_mm=original['wall_mm']-start['wall_mm'],
                 pose=bot.q(),image=bot.capture('seat',f))
            return finish_depth_release(bot,eye,original,measure,start,x,z)
        if lifted:
            a0=cv2.imread(str(lifted));original=measure(a0,eye) if a0 is not None else None
            if original is None or not 4.<=original['bottom']-start['bottom']<=37. or abs(
                    original['side']-start['side'])>4.8:
                raise Stop('TOP_CLEARANCE','윗 큐브와 아래 받침이 분리된 자세를 확인하지 못했습니다.')
            emit('depth_top_clear',rise_px=original['bottom']-start['bottom'],image=bot.capture('clear',f))
            return shift_with_clearance(bot,eye,original,measure,True,True,deeper)
        if abs(start['side']-eye.floor[0])>2.6 or start['wall_mm']<7.:
            raise Stop('WALL_CLEARANCE','윗 큐브의 벽 쪽 이동 여유를 확인하지 못했습니다.')
        emit('depth_before',**start,image=bot.capture('before',f))
        jaw_min=471 if deeper else 473
        if not prior and bot.q()[3]<jaw_min and bot.jaw(489,lambda tick,load:tick>=jaw_min and load<=100) is None:
            raise Stop('JAW_OPEN','윗 큐브 양옆에 열린 집게를 넣을 여유가 없습니다.')
        def approach(x,z,r,h):
            return bot.arm(solve(bot.model,x,z,bot.q()[1:3]),r,h,seat_precision=True)
        if not prior:
            approach(148.,92.,(107.,172.),(82.,132.))
            approach(147. if deeper else 145.,70.,(134.,162.),(64.,99.))
            # The existing successfully opened stack pose is 142.5 mm / 59.2 mm.
            approach(146.9 if deeper else 142.7,61.3 if deeper else 59.6,(136.,157.),(56.5,77.))
        f,a,v=bot.stable(lambda a:measure(a,eye),(2.5,2.),timeout=8.)
        if abs(v['side']-start['side'])>1.1 or abs(v['wall_mm']-start['wall_mm'])>1.3:
            raise Stop('CUBE_MOVED','빈 집게가 닿기 전에 윗 큐브가 움직였습니다.')
        emit('depth_approach',pose=bot.q(),image=bot.capture('approach',f))
        if lift:
            return shift_with_clearance(bot,eye,start,measure,held,deeper=deeper)
        grip=None
        moved=False
        try:
            for goal in ((419,406,395) if prior else (446,433,424,417,411,407,403)):
                tick=bot.jaw(goal,lambda tick,load:tick<=goal+3 or load>=105,closing=True)
                if tick is None:tick=bot.q()[3]
                load=bot.bus.read2(4,60)&1023
                light=397<=tick<=430 and 78<=load<=162 and abs(tick-goal)<=9
                if not light:bot.freeze((4,))
                f,_,v=bot.stable(lambda a:measure(a,eye),(2.5,2.),timeout=7.)
                emit('depth_contact',jaw=tick,load=load,side_mm=v['side']-start['side'],
                     toward_mm=start['wall_mm']-v['wall_mm'])
                if abs(v['side']-start['side'])>1.35 or abs(v['wall_mm']-start['wall_mm'])>1.1:
                    raise Stop('CONTACT_SHIFT','접촉할 때 윗 큐브가 예상보다 많이 움직였습니다.')
                if light and 65<=(bot.bus.read2(4,60)&1023)<=167:
                    grip=tick;break
                if load>162:break
            if grip is None:raise Stop('NO_LIGHT_GRIP','윗 큐브만 가볍게 잡았는지 확인하지 못했습니다.')
            q=bot.guard(force=True);x,z=tip(bot.model,q[1:3]);last=0.
            def monitor(p):
                nonlocal last
                load=bot.bus.read2(4,60)&1023
                if abs(p[3]-grip)>4 or not 55<=load<=175:
                    raise Stop('DEPTH_LOAD','미세 이동 중 집게 힘 또는 폭이 바뀌었습니다.')
                if time.monotonic()-last>.28:
                    _,a=bot.fresh();last=time.monotonic()
                    if not eye.lower_unchanged(a):raise Stop('LOWER_MOVED','1층 큐브가 움직여 멈췄습니다.')
                    v=measure(a,eye)
                    if v is not None and (abs(v['side']-start['side'])>1.5 or
                            not -1.1<=start['wall_mm']-v['wall_mm']<=3.7 or v['wall_mm']<5.):
                        raise Stop('DEPTH_LIMIT','확인된 벽 쪽 이동 범위를 벗어났습니다.')
            g=solve(bot.model,x+2.8,z,q[1:3])
            bot.arm(g,(x-2.2,x+4.2),(z-1.5,z+1.7),seat_precision=True,monitor=monitor)
            f,_,v=bot.stable(lambda a:measure(a,eye),(2.5,2.),timeout=7.)
            delta=start['wall_mm']-v['wall_mm']
            emit('depth_slide',toward_mm=delta,pose=bot.q(),image=bot.capture('slide',f))
            moved=delta>.5
        finally:
            # Undo only the light grip if the support is still positively identified.
            _,a=bot.fresh()
            if eye.lower_unchanged(a):bot.open_jaw()
        x,z=tip(bot.model,bot.q()[1:3])
        bot.arm(solve(bot.model,min(x,150.),88.,bot.q()[1:3]),(125.,170.),
                (max(55.5,z-2.),111.),empty_recovery=True)
        bot.to_high(startup=True)
        vals=[];xs=[];angs=[]
        for _ in range(4):
            f,_,v=bot.stable(lambda a:measure(a,eye),(2.5,2.),timeout=8.)
            vals.append(start['wall_mm']-v['wall_mm']);xs.append(v['side']-start['side'])
            if v['yaw'] is not None:angs.append(v['yaw'])
        dy=float(np.median(vals));dx=float(np.median(xs));yaw=float(np.median(angs)) if len(angs)>=2 else None
        ok=moved and .6<=dy<=3.2 and abs(dx)<=1.3 and yaw is not None and abs(yaw)<=6.
        return dict(outcome='verified' if ok else 'target_not_met',toward_wall_mm=round(dy,1),
                    right_mm=round(dx,1),yaw_deg=None if yaw is None else round(yaw,1),
                    image=bot.capture('after',f))


def shift_with_clearance(bot,eye,start,measure,held=False,lifted=False,deeper=False):
    if not held:
        grip=bot.jaw(392,lambda t,l:396<=t<=412 and 108<=l<=193,closing=True)
        if grip is None:
            _,a=bot.fresh()
            if eye.lower_unchanged(a):bot.open_jaw()
            raise Stop('GRIP','윗 큐브를 따로 잡았는지 확인하지 못했습니다.')
        bot.held=dict(tick=grip,source=Slot(1,2))
        bot.cancel.wait(.22)
    q=bot.check_hold();x,z=tip(bot.model,q[1:3]);floor_z=61.3 if deeper else min(z,61.) if held else z;fresh=0.
    def watch(p):
        nonlocal fresh
        if time.monotonic()-fresh>.32:
            _,a=bot.fresh();fresh=time.monotonic()
            if not eye.lower_unchanged(a):raise Stop('LOWER_MOVED','아래 큐브가 움직여 멈췄습니다.')
    def arms(radial,h,rr,zz,raise_mode=False):
        return bot.arm(solve(bot.model,radial,h,bot.q()[1:3]),rr,zz,True,
                       seat_precision=True,seat_raise=raise_mode,monitor=watch)

    rr=(x-4.5,x+6.3);zz=(floor_z-2.,z+13.)
    if lifted:
        # The jointly raised pose has already advanced almost to 146 mm.
        # Set down at the measured target without advancing beyond it.
        target=149.1 if deeper else 146.
        floor_z=61.3 if deeper else 61.
    else:
        arms(x,z+8.4,rr,zz,True)
        f,_,clear=bot.stable(lambda a:measure(a,eye),(2.5,2.),timeout=8.)
        if not (4.<=start['bottom']-clear['bottom']<=37. and abs(clear['side']-start['side'])<=(4.2 if deeper else 1.5)):
            raise Stop('TOP_CLEARANCE','윗 큐브만 살짝 들렸는지 확인하지 못했습니다.')
        bot.emit('depth_top_clear',rise_px=start['bottom']-clear['bottom'],image=bot.capture('clear',f))
        target=149.1 if deeper else x+2.8
        if abs(tip(bot.model,bot.q()[1:3])[0]-target)>1.3:
            arms(target,z+8.4,rr,(z+4.5,z+12.5))
    arms(target,floor_z,rr,zz)
    f,_,seat=bot.stable(lambda a:measure(a,eye),(2.5,2.),timeout=8.)
    final_x,final_z=tip(bot.model,bot.q()[1:3]);dy=start['wall_mm']-seat['wall_mm']
    if (abs(final_z-floor_z)>1.5 or not -.5<=dy<=4.1 or abs(seat['side']-start['side'])>3.3):
        raise Stop('DEPTH_SEAT','윗 큐브가 요청한 이동 범위에서 안착했는지 확인하지 못했습니다.')
    bot.emit('depth_seated',toward_wall_mm=dy,pose=bot.q(),image=bot.capture('seat',f))
    return finish_depth_release(bot,eye,start,measure,seat,final_x,final_z)


def finish_depth_release(bot,eye,start,measure,seat,final_x,final_z):
    for goal,t in ((411,405),(445,434),(478,466)):
        if bot.jaw(goal,lambda k,l:k>=t and l<=180) is None:
            raise Stop('JAW_OPEN','안착한 큐브에서 집게가 필요한 만큼 열리지 않았습니다.')
        bot.held=None
        _,_,v=bot.stable(lambda a:measure(a,eye),(2.5,2.),timeout=7.)
        if abs(v['wall_mm']-seat['wall_mm'])>1.1 or abs(v['side']-seat['side'])>1.1:
            raise Stop('DEPTH_SLIDE','집게를 열 때 윗 큐브 위치가 달라졌습니다.')
    bot.arm(solve(bot.model,min(final_x,150.),88.,bot.q()[1:3]),(125.,170.),
            (max(55.5,final_z-2.),111.),empty_recovery=True)
    bot.to_high(startup=True)
    v=[];angles=[]
    for _ in range(4):
        f,_,last=bot.stable(lambda a:measure(a,eye),(2.5,2.),timeout=8.)
        v.append([start['wall_mm']-last['wall_mm'],last['side']-start['side']])
        if last['yaw'] is not None:angles.append(last['yaw'])
    depth,side=np.median(v,axis=0);yaw=float(np.median(angles)) if len(angles)>=2 else None
    ok=.6<=depth<=3.4 and abs(side)<=1.3 and yaw is not None and abs(yaw)<=6.
    return dict(outcome='verified' if ok else 'target_not_met',toward_wall_mm=round(float(depth),1),
                right_mm=round(float(side),1),yaw_deg=None if yaw is None else round(yaw,1),
                image=bot.capture('after',f))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile',type=Path);p.add_argument('base',type=Path);p.add_argument('evidence',type=Path)
    p.add_argument('--resume-view',type=Path)
    p.add_argument('--lift',action='store_true')
    p.add_argument('--held',action='store_true')
    p.add_argument('--lifted-reference',type=Path)
    p.add_argument('--deeper',action='store_true')
    p.add_argument('--release-reference',type=Path)
    a=p.parse_args();cancel=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,lambda *_:cancel.set())
    try:out=run(a.profile,a.base,a.evidence,cancel,a.resume_view,a.lift,a.held,a.lifted_reference,a.deeper,
                a.release_reference)
    except (OSError,RuntimeError,ValueError,Stop,InterruptedError) as e:
        out=dict(outcome='stopped',code=getattr(e,'code','STOPPED'),reason=str(e))
    print(json.dumps(out,ensure_ascii=False),flush=True)
    raise SystemExit(0 if out['outcome']=='verified' else 2)
