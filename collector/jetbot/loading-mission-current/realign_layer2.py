"""Center an already stacked zone-1 top cube without lifting the stack."""
import argparse
import json
import signal
import threading
from pathlib import Path

import cv2
import numpy as np

from center_alignment import at_travel_height
from loading_mission import Slot,Stop
from loading_motion import Live,solve,tip
from loading_vision import Pad,red_boxes
from stack_zone1 import Sight,floor_map,red_mask


def transform(P,M):
    return np.asarray(P)@M[:,:2].T+M[:,2]


def registered_map(a,b):
    M=floor_map(a,b)
    if M is not None:return M
    a,b=[cv2.cvtColor(v,cv2.COLOR_BGR2GRAY) for v in (a,b)]
    banks=[((226,205,44,43),(222,300,58,40),(226,135,41,50)),
           ((488,181,58,49),(504,227,62,49),(526,228,60,58),(537,127,55,47))]
    shifts=[]
    for bank in banks:
        good=[]
        for x,y,w,h in bank:
            src=a[y:y+h,x:x+w]
            if np.std(src)<3.5:continue
            v=cv2.matchTemplate(b[y-10:y+h+10,x-25:x+w+25],src,cv2.TM_CCOEFF_NORMED)
            _,best,_,(u,t)=cv2.minMaxLoc(v)
            v[max(0,t-3):t+4,max(0,u-3):u+4]=-1.
            if best>=.82 and best-cv2.minMaxLoc(v)[1]>=.035 and 0<u<50 and 0<t<20:
                good.append((u-25,t-10))
        if len(good)<2 or np.max(np.ptp(good,axis=0))>3:return None
        shifts.append(np.median(good,axis=0))
    if np.max(np.abs(shifts[0]-shifts[1]))>3.5:return None
    x,y=np.mean(shifts,axis=0)
    return np.array([[1.,0.,x],[0.,1.,y]])


def upper_position(a,eye,strict=True):
    """Measure the upper front face on rows where the lower cube cannot overlap it."""
    if not eye.lower_unchanged(a):
        if strict:raise Stop('LOWER_MOVED','아래 큐브의 위치가 달라져 멈췄습니다.')
        return None
    b=[v for v in red_boxes(a) if v['y']<eye.lower['y']-53 and
       272<=v['cx']<=391 and v['bottom']>=eye.lower['bottom']-4]
    if len(b)!=1:return None
    b=b[0];ym=b['y']+76
    if ym+9>=eye.lower['y']:ym=eye.lower['y']-10
    if ym<b['y']+54:return None
    mm=red_mask(a);runs=[]
    for y in range(ym-6,ym+7,2):
        xs=np.flatnonzero(mm[y,244:423])+244
        candidates=[r for r in np.split(xs,np.flatnonzero(np.diff(xs)>4)+1)
                    if 82<=len(r)<=149 and abs((r[0]+r[-1])/2-eye.center[0])<32.]
        if len(candidates)!=1:return None
        r=candidates[0];runs.append([r[0],r[-1]])
    l,r=np.median(runs,axis=0)
    if np.max(np.ptp(runs,axis=0))>7:return None
    center=float((l+r)/2.);ray=eye.pad.ray((center,ym))
    if abs(ray[1])<=.14:return None
    dist=(eye.floor[1]+.4-eye.pad.C[1])/ray[1]
    if dist<=0.:return None
    world=eye.pad.C+ray*dist
    if not 33.<=-world[2]<=65.:return None
    upper=dict(b);upper.update(bottom=int(round(eye.center[1]+3)),
                                height=int(round(eye.center[1]+3))-b['y'])
    yaw=eye.pad.yaw(a,upper)
    return dict(cx=center,bottom=float(ym),x_mm=float(world[0]),yaw=yaw)


def run(profile,base_path,out,cancel,aimed=False,fine=False,close_ready=False,close_reference=None):
    slot=Slot(1,2)
    ref=cv2.imread(str(base_path))
    if ref is None:raise ValueError('1층을 단독으로 확인한 영상이 없습니다.')
    def emit(e,**k):print(json.dumps(dict(event=e,**k),ensure_ascii=False),flush=True)
    partial=aimed and not fine
    resume=dict(empty_stack_seat=True) if close_ready else dict(empty_stack_hover=True) if partial else None
    with Live(profile,cancel,emit,out,resume=resume) as bot:
        q=bot.guard(force=True);pan=q[0];bay=bot.profile(slot)
        bot.single_cube_recipe=bot.p['single_cube_recipes']['1:2']
        cfg=bot.p['single_cube_recipes']['1:1']['floor_reference']
        reference=cv2.imread(str(profile.resolve().parent/cfg['image']))
        pan_ok=(66<=pan<=72 if fine and aimed else 63<=pan<=68 if aimed else 62<=pan<=67 if fine else 54<=pan<=62)
        x_main,z_main=tip(bot.model,q[1:3])
        start_ok=(141.<=x_main<=149. and 57.<=z_main<=63.) if close_ready else (
            87.<=z_main<=130. if partial else at_travel_height(*q[1:3]))
        if not (pan_ok and 620<=q[4]<=628 and q[3]>=466 and start_ok):
            raise Stop('START_POSE','1번을 바라보는 높은 빈 집게 자세에서만 조정합니다.')
        B=registered_map(reference,ref)
        if B is None:raise Stop('REFERENCE','저장한 1층 사진과 적재판을 맞추지 못했습니다.')
        anchor=transform(np.asarray(bay['pad'])+cfg['pad_shift_px'],B)
        def context(img):
            M=registered_map(ref,img)
            if M is None:return None
            xy=transform(anchor,M)
            folded=cv2.warpAffine(ref,M,(640,360))
            lower=red_boxes(folded)
            if len(lower)!=1:return None
            return Sight(Pad(bot.cfg['camera'],xy),folded,lower[0]),M
        def full(a):
            context_row=context(a)
            if context_row is None:return None
            eye,M=context_row
            v=upper_position(a,eye,strict=False)
            return dict(v,eye=eye,M=M) if v is not None else None
        if close_ready:
            photo=cv2.imread(str(close_reference)) if close_reference else None
            row=context(photo) if photo is not None else None
            if row is None:raise Stop('REFERENCE','팔을 내리기 직전의 고정 사진이 없습니다.')
            hold_eye,hold_M=row
            box=hold_eye.lower
            y0,y1=box['bottom']-46,box['bottom']+3
            x0,x1=box['x']-10,box['x']+box['width']+10
            proved=red_mask(photo)[y0:y1,x0:x1]
            def fixed_low(a):
                if abs(bot.q()[0]-pan)>2:return None
                patch=red_mask(a)[y0:y1,x0:x1]
                r,c=np.where(proved);uy,ux=np.where(patch)
                if (len(c)<1200 or len(ux)<1200 or np.sum(proved&patch)/len(c)<.94 or
                        abs(np.median(c)-np.median(ux))>2.5 or abs(np.max(r)-np.max(uy))>2.):
                    return None
                hold_eye.base_red[y0:y1,x0:x1]=patch
                v=upper_position(a,hold_eye,strict=False)
                return dict(v,eye=hold_eye,M=hold_M) if v is not None else None
            f,a,v0=bot.stable(fixed_low,timeout=9.)
        else:
            f,a,v0=bot.stable(full,timeout=9.)
        origin=v0['x_mm'];eye0=v0['eye']
        offset=origin-eye0.floor[0]
        if ((v0['yaw'] is not None and abs(v0['yaw'])>6.) or
                not (-3.8<=offset<=-.65 if fine else -6.<=offset<=-1.7)):
            raise Stop('STACK_POSE','윗 큐브가 오른쪽으로 미세 조정할 시작 범위에 있지 않습니다.')
        emit('stack_before',lateral_mm=origin-eye0.floor[0],yaw_deg=v0['yaw'],image=bot.capture('before',f))
        min_jaw=473 if fine else 474
        if bot.q()[3]<min_jaw and bot.jaw(489,lambda tick,load:tick>=min_jaw and load<=100) is None:
            raise Stop('JAW_OPEN','윗 큐브 옆 공간을 확보할 만큼 집게가 열리지 않았습니다.')
        if not aimed:
            bot.axis(1,pan+(6 if fine else 9))
            if fine and bot.q()[0]-pan<3:
                bot.axis(1,min(73,pan+8))
        started=bot.q()
        if not aimed and not ((3<=started[0]-pan<=9) if fine else 5<=started[0]-pan<=11):
            raise Stop('PAN_OFFSET','윗 큐브 오른쪽을 향하도록 집게를 맞추지 못했습니다.')
        if aimed:
            v1=v0
        else:
            _,_,v1=bot.stable(full,timeout=8.)
        eye=v1['eye'];local=v1['x_mm']
        p0,p1=[transform([[341,245]],v['M'])[0] for v in (v0,v1)]
        ok_shift=(abs(p1[0]-p0[0])<=2.5 if aimed else -25.<=p1[0]-p0[0]<=(-3. if fine else -5.))
        if not (ok_shift and abs(p1[1]-p0[1])<=7. and abs(local-origin)<=1.3):
            raise Stop('BOARD_REFERENCE','카메라 방향 변경 후 1층과 2층 기준을 다시 확인하지 못했습니다.')
        def precise(x,z,r,h):
            return bot.arm(solve(bot.model,x,z,bot.q()[1:3]),r,h,seat_precision=True)
        if not close_ready:
            precise(148.,92.,(107.,172.),(82.,132.))
            precise(145.,70.,(134.,162.),(64.,99.))
            precise(144.7,59.7,(136.,157.),(56.5,77.))
        def observe(a):return upper_position(a,eye)
        f,_,at=bot.stable(observe,timeout=8.)
        emit('stack_approach',pose=bot.q(),image=bot.capture('approach',f))
        if abs(at['x_mm']-local)>1.4:
            raise Stop('CUBE_MOVED','집게를 내리는 중 윗 큐브 위치가 달라졌습니다.')
        current=bot.q();old=bot.bus.read2(4,46)
        try:
            bot.bus.write2(4,46,26)
            for goal in ((448,439,432,427,423,419,415) if fine else (447,435,427,421,415,410)):
                bot.write(4,goal);finished=False; load=0
                for _ in range(19):
                    q=bot.guard(health=(2,3,4));load=bot.bus.read2(4,60)&1023
                    if max(abs(q[i]-current[i]) for i in (0,1,2,4))>3 or q[3]<405:
                        raise Stop('TRACKING','윗 큐브 조정 높이나 방향이 바뀌었습니다.')
                    if q[3]<=goal+3 or load>125:
                        finished=True;break
                    cancel.wait(.04)
                bot.freeze((4,))
                f,_,v=bot.stable(observe,timeout=8.)
                dx=v['x_mm']-local
                emit('stack_nudge',right_mm=dx,jaw=q[3],load=load,yaw_deg=v['yaw'])
                moved=dx>=max(.85,-offset-.45) if fine else dx>=2.7
                if not finished or load>125 or moved or dx<-1.2 or (v['yaw'] is not None and abs(v['yaw'])>6.):
                    break
        finally:
            bot.freeze((4,))
            if 1<=old<=1500:bot.bus.write2(4,46,old)
        bot.open_jaw()
        x,z=tip(bot.model,bot.q()[1:3])
        bot.arm(solve(bot.model,min(x,151.),88.,bot.q()[1:3]),(126.,168.),
                (max(55.5,z-2.),111.),empty_recovery=True)
        bot.to_high(startup=True)
        bot.axis(1,pan)
        measurements=[];angles=[]
        def final_view(a):
            if not close_ready:return full(a)
            if abs(bot.q()[0]-pan)>2:return None
            v=upper_position(a,eye,strict=False)
            return dict(v,eye=eye) if v is not None else None
        for _ in range(4):
            f,_,v=bot.stable(final_view,timeout=8.)
            measurements.append(v['x_mm']-origin)
            if v['yaw'] is not None:angles.append(v['yaw'])
        dx=float(np.median(measurements));yaw=float(np.median(angles)) if len(angles)>=2 else None
        final=float(v['x_mm']-v['eye'].floor[0])
        ok=(.65<=dx<=3.1 and abs(final)<=1.3 if fine else 1.7<=dx<=5.3 and abs(final)<=2.4)
        ok=ok and yaw is not None and abs(yaw)<=6.
        return dict(outcome='verified' if ok else 'target_not_met',right_mm=round(dx,1),
                    remaining_mm=round(final,1),wall_yaw_deg=None if yaw is None else round(yaw,1),
                    image=bot.capture('after',f))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('profile',type=Path);arg.add_argument('lower',type=Path);arg.add_argument('output',type=Path)
    arg.add_argument('--aimed',action='store_true')
    arg.add_argument('--fine',action='store_true')
    arg.add_argument('--close-ready',action='store_true')
    arg.add_argument('--close-reference',type=Path)
    a=arg.parse_args();cancel=threading.Event()
    for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(s,lambda *_:cancel.set())
    try:result=run(a.profile,a.lower,a.output,cancel,a.aimed,a.fine,a.close_ready,a.close_reference)
    except (OSError,ValueError,RuntimeError,Stop,InterruptedError) as e:
        result=dict(outcome='stopped',code=getattr(e,'code','STOPPED'),reason=str(e))
    print(json.dumps(result,ensure_ascii=False),flush=True)
    raise SystemExit(0 if result['outcome']=='verified' else 2)
