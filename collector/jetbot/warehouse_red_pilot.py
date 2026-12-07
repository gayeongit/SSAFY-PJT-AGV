"""One red-cube calibration trial. The chassis stays still unless alignment is requested.

This narrow trial does not enable the general grasp controller. Use only with
the surveyed checkerboard and raised warehouse floor in the recorded pose.
"""
import argparse
import base64
import json
import math
import signal
from pathlib import Path
import threading
import time
from urllib.request import urlopen

import cv2
import numpy as np

from color_grab import color_boxes, choose_nearest
from grasp_hardware import Executor, _read_pose, angle, ticks
from grasp_kinematics import ArmModel, ray_to_height
from look_hardware import chassis_ownership, new_servo_bus
from shoulder_peak import check_station_idle


def image():
    with urlopen('http://127.0.0.1:8080/api/frame',timeout=1.5) as response:
        item=json.load(response)
    if not item['camera']['ok'] or not 0<=item['age_ms']<=500:
        raise RuntimeError('Fresh camera frame required')
    a=cv2.imdecode(np.frombuffer(base64.b64decode(item['jpeg']),np.uint8),cv2.IMREAD_COLOR)
    if a is None or a.shape[:2]!=(360,640):
        raise RuntimeError('Unexpected camera image size')
    return item,a


def observe(cfg, candidate, pan, m):
    item,a=image()
    camera=dict(cfg['camera'],base_from_camera=candidate['candidate_base_from_camera'])
    box=choose_nearest(color_boxes(a,'red'),'red',camera,30.)['target']
    if not box.get('top_complete'):
        raise RuntimeError('The red cube needs a complete visible top for this trial')
    if not (320<=box['cx']<=372 and 245<=box['y']+box['height']<=344):
        raise RuntimeError('The closest red cube is beyond the sampled approach window')
    yaw=math.radians(-angle(512+pan-503))
    along=np.array([math.cos(yaw),math.sin(yaw)])
    cross=np.array([-along[1],along[0]])
    xy=np.array(box['center_mm'][:2])
    off=float(xy@cross)+31.
    radial=float(xy@along)-39.
    if abs(off)>4:
        raise RuntimeError('The selected cube is %.1f mm out of the surveyed arm plane'%off)
    corners=np.asarray([ray_to_height(p,camera,30.)[:2] for p in box['top_corners_px']])
    edges=np.roll(corners,-1,axis=0)-corners
    widths=np.linalg.norm(edges,axis=1)
    values=np.abs(edges@along/np.maximum(widths,1.e-6))
    # A 30 mm square at 10 degrees presents less than 35 mm across the
    # 39 mm measured aperture. Retain room for the observed pose error.
    if (not np.all(abs(widths-30.)<=5.) or
            np.count_nonzero(values>=math.cos(math.radians(10.)))!=2):
        raise RuntimeError('Could not verify two flat, nearly parallel cube faces')
    options=[]
    for sol in m.inverse([radial,0.,36.5]):
        q=list(map(ticks,sol))
        if 855<=q[0]<=906 and 527<=q[1]<=620:
            options.append(q)
    if len(options)!=1:
        raise RuntimeError('Contact position is outside the measured encoder corridor')
    return item,box,options[0]


def observe_stable(cfg,candidate,pan,m):
    matches=[]
    error=None
    for _ in range(8):
        try:
            v=observe(cfg,candidate,pan,m)
        except (ValueError,RuntimeError) as exc:
            error=exc
            time.sleep(.12)
            continue
        if not any(x[0]['frame_id']==v[0]['frame_id'] for x in matches):
            matches.append(v)
        if len(matches)>=3:
            for i in range(len(matches)-2):
                tail=matches[i:i+3]
                if (max(x[1]['cx'] for x in tail)-min(x[1]['cx'] for x in tail)<=3
                   and all(max(x[2][j] for x in tail)-min(x[2][j] for x in tail)<=4 for j in (0,1))):
                    return sorted(tail,key=lambda x:sum(x[2]))[1]
        time.sleep(.12)
    raise RuntimeError('No stable calibrated red target across three separate frames: {}'.format(error))


def run(bus,cfg,candidate,out,cancel,perform,resume=None):
    from arm_limits import clip_arm_goal
    m=ArmModel(cfg)
    p0=_read_pose(bus)['positions']
    out['start']=p0
    if not (917<=p0['1']<=924 and 618<=p0['5']<=627):
        raise RuntimeError('Not in the sampled right-facing empty-arm approach pose')
    if resume is None:
        if not (469<=p0['4']<=478 and 779<=p0['2']<=857 and 527<=p0['3']<=581):
            raise RuntimeError('Not in the sampled open-jaw approach pose')
        out['before'],box,pick=observe_stable(cfg,candidate,p0['1'],m)
    else:
        if resume.get('outcome')!='stopped' or not resume.get('open_contact_pose') or resume.get('contact_samples'):
            raise RuntimeError('The previous job is not a verified open approach')
        q0=resume['open_contact_pose']
        if (any(abs(p0[k]-q0[k])>2 for k in ('1','2','3','5'))
                or not 415<=p0['4']<=444 or (bus.read2(4,60)&1023)>115):
            raise RuntimeError('The previous open contact pose was not retained')
        out['before'],_=image()
        box,pick=resume['target'],resume['contact_ticks']
    out['target']=box
    out['contact_ticks']=pick
    if not perform:
        out['outcome']='plan_only'
        return
    slopes={2:360,3:275,4:235}
    bounds={j:(bus.read2(j,9),bus.read2(j,11)) for j in (2,3,4)}
    entered=time.monotonic()
    ex=Executor(cfg,m,cancel,lambda _:None,image);ex.bus=bus;ex.bounds=bounds

    def read():
        if cancel.is_set() or time.monotonic()-entered>40.:
            raise InterruptedError('Stopped')
        q=_read_pose(bus)['positions']
        if any(abs(q[k]-p0[k])>2 for k in ('1','5')):
            raise RuntimeError('Pan or camera moved during the station trial')
        for j in slopes:
            if bus.read1(j,65) or bus.read1(j,40)!=1 or (bus.read2(j,60)&1023)>slopes[j]:
                raise RuntimeError('A servo is outside the observed power/load range')
        return q

    def write(j,value,q,minimum=34.):
        if not bounds[j][0]<=value<=bounds[j][1]:
            raise RuntimeError('Installed servo limit')
        if j in (2,3):
            if clip_arm_goal(j,q[str(j)],value,q[str(5-j)],q['5'])[0]!=value:
                raise RuntimeError('Installed arm limit')
            for tick in range(min(q[str(j)],value),max(q[str(j)],value)+1):
                twos=[q['2'],q['3']];twos[j-2]=tick
                if m.check_pose(list(map(angle,twos)))[2]<minimum:
                    raise RuntimeError('Measured floor corridor exceeded')
        bus.write2(j,42,value)
        if bus.read2(j,42)!=value:
            raise RuntimeError('Servo did not accept its goal')

    def features():
        f,a=image()
        xlo=max(20,int(box['x'])-20);xhi=min(620,int(box['x']+box['width'])+28)
        h,s,v=cv2.split(cv2.cvtColor(a[:,xlo:xhi],cv2.COLOR_BGR2HSV))
        mask=(((h<10)|(h>170))&(s>111)&(v>60)).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
        if not contours or cv2.contourArea(max(contours,key=cv2.contourArea))<4200:
            raise RuntimeError('Lost the selected red cube')
        x,y,w,h=cv2.boundingRect(max(contours,key=cv2.contourArea))
        if x<2 or x+w>=xhi-xlo-2 or y+h>=355:
            raise RuntimeError('Selected cube is clipped')
        out['last']=f
        return np.array([xlo+x+w/2.,y,y+h,w])

    def floor_body():
        f,a=image()
        out['last']=f
        yend=box['y']+box['height']
        xlo=max(20,box['x']-20);xhi=min(620,box['x']+box['width']+20)
        h,s,v=cv2.split(cv2.cvtColor(a[yend-38:yend-14,xlo:xhi],cv2.COLOR_BGR2HSV))
        columns=np.flatnonzero((((h<10)|(h>170))&(s>106)&(v>55)).mean(axis=0)>.65)
        if len(columns)<55:
            raise RuntimeError('The lower front face of the cube is not visible')
        return np.array([xlo+(columns[0]+columns[-1])/2.,columns[-1]-columns[0]+1])

    start_vis=floor_body()
    if abs(start_vis[0]-box['cx'])>7:
        raise RuntimeError('The target no longer matches the selected cube')
    def on_floor(max_shift=5.):
        z=floor_body()
        if abs(z[0]-start_vis[0])>max_shift or abs(z[1]-start_vis[1])>8:
            raise RuntimeError('Cube shifted while approaching or closing')

    speeds={j:bus.read2(j,46) for j in (2,3,4)}
    touched=set()
    held=None
    def move(j,target,lead,zmin):
        q=read(); start=q[str(j)]
        if abs(start-target)<=2:return
        direction=1 if target>start else -1
        touched.add(j)
        stop=target+lead*direction
        bus.write2(j,46,42)
        write(j,stop,q,zmin)
        until=time.monotonic()+min(6.,1.8+abs(start-target)/27.)
        while time.monotonic()<until:
            q=read(); pos=q[str(j)]
            if direction*(pos-target)>=-2:
                write(j,pos,q,zmin);time.sleep(.16);return
            if direction*(pos-start)<-2 or direction*(pos-stop)>2:
                raise RuntimeError('Joint motion left the expected direction')
            cancel.wait(.047)
        raise RuntimeError('Joint did not make the observed approach move')

    try:
        # Keep the shoulder above the cube while setting reach.
        if resume is None:
            move(2,min(p0['2'],pick[0]-27),10,44.5)
            move(3,pick[1],6,43.)
            move(2,pick[0]-23,7,44.5)
            on_floor()
            move(2,pick[0]-1,3,34.5)
        q=read();on_floor()
        if abs(q['2']-pick[0])>4 or abs(q['3']-pick[1])>4:
            raise RuntimeError('The open jaws did not reach the contact window')
        out['open_contact_pose']=q
        touched.add(4)
        bus.write2(4,46,31)
        started=time.monotonic()
        for cmd in range(q['4']-10,391,-3):
            if time.monotonic()-started>7.:break
            q=read()
            if q['4']-cmd>22:
                raise RuntimeError('Closing command got too far ahead of the empty jaw')
            write(4,cmd,q)
            cancel.wait(.14)
            on_floor()
            actual=read()
            if 399<=actual['4']<=412 and (bus.read2(4,60)&1023)>=135:
                write(4,392,actual)
                samples=[]
                for _ in range(5):
                    cancel.wait(.11)
                    on_floor()
                    a=read();samples.append([a['4'],bus.read2(4,60)&1023])
                if (all(399<=a<=410 and 130<=d<=228 for a,d in samples)
                        and max(a for a,_ in samples)-min(a for a,_ in samples)<=2):
                    held=samples[-1][0]
                    out['contact_samples']=samples
                    break
                raise RuntimeError('Closing did not establish a stable hold')
        if held is None:
            raise RuntimeError('No steady two-face contact; lift not attempted')
        ref=features()
        q=read()
        start=(q['2'],q['3'])
        gap=start[0]-start[1]
        # Bounded synchronized proof rise. The shoulder gets a small measured
        # lead to break stiction, then both targets are driven continuously.
        end=(start[0]-23,start[1]-23)
        for k in range(32):
            s=start[0]-k;e=start[1]-k
            if m.check_pose(list(map(angle,(s,e))))[2]<35.:
                raise RuntimeError('Proof rise would enter the floor margin')
        touched.update((2,3))
        bus.write2(2,46,50);bus.write2(3,46,43)
        t0=time.monotonic();last={};seen=False;measure_at=t0
        while time.monotonic()-t0<4.2:
            q=read()
            if abs(q['4']-held)>2 or not 120<=(bus.read2(4,60)&1023)<=228:
                raise RuntimeError('The held width or pressure changed on lift')
            err=q['2']-q['3']-gap
            if abs(err)>9 or any(not end[j-2]-4<=q[str(j)]<=start[j-2]+2 for j in (2,3)):
                raise RuntimeError('Shoulder and elbow separated during the rise')
            if time.monotonic()-measure_at>.14:
                v=features();measure_at=time.monotonic()
                if abs(v[0]-ref[0])>18 or v[2]>ref[2]+8:
                    raise RuntimeError('The held cube moved away from the expected rise')
            if q['2']<=end[0]+3 and q['3']<=end[1]+3 and abs(err)<=5:
                ex.grouped_arm_goal({j:q[str(j)] for j in (2,3)})
                cancel.wait(.25)
                v=features();final=read()
                if ref[2]-v[2]<7:
                    raise RuntimeError('No visible lift away from the checkerboard')
                out.update(outcome='red_cube_lifted',final=final,visible_rise_px=float(ref[2]-v[2]))
                return
            seen=seen or start[0]-q['2']>=2
            ready={}
            for j,ahead,lead in ((2,-err,21),(3,err,10)):
                if j==3 and not seen:continue
                x=q[str(j)];goal=end[j-2]
                cmd=x if ahead>=4 or x<=goal else max(goal-9,x-lead)
                if cmd!=last.get(j):
                    if clip_arm_goal(j,x,cmd,q[str(5-j)],q['5'])[0]!=cmd:
                        raise RuntimeError('Lift reached an installed limit')
                    ready[j]=cmd
            if ready:
                ex.grouped_arm_goal(ready);last.update(ready)
            cancel.wait(.022)
        raise RuntimeError('Continuous lift did not reach the inspected high pose in time')
    finally:
        for j in sorted(touched):
            if j!=4 or held is None:
                bus.write2(j,42,bus.read2(j,56))
            bus.write2(j,46,speeds[j])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--resume-contact',type=Path)
    parser.add_argument('--auto-align',action='store_true',
                        help='Align the chassis at the checked empty travel pose before the trial')
    args=parser.parse_args()
    cfg=json.loads(Path(__file__).with_name('grasp_calibration.json').read_text())
    candidate=json.loads(args.candidate.read_text())
    cv2.setNumThreads(1)
    out=dict(outcome='stopped')
    cancel=threading.Event()
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(sig,lambda *_:cancel.set())
    try:
        if args.auto_align:
            if not args.execute or args.resume_contact is not None:
                raise ValueError('Alignment requires a fresh, executable empty-jaw trial')
            import warehouse_red_align
            warehouse_red_align.run()
            if warehouse_red_align.out.get('outcome')!='nearest_grip_line_aligned':
                raise RuntimeError('The bounded alignment did not succeed')
            out['alignment']={k:v for k,v in warehouse_red_align.out.items() if k not in ('before','last')}
            for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
                signal.signal(sig,lambda *_:cancel.set())
        with chassis_ownership():
            check_station_idle()
            b=new_servo_bus((2,3,4) if args.execute else ())
            b.open()
            try:run(b,cfg,candidate,out,cancel,args.execute,
                    None if args.resume_contact is None else json.loads(args.resume_contact.read_text()))
            finally:b.close()
    except BaseException as e:
        out['error']=str(e)
    print(json.dumps(out,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
