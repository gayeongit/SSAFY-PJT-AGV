"""Align the stopped JetBot with the three left-side stacking marks."""
import math
import time

from grasp_api import GraspError
from grasp_hardware import _read_pose
from line_follow import load_robot
from look_hardware import new_servo_bus


LABELS = {1:'네모', 2:'동그라미', 3:'세모'}
COMMANDS = {'stack_{}'.format(zone):zone for zone in LABELS}
CENTER_X = 310.
TOLERANCE_PX = 9.
PAN_TICK = 81
TILT_TICK = 575
MAX_PULSES = 20
MAX_MOTOR_SECONDS = 6.


def _recognize(gray, level):
    import cv2
    import numpy as np
    mask = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV,21,level)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours, hierarchy = cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)[-2:]
    if hierarchy is None:
        return []
    found=[]
    for i,c in enumerate(contours):
        child=hierarchy[0,i,2]
        if hierarchy[0,i,3] != -1 or child < 0:
            continue
        x,y,w,h=cv2.boundingRect(c)
        if not (3 <= x and x+w < gray.shape[1]-3 and 3 <= y and y+h < gray.shape[0]-3
                and 12 <= w <= 61 and 12 <= h <= 54 and .43 <= w/h <= 1.7):
            continue
        area=cv2.contourArea(c)
        if not 105 <= area <= 1800:
            continue
        hole=cv2.contourArea(contours[child])/area
        if not .34 <= hole <= .93:
            continue
        cx,cy,hw,hh=cv2.boundingRect(contours[child])
        if abs(cx+hw/2-x-w/2) > .20*w or abs(cy+hh/2-y-h/2) > .22*h:
            continue
        hull=cv2.convexHull(c)
        perimeter=cv2.arcLength(hull,True)
        corners=len(cv2.approxPolyDP(hull,.045*perimeter,True))
        fill=area/(w*h)
        compact=4*math.pi*area/cv2.arcLength(c,True)**2
        if corners==3 and .33<=fill<=.65:
            zone=3
        elif corners==4 and .57<=fill<=.93 and compact<.83:
            zone=1
        elif len(cv2.approxPolyDP(hull,.027*perimeter,True))>=6 and .61<=fill<=.88 and compact>=.78:
            zone=2
        else:
            continue
        moments=cv2.moments(c)
        fx=moments['m10']/moments['m00']+8
        fy=moments['m01']/moments['m00']
        found.append(dict(zone=zone,symbol=LABELS[zone],x=round(fx,2),y=round(fy,2),
                          box=[x+8,y,w,h]))
    return found


def detect_stacking_marks(frame):
    """Recognize separated, hollow symbols above the drawn placement lanes."""
    import cv2
    if frame is None or frame.shape[:2] != (360,640):
        return {}
    gray=cv2.cvtColor(frame[:110,8:632],cv2.COLOR_BGR2GRAY)
    gray=cv2.GaussianBlur(gray,(3,3),0)
    first,second=(_recognize(gray,v) for v in (9,12))
    result={}
    for zone in LABELS:
        a=[s for s in first if s['zone']==zone]
        b=[s for s in second if s['zone']==zone]
        if len(a)==len(b)==1 and abs(a[0]['x']-b[0]['x'])<=4 and abs(a[0]['y']-b[0]['y'])<=4:
            result[zone]=b[0]
    order=list(sorted(result,key=lambda z:result[z]['x']))
    return result if order==sorted(order) else {}

def detect_guides(frame):
    """Find the top edge and both long sides of each drawn stacking lane."""
    import cv2
    import numpy as np
    if frame is None or frame.shape[:2] != (360,640):
        return []
    gray=cv2.cvtColor(frame[55:202],cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),11,27)
    # This is also supported by the Jetson's OpenCV 4.1 build.
    lines=cv2.HoughLinesP(edges,1,np.pi/180,15,minLineLength=29,maxLineGap=19)
    horizontal=[]; vertical=[]
    for item in lines if lines is not None else ():
        x0,y0,x1,y1=map(float,item[0]);dx=x1-x0;dy=y1-y0
        if abs(dx)>30 and max(y0,y1)<58 and abs(dy)<abs(dx)*.30:
            horizontal.append((min(x0,x1),max(x0,x1),(y0+y1)/2))
        if abs(dy)>53 and abs(dx)<abs(dy)*.31 and min(y0,y1)<50:
            vertical.append((x0,y0,dx/dy,min(y0,y1),max(y0,y1)))
    candidates=[]
    for low,high,y in horizontal:
        sides=sorted(x+slope*(y-y0) for x,y0,slope,top,bottom in vertical if top-20<=y<=bottom-48)
        # Parallel duplicate strokes belong to one side.
        unique=[]
        for x in sides:
            if not unique or x-unique[-1]>7:
                unique.append(x)
            else:
                unique[-1]=(unique[-1]+x)/2
        for a,b in zip(unique,unique[1:]):
            w=b-a; overlap=min(b,high)-max(a,low)
            if (51<=w<=120 and overlap>=.36*w and low>=a-12 and high<=b+12
                    and abs((low+high-a-b)/2)<.34*w):
                candidates.append((overlap/w,dict(x=round((a+b)/2,2),y=round(y+55,2),width=round(w,2))))
    best=[]
    for _,lane in sorted(candidates,key=lambda r:r[0],reverse=True):
        if not any(abs(lane['x']-old['x'])<25 for old in best):
            best.append(lane)
    return sorted(best,key=lambda r:r['x'])


class StackingAlignment:
    """The caller owns the chassis lock. Never write any servo registers."""
    def __init__(self, factory=None, robot_factory=None, detect=detect_stacking_marks,
                 guides=detect_guides):
        self.factory=factory or (lambda: new_servo_bus(()))
        self.robot_factory=robot_factory or load_robot
        self.detect=detect
        self.guides=guides

    def run(self, zone, next_frame, cancel, publish, seed=None):
        if zone not in LABELS:
            raise ValueError('적재 구역은 1, 2, 3 중 하나여야 합니다.')
        bus=self.factory()
        bus.open()
        try:
            return self._align(bus,zone,next_frame,cancel,publish,seed)
        finally:
            bus.close()

    def _align(self,bus,zone,next_frame,cancel,publish,seed):
        pose=_read_pose(bus)['positions']
        if (abs(pose['1']-PAN_TICK)>5 or abs(pose['5']-TILT_TICK)>6
                or not 620<=pose['2']<=640 or not 327<=pose['3']<=343):
            raise GraspError('STACK_VIEW_POSE',
                             '왼쪽 보기에서 □·○·△가 모두 보였던 카메라 높이와 올린 팔 자세를 먼저 맞춰 주세요.')
        grip_enabled=bus.read1(4,40)==1
        grip_goal=bus.read2(4,42)
        deadline=time.monotonic()+45.
        pulses=[];observations=0;robot=None;used=0.;settled=None;last_id=-1
        track=seed
        snapshot=dict(zone=zone,symbol=LABELS[zone],side='left',chassis_aligned=False,
                      steps=0,wheel_output=0.,marker=None,pulses=[])

        def check():
            if cancel.is_set():
                raise InterruptedError('적재 구역 정렬을 멈췄습니다.')
            if time.monotonic()>=deadline:
                raise RuntimeError('제한 시간 안에 적재 구역에 맞추지 못했습니다.')
            q=_read_pose(bus)['positions']
            if any(abs(q[k]-pose[k])>3 for k in pose):
                raise RuntimeError('정렬 중 팔이나 카메라 자세가 바뀌었습니다.')
            if grip_enabled and (bus.read1(4,40)!=1 or bus.read1(4,65)
                                 or bus.read2(4,42)!=grip_goal):
                raise RuntimeError('정렬 중 집게 상태가 바뀌었습니다.')

        def report(stage, **changes):
            snapshot.update(changes)
            snapshot.update(stage=stage,observations=observations,steps=len(pulses),
                            pulses=[dict(p) for p in pulses])
            publish(dict(snapshot))

        def observe():
            nonlocal last_id,observations,track
            latest=[]
            for _ in range(5):
                check()
                item=next_frame(settled,deadline)
                fid=item.get('frame_id')
                if type(fid) is not int or fid<=last_id:
                    raise GraspError('STALE_CAMERA','새 영상에서 적재 표식을 다시 확인해야 합니다.')
                last_id=fid
                marks=self.detect(item.get('frame'))
                mark=marks.get(zone)
                lanes=self.guides(item.get('frame'))
                if mark is not None:
                    nearby=[a for a in lanes if abs(a['x']-mark['x'])<=38 and 18<=a['y']-mark['y']<=76]
                    seen=(nearby[0],mark['x']-nearby[0]['x']) if len(nearby)==1 else None
                    mark=dict(mark,source='symbol')
                elif track is not None:
                    old,delta=track
                    nearby=[a for a in lanes if abs(a['x']-old['x'])<=67 and abs(a['y']-old['y'])<=19
                            and .72<=a['width']/old['width']<=1.38]
                    if len(nearby)!=1:
                        latest=[]
                        continue
                    seen=(nearby[0],delta)
                    mark=dict(zone=zone,symbol=LABELS[zone],x=round(nearby[0]['x']+delta,2),
                              y=nearby[0]['y'],source='associated_guide')
                else:
                    latest=[]
                    continue
                observations+=1
                latest.append((mark,seen))
                tail=latest[-3:]
                if (len(tail)==3 and len({t[0]['source'] for t in tail})==1
                        and max(r[0]['x'] for r in tail)-min(r[0]['x'] for r in tail)<=4):
                    mark,seen=sorted(tail,key=lambda r:r[0]['x'])[1]
                    if seen is not None:
                        track=seen
                    return mark
            raise GraspError('STACK_MARK_LOST','선택한 표식을 연속 영상에서 확인하지 못해 멈췄습니다.')

        try:
            report('{}번 적재 구역 표식 확인 중'.format(zone))
            mark=observe()
            no_progress=0
            for i in range(MAX_PULSES+1):
                check()
                error=mark['x']-CENTER_X
                report('{}번 적재 구역 위치 확인 중'.format(zone),marker=mark,error_px=round(error,1))
                if abs(error)<=TOLERANCE_PX:
                    if mark['source']!='symbol':
                        raise GraspError('STACK_MARK_OCCLUDED','선은 중앙에 왔지만 표식이 가려 정렬 완료를 확인하지 못했습니다.')
                    report('{}번 적재 구역 정렬 완료'.format(zone),chassis_aligned=True)
                    return dict(snapshot)
                # The camera is looking left. Forward travel brings a fixed
                # mark left in the image; reverse travel brings it right.
                direction=1 if error>0 else -1
                seconds=.34 if abs(error)>85 else .29 if abs(error)>35 else .24 if abs(error)>17 else .20
                if i==MAX_PULSES or used+seconds+.08>MAX_MOTOR_SECONDS:
                    raise RuntimeError('짧은 이동 한도에서 목표 위치에 맞추지 못했습니다.')
                if robot is None:
                    robot=self.robot_factory()
                    robot.stop()
                pulse=dict(before_x=mark['x'],direction='forward' if direction>0 else 'reverse',
                           seconds=seconds,stopped=False)
                pulses.append(pulse)
                check()
                started=time.monotonic()
                try:
                    robot.set_motors(.22*direction,.22*direction)
                    wait=started+seconds-time.monotonic()
                    if wait<=0:
                        raise RuntimeError('바퀴 명령이 늦어져 멈췄습니다.')
                    report('{}번 구역으로 {} 중'.format(zone,'전진' if direction>0 else '후진'),
                           wheel_output=.22*direction)
                    cancel.wait(max(0.,started+seconds-time.monotonic()))
                finally:
                    robot.stop()
                    pulse['stopped']=True
                    elapsed=time.monotonic()-started
                    pulse['elapsed_s']=round(elapsed,4)
                    used+=elapsed
                    report('바퀴 정지 · 새 표식 위치 확인 중',wheel_output=0.)
                if elapsed>seconds+.095:
                    raise RuntimeError('바퀴가 제시간에 정지하지 않았습니다.')
                if cancel.wait(.24):
                    check()
                settled=time.monotonic()
                update=observe()
                pulse['after_x']=update['x']
                displacement=(mark['x']-update['x'])*direction
                if displacement< -3 or displacement>64:
                    raise RuntimeError('표식이 예상한 이동 방향과 다르게 움직여 멈췄습니다.')
                no_progress=no_progress+1 if displacement<1.6 else 0
                if no_progress>=3:
                    raise RuntimeError('바퀴를 돌려도 표식 위치가 변하지 않아 멈췄습니다.')
                if abs(update['x']-CENTER_X)>TOLERANCE_PX and (update['x']-CENTER_X)*error<0:
                    raise RuntimeError('정렬 위치를 지나쳐 멈췄습니다.')
                mark=update
        finally:
            if robot is not None:
                robot.stop()
