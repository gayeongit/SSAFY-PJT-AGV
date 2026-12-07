"""Observe and seat one red cube over a verified floor cube in bay 1."""
from pathlib import Path

import cv2
import numpy as np

from loading_mission import Slot,Stop
from loading_vision import Pad, cargo, floor_guard_patches, floor_wing_patches, red_boxes, register


def floor_map(reference,a):
    u,v=[cv2.cvtColor(i,cv2.COLOR_BGR2GRAY) for i in (reference,a)]
    mask=np.zeros_like(u);mask[155:323,210:278]=255;mask[155:323,456:605]=255
    p=cv2.goodFeaturesToTrack(u,70,.0025,6,mask=mask,blockSize=5)
    if p is None or len(p)<8:return None
    q,s,_=cv2.calcOpticalFlowPyrLK(u,v,p,None,winSize=(23,23),maxLevel=2)
    if q is None:return None
    r,t,_=cv2.calcOpticalFlowPyrLK(v,u,q,None,winSize=(23,23),maxLevel=2)
    if r is None:return None
    ok=(s.ravel()==1)&(t.ravel()==1)&(np.linalg.norm((p-r).reshape(-1,2),axis=1)<1.2)
    x,y=p.reshape(-1,2)[ok],q.reshape(-1,2)[ok]
    if min(np.sum(x[:,0]<300),np.sum(x[:,0]>450))<3:return None
    M,k=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=2.2)
    if M is None or k is None:return None
    k=k.ravel()>0
    if min(np.sum((x[:,0]<300)&k),np.sum((x[:,0]>450)&k))<2:return None
    if abs(M[0,1])>.035 or not .969<=M[0,0]<=1.031:return None
    return M


def auto_support_alignment(bot,saved_photo=None):
    slot=Slot(1,2);p=bot.profile(slot)
    ref=bot.p['single_cube_recipes']['1:1']['floor_reference']
    a=cv2.imread(str(Path(__file__).resolve().parent/ref['image']))
    if a is None:raise Stop('SUPPORT_REFERENCE','저장된 1층 사진이 없습니다.')
    nominal=np.asarray(p['pad']);basis=nominal+ref['pad_shift_px']
    def detect(b):
        M=floor_map(a,b)
        if M is None:return None
        b0=basis@M[:,:2].T+M[:,2];delta=np.mean(b0-nominal,axis=0)
        if abs(delta[0])>9. or abs(delta[1])>10.:return None
        return dict(cx=delta[0],bottom=delta[1],corners=b0,delta=delta)
    if saved_photo is None:
        f,b,d=bot.stable(detect,(2.5,2.5),timeout=7.)
    else:
        b=cv2.imread(str(saved_photo));d=detect(b) if b is not None else None
        if d is None:raise Stop('RESUME_LOG','하강 전 적재판 사진을 보정할 수 없습니다.')
    bot.pad_shift=d['delta']
    bot.last_pad=Pad(bot.cfg['camera'],d['corners'])
    bot.pad_reference=b
    bot.pad_anchor_reference=register(bot.refs[1],b,p['anchors'])
    bot.pad_patches=floor_guard_patches(b,d['corners'])
    bot.pad_wings=floor_wing_patches(b,d['corners'])
    if saved_photo is None:
        bot.emit('stack_saved_pad_matched',shift_px=d['delta'].tolist(),image=bot.capture('stack-saved-pad',f))


def board_clear(bot,slot,a):
    if bot.confirm_pad(slot,a,allow_unknown=True):return True
    M=floor_map(bot.pad_reference,a)
    if M is None:return False
    pts=np.array([[255.,225.],[499.,227.],[370.,307.]])
    d=pts@M[:,:2].T+M[:,2]-pts
    if np.max(np.abs(d))>4.5:raise Stop('WALL_SHIFT','적재판 양옆 기준점이 바뀌었습니다.')
    return np.max(np.abs(d))<=3.5


def red_mask(im):
    h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
    return ((h<11)|(h>=171)) & (s>=98) & (v>=54)


def layer_cube_profile(corners,pad,top_visible=True):
    """Measure the face and the adjacent plane, using all six projected corners."""
    uv=np.asarray(corners,dtype=float)
    if uv.shape!=(6,2) or not np.all(np.isfinite(uv)):
        return None
    z=-30. if top_visible else 0.
    xyz=np.array([[-15,0,-30],[15,0,-30],[15,0,0],[-15,0,0],[-15,-30,z],[15,-30,z]],float)
    try:
        ok,r,t=cv2.solvePnP(xyz,uv,pad.K,pad.D,flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok or t.ravel()[2]<30.:
        return None
    predicted=cv2.projectPoints(xyz,r,t,pad.K,pad.D)[0].reshape(-1,2)
    residual=float(np.sqrt(np.mean(np.sum((predicted-uv)**2,axis=1))))
    rotation=pad.R.T@cv2.Rodrigues(r)[0]
    if residual>2.8 or rotation[2,2]<.50:
        return None
    origin=pad.R.T@t.ravel()+pad.C
    uv_bottom=np.array([[x,y,0.] for y in (0.,-30.) for x in (-15.,15.)])
    bottom=uv_bottom@rotation.T+origin
    top=bottom-30.*rotation[:,2]
    return dict(tilt_deg=float(np.degrees(np.arccos(np.clip(rotation[2,2],-1.,1.)))),
                yaw_deg=float(np.degrees(np.arctan2(rotation[1,0],rotation[0,0]))),
                bottom=bottom,top=top,px_error=residual)


class Sight:
    def __init__(self,pad,base,lower):
        self.pad,self.base,self.lower=pad,base,lower
        self.lower_front=pad.front(base,lower)
        m=self.lower_front
        self.floor=pad.point((m['x'],m['bottom']))
        self.ref_height=m['height']
        self.base_red=red_mask(base)
        self.color=cv2.cvtColor(base,cv2.COLOR_BGR2LAB).astype(np.float32)
        self.center=self.project(*self.floor,30.)

    def project(self,x,y,z):
        xyz=self.pad.R@(np.array([x,y,-z])-self.pad.C)
        return cv2.projectPoints(xyz.reshape(1,3),np.zeros(3),np.zeros(3),self.pad.K,self.pad.D)[0][0,0]

    def lower_unchanged(self,a):
        b=self.lower
        y0,y1=b['bottom']-46,b['bottom']+3
        x0,x1=b['x']-7,b['x']+b['width']+7
        r=self.base_red[y0:y1,x0:x1];q=red_mask(a)[y0:y1,x0:x1]
        if np.count_nonzero(r)<1200 or np.sum(r&q)/np.sum(r)<.94:
            return False
        yy,xx=np.where(r);v,u=np.where(q)
        return len(u)>0 and abs(np.median(xx)-np.median(u))<=3. and abs(np.max(yy)-np.max(v))<=3.

    def edge(self,a,expected=None,center=None):
        if not self.lower_unchanged(a):return None
        lab=cv2.cvtColor(a,cv2.COLOR_BGR2LAB).astype(np.float32)
        red=red_mask(a)
        diff=np.linalg.norm(lab-self.color,axis=2)
        x0,x1=max(0,self.lower['x']-24),min(640,self.lower['x']+self.lower['width']+23)
        limit=min(335,max(202,int(self.center[1]+22)))
        keep=red[:limit,x0:x1]&(~self.base_red[:limit,x0:x1] | (diff[:limit,x0:x1]>14.))
        m=cv2.morphologyEx(keep.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        isolated=np.zeros_like(a);isolated[:limit,x0:x1][m!=0]=[0,0,200]
        candidates=[b for b in red_boxes(isolated) if abs(b['cx']-self.center[0])<=23 and
                    65<=b['width']<=146 and 59<=b['height']<=155 and b['bottom']<limit-3]
        if len(candidates)==1:
            b=candidates[0]
            try:
                front=self.pad.front(isolated,b,bottom_min=115)
                row=front['bottom']
                offset=np.asarray(self.pad.point((front['x'],row),front['height']-self.ref_height))-self.floor
                gap=front['height']-self.ref_height-30.
                if -2<=gap<=43 and (expected is None or abs(row-expected)<=10):
                    return dict(cx=front['x'],bottom=row,gap=float(gap),dx=float(offset[0]),dy=float(offset[1]),
                                box=b,isolated=isolated,method='outline')
            except ValueError:
                pass
        if expected is None:
            return None
        return self.seam(a,expected,lab,red,center) or self.side_step(a,expected,red)

    def side_step(self,a,expected,red=None):
        """Use the exposed upper corner when its underside has weak contrast."""
        if not 218.<=expected<=264.:return None
        red=red_mask(a) if red is None else red
        x0=max(10,self.lower['x']-45);x1=min(630,self.lower['x']+self.lower['width']+21)
        def sides(y):
            xs=np.flatnonzero(red[y,x0:x1])+x0
            ss=[z for z in np.split(xs,np.flatnonzero(np.diff(xs)>3)+1) if len(z)>=67]
            if len(ss)!=1:return None
            return np.array([ss[0][0],ss[0][-1]],float)
        steps=[]
        for y in range(max(219,int(expected)-10),min(266,int(expected)+11)):
            left= [sides(k) for k in range(y-7,y-2)]
            right=[sides(k) for k in range(y+3,y+8)]
            if any(v is None for v in left+right):continue
            lb=np.array(left)[:,0];rb=np.array(right)[:,0]
            change=float(np.median(rb)-np.median(lb))
            if 10.<=change<=28. and np.ptp(lb)<=3.5 and np.ptp(rb)<=3.5 and (
                    np.max(np.abs(rb-self.lower['x']))<=7.):
                steps.append(y)
        if not steps or np.ptp(steps)>7:return None
        row=float(np.median(steps))
        ys=np.arange(int(row)-64,int(row)-29)
        pairs=[sides(y) for y in ys]
        if any(v is None for v in pairs):return None
        lefts,rights=np.array(pairs).T
        estimates=[]
        for data in (lefts,rights):
            m,b=np.polyfit(ys,data,1)
            if abs(m)>.22 or np.median(abs(data-m*ys-b))>1.4:return None
            estimates.append(m*row+b)
        l,r=estimates
        if not 92.<=r-l<=133.:return None
        rays=[self.pad.ray((v,row)) for v in (l,r)]
        mat=np.column_stack((-rays[0],rays[1]));dep=np.linalg.lstsq(mat,[30.,0.,0.],rcond=-1.)[0]
        if min(dep)<=0 or np.linalg.norm(mat@dep-[30.,0.,0.])>3.:return None
        mid=self.pad.C+(rays[0]*dep[0]+rays[1]*dep[1])*.5
        height=float(-mid[2]-self.ref_height);gap=height-30.
        if not -3.5<=gap<=8.:return None
        center=(l+r)/2.
        offset=self.pad.point((center,row),height)-self.floor
        merged=[b for b in red_boxes(a) if b['y']<=row-70 and b['bottom']>=row+20 and
                abs(b['cx']-center)<=14.]
        if len(merged)!=1:return None
        b=dict(merged[0]);b.update(bottom=int(round(row)),height=int(round(row))-b['y'])
        return dict(cx=float(center),bottom=row,gap=gap,dx=float(offset[0]),dy=float(offset[1]),
                    box=b,isolated=None,method='side_step')

    def seam(self,a,expected,lab=None,red=None,center=None):
        """Verify the underside using an independently predicted 16px band."""
        lab=cv2.cvtColor(a,cv2.COLOR_BGR2LAB).astype(np.float32) if lab is None else lab
        red=red_mask(a) if red is None else red
        yc=int(round(expected));xc=int(round(self.center[0] if center is None else center))
        if not (177<=yc<=285 and 260<=xc<=390):return None
        samples=[]
        for x in (xc-23,xc,xc+23):
            scores=[]
            for y in range(yc-8,yc+9):
                up=np.median(lab[y-4:y-1,x-8:x+9],axis=(0,1))
                dn=np.median(lab[y+1:y+4,x-8:x+9],axis=(0,1))
                scores.append(float(np.linalg.norm(up-dn)))
            k=int(np.argmax(scores))
            if scores[k]<12.:return None
            samples.append((x,yc-8+k))
        xx,yy=np.array(samples).T;s,b=np.polyfit(xx,yy,1)
        row=float(np.mean(yy))
        if abs(s)>.11 or np.max(np.abs(yy-(xx*s+b)))>2.2:return None
        span=np.flatnonzero(red[int(row)-18:int(row)-7,xc-79:xc+80].mean(axis=0)>.73)+xc-79
        spans=[g for g in np.split(span,np.flatnonzero(np.diff(span)>3)+1) if len(g)>=67 and g[0]<xc<g[-1]]
        if len(spans)!=1 or len(spans[0])>134:return None
        l,r=spans[0][[0,-1]];left,right=[self.pad.ray((x,s*x+b)) for x in (l-.3,r+.3)]
        fit=np.column_stack((-left,right));depth=np.linalg.lstsq(fit,[30.,0.,0.],rcond=-1.)[0]
        if np.min(depth)<=0 or np.linalg.norm(fit@depth-[30.,0.,0.])>3.2:return None
        mid=self.pad.C+(left*depth[0]+right*depth[1])*.5
        gap=float(-mid[2]-self.ref_height-30.)
        offset=self.pad.point(((l+r)/2.,row),-mid[2]-self.ref_height)-self.floor
        if not -3.<=gap<=23.:return None
        return dict(cx=float((l+r)/2.),bottom=row,gap=gap,dx=float(offset[0]),dy=float(offset[1]),
                    method='seam',box=None,isolated=None)

    def placed(self,a,expected,center=None,depth_limit=4.8):
        if not self.lower_unchanged(a):return None
        obs=self.seam(a,expected,center=center) or self.side_step(a,expected)
        mask=red_mask(a)
        bx=self.lower['cx'];b0=self.lower['y'];b1=self.lower['bottom']
        if obs is None or abs(obs['dx'])>4. or abs(obs['dy'])>depth_limit or not -3.<=obs['gap']<=3.7:
            return None
        if np.mean(mask[max(0,b0-55):b0-29,int(bx)-23:int(bx)+23])<.72:
            return None
        if obs['bottom']>=b1-39:return None
        return obs


def place_stack(bot,slot,recipe):
    from loading_motion import solve,tip
    if slot!=Slot(1,2):raise Stop('STACK_SLOT','이 적재 동작은 1번의 2층에만 보정했습니다.')
    p=bot.profile(slot)
    saved=bot.p['single_cube_recipes']['1:1']['floor_reference']
    def support(a):
        if not bot.confirm_pad(slot,a,allow_unknown=True):return None
        return bot.slot_box(a,Slot(1,1),allow_absent=True)
    ending=getattr(bot,'stack_release_pending',False)
    resuming=ending or getattr(bot,'stack_hover_pending',False)
    if resuming:
        base=bot.pad_reference
        lower=bot.slot_box(base,Slot(1,1),allow_absent=True)
        if lower is None:raise Stop('NO_SUPPORT','하강 전 기록에서 1층 큐브를 확인하지 못했습니다.')
    else:
        f,base,lower=bot.stable(support,timeout=8.)
    eye=Sight(bot.last_pad,base,lower)
    y=eye.pad.yaw(base,lower)
    if y is None:y=eye.pad.upright_edge_yaw(base,lower)
    if y is None or abs(y-saved['wall_yaw_deg'])>6. or np.max(np.abs(
            eye.floor-np.asarray(saved['front_pad_xy_mm'])))>4.3:
        raise Stop('SUPPORT_REFERENCE','받침 큐브가 저장한 1층 위치와 각도에 맞지 않습니다.')
    if ending:
        seat=cv2.imread(str(bot.resume['seat_photo']))
        prior=eye.edge(seat,float(eye.center[1]),float(eye.center[0]-11.)) if seat is not None else None
        if prior is None:
            raise Stop('RESUME_LOG','집게를 열기 전의 윗 큐브 위치를 확인하지 못했습니다.')
        return finish_stack(bot,slot,recipe,eye,prior,already_open=True)
    if not resuming:
        bot.emit('stack_support_verified',position_mm=eye.floor.tolist(),yaw_deg=y,
                 support_row=eye.center[1],image=bot.capture('stack-support',f))
    approved=recipe.get('approved_reference')
    x=tip(bot.model,approved['seat_arm_ticks'])[0] if approved is not None else recipe['radial_mm']
    aim=np.asarray(approved['front_pad_xy_mm'])-eye.floor if approved is not None else np.zeros(2)
    aim=np.clip(aim,[-2.,-5.7],[2.,4.5])
    lo=recipe['minimum_z_mm'];top,pre=recipe['hover_z_mm']
    if not resuming:
        bot.axis(5,bot.p['marker_tilt'],True)
        bot.ensure_visible(True)
        bot.arm_at(x,top,(106.,175.),(82.,132.),True)
        bot.axis(5,bot.p['floor_tilt'],True)
        bot.arm_at(x,pre,(139.,168.),(76.,101.),True)
    bot.stack_hover_pending=False

    def measure(expect,center):
        return bot.stable(lambda a:eye.edge(a,expect,center) if board_clear(bot,slot,a)
                          else None,(3.5,3.5),timeout=5.)

    def prediction(prior,actual):
        rad,z=actual
        gap=prior['gap_mm']+z-prior['height_mm']
        depth=prior['depth_mm']+prior['radial_mm']-rad
        xy=eye.project(eye.floor[0]+prior['lateral_mm'],eye.floor[1]+depth,30.+gap)
        return float(xy[1]),float(xy[0])

    expect=None;center=None;seated=None
    recent=(bot.resume or {}).get('recent') if resuming else None
    if recent is not None:
        expect,center=prediction(recent,tip(bot.model,bot.q()[1:3]))
    for i in range(10):
        try:
            f,a,v=measure(expect,center)
        except Stop as e:
            # From the deliberately high calibrated inspect pose the cube can
            # still be above the view of its bottom edge.
            if resuming or i!=0 or e.code!='VISION_UNSTABLE':raise
            bot.arm_at(x,76.,(139.,168.),(71.,96.),True)
            continue
        rx,rz=tip(bot.model,bot.q()[1:3])
        bot.emit('stack_hover',gap_mm=v['gap'],lateral_mm=v['dx'],depth_mm=v['dy'],
                 radial_mm=rx,height_mm=rz,edge=v['method'],image=bot.capture('stack-hover-{}'.format(i),f))
        if not (-1.8<=v['gap']<=32. and abs(v['dx'])<=6.5 and abs(v['dy'])<=12.):
            raise Stop('STACK_ALIGNMENT','윗 큐브가 받침의 확인된 적재 범위를 벗어났습니다.')
        if v['gap']<=2.2 and abs(v['dx']-aim[0])<=3.1 and abs(v['dy']-aim[1])<=2.9 and abs(v['dy'])<=6.:
            b=v['box']
            if b is None:
                b=cargo(a,False)
                if b is not None and b['bottom']>v['bottom']+45:
                    b=dict(b,bottom=int(round(v['bottom'])),height=int(round(v['bottom']))-b['y'])
            orient=eye.pad.yaw(a,b) if b is not None else None
            if orient is None or abs(orient-y)>6.:
                raise Stop('STACK_YAW','집게를 열기 전에 두 큐브의 방향이 맞는지 확인하지 못했습니다.')
            seated=v;break
        if v['gap']<.6:raise Stop('STACK_NOT_CENTERED','받침에 가까워졌지만 중심이 맞지 않습니다.')
        dz=float(np.clip((v['gap']-1.3)*.66,.7,7.));nz=rz-dz
        nx=rx+float(np.clip((v['dy']-aim[1])*.46,-3.5,3.5))
        if nz<lo or not 141.<=nx<=167.:
            raise Stop('STACK_WINDOW','2층 하강 경로의 보정 범위를 벗어났습니다.')
        bot.arm_at(nx,nz,(137.,170.),(lo-1.5,101.),True)
        expect,center=prediction(dict(gap_mm=v['gap'],height_mm=rz,lateral_mm=v['dx'],
                                      depth_mm=v['dy'],radial_mm=rx),tip(bot.model,bot.q()[1:3]))
    if seated is None:raise Stop('STACK_SEAT','두 층의 접촉 위치를 확인하지 못했습니다.')
    bot.emit('stack_seated',gap_mm=seated['gap'],lateral_mm=seated['dx'],depth_mm=seated['dy'])
    return finish_stack(bot,slot,recipe,eye,seated)


def finish_stack(bot,slot,recipe,eye,seated,already_open=False):
    from loading_motion import solve,tip
    lo=recipe['minimum_z_mm']
    expect=seated['bottom'];center=seated['cx']
    def rest(a):
        return eye.placed(a,expect,center,depth_limit=6.5 if 'approved_reference' in recipe else 4.8) if board_clear(bot,slot,a) else None
    if already_open:
        _,_,last=bot.stable(rest,(3.,3.),timeout=10.)
        if max(abs(last[k]-seated[k]) for k in ('cx','bottom'))>4.:
            raise Stop('STACK_SLID','첫 개방 뒤 윗 큐브의 위치가 달라졌습니다.')
        stages=((434,424),(478,466))
    else:
        last=None;stages=((411,405),(434,424),(478,466))
    for goal,t in stages:
        skip=already_open and bot.q()[3]>=t and (bot.bus.read2(4,60)&1023)<=35
        if not skip and bot.jaw(goal,lambda tick,load:tick>=t and load<=180) is None:
            raise Stop('STACK_JAW','놓는 중 집게가 목표 폭만큼 열리지 않았습니다.')
        bot.held=None
        f,a,b=bot.stable(rest,(3.,3.),timeout=10.)
        if last is not None and max(abs(b[k]-last[k]) for k in ('cx','bottom'))>3.:
            raise Stop('STACK_SLID','집게를 여는 동안 윗 큐브가 움직였습니다.')
        last=b
    bot.emit('stack_jaw_open_verified',image=bot.capture('stack-open',f))
    q=bot.guard(force=True);rx,rz=tip(bot.model,q[1:3])
    if rz<82.:
        bot.arm(solve(bot.model,min(rx,155.),88.,q[1:3]),(126.,173.),
                (max(lo-1.5,rz-2.),111.),empty_recovery=True)
    bot.to_high(startup=True)
    f,a,b=bot.stable(rest,(3.,3.),timeout=8.)
    if max(abs(b[k]-last[k]) for k in ('cx','bottom'))>3.:
        raise Stop('STACK_SLID','빈 팔을 떼는 동안 윗 큐브가 움직였습니다.')
    return dict(image=bot.capture('zone1-layer2',f),layers=2,lateral_mm=round(b['dx'],1),
                depth_mm=round(b['dy'],1),verified_after_open=True)
