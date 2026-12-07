"""Zone 1 layer 3, referenced to the user-approved two-cube stack."""
from pathlib import Path

import cv2
import numpy as np

from loading_mission import Slot,Stop
from loading_vision import Pad,cargo,red_boxes,register,top_face
from realign_layer2 import registered_map,transform
from stack_zone1 import red_mask


def support_top(pad,a):
    """Recover the supported red top square and its optical height."""
    b=[v for v in red_boxes(a) if not v['clipped'] and 78<=v['y']<=126 and
       177<=v['height']<=255 and 288<=v['cx']<=382]
    if len(b)!=1:return None
    b=b[0];below=min(b['bottom']-56,b['y']+149)
    box=dict(b,bottom=below,height=below-b['y'])
    t=top_face(a,box)
    if t is None:return None
    uv=np.asarray(t['top_corners_px'])
    try:
        floor=np.asarray([pad.point(v) for v in uv])
        widths=np.linalg.norm(floor-np.roll(floor,1,axis=0),axis=1)
        if np.min(widths)<39. or np.max(widths)/np.min(widths)>1.32:return None
        h=float(-pad.C[2]*(1.-30./np.median(widths)))
        if not 46.<=h<=63.:return None
        front=np.argsort(floor[:,1])[-2:];rear=np.argsort(floor[:,1])[:2]
        xy=np.mean([pad.point(uv[j],h) for j in front],axis=0)
        yaw=pad.yaw(a,box)
        return dict(cx=float(np.mean(uv[front,0])),bottom=float(np.mean(uv[front,1])),
                    top=float(np.mean(uv[rear,1])),xy=xy,h=h,yaw=yaw,box=b)
    except ValueError:
        return None


class ThirdSight:
    def __init__(self,pad,a,support):
        self.pad,self.base,self.support=pad,a,support
        self.red=red_mask(a)
        self.lab=cv2.cvtColor(a,cv2.COLOR_BGR2LAB).astype(np.float32)
        b=support['box'];self.x0=max(40,b['x']-24);self.x1=min(600,b['x']+b['width']+24)

    def project(self,x,y,z):
        xyz=self.pad.R@(np.array([x,y,-z])-self.pad.C)
        return cv2.projectPoints(xyz.reshape(1,3),np.zeros(3),np.zeros(3),self.pad.K,self.pad.D)[0][0,0]

    def unchanged(self,a):
        m=red_mask(a);b=self.support['box'];mid=b['bottom']
        for lo,hi in ((self.support['bottom']+32,self.support['bottom']+70),(mid-43,mid+2)):
            lo=int(lo);hi=int(hi)
            r=self.red[lo:hi,self.x0:self.x1];s=m[lo:hi,self.x0:self.x1]
            y,x=np.where(r);v,u=np.where(s)
            if (len(x)<1600 or len(u)<1600 or np.sum(r&s)/len(x)<.94 or
                    abs(np.median(x)-np.median(u))>3. or abs(np.max(y)-np.max(v))>3.):
                return False
        return True

    def layers_still(self,before,after):
        """Check each supporting cube against stationary background texture."""
        old=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY)
        new=cv2.cvtColor(after,cv2.COLOR_BGR2GRAY)
        box=self.support['box']
        cx=int(round(box['cx']))
        top=int(round(self.support['bottom']))
        bottom=box['bottom']

        def motion(regions):
            mask=np.zeros_like(old)
            for x0,y0,x1,y1 in regions:
                mask[y0:y1,x0:x1]=255
            pts=cv2.goodFeaturesToTrack(old,90,.02,4,mask=mask)
            if pts is None or len(pts)<12:return None
            nxt,valid,err=cv2.calcOpticalFlowPyrLK(old,new,pts,None,winSize=(19,19),maxLevel=1)
            if nxt is None:return None
            back,back_ok,_=cv2.calcOpticalFlowPyrLK(new,old,nxt,None,winSize=(19,19),maxLevel=1)
            if back is None:return None
            good=(valid.ravel()!=0)&(back_ok.ravel()!=0)&(err.ravel()<20.)&(
                 np.linalg.norm((pts-back)[:,0],axis=1)<1.05)
            if int(np.sum(good))<12:return None
            d=(nxt-pts)[good,0];med=np.median(d,axis=0)
            if np.median(np.linalg.norm(d-med,axis=1))>1.8:return None
            return med

        background=motion(((442,45,619,310),(30,195,225,309)))
        middle=motion(((cx-49,top+40,cx+43,top+86),))
        base=motion(((cx-48,bottom-41,cx+28,bottom-12),))
        if any(x is None for x in (background,middle,base)):return False
        return (np.max(np.abs(background))<=3.5 and
                np.max(np.abs(middle-background))<=2.5 and
                np.max(np.abs(base-background))<=2.5)

    def edge(self,a,expected=None,center=None):
        if not self.unchanged(a):return None
        s=self.support;mask=red_mask(a);x0,x1=self.x0,self.x1
        xc=int(round(s['cx'] if center is None else center))
        if not 271<=xc<=391:return None
        y_limit=int(min(205,s['bottom']+27))
        lab=cv2.cvtColor(a,cv2.COLOR_BGR2LAB).astype(np.float32)
        fresh=mask[:y_limit,x0:x1]&(~self.red[:y_limit,x0:x1] |
                (np.linalg.norm(lab[:y_limit,x0:x1]-self.lab[:y_limit,x0:x1],axis=2)>18.))
        # A third cube must add a broad red face above the saved top outline.
        separation=fresh[:max(30,int(s['top']-9))]
        if np.sum(separation)<1650:return None

        def finish(row,slope):
            y=int(round(row));span=np.flatnonzero(mask[y-19:y-7,x0:x1].mean(axis=0)>.72)+x0
            runs=[r for r in np.split(span,np.flatnonzero(np.diff(span)>3)+1)
                  if 76<=len(r)<=185 and r[0]+18<=xc<=r[-1]-18]
            if len(runs)!=1:return None
            u,v=runs[0][[0,-1]];x=(u+v)/2.
            if abs(x-xc)>18.:return None
            rays=[self.pad.ray((j,row+(j-xc)*slope)) for j in (u-.4,v+.4)]
            fit=np.column_stack((-rays[0],rays[1]));dep=np.linalg.lstsq(fit,[30.,0.,0.],rcond=-1.)[0]
            if min(dep)<=0. or np.linalg.norm(fit@dep-[30.,0.,0.])>3.1:return None
            p=self.pad.C+(rays[0]*dep[0]+rays[1]*dep[1])*.5
            gap=float(-p[2]-s['h']);xy=p[:2]-s['xy']
            if not -4.<=gap<=34. or abs(xy[0])>9. or abs(xy[1])>13.:return None
            return dict(cx=float(x),bottom=row,gap=gap,dx=float(xy[0]),dy=float(xy[1]))

        # When there is still white space below the carried cube, its own
        # silhouette can supply the underside without using the red support.
        lo=max(32,int(xc-31));hi=min(639,int(xc+32))
        coverage=mask[:,lo:hi].mean(axis=1)
        occupied=coverage>.79
        valid=np.flatnonzero(occupied[:int(s['top']-2)])
        if len(valid)>=18:
            runs=[j for j in np.split(valid,np.flatnonzero(np.diff(valid)>2)+1) if len(j)>=17]
            candidates=[j[-1] for j in runs if 45<=j[-1]<=s['top']-6 and not occupied[j[-1]+3:j[-1]+6].any()]
            if len(candidates)==1 and (expected is None or abs(candidates[0]-expected)<=20):
                answer=finish(float(candidates[0]),0.)
                if answer is not None:return answer
        # Even a two-pixel gap means the lower red face belongs to the
        # existing stack. Do not fall through to its front edge if the
        # carried cube's own contour is too oblique to fit.
        support_top=int(round(s['top']))
        for k in range(max(46,support_top-17),min(len(coverage)-8,support_top+3)):
            if (np.min(coverage[k-7:k])>.80 and np.max(coverage[k:k+2])<.40 and
                    np.max(coverage[k+2:k+8])>.80):
                return None
        # Predict the narrow area from independent geometry, then look for the
        # same color transition on three separated sections of the seam.
        y=int(round(s['bottom'] if expected is None else expected))
        if not 62<=y<=196:return None
        pts=[]
        for x in (xc-26,xc,xc+26):
            scores=[]
            for m in range(y-9,y+10):
                up=np.median(lab[m-4:m-1,x-9:x+9],axis=(0,1));dn=np.median(lab[m+1:m+4,x-9:x+9],axis=(0,1))
                scores.append(float(np.linalg.norm(up-dn)))
            k=int(np.argmax(scores));val=scores[k]
            if val<11.:return None
            pts.append((x,y-9+k,val))
        xx,yy,val=np.asarray(pts).T;slope,intercept=np.polyfit(xx,yy,1)
        if abs(slope)>.1 or np.max(np.abs(yy-(slope*xx+intercept)))>2.1 or np.mean(val)<13.:
            return None
        edge_row=int(round(np.mean(yy)))
        # Changes far above this seam do not validate this particular edge.
        local=fresh[edge_row-11:edge_row-2,max(0,lo-x0):min(x1,hi)-x0]
        if local.size<270 or local.mean()<.22:
            return None
        return finish(float(np.mean(yy)),float(slope))


def lipless_board_map(reference,a,radius=29):
    """Both sides of the fixed board, outside the hand and red stack."""
    banks=[[(163,143,46,45),(151,121,43,39),(209,176,53,56)],
           [(494,80,41,44),(479,145,55,55),(464,207,58,45),(535,123,43,57),(521,194,47,44)]]
    full=registered_map(reference,a)
    shifts=[register(reference,a,b,radius) for b in banks]
    if all(v is not None for v in shifts) and np.max(np.abs(shifts[0]-shifts[1]))<=4.:
        dx,dy=np.mean(shifts,axis=0)
        if full is not None and np.max(np.abs(transform([[338,222]],full)[0]-[338+dx,222+dy]))<=4.:
            return full
        return np.array([[1.,0.,dx],[0.,1.,dy]])
    return None


def match_support(bot,allow_drive=True,reference=None):
    recipe=reference if reference is not None else bot.p['single_cube_recipes']['1:2']['approved_reference']
    ref=cv2.imread(str(Path(__file__).resolve().parent/recipe['image']))
    if ref is None:raise Stop('SUPPORT_REFERENCE','승인한 2층 기준 사진이 없습니다.')
    corners=np.asarray(recipe['pad_corners_px'])
    def see(a):
        M=lipless_board_map(ref,a) if recipe.get('profile')=='fixed-pad-without-front-lip' else registered_map(ref,a)
        if M is None:return None
        shift=transform([[345,244]],M)[0]-[345,244]
        if abs(shift[0])>25 or abs(shift[1])>11:return None
        q=transform(corners,M);pad=Pad(bot.cfg['camera'],q);info=support_top(pad,a)
        if info is None:return None
        if (info['yaw'] is None or abs(info['yaw']-recipe['wall_yaw_deg'])>6. or
                abs(info['h']-recipe['optical_surface_mm'])>5. or
                np.max(np.abs(info['xy']-recipe['front_pad_xy_mm']))>5.):
            return None
        return dict(cx=float(shift[0]),bottom=float(shift[1]),pad=pad,info=info)
    for _ in range(5):
        f,a,z=bot.stable(see,(2.3,2.3),timeout=8.)
        if abs(z['cx'])<=5. or not allow_drive:
            if abs(z['cx'])>8.:raise Stop('STACK3_CENTER','3층 받침 위치가 중심에서 벗어났습니다.')
            bot.emit('stack3_support_verified',height_mm=z['info']['h'],
                     center_mm=z['info']['xy'].tolist(),yaw_deg=z['info']['yaw'],
                     image=bot.capture('stack3-support',f))
            return ThirdSight(z['pad'],a,z['info'])
        bot.pulse(1 if z['cx']>0 else -1,abs(z['cx']),True,True,precision=True)
    raise Stop('STACK3_CENTER','저장한 두 층 기준에 정렬하지 못했습니다.')


def place_third(bot,slot,recipe):
    from loading_motion import solve,tip
    if slot!=Slot(1,3):raise Stop('STACK_SLOT','1번 적재 구역 3층에만 적용됩니다.')
    eye=match_support(bot)
    x=recipe['radial_mm'];hi,pre=recipe['hover_z_mm'];lo=recipe['minimum_z_mm']
    bot.axis(5,bot.p['marker_tilt'],True)
    bot.ensure_visible(True)
    bot.arm_at(x,hi,(105.,169.),(102.,132.),True)
    bot.axis(5,bot.p['floor_tilt'],True)
    bot.arm_at(x,pre,(134.,169.),(92.,119.),True)
    base=eye.support;exp=None;xc=None;seat=None
    for i in range(9):
        f,a,v=bot.stable(lambda a:eye.edge(a,exp,xc),(3.,3.),timeout=7.)
        rx,rz=tip(bot.model,bot.q()[1:3])
        bot.emit('stack3_hover',gap_mm=v['gap'],lateral_mm=v['dx'],depth_mm=v['dy'],
                 row=v['bottom'],height_mm=rz,radial_mm=rx,image=bot.capture('stack3-hover-{}'.format(i),f))
        if not (-2.2<=v['gap']<=32. and abs(v['dx'])<=5.3 and abs(v['dy'])<=10.):
            raise Stop('STACK3_ALIGNMENT','윗 큐브와 2층 받침의 중심 또는 간격을 맞추지 못했습니다.')
        if -1.9<=v['gap']<=1.9 and abs(v['dx'])<=3.4 and abs(v['dy'])<=3.8:
            seat=v;break
        if v['gap']<.5:
            raise Stop('STACK3_CENTER','받침 가까이에서 윗 큐브 중심이 어긋났습니다.')
        dz=float(np.clip((v['gap']-1.2)*.6,.9,6.));nz=rz-dz
        nx=rx+float(np.clip(v['dy']*.45,-3.4,3.4))
        if not (lo<=nz<=109. and 139.<=nx<=165.):
            raise Stop('STACK3_WINDOW','검증된 3층 하강 범위를 벗어났습니다.')
        end=solve(bot.model,nx,nz,bot.q()[1:3]);bot.arm(end,(135.,169.),(lo-1.,116.),True,seat_precision=True)
        ax,az=tip(bot.model,bot.q()[1:3]);est=eye.project(base['xy'][0]+v['dx'],
                base['xy'][1]+v['dy']+rx-ax,base['h']+v['gap']+az-rz)
        exp=float(est[1]);xc=float(est[0])
    if seat is None:raise Stop('STACK3_SEAT','3층이 받침 위에 닿았는지 확인하지 못했습니다.')
    bot.emit('stack3_seated',gap_mm=seat['gap'],placement=seat)
    def rest(a):
        v=eye.edge(a,seat['bottom'],seat['cx'])
        return v if v is not None and abs(v['dx'])<=3.8 and abs(v['dy'])<=4.1 and -2.8<=v['gap']<=2.8 else None
    last_support=eye.base
    for goal,t in ((411,405),(434,424),(478,466)):
        if bot.jaw(goal,lambda tick,load:tick>=t and load<=180) is None:
            raise Stop('STACK3_JAW','3층 안착 후 집게를 목표 폭만큼 열지 못했습니다.')
        bot.held=None
        f,a,v=bot.stable(rest,(2.5,2.5),timeout=9.)
        if not eye.layers_still(last_support,a):
            bot.emit('stack3_support_unverified',image=bot.capture('stack3-support-after-open',f))
            raise Stop('STACK3_SUPPORT_MOVED','집게를 열 때 기존 두 층이 그대로 있었는지 확인되지 않았습니다.')
        last_support=a
        if max(abs(v[k]-seat[k]) for k in ('cx','bottom'))>3.5:
            raise Stop('STACK3_SLID','집게를 열 때 윗 큐브 위치가 달라졌습니다.')
    q=bot.guard(force=True);rx,rz=tip(bot.model,q[1:3])
    bot.arm(solve(bot.model,min(rx,155.),102.,q[1:3]),(123.,172.),(max(lo,rz-2.),119.),empty_recovery=True)
    bot.to_high(startup=True)
    f,a,v=bot.stable(rest,(2.5,2.5),timeout=9.)
    if not eye.layers_still(last_support,a) or not eye.layers_still(eye.base,a):
        bot.emit('stack3_support_unverified',image=bot.capture('stack3-support-after-retract',f))
        raise Stop('STACK3_SUPPORT_MOVED','빈 집게를 뗀 뒤 기존 두 층이 그대로 있었는지 확인되지 않았습니다.')
    if max(abs(v[k]-seat[k]) for k in ('cx','bottom'))>3.5:
        raise Stop('STACK3_SLID','빈 팔을 떼는 동안 3층 위치가 달라졌습니다.')
    return dict(image=bot.capture('zone1-layer3',f),layers=3,lateral_mm=round(v['dx'],1),
                depth_mm=round(v['dy'],1),verified_after_open=True)
