"""Read-only perception for the surveyed red-cube station."""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from carry_return import WAREHOUSE_RAYS
from cube_top import visible_top
from cube_instances import _red_box, _red_mask, warehouse_instances
from stacking_alignment import _recognize, detect_guides, detect_stacking_marks
from stack_zone3_pad_geometry import calibrate_pad
from warehouse_edge import _corners, _stripe, detect_warehouse_edge

WAREHOUSE_WIDE_OPEN_TICK=498
WAREHOUSE_MAX_OPEN_TICK=503
WAREHOUSE_JAW_MM_PER_TICK=7./39.


def red_boxes(a):
    mask = _red_mask(a)
    result = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        x,y,w,t = cv2.boundingRect(c)
        if w < 39 or t < 44 or cv2.contourArea(c) < 1550:
            continue
        result.append(_red_box(x,y,w,t,mask.shape))
    return result


def warehouse(a, reference=None, *, camera=None, tilt=621, diagnostics=None):
    """Use both corners where visible and verify an exposed junction when clipped."""
    v = detect_warehouse_edge(a, reference=reference)
    visible_right=warehouse_right_corner(a)
    if v and (visible_right is None or abs(v['anchors'][1][0]*640-visible_right['cx'])<=20.):
        axy = np.asarray(v['anchors'], float)*[640,360]
        s = np.asarray(v['sides'], float)*[640,360]
        if np.min(s[:,1])<=.1:
            return None
        if diagnostics is not None:
            diagnostics['method']='tape_corners'
        return axy,s,True
    h,s,v = cv2.split(cv2.cvtColor(a, cv2.COLOR_BGR2HSV))
    gray = cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    mask = ((s<95)&(gray<127)).astype(np.uint8)
    measured=observed_tape_pair(gray,s,visible_right)
    if measured is None and camera is not None and visible_right is not None:
        local=warehouse_from_visible_corners(a,camera,tilt,right=visible_right)
        if local is not None:
            if diagnostics is not None:
                diagnostics['method']='independent_tape_junctions'
            return local
    if measured is None and camera is not None and visible_right is not None:
        measured=warehouse_left_behind_cube(a,reference,camera,tilt,visible_right,gray,s)
        if measured is not None:
            if diagnostics is not None:
                diagnostics['method']='floor_calibration_left_occluded'
            return measured
    if measured is None:
        measured=tape_lines(mask,visible_right,gray,s)
        if measured is not None and camera is not None and not floor_outline_consistent(measured,camera,tilt):
            measured=None
    if measured is not None:
        if diagnostics is not None:
            diagnostics['method']='tape_fragments'
        return measured
    for c in sorted(cv2.findContours(mask[79:351],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2],
                    key=cv2.contourArea, reverse=True):
        x,y,w,t=cv2.boundingRect(c)
        if w<134 or t<115 or cv2.contourArea(c)<2850 or y>106:
            continue
        xy=c.reshape(-1,2)+[0,79]
        top=xy[xy[:,1]<=y+91]
        if len(top)<3:
            continue
        # A clipped view is only permission to track an already visible cube;
        # it is never permission to declare an empty floor.
        if diagnostics is not None:
            diagnostics['method']='partial_tape'
        return np.array([[max(0,x+12),y+79],[min(639,x+w-7),y+79]],float), None, False
    return None


def floor_outline_consistent(geometry,camera,tilt):
    """Reject loose image-line fits that cannot bound the same floor rectangle."""
    p,s,_=geometry
    try:
        p,s=np.asarray(p,float),np.asarray(s,float)
        q=warehouse_planar_points(np.vstack((p,p+s/s[:,1:]*45.)),camera,tilt)
        directions=np.vstack((q[1]-q[0],q[2:]-q[:2]))
        lengths=np.linalg.norm(directions,axis=1)
        if not np.isfinite(lengths).all() or min(lengths)<12.:
            return False
        rear,left,right=directions/lengths[:,None]
        return bool(left@right>=.91 and max(abs(rear@left),abs(rear@right))<=.34)
    except (ValueError,KeyError,TypeError,cv2.error):
        return False


def warehouse_tape_support(frame,geometry):
    """Count independently visible inside tape edges at a projected outline."""
    if geometry is None or not geometry[2]:
        return (0.,0.,0.)
    p,side,_=geometry
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    sat=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[:,:,1]
    def stripe(a,b,inward):
        t=np.linspace(0.,1.,80)
        line=a+(b-a)*t[:,None]
        keep=np.flatnonzero((line[:,0]>=6)&(line[:,0]<=633)&(line[:,1]>=7)&(line[:,1]<=349))
        if len(keep)<2 or np.linalg.norm(line[keep[-1]]-line[keep[0]])<27.:
            return 0.
        a,b=line[keep[[0,-1]]]
        n=np.asarray(inward,float)
        def score(k):
            first,last=a+k*n,b+k*n
            raw=_stripe(first,last,n,gray,sat)
            if raw<.38:
                return raw
            # Saturated foreground can hide part of a stripe. Count only
            # visibly measurable samples, while requiring a real majority.
            sample=first+(last-first)*np.linspace(.10,.88,13)[:,None]
            strip=np.rint(sample[:,None,:]+np.array([-4.,0.,4.])[None,:,None]*n).astype(int)
            x=np.clip(strip[:,:,0],0,639)
            y=np.clip(strip[:,:,1],0,359)
            visible=1.-np.mean(np.count_nonzero(sat[y,x]>105,axis=1)>=2)
            return min(1.,raw/visible) if .61<=visible<1. else raw
        return max(score(k) for k in (0.,-3.,3.,-5.,5.))
    direction=side/side[:,1:]
    rear=stripe(p[0],p[1],[0.,1.])
    sides=[]
    for start,ray,inward in zip(p,direction,([1.,0.],[-1.,0.])):
        score=stripe(start,start+75.*ray,inward)
        if score<.54 and rear>=.54:
            # A colored cube can cover the near corner while the rest of
            # the SAME tape edge remains visible on either side of it.
            uv=np.rint(start+np.arange(8.,76.,4.)[:,None]*ray).astype(int)
            uv=uv[(uv[:,0]>=0)&(uv[:,0]<640)&(uv[:,1]>=0)&(uv[:,1]<360)]
            if len(uv)>=8 and np.mean(sat[uv[:,1],uv[:,0]]>105)>=.25:
                middle=stripe(start+65.*ray,start+125.*ray,inward)
                lower=stripe(start+125.*ray,start+185.*ray,inward)
                score=max(score,min(middle,lower))
        sides.append(score)
    return rear,sides[0],sides[1]


def warehouse_from_visible_corners(frame,camera,tilt,*,right=None):
    """Join two observed tape junctions even when the contour is broken."""
    corners=[warehouse_corner(frame,0),right if right is not None else warehouse_corner(frame,1)]
    if any(c is None for c in corners):
        return None
    anchors=np.array([[c['cx'],c['bottom']] for c in corners])
    gap=anchors[1]-anchors[0]
    if gap[0]<125. or abs(gap[1]/gap[0])>.20:
        return None
    if max(abs(c['top_slope']-gap[1]/gap[0]) for c in corners)>.06:
        return None
    sides=np.array([[c['side_slope'],1.] for c in corners])
    geom=(anchors,sides,True)
    if sides[1,0]-sides[0,0]<.23 or not floor_outline_consistent(geom,camera,tilt):
        return None
    try:
        xy=warehouse_planar_points(anchors,camera,tilt)
    except (ValueError,cv2.error):
        return None
    if not 95.<=np.linalg.norm(xy[1]-xy[0])<=195.:
        return None
    return geom if min(warehouse_tape_support(frame,geom))>=.53 else None


def _warehouse_tape_tracks(gray,base,mask):
    pts=cv2.goodFeaturesToTrack(gray,90,.009,5,mask=mask)
    if pts is None or len(pts)<8:
        return None
    settings=dict(winSize=(23,23),maxLevel=3)
    matched,ok,err=cv2.calcOpticalFlowPyrLK(gray,base,pts,None,**settings)
    if matched is None:
        return None
    back,ok_back,_=cv2.calcOpticalFlowPyrLK(base,gray,matched,None,**settings)
    if back is None:
        return None
    decent=(ok.ravel()!=0)&(ok_back.ravel()!=0)&(err.ravel()<22.)
    decent&=(np.linalg.norm((back-pts).reshape(-1,2),axis=1)<=1.25)
    xy,uv=pts[decent,0],matched[decent,0]
    if len(xy)<8 or np.ptp(xy[:,0])<110. or np.ptp(xy[:,1])<43.:
        return None
    return xy,uv


def warehouse_scan_registration(native,wide,geometry,camera,tilt):
    """Map an alternate view back using only features on the tape plane."""
    anchors,sides,complete=geometry
    if not complete or min(warehouse_tape_support(wide,geometry))<.42:
        return None
    side=np.asarray(sides,float)/np.asarray(sides,float)[:,1:]
    gray=cv2.cvtColor(wide,cv2.COLOR_BGR2GRAY)
    base=cv2.cvtColor(native,cv2.COLOR_BGR2GRAY)
    mask=np.zeros_like(gray)
    coords=np.rint(np.vstack((anchors,anchors+105.*side))).astype(int)
    for i,j in ((0,1),(0,2),(1,3)):
        cv2.line(mask,tuple(coords[i]),tuple(coords[j]),255,27)
    hue=cv2.cvtColor(wide,cv2.COLOR_BGR2HSV)[:,:,1]
    mask[cv2.dilate((hue>87).astype(np.uint8),np.ones((11,11),np.uint8))!=0]=0
    for normalized in (False,True):
        if normalized:
            # Exposure can change while scanning. Normalize only the
            # feature image, never the raw tape validation.
            equalizer=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,6))
            tracks=_warehouse_tape_tracks(equalizer.apply(gray),equalizer.apply(base),mask)
        else:
            tracks=_warehouse_tape_tracks(gray,base,mask)
        if tracks is not None:
            result=_warehouse_registered_tape(native,tracks,anchors,side,camera,tilt)
            if result is not None:
                return result
    return None


def _warehouse_registered_tape(native,tracks,anchors,side,camera,tilt):
    xy,uv=tracks
    # A strict local fit is enough for the same viewpoint. A real pan can
    # warp the apparent tape and move highlights. Try a second tolerance only
    # when the result also agrees with a measured corner in the home image.
    points=np.float64(np.vstack((anchors,anchors+55.*side)))[None]
    for threshold in (2.,3.2):
        transform,inliers=cv2.estimateAffine2D(xy,uv,method=cv2.RANSAC,ransacReprojThreshold=threshold)
        if transform is None or inliers is None:
            continue
        good=inliers.ravel()!=0
        if np.count_nonzero(good)<8 or np.mean(good)<.73 or np.ptp(xy[good,0])<110. or np.ptp(xy[good,1])<43.:
            continue
        if not .79<=np.linalg.det(transform[:,:2])<=1.26:
            continue
        projected=cv2.transform(points,transform)[0]
        new=(projected[:2],projected[2:]-projected[:2],True)
        if (np.max(np.abs(projected[:2]-anchors))>87. or np.min(new[1][:,1])<36. or
                not floor_outline_consistent(new,camera,tilt)):
            continue
        rear,left,right=warehouse_tape_support(native,new)
        if rear<.54 or max(left,right)<.53:
            continue
        if threshold>2.:
            if rear<.60 or max(left,right)<.69 or min(left,right)<.42 or np.count_nonzero(good)<11:
                continue
            known=[(i,c) for i in (0,1) for c in [warehouse_corner(native,i)] if c is not None]
            far=projected[1]-projected[0]
            if not known or any(np.linalg.norm(new[0][i]-[c['cx'],c['bottom']])>9. or
                                abs(new[1][i,0]/new[1][i,1]-c['side_slope'])>.14 or
                                abs(far[1]/far[0]-c['top_slope'])>.075 for i,c in known):
                continue
        return new
    return None


def warehouse_survey_outline(native,views,camera,tilt):
    """Fuse agreeing alternate views and separately check the native tape."""
    registered=[warehouse_scan_registration(native,frame,geom,camera,tilt) for frame,geom in views]
    registered=[g for g in registered if g is not None]
    if not registered:
        return None
    p,s,_=registered[0]
    directions=[s/s[:,1:]]
    for q,t,_ in registered[1:]:
        if np.max(np.abs(p-q))>10. or np.max(np.abs(directions[0]-t/t[:,1:]))>.16:
            return None
        directions.append(t/t[:,1:])
    return np.median([g[0] for g in registered],axis=0),np.median(directions,axis=0),True


def warehouse_left_behind_cube(a,reference,camera,tilt,right,gray,sat):
    """Infer the hidden left side from a genuinely visible right corner."""
    if (not isinstance(reference,dict) or reference.get('version')!=2
            or reference.get('kind')!='far_edge' or not 611<=tilt<=646):
        return None
    # This fallback addresses a foreground cube hiding a clipped left side.
    # An arbitrary dark patch or a lone red object is not a warehouse.
    clipped=[b for b in warehouse_instances(a) if b['clipped'] and b['x']<=2
             and 170<=b['bottom']<=360 and not b.get('unresolved')]
    if not clipped or warehouse_corner(a,0) is not None:
        return None
    try:
        taught=np.asarray(reference['anchors'],float)*[640.,360.]
        if taught.shape!=(2,2) or not np.isfinite(taught).all():
            return None
        taught_tilt=int(round(512+float(reference['angles']['5'])*850./180.))
        taught_xy=warehouse_planar_points(taught,camera,taught_tilt)
        width=float(np.linalg.norm(taught_xy[1]-taught_xy[0]))
        if not 95.<=width<=195.:
            return None
        p=np.array([right['cx'],right['bottom']])
        rear=np.array([-95.,-95.*right['top_slope']])
        side=np.array([65.*right['side_slope'],65.])
        if (_stripe(p+.16*rear,p+rear,[0.,1.],gray,sat)<.58 or
                _stripe(p+.18*side,p+side,[-1.,0.],gray,sat)<.68):
            return None
        q=warehouse_planar_points([p,p+rear,p+side],camera,tilt)
        u=q[1]-q[0]
        v=q[2]-q[0]
        if min(np.linalg.norm(u),np.linalg.norm(v))<20.:
            return None
        u/=np.linalg.norm(u)
        v/=np.linalg.norm(v)
        if abs(float(u@v))>.20 or u[0]>=-.7 or v[1]<=.7:
            return None
        # The conservative inner width covers calibration/inside-edge
        # disagreement without tagging adjacent objects outside the tray.
        left=q[0]+.89*width*u
        xy=np.array([left,q[0],left+50.*v,q[0]+50.*v])
        rays=np.c_[xy,np.full(4,86.81)]@warehouse_basis(tilt).T
        k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
        if np.min(rays[:,2])<=15:
            return None
        uv=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
    except (ValueError,KeyError,TypeError,cv2.error):
        return None
    x,y=uv[0]
    if (not -48<=x<=140 or x>=p[0]-120 or
            not any(b['x']-12<=x<=b['x']+b['width']+8 and b['y']-12<=y<=b['bottom'] for b in clipped)):
        return None
    # Use the observed right line so objects across its tape stay excluded.
    return uv[:2],np.array([uv[2]-uv[0],[right['side_slope'],1.]]),True


def observed_tape_pair(gray,sat,right_corner):
    """Fit three independently supported inside edges across tape occlusion."""
    pool=[]
    for value in (104,117,127,135):
        m=((gray[88:350]<value)&(sat[88:350]<95)).astype(np.uint8)*255
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        lines=cv2.HoughLinesP(cv2.Canny(m,22,55),1,np.pi/180,24,minLineLength=42,maxLineGap=22)
        if lines is not None:
            pool.extend(lines.reshape(-1,4))
    top=[];legs=[[],[]]
    for x,y,u,v in pool:
        y+=88;v+=88
        a=np.array([x,y]);b=np.array([u,v])
        dx=u-x;dy=v-y
        if abs(dx)>=85 and max(y,v)<183 and abs(dy)<.24*abs(dx):
            s=dy/dx
            e=_stripe(a,b,[0.,1.],gray,sat)
            if e>=.67:
                top.append((s,y-s*x,min(x,u),max(x,u),e))
        if abs(dy)>=45 and max(y,v)>185 and abs(dx)<=1.8*abs(dy):
            s=dx/dy
            for i in (0,1):
                e=_stripe(a,b,[1.-2.*i,0.],gray,sat)
                if e>=.75:
                    legs[i].append((s,x-s*y,min(y,v),max(y,v),e))
    options=[]
    for sy,cy,l,r,et in top:
        for sl,cl,yl,el,ex in legs[0]:
            for sr,cr,yr,er,ey in legs[1]:
                if sr-sl<.38:
                    continue
                x0=(cl+sl*cy)/(1-sl*sy);x1=(cr+sr*cy)/(1-sr*sy)
                y0=cy+sy*x0;y1=cy+sy*x1
                if not (17<=x0<x1<=623 and 173<=x1-x0<=440 and
                        100<=y0<=185 and 96<=y1<=177 and -20<=yl-y0<=119 and
                        -19<=yr-y1<=118 and min(r,x1)-max(l,x0)>=.72*(r-l)):
                    continue
                if right_corner is not None and abs(x1-right_corner['cx'])>16:
                    continue
                points=np.array([[x0,y0],[x1,y1]])
                weight=(r-l)*et+.50*((el-yl)*ex+(er-yr)*ey)
                options.append((weight,points,np.array([[sl,1.],[sr,1.]])))
    if not options:
        return None
    score,p,s=max(options,key=lambda o:o[0])
    if any(w>=score*.9 and np.max(np.abs(q-p))>20 for w,q,_ in options):
        return None
    return p,s,True


def tape_lines(mask,right_corner=None,gray=None,sat=None):
    '''Fit the rear stripe and two exposed side stripes at the outward pan angle.'''
    sm=cv2.morphologyEx(mask[88:350]*255,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    lines=cv2.HoughLinesP(cv2.Canny(sm,22,55),1,np.pi/180,25,minLineLength=45,maxLineGap=32)
    if lines is None:
        return None
    tops=[]; sides=[]; left_legs=[]
    for x,y,a,b in np.asarray(lines).reshape(-1,4):
        y+=88; b+=88
        dx,dy=a-x,b-y
        if abs(dx)>89 and abs(dy/dx)<.29 and 99<=min(y,b)<=170 and max(y,b)<193:
            tops.append((float(dy/dx),float(y-dy/dx*x), min(x,a),max(x,a)))
        if abs(dy)>55 and abs(dx/dy)<2.25 and max(y,b)>213:
            sl=float(dx/dy)
            sides.append((sl,float(x-sl*y),min(y,b),max(y,b)))
            if (right_corner is not None and
                    _stripe(np.array([x,y]),np.array([a,b]),[1.,0.],gray,sat)>=.76):
                left_legs.append((sl,float(x-sl*y),min(y,b),abs(dy)))
    if right_corner is not None:
        r=right_corner
        sy=r['top_slope'];cy=r['bottom']-sy*r['cx'];sr=r['side_slope']
        options=[]
        for sl,cl,yl,length in left_legs:
            x0=(cl+sl*cy)/(1-sl*sy)
            y0=cy+sy*x0
            if 14<=x0 and 145<=r['cx']-x0<=490 and yl-y0<140 and sr-sl>=.30:
                options.append((length,x0,y0,sl))
        if options:
            length,x0,y0,sl=max(options)
            if all(v[0]<length-17 or abs(v[1]-x0)<=19 for v in options):
                return np.array([[x0,y0],[r['cx'],r['bottom']]]),np.array([[sl,1.],[sr,1.]]),True
    options=[]
    for sy,cy,l,r in tops:
        for sl,cl,yl,el in sides:
            for sr,cr,yr,er in sides:
                if sr-sl<.30 or abs(1-sl*sy)<.2 or abs(1-sr*sy)<.2:
                    continue
                x0=(cl+sl*cy)/(1-sl*sy);x1=(cr+sr*cy)/(1-sr*sy)
                y0,y1=cy+sy*x0,cy+sy*x1
                if not (10<=x0<x1<=629 and 145<=x1-x0<=490 and
                        abs(y0-yl)<63 and abs(y1-yr)<63 and
                        min(r,x1)-max(l,x0)>.50*(r-l)):
                    continue
                if right_corner is not None and (abs(x1-right_corner['cx'])>19. or
                                                 abs(y1-right_corner['bottom'])>16.):
                    continue
                choices=np.asarray([[x0,y0],[x1,y1]])
                options.append((r-l+.45*(el-yl+er-yr),choices,np.array([[sl,1.],[sr,1.]])))
    if not options:
        return None
    score,anchors,sides=max(options,key=lambda v:v[0])
    if any(s>=score-10 and np.max(abs(a-anchors))>22. for s,a,_ in options):
        return None
    return anchors,sides,True


def warehouse_objects(a, region, *, instances=False):
    if region is None:
        return []
    axy, sides, complete = region
    found=[]
    for b in warehouse_instances(a) if instances else red_boxes(a):
        x,y=b['cx'], b['bottom']
        if instances:
            # The distant edge can contain visible but unreachable cubes.
            # Retain them for presence reporting, not as pickup targets.
            if b['y']<76 or y<140 or (not b.get('unresolved') and not 39<=b['width']<=172):
                continue
        elif b['y']<90 or y<165 or not 49<=b['width']<=172:
            continue
        if complete:
            l,r=axy[:,0]+(y-axy[:,1])*sides[:,0]/sides[:,1]
            far=np.interp(x,axy[:,0],axy[:,1])
            if not (l-12<=x<=r+12 and y>=far+21):
                continue
        elif not axy[0,0]-110<=x<=axy[1,0]+68:
            continue
        found.append(b)
    return sorted(found,key=lambda b:b['bottom'],reverse=True)


def warehouse_corner(a,side_index):
    """Require two real tape legs, even if the rest of the warehouse is offscreen."""
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    sat=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)[:,:,1]
    found=[]
    for threshold in (90,100,105,115,120,125,135,145,150):
        mask=cv2.morphologyEx(((gray<threshold)&(sat<87)).astype(np.uint8)*255,
                              cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        for p,top,side in _corners(mask)[side_index]:
            if not (36<=p[0]<=545 and 103<=p[1]<=202 and abs(top[0])>=24 and side[1]>=50):
                continue
            q=p+top*min(1.,105./abs(top[0]))
            r=p+side*min(1.,70./side[1])
            top_support=_stripe(p,q,[0.,1.],gray,sat)
            side_support=_stripe(p,r,[-1. if side_index else 1.,0.],gray,sat)
            if ((top_support>=.77 and side_support>=.77) or
                    (side_index==1 and top_support>=.53 and side_support>=.92)):
                found.append((p[0],p[1],top[1]/top[0],side[0]/side[1]))
    if len(found)<2 or np.max(np.ptp(np.asarray(found)[:,:2],axis=0))>7.:
        return clipped_warehouse_corner(gray,sat) if side_index==1 else None
    x,y,t,s=np.median(found,axis=0)
    return dict(cx=float(x),bottom=float(y),top_slope=float(t),side_slope=float(s))


def clipped_warehouse_corner(gray,sat):
    """Fit a clipped tape junction from two separately observed inside edges."""
    top=[];side=[]
    for threshold in (95,110,128):
        roi=((gray[106:349,:460]<threshold)&(sat[106:349,:460]<87)).astype(np.uint8)*255
        roi=cv2.morphologyEx(roi,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        lines=cv2.HoughLinesP(cv2.Canny(roi,25,73),1,np.pi/180,19,minLineLength=23,maxLineGap=9)
        if lines is None:
            continue
        for x,y,u,v in lines.reshape(-1,4):
            y+=106;v+=106
            dx=u-x;dy=v-y
            p=np.array([x,y]);q=np.array([u,v])
            if abs(dx)>=27 and max(y,v)<=192 and -.27<=dy/dx<=.01:
                s=dy/dx
                score=_stripe(p,q,[0.,1.],gray,sat)
                if score>=.76:
                    top.append((s,y-s*x,min(x,u),max(x,u),score))
            if abs(dy)>=44 and max(y,v)>202 and -.94<=dx/dy<=1.30:
                s=dx/dy
                score=_stripe(p,q,[-1.,0.],gray,sat)
                if score>=.79:
                    side.append((s,x-s*y,min(y,v),abs(dy),score))
    options=[]
    for st,ct,l,r,wt in top:
        for ss,cs,ys,length,ws in side:
            x=(cs+ss*ct)/(1.-ss*st)
            y=ct+st*x
            gap=x-r
            occluded=False
            if 15.<gap<=121.:
                sx=np.rint(np.linspace(r+4.,x-5.,25)).astype(int)
                sy=np.rint(ct+st*sx).astype(int)
                occluded=float(np.mean(sat[sy,sx]>=93))>=.62
            if (34.<=x<=424. and 113.<=y<=193. and -9.<=ys-y<=32. and
                    (-6.<=gap<=15. or occluded)):
                options.append((wt*(r-l)+min(80.,length)*.5*ws,x,y,st,ss))
    if not options:
        return None
    weight,x,y,st,ss=max(options)
    if any(w>=weight*.84 and abs(other-x)>9. for w,other,*_ in options):
        return None
    return dict(cx=float(x),bottom=float(y),top_slope=float(st),side_slope=float(ss))


def warehouse_right_corner(a):
    return warehouse_corner(a,1)


def warehouse_track_leg(a,previous,sign):
    """Track a previously verified tape side while a cube obscures its junction."""
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    sat=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)[:,:,1]
    mask=cv2.morphologyEx(((gray<128)&(sat<87)).astype(np.uint8)*255,
                          cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    lines=cv2.HoughLinesP(cv2.Canny(mask,22,55),1,np.pi/180,25, minLineLength=54,maxLineGap=18)
    if lines is None:
        return None
    y0=previous['bottom']
    candidates=[]
    for x,y,u,v in lines.reshape(-1,4):
        if abs(v-y)<52 or min(y,v)<y0-12 or min(y,v)>y0+128:
            continue
        slope=(u-x)/(v-y)
        x0=x+(y0-y)*slope
        if not (-5.<=sign*(x0-previous['cx'])<=56. and
                abs(slope-previous['side_slope'])<=.48):
            continue
        evidence=_stripe(np.array([x,y]),np.array([u,v]),[1.-2.*previous['side'],0.],gray,sat)
        if evidence>=.84:
            candidates.append((abs(v-y)*evidence,x0,slope))
    if not candidates:
        return None
    best=max(candidates)
    if any(w>=best[0]*.74 and abs(x-best[1])>11. for w,x,_ in candidates):
        return None
    return dict(cx=float(best[1]),bottom=y0,side_slope=float(best[2]))


def slot_lanes(a):
    marks=detect_stacking_marks(a)
    gray=cv2.cvtColor(a[:139,8:632],cv2.COLOR_BGR2GRAY)
    for z in (1,2,3):
        if z in marks:
            continue
        votes=[]
        for k in (7,9,11,13,15,17):
            options=[v for v in _recognize(gray,k) if v['zone']==z]
            if len(options)==1:
                votes.append(options[0])
        if len(votes)>=3 and np.ptp([v['x'] for v in votes])<=4.:
            marks[z]=votes[len(votes)//2]
    groups=[]
    for cut in (9,14,19,24,29,34,39):
        t=np.zeros_like(a)
        t[:360-cut]=a[cut:]
        for d in detect_guides(t):
            x,y,w=d['x'],d['y']+cut,d['width']
            if not 88<=y<=154:
                continue
            for g in groups:
                if abs(g[0][0]-x)<=8 and abs(g[0][1]-y)<=8:
                    g.append((x,y,w,cut))
                    break
            else:
                groups.append([(x,y,w,cut)])
    lanes=[dict(zip(('x','y','w'),map(float,np.median(g,axis=0)[:3])))
           for g in groups if len({p[3] for p in g})>=2]
    lanes.sort(key=lambda b:b['x'])
    linked={}
    for zone,mark in marks.items():
        match=[g for g in lanes if abs(mark['x']-g['x'])<=27 and 22<=g['y']-mark['y']<=61]
        if len(match)==1:
            linked[zone]=match[0]
    if len(lanes)==3 and any(linked.get(z)==lanes[z-1] for z in linked) and all(
            linked[z]==lanes[z-1] for z in linked) and min(np.diff([g['x'] for g in lanes]))>125:
        linked.update({z:g for z,g in enumerate(lanes,1)})
    # An adjacent, positively identified symbol still anchors the station
    # when the held cube covers a symbol but not its guide below.
    inferred={}
    for zone,anchor in linked.items():
        for step in (-1,1):
            candidate=zone+step
            if candidate not in (1,2,3) or candidate in linked:
                continue
            matches=[g for g in lanes if g not in linked.values()
                     and 175.<=step*(g['x']-anchor['x'])<=285.
                     and abs(g['y']-anchor['y'])<=20. and .58<=g['w']/anchor['w']<=1.62]
            if len(matches)==1:
                inferred.setdefault(candidate,[]).append(matches[0])
    for zone,proposals in inferred.items():
        if all(v==proposals[0] for v in proposals) and sum(
                proposals[0] in p for p in inferred.values())==1:
            linked[zone]=proposals[0]
    # A held cube can cover the top crossbar of lane 1 as well as its square.
    # Require the real circle and its own guide, plus both middle crossbars.
    if 1 not in marks and 2 in linked and 2 in marks and cargo(a,True) is not None:
        anchor=linked[2]
        if 478.<=anchor['x']<=595.:
            votes=[]
            for cut in (94,101,108,115,122,129):
                t=np.zeros_like(a)
                t[:360-cut]=a[cut:]
                middle=[dict(x=g['x'],y=g['y']+cut,w=g['width']) for g in detect_guides(t)
                        if 64.<=g['y']+cut-anchor['y']<=91.]
                right=[g for g in middle if 3.<=anchor['x']-g['x']<=22.
                       and .77<=g['w']/anchor['w']<=1.22]
                left=[g for g in middle if 190.<=anchor['x']-g['x']<=264.
                      and 1.05<=g['w']/anchor['w']<=1.67]
                if len(right)==len(left)==1 and abs(right[0]['y']-left[0]['y'])<=8.:
                    votes.append(left[0])
            if len(votes)>=3 and np.ptp([g['x'] for g in votes])<=5.:
                x,w=np.median([[g['x'],g['w']] for g in votes],axis=0)
                if 1 not in linked or abs(linked[1]['x']-x)<=6.:
                    linked[1]=dict(x=float(x+1.5),y=anchor['y'],w=float(w))
    return linked, lanes


def _anchor_matches(reference, live, patches, radius):
    r=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
    a=cv2.cvtColor(live,cv2.COLOR_BGR2GRAY)
    found=[]
    for x,y,w,h in patches:
        if min(x,y)<radius or x+w+radius>640 or y+h+radius>360:
            # The vertical motion allowed is much smaller than the horizontal.
            if min(x,640-x-w)<radius or min(y,360-y-h)<12:
                continue
        src=r[y:y+h,x:x+w]
        if np.std(src)<5.0:
            continue
        result=cv2.matchTemplate(a[y-12:y+h+12,x-radius:x+w+radius],src,cv2.TM_CCOEFF_NORMED)
        _,score,_,(xx,yy)=cv2.minMaxLoc(result)
        if score>=.75 and 0<xx<2*radius and 0<yy<24:
            found.append((xx-radius,yy-12,float(score)))
    return found


def register(reference, live, patches, radius=33):
    found=_anchor_matches(reference,live,patches,radius)
    if len(found)<2:
        return None
    best=max(([v for v in found if max(abs(v[0]-k[0]),abs(v[1]-k[1]))<=3] for k in found),
             key=lambda g:(len(g),sum(v[2] for v in g)))
    return np.median(np.asarray(best)[:,:2],axis=0) if len(best)>=2 else None


def floor_guide_shift(a, corners, radius=33, vertical=14):
    """Match both floor sides and the front stroke at the already identified bay."""
    shift=_floor_guide_shift(a,corners,radius,vertical,2)
    if shift is None:
        shift=_floor_guide_shift(a,corners,radius,vertical,3)
    return shift


def _floor_guide_shift(a, corners, radius, vertical, spread):
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)[:,:,1]
    p=np.asarray(corners,dtype=np.float32)
    xx,yy=np.meshgrid(np.arange(-radius,radius+1,dtype=np.float32),
                      np.arange(-vertical,vertical+1,dtype=np.float32))
    xx,yy=xx.ravel(),yy.ravel()
    scores=[];supports=[]
    for i,j in ((0,3),(1,2),(3,2)):
        edge=p[j]-p[i]
        normal=edge[::-1]*np.array([1.,-1.],dtype=np.float32)/np.linalg.norm(edge)
        points=p[i]+np.linspace(.12,.88,21,dtype=np.float32)[:,None]*edge
        x=xx[:,None]+points[:,0]
        y=yy[:,None]+points[:,1]
        def read(src,k):
            return cv2.remap(src,x.astype(np.float32)+k*normal[0],
                             y.astype(np.float32)+k*normal[1],
                             cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        def ridge(k):
            flank=np.minimum(read(gray,k-3.),read(gray,k+3.))
            return np.maximum(0.,flank-read(gray,k))-.65*abs(k)
        # Projected corners are surveyed at a nearby pose. Permit a
        # slight angular change without confusing a wide shadow for a stroke.
        contrast=np.maximum.reduce([ridge(k) for k in range(-spread,spread+1)])
        contrast=np.maximum(0.,contrast)*(read(sat,0.)<98)
        scores.append(np.mean(np.minimum(contrast,24.),axis=1))
        supports.append(np.mean(contrast>=3.5,axis=1))
    coverage=np.min(supports,axis=0)
    strength=np.mean(scores,axis=0)
    valid=((coverage>=.62)&(strength>=5.))|((coverage>=12./21.)&(strength>=14.))
    if not valid.any():
        return None
    merit=np.where(valid,strength+coverage*4.,-np.inf)
    i=int(np.argmax(merit))
    if (abs(xx[i])>=radius or abs(yy[i])>=vertical or
            np.any((merit>merit[i]-.70)&((abs(xx-xx[i])>7)|(abs(yy-yy[i])>5)))):
        return None
    return np.array([xx[i],yy[i]])


def floor_guard_patches(a, corners):
    """Choose stationary detail outside the arm's path on opposite sides."""
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    sat=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)[:,:,1]
    x=int(np.mean(np.asarray(corners)[:,0]))
    answer=[]
    for left,right in ((x-128,x-55),(x+55,x+205)):
        lo=max(35,left+20);hi=min(605,right-20)
        mask=np.zeros_like(gray)
        mask[78:311,lo:hi]=255
        mask[cv2.dilate((sat>=105).astype(np.uint8),np.ones((37,37),np.uint8))>0]=0
        pts=cv2.goodFeaturesToTrack(gray,maxCorners=16,qualityLevel=.008,
                                    minDistance=26,mask=mask,blockSize=5)
        patches=[]
        if pts is not None:
            for ax,ay in np.rint(pts.reshape(-1,2)).astype(int):
                if np.std(gray[ay-22:ay+22,ax-20:ax+20])>=5:
                    patches.append((ax-20,ay-22,40,44))
        answer.append(patches[:5])
    # Add short patches straddling the visible board edge and its floor
    # seam. The gripper can cover the stronger feature points higher up.
    y=int(round(np.mean(np.asarray(corners)[:2,1])))
    for i,edge in enumerate((x-126,x+145)):
        for sy in (y-20,y-8):
            if 13<=edge<=583 and 13<=sy<=302:
                sample=gray[sy:sy+44,edge:edge+44]
                if np.std(sample)>=5.:
                    answer[i].append((edge,sy,44,44))
    return answer


def floor_wing_patches(a,corners):
    """Use the lower board/deck edges, outside the central gripper corridor."""
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    p=np.asarray(corners)
    x=int(round(float(np.mean(p[:,0]))))
    rear=int(round(float(np.mean(p[:2,1]))))
    front=int(round(float(np.mean(p[2:,1]))))
    banks=[
        [(x-106,rear+9,26,26),(x-110,rear+5,26,26),
         (x-126,front+14,45,25),(x-116,rear+9,38,32)],
        [(x+69,front+8,24,50),(x+99,front+3,24,50),
         (x+60,front+17,24,45),(x+125,rear+10,38,38)]
    ]
    return [[(u,v,w,h) for u,v,w,h in bank
             if 12<=u and u+w<=628 and 13<=v and v+h<=347
             and np.std(gray[v:v+h,u:u+w])>=4.8] for bank in banks]


def floor_wing_shift(reference,live,wings):
    left,right=(_anchor_matches(reference,live,part,12) for part in wings)
    compatible=[((np.array(a[:2])+np.array(b[:2]))*.5,a[2]+b[2]) for a in left for b in right
                if max(abs(a[j]-b[j]) for j in (0,1))<=2 and min(a[2],b[2])>=.79]
    if not compatible:
        return None
    move,score=max(compatible,key=lambda p:p[1])
    if any(s>=score-.045 and np.max(np.abs(d-move))>3.5 for d,s in compatible):
        return None
    return move


def zone1_board_edge_shift(reference,live,corners):
    """Check both sides of zone 1 if the arm shadows the primary patches."""
    p=np.asarray(corners)
    x=int(round(float(np.mean(p[:,0]))))
    rear=int(round(float(np.mean(p[:2,1]))))
    front=int(round(float(np.mean(p[2:,1]))))
    grays=[cv2.GaussianBlur(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),(3,3),0).astype(np.float32)
           for a in (reference,live)]
    gradients=[cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3) for g in grays]
    edges=[cv2.Laplacian(cv2.GaussianBlur(g,(5,5),0),cv2.CV_32F) for g in grays]
    tests=[(gradients,(x-110,rear-18,24,24),5.,.78),
           (edges,(x-95,front+22,24,24),.55,.78),
           (edges,(x-92,front+26,26,24),.55,.78)]
    left=[]
    for (a,b),(u,v,w,h),texture,floor in tests:
        if not (12<=u<=628-w and 12<=v<=348-h):
            continue
        src=a[v:v+h,u:u+w]
        if np.std(src)<texture:
            continue
        scores=cv2.matchTemplate(b[v-9:v+h+9,u-9:u+w+9],src,cv2.TM_CCOEFF_NORMED)
        _,score,_,(sx,sy)=cv2.minMaxLoc(scores)
        scores[max(0,sy-2):sy+3,max(0,sx-2):sx+3]=-1.
        if score>=floor and score-cv2.minMaxLoc(scores)[1]>=.045 and 0<sx<18 and 0<sy<18:
            left.append((sx-9,sy-9))
    right=_anchor_matches(reference,live,[(x+139,rear+2,42,40),
                                           (x+176,rear+13,42,40),
                                           (x+223,rear+46,42,40)],12)
    right=[v[:2] for v in right if v[2]>=.81]
    if len(left)<2 or len(right)<2:
        return None
    both=np.asarray(left+right)
    return np.median(both,axis=0) if np.max(np.ptp(both,axis=0))<=3. else None


def floor_guard_shift(reference, live, patches):
    """Require independent, agreeing registration on both sides of the bay."""
    left,right=(_anchor_matches(reference,live,part,12) for part in patches)
    pairs=[(a,b) for a in left for b in right if max(abs(a[j]-b[j]) for j in (0,1))<=2]
    if not pairs:
        return None
    a,b=max(pairs,key=lambda p:p[0][2]+p[1][2])
    return (np.array(a[:2])+np.array(b[:2]))*.5


def floor_guard_agrees_with_visible_guide(reference,live,patches,shift):
    # The central arm may cover one side. In that case require a separately
    # tracked wall feature to agree with the still-visible floor strokes.
    return any(max(abs(dx-shift[0]),abs(dy-shift[1]))<=2.5
               for bank in patches
               for dx,dy,_ in _anchor_matches(reference,live,bank,12))


def cargo(a, high=False):
    valid=[]
    for b in red_boxes(a):
        if 284<=b['cx']<=385 and (b['y']<45 and 20<=b['bottom']<=155 if high else
                                  84<=b['bottom']<=351):
            valid.append(b)
    return min(valid,key=lambda b:b['y']) if valid else None


def transport_cube_edge(frame,box=None):
    """Fit the visible bottom of the held cube, including when its top is clipped."""
    if box is None:
        box=cargo(frame,True) or cargo(frame,False)
    if box is None or not 55<box['width']<170:
        return None
    x,y,w,h=(box[k] for k in ('x','y','width','height'))
    mask=_red_mask(frame)[y:y+h,x:x+w]
    cols=np.arange(w//5,w-w//5)
    visible=mask[:,cols].any(axis=0)
    if visible.mean()<.85:
        return None
    cols=cols[visible]
    bottom=h-1-np.argmax(mask[::-1,cols]!=0,axis=0)
    slope,offset=np.polyfit(cols,bottom,1)
    inliers=np.abs(bottom-(slope*cols+offset))<=3.
    if inliers.mean()<.85 or np.ptp(cols[inliers])<w*.48:
        return None
    slope,offset=np.polyfit(cols[inliers],bottom[inliers],1)
    angle=math.degrees(math.atan(slope))
    center_bottom=float(y+offset+slope*w/2)
    if abs(angle)>13. or box['bottom']-center_bottom>12.:
        return None
    return dict(cx=box['cx'],bottom=center_bottom,tilt=angle)


def warehouse_occluded_cargo(a):
    """Track the upper part of a held cube against a lower red background cube."""
    h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
    mask=((h<11)|(h>=171))&(s>=106)&(v>=56)
    found=[]
    for b in red_boxes(a):
        x,y,w,height=[b[k] for k in ('x','y','width','height')]
        if not (158<=w<=295 and 115<=height<=267 and 205<=x<=328 and y<=180):continue
        sy=y+int(.15*height);ey=y+int(.37*height)
        span=np.flatnonzero(mask[sy:ey,x:x+w].mean(axis=0)>=.69)+x
        runs=[r for r in np.split(span,np.flatnonzero(np.diff(span)>3)+1)
              if 80<=len(r)<=174 and 289<=(r[0]+r[-1])/2<=386]
        if len(runs)!=1:continue
        r=runs[0];mid=float((r[0]+r[-1])/2.);half=max(19,int(.26*len(r)))
        scans=mask[sy:360,int(mid)-half:int(mid)+half].mean(axis=1)>.71
        ys=np.flatnonzero(scans)
        if not len(ys) or ys[0]>4:continue
        groups=np.split(ys,np.flatnonzero(np.diff(ys)>4)+1)
        bottom=sy+int(groups[0][-1])+1
        if not 64<=bottom-y<=188 or bottom>b['bottom']-9:continue
        found.append(dict(x=int(r[0]),y=y,width=int(len(r)),height=bottom-y,
                          cx=mid,bottom=bottom,clipped=False,color='red'))
    return found[0] if len(found)==1 else None


def top_face(a,b):
    return visible_top(a,b)


def top_yaw(top,camera,rotation):
    K=np.asarray(camera['intrinsics'],float)
    D=np.asarray(camera['distortion'],float)
    corners=np.asarray(top['top_corners_px'],float)
    und=cv2.undistortPoints(corners.reshape(-1,1,2),K,D).reshape(-1,2)
    rays=np.c_[und,np.ones(4)] @ np.asarray(rotation)
    if np.any(abs(rays[:,2])<.10):
        return None
    xy=rays[:,:2]/rays[:,2,None]
    axes=np.roll(xy,-1,axis=0)-xy
    lengths=np.linalg.norm(axes,axis=1)
    if min(lengths)<1e-3 or max(lengths)/min(lengths)>1.42:
        return None
    turns=(np.degrees(np.arctan2(axes[:,1],axes[:,0]))+45.)%90.-45.
    if np.ptp(turns)>13.:
        return None
    return float(np.median(turns))


def warehouse_basis(tilt=618):
    pitch=(tilt-618)*math.pi/850.
    c,s=math.cos(pitch),math.sin(pitch)
    return np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]]) @ np.asarray(WAREHOUSE_RAYS)


def projected_tilt_pixels(uv,camera,old,new):
    k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
    rays=np.c_[cv2.undistortPoints(uv[:,None,:],k,d).reshape(-1,2),np.ones(len(uv))]
    rays=rays@warehouse_basis(old)@warehouse_basis(new).T
    return cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)


def warehouse_yaw(a,b,camera,tilt=618):
    top=top_face(a,b)
    if top is not None:
        # At the fixed down-tilt this basis is local to the camera/arm, not
        # rotated a second time by the pan encoder.
        yaw=top_yaw(top,camera,warehouse_basis(tilt))
        if yaw is not None:
            return yaw
    try:
        from placement_wall_check import _front_top
        h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
        mask=(((h<11)|(h>=171))&(s>=103)&(v>=56))
        return top_yaw(_front_top(a,mask,b),camera,warehouse_basis(tilt))
    except ValueError:
        return None


def warehouse_planar_points(p,camera,tilt=618,height=0.):
    """Local metric projected onto a plane parallel to the surveyed floor."""
    K=np.asarray(camera['intrinsics'],float)
    D=np.asarray(camera['distortion'],float)
    u=cv2.undistortPoints(np.asarray(p,float).reshape(-1,1,2),K,D).reshape(-1,2)
    ray=np.c_[u,np.ones(len(u))] @ warehouse_basis(tilt)
    if np.any(ray[:,2]<.15):
        raise ValueError('Warehouse floor ray is not usable')
    return (86.81-height)*ray[:,:2]/ray[:,2,None]


def warehouse_point(p,camera):
    return warehouse_planar_points([p],camera)[0]


def warehouse_cube_profile(corners,camera,tilt,top_visible=False):
    """Pose from the front quadrilateral and a second visible face."""
    uv=np.asarray(corners,dtype=float)
    if uv.shape!=(6,2) or not np.all(np.isfinite(uv)):
        return None
    side_z=-30 if top_visible else 0
    obj=np.array([[-15,0,-30],[15,0,-30],[15,0,0],[-15,0,0],
                  [-15,-30,side_z],[15,-30,side_z]],dtype=float)
    k=np.asarray(camera['intrinsics'],float)
    d=np.asarray(camera['distortion'],float)
    try:
        ok,r,t=cv2.solvePnP(obj,uv,k,d,flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok or t.ravel()[2]<30.:
        return None
    check=cv2.projectPoints(obj,r,t,k,d)[0].reshape(-1,2)
    error=float(np.sqrt(np.mean(np.sum((uv-check)**2,axis=1))))
    basis=warehouse_basis(tilt)
    rotation=basis.T@cv2.Rodrigues(r)[0]
    origin=basis.T@t.ravel()
    if error>2.8 or rotation[2,2]<.50:
        return None
    lower=np.array([[x,y,0.] for y in (0.,-30.) for x in (-15.,15.)])@rotation.T+origin
    centre=origin+rotation@np.array([0.,-15.,0.])
    body_center=origin+rotation@np.array([0.,-15.,-15.])
    return dict(tilt_deg=math.degrees(math.acos(float(np.clip(rotation[2,2],-1.,1.)))),
                min_gap_mm=float(86.81-np.max(lower[:,2])),footprint_mm=lower[:,:2].tolist(),
                centre_mm=centre[:2].tolist(),rms_px=error,
                body_center_mm=body_center.tolist(),rotation=rotation.tolist(),
                yaw_deg=float(np.degrees(np.arctan2(rotation[1,0],rotation[0,0]))))


@lru_cache(maxsize=6)
def _open_tip_templates(alternate=False):
    name=('warehouse-open-jaw-high-tilt.png' if alternate=='high_tilt' else
          'warehouse-open-jaw-near-low.png' if alternate=='near_low' else
          'warehouse-open-jaw-near-view.png' if alternate=='near' else
          'warehouse-open-jaw-alt-view.png' if alternate else 'warehouse-open-jaw-tips.png')
    source=Path(__file__).resolve().parent/'fixtures'/name
    image=cv2.imread(str(source),cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape!=(19,38):
        raise ValueError('The open-jaw tip reference is missing')
    return image[:,:19],image[:,19:]


def warehouse_floor_front(a,b,camera,tilt,yaw,wide_yaw=False):
    """Find the lower edge of the front face, excluding the receding side."""
    if b['clipped'] or (yaw is None and not wide_yaw) or (yaw is not None and abs(yaw)>(43. if wide_yaw else 15.)):
        return None
    y0=b['bottom']-46
    x0=b['x']
    h,s,v=cv2.split(cv2.cvtColor(a[y0:b['bottom']+2,x0:x0+b['width']],cv2.COLOR_BGR2HSV))
    mask=(((h<11)|(h>=171))&(s>=107)&(v>=57))
    points=[]
    for x in range(1,b['width']-1,2):
        red=np.flatnonzero(mask[:,x])
        if len(red)>=5:
            points.append((x0+x,y0+red[-1]))
    if len(points)<20:
        return None
    xy=warehouse_planar_points(points,camera,tilt)
    x,y=xy.T
    # With yaw, the silhouette can have two differently sloped segments.
    # Look for the long, nearly transverse face rather than fitting both.
    best=None
    for i in range(len(x)-1):
        for j in range(i+1,len(x)):
            dx=x[j]-x[i]
            if not 14.<=dx<=30.:
                continue
            slope=(y[j]-y[i])/dx
            turn=math.degrees(math.atan(slope))
            if (yaw is not None and abs(turn-yaw)>15.) or abs(turn)>(43. if wide_yaw else 24.):
                continue
            mask=np.abs(y-(y[i]+slope*(x-x[i])))<=.8
            indices=np.flatnonzero(mask)
            if len(indices)<18 or x[indices[-1]]-x[indices[0]]<20.:
                continue
            density=len(indices)/float(indices[-1]-indices[0]+1)
            if density<.86:
                continue
            residual=np.mean(np.abs(y[mask]-(y[i]+slope*(x[mask]-x[i]))))
            score=(len(indices),-residual)
            if best is None or score>best[0]:
                best=(score,mask)
    if best is None:
        return None
    chosen=best[1]
    xx=x[chosen]
    slope,intercept=np.polyfit(xx,y[chosen],1)
    width=np.ptp(xx)*math.hypot(1.,slope)
    if not 20.<=width<=34.:
        return None
    middle=(xx[0]+xx[-1])*.5
    return np.array([middle,slope*middle+intercept]),math.atan(slope)


def warehouse_jaw_pixels(a,b,tilt,jaw_tick,probe=False,mid_near=False,*,min_bottom=205):
    """Locate both independently visible jaw fasteners in the current view."""
    if not ((436 if probe else 465)<=jaw_tick<=WAREHOUSE_MAX_OPEN_TICK and 611<=tilt<=(646 if mid_near else 627) and
            not b['clipped'] and 315<=b['cx']<=347 and min_bottom<=b['bottom']<=(352 if mid_near else 282)):
        return None
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    cx=int(round(b['cx']))
    top=max(30,b['bottom']-int((.93 if mid_near else .77)*b['height']))
    bot=min(350,b['bottom']-int(.08*b['height']))
    if bot-top<19:
        return None
    extent=131 if mid_near else 112
    ranges=((cx-extent,cx-35),(cx+33,cx+extent)) if probe else (
        (cx-extent,cx-44),(cx+42,cx+extent))
    matches=None
    variants=(False,True,'near','near_low') if mid_near else (False,True)
    if mid_near and 611<=tilt<=646:
        variants=('high_tilt',)+variants
    for alternate in variants:
        pair=[]
        for template,(left,right) in zip(_open_tip_templates(alternate),ranges):
            scores=cv2.matchTemplate(gray[top:bot,left:right],template,cv2.TM_CCOEFF_NORMED)
            _,score,_,(x,y)=cv2.minMaxLoc(scores)
            scores[max(0,y-6):y+7,max(0,x-7):x+8]=-1.
            minimum=.74 if alternate=='high_tilt' else (.72 if alternate is True else .66)
            if score<minimum or score-cv2.minMaxLoc(scores)[1]<.065:
                break
            pair.append((left+x+9,top+y+9))
        if len(pair)==2:
            (lx,ly),(rx,ry)=pair
            limit=(191 if mid_near else 175)+max(0.,jaw_tick-481)*.88
            if ((96 if probe else 113)<=rx-lx<=limit and abs(ly-ry)<=7. and
                    abs((lx+rx)*.5-cx)<=14.):
                matches=pair
                break
    return matches


def warehouse_paired_fasteners(frame, box, tilt, tick, probe=False,*,min_bottom=205):
    """Resolve comparable matches by testing both ends as one physical pair."""
    if (not (436 if probe else 465)<=tick<=WAREHOUSE_MAX_OPEN_TICK or not 611<=tilt<=646 or
            box['clipped'] or not 315<=box['cx']<=347 or not min_bottom<=box['bottom']<=352):
        return None
    mono=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    mid=int(round(box['cx']))
    # Reflections on upper linkage screws often match a tip template. Real
    # tips near a cube side are in its body band, on opposite sides.
    top=max(28,int(box['y']+.31*box['height']))
    bottom=min(355,int(box['bottom']-.055*box['height']))
    if bottom-top<20:
        return None
    windows=((mid-124,mid-(31 if probe else 41)),(mid+(30 if probe else 40),mid+124))
    sides=([],[])
    for style in (False,True,'near','near_low','high_tilt'):
        for peaks,template,(x0,x1) in zip(sides,_open_tip_templates(style),windows):
            scores=cv2.matchTemplate(mono[top:bottom,x0:x1],template,cv2.TM_CCOEFF_NORMED)
            for _ in range(5):
                _,score,_,(x,y)=cv2.minMaxLoc(scores)
                if score<.675:
                    break
                point=(x0+x+9,top+y+9)
                if not any(max(abs(u-v) for u,v in zip(point,old[1]))<=3. for old in peaks):
                    peaks.append((float(score),point))
                else:
                    i=next(i for i,(_,old) in enumerate(peaks) if max(abs(u-v) for u,v in zip(point,old))<=3.)
                    if score>peaks[i][0]:
                        peaks[i]=(float(score),point)
                scores[max(0,y-6):y+7,max(0,x-6):x+7]=-1.
    candidates=[]
    for ls,left in sides[0]:
        for rs,right in sides[1]:
            dx,dy=right[0]-left[0],abs(right[1]-left[1])
            off=abs((right[0]+left[0])*.5-mid)
            if ((99 if probe else 114)<=dx<=187+max(0.,tick-481)*.86 and dy<=5 and off<=12 and max(ls,rs)>=.79):
                candidates.append((.55*min(ls,rs)+.45*max(ls,rs)-.013*dy-.003*off,left,right))
    candidates.sort(reverse=True)
    if not candidates:
        return None
    score,left,right=candidates[0]
    if any(score-s<.045 and any(max(abs(u-v) for u,v in zip(p,q))>6.
                                 for p,q in ((a,left),(b,right))) for s,a,b in candidates[1:]):
        return None
    return [left,right]


def warehouse_jaw_points(matches,camera,tilt,jaw_tick):
    """Recover both metric fasteners using their measured aperture, not floor height."""
    if matches is None or np.asarray(matches).shape!=(2,2) or not 436<=jaw_tick<=WAREHOUSE_MAX_OPEN_TICK:
        return None
    k=np.asarray(camera['intrinsics'],float)
    d=np.asarray(camera['distortion'],float)
    uv=cv2.undistortPoints(np.asarray(matches,float).reshape(-1,1,2),k,d).reshape(-1,2)
    rays=np.c_[uv,np.ones(2)]@warehouse_basis(tilt)
    # 47 mm between screws at tick 474, with measured empty openings
    # at 436 and 475. The wide approach uses a short extrapolation;
    # final contact is always remeasured in the original aperture band.
    spacing=47.+(jaw_tick-474)*WAREHOUSE_JAW_MM_PER_TICK
    system=np.column_stack((-rays[0],rays[1]))
    scale=np.linalg.lstsq(system,[spacing,0.,0.],rcond=-1.)[0]
    if np.min(scale)<=0. or np.linalg.norm(system@scale-[spacing,0.,0.])>3.:
        return None
    return rays*scale[:,None],spacing-8.


def warehouse_open_midface(a,b,camera,tilt,jaw_tick,yaw,wide_yaw=False,probe=False,
                           mid_near=False):
    """Legacy floor-relative measurement, also used for deliberate squaring."""
    if not (611<=tilt<=627 and (wide_yaw or (yaw is not None and abs(yaw)<=15.))):
        return None
    matches=warehouse_jaw_pixels(a,b,tilt,jaw_tick,probe,mid_near)
    geometry=warehouse_jaw_points(matches,camera,tilt,jaw_tick)
    if geometry is None:
        return None
    ends,inner_gap=geometry
    jaw=np.mean(ends,axis=0)
    front=warehouse_floor_front(a,b,camera,tilt,yaw,wide_yaw=wide_yaw)
    if front is None:
        return None
    fy,bearing=front
    # The floor measurement is from the front face, not the cube centre.
    centre=fy+np.array([15.*math.sin(bearing),-15.*math.cos(bearing)])
    return dict(forward_mm=float(jaw[1]-centre[1]),
                lateral_mm=float(centre[0]-jaw[0]),tip_height_mm=float(86.81-jaw[2]),
                floor_yaw_deg=math.degrees(bearing),inner_gap_mm=inner_gap,
                jaw_depths_mm=ends[:,1].tolist(),
                jaw_heights_mm=(86.81-ends[:,2]).tolist(),
                fasteners_px=matches,cx=float(b['cx']),bottom=float(b['bottom']))


def near_cube_silhouette(a,b,camera,tilt,ground):
    """Fit a 30 mm floor cube from the upper outline, holding out its bottom."""
    left,top=b['x'],b['y']
    crop=a[top:b['bottom'],left:left+b['width']]
    h,s,v=cv2.split(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV))
    mask=(((h<11)|(h>=171))&(s>=105)&(v>=57)).astype(np.uint8)
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        raise ValueError('Near cube silhouette is missing')
    outline=max(contours,key=cv2.contourArea)
    if cv2.contourArea(outline)<.53*b['height']*b['width']:
        raise ValueError('Near cube silhouette is not isolated')
    hull=cv2.convexHull(outline).reshape(-1,2)+[left,top]
    angle=np.arange(24)*math.pi/12.
    dirs=np.c_[np.cos(angle),np.sin(angle)]
    measured=np.max(hull @ dirs.T,axis=0)
    use=(dirs[:,1]<.31)
    K=np.asarray(camera['intrinsics'],float);D=np.asarray(camera['distortion'],float)
    basis=warehouse_basis(tilt)
    rr=np.array([[-15.,-15.],[15.,-15.],[15.,15.],[-15.,15.]])
    rz=np.zeros(3)
    def sample(params):
        xy=params[:,:2]; yaws=np.deg2rad(params[:,2])
        n=len(params)
        cs=np.cos(yaws)[:,None];ss=np.sin(yaws)[:,None]
        points=np.empty((n,8,3))
        points[:,:4,0]=xy[:,0,None]+rr[:,0]*cs-rr[:,1]*ss
        points[:,:4,1]=xy[:,1,None]+rr[:,0]*ss+rr[:,1]*cs
        points[:,4:,:2]=points[:,:4,:2]
        points[:,:4,2]=86.81+params[:,3,None]
        points[:,4:,2]=points[:,:4,2]-30.
        rays=(points @ basis.T).reshape(-1,3)
        uv=cv2.projectPoints(rays,rz,rz,K,D)[0].reshape(n,8,2)
        prediction=np.max(uv @ dirs.T,axis=1)
        dif=prediction-measured
        fit=np.sqrt(np.mean(dif[:,use]**2,axis=1))
        return fit, dif[:,6], points
    def grid(a,b,c,d):
        return np.stack(np.meshgrid(a,b,c,d),axis=-1).reshape(-1,4)
    init=np.array([ground[0],ground[1]-16.,0.,0.])
    broad=grid(np.arange(-6,7,2),np.arange(-6,7,2),np.arange(-36,37,4),[-3.,0.,3.])+init
    score,_,_=sample(broad)
    center=broad[int(np.argmin(score))]
    narrow=grid(np.arange(-1.5,1.6,.75),np.arange(-1.5,1.6,.75),
                np.arange(-3.,3.1,1.5),[-1.5,0.,1.5])+center
    score,bottom,xyz=sample(narrow)
    plausible=np.flatnonzero(score<=float(np.min(score))+.45)
    idx=int(plausible[np.argmin(np.abs(bottom[plausible]))])
    camera_height=86.81+narrow[idx,3]
    depth_error=abs(float(np.max(xyz[idx,:4,1])-ground[1]*camera_height/86.81))
    check=warehouse_planar_points([[b['cx'],b['bottom']-.5+bottom[idx]]],camera,tilt)[0]
    apparent_error=abs(float(check[1]-ground[1]))
    yaw=float(narrow[idx,2])
    if score[idx]>4.4 or apparent_error>4.2 or depth_error>5. or abs(yaw)>15.:
        raise ValueError('Cube outline RMS {:.1f}px, bottom residual {:.1f}px, depth residual {:.1f}mm, yaw {:.1f}deg'.format(
            score[idx],bottom[idx],depth_error,yaw))
    return yaw,max(depth_error,apparent_error)


def near_cube_floor(a,b,camera,tilt):
    """Check complete lower silhouette against the metric 30 mm top face."""
    if b['clipped'] or b['bottom']>352 or abs(b['cx']-331.)>16.:
        raise ValueError('Near cube is not fully framed')
    ground=warehouse_planar_points([[b['cx'],b['bottom']-.5]],camera,tilt)[0]
    yaw,depth_error=near_cube_silhouette(a,b,camera,tilt,ground)
    return float(ground[1]),yaw,depth_error


class Pad:
    def __init__(self,camera,corners):
        self.K=np.asarray(camera['intrinsics'],float)
        self.D=np.asarray(camera['distortion'],float)
        floor=calibrate_pad(30.,30.,self.K,self.D,corners)
        self.R=np.asarray(floor['pad_to_camera_rotation'])
        self.C=np.asarray(floor['camera_in_pad_mm'])
        self.camera=camera

    def ray(self,p):
        u=cv2.undistortPoints(np.asarray(p,float).reshape(1,1,2),self.K,self.D).ravel()
        return self.R.T @ np.r_[u,1.]

    def point(self,p,height=0.):
        ray=self.ray(p)
        if abs(ray[2])<.10:
            raise ValueError('Pad ray is too shallow')
        return (self.C+ray*(-height-self.C[2])/ray[2])[:2]

    def yaw(self,a,b):
        top=top_face(a,b)
        if top is None:
            from placement_wall_check import _front_top
            h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
            mask=(((h<11)|(h>=171))&(s>=103)&(v>=56))
            try:
                top=_front_top(a,mask,b)
            except ValueError:
                top=None
        if top is not None:
            yaw=top_yaw(top,self.camera,self.R)
            if yaw is not None:
                return yaw
        return self.face_yaw(a,b)

    def upright_edge_yaw(self,a,b):
        """Use a rectified lower edge only if vertical side evidence agrees."""
        try:
            f=self.front(a,b)
        except ValueError:
            return None
        w=.5*f['width']
        points=[self.point((f['x']+k*w,f['bottom']+k*w*f['slope']),f['height'])
                for k in (-1.,1.)]
        d=points[1]-points[0]
        yaw=math.degrees(math.atan2(d[1],d[0]))
        if abs(yaw)>4. or not 27.<=np.linalg.norm(d)<=33.:
            return None
        h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
        mask=(((h<11)|(h>=171))&(s>=99)&(v>=55))
        matches=np.zeros(2,dtype=int)
        for ht in (5.,9.,14.,18.):
            for i,p in enumerate(points):
                world=np.r_[p,-f['height']-ht]
                ray=self.R@(world-self.C)
                if ray[2]<=10:
                    continue
                uv=cv2.projectPoints(ray.reshape(1,3),np.zeros(3),np.zeros(3),self.K,self.D)[0][0,0]
                x,y=np.rint(uv).astype(int)
                if not (8<=x<=631 and 4<=y<=355):
                    continue
                left,right=mask[y-2:y+3,x-7:x-2].mean(),mask[y-2:y+3,x+2:x+7].mean()
                inside,outside=(right,left) if i==0 else (left,right)
                if inside>=.64 and outside<=.40:
                    matches[i]+=1
        if np.max(matches)<3 or np.sum(matches)<4:
            return None
        return yaw

    def face_yaw(self,a,b):
        fit=self.front_face_pose(a,b)
        return None if fit is None else fit['yaw_deg']

    def front_face_pose(self,a,b):
        '''Check the visible front square when a finger occludes a top corner.'''
        try:
            edge=self.front(a,b)
        except ValueError:
            return None
        x=float(edge['x']);w=float(edge['width']);y,t=b['y'],b['height']
        xx=np.rint(np.linspace(x-.32*w,x+.32*w,19)).astype(int)
        xx=xx[(xx>4)&(xx<635)]
        if len(xx)<15:
            return None
        lab=cv2.cvtColor(a,cv2.COLOR_BGR2LAB).astype(np.float32)
        upper=np.r_[edge['xy'],-edge['height']-30.]
        proj=self.R@(upper-self.C)
        if proj[2]<10.:
            return None
        expected=cv2.projectPoints(proj.reshape(1,3),np.zeros(3),np.zeros(3),self.K,self.D)[0][0,0,1]
        lo=max(y+int(.15*t),round(expected)-13)
        hi=min(y+int(.66*t),round(expected)+14)
        if hi-lo<6:
            return None
        centers,slopes=np.meshgrid(np.arange(lo,hi),np.arange(-.14,.151,.02))
        rows=np.rint(centers.ravel()[:,None]+slopes.ravel()[:,None]*(xx-x)).astype(int)
        if rows.min()<6 or rows.max()>353:
            return None
        dif=(sum(lab[rows+j,xx] for j in (-6,-5,-4,-3))-
             sum(lab[rows+j,xx] for j in (3,4,5,6)))/4.
        mid=np.median(dif,axis=1)
        power=np.linalg.norm(mid,axis=1)
        support=np.percentile(np.sum(dif*mid[:,None,:],axis=2)/(power[:,None]+.001),22,axis=1)
        idx=int(np.argmax(power+.65*support-.22*abs(centers.ravel()-expected)))
        if power[idx]<9. or support[idx]<4.:
            return None
        yt=float(centers.ravel()[idx]);st=float(slopes.ravel()[idx])
        hsv=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)
        h,s,v=cv2.split(hsv)
        red=((h<11)|(h>=171))&(s>=97)&(v>=54)
        xs=np.arange(max(0,round(x-.70*w)),min(640,round(x+.70*w)))
        py=np.rint(yt+st*(xs-x)+9).astype(int)
        spans=xs[np.mean(red[py+np.arange(-2,3)[:,None],xs],axis=0)>=.8]
        runs=[j for j in np.split(spans,np.flatnonzero(np.diff(spans)>4)+1)
              if len(j)>=.77*w and j[0]<x<j[-1]]
        if len(runs)!=1 or not (.84*w<=runs[0][-1]-runs[0][0]<=1.28*w):
            return None
        l,r=float(runs[0][0]),float(runs[0][-1])
        b0,b1=x-w/2.,x+w/2.
        a2=np.array([[l,yt+st*(l-x)],[r,yt+st*(r-x)],
                     [b1,edge['bottom']+edge['slope']*w/2.],
                     [b0,edge['bottom']-edge['slope']*w/2.]],float)
        a3=np.array([[-15,0,-30],[15,0,-30],[15,0,0],[-15,0,0]],float)
        try:
            ok,rs,ts,_=cv2.solvePnPGeneric(a3,a2,self.K,self.D,flags=cv2.SOLVEPNP_IPPE)
        except (cv2.error,ValueError):
            ok,r,t=cv2.solvePnP(a3,a2,self.K,self.D,flags=cv2.SOLVEPNP_ITERATIVE)
            rs,ts=[r],[t]
        plausible=[]
        if ok:
            for r,t in zip(rs,ts):
                check=cv2.projectPoints(a3,r,t,self.K,self.D)[0].reshape(-1,2)
                err=float(np.sqrt(np.mean(np.sum((a2-check)**2,axis=1))))
                R=self.R.T @ cv2.Rodrigues(r)[0]
                yaw=float(np.degrees(np.arctan2(R[1,0],R[0,0])))
                if err<=2.8 and R[2,2]>=.956 and abs(yaw)<=35.:
                    origin=self.R.T @ t.ravel()+self.C
                    closest=origin[1]-15.*abs(R[1,0])-30.*max(R[1,1],0.)-30.*max(R[1,2],0.)
                    tilt=math.degrees(math.acos(float(np.clip(R[2,2],-1.,1.))))
                    plausible.append((err,yaw,tilt,float(closest)))
        if not plausible or np.ptp([v[1] for v in plausible])>8.:
            return None
        return dict(yaw_deg=min(plausible)[1],tilt_deg=max(v[2] for v in plausible),
                    rear_clearance_mm=min(v[3] for v in plausible))

    def front(self,a,b,bottom_min=203):
        h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
        m=((h<11)|(h>=171))&(s>=99)&(v>=55)
        x,y,w,t=[int(b[k]) for k in ('x','y','width','height')]
        bottom=y+t
        if not bottom_min<=bottom<=349 or not 63<=w<=155:
            raise ValueError('Front edge is outside the placement view')
        lo,hi=max(0,x),min(640,x+w)
        area=m[bottom-32:bottom-14,lo:hi]
        ids=np.flatnonzero(area.mean(axis=0)>.75)+lo
        if len(ids)<62 or ids[-1]-ids[0]>138 or np.max(np.diff(ids))>4:
            raise ValueError('Lower face width is not isolated')
        xs=np.arange(int(np.percentile(ids,22)),int(np.percentile(ids,78))+1)
        yw=[]
        for i in xs:
            ys=np.flatnonzero(m[bottom-16:bottom+2,i])
            if len(ys):
                yw.append((i,float(ys[-1]+bottom-16)))
        if len(yw)<.9*len(xs):
            raise ValueError('The bottom edge is incomplete')
        xx,yy=np.array(yw).T
        slope,k=np.polyfit(xx,yy,1)
        if abs(slope)>.15 or np.median(abs(yy-(k+slope*xx)))>1.8:
            raise ValueError('The front edge is not level')
        x0,x1=ids[0]-.4,ids[-1]+.4
        pp=[(x0,k+slope*x0),(x1,k+slope*x1)]
        ra,rb=[self.ray(q) for q in pp]
        fit=np.column_stack((-ra,rb))
        sol=np.linalg.lstsq(fit,[30.,0.,0.],rcond=-1.)[0]
        if min(sol)<=0 or np.linalg.norm(fit@sol-[30.,0.,0.])>3.8:
            raise ValueError('The edge does not match the 30 mm cube')
        px=(x0+x1)/2.
        row=k+slope*px
        center=self.C+(ra*sol[0]+rb*sol[1])*.5
        return dict(x=px,bottom=row,height=float(-center[2]),xy=center[:2].tolist(),
                    floor=self.point((px,row)).tolist(),slope=float(slope),width=float(x1-x0))
