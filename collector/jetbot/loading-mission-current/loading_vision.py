"""Read-only perception for the surveyed red-cube station."""
import math
from collections import namedtuple
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import jaw_contour

from carry_return import WAREHOUSE_RAYS
from cube_top import visible_top
from cube_instances import HUE_RANGES, _red_box, _red_mask, cube_body_span, warehouse_instances
from stacking_alignment import _recognize, detect_guides, detect_stacking_marks
from stack_zone3_pad_geometry import calibrate_pad
from warehouse_edge import WAREHOUSE_MAX_Y_PX, _corners, detect_warehouse_edge


def _stripe(a,b,inward,gray,sat,*,floor_sat=None):
    """Score only the tape and its inner floor. The outside is not part of the bay."""
    h,w=gray.shape
    delta=b-a
    length=np.linalg.norm(delta)
    if length<1.:
        return 0.
    normal=np.array([-delta[1],delta[0]])/length
    if normal@inward<0:
        normal=-normal
    p=a+delta*np.linspace(.10,.88,13)[:,None]
    samples=p[:,None,:]+np.array([max(3.,.014*h),-max(2.,.008*h)])[None,:,None]*normal
    x,y=np.rint(samples).astype(int).transpose(2,0,1)
    valid=((x>=0)&(x<w)&(y>=0)&(y<h)).all(axis=1)
    x,y=x.clip(0,w-1),y.clip(0,h-1)
    floor,tape=gray[y,x].astype(float).T
    floor_sat=sat if floor_sat is None else floor_sat
    neutral=(floor_sat[y[:,0],x[:,0]]<85)&(sat[y[:,1],x[:,1]]<85)
    return float(np.mean(valid & neutral & (tape<150)
                         & (floor>=102) & (floor-tape>=24)))

# The observation window includes the left margin used to recenter the base.
# Six-point cube fit, including the final and near-range rechecks.
WAREHOUSE_CUBE_REPROJECTION_MAX_PX = 5.0
# Absolute cube yaw for normal warehouse picks. Frame-to-frame deltas are separate.
WAREHOUSE_CUBE_YAW_MAX_DEG = 20.0
WAREHOUSE_PICK_CENTER_PX=331.
WAREHOUSE_PICK_TOLERANCE_PX=25.
WAREHOUSE_CUBE_MIN_X_PX=300.
WAREHOUSE_CUBE_MAX_X_PX=WAREHOUSE_PICK_CENTER_PX+WAREHOUSE_PICK_TOLERANCE_PX


def warehouse_cube_in_view(cx):
    return WAREHOUSE_CUBE_MIN_X_PX<=cx<=WAREHOUSE_CUBE_MAX_X_PX


def warehouse_pick_centered(cx):
    return warehouse_cube_in_view(cx) and abs(cx-WAREHOUSE_PICK_CENTER_PX)<=WAREHOUSE_PICK_TOLERANCE_PX


WAREHOUSE_WIDE_OPEN_TICK=498
WAREHOUSE_MAX_OPEN_TICK=503
# Empty-arm preparation only. Do not use this as proof of pick clearance.
WAREHOUSE_PREP_OPEN_MIN_TICK=460
WAREHOUSE_JAW_MM_PER_TICK=7./39.
WAREHOUSE_JAW_SPAN_RESIDUAL_MM=6.
WAREHOUSE_JAW_CENTER_LIMIT_PX=30.
WAREHOUSE_LEFT_TIP_MIN_SCORE=0.30
WAREHOUSE_TIP_MIN_LEAD=0.010
WAREHOUSE_PROBE_NARROWING_TICKS=(4,29)
NEAR_CUBE_DEPTH_ERROR_MAX_MM=10.
NEAR_CUBE_OUTLINE_RMS_MAX_PX=230.


def red_boxes(a):
    mask = _red_mask(a)
    result = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        x,y,w,t = cv2.boundingRect(c)
        if w < 39 or t < 44 or cv2.contourArea(c) < 1550:
            continue
        if x>2 and x+w<mask.shape[1]-2:
            # The rectangle can contain unrelated speckles beside the contour.
            # Count only the connected component used by the instance detector.
            _,labels=cv2.connectedComponents(mask[y:y+t,x:x+w])
            u,v=c[0,0]
            left,right=cube_body_span(labels==labels[v-y,u-x])
            x,w=x+left,right-left
        result.append(_red_box(x,y,w,t,mask.shape))
    return result


# Preserve the existing (anchors, sides, complete) interface, including in
# cached scans, while distinguishing the raised white panel from flat tape.
WarehousePanel = namedtuple('WarehousePanel', 'anchors sides complete')


def warehouse_center_x(geometry):
    points=geometry[0]
    if not isinstance(geometry,WarehousePanel):
        return float(np.mean(points[:,0]))
    # Aim between the side edges on the visible floor, below both corners.
    # Never use the centroid of the cropped white patch.
    y=max(points[:,1])+30.
    return float(np.mean(points[:,0]+(y-points[:,1])*geometry.sides[:,0]))


def warehouse_alignment_coordinates(geometry):
    """Compare both side lines at common rows even if a cube hides their upper ends."""
    if not isinstance(geometry,WarehousePanel):
        return geometry[0].ravel()
    rows=np.array([[200.],[235.]])
    x=geometry.anchors[:,0]+(rows-geometry.anchors[:,1])*geometry.sides[:,0]
    return x.ravel()


def _panel_support(gray,sat,geometry):
    """Measure the dark-to-light step into the panel, regardless of the background."""
    p,side,_=geometry
    def edge(start,delta,inward):
        n=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)
        if n@inward<0:
            n=-n
        samples=start+np.linspace(.04,.96,41)[:,None]*delta
        pixels=np.rint(samples[:,None,:]+np.array([-5.,-3.,-2.,4.,7.])[None,:,None]*n).astype(int)
        x,y=pixels[:,:,0],pixels[:,:,1]
        keep=((x>=0)&(x<gray.shape[1])&(y>=0)&(y<gray.shape[0])).all(axis=1)
        if keep.sum()<14:
            return 0.
        levels=gray[y[keep],x[keep]].astype(float)
        neutral=sat[y[keep],x[keep]]<95
        outer=np.where(neutral[:,:3],levels[:,:3],255.).min(axis=1)
        inner=levels[:,3:].mean(axis=1)
        return float(np.mean((outer<125)&(inner>=105)&(inner-outer>=32)&neutral[:,3:].all(axis=1)))
    def visible_edge(start,ray,inward):
        score=edge(start,90.*ray,inward)
        if score<.58:
            # Cargo can cover the junction. Check the lower part of this
            # same line, with the same contrast and minimum sample count.
            score=max(score,edge(start+35.*ray,90.*ray,inward))
        return score
    return (visible_edge(p[0],side[0],[1,0]),visible_edge(p[1],side[1],[-1,0]))


def _warehouse_panel(gray,sat,camera,tilt):
    # A cube or shadow can split or entirely hide the back edge. Find the
    # two side segments independently on the same connected floor.
    if gray.shape!=(360,640):
        return None
    # Use the bright floor as an exposure reference, not the dark surroundings.
    limit=np.clip(.60*np.percentile(gray[100::4,::4],85),85.,140.)
    mask=((gray>=limit)&(sat<95)).astype(np.uint8)
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]:
        if cv2.contourArea(contour)<24000:
            continue
        hull=cv2.convexHull(contour,clockwise=False)
        poly=cv2.approxPolyDP(hull,5.,True).reshape(-1,2).astype(float)
        if len(poly)<4:
            continue
        left_edges,right_edges=[],[]
        for i,top in enumerate(poly):
            if not (8<=top[0]<=631 and 75<=top[1]<=WAREHOUSE_MAX_Y_PX):
                continue
            for step,edges in ((-1,left_edges),(1,right_edges)):
                delta=poly[(i+step)%len(poly)]-top
                if delta[1]>=34 and .12<step*delta[0]/delta[1]<1.9:
                    edges.append((top,delta/delta[1]))
        for left,ls in left_edges:
            for right,rs in right_edges:
                dx,dy=right-left
                if not (210<=dx<=490 and abs(dy)<.24*dx):
                    continue
                geom=WarehousePanel(np.array([left,right]),np.array([ls,rs]),True)
                if camera is not None and not floor_outline_consistent(geom,camera,tilt):
                    continue
                if min(_panel_support(gray,sat,geom))>=.58:
                    return geom
    return None


def warehouse(a, reference=None, *, camera=None, tilt=621, diagnostics=None):
    """Use both corners where visible and verify an exposed junction when clipped."""
    gray = cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    h,s,v = cv2.split(cv2.cvtColor(a, cv2.COLOR_BGR2HSV))
    panel=_warehouse_panel(gray,s,camera,tilt)
    if panel is not None:
        if diagnostics is not None:
            diagnostics['method']='white_panel_inner_edges'
        return panel
    edge = detect_warehouse_edge(a, reference=reference)
    visible_right=warehouse_right_corner(a)
    if edge and (visible_right is None or abs(edge['anchors'][1][0]*640-visible_right['cx'])<=20.):
        axy = np.asarray(edge['anchors'], float)*[640,360]
        s = np.asarray(edge['sides'], float)*[640,360]
        if np.min(s[:,1])<=.1:
            return None
        if diagnostics is not None:
            diagnostics['method']='tape_corners'
        return axy,s,True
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
    if measured is None and camera is not None:
        clipped=warehouse_clipped_rectangle(a,reference,camera,tilt,visible_right,gray,s)
        if clipped is not None:
            geom,evidence=clipped
            if diagnostics is not None:
                diagnostics.update(method='clipped_tape_rectangle',**evidence)
            return geom
    if measured is None and camera is not None:
        bridged=warehouse_occluded_tape(h,s,v,gray,camera,tilt,visible_right)
        if bridged is not None:
            geom,evidence=bridged
            if diagnostics is not None:
                diagnostics.update(method='tape_occlusion_bridge',**evidence)
            return geom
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
        if w<134 or t<115 or cv2.contourArea(c)<2850 or y+79>WAREHOUSE_MAX_Y_PX:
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


def warehouse_occluded_tape(hue,sat,value,gray,camera,tilt,right_corner):
    """Bridge a tape interruption only with two observed ends and a cube in the gap."""
    colors=np.zeros_like(sat,dtype=bool)
    for color in ('red','green','blue'):
        for lo,hi in HUE_RANGES[color]:
            colors|=(hue>=lo)&(hue<=hi)
    mask=np.uint8(colors & (sat>=91) & (value>=50))
    mask[:102]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    obscured=np.zeros_like(mask)
    for i in range(1,count):
        x,y,w,h,area=stats[i]
        if 32<=w<=230 and 39<=h<=214 and .55<=w/h<=1.55 and area>=.45*w*h:
            obscured[labels==i]=1
    if not np.any(obscured):
        return None
    obscured=cv2.dilate(obscured,np.ones((7,7),np.uint8))

    tops=[]
    sides=[[],[]]
    clipped=[[],[]]
    width=gray.shape[1]

    def inside_crop_edge(a,b,direction):
        # At the image edge the tape's OUTSIDE paper can be off screen.
        # Still require a measured dark stripe and light interior for the
        # opposite leg of an independently observed occlusion bridge.
        unit=(b-a)/np.linalg.norm(b-a)
        normal=np.array([unit[1],-unit[0]])*direction
        pts=a+(b-a)*np.linspace(.10,.88,13)[:,None]
        outer_x=pts[:,0]-36.*normal[0]
        if np.count_nonzero((outer_x<0)|(outer_x>=width))<6:
            return 0.
        xy=np.rint(pts[:,None,:]+np.array([-3.,5.])[None,:,None]*normal).astype(int)
        x,y=xy[:,:,0],xy[:,:,1]
        valid=((x>=0)&(x<width)&(y>=0)&(y<gray.shape[0])).all(axis=1)
        x,y=x.clip(0,width-1),y.clip(0,gray.shape[0]-1)
        tape,floor=gray[y,x].astype(float).T
        return float(np.mean(valid & (sat[y,x]<85).all(axis=1) &
                             (tape<125) & (floor>=102) & (floor-tape>=24)))
    for threshold in (105,122,140):
        neutral=np.uint8((sat[99:359]<95)&(gray[99:359]<threshold))*255
        lines=cv2.HoughLinesP(cv2.Canny(neutral,22,55),1,np.pi/180,17,minLineLength=22,maxLineGap=9)
        if lines is None:
            continue
        for x,y,u,v in lines.reshape(-1,4):
            a,b=np.array([x,y+99.]),np.array([u,v+99.])
            dx,dy=b-a
            if abs(dx)>=93 and abs(dy)<=.23*abs(dx) and max(a[1],b[1])<=WAREHOUSE_MAX_Y_PX:
                score=_stripe(a,b,[0.,1.],gray,sat)
                if score>=.76:
                    slope=dy/dx
                    tops.append((slope,a[1]-slope*a[0],min(x,u),max(x,u),score))
            if abs(dy)>=22 and abs(dx)<=1.55*abs(dy) and max(a[1],b[1])>=155.:
                a,b=(a,b) if dy>0 else (b,a)
                for side in (0,1):
                    score=_stripe(a,b,[1.-2.*side,0.],gray,sat)
                    if score>=.69:
                        sides[side].append((a,b,dx/dy,score))
                    elif (a[0]<57. if side==0 else a[0]>width-57.) and abs(dy)>=29.:
                        score=inside_crop_edge(a,b,1.-2.*side)
                        if score>=.77:
                            clipped[side].append((a,b,dx/dy,.75*score))

    options=[]
    for side in (0,1):
        for a,b,s,upper in sides[side]:
            if max(a[1],b[1])>WAREHOUSE_MAX_Y_PX:
                continue
            for c,d,t,lower in sides[side]:
                gap=c[1]-b[1]
                if not (19.<=gap<=158. and abs(s-t)<=.15 and
                        abs(b[0]+s*gap-c[0])<=9. and abs(c[0]-t*gap-b[0])<=9.):
                    continue
                slope=(d[0]-a[0])/(d[1]-a[1])
                offset=a[0]-slope*a[1]
                if max(abs(slope*b[1]+offset-b[0]),abs(slope*c[1]+offset-c[0]))>4.5:
                    continue
                y=np.linspace(b[1]+3.,c[1]-3.,19)
                x=np.rint(offset+slope*y).astype(int)
                if min(x)<0 or max(x)>=gray.shape[1]:
                    continue
                covered=float(np.mean(obscured[np.rint(y).astype(int),x]))
                if covered<.63:
                    continue
                for p,q,opposite,opposite_score in sides[1-side]+clipped[1-side]:
                    if p[1]>WAREHOUSE_MAX_Y_PX:
                        continue
                    for sy,oy,l,r,top_score in tops:
                        sl,sr=(slope,opposite) if side==0 else (opposite,slope)
                        if sr-sl<.30 or abs(1-sl*sy)<.25 or abs(1-sr*sy)<.25:
                            continue
                        other=p[0]-opposite*p[1]
                        ol,orr=(offset,other) if side==0 else (other,offset)
                        xl,xr=(ol+sl*oy)/(1-sl*sy),(orr+sr*oy)/(1-sr*sy)
                        yl,yr=sy*xl+oy,sy*xr+oy
                        yc,yo=(yl,yr) if side==0 else (yr,yl)
                        if (not (5.<=xl<xr<=634. and 145.<=xr-xl<=454. and
                                 104.<=yl<=WAREHOUSE_MAX_Y_PX and 101.<=yr<=WAREHOUSE_MAX_Y_PX and
                                 -13.<=a[1]-yc<=36. and -13.<=p[1]-yo<=30. and
                                 min(r,xr)-max(l,xl)>=.83*(r-l)) or
                                right_corner is not None and abs(xr-right_corner['cx'])>14.):
                            continue
                        anchors=np.array([[xl,yl],[xr,yr]])
                        geom=(anchors,np.array([[sl,1.],[sr,1.]]),True)
                        weight=top_score*min(.85,(r-l)/(xr-xl))*140.+20.*(upper+lower+opposite_score)
                        weight+=.15*min(q[1]-p[1],70.)+8.*covered
                        options.append((weight,geom,side,gap,covered))
    good=[]
    for weight,geom,side,gap,covered in sorted(options,key=lambda row:row[0],reverse=True):
        if good and weight<good[0][0]-9.:
            break
        if not floor_outline_consistent(geom,camera,tilt):
            continue
        xy=warehouse_planar_points(geom[0],camera,tilt)
        if not 95.<=np.linalg.norm(xy[1]-xy[0])<=195.:
            continue
        if good and (np.max(np.abs(geom[0]-good[0][1][0]))>11. or
                     np.max(np.abs(geom[1]-good[0][1][1]))>.19):
            return None
        good.append((weight,geom,side,gap,covered))
    if not good:
        return None
    _,geom,side,gap,covered=good[0]
    return geom,dict(occluded_side=('left','right')[side],bridged_gap_px=round(float(gap),1),
                     occluder_coverage=round(covered,2))


def warehouse_side_support(frame,geometry):
    """Score only the left and right borders. Cargo may hide the entire rear."""
    if geometry is None or not geometry[2]:
        return (0.,0.)
    p,side,_=geometry
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    sat=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[:,:,1]
    if isinstance(geometry,WarehousePanel):
        return _panel_support(gray,sat,geometry)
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
    sides=[]
    for start,ray,inward in zip(p,direction,([1.,0.],[-1.,0.])):
        score=stripe(start,start+75.*ray,inward)
        if score<.54:
            # A colored cube can cover the near corner while the rest of
            # the SAME tape edge remains visible on either side of it.
            uv=np.rint(start+np.arange(8.,76.,4.)[:,None]*ray).astype(int)
            uv=uv[(uv[:,0]>=0)&(uv[:,0]<640)&(uv[:,1]>=0)&(uv[:,1]<360)]
            if len(uv)>=8 and np.mean(sat[uv[:,1],uv[:,0]]>105)>=.25:
                middle=stripe(start+65.*ray,start+125.*ray,inward)
                lower=stripe(start+125.*ray,start+185.*ray,inward)
                score=max(score,min(middle,lower))
        if score<.58 and 5.<=start[0]<=634. and p[1,0]-p[0,0]>=125.:
            top=(p[1]-p[0])*(90.*inward[0]/(p[1,0]-p[0,0]))
            support=_reflected_tape_support(start,top,75.*ray,inward,gray,sat,
                                            _reflected_tape_mask(frame,gray,sat))
            if support>=.80:
                score=support
        sides.append(score)
    return sides[0],sides[1]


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
    return geom if min(warehouse_side_support(frame,geom))>=.53 else None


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
    if not complete or min(warehouse_side_support(wide,geometry))<.42:
        return None
    side=np.asarray(sides,float)/np.asarray(sides,float)[:,1:]
    gray=cv2.cvtColor(wide,cv2.COLOR_BGR2GRAY)
    base=cv2.cvtColor(native,cv2.COLOR_BGR2GRAY)
    mask=np.zeros_like(gray)
    coords=np.rint(np.vstack((anchors,anchors+170.*side))).astype(int)
    for i,j in ((0,2),(1,3)):
        cv2.line(mask,tuple(coords[i]),tuple(coords[j]),255,41)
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
        left,right=warehouse_side_support(native,new)
        if max(left,right)<.53:
            continue
        if threshold>2.:
            if max(left,right)<.69 or min(left,right)<.42 or np.count_nonzero(good)<11:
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


def warehouse_reference_width(reference,camera):
    if (not isinstance(reference,dict) or reference.get('version')!=2
            or reference.get('kind')!='far_edge'):
        return None
    try:
        taught=np.asarray(reference['anchors'],float)*[640.,360.]
        if taught.shape!=(2,2) or not np.isfinite(taught).all():
            return None
        taught_tilt=int(round(512+float(reference['angles']['5'])*850./180.))
        taught_xy=warehouse_planar_points(taught,camera,taught_tilt)
        width=float(np.linalg.norm(taught_xy[1]-taught_xy[0]))
    except (ValueError,KeyError,TypeError,cv2.error):
        return None
    return width if 95.<=width<=195. else None


def warehouse_clipped_rectangle(frame,reference,camera,tilt,right,gray,sat):
    """Use two measured stripes and the taught width when the far corner is clipped."""
    if not 611<=tilt<=646:
        return None
    width=warehouse_reference_width(reference,camera)
    if width is None:
        return None
    corners=[(1,right)] if right is not None and right['cx']>=218. else []
    # Mirror only the corner search. The fit still uses the original pixels
    # and calibrated camera so lens distortion is handled on either side.
    if not corners:
        flipped=warehouse_right_corner(cv2.flip(frame,1))
        if flipped is not None and flipped['cx']>=218.:
            corners.append((0,dict(cx=639.-flipped['cx'],bottom=flipped['bottom'],
                                   top_slope=-flipped['top_slope'],side_slope=-flipped['side_slope'])))
    for index,corner in corners:
        sign=2*index-1
        p=np.array([corner['cx'],corner['bottom']])
        side=65.*np.array([corner['side_slope'],1.])
        side_support=_stripe(p+.18*side,p+side,[-sign,0.],gray,sat)
        if side_support<.76:
            top=-sign*90.*np.array([1.,corner['top_slope']])
            side_support=_reflected_tape_support(p,top,side,[-sign,0.],gray,sat,
                                                 _reflected_tape_mask(frame,gray,sat))
            if side_support<.80:
                continue
        xs=np.array([9.,80.]) if index==1 else np.array([630.,559.])
        # Fit the long rear stripe from the observed corner to the crop.
        # A short reflected segment at the corner can bias its slope.
        candidates=[]
        for offset in (0.,-2.,2.,-4.,4.,-6.,6.):
            slope=corner['top_slope']+offset/(xs[0]-p[0])
            span=np.array([xs[0]-p[0],slope*(xs[0]-p[0])])
            at_edge=np.c_[xs,p[1]+(xs-p[0])*slope]
            edge_support=_stripe(at_edge[0],at_edge[1],[0.,1.],gray,sat)
            mid_support=_stripe(p+.13*span,p+.75*span,[0.,1.],gray,sat)
            score=min(edge_support,mid_support)
            if score>=.76:
                candidates.append((score,-abs(offset),slope))
        # A clipped view can refine its orientation from exposed tape, but
        # occlusion must not reject the independently observed side.
        rear_support,_,slope=max(candidates,default=(None,0.,corner['top_slope']))
        rear=-95.*sign*np.array([1.,slope])
        try:
            floor=warehouse_planar_points([p,p+rear,p+side],camera,tilt)
            across,along=floor[1:]-floor[0]
            lengths=np.array([np.linalg.norm(across),np.linalg.norm(along)])
            if not np.isfinite(lengths).all() or lengths.min()<20.:
                continue
            across/=lengths[0]
            along/=lengths[1]
            if abs(across@along)>.16 or sign*across[0]>-.7 or along[1]<.7:
                continue
            opposite=floor[0]+width*across
            # Use only a short tangent just beyond the image boundary.
            # Extrapolating lens distortion farther out can fold the line
            # back into the image even when it leaves the field of view.
            between=np.array([opposite,opposite+15.*sign*np.array([across[1],-across[0]])])
            rays=np.c_[between,np.full(2,86.81)]@warehouse_basis(tilt).T
            if np.min(rays[:,2])<=15.:
                continue
            k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
            uv=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
        except (ValueError,KeyError,TypeError,cv2.error):
            continue
        missing,end=uv
        position=missing[0] if index==1 else 639.-missing[0]
        vertical=end[1]-missing[1]
        if (not -70.<=position<=12. or not 98.<=missing[1]<=WAREHOUSE_MAX_Y_PX
                or vertical<12. or sign*(p[0]-missing[0])<205.
                or sign*(corner['side_slope']-(end[0]-missing[0])/vertical)<.23):
            continue
        anchors=np.array([missing,p] if index==1 else [p,missing])
        sides=np.array([end-missing,side] if index==1 else [side,end-missing])
        geom=(anchors,sides/sides[:,1:],True)
        return geom,dict(clipped_side=('left' if index==1 else 'right'),
                         taught_width_mm=round(width,2),rear_support=None if rear_support is None else round(rear_support,2),
                         visible_side_support=round(side_support,2))
    return None


def warehouse_left_behind_cube(a,reference,camera,tilt,right,gray,sat):
    """Infer the hidden left side from a genuinely visible right corner."""
    if not 611<=tilt<=646:
        return None
    width=warehouse_reference_width(reference,camera)
    if width is None:
        return None
    # This fallback addresses a foreground cube hiding a clipped left side.
    # An arbitrary dark patch or a lone red object is not a warehouse.
    clipped=[b for b in warehouse_instances(a) if b['clipped'] and b['x']<=2
             and 170<=b['bottom']<=360 and not b.get('unresolved')]
    if not clipped or warehouse_corner(a,0) is not None:
        return None
    try:
        p=np.array([right['cx'],right['bottom']])
        rear=np.array([-95.,-95.*right['top_slope']])
        side=np.array([65.*right['side_slope'],65.])
        if _stripe(p+.18*side,p+side,[-1.,0.],gray,sat)<.68:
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
        if abs(dx)>=85 and max(y,v)<=WAREHOUSE_MAX_Y_PX and abs(dy)<.24*abs(dx):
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
                        100<=y0<=WAREHOUSE_MAX_Y_PX and 96<=y1<=WAREHOUSE_MAX_Y_PX and -20<=yl-y0<=119 and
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
        if abs(dx)>89 and abs(dy/dx)<.29 and 99<=min(y,b) and max(y,b)<=WAREHOUSE_MAX_Y_PX:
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
    for b in warehouse_instances(a,single_cube=True) if instances else red_boxes(a):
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
            if not (36<=p[0]<=545 and 103<=p[1]<=WAREHOUSE_MAX_Y_PX and abs(top[0])>=24 and side[1]>=50):
                continue
            q=p+top*min(1.,105./abs(top[0]))
            r=p+side*min(1.,70./side[1])
            top_support=_stripe(p,q,[0.,1.],gray,sat)
            side_support=_stripe(p,r,[-1. if side_index else 1.,0.],gray,sat)
            if ((top_support>=.77 and side_support>=.77) or
                    (side_index==1 and top_support>=.53 and side_support>=.92)):
                found.append((p[0],p[1],top[1]/top[0],side[0]/side[1]))
    if len(found)<2 or np.max(np.ptp(np.asarray(found)[:,:2],axis=0))>7.:
        # Reflections and coloured surroundings can fragment the tape contour.
        # Fit the same junction from the bright inner surface at several exposures.
        found=[]
        for level in (130,150,170):
            mask=((gray>=level)&(sat<95)).astype(np.uint8)
            for p,top,side in _corners(mask)[side_index]:
                if not (36<=p[0]<=545 and 103<=p[1]<=WAREHOUSE_MAX_Y_PX and abs(top[0])>=55 and side[1]>=60):
                    continue
                if (_stripe(p,p+top*min(1.,105./abs(top[0])),[0.,1.],gray,sat)>=.77 and
                        _stripe(p,p+side*min(1.,85./side[1]),[1.-2.*side_index,0.],gray,sat)>=.77):
                    found.append((p[0],p[1],top[1]/top[0],side[0]/side[1]))
    if len(found)<2 or np.max(np.ptp(np.asarray(found)[:,:2],axis=0))>7.:
        if side_index==1:
            corner=clipped_warehouse_corner(gray,sat)
            if corner is not None:
                return corner
        return _reflected_tape_corner(a,gray,sat,side_index)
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
            if abs(dx)>=27 and max(y,v)<=WAREHOUSE_MAX_Y_PX and -.27<=dy/dx<=.01:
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
            if (34.<=x<=424. and 113.<=y<=WAREHOUSE_MAX_Y_PX and -9.<=ys-y<=32. and
                    (-6.<=gap<=15. or occluded)):
                options.append((wt*(r-l)+min(80.,length)*.5*ws,x,y,st,ss))
    if not options:
        return None
    weight,x,y,st,ss=max(options)
    if any(w>=weight*.84 and abs(other-x)>9. for w,other,*_ in options):
        return None
    return dict(cx=float(x),bottom=float(y),top_slope=float(st),side_slope=float(ss))


def _reflected_tape_mask(frame,gray,sat):
    """Recover dark tape with a colour cast only along a bright neutral floor."""
    b,g,r=cv2.split(frame)
    chroma=cv2.max(cv2.max(b,g),r)-cv2.min(cv2.min(b,g),r)
    white=np.where((sat<85)&(gray>=130),gray,0).astype(np.uint8)
    nearby=cv2.dilate(white,np.ones((21,21),np.uint8))
    # Saturation alone is unreliable in shadows. Keep vivid objects excluded.
    cast=(chroma<=88)&(gray<140)&(cv2.subtract(nearby,gray)>=45)
    evidence=sat.copy()
    evidence[cast]=0
    return evidence


def _reflected_tape_support(p,top,side,inward,gray,sat,evidence):
    """Require a continuous junction and an independently neutral tape leg."""
    rear=p+top
    end=p+side
    if max(_stripe(p,rear,[0.,1.],gray,sat),_stripe(p,end,inward,gray,sat))<.60:
        return 0.
    return min(_stripe(p,rear,[0.,1.],gray,evidence,floor_sat=sat),
               _stripe(p,end,inward,gray,evidence,floor_sat=sat))


def _reflected_tape_corner(frame,gray,sat,index):
    if gray.shape!=(360,640):
        return None
    evidence=_reflected_tape_mask(frame,gray,sat)
    if not np.any((sat>=85)&(evidence<85)):
        return None
    result=(clipped_warehouse_corner(gray,evidence) if index else
            clipped_warehouse_corner(cv2.flip(gray,1),cv2.flip(evidence,1)))
    if result is None:
        return None
    if not index:
        result.update(cx=639.-result['cx'],top_slope=-result['top_slope'],
                      side_slope=-result['side_slope'])
    p=np.array([result['cx'],result['bottom']])
    sign=1.-2.*index
    dx=sign*min(90.,(639.-p[0] if not index else p[0])-3.)
    dy=min(85.,354.-p[1])
    top=dx*np.array([1.,result['top_slope']])
    side=dy*np.array([result['side_slope'],1.])
    support=_reflected_tape_support(p,top,side,[sign,0.],gray,sat,evidence)
    return result if support>=.80 else None


def warehouse_right_corner(a):
    return warehouse_corner(a,1)


def warehouse_partial_approach(a):
    """Find a clipped rear tape junction as a direction hint, never a floor outline."""
    if a is None or a.shape!=(360,640,3):
        return None
    candidates=[]
    for direction,view in ((1,a),(-1,cv2.flip(a,1))):
        # Normalize both cases to a right junction with the warehouse and
        # its rear stripe continuing off the left edge of the image.
        corner=warehouse_right_corner(view)
        if corner is None or not 34.<=corner['cx']<=315.:
            continue
        x,y,slope=corner['cx'],corner['bottom'],corner['top_slope']
        xs=(7.,min(58.,x-10.))
        points=np.array([(v,y+(v-x)*slope) for v in xs])
        # The projected end at the crop can sit lower than the real junction.
        if xs[1]-xs[0]<17. or np.any(points[:,1]<102.) or np.any(points[:,1]>WAREHOUSE_MAX_Y_PX):
            continue
        gray=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)
        sat=cv2.cvtColor(view,cv2.COLOR_BGR2HSV)[:,:,1]
        support=max(_stripe(points[0]+[0.,dy],points[1]+[0.,dy],[0.,1.],gray,sat)
                    for dy in (-4.,0.,4.))
        if support<.78 and x>=120.:
            # A coloured cube can cover the floor at the crop. Require actual
            # tape up to the crop and an exposed inner edge at the junction.
            xx=np.rint(np.linspace(*xs,21)).astype(int)
            yy=np.rint(y+(xx-x)*slope).astype(int)
            tape_y=yy[:,None]-np.arange(2,9)
            dark=(gray[tape_y,xx[:,None]]<135)&(sat[tape_y,xx[:,None]]<95)
            if np.mean(sat[yy+7,xx]>105)>=.60 and np.mean(dark.sum(axis=1)>=2)>=.80:
                corner_xy=np.array([x,y])
                support=_stripe(corner_xy,corner_xy-80.*np.array([1.,slope]),[0.,1.],gray,sat)
        if support>=.78:
            candidates.append(dict(corner,direction=direction,screen_side='left' if direction==1 else 'right',
                                   edge_support=support))
    return candidates[0] if len(candidates)==1 else None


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


def track_warehouse_tape(frame,previous,direction,camera,tilt):
    """Measure the two inner corners of one floor after a straight pulse.

    History constrains the search. Neither corner is copied or extrapolated.
    A short side must physically reach the image crop.
    """
    if not isinstance(frame,np.ndarray) or frame.shape!=(360,640,3) or direction not in (-1,1):
        return None
    prior=np.asarray(previous,float)
    if prior.shape!=(2,2) or not np.isfinite(prior).all() or not 125<=prior[1,0]-prior[0,0]<=490:
        return None
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    sat=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[:,:,1]
    evidence=_reflected_tape_mask(frame,gray,sat)
    candidates=[]
    for level in (115,135,155):
        floor=np.uint8((gray>=level)&(sat<95))
        for contour in cv2.findContours(floor,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]:
            if cv2.contourArea(contour)<12000:
                continue
            poly=cv2.approxPolyDP(cv2.convexHull(contour),3.,True).reshape(-1,2).astype(float)
            if len(poly)<4:
                continue
            for i,left in enumerate(poly):
                right=poly[(i+1)%len(poly)]
                anchors=np.array([left,right])
                width,rise=right-left
                if not (125<=width<=490 and abs(rise)<=.20*width and
                        np.all((anchors[:,1]>=100)&(anchors[:,1]<=WAREHOUSE_MAX_Y_PX))):
                    continue
                shifts=direction*(anchors[:,0]-prior[:,0])
                if (shifts.min() < -6. or shifts.max()>90. or abs(shifts[1]-shifts[0])>32.
                        or np.max(abs(anchors[:,1]-prior[:,1]))>24.):
                    continue
                ends=np.array([poly[i-1],poly[(i+2)%len(poly)]])
                legs=ends-anchors
                if (legs[:,1].min()<12 or legs[:,1].max()<45 or
                        (legs[0,1]<40 and ends[0,0]>2) or (legs[1,1]<40 and ends[1,0]<637)):
                    continue
                rays=legs/legs[:,1:]
                geom=(anchors,rays,True)
                if (rays[1,0]-rays[0,0]<.23 or np.max(abs(rays[:,0]))>1.55
                        or not floor_outline_consistent(geom,camera,tilt)):
                    continue
                # The cube can cover part of the rear stripe, never both legs.
                scores=[_stripe(p,p+ray*min(70.,length),[sign,0.],gray,evidence,floor_sat=sat)
                        for p,ray,length,sign in zip(anchors,rays,legs[:,1],(1.,-1.))]
                if min(scores)<.69 or _stripe(left,right,[0.,1.],gray,evidence,floor_sat=sat)<.46:
                    continue
                candidates.append((level,geom,scores))
    if len({item[0] for item in candidates})<2:
        return None
    positions=np.array([item[1][0] for item in candidates])
    if np.max(np.ptp(positions,axis=0))>8.:
        return None
    center=np.median(positions,axis=0)
    _,geom,scores=min(candidates,key=lambda item:np.linalg.norm(item[1][0]-center))
    return dict(geom=geom,anchors=geom[0].tolist(),method='tracked_inner_tape',
                side_support=scores,side_shift_px=(geom[0][:,0]-prior[:,0]).round(2).tolist(),
                stability_coordinates=warehouse_alignment_coordinates(geom))


def track_warehouse_panel(frame,previous,direction,camera,tilt):
    """Remeasure both inner borders after one straight chassis pulse."""
    if not isinstance(previous,WarehousePanel) or direction not in (-1,1):
        return None
    if not isinstance(frame,np.ndarray) or frame.shape!=(360,640,3):
        return None
    anchors=previous.anchors.astype(float).copy()
    sides=previous.sides.astype(float).copy()
    for i,((x,y),ray) in enumerate(zip(previous.anchors,previous.sides)):
        hint=dict(side=i,cx=x,bottom=y,side_slope=ray[0]/ray[1])
        leg=warehouse_track_leg(frame,hint,direction)
        if leg is None:
            return None
        anchors[i,0]=leg['cx']
        sides[i]=(leg['side_slope'],1.)
    # Compare the measured shifts at a common depth. A single stripe
    # or two unrelated lines cannot establish the panel's new position.
    updated=WarehousePanel(anchors,sides,True)
    shifts=(warehouse_alignment_coordinates(updated)-
            warehouse_alignment_coordinates(previous)).reshape(2,2)
    if (np.max(np.abs(shifts[:,0]-shifts[:,1]))>18. or
            np.max(np.abs(sides[:,0]-previous.sides[:,0]))>.22 or
            not 210<=anchors[1,0]-anchors[0,0]<=490 or
            not floor_outline_consistent(updated,camera,tilt)):
        return None
    support=warehouse_side_support(frame,updated)
    if min(support)<.58:
        return None
    return dict(geom=updated,anchors=anchors.tolist(),method='tracked_panel_sides',
                side_support=list(support),side_shift_px=shifts[1].round(2).tolist())


def _loading_wall_candidates(gray,level):
    marks=_recognize(gray,level)
    if any(m['zone']==3 for m in marks):
        return marks
    # A shadow can join the triangle's outside stroke to other dark
    # edges. Its bounded bright interior still gives independent shape.
    mask=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV,21,level)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,tree=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)[-2:]
    if tree is None:
        return marks
    for i,c in enumerate(contours):
        x,y,w,h=cv2.boundingRect(c)
        if (tree[0,i,3]<0 or tree[0,i,2]>=0 or not
                (14<=w<=44 and 13<=h<=39 and .74<=w/h<=1.65 and 50<=y<=111)):
            continue
        hull=cv2.convexHull(c)
        poly=cv2.approxPolyDP(hull,.065*cv2.arcLength(hull,True),True).reshape(-1,2)
        if len(poly)!=3 or not .37<=cv2.contourArea(c)/(w*h)<=.64:
            continue
        top,a,b=sorted(poly.tolist(),key=lambda p:p[1])
        if (abs(a[1]-b[1])<=4 and a[1]-top[1]>=.70*h and
                abs(top[0]-(a[0]+b[0])/2)<=.22*w and abs(a[0]-b[0])>=.73*w):
            marks.append(dict(zone=3,x=x+8+w/2,y=y+h/2,box=[x+8,y,w,h]))
    return marks


def wall_loading_symbols(a,*,interior_triangle=True):
    """Recognize ordered wall symbols even if the lane crossbar is hidden."""
    if a is None or a.shape[:2]!=(360,640):
        return {}
    marks=detect_stacking_marks(a)
    gray=cv2.cvtColor(a[:145 if interior_triangle else 139,8:632],cv2.COLOR_BGR2GRAY)
    scan=_loading_wall_candidates if interior_triangle else _recognize
    samples=[scan(gray,k) for k in (7,9,11,13,15,17)]
    for z in (1,2,3):
        if z in marks:
            continue
        votes=[]
        for sample in samples:
            options=[v for v in sample if v['zone']==z]
            if len(options)==1:
                votes.append(options[0])
        if len(votes)>=3 and max(np.ptp([[v['x'],v['y']] for v in votes],axis=0))<=4.:
            marks[z]=votes[len(votes)//2]
    return marks if sorted(marks,key=lambda z:marks[z]['x'])==sorted(marks) else {}


def wall_neighbor_route(zone,raw):
    """An ordered pair on one side proves a direction, not arrival."""
    pair,direction=((2,3),-1) if zone==1 else ((1,2),1) if zone==3 else ((),0)
    if not pair or not all(z in raw for z in pair):
        return None
    target=raw.get(zone)
    if target is not None and (target['x']>=42. if direction<0 else target['x']<=598.):
        return None
    a,b=(raw[z] for z in pair)
    if 145.<=b['x']-a['x']<=325. and abs(a['y']-b['y'])<=28.:
        return pair,direction
    return None


def slot_lanes(a):
    marks=wall_loading_symbols(a,interior_triangle=False)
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


def register(reference, live, patches, radius=33, *, agreement_px=3):
    found=_anchor_matches(reference,live,patches,radius)
    if len(found)<2:
        return None
    best=max(([v for v in found if max(abs(v[0]-k[0]),abs(v[1]-k[1]))<=agreement_px] for k in found),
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


def carried_face_box(frame,boxes,reference):
    """Separate a side-connected background cube using this grasp's last clear view."""
    if not reference:
        return None
    center=reference.get('cx')
    width=reference.get('large_cargo_width_px') or reference.get('face_width_px')
    if center is None or width is None or not (284<=center<=385 and 55<width<=260):
        return None
    axis=int(round(center))
    # A merged contour can be outside the normal center and width windows.
    # Only its central face, measured afresh, may enter the edge detector.
    joined=[b for b in boxes if b['x']<axis<b['x']+b['width'] and
            b['y']<=min(110,width*.65) and b['width']>width*1.10]
    if len(joined)!=1:
        return None
    blob=joined[0]
    y,end=blob['y'],blob['bottom']
    mask=_red_mask(frame)[y:end]
    # Find the contiguous run through the grasp axis on every row. The
    # rear cube lengthens some runs on one side but leaves the others intact.
    left=axis-np.argmax(mask[:,:axis+1][:,::-1]==0,axis=1)+1
    right=axis+np.argmax(mask[:,axis:]==0,axis=1)
    span=right-left
    rows=(mask[:,axis]!=0)&(span>=.75*width)&(span<=1.15*width)&(np.abs((left+right)/2.-center)<=20.)
    if np.count_nonzero(rows)<max(24,.22*width):
        return None
    lo,hi=np.median(left[rows]),np.median(right[rows])
    support=rows&(np.abs(left-lo)<=.09*width)&(np.abs(right-hi)<=.09*width)
    if np.count_nonzero(support)<max(24,.22*width):
        return None
    x=int(round(np.median(left[support])))
    stop=int(round(np.median(right[support])))
    w=stop-x
    if max(x-blob['x'],blob['x']+blob['width']-stop)<.12*width:
        return None
    # Measure the full vertical extent in the central columns. Never use
    # the expected bottom to cut a flat edge into an occluded or tilted face.
    core=mask[:,x+w//5:stop-w//5]
    seen=np.flatnonzero(core.any(axis=1))
    if not len(seen) or seen[-1]+y>=frame.shape[0]-2:
        return None
    top,bottom=int(seen[0]),int(seen[-1])+1
    if (bottom-top<.28*w or bottom-top>1.45*w or
            np.mean(core[top:bottom])<.72 or np.any(~core[top:bottom].any(axis=1))):
        return None
    return dict(_red_box(x,y+top,w,bottom-top,frame.shape[:2]),
                merged_width_px=blob['width'],support_rows=int(support.sum()))


def transport_cube_edge(frame,box=None,*,max_width=170,diagnostics=None):
    """Fit the visible bottom of the held cube, including when its top is clipped."""
    def reject(reason,**measurements):
        if diagnostics is not None:
            diagnostics.update(reason=reason,**measurements)
        return None
    if box is None:
        box=cargo(frame,True) or cargo(frame,False)
    if box is None:
        return reject('cargo_box_missing')
    if not 55<box['width']<max_width:
        return reject('cargo_width_outside_window',width_px=box['width'],exclusive_limits_px=(55,max_width))
    x,y,w,h=(box[k] for k in ('x','y','width','height'))
    mask=_red_mask(frame)[y:y+h,x:x+w]
    cols=np.arange(w//5,w-w//5)
    visible=mask[:,cols].any(axis=0)
    coverage=float(visible.mean())
    if coverage<.85:
        return reject('cargo_edge_coverage_low',coverage=coverage,minimum=.85)
    cols=cols[visible]
    bottom=h-1-np.argmax(mask[::-1,cols]!=0,axis=0)
    slope,offset=np.polyfit(cols,bottom,1)
    inliers=np.abs(bottom-(slope*cols+offset))<=3.
    if inliers.mean()<.85 or np.ptp(cols[inliers])<w*.48:
        # When the underside is visible, its recessed grid can break up the
        # red contour. Estimate the lower envelope independently across the
        # face, so the holes do not pull the fitted edge toward the interior.
        spans=np.array_split(np.arange(len(cols)),8)
        envelope=np.array([(cols[span].mean(),np.percentile(bottom[span],85)) for span in spans])
        cols,bottom=envelope.T
        slope,offset=np.polyfit(cols,bottom,1)
        inliers=np.abs(bottom-(slope*cols+offset))<=3.
        count=int(inliers.sum())
        if count<7:
            return reject('cargo_edge_samples_low',inliers=count,minimum=7)
        span=float(np.ptp(cols[inliers]))
        if span<w*.48:
            return reject('cargo_edge_span_short',span_px=span,minimum_px=w*.48)
    slope,offset=np.polyfit(cols[inliers],bottom[inliers],1)
    angle=math.degrees(math.atan(slope))
    center_bottom=float(y+offset+slope*w/2)
    if abs(angle)>13.:
        return reject('cargo_edge_fit_angle_outside_window',tilt_deg=angle,limit_deg=13.)
    if box['bottom']-center_bottom>12.:
        return reject('cargo_edge_fit_bottom_disagrees',bottom_delta_px=box['bottom']-center_bottom,
                      limit_px=12.)
    return dict(cx=box['cx'],bottom=center_bottom,tilt=angle)


def held_patch(frame, face, shift):
    """The middle of the carried cube's face, not a lower cube or the fingers."""
    dx, dy = shift['cx'], shift['bottom']
    x0, y0, x1, y1 = np.rint(np.asarray(face) + np.tile([dx, dy], 2)).astype(int)
    if not (2 < x0 < x1 < 638 and 2 < y0 < y1 < 359):
        return None
    cut = frame[y0:y1, x0:x1]
    h, s, v = cv2.split(cv2.cvtColor(cut, cv2.COLOR_BGR2HSV))
    color = ((h < 11) | (h >= 171)) & (s >= 100) & (v >= 55)
    if np.mean(color) < .64:
        return None
    # Stay off the seams so the result is independent of layer occupancy.
    return tuple(map(int, (x0+6, y0+8, x1-6, y1-8)))


def _stack_seam_sides(frame,left,right,ys,slopes,width,cx):
    """Measure the contour change and the seam at both ends of each fitted line."""
    jumps=[]
    rims=[]
    valid=np.ones(len(ys),bool)
    for side,inward in ((left,1),(right,-1)):
        # Compare short runs above/below the projected end, not a single
        # pixel that might be a reflection, a print hole or a jaw tip.
        end=ys-np.rint(inward*.45*width*slopes).astype(int)
        valid &= (end>=10)&(end<len(side)-10)
        end=np.clip(end,10,len(side)-11)[:,None]
        above=np.median(side[end-np.arange(4,10)],axis=1)
        below=np.median(side[end+np.arange(4,10)],axis=1)
        for outline in (above,below):
            distance=inward*(cx-outline)
            valid &= (distance>.18*width)&(distance<.81*width)
        jumps.append(below-above)
        # Flush faces need not have a step. Measure contrast just inside
        # their common silhouette, clear of the background on either side.
        inside=inward*np.maximum(inward*above,inward*below)
        cols=inside.astype(int)[:,None]+inward*np.arange(2,10)
        cols=np.clip(cols,0,frame.shape[1]-1)
        line=ys[:,None]+np.rint(slopes[:,None]*(cols-cx)).astype(int)
        line=np.clip(line,2,len(side)-3)
        diff=frame[line+2,cols].astype(np.int16)-frame[line-2,cols]
        rims.append(np.median(np.max(np.abs(diff),axis=2),axis=1))
    return valid,np.stack(jumps,axis=1),np.stack(rims,axis=1)


def stacked_cargo_edge(frame,target,previous,pose,*,max_width=201):
    """Track the upper face in the grasp lane, never the foot of a joined stack."""
    last=(previous or {}).get('edge',{})
    center=last.get('cx',target['guide_x'])
    boxes=[b for b in red_boxes(frame) if 55<b['width']<max_width
           and abs(b['cx']-center)<=36 and 284<=b['cx']<=385]
    if not boxes:
        return None
    box=min(boxes,key=lambda b:b['y'])
    bottom=box['bottom']
    # The taught face includes neither its outer rim nor the lower tiers.
    # Use it only to reject lower objects, never as a measured edge.
    _,y0,_,y1=target['face']
    if box['y']>y0+30:
        return None
    mask=_red_mask(frame)
    axis=int(round(box['cx']))
    band=mask[box['y']:bottom,axis-12:axis+13]
    rows=np.flatnonzero(band.mean(axis=1)>.8)
    if not len(rows):
        return None
    top=box['y']+int(rows[0])
    left=axis-np.argmax(mask[:,axis::-1]==0,axis=1)+1
    right=axis+np.argmax(mask[:,axis:]==0,axis=1)
    span=right-left
    upper=slice(top+5,min(top+65,bottom))
    valid=(span[upper]>55)&(span[upper]<max_width)
    if valid.sum()<18:
        return None
    width=float(np.median(span[upper][valid]))
    cx=float(np.median((left[upper]+right[upper])[valid])*.5)
    if abs(cx-center)>36:
        return None
    # When the upper cube is separate, preserve its measured silhouette.
    # A clipped top can hide most of one tier, so also check the last view.
    same_pitch=previous and abs(pose[4]-previous['pose'][4])<=3
    prior=last.get('bottom') if same_pitch else None
    ceiling=y1+55
    joined=(bottom>ceiling or bottom-top>1.43*width or
            (top<=3 and prior is not None and bottom>prior+50.))
    if not joined:
        return transport_cube_edge(frame,box,max_width=max_width)
    # Measure an internal boundary across the central face. A single dark
    # hole in the printed grid or a gripper at either side cannot define it.
    low=top+int(.75*width) if top>3 else 12
    high=min(bottom-12,ceiling,top+int(1.35*width))
    if low>high:
        return None
    xs=np.rint(np.linspace(cx-.32*width,cx+.32*width,41)).astype(int)
    strip=cv2.blur(frame,(3,1))[:,xs].astype(np.float32)
    contrast=np.max(np.abs(strip[4:]-strip[:-4]),axis=2)
    ys=np.arange(low,high+1)
    # Search sloped lines using the weaker quartile of the contrast along
    # each line. No cropping at a predicted Y to manufacture a bottom.
    slopes=np.tan(np.deg2rad(np.arange(-12.,13.,1.)))
    offsets=np.rint(slopes[:,None]*(xs-cx)).astype(int)
    iy=ys[:,None,None]+offsets[None,:,:]-2
    scores=contrast[np.clip(iy,0,len(contrast)-1),np.arange(len(xs))]
    support=np.partition(scores,10,axis=2)[:,:,10]
    strongest=support.max(axis=1)
    # Fit both ends before ranking. A grid row across the middle is not
    # evidence of a seam, even when it is the first high-contrast line.
    tied=support==strongest[:,None]
    best=(np.cumsum(tied,axis=1)>tied.sum(axis=1)[:,None]//2).argmax(axis=1)
    valid,jumps,rims=_stack_seam_sides(frame,left,right,ys,slopes[best],width,cx)
    step=np.abs(jumps)
    contour=(step.max(axis=1)>=4.)&((step.min(axis=1)>=2.5)|(rims.max(axis=1)>=9.))
    flush=rims.min(axis=1)>=9.
    lines=iy[np.arange(len(ys)),best]+2
    valid &= (lines.min(axis=1)>=5)&(lines.max(axis=1)<bottom-5)
    samples=np.clip(lines,5,len(mask)-6)
    valid &= (mask[samples-5,xs].mean(axis=1)>=.85)&(mask[samples+5,xs].mean(axis=1)>=.75)
    ok=valid&(((strongest>=6.)&contour)|((strongest>=10.)&flush))
    if top<=3:
        # Without a visible top we cannot check cube height. A jaw can
        # perturb one outline beside a grid row. Require a seam at both
        # rims or a contour break corroborated by contrast at that rim.
        corner=((step>=6.)&(rims>=12.)).any(axis=1)
        ok &= flush|corner
    if not ok.any():
        return None
    # A cropped third layer may expose two boundaries. Use the previous
    # measurement only at the same camera pitch, never as a substitute edge.
    merit=np.minimum(strongest,30.)+np.minimum(step,8.).sum(axis=1)*.6
    if prior is not None:
        stationary=all(abs(pose[j]-previous['pose'][j])<=2 for j in (0,1,2))
        merit-=(.35 if stationary else .15)*np.abs(ys-prior)
    if top<=3 and (prior is None or not stationary):
        # Do not let a brighter lower tier win over a supported upper seam.
        first=ys[np.argmax(ok)]
        ok &= ys<=first+.45*width
    i=int(np.argmax(np.where(ok,merit,-np.inf)))
    j=best[i]
    return dict(cx=cx,bottom=float(ys[i]),tilt=float(np.rad2deg(np.arctan(slopes[j]))),
                previous_bottom_px=prior,side_shift_px=jumps[i].tolist(),rim_contrast=rims[i].tolist(),
                detector='held_stack_seam',combined_bottom_px=int(bottom),seam_contrast=float(strongest[i]))


def zone1_cube_on_board(frame,shift,reference_box):
    """Measure the cube relative to the registered board, not to the jaws."""
    dx,dy=shift['cx'],shift['bottom']
    rows=[b for b in red_boxes(frame) if not b['clipped']
          and abs(b['cx']-dx-reference_box['cx'])<=26.
          and abs(b['bottom']-dy-reference_box['bottom'])<=24.
          and .72<=b['width']/reference_box['width']<=1.60
          and .72<=b['height']/reference_box['height']<=1.32]
    if len(rows)!=1:
        return None
    b=rows[0]
    edge=transport_cube_edge(frame,b)
    if edge is None:
        return None
    # The red inner pads can join the contour above the front face.
    # Use the sides near the cube's lower edge where the pads cannot reach.
    sample=frame[max(0,b['bottom']-23):b['bottom']-8,b['x']:b['x']+b['width']]
    h,s,v=cv2.split(cv2.cvtColor(sample,cv2.COLOR_BGR2HSV))
    valid=((h<11)|(h>=171))&(s>=95)&(v>=45)
    cols=np.flatnonzero(np.mean(valid,axis=0)>.6)
    if len(cols)<.66*reference_box['width'] or cols[-1]-cols[0]>.1*reference_box['width']+reference_box['width']:
        return None
    cx=b['x']+.5*(cols[0]+cols[-1])-dx
    y=b['bottom']-dy
    return dict(cx=cx,bottom=y,tilt=edge['tilt'],stability_coordinates=[cx,y,edge['tilt']])


def placed_cube_shift(before,after):
    horizontal,depth,yaw=(float(after[key]-before[key]) for key in ('cx','bottom','tilt'))
    return dict(horizontal_px=round(horizontal,2),floor_edge_px=round(depth,2),tilt_change_deg=round(yaw,2),
                upright=abs(after['tilt'])<=5.,
                unmoved=abs(horizontal)<=3. and abs(depth)<=3.5 and abs(yaw)<=3.)


def placed_edge_view(frame,reference,upper_target,pose,previous=None):
    if upper_target is not None:
        if reference is not None:
            previous=dict(edge=reference,pose=pose)
        edge=stacked_cargo_edge(frame,upper_target,previous,pose)
        if edge is None:
            return None
        b=dict(cx=edge['cx'],bottom=edge['bottom'])
    else:
        options=[b for b in red_boxes(frame) if not b['clipped'] and
                 300<=b['cx']<=380 and 245<=b['bottom']<=355 and b['height']>=80]
        if len(options)!=1:
            return None
        b=options[0]
        edge=transport_cube_edge(frame,b)
    if reference is not None and (abs(b['cx']-reference['cx'])>18. or
            abs(b['bottom']-reference['bottom'])>18.):
        return None
    if edge is None or abs(edge['tilt'])>5.:
        return None
    return dict(edge,box=b,stability_coordinates=[edge['cx'],edge['bottom'],edge['tilt']])


def raised_cargo_edge(frame,tilt):
    """Use the broad lower-edge contrast if a raised cube fragments in HSV.

    Only call this at the calibrated carry height. Its image location is
    tied to the measured camera tilt, not to a red object on the floor.
    """
    if not 540<=tilt<=573:
        return None
    expect=72.+(566-tilt)*2.3
    lo,hi=max(43,int(expect-22)),min(146,int(expect+18))
    if hi-lo<15:
        return None
    a=frame[:158].astype(np.float32)
    b,g,r=cv2.split(a)
    red=r-.65*g-.35*b
    upper=np.median(red[12:int(expect)-8],axis=0)
    span=np.flatnonzero(upper[250:465]>19.)+250
    if len(span)<116 or not 115<=np.ptp(np.percentile(span,(10,90)))<=185:
        return None
    cx=float((np.percentile(span,10)+np.percentile(span,90))*.5)
    if not 319<=cx<=381:
        return None
    samples=[]
    for xs in np.array_split(np.arange(int(cx)-66,int(cx)+67),7):
        stripe=np.median(red[:,xs],axis=1)
        smooth=np.convolve(stripe,np.ones(7)/7.,'same')
        slopes=smooth[lo-5:hi-5]-smooth[lo+5:hi+5]
        strongest=float(max(slopes))
        candidates=np.flatnonzero(slopes>=max(26.,.84*strongest))
        if len(candidates):
            y=int(candidates[0])+lo
            if np.median(smooth[12:y-5])>=26.:
                samples.append((float(xs.mean()),float(y)))
    if len(samples)<5:
        return None
    candidates=[]
    for x,y in samples:
        subset=np.float64([(xx,yy) for xx,yy in samples if abs(yy-y)<=5.])
        if len(subset)<5 or np.ptp(subset[:,0])<70.:
            continue
        slope,offset=np.polyfit(*subset.T,1)
        angle=float(np.rad2deg(np.arctan(slope)))
        if abs(angle)<=7. and np.max(np.abs(subset[:,1]-np.polyval((slope,offset),subset[:,0])))<=3.5:
            candidates.append((len(subset),float(slope*cx+offset),angle))
    if not candidates:
        return None
    _,bottom,angle=max(candidates,key=lambda r:(r[0],-abs(r[1]-expect)))
    return dict(cx=cx,bottom=bottom,tilt=angle)


def long_loading_guides(frame):
    """Recognize a lane from its top and two long sides below the payload."""
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    edge=cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),11,27)
    lines=cv2.HoughLinesP(edge,1,np.pi/180.,17,minLineLength=36,maxLineGap=24)
    if lines is None:
        return []
    horizontal,vertical=[],[]
    for row in lines[:,0]:
        x,y,xx,yy=map(float,row)
        dx,dy=xx-x,yy-y
        if abs(dx)>40 and abs(dy)<.13*abs(dx) and 117.<(y+yy)/2.<166.:
            horizontal.append((min(x,xx),max(x,xx),(y+yy)/2.))
        if abs(dy)>75 and abs(dx)<.33*abs(dy) and min(y,yy)<207 and max(y,yy)>225:
            vertical.append((x,y,dx/dy,max(y,yy)))
    lanes=[]
    for lo,hi,y in horizontal:
        pairs=[]
        left=[x+(y-y0)*m for x,y0,m,bot in vertical if bot-y>=91 and abs(x+(y-y0)*m-lo)<=15]
        right=[x+(y-y0)*m for x,y0,m,bot in vertical if bot-y>=91 and abs(x+(y-y0)*m-hi)<=16]
        for a in left:
            for b in right:
                w=b-a
                if 48<=w<=120 and (hi-lo)>=.55*w:
                    pairs.append((abs(a-lo)+abs(b-hi),dict(x=(a+b)*.5,y=y,w=w)))
        if pairs:
            _,pick=min(pairs,key=lambda r:r[0])
            lanes.append(pick)
    groups=[]
    for p in sorted(lanes,key=lambda q:q['x']):
        options=[s for s in groups if abs(s[-1]['x']-p['x'])<=9 and abs(s[-1]['y']-p['y'])<=6]
        if options:
            options[0].append(p)
        else:
            groups.append([p])
    return [{k:float(np.median([d[k] for d in g])) for k in ('x','y','w')} for g in groups]


def square_loading_guide(frame,lanes):
    """Identify slot one from a hollow four-sided mark above a unique lane."""
    gray=cv2.cvtColor(frame[:138],cv2.COLOR_BGR2GRAY)
    votes=[]
    for threshold in (8,12,15):
        mask=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV,25,threshold)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,tree=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)[-2:]
        if tree is None:
            continue
        matches=[]
        for i,c in enumerate(contours):
            child=tree[0,i,2]
            x,y,w,h=cv2.boundingRect(c)
            if tree[0,i,3]!=-1 or child<0 or not (18<=w<=46 and 18<=h<=46 and 55<=y<=107):
                continue
            area=cv2.contourArea(c)
            if not .60<=area/(w*h)<=.89 or not .36<=cv2.contourArea(contours[child])/area<=.87:
                continue
            hull=cv2.convexHull(c)
            poly=cv2.approxPolyDP(hull,.043*cv2.arcLength(hull,True),True).reshape(-1,2)
            if len(poly)!=4:
                continue
            edges=np.roll(poly,-1,axis=0)-poly
            norms=np.linalg.norm(edges,axis=1)
            if min(norms)<10 or max(norms)/min(norms)>1.8:
                continue
            cosines=np.abs(np.sum(edges*np.roll(edges,-1,axis=0),axis=1)/(norms*np.roll(norms,-1)))
            if max(cosines)>.40:
                continue
            choices=[d for d in lanes if abs(d['x']-(x+w/2))<=24 and 23<=d['y']-(y+h/2)<=58]
            if len(choices)==1:
                matches.append(choices[0])
        if len(matches)==1:
            votes.append(matches[0])
    if len(votes)>=2 and max(d['x'] for d in votes)-min(d['x'] for d in votes)<=4.:
        return votes[0]
    return None


def outlined_loading_guides(frame,lanes=None):
    """Anchor longer guides to the thin wall symbols in the raised view."""
    lanes=long_loading_guides(frame) if lanes is None else lanes
    if not lanes:
        return {}
    gray=cv2.cvtColor(frame[:145,8:632],cv2.COLOR_BGR2GRAY)
    votes={z:[] for z in (1,2,3)}
    for level in (5,7,9,11,13,15,17):
        marks=_loading_wall_candidates(gray,level)
        for zone in votes:
            adjacent=[(m,i) for m in marks if m['zone']==zone for i,g in enumerate(lanes)
                      if abs(m['x']-g['x'])<=22. and 22.<=g['y']-m['y']<=61.]
            if len(adjacent)==1:
                m,i=adjacent[0]
                votes[zone].append((i,m['x'],m['y']))
    links={}
    for zone,seen in votes.items():
        if (len(seen)>=3 and len({i for i,_,_ in seen})==1 and
                max(np.ptp(np.array(seen)[:,1:],axis=0))<=4.):
            links[zone]=seen[0][0]
    if list(links.values())!=sorted(set(links.values())):
        return {}
    return {z:lanes[i] for z,i in links.items()}


def unique_adjacent_wall_guide(zone,linked,lanes):
    """Identify a visible target guide using the wall symbols, not floor tags."""
    matches=[]
    for neighbor,anchor in linked.items():
        sign=zone-neighbor
        if abs(sign)!=1:
            continue
        choices=[g for g in lanes if 175.<=sign*(g['x']-anchor['x'])<=285.
                 and abs(g['y']-anchor['y'])<=20. and .58<=g['w']/anchor['w']<=1.62
                 and all(abs(g['x']-known['x'])>22. for known in linked.values())]
        if len(choices)!=1:
            return None
        matches.append(choices[0])
    return matches[0] if matches and all(choice==matches[0] for choice in matches) else None


def middle_bay_from_flanks(raw, lanes, target_x, tolerance):
    """Use both real outer symbols to find the hidden circle's bay."""
    if 2 in raw or 1 not in raw or 3 not in raw:
        return None
    left,right=raw[1],raw[3]
    # Two adjacent bay pitches, in the installed left-to-right order.
    if not (350.<=right['x']-left['x']<=570. and abs(right['y']-left['y'])<=56.):
        return None
    x=(left['x']+right['x'])/2.
    y=(left['y']+right['y'])/2.
    middle=[g for g in lanes if not g.get('shape_only') and g['w']>0.
            and left['x']+125.<g['x']<right['x']-125.]
    if not middle:
        # A midpoint alone may request a floor check, never a wheel pulse.
        if abs(x-target_x)<=tolerance:
            return dict(x=x,y=y,w=0.,shape_only=True)
        return None
    if len(middle)!=1:
        return None
    guide=middle[0]
    if (abs(guide['x']-x)<=27. and 22.<=guide['y']-y<=61.
            and 175.<=guide['x']-left['x']<=285. and 175.<=right['x']-guide['x']<=285.):
        return guide
    return None


def triangle_guide_from_circle(raw, lanes, target_x, tolerance):
    """A measured circle and its unique right neighbor can request a tag check."""
    if 2 not in raw or 3 in raw:
        return None
    circle=raw[2]
    if 1 in raw and wall_neighbor_route(3,raw) is None:
        return None
    guides=[g for g in lanes if not g.get('shape_only') and g['w']>0.]
    origins=[g for g in guides if abs(g['x']-circle['x'])<=27.
             and 22.<=g['y']-circle['y']<=61.]
    if len(origins)!=1:
        return None
    anchor=origins[0]
    right=unique_adjacent_wall_guide(3,{2:anchor},guides)
    if right is None or abs(right['x']-target_x)>tolerance:
        return None
    return right,anchor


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


def top_yaw(top,camera,rotation,*,length_ratio_limit=1.42,angle_spread_limit_deg=13.):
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
    if min(lengths)<1e-3 or max(lengths)/min(lengths)>length_ratio_limit:
        return None
    turns=(np.degrees(np.arctan2(axes[:,1],axes[:,0]))+45.)%90.-45.
    if np.ptp(turns)>angle_spread_limit_deg:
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


def warehouse_top_yaw(top,camera,tilt):
    # The down-tilt basis is local to the camera and arm.
    return top_yaw(top,camera,warehouse_basis(tilt),length_ratio_limit=1.6,angle_spread_limit_deg=15.)


def _cube_mask(frame,box):
    x,y,w,h=[int(box[k]) for k in ('x','y','width','height')]
    crop=frame[y:y+h,x:x+w]
    hue,sat,val=cv2.split(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV))
    chroma=crop[:,:,2].astype(np.float32)-crop[:,:,:2].max(axis=2)
    # Relative colour strength rejects red reflections on black tape.
    mask=((hue<12)|(hue>=169))&(sat>=90)&(val>=max(32.,.56*np.percentile(val,75)))
    mask&=chroma>=max(14.,.53*np.percentile(chroma,80))
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    large=[co for co in contours if cv2.contourArea(co)>.06*w*h]
    if len(large)!=1:
        return None
    co=large[0]
    hull=cv2.convexHull(co)
    if cv2.contourArea(co)<max(.50*w*h,.90*cv2.contourArea(hull)):
        return None
    return mask,hull.reshape(-1,2)+[x,y]


def _fit_cube_envelope(hull, box, camera, tilt):
    """Fit position and yaw to support lines of an upright 30 mm cube."""
    k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
    basis=warehouse_basis(tilt)
    angles=np.arange(48)*np.pi/24.
    directions=np.stack((np.cos(angles),np.sin(angles)))
    observed=(hull@directions).max(axis=0)
    # Corners run from near left to far left, far right and near right.
    square=np.array([[-15.,15.],[-15.,-15.],[15.,-15.],[15.,15.]])
    def project(params):
        x,y,z,angle=params.T
        c,s=np.cos(angle),np.sin(angle)
        corners=np.empty((len(x),8,3))
        corners[:,:4,0]=x[:,None]+np.outer(c,square[:,0])-np.outer(s,square[:,1])
        corners[:,:4,1]=y[:,None]+np.outer(s,square[:,0])+np.outer(c,square[:,1])
        corners[:,4:,:2]=corners[:,:4,:2]
        corners[:,:4,2]=z[:,None]-30.
        corners[:,4:,2]=z[:,None]
        points=(corners@basis.T).reshape(-1,3)
        return cv2.projectPoints(points,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,8,2)
    centre=warehouse_planar_points([[box['cx'],box['y']+.5*box['height']]],camera,tilt,15.)[0]
    params=np.array([[*centre,86.81,np.deg2rad(turn)] for turn in (-32,-16,0,16,32)])
    step=np.array([.08,.08,.08,.002])
    for _ in range(8):
        grid=np.concatenate([params[:,None,:],params[:,None,:]+np.diag(step)],axis=1)
        projected=project(grid.reshape(-1,4)).reshape(len(params),5,8,2)
        lines=(projected@directions).max(axis=2)
        residual=observed-lines[:,0]
        # Huber weights suppress a few tape reflections and rounded corners.
        jac=((lines[:,1:]-lines[:,:1])/step[None,:,None]).transpose(0,2,1)
        w=1./np.maximum(1.,np.abs(residual)/2.5)
        jt=jac.transpose(0,2,1)*w[:,None,:]
        delta=np.linalg.solve(jt@jac+np.eye(4)*.001,jt@residual[:,:,None])[:,:,0]
        params+=np.clip(delta,[-6.,-6.,-6.,-.14],[6.,6.,6.,.14])
        params[:,2]=np.clip(params[:,2],70.,102.)
        params[:,3]=np.clip(params[:,3],-.75,.75)
    uv=project(params)
    rms=np.sqrt(np.mean(((uv@directions).max(axis=1)-observed)**2,axis=1))
    best=int(np.argmin(rms))
    ambiguous=(rms<=rms[best]+.35)&(np.abs(params[:,3]-params[best,3])>np.deg2rad(6.))
    if (not np.isfinite(rms).all() or rms[best]>2.6 or ambiguous.any()
            or not 70.<params[best,2]<102. or abs(params[best,3])>=.75):
        return None
    return uv[best],float(rms[best])


def _observed_cube_edges(frame,box,mask,uv):
    """Check the internal fold and the floor against independent pixel samples."""
    x,y,w,h=(int(box[key]) for key in ('x','y','width','height'))
    crop=frame[y:y+h,x:x+w]
    local=uv-[x,y]
    # A grid line can have high local contrast. A fold must extend across
    # the face at the depth and slope implied by the outer silhouette.
    lab=cv2.cvtColor(cv2.GaussianBlur(crop,(5,5),0),cv2.COLOR_BGR2LAB).astype(np.float32)
    left,right=local[[0,3]]
    if right[0]-left[0]<.50*w:
        return None
    samples=left+np.linspace(.10,.90,33)[:,None]*(right-left)
    offsets=np.arange(-max(4,round(.08*h)),max(4,round(.08*h))+1)
    xs,ys=np.rint(samples).astype(int).T
    rows=ys+offsets[:,None]
    if xs.min()<0 or xs.max()>=w or rows.min()<5 or rows.max()>=h-5:
        return None
    delta=sum(lab[rows-j,xs]-lab[rows+j,xs] for j in (2,3,4))/3.
    strength=np.linalg.norm(np.median(delta,axis=1),axis=1)
    score=strength-.18*np.abs(offsets)
    best=int(np.argmax(score))
    # Only the measured, colour-supported lower edge can supply floor position.
    l,r=local[[4,7]]
    if r[0]-l[0]<.48*w:
        return None
    cols=np.rint(np.linspace(l[0]+.06*(r[0]-l[0]),r[0]-.06*(r[0]-l[0]),37)).astype(int)
    if cols.min()<0 or cols.max()>=w:
        return None
    yy=h-1-np.argmax(mask[::-1,cols],axis=0)
    expected=l[1]+(r[1]-l[1])*(cols-l[0])/(r[0]-l[0])
    good=(np.abs(yy-expected)<=max(5.,.045*h))&(mask[yy,cols]!=0)&(mask[np.maximum(0,yy-3),cols]!=0)
    if good.sum()<26:
        return None
    line=np.polyfit(cols[good],yy[good]+.5,1)
    err=np.median(np.abs(np.polyval(line,cols[good])-yy[good]-.5))
    edge=np.column_stack(([l[0],r[0]],np.polyval(line,[l[0],r[0]])))+[x,y]
    if (err>1.5 or strength[best]<1. or
            strength[best]-np.median(strength)<1. or
            abs(np.median(yy[good]-expected[good]))>4.):
        return None
    top=uv[:4].copy()
    top[[0,3],1]+=offsets[best]
    return top,edge



def warehouse_joint_edges(frame,box,camera,tilt):
    """Independent, local fallback for one unobstructed cube in a pick view."""
    if (not 611<=tilt<=646 or not isinstance(frame,np.ndarray)
            or any(box.get(k) for k in ('clipped','partitioned','occluded','unresolved','split'))
            or not all(k in box for k in ('x','y','width','height','cx','bottom'))
            or not camera or 'intrinsics' not in camera or 'distortion' not in camera):
        return None
    x,y,w,h=(box[k] for k in ('x','y','width','height'))
    if min(w,h)<55 or min(x,y)<3 or x+w>=frame.shape[1]-2 or y+h>=frame.shape[0]-2:
        return None
    outline=_cube_mask(frame,box)
    if outline is None:
        return None
    mask,hull=outline
    try:
        fit=_fit_cube_envelope(hull,box,camera,tilt)
        if fit is None:
            return None
        uv,rms=fit
        observed=_observed_cube_edges(frame,box,mask,uv)
        if observed is None:
            return None
        top,edge=observed
        result=dict(top_corners_px=top.tolist(),floor_edge_px=edge.tolist(),outline_rms_px=rms)
        yaw=warehouse_top_yaw(result,camera,tilt)
        xy=warehouse_planar_points(edge,camera,tilt)
        direction=xy[1]-xy[0]
        bearing=math.atan2(direction[1],direction[0])
        if yaw is None or abs(yaw-math.degrees(bearing))>4.:
            return None
        return result
    except (ValueError,cv2.error,np.linalg.LinAlgError):
        return None


def warehouse_top_face(frame,box,camera,tilt):
    top=top_face(frame,box)
    if top is not None:
        return top
    return warehouse_joint_edges(frame,box,camera,tilt)


def warehouse_yaw(a,b,camera,tilt=618):
    top=warehouse_top_face(a,b,camera,tilt)
    if top is not None:
        yaw=warehouse_top_yaw(top,camera,tilt)
        if yaw is not None:
            return yaw
    try:
        from placement_wall_check import _front_top
        h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
        mask=(((h<11)|(h>=171))&(s>=103)&(v>=56))
        return warehouse_top_yaw(_front_top(a,mask,b),camera,tilt)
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
    if error>WAREHOUSE_CUBE_REPROJECTION_MAX_PX or rotation[2,2]<.50:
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


def warehouse_floor_front(a,b,camera,tilt,yaw,wide_yaw=False,*,diagnostics=None):
    """Find the lower edge of the front face, excluding the receding side."""
    if b['clipped'] or (yaw is None and not wide_yaw) or (yaw is not None and abs(yaw)>(43. if wide_yaw else WAREHOUSE_CUBE_YAW_MAX_DEG)):
        if diagnostics is not None:
            yaw_limit=43. if wide_yaw else WAREHOUSE_CUBE_YAW_MAX_DEG
            diagnostics.update(reason='floor_search_outside_window',clipped=b['clipped'],actual_yaw_deg=yaw,
                               limit_yaw_deg=yaw_limit,excess_yaw_deg=None if yaw is None else max(0.,abs(yaw)-yaw_limit))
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
        if diagnostics is not None:
            diagnostics.update(reason='floor_lower_edge_points_insufficient',actual_points=len(points),
                               minimum_points=20,missing_points=20-len(points))
        return None
    xy=warehouse_planar_points(points,camera,tilt)
    x,y=xy.T
    # With yaw, the silhouette can have two differently sloped segments.
    # Look for the long, nearly transverse face rather than fitting both.
    best=None
    nearest=None
    nearest_span=None
    nearest_yaw=None
    absolute_yaw_limit=43. if wide_yaw else 24.
    for i in range(len(x)-1):
        for j in range(i+1,len(x)):
            dx=x[j]-x[i]
            if not 14.<=dx<=30.:
                if diagnostics is not None:
                    measurement=(float(max(14.-dx,dx-30.)),float(dx))
                    nearest_span=measurement if nearest_span is None else min(nearest_span,measurement)
                continue
            slope=(y[j]-y[i])/dx
            turn=math.degrees(math.atan(slope))
            if (yaw is not None and abs(turn-yaw)>15.) or abs(turn)>absolute_yaw_limit:
                if diagnostics is not None:
                    yaw_delta=None if yaw is None else abs(turn-yaw)
                    excess=max(abs(turn)-absolute_yaw_limit,(yaw_delta or 0.)-15.)
                    if nearest_yaw is None or excess<nearest_yaw[0]:
                        nearest_yaw=(excess,turn,yaw_delta)
                continue
            mask=np.abs(y-(y[i]+slope*(x-x[i])))<=.8
            indices=np.flatnonzero(mask)
            if diagnostics is not None and len(indices):
                span=float(x[indices[-1]]-x[indices[0]])
                fill=len(indices)/float(indices[-1]-indices[0]+1)
                rank=(int(len(indices)>=18)+int(span>=20.)+int(fill>=.86),len(indices),span,fill)
                if nearest is None or rank>nearest:
                    nearest=rank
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
        if diagnostics is not None:
            diagnostics.update(reason='floor_line_fit_failed',actual_sample_columns=len(points),
                               min_line_samples=18,min_line_span_mm=20.,min_line_density=.86,
                               segment_width_limits_mm=[14.,30.],yaw_delta_limit_deg=15.,
                               absolute_yaw_limit_deg=absolute_yaw_limit)
            if nearest is not None:
                _,samples,span,density=nearest
                diagnostics.update(actual_line_samples=samples,missing_line_samples=max(0,18-samples),
                                   actual_line_span_mm=span,line_span_shortfall_mm=max(0.,20.-span),
                                   actual_line_density=density,line_density_shortfall=max(0.,.86-density))
            elif nearest_yaw is not None:
                excess,turn,yaw_delta=nearest_yaw
                diagnostics.update(reason='floor_line_search_yaw_outside_limit',actual_yaw_deg=turn,
                                   reference_yaw_deg=yaw,yaw_delta_deg=yaw_delta,yaw_excess_deg=excess)
            elif nearest_span is not None:
                excess,span=nearest_span
                diagnostics.update(reason='floor_line_search_span_outside_limit',actual_segment_span_mm=span,
                                   segment_span_excess_mm=excess)
        return None
    chosen=best[1]
    xx=x[chosen]
    slope,intercept=np.polyfit(xx,y[chosen],1)
    width=np.ptp(xx)*math.hypot(1.,slope)
    if not 20.<=width<=34.:
        if diagnostics is not None:
            diagnostics.update(reason='floor_line_width_outside_limit',actual_width_mm=float(width),
                               width_limits_mm=[20.,34.],excess_mm=float(max(20.-width,width-34.)))
        return None
    middle=(xx[0]+xx[-1])*.5
    return np.array([middle,slope*middle+intercept]),math.atan(slope)


def warehouse_jaw_pixels(a,b,tilt,jaw_tick,probe=False,mid_near=False,*,min_bottom=205,diagnostics=None):
    """Locate both independently visible jaw fasteners in the current view."""
    if not ((436 if probe else 465)<=jaw_tick<=WAREHOUSE_MAX_OPEN_TICK and 611<=tilt<=(646 if mid_near else 627) and
            not b['clipped'] and warehouse_cube_in_view(b['cx']) and min_bottom<=b['bottom']<=(352 if mid_near else 282)):
        if diagnostics is not None:
            diagnostics.update(reason='search_window_out_of_range',center_limits_px=[WAREHOUSE_CUBE_MIN_X_PX,WAREHOUSE_CUBE_MAX_X_PX],jaw_tick=jaw_tick,tilt=tilt,
                               clipped=b['clipped'],center_px=b['cx'],bottom_px=b['bottom'],
                               bottom_limits_px=[float(min_bottom),352 if mid_near else 282])
        return None
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    cx=int(round(b['cx']))
    top=max(30,b['bottom']-int((.93 if mid_near else .77)*b['height']))
    bot=min(350,b['bottom']-int(.08*b['height']))
    if bot-top<19:
        if diagnostics is not None:
            diagnostics.update(reason='search_window_too_short',window_height_px=bot-top,minimum_px=19)
        return None
    extent=131 if mid_near else 112
    ranges=((cx-extent,cx-35),(cx+33,cx+extent)) if probe else (
        (cx-extent,cx-44),(cx+42,cx+extent))
    matches=None
    variants=(False,True,'near','near_low') if mid_near else (False,True)
    if mid_near and 611<=tilt<=646:
        variants=('high_tilt',)+variants
    rejected={}
    for alternate in variants:
        pair=[]
        for side,(template,(left,right)) in enumerate(zip(_open_tip_templates(alternate),ranges)):
            scores=cv2.matchTemplate(gray[top:bot,left:right],template,cv2.TM_CCOEFF_NORMED)
            _,score,_,(x,y)=cv2.minMaxLoc(scores)
            scores[max(0,y-6):y+7,max(0,x-7):x+8]=-1.
            minimum=WAREHOUSE_LEFT_TIP_MIN_SCORE if side==0 else (
                .74 if alternate=='high_tilt' else (.72 if alternate is True else .66))
            margin=score-cv2.minMaxLoc(scores)[1] if score>=minimum else None
            if score<minimum or margin<WAREHOUSE_TIP_MIN_LEAD:
                if diagnostics is not None:
                    rejected[str(alternate)]=dict(reason='template_score_low' if margin is None else 'template_match_ambiguous',
                                                   side=('left','right')[side],score=round(score,3),minimum=minimum,
                                                   lead=None if margin is None else round(margin,3),minimum_lead=WAREHOUSE_TIP_MIN_LEAD)
                break
            px,py=left+x+9,top+y+9
            # A mask edge can match the template while its center is blank.
            if side==0 and np.ptp(gray[py-2:py+3,px-2:px+3])==0:
                if diagnostics is not None:
                    rejected[str(alternate)]=dict(reason='blank_tip_center',side='left',pixel=(px,py),
                                                  center_contrast=0,score=round(score,3),minimum=minimum)
                break
            pair.append((px,py))
        if len(pair)==2:
            (lx,ly),(rx,ry)=pair
            limit=(191 if mid_near else 175)+max(0.,jaw_tick-481)*.88
            if ((96 if probe else 113)<=rx-lx<=limit and abs(ly-ry)<=7. and
                    abs((lx+rx)*.5-cx)<=WAREHOUSE_JAW_CENTER_LIMIT_PX):
                matches=pair
                break
            if diagnostics is not None:
                rejected[str(alternate)]=dict(reason='template_pair_geometry',tips=pair,span_px=rx-lx,
                                               height_difference_px=abs(ly-ry),center_error_px=abs((lx+rx)*.5-cx),
                                               span_limits_px=[96 if probe else 113,limit],
                                               center_limit_px=WAREHOUSE_JAW_CENTER_LIMIT_PX)
    if matches is None and diagnostics is not None:
        diagnostics.update(reason='no_template_pair',templates=rejected)
    return matches


def warehouse_paired_fasteners(frame, box, tilt, tick, probe=False,*,min_bottom=205,diagnostics=None):
    """Resolve comparable matches by testing both ends as one physical pair."""
    if (not (436 if probe else 465)<=tick<=WAREHOUSE_MAX_OPEN_TICK or not 611<=tilt<=646 or
            box['clipped'] or not warehouse_cube_in_view(box['cx']) or not min_bottom<=box['bottom']<=352):
        if diagnostics is not None:
            diagnostics.update(reason='search_window_out_of_range',center_limits_px=[WAREHOUSE_CUBE_MIN_X_PX,WAREHOUSE_CUBE_MAX_X_PX],jaw_tick=tick,tilt=tilt,
                               clipped=box['clipped'],center_px=box['cx'],bottom_px=box['bottom'],
                               bottom_limits_px=[float(min_bottom),352])
        return None
    mono=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    mid=int(round(box['cx']))
    # Reflections on upper linkage screws often match a tip template. Real
    # tips near a cube side are in its body band, on opposite sides.
    top=max(28,int(box['y']+.31*box['height']))
    bottom=min(355,int(box['bottom']-.055*box['height']))
    if bottom-top<20:
        if diagnostics is not None:
            diagnostics.update(reason='search_window_too_short',window_height_px=bottom-top,minimum_px=20)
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
            if ((99 if probe else 114)<=dx<=187+max(0.,tick-481)*.86 and dy<=5
                    and off<=WAREHOUSE_JAW_CENTER_LIMIT_PX and max(ls,rs)>=.79):
                candidates.append((.55*min(ls,rs)+.45*max(ls,rs)-.013*dy-.003*off,left,right))
    candidates.sort(reverse=True)
    if not candidates:
        if diagnostics is not None:
            diagnostics.update(reason='no_pair_matches_geometry' if all(sides) else 'tip_candidates_missing',
                               candidates_per_side=[len(s) for s in sides],span_limits_px=[99 if probe else 114,
                               187+max(0.,tick-481)*.86],height_difference_limit_px=5,
                               center_limit_px=WAREHOUSE_JAW_CENTER_LIMIT_PX)
        return None
    score,left,right=candidates[0]
    if any(score-s<.045 and any(max(abs(u-v) for u,v in zip(p,q))>6.
                                 for p,q in ((a,left),(b,right))) for s,a,b in candidates[1:]):
        if diagnostics is not None:
            diagnostics.update(reason='pair_match_ambiguous',pair_count=len(candidates),
                               top_pairs=[[round(s,3),a,b] for s,a,b in candidates[:3]],minimum_lead=.045)
        return None
    return [left,right]


def jaw_spacing_mm(jaw_tick):
    return 47.+(jaw_tick-474)*WAREHOUSE_JAW_MM_PER_TICK


def warehouse_jaw_contour(frame,box,tilt,tick,probe,minimum,detail,camera=None):
    row=None
    if camera is not None:
        row=float(projected_tilt_pixels(np.float64([[330.,228.]]),camera,625,tilt)[0,1])
    return jaw_contour.estimate_pair(frame,box,tilt,tick,jaw_spacing_mm(tick),probe=probe,
                                     min_bottom=minimum,diagnostics=detail,projected_row=row)


def warehouse_jaw_points(matches,camera,tilt,jaw_tick,*,diagnostics=None):
    """Recover both metric fasteners using their measured aperture, not floor height."""
    if matches is None or np.asarray(matches).shape!=(2,2) or not 436<=jaw_tick<=WAREHOUSE_MAX_OPEN_TICK:
        if diagnostics is not None:
            diagnostics.update(reason='jaw_rays_input_invalid',tip_pixels=matches,
                               jaw_tick=jaw_tick,jaw_tick_limits=[436,WAREHOUSE_MAX_OPEN_TICK])
        return None
    k=np.asarray(camera['intrinsics'],float)
    d=np.asarray(camera['distortion'],float)
    uv=cv2.undistortPoints(np.asarray(matches,float).reshape(-1,1,2),k,d).reshape(-1,2)
    rays=np.c_[uv,np.ones(2)]@warehouse_basis(tilt)
    # 47 mm between screws at tick 474, with measured empty openings
    # at 436 and 475. The wide approach uses a short extrapolation;
    # final contact is always remeasured in the original aperture band.
    spacing=jaw_spacing_mm(jaw_tick)
    system=np.column_stack((-rays[0],rays[1]))
    scale=np.linalg.lstsq(system,[spacing,0.,0.],rcond=-1.)[0]
    if np.min(scale)<=0.:
        if diagnostics is not None:
            diagnostics.update(reason='jaw_rays_behind_camera',ray_distances_mm=scale.tolist())
        return None
    residual=float(np.linalg.norm(system@scale-[spacing,0.,0.]))
    if residual>WAREHOUSE_JAW_SPAN_RESIDUAL_MM:
        if diagnostics is not None:
            diagnostics.update(reason='jaw_span_fit_residual',span_mm=float(spacing),
                               residual_mm=round(residual,3),limit_mm=WAREHOUSE_JAW_SPAN_RESIDUAL_MM)
        return None
    return rays*scale[:,None],spacing-8.


def warehouse_open_midface(a,b,camera,tilt,jaw_tick,yaw,wide_yaw=False,probe=False,
                           mid_near=False):
    """Legacy floor-relative measurement, also used for deliberate squaring."""
    if not (611<=tilt<=627 and (wide_yaw or (yaw is not None and abs(yaw)<=WAREHOUSE_CUBE_YAW_MAX_DEG))):
        return None
    if not mid_near and b['bottom']>282:
        return None
    detail={}
    outline=warehouse_jaw_contour(a,b,tilt,jaw_tick,probe,205,detail,camera)
    if outline is None:
        return None
    matches=(outline if detail.get('method')=='yellow_cover' else
             jaw_contour.refine(outline,warehouse_jaw_pixels(a,b,tilt,jaw_tick,probe,mid_near),detail))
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
                fasteners_px=matches,jaw_contour=detail,cx=float(b['cx']),bottom=float(b['bottom']))


def _check_near_cube_depth(depth_error):
    if depth_error>NEAR_CUBE_DEPTH_ERROR_MAX_MM:
        raise ValueError('Near cube depth residual {:.3f}mm exceeds {:.1f}mm'.format(
            depth_error,NEAR_CUBE_DEPTH_ERROR_MAX_MM))


def _check_near_cube_fit(rms,bottom_px,apparent_error,depth_error,yaw):
    if rms>NEAR_CUBE_OUTLINE_RMS_MAX_PX or apparent_error>6.0 or abs(yaw)>WAREHOUSE_CUBE_YAW_MAX_DEG:
        raise ValueError('Cube outline RMS {:.3f}px (max {:.1f}px), bottom residual {:.1f}px, '
                         'apparent error {:.3f}mm (max 6mm), depth residual {:.3f}mm, '
                         'yaw {:.2f}deg (max +/-{:.1f}deg)'.format(
                             rms,NEAR_CUBE_OUTLINE_RMS_MAX_PX,bottom_px,apparent_error,depth_error,yaw,WAREHOUSE_CUBE_YAW_MAX_DEG))
    _check_near_cube_depth(depth_error)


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
    _check_near_cube_fit(score[idx],bottom[idx],apparent_error,depth_error,yaw)
    return yaw,max(depth_error,apparent_error)


def near_cube_floor(a,b,camera,tilt):
    """Check complete lower silhouette against the metric 30 mm top face."""
    if b['clipped'] or b['bottom']>352 or not warehouse_pick_centered(b['cx']):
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
