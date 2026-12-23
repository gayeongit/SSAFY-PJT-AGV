"""Verify gripper contact in the cube's own coordinate system."""

from itertools import combinations
from copy import copy
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import jaw_contour

from cube_instances import _red_mask
from loading_vision import warehouse_top_face, WAREHOUSE_CUBE_REPROJECTION_MAX_PX, WAREHOUSE_CUBE_YAW_MAX_DEG
from loading_vision import (warehouse_cube_in_view, WAREHOUSE_PICK_TOLERANCE_PX, projected_tilt_pixels, top_face, warehouse_basis, warehouse_cube_profile,
                            warehouse_floor_front, warehouse_yaw,
                            jaw_spacing_mm, warehouse_jaw_contour, warehouse_jaw_pixels, warehouse_jaw_points, warehouse_paired_fasteners,
                            warehouse_planar_points, WAREHOUSE_JAW_MM_PER_TICK, WAREHOUSE_MAX_OPEN_TICK,
                            WAREHOUSE_JAW_CENTER_LIMIT_PX, WAREHOUSE_PROBE_NARROWING_TICKS)

# Measured closed-axis reference in the local warehouse floor calibration.
WAREHOUSE_PROBE_CENTER_X_MM = 16.25
# Shared per-axis tolerance for warehouse grip targets and visual rechecks.
# Frame jitter, opposing jaw tilt and physical edge clearance are independent.
GRIP_POSITION_LIMIT_MM = 6.0
# Same cube, previous floor edge vs. current floor edge during grip verification.
FLOOR_RECHECK_POSITION_LIMIT_MM = 10.0
FLOOR_BOX_CENTER_LIMIT_PX = 20.0
FLOOR_BOX_EDGE_LIMIT_PX = 10.0
FLOOR_RECHECK_YAW_LIMIT_DEG = 10.0
CUBE_FACE_ABSOLUTE_YAW_LIMIT_DEG = WAREHOUSE_CUBE_YAW_MAX_DEG
NEAR_PAIRED_LATERAL_MM = 4.0
OPEN_SIDE_CLEARANCE_MM = 0.1
STALL_FACE_LIMIT_MM = 20.0
CONTACT_TRIM_CLEARANCE_MM = 0.1
# Choosing a stationary near-cube width probe over chassis realignment
# requires spare room after narrowing. This is separate from open entry.
NEAR_PROBE_CLEARANCE_MM = 0.3
LINKAGE_MIN_FEATURES = 4
LINKAGE_MIN_INLIER_RATIO = .60
JAW_TIP_COLOR_MAX = .80


def right_jaw_ruler_report(calibration, observation, pose):
    """Read the ruler fit from the warehouse-frame screw height, not pixels."""
    if not calibration or not observation.get('floor_relative') or 'jaw_ends_mm' not in observation:
        return None
    pan,shoulder,elbow,jaw,tilt=pose
    if jaw!=calibration['jaw_tick']:
        return None
    taught=(pan in calibration.get('observed_pan_ticks',[calibration['pan_tick']])
            and tilt==calibration['tilt_tick'])
    view=calibration.get('warehouse_reacquired_view',{})
    # floor_jaw_observation has already transformed the two image rays
    # using the live tilt. Warehouse pan is a rotation about the vertical,
    # not another adjustment to that measured vertical component.
    reprojected=(bool(view) and view['pan_ticks'][0]<=pan<=view['pan_ticks'][1]
                 and view['tilt_ticks'][0]<=tilt<=view['tilt_ticks'][1]
                 and abs(observation.get('yaw_deg',float('inf')))<=8.5 and observation.get('open_clearance_mm',0.)>=1.3)
    if not (taught or reprojected):
        return None
    original_elbow=calibration['elbow_ticks']
    direct=taught and original_elbow[0]<=elbow<=original_elbow[1]
    elbow_range=original_elbow if direct or not reprojected else view['elbow_ticks']
    result=dict(id=calibration['id'],mode='observation_only',pose=pose,
                view='ruler_view' if direct else 'reacquired_warehouse_view')
    if not (calibration['shoulder_ticks'][0]<=shoulder<=calibration['shoulder_ticks'][1]
            and elbow_range[0]<=elbow<=elbow_range[1]):
        return dict(result,status='outside_measured_joint_range')
    raw=86.81-float(observation['jaw_ends_mm'][1][2])
    samples=calibration['samples']
    x=np.asarray([s['raw_screw_mm'] for s in samples],float)
    lo,hi=float(np.min(x)),float(np.max(x))
    result.update(raw_right_screw_mm=round(raw,3) if np.isfinite(raw) else None,raw_screw_range_mm=[lo,hi])
    # Small projection noise near a measured endpoint can use that endpoint;
    # never extrapolate the ruler fit itself beyond the measured heights.
    margin=.002 if direct else view.get('raw_endpoint_margin_mm',.002)
    if not np.isfinite(raw) or raw<lo-margin or raw>hi+margin:
        return dict(result,status='outside_measured_height_range')
    result['raw_endpoint_clamped']=not lo<=raw<=hi
    raw=min(hi,max(lo,raw))
    design=np.column_stack((x,np.ones(len(samples))))
    values=np.asarray([[r['ruler_screw_mm'],r['ruler_contact_mm']] for r in samples],float)
    fit=np.linalg.lstsq(design,values,rcond=-1.)[0]
    screw,contact=np.dot([raw,1.],fit)
    result.update(status='estimate',
                  estimated_right_screw_mm=round(float(screw),2),
                  estimated_right_contact_mm=round(float(contact),2),
                  max_ruler_fit_residual_mm=np.round(np.max(np.abs(design@fit-values),axis=0),2).tolist(),
                  measured_contact_range_mm=[float(np.min(values[:,1])),float(np.max(values[:,1]))])
    return result


def ruler_grip_observation(calibration, observation, pose, *, opened=None):
    """Replace only the common-mode height error and retain both raw tip heights."""
    if not calibration or not observation.get('floor_relative'):
        return observation,None
    raw=observation['height_mm']
    if len(raw)!=2 or not np.all(np.isfinite(raw)):
        return observation,None
    if opened is not None:
        base=opened.get('ruler_height_control')
        if (not observation.get('paired_aperture') or base is None or base['id']!=calibration['id']
                or max(abs(pose[i]-base['open_pose'][i]) for i in (0,1,2,4))>1):
            return observation,None
        report=None
        shift,target=base['common_shift_mm'],base['target_contact_mm']
        opened_pose=base['open_pose']
    else:
        report=right_jaw_ruler_report(calibration,observation,pose)
        if report is None or report['status']!='estimate':
            return observation,report
        target=float(calibration['preferred_contact_mm'])
        shift=target-report['estimated_right_contact_mm']-raw[1]
        opened_pose=pose
    heights=[float(h)+shift for h in raw]
    meta=dict(id=calibration['id'],target_contact_mm=target,common_shift_mm=shift,open_pose=opened_pose,
              raw_height_error_mm=list(raw),corrected_height_error_mm=heights)
    if report is not None:
        report=dict(report,mode='grip_height',**{k:meta[k] for k in
                    ('target_contact_mm','common_shift_mm','raw_height_error_mm','corrected_height_error_mm')})
    return dict(observation,height_mm=heights,bottom=float(np.mean(heights)),ruler_height_control=meta),report


def ruler_grip_probe_ready(observation):
    """An approved height still needs both visible faces near their centers."""
    o=observation
    return (bool(o.get('ruler_height_control')) and extended_grip_probe_candidate(o)
            and abs(o['height_mm'][1])<=2.1 and np.ptp(o['height_mm'])<=1.8
            and max(np.hypot(o['depth_mm'],o['height_mm']))<=5.
            and abs(o['lateral_mm'])<=1.5 and abs(o['yaw_deg'])<=8.5
            and o['open_clearance_mm']>=1.5)


def pose(corners, camera, tilt, max_yaw=WAREHOUSE_CUBE_YAW_MAX_DEG):
    fit=warehouse_cube_profile(corners,camera,tilt,top_visible=True)
    if fit is None or fit['rms_px']>WAREHOUSE_CUBE_REPROJECTION_MAX_PX or fit['tilt_deg']>9. or abs(fit['yaw_deg'])>max_yaw:
        return None
    return fit


def _face_from_outline(red, box, front, back, camera, tilt):
    """Refine a coarse top quad using the actual side and base silhouettes."""
    left=int(box['x']);right=left+int(box['width']);bottom=int(box['bottom'])
    y0=int(round(np.mean(front[:,1])))
    rows=[]
    for y in range(y0+9,bottom-11):
        xs=np.flatnonzero(red[y,left:right])+left
        if .72*box['width']<=len(xs)<=box['width'] and np.max(np.diff(xs))<=4:
            rows.append((y,xs[0],xs[-1]))
    if len(rows)<21:
        return None
    y,x0,x1=np.float64(rows).T
    side=[]
    for x in (x0,x1):
        f=np.polyfit(y,x,1)
        good=np.abs(x-np.polyval(f,y))<=2.3
        if good.sum()<17:
            return None
        f=np.polyfit(y[good],x[good],1)
        if abs(f[0])>.3:
            return None
        side.append(f)
    xx=np.arange(int(np.percentile(x0,95)+6),int(np.percentile(x1,5)-5))
    if len(xx)<37:
        return None
    yy=[]
    for x in xx:
        rr=np.flatnonzero(red[bottom-17:bottom+3,x])+bottom-17
        if len(rr)>=7 and rr[-1]<=bottom:
            yy.append((x,rr[-1]+.5))
    if len(yy)<.8*len(xx):
        return None
    x,y=np.asarray(yy).T
    end=np.polyfit(x,y,1)
    crease=np.polyfit(front[:,0],front[:,1],1)
    if abs(end[0])>.20 or abs(crease[0])>.25:
        return None
    def cross(xline,yline):
        a,b=xline;c,d=yline
        x=(a*d+b)/(1-a*c)
        return x,c*x+d
    base=[cross(side[1],end),cross(side[0],end)]
    best=None
    # The top side may include antialiased pixels and specular highlights;
    # adjust only within a small band of the contrast-backed top quad.
    for front_dy in (-3.,0.,3.):
        f=crease+[0.,front_dy]
        upper=np.float64([cross(side[0],f),cross(side[1],f)])
        if np.max(np.linalg.norm(upper-front,axis=1))>11.:
            continue
        for pad in (-5.,-2.5,0.,2.5,5.):
            for rear_dy in (-3.,0.,3.):
                rear=back+[[pad,rear_dy],[-pad,rear_dy]]
                uv=np.float64([*upper,*base,*rear])
                fit=pose(uv,camera,tilt)
                if fit is None:
                    continue
                score=fit['rms_px']+.033*(abs(pad)+abs(rear_dy)+abs(front_dy))
                if best is None or score<best[0]:
                    best=score,uv,fit
    return None if best is None else best[1:]


def landmarks(frame, box, camera, tilt):
    """Fit both the top and the visible front-bottom edge of the same cube."""
    top=warehouse_top_face(frame,box,camera,tilt)
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    h,s,v=cv2.split(hsv)
    red=((h<11)|(h>=171))&(s>=100)&(v>=54)
    if top is None:
        from placement_wall_check import _front_top
        try:
            top=_front_top(frame,red,box)
        except (ValueError,IndexError):
            return None
    top=np.asarray(top['top_corners_px'],float)
    try:
        xy=warehouse_planar_points(top,camera,tilt,30.)
    except ValueError:
        return None
    yy=np.argsort(xy[:,1]);far=yy[:2][np.argsort(xy[yy[:2],0])]
    near=yy[2:][np.argsort(xy[yy[2:],0])]
    if np.ptp(top[near,0])<.68*box['width']:
        return None
    world=np.float64([[-15,0,-30],[15,0,-30],[-15,-30,-30],[15,-30,-30]])
    k=np.asarray(camera['intrinsics'],float);d=np.asarray(camera['distortion'],float)
    bottom=np.float64([[15,0,0],[-15,0,0]])
    try:
        sols=cv2.solvePnPGeneric(world,top[np.r_[near,far]],k,d,flags=cv2.SOLVEPNP_IPPE)
        found,rs,ts=sols[:3]
    except (AttributeError,cv2.error,ValueError):
        return _face_from_outline(red,box,top[near],top[far],camera,tilt)
    if not found:
        return _face_from_outline(red,box,top[near],top[far],camera,tilt)
    candidate=[]
    for r,t in zip(rs,ts):
        R=warehouse_basis(tilt).T@cv2.Rodrigues(r)[0]
        if t.ravel()[2]<30. or R[2,2]<.94:
            continue
        right,left=cv2.projectPoints(bottom,r,t,k,d)[0].reshape(2,2)
        width=right[0]-left[0]
        if not .55*box['width']<=width<=1.22*box['width']:
            continue
        if np.max(np.abs([left[1]-box['bottom'],right[1]-box['bottom']]))>22.:
            continue
        xx=np.rint(np.linspace(left[0]+.18*width,right[0]-.18*width,25)).astype(int)
        if min(xx)<3 or max(xx)>=red.shape[1]-3:
            continue
        v=[]
        for x in xx:
            f=(x-left[0])/width
            ey=int(round(left[1]*(1-f)+right[1]*f))
            if not 13<=ey<red.shape[0]-15:
                continue
            idx=np.flatnonzero(red[ey-12:ey+13,x])+ey-12
            if len(idx)<8 or idx[-1]>=ey+11 or not red[idx[-1]-3:idx[-1]+1,x].all():
                continue
            v.append((x,idx[-1]+.5))
        if len(v)<20:
            continue
        x,y=np.asarray(v).T
        slope,b=np.polyfit(x,y,1)
        if abs(slope)>.16 or np.median(np.abs(y-x*slope-b))>1.5:
            continue
        rs=(right[0],float(right[0]*slope+b));ls=(left[0],float(left[0]*slope+b))
        marks=np.float64([*top[near],rs,ls,*top[far]])
        fit=pose(marks,camera,tilt)
        if fit is not None:
            candidate.append((fit['rms_px'],marks,fit))
    if not candidate:
        return _face_from_outline(red,box,top[near],top[far],camera,tilt)
    candidate.sort(key=lambda c:c[0])
    _,marks,fit=candidate[0]
    if any(np.linalg.norm(np.asarray(fit['body_center_mm'])-v[2]['body_center_mm'])>3.5
           for v in candidate[1:] if v[0]-candidate[0][0]<.8):
        return None
    return marks,fit



def contour_landmarks(frame, box, camera, tilt):
    """Re-anchor the exposed top corners and the measured bottom outline."""
    top=top_face(frame,box)
    if top is None or box['clipped']:
        return None
    uv=np.asarray(top['top_corners_px'],float)
    try:
        xy=warehouse_planar_points(uv,camera,tilt,30.)
    except ValueError:
        return None
    order=np.argsort(xy[:,1])
    back=order[:2][np.argsort(xy[order[:2],0])]
    front=order[2:][np.argsort(xy[order[2:],0])]
    x,y,w,h=(box[k] for k in ('x','y','width','height'))
    hue,sat,val=cv2.split(cv2.cvtColor(frame[y:y+h,x:x+w],cv2.COLOR_BGR2HSV))
    red=(((hue<11)|(hue>=171))&(sat>=100)&(val>=54)).astype('uint8')
    cs=cv2.findContours(red,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[-2]
    if not cs:
        return None
    c=max(cs,key=cv2.contourArea)
    hull=cv2.convexHull(c)
    if cv2.contourArea(c)<.90*cv2.contourArea(hull) or cv2.contourArea(c)<.46*w*h:
        return None
    edge=c.reshape(-1,2)+[x,y]
    # The near-left top corner is the visible fold between two faces;
    # the other three must be tied to the exterior silhouette.
    for i in (*back,front[1]):
        dist=np.linalg.norm(edge-uv[i],axis=1)
        key=int(np.argmin(dist))
        if dist[key]>8.:
            return None
        uv[i]=edge[key]
    K=np.asarray(camera['intrinsics'],float)
    D=np.asarray(camera['distortion'],float)
    B=warehouse_basis(tilt)
    rays=np.c_[cv2.undistortPoints(uv[:,None,:],K,D).reshape(-1,2),np.ones(4)]@B
    flat=rays[:,:2]/rays[:,2:]
    span=np.linalg.norm(flat-np.roll(flat,-1,axis=0),axis=1)
    if np.min(span)<.16 or np.max(span)>1.42*np.min(span):
        return None
    height=float(np.median(30./span))
    v0=np.c_[flat*height,np.ones(4)*(height+30.)]@B.T
    projected=cv2.projectPoints(v0,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)[front]
    poly=cv2.approxPolyDP(hull,1.8,True).reshape(-1,2)+[x,y]
    visible=[]
    for corner in projected:
        plausible=poly[poly[:,1]>=y+.67*h]
        if not len(plausible):
            return None
        dist=np.linalg.norm(plausible-corner,axis=1)
        k=int(np.argmin(dist))
        if dist[k]>max(9.,.10*w):
            return None
        visible.append(plausible[k].astype(float))
    lo,hi=visible
    horizontal=hi[0]-lo[0]
    if not .55*w<=horizontal<=1.02*w:
        return None
    cols=np.rint(np.linspace(lo[0]+.14*horizontal,hi[0]-.14*horizontal,25)).astype(int)
    rows=[]
    for col in cols:
        yy=np.flatnonzero(red[:,col-x])
        if len(yy)>=12 and red[yy[-1]-4:yy[-1]+1,col-x].all():
            rows.append((col,y+yy[-1]+.5))
    if len(rows)<21:
        return None
    cx,cy=np.asarray(rows).T
    p=np.polyfit(cx,cy,1)
    if (abs(p[0])>.28 or np.median(np.abs(cy-np.polyval(p,cx)))>1.4 or
            max(abs(v[1]-np.polyval(p,v[0])) for v in visible)>4.):
        return None
    visible=[[v[0],float(np.polyval(p,v[0]))] for v in visible]
    marks=np.float64([*uv[front],*visible[::-1],*uv[back]])
    fit=pose(marks,camera,tilt)
    return None if fit is None else (marks,fit)


def contact_offsets(fit, ends, inner_gap):
    """Return how far *each* jaw is from the middle of its matching side."""
    center=np.asarray(fit['body_center_mm'],float)
    R=np.asarray(fit['rotation'],float)
    local=(np.asarray(ends,float)-center)@R
    if local.shape!=(2,3) or not np.all(np.isfinite(local)) or local[0,0]>=0 or local[1,0]<=0:
        return None
    tip_pad=max(0.,(float(np.linalg.norm(ends[1]-ends[0]))-inner_gap)*.5)
    clearance=min(-15.-(local[0,0]+tip_pad),(local[1,0]-tip_pad)-15.)
    return dict(depth_mm=local[:,1].tolist(),height_mm=local[:,2].tolist(),
                lateral_mm=float(np.mean(local[:,0])),open_clearance_mm=float(clearance),
                yaw_deg=float(fit['yaw_deg']),tilt_deg=float(fit['tilt_deg']))


def foreground_floor_yaw(frame,foreground,box,camera,tilt):
    """Read a real front floor edge for raised-arm yaw alignment only."""
    if (box.get('occluded') or box['clipped'] or box.get('unresolved') or
            (box.get('partitioned') and not box.get('rim_supported'))):
        return None
    from cube_instances import _red_mask
    red=_red_mask(foreground)
    raw=_red_mask(frame)
    x,y,w,h=(box[k] for k in ('x','y','width','height'))
    crop=red[y:y+h,x:x+w]
    contours=cv2.findContours(crop,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return None
    co=max(contours,key=cv2.contourArea)
    poly=cv2.approxPolyDP(cv2.convexHull(co),3.7,True).reshape(-1,2)+[x,y]
    result=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        a,b=sorted((a,b),key=lambda pt:pt[0])
        dx,dy=b-a
        if (min(a[1],b[1])<y+.69*h or dx<.52*w or abs(dy)>.47*dx):
            continue
        cols=np.rint(np.linspace(a[0]+.10*dx,b[0]-.10*dx,29)).astype(int)
        yy=np.rint(a[1]+dy*(cols-a[0])/dx).astype(int)
        if yy.min()<5 or yy.max()>raw.shape[0]-7:
            continue
        colored=raw[yy-3,cols]!=0
        outside=raw[yy+4,cols]==0
        if np.mean(colored&outside)<.76:
            continue
        try:
            planar=warehouse_planar_points([a,b],camera,tilt)
        except ValueError:
            continue
        d=planar[1]-planar[0]
        if not 25.5<=np.linalg.norm(d)<=34.5:
            continue
        yaw=float(np.degrees(np.arctan2(d[1],d[0])))
        if 7.5<abs(yaw)<=24.:
            result.append(yaw)
    if len(result)==1:
        return result[0]
    if result or box.get('partitioned'):
        return None
    # A shadowed base can be cut short by a single hull approximation.
    # Use the taught near-pick front-edge fit, independently checked against
    # the direction measured from all four corners of the top face.
    direction=warehouse_yaw(frame,box,camera,tilt)
    if direction is None or not 7.5<abs(direction)<=24.:
        return None
    try:
        edge=warehouse_floor_front(frame,box,camera,tilt,direction,wide_yaw=True)
    except ValueError:
        return None
    if edge is not None:
        measured=float(np.degrees(edge[1]))
        if 7.5<abs(measured)<=24. and abs(direction-measured)<=5.:
            return measured
    return None


def isolated_face_landmarks(frame,box,camera,tilt):
    """Fit a slightly skewed, isolated cube using four top and two observed bottom corners."""
    if (box['clipped'] or box.get('partitioned') or box.get('unresolved') or
            box.get('occluded') or not 611<=tilt<=646 or not warehouse_cube_in_view(box['cx']) or
            not 245<=box['bottom']<=352):
        return None
    top=top_face(frame,box)
    if top is None:
        return None
    uv=np.float64(top['top_corners_px'])
    inferred=warehouse_yaw(frame,box,camera,tilt)
    if inferred is None or abs(inferred)>WAREHOUSE_CUBE_YAW_MAX_DEG:
        return None
    try:
        ft=warehouse_floor_front(frame,box,camera,tilt,inferred,wide_yaw=True)
        if ft is None or abs(np.degrees(ft[1])-inferred)>4.:
            return None
        xy=warehouse_planar_points(uv,camera,tilt,30.)
    except ValueError:
        return None
    order=np.argsort(xy[:,1])
    far=order[:2][np.argsort(xy[order[:2],0])]
    near=order[2:][np.argsort(xy[order[2:],0])]
    if np.ptp(uv[near,0])<.63*box['width']:
        return None
    from cube_instances import _red_mask
    red=_red_mask(frame)
    x,y,w,h=(box[k] for k in ('x','y','width','height'))
    contours=cv2.findContours(red[y:y+h,x:x+w],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return None
    co=max(contours,key=cv2.contourArea)
    hull=cv2.convexHull(co)
    if cv2.contourArea(co)<.89*cv2.contourArea(hull):
        return None
    poly=cv2.approxPolyDP(hull,2.3,True).reshape(-1,2)+[x,y]
    candidates=[]
    # A shallow bend on the printed edge can add a hull vertex halfway
    # along the face. Fit endpoints across it using the raw pixel test.
    for left,right in combinations(poly,2):
        left,right=sorted((left,right),key=lambda p:p[0])
        dx,dy=right-left
        if not .58*w<=dx<=w or min(left[1],right[1])<y+.70*h or abs(dy)>.38*dx:
            continue
        cols=np.rint(np.linspace(left[0]+.12*dx,right[0]-.12*dx,29)).astype(int)
        rows=np.rint(left[1]+dy*(cols-left[0])/dx).astype(int)
        if rows.max()>red.shape[0]-6 or rows.min()<5:
            continue
        if np.mean((red[rows-3,cols]!=0)&(red[rows+4,cols]==0))<.76:
            continue
        marks=np.float64([*uv[near],right,left,*uv[far]])
        fit=pose(marks,camera,tilt)
        if (fit is None or fit['tilt_deg']>7.5 or
                abs(fit['yaw_deg']-np.degrees(ft[1]))>4.):
            continue
        candidates.append((marks,dict(fit,isolated_faces=True)))
    if not candidates:
        return None
    candidates.sort(key=lambda item:item[1]['rms_px'])
    best=candidates[0]
    if any(np.linalg.norm(np.asarray(best[1]['body_center_mm'])-m[1]['body_center_mm'])>2.5
           for m in candidates[1:] if m[1]['rms_px']-best[1]['rms_px']<.7):
        return None
    return best


def centered(observation,isolated_faces=False,*,limit_mm=3.5):
    """Aim precisely on approach. A stopped trim uses the grip recheck limit."""
    if observation is None:
        return False
    o=observation
    stable_height=(o['tilt_deg']<=8. and max(abs(v) for v in o['height_mm'])<=limit_mm and
                   np.ptp(o['height_mm'])<=2.8)
    if not stable_height:
        return False
    offsets=o['depth_mm']
    if abs(o['lateral_mm'])<=2.8 and abs(o['yaw_deg'])<=9. and max(map(abs,offsets))<=limit_mm:
        return True
    # Across a 30 mm cube, a 15 degree yaw shifts the two contacts in
    # opposite directions by about 4 mm. Verify both measured contacts,
    # not the angle alone, with a stricter lateral and clearance check.
    floor_contacts=bool(o.get('floor_relative'))
    return (isolated_faces and abs(o['yaw_deg'])<=WAREHOUSE_CUBE_YAW_MAX_DEG
            and abs(o['lateral_mm'])<=(1.9 if floor_contacts else 1.5)
            and max(map(abs,offsets))<=(4.5 if floor_contacts else 4.25)
            and abs(np.mean(offsets))<=1.1
            and o['open_clearance_mm']>=(.75 if floor_contacts else .5))


def open_lateral_realign_candidate(observation, *, lateral_limit_mm):
    """The grasp is still open. Recover small lateral errors without closing."""
    d=observation['depth_mm']
    h=observation['height_mm']
    return (observation.get('floor_relative') and lateral_limit_mm<abs(observation['lateral_mm'])<=3.2
            and observation['open_clearance_mm']>=1.35 and abs(observation['yaw_deg'])<=10.5
            and (max(map(abs,(*d,*h)))<=5. or
                 (max(map(abs,d))<=6.2 and max(map(abs,h))<=2.8
                  and abs(float(np.mean(d)))<=3.6)))


def stationary_lateral_trim_allowed(o, *, clearance_mm, lateral_mm):
    """Keep a marginal lateral miss in place while correcting depth/height."""
    return (o.get('floor_relative') and 'jaw_ends_mm' in o
            and len(o['depth_mm'])==len(o['height_mm'])==2
            and np.all(np.isfinite([*o['depth_mm'],*o['height_mm'],o['lateral_mm'],
                                    o['yaw_deg'],o['tilt_deg'],o['open_clearance_mm']]))
            and 1.9<abs(o['lateral_mm'])<=lateral_mm
            and o['open_clearance_mm']>=max(1.3,clearance_mm)
            and max(map(abs,o['depth_mm']))<=7. and max(map(abs,o['height_mm']))<=10.5
            and np.ptp(o['height_mm'])<=2.3 and abs(o['yaw_deg'])<=8.5 and abs(o['tilt_deg'])<=6.)


def floor_reach_extension(o,available_mm):
    """Predict an open-jaw forward translation in the measured cube frame."""
    if (not o.get('floor_relative') or not 3.<=o['cx']<=12. or
            abs(o['yaw_deg'])>WAREHOUSE_CUBE_YAW_MAX_DEG or abs(o['lateral_mm'])>4.8 or
            max(map(abs,o['height_mm']))>3.5):
        return None
    theta=np.deg2rad(o['yaw_deg'])
    nominal=float(np.mean(o['depth_mm'])*np.cos(theta))
    for dx in (nominal,nominal-.3,nominal+.3,nominal-.6,nominal+.6):
        if not 2.5<=dx<=min(11.5,available_mm):
            continue
        lateral=o['lateral_mm']-dx*np.sin(theta)
        clearance=o['open_clearance_mm']+abs(o['lateral_mm'])-abs(lateral)
        if abs(lateral)>=abs(o['lateral_mm']) or clearance<1.:
            continue
        predicted=dict(o,depth_mm=(np.asarray(o['depth_mm'])-dx/np.cos(theta)).tolist(),
                       lateral_mm=float(lateral),open_clearance_mm=float(clearance))
        if centered(predicted,True):
            return float(dx)
    return None


def floor_visual_feedback_step(o, minimum_mm, maximum_mm, *, keep_height=False, remaining_mm=None):
    """Convert the two measured contact errors into one checked arm step."""
    yaw=np.deg2rad(o['yaw_deg'])
    # Move in the calibrated arm plane. A length along the cube's face is
    # not exactly a length along the arm when the faces are slightly turned.
    if remaining_mm is None:
        advance,down=float(np.mean(o['depth_mm'])*np.cos(yaw)),-float(np.mean(o['height_mm']))
    else:
        # Already projected in the arm plane. Keep the raw jaw measurements
        # for clearance and do not project the calibrated target a second time.
        advance,down=remaining_mm
    dx=float(np.clip(advance,min(0.,minimum_mm),max(0.,maximum_mm)))
    dz=0. if keep_height else float(np.clip(-.8*down,-5.,4.5))
    for _ in range(5):
        sideways=o['lateral_mm']-dx*np.sin(yaw)
        clearance=o['open_clearance_mm']+abs(o['lateral_mm'])-abs(sideways)
        if clearance>=.55:
            break
        dx*=.5
    else:
        dx=0.
    return dx,dz


def floor_midface_settle_step(o, forward_bias, lower_bias):
    """Bias the final open approach slightly forward and down within each face."""
    if (not o.get('floor_relative') or 'jaw_ends_mm' not in o or
            not np.all(np.isfinite([*o['depth_mm'],*o['height_mm'],o['lateral_mm'],
                                    o['yaw_deg'],o['tilt_deg'],o['open_clearance_mm']])) or
            abs(o['yaw_deg'])>8.5 or abs(o['lateral_mm'])>1.25 or abs(o['tilt_deg'])>6. or
            o['open_clearance_mm']<1.8 or max(map(abs,o['depth_mm']))>4. or
            max(map(abs,o['height_mm']))>3.5 or np.ptp(o['height_mm'])>1.8):
        return None
    yaw=np.deg2rad(o['yaw_deg'])
    dx=float(np.clip((np.mean(o['depth_mm'])+np.clip(forward_bias,0.,2.))*np.cos(yaw),0.,5.))
    dz=float(np.clip(np.mean(o['height_mm'])-np.clip(lower_bias,0.,1.5),-3.4,0.))
    # The bias must not turn a close jaw into one that sits toward a
    # corner. This also cancels that axis when it is already past target.
    depth=np.asarray(o['depth_mm'])
    height=np.asarray(o['height_mm'])
    dx=min(dx,max(0.,float((np.min(depth)+3.5)*np.cos(yaw))))
    dz=max(dz,min(0.,float(np.max(height)-3.5)))
    if dx<.65:
        dx=0.
    if abs(dz)<.85:
        dz=0.
    if (not dx and not dz or
            max(map(abs,depth-dx/np.cos(yaw)))>3.5+1e-6 or max(map(abs,height-dz))>3.5+1e-6 or
            o['open_clearance_mm']-dx*abs(np.sin(yaw))<1.5):
        return None
    return dx,dz


def warehouse_depth_allowance(o, extra_mm):
    """Give an open approach extra depth only when both measured tips are short."""
    if (not o.get('floor_relative') or min(o['depth_mm'])<2. or
            abs(o['lateral_mm'])>1.3 or abs(o['yaw_deg'])>8. or o['tilt_deg']>8. or
            max(map(abs,o['height_mm']))>4.5 or o['open_clearance_mm']<1.8):
        return 7.
    theta=np.deg2rad(o['yaw_deg'])
    available_clearance=o['open_clearance_mm']-1.
    # Predict the clearance over the full planned translation. The
    # feedback step independently caps travel to the observed center.
    limit=7.+float(np.clip(extra_mm,0.,5.))
    yaw_sweep=abs(np.sin(theta))
    return max(7.,min(limit,available_clearance/yaw_sweep)) if yaw_sweep>1e-6 else limit


def warehouse_reach_reserve(nominal,current,z,o,*,far=False):
    """Offer extra reach only for a measured short, open and clear approach."""
    if (not o.get('floor_relative') or not 32.<=z<=46. or
            min(o['depth_mm'])<2. or max(o['depth_mm'])>13. or o['cx']<4. or
            o['open_clearance_mm']<1.65 or abs(o['lateral_mm'])>1.65 or
            abs(o['yaw_deg'])>10.5 or max(map(abs,o['height_mm']))>4.5):
        return None
    # Keep the following proof lift and retraction inside their existing
    # checked range, including the reserve for a short rise with the cube.
    maximum=197.5 if far else 186.
    needed=o['cx']*float(np.cos(np.deg2rad(o['yaw_deg'])))
    return min(maximum,nominal+20.,current+needed+1.25)


MAX_PROBE_YAW_DEG = WAREHOUSE_CUBE_YAW_MAX_DEG
MAX_PROBE_TIP_DEPTH_MM = 20.0
MAX_PROBE_MEAN_DEPTH_MM = MAX_PROBE_TIP_DEPTH_MM
MAX_PROBE_TIP_HEIGHT_MM = GRIP_POSITION_LIMIT_MM


def floor_probe_trim(o):
    """Suggest one short translation only if it predicts two cleared center contacts."""
    if (not o.get('floor_relative') or o['open_clearance_mm']<.9 or
            abs(o['yaw_deg'])>MAX_PROBE_YAW_DEG or abs(o['lateral_mm'])>2.3):
        return None
    theta=np.deg2rad(o['yaw_deg'])
    mean=float(np.mean(o['depth_mm']))
    if not 1.0<=abs(mean)<=2.55:
        return None
    dx=float(mean*np.cos(theta)+np.copysign(.25,mean))
    predicted=dict(o,depth_mm=(np.asarray(o['depth_mm'])-dx/np.cos(theta)).tolist(),
                   lateral_mm=o['lateral_mm']-dx*np.sin(theta),
                   open_clearance_mm=o['open_clearance_mm']-abs(dx*np.sin(theta)))
    return dx if abs(dx)<=2.8 and centered(predicted,True) else None


# Keep precise planning independent of the measured grip tolerance.
PROBE_AIM_DEPTH_MM = 3.15
PROBE_AIM_HEIGHT_MM = 2.5


def in_place_midface_probe_ready(opened,probe_tick):
    """Prefer checking the current pose when no further arm motion is needed."""
    if not opened.get('floor_relative') or 'jaw_ends_mm' not in opened:
        return False
    d,h=opened['depth_mm'],opened['height_mm']
    if (len(d)!=2 or len(h)!=2 or not np.all(np.isfinite(
            [*d,*h,opened['lateral_mm'],opened['yaw_deg'],opened['tilt_deg'],opened['open_clearance_mm']]))):
        return False
    tick=opened['jaw_tick']
    if not 465<=tick<=481 or not 8<=tick-probe_tick<=29:
        return False
    # Use the narrowest opening the probe controller can report as valid.
    narrowed=tick-max(probe_tick-6,tick-29)
    remaining=opened['open_clearance_mm']-narrowed*WAREHOUSE_JAW_MM_PER_TICK*.5
    mean_depth=abs(np.mean(d))
    # When each tip is already in the central band, a marginal difference
    # in the mean need not move the arm before the second aperture check.
    depth_ready=(mean_depth<=2. or
                 (mean_depth<=2.1 and max(map(abs,d))<=3. and max(map(abs,h))<=2.1))
    return (remaining>=1.5 and abs(opened['lateral_mm'])<=1.5 and abs(opened['yaw_deg'])<=8.5
            and abs(opened['tilt_deg'])<=6. and max(map(abs,d))<=3.5 and depth_ready
            and max(map(abs,h))<=PROBE_AIM_HEIGHT_MM and np.ptp(h)<=1.8)


def probe_position_error_ratio(o, *, depth_limit_mm=MAX_PROBE_TIP_DEPTH_MM,
                               height_limit_mm=MAX_PROBE_TIP_HEIGHT_MM):
    """Normalize depth and height residuals by the final probe limits."""
    return max(max(map(abs,o['depth_mm']))/depth_limit_mm,
               abs(np.mean(o['depth_mm']))/MAX_PROBE_MEAN_DEPTH_MM,
               max(map(abs,o['height_mm']))/height_limit_mm)


def centered_for_lift(o, *, depth_limit_mm=MAX_PROBE_TIP_DEPTH_MM,
                      height_limit_mm=MAX_PROBE_TIP_HEIGHT_MM, clearance_mm=1.05):
    """Check actual contacts at the probe aperture, not just a reachable pose."""
    return (abs(o['lateral_mm'])<=1.5 and o['tilt_deg']<=8.
            and abs(o['yaw_deg'])<=MAX_PROBE_YAW_DEG and o['open_clearance_mm']>=clearance_mm
            and probe_position_error_ratio(o,depth_limit_mm=depth_limit_mm,height_limit_mm=height_limit_mm)<=1.
            and np.ptp(o['height_mm'])<=1.8)


def central_in_both_views(opened,probe):
    """Check both pads at both apertures against the shared position limit."""
    if not opened or not probe.get('paired_aperture') or not opened.get('floor_relative'):
        return False
    # A jaw line through the center of a 30 mm cube meets each face
    # 15*tan(yaw) mm from its midpoint. At a modest angle, require both
    # measured tips AND this geometric offset to fit in the center band.
    if max(abs(opened['yaw_deg']),abs(probe['yaw_deg']))>9.:
        if (abs(opened['yaw_deg']-probe['yaw_deg'])>1. or
                max(abs(opened['yaw_deg']),abs(probe['yaw_deg']))>np.degrees(np.arctan2(3.,15.)) or
                min(opened['open_clearance_mm'],probe['open_clearance_mm'])<1.5):
            return False
    for obs in (opened,probe):
        if (max(map(abs,(*obs['depth_mm'],*obs['height_mm'])))>GRIP_POSITION_LIMIT_MM or
                abs(obs['lateral_mm'])>1.5 or obs['open_clearance_mm']<1.05 or
                obs['tilt_deg']>8. or np.ptp(obs['height_mm'])>1.8):
            return False
    return all(np.max(np.abs(np.subtract(opened[key],probe[key])))<=1.
               for key in ('depth_mm','height_mm'))


def far_midface_contact(opened,probe):
    """Check both far-cube contacts at two apertures."""
    if not opened or not opened.get('floor_relative') or not probe.get('paired_aperture'):
        return False
    for o in (opened,probe):
        if (abs(o['yaw_deg'])>9. or o['tilt_deg']>6. or abs(o['lateral_mm'])>1.5
                or o['open_clearance_mm']<1.3 or
                max(map(abs,(*o['depth_mm'],*o['height_mm'])))>GRIP_POSITION_LIMIT_MM):
            return False
    return (abs(opened['yaw_deg']-probe['yaw_deg'])<=2. and
            all(np.max(np.abs(np.subtract(opened[k],probe[k])))<=2. for k in ('depth_mm','height_mm')))


def central_after_retreat(observation):
    """Both jaws already reach the middle third of the 30 mm side faces."""
    o=observation
    return (o.get('floor_relative') and -2.75<=np.mean(o['depth_mm'])<=0. and
            max(map(abs,o['depth_mm']))<=4.8 and max(o['depth_mm'])<=1.5 and
            max(map(abs,o['height_mm']))<=2.8 and np.ptp(o['height_mm'])<=1.6 and
            abs(o['lateral_mm'])<=1.8 and o['open_clearance_mm']>=1.25 and
            abs(o['yaw_deg'])<=11.25 and abs(o['tilt_deg'])<=6.)


def confirmed_after_retreat(opened,probe):
    return (opened is not None and probe.get('paired_aperture') and
            central_after_retreat(opened) and central_after_retreat(probe) and
            abs(opened['yaw_deg']-probe['yaw_deg'])<=1. and
            all(np.max(np.abs(np.subtract(opened[k],probe[k])))<=.9
                for k in ('depth_mm','height_mm')))


def _wide_face_checks(o,face_limit,lateral_limit,*,yaw_limit=10.5):
    """Shared single-view geometry with a separate limit for a stalled open grip."""
    yield 'floor_relative',int(bool(o.get('floor_relative'))),1,1
    yield 'jaw_ends_present',int('jaw_ends_mm' in o),1,1
    yield 'abs_lateral_mm',abs(o['lateral_mm']),None,min(lateral_limit,NEAR_PAIRED_LATERAL_MM)
    yield 'abs_yaw_deg',abs(o['yaw_deg']),None,yaw_limit
    yield 'abs_tilt_deg',abs(o['tilt_deg']),None,7.5
    d,h=o['depth_mm'],o['height_mm']
    yield 'depth_count',len(d),2,2
    yield 'height_count',len(h),2,2
    if len(d)==len(h)==2:
        yield 'height_spread_mm',np.ptp(h),None,2.3
        for side,depth,height in zip(('left','right'),d,h):
            if face_limit is None:
                yield side+'_depth_error_mm',abs(depth),None,MAX_PROBE_TIP_DEPTH_MM
                yield side+'_height_error_mm',abs(height),None,MAX_PROBE_TIP_HEIGHT_MM
            else:
                yield side+'_face_error_mm',np.hypot(depth,height),None,face_limit


def stalled_contact_report(frames,live,lateral_limit,*,enabled,angled):
    """Evaluate every condition once, keeping both views and pairwise deltas."""
    def check(group,name,value,low=None,high=None):
        value=float(value)
        item=dict(actual=value,lower=low,upper=high)
        if not np.isfinite(value):
            item.update(actual=None,violation='non_finite')
        elif low is not None and value<low:
            item.update(violation='below_lower',excess=low-value)
        elif high is not None and value>high:
            item.update(violation='above_upper',excess=value-high)
        group['checks'][name]=item
        if 'violation' in item:
            group['failed'].append(name)

    pair=dict(checks={},failed=[])
    check(pair,'frames',len(frames),2,2)
    check(pair,'enabled',int(bool(enabled)),1,1)
    check(pair,'angled',int(bool(angled)),0,0)
    views=[]
    for index,(frame_id,pose,o) in enumerate(frames,1):
        view=dict(index=index,frame_id=frame_id,pose=pose,depth_mm=o['depth_mm'],height_mm=o['height_mm'],
                  lateral_mm=o['lateral_mm'],yaw_deg=o['yaw_deg'],tilt_deg=o['tilt_deg'],
                  jaw_tick=o.get('jaw_tick'),floor_center_mm=o.get('floor_center_mm'),checks={},failed=[])
        views.append(view)
        for condition in _wide_face_checks(o,STALL_FACE_LIMIT_MM,lateral_limit):
            check(view,*condition)
        check(view,'tip_count',len(o.get('tip_px',())),2,2)
        check(view,'clearance_mm',o['open_clearance_mm'],OPEN_SIDE_CLEARANCE_MM)
        center=o.get('floor_center_mm')
        check(view,'floor_center_valid',int(np.shape(center)==(3,) and np.all(np.isfinite(center))),1,1)
        check(view,'jaw_delta_ticks',abs(o.get('jaw_tick',np.nan)-live[3]),high=1)
        for axis,a,b in zip(('pan','shoulder','elbow','jaw','camera'),pose,live):
            check(view,axis+'_pose_delta_ticks',abs(a-b),high=1)
    shift=None
    if len(views)==2:
        a,b=views
        if all('floor_center_valid' not in v['failed'] for v in views):
            shift=float(np.linalg.norm(np.subtract(a['floor_center_mm'],b['floor_center_mm'])))
            check(pair,'floor_shift_mm',shift,high=2.)
        check(pair,'yaw_delta_deg',abs(a['yaw_deg']-b['yaw_deg']),high=1.5)
        for axis in ('depth_mm','height_mm'):
            for side,x,y in zip(('left','right'),a[axis],b[axis]):
                check(pair,side+'_delta_'+axis,abs(x-y),high=1.75)
    return dict(frame_checks=views,pair_checks=pair,floor_shift_mm=shift,
                ready=not pair['failed'] and not any(v['failed'] for v in views))


def _measured_side_grip(opened,probe,*,wider,final_probe=False):
    if opened is None or (probe is not None and not probe.get('paired_aperture')):
        return False
    # Free space is required on approach. A narrowed pad can touch the face.
    if not opened.get('open_clearance_mm',0.)>=OPEN_SIDE_CLEARANCE_MM:
        return False
    samples=(opened,) if probe is None else (opened,probe)
    for o in samples:
        if wider:
            checks=_wide_face_checks(o,None if final_probe else 10.,NEAR_PAIRED_LATERAL_MM,
                                     yaw_limit=MAX_PROBE_YAW_DEG if final_probe else 10.5)
            if not np.isfinite(o['open_clearance_mm']) or not all(
                    np.isfinite(value) and (lo is None or value>=lo) and value<=hi
                    for _,value,lo,hi in checks):
                return False
            continue
        if (not o.get('floor_relative') or 'jaw_ends_mm' not in o or
                len(o['depth_mm'])!=2 or len(o['height_mm'])!=2 or
                not np.all(np.isfinite([*o['depth_mm'],*o['height_mm'],o['lateral_mm'],
                                        o['yaw_deg'],o['tilt_deg'],o['open_clearance_mm']])) or
                np.ptp(o['height_mm'])>2.3 or abs(o['lateral_mm'])>1.85 or
                abs(o['yaw_deg'])>10.5 or abs(o['tilt_deg'])>7.5):
            return False
        if max(map(abs,o['depth_mm']))>6. or max(map(abs,o['height_mm']))>5.:
            return False
    return probe is None or (abs(opened['yaw_deg']-probe['yaw_deg'])<=1.5 and
                             all(np.max(np.abs(np.subtract(opened[k],probe[k])))<=1.75
                                 for k in ('depth_mm','height_mm')))


def reachable_side_grip(opened,probe=None):
    """After a stalled approach, both jaws can touch the middle of the faces."""
    return _measured_side_grip(opened,probe,wider=False)


def confirmed_extended_grip_attempt(opened,probe):
    """Permit a proof lift within 10 mm only with both apertures measured."""
    return probe is not None and _measured_side_grip(opened,probe,wider=True)


def extended_grip_probe_candidate(opened):
    """A stationary open grasp can be measured again at the probe width."""
    return _measured_side_grip(opened,None,wider=True)


def confirmed_paired_probe_close(opened,probe):
    """Check each axis independently at both apertures before closing."""
    return (probe is not None and _measured_side_grip(opened,probe,wider=True,final_probe=True)
            and centered_for_lift(probe))


def confirmed_middle_after_trim(opened,probe):
    # Both apertures must independently satisfy the grip position limit.
    if not reachable_side_grip(opened,probe):
        return False
    return (all(max(map(abs,(*o['depth_mm'],*o['height_mm'])))<=GRIP_POSITION_LIMIT_MM
                and np.ptp(o['height_mm'])<=1.45 and abs(o['lateral_mm'])<=1.05
                and abs(o['yaw_deg'])<=8.5 and o['open_clearance_mm']>=1.6
                for o in (opened,probe))
            and abs(opened['lateral_mm']-probe['lateral_mm'])<=1.2)


def confirmed_center_band(opened,probe):
    """A measured 5 mm face-center band permits a close and proof lift only."""
    return (confirmed_extended_grip_attempt(opened,probe)
            and all(np.max(np.hypot(o['depth_mm'],o['height_mm']))<=5.
                    and abs(o['yaw_deg'])<=8.5 and abs(o['tilt_deg'])<=6.
                    and abs(o['lateral_mm'])<=1.5 and o['open_clearance_mm']>=1.5
                    for o in (opened,probe)))


def confirmed_near_trim_contact(opened,probe,*,lateral_mm):
    """A fallback close at a reachable near pose still needs two measured apertures."""
    return (confirmed_side_grip_attempt(opened,probe,clearance_mm=1.5,
                                        lateral_mm=min(NEAR_PAIRED_LATERAL_MM,lateral_mm))
            and all(abs(o['yaw_deg'])<=8.5 and
                    max(np.hypot(o['depth_mm'],o['height_mm']))<=5.
                    for o in (opened,probe)))


def confirmed_side_grip_attempt(opened,probe,*,clearance_mm,lateral_mm,lateral_agreement_mm=.9):
    """Allow a grip attempt with consistent, measured offsets on both faces."""
    if opened is None or not probe.get('paired_aperture'):
        return False
    if opened.get('open_clearance_mm',0.)<clearance_mm:
        return False
    for o in (opened,probe):
        if (not o.get('floor_relative') or 'jaw_ends_mm' not in o or
                not np.all(np.isfinite([*o['depth_mm'],*o['height_mm'],o['lateral_mm'],
                                        o['yaw_deg'],o['tilt_deg'],o['open_clearance_mm']])) or
                len(o['depth_mm'])!=2 or len(o['height_mm'])!=2 or
                max(map(abs,o['depth_mm']))>4.2 or max(map(abs,o['height_mm']))>4.0 or
                np.ptp(o['height_mm'])>1.8 or abs(o['lateral_mm'])>lateral_mm or
                abs(o['yaw_deg'])>9. or abs(o['tilt_deg'])>6.):
            return False
    return (abs(opened['yaw_deg']-probe['yaw_deg'])<=2. and
            abs(opened['lateral_mm']-probe['lateral_mm'])<=lateral_agreement_mm and
            all(np.max(np.abs(np.subtract(opened[k],probe[k])))<=1.5
                for k in ('depth_mm','height_mm')))


def near_side_probe_window(opened,probe_tick,*,lateral_mm=NEAR_PAIRED_LATERAL_MM):
    """A small lateral-model disagreement must not block a non-contact probe."""
    if (not opened or not opened.get('floor_relative') or 'jaw_ends_mm' not in opened
            or not np.all(np.isfinite([*opened['depth_mm'],*opened['height_mm'],opened['lateral_mm'],
                                        opened['yaw_deg'],opened['tilt_deg'],opened['open_clearance_mm']]))
            or len(opened['depth_mm'])!=2 or len(opened['height_mm'])!=2
            or not 1.9<abs(opened['lateral_mm'])<=lateral_mm or abs(opened['yaw_deg'])>8.5
            or abs(opened['tilt_deg'])>6. or np.ptp(opened['height_mm'])>1.8
            or max(np.hypot(opened['depth_mm'],opened['height_mm']))>5.):
        return None
    tick=opened['jaw_tick']
    # Account for the worst observed width, not just the commanded width.
    minimum=int(np.ceil(tick-2.*(opened['open_clearance_mm']-NEAR_PROBE_CLEARANCE_MM)/WAREHOUSE_JAW_MM_PER_TICK))
    if not 466<=tick<=478 or not minimum<=probe_tick<=tick-8:
        return None
    return minimum


def confirmed_near_side_probe(opened,probe,*,lateral_mm=NEAR_PAIRED_LATERAL_MM):
    # Slight aperture asymmetry shifts the inferred center, even when the
    # two actual side contacts barely change. Require independent depth and
    # height agreement before permitting the larger center-estimate spread.
    return (confirmed_side_grip_attempt(opened,probe,clearance_mm=OPEN_SIDE_CLEARANCE_MM,lateral_mm=lateral_mm,lateral_agreement_mm=1.2)
            and abs(opened['yaw_deg']-probe['yaw_deg'])<=1.2
            and all(max(np.hypot(o['depth_mm'],o['height_mm']))<=5. for o in (opened,probe))
            and all(np.max(np.abs(np.subtract(opened[key],probe[key])))<=1.
                    for key in ('depth_mm','height_mm')))


def floor_contact_trim_for_lift(o):
    """Propose an open-jaw trim that would put both contacts inside lift limits."""
    if (not o.get('floor_relative') or not o['open_clearance_mm']>=CONTACT_TRIM_CLEARANCE_MM
            or abs(o['yaw_deg'])>MAX_PROBE_YAW_DEG):
        return None
    preferred=floor_probe_trim(o)
    height=float(np.mean(o['height_mm']))
    dz=float(np.clip(height,-2.4,2.4)) if abs(height)>1.05 else 0.
    theta=np.deg2rad(o['yaw_deg'])
    nominal=float(np.mean(o['depth_mm'])*np.cos(theta))
    if abs(nominal)<.65:
        nominal=0.
    choices=((preferred,nominal*1.07,nominal,0.) if preferred is not None else (nominal,0.))
    if o.get('paired_aperture'):
        # A small common-axis correction suffices when only one tip is
        # marginal. Never steer off a larger depth inferred from jaw width.
        # When retracting, aim for the measured midpoint. A minimum
        # correction at the tolerance boundary can disappear in joint play.
        choices=((0.,nominal,np.sign(nominal)*1.1,np.sign(nominal)*.65) if nominal<0. else
                 (0.,np.sign(nominal)*.65,np.sign(nominal)*1.1,nominal))
    fallback=None
    for dx in choices:
        # If both measured tips overshot in depth, a short retreat is clear
        # of the cube. Keep the smaller bound for any movement toward it.
        retreat=dx<0. and max(o['depth_mm'])<-.75 and min(o['depth_mm'])>=-6.5
        if abs(dx)>(4. if retreat else 2.8) or np.hypot(dx,dz)<(.64 if o.get('paired_aperture') else 1.05):
            continue
        lateral=float(o['lateral_mm']-dx*np.sin(theta))
        predicted=dict(o,depth_mm=(np.asarray(o['depth_mm'])-dx/np.cos(theta)).tolist(),
                       height_mm=(np.asarray(o['height_mm'])-dz).tolist(),lateral_mm=lateral,
                       open_clearance_mm=o['open_clearance_mm']+(abs(o['lateral_mm'])-abs(lateral)))
        if centered_for_lift(predicted,depth_limit_mm=PROBE_AIM_DEPTH_MM,height_limit_mm=PROBE_AIM_HEIGHT_MM,
                             clearance_mm=CONTACT_TRIM_CLEARANCE_MM):
            return dx,dz
        # Retain a bounded correction when it brings an out-of-band tip
        # inside the accepted range but cannot reach the precision aim.
        if (fallback is None and probe_position_error_ratio(o)>1.
                and centered_for_lift(predicted,clearance_mm=CONTACT_TRIM_CLEARANCE_MM)):
            fallback=(dx,dz)
    return fallback


def floor_lateral_trim_for_lift(o,opened=None):
    """A small sideways miss with depth and height already recoverable."""
    clear=(o['open_clearance_mm']>=.65 or
           o.get('paired_aperture') and opened is not None and opened.get('floor_relative') and
           opened['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM and o['open_clearance_mm']>=CONTACT_TRIM_CLEARANCE_MM)
    if (o.get('floor_relative') and 1.5<abs(o['lateral_mm'])<=3.2 and
            abs(o['yaw_deg'])<=8. and clear and
            max(map(abs,o['depth_mm']))<=3.8 and max(map(abs,o['height_mm']))<=3.):
        return o['lateral_mm']
    return None


def jaw_tip_reference(frame, points, aperture, *, predicted_sides=()):
    """Track the sleeves and hinges, or the metal shafts on a bare gripper."""
    mono=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    points=tuple(tuple(int(round(v)) for v in p) for p in points)
    patches=tuple(None if side in predicted_sides else mono[y-7:y+8,x-7:x+8].copy()
                  for side,(x,y) in zip(('left','right'),points))
    span=points[1][0]-points[0][0]
    if not 96<=span<=210:
        return points,patches,aperture,None
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    rubber=jaw_contour.yellow_mask(frame).astype(np.float32)/255.
    scale=span/(jaw_spacing_mm(aperture)*167./47.)
    covered=all(jaw_contour.cover_at(rubber,i,p,scale) for i,p in enumerate(points))
    if covered:
        rubber=cv2.dilate(rubber,np.ones((7,7),np.uint8))
    links=[]
    # Track the two outer margins of a sleeve up to its hinge. A bare
    # shaft uses the narrower silver band instead.
    uplow,uphigh=(5.*scale,75.*scale) if covered else (max(13.,.09*span),min(68.,.39*span))
    width=min(11.,.063*span)
    for i,(x,y) in enumerate(points):
        reach=int(uphigh*.65+width+3) if not covered else int(80.*scale)
        x0,x1=max(0,x-reach),min(mono.shape[1],x+reach+1)
        y0,y1=max(0,y-int(uphigh)-4),min(mono.shape[0],y-int(uplow)+4)
        if min(x1-x0,y1-y0)<9:
            return points,patches,aperture,None
        yy,xx=np.ogrid[y0:y1,x0:x1]
        up=y-yy
        out=(2*i-1)*(xx-x)
        gray=mono[y0:y1,x0:x1]
        if covered:
            mask=((up>=uplow)&(up<=uphigh)&(abs(out-.46*up)<41.*scale)&
                  (rubber[y0:y1,x0:x1]>0)).astype('uint8')
        else:
            mask=((up>=uplow)&(up<=uphigh)&(abs(out-.64*up)<=width)&
                  (hsv[y0:y1,x0:x1,1]<=102)&(gray>=73)).astype('uint8')
        features=cv2.goodFeaturesToTrack(gray,18,.018,4.,mask=mask,blockSize=5)
        if features is None or len(features)<LINKAGE_MIN_FEATURES:
            return points,patches,aperture,None
        links.append(features+np.float32([x0,y0]))
    return points,patches,aperture,((mono,links,scale) if covered else (mono,links))


class NarrowedJawReference(NamedTuple):
    """Directly observed wide tips, valid only at the confirmed probe pose."""
    points: tuple
    patches: tuple
    tick: int
    linkage: tuple
    pose: tuple

    def matches(self, pose):
        return (465<=pose[3]<=481 and len(pose)==len(self.pose) and
                all(abs(a-b)<=2 for a,b in zip(self.pose,pose)))


def narrowed_jaw_reference(frame, observation, before, after):
    """Authorize width compensation only after the deliberate 473-tick command."""
    tick=observation.get('jaw_tick',0)
    if (not 481<tick<=WAREHOUSE_MAX_OPEN_TICK or abs(before[3]-tick)>2
            or not 468<=after[3]<=478 or any(abs(before[j]-after[j])>2 for j in (0,1,2,4))
            or observation.get('jaw_linkage',{}).get('predicted_sides')
            or len(observation.get('tip_px',()))!=2 or frame is None):
        return None
    pair=jaw_tip_reference(frame,observation['tip_px'],tick)
    if not pair or len(pair)<4 or pair[3] is None:
        return None
    return NarrowedJawReference(*pair,tuple(after))


def _partly_covered_fastener(frame, points, covered):
    """Re-fit the visible metal of one tip, ignoring the cube-colored pixels."""
    from loading_vision import _open_tip_templates
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    neutral=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[:,:,1]<80
    x0,y0=points[covered]
    ox,oy=points[1-covered]
    templates=[_open_tip_templates(style)[covered].astype(float)
               for style in (False,True,'near','near_low','high_tilt')]
    candidates=[]
    for y in range(y0-4,y0+5):
        for x in range(x0-6,x0+7):
            if abs(y-oy)>6 or not 9<=x<gray.shape[1]-9 or not 9<=y<gray.shape[0]-9:
                continue
            mask=neutral[y-9:y+10,x-9:x+10]
            if mask.sum()<110 or mask[3:16,3:16].sum()<35:
                continue
            patch=gray[y-9:y+10,x-9:x+10][mask].astype(float)
            patch-=patch.mean()
            if np.std(patch)<8.:
                continue
            correlations=[]
            for template in templates:
                t=template[mask]
                t-=t.mean()
                norm=np.linalg.norm(t)*np.linalg.norm(patch)
                if norm>1.:
                    correlations.append(float(t@patch/norm))
            score=max(correlations,default=0.)
            if score>=.82:
                candidates.append((score-.007*np.hypot(x-x0,y-y0),x,y,score,int(mask.sum())))
    if not candidates:
        return None
    weight,x,y,score,pixels=max(candidates)
    if any(s>=weight-.035 and max(abs(u-x),abs(v-y))>3 for s,u,v,_,_ in candidates):
        return None
    found=list(points)
    found[covered]=(x,y)
    return found,dict(side=('left','right')[covered],original_px=[x0,y0],tip_px=[x,y],
                      metal_pixels=pixels,template_score=round(score,3))


def _track_screw(mono,point,patch,old_aperture,aperture,side,diagnostics=None):
    # The jaws can only move a short distance during a single
    # correction or probe; keep each independent screw's identity.
    x,y=point
    nudge=int(round(max(-16.,min(16.,.64*(old_aperture-aperture)))))*(1 if side==0 else -1)
    x0,y0=max(0,x+nudge-21),max(0,y-39)
    x1,y1=min(mono.shape[1],x+nudge+22),min(mono.shape[0],y+40)
    if patch is None:
        return None
    if patch.shape!=(15,15) or min(x1-x0,y1-y0)<17:
        if diagnostics is not None:
            diagnostics.update(reason='tracking_window_invalid',side=('left','right')[side],
                               previous_pixel=[x,y],window=[x0,y0,x1,y1])
        return None
    g=cv2.matchTemplate(mono[y0:y1,x0:x1],patch,cv2.TM_CCOEFF_NORMED)
    _,score,_,(xx,yy)=cv2.minMaxLoc(g)
    g[max(0,yy-6):yy+7,max(0,xx-6):xx+7]=-1.
    margin=score-cv2.minMaxLoc(g)[1] if score>=.72 else None
    if score<.72 or margin<.055:
        if diagnostics is not None:
            diagnostics.update(reason='tracked_tip_score_low' if margin is None else 'tracked_tip_ambiguous',
                               side=('left','right')[side],score=round(score,3),minimum=.72,
                               lead=None if margin is None else round(margin,3),minimum_lead=.055)
        return None
    return x0+xx+7,y0+yy+7


def _tracked_tip_pair(frame, box, aperture, previous, probe,*,diagnostics=None):
    points,patches,old_aperture=previous[:3]
    mono=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    hits=[]
    for i,(p,patch) in enumerate(zip(points,patches)):
        hit=_track_screw(mono,p,patch,old_aperture,aperture,i,diagnostics)
        if hit is None:
            return None
        hits.append(hit)
    (lx,ly),(rx,ry)=hits
    if (not (96 if probe else 108)<=rx-lx<=191+max(0.,aperture-481)*.88 or abs(ly-ry)>7 or
            abs((lx+rx)*.5-box['cx'])>WAREHOUSE_JAW_CENTER_LIMIT_PX or lx>=box['cx']-25 or rx<=box['cx']+25):
        if diagnostics is not None:
            diagnostics.update(reason='tracked_tip_pair_geometry',tips=hits,reference_center_px=float(box['cx']),
                               span_px=rx-lx,height_difference_px=abs(ly-ry),center_error_px=abs((lx+rx)*.5-box['cx']),
                               center_limit_px=WAREHOUSE_JAW_CENTER_LIMIT_PX)
        return None
    return hits


def _linkage_tip_pair(frame,box,tick,previous,visible_pair=None,*,open_recheck=False,
                      calibrated=False,diagnostics=None):
    """Follow live shaft or sleeve features, projecting at most one hidden contact."""
    if previous is None:
        return None
    points,patches,old_tick=previous[:3]
    reference=previous[3] if len(previous)>3 else None
    aperture_delta=tick-old_tick
    aperture_ok=(465<=min(old_tick,tick) and max(old_tick,tick)<=WAREHOUSE_MAX_OPEN_TICK
                 and (calibrated or abs(aperture_delta)<=2) and all(patch is not None for patch in patches)
                 if open_recheck else 3<=old_tick-tick<=24)
    if reference is None or not aperture_ok:
        return None
    old_mono,links=reference[:2]
    sleeve_mask=jaw_contour.yellow_mask(frame).astype(np.float32)/255. if len(reference)>2 else None
    span_change=0.
    if calibrated:
        # Project the measured change in screw spacing into the reference
        # image. A wider jaw must also show that separation in its links.
        old_span_mm=47.+(old_tick-474)*WAREHOUSE_JAW_MM_PER_TICK
        span_change=(points[1][0]-points[0][0])*aperture_delta*WAREHOUSE_JAW_MM_PER_TICK/old_span_mm
    mono=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    if mono.shape!=old_mono.shape:
        return None
    source=np.concatenate(links)
    lk=dict(winSize=(13,13),maxLevel=2)
    moved,forward,error=cv2.calcOpticalFlowPyrLK(old_mono,mono,source,None,**lk)
    if moved is None or forward is None or error is None:
        return None
    returned,backward,_=cv2.calcOpticalFlowPyrLK(mono,old_mono,moved,None,**lk)
    if returned is None or backward is None:
        return None
    consistent=(forward.ravel().astype(bool)&backward.ravel().astype(bool)&(error.ravel()<=12.)&
                (np.linalg.norm((returned-source).reshape(-1,2),axis=1)<=.85))
    tip_guesses=[]
    reports=[]
    keep=[]
    shifts=[]
    offset=0
    for i,(p,features) in enumerate(zip(points,links)):
        s=slice(offset,offset+len(features))
        offset=s.stop
        valid=consistent[s]
        if np.count_nonzero(valid)<LINKAGE_MIN_FEATURES:
            return None
        a,b=source[s][valid],moved[s][valid]
        model,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.15)
        if model is None or inliers is None:
            return None
        chosen=inliers.ravel().astype(bool)
        count=int(chosen.sum())
        scale=float(np.hypot(*model[:,0]))
        turn=float(np.degrees(np.arctan2(model[1,0],model[0,0])))
        if (count<LINKAGE_MIN_FEATURES or count/len(a)<LINKAGE_MIN_INLIER_RATIO or np.ptp(a[chosen,:,1])<15.
                or not .92<=scale<=1.08 or abs(turn)>9.):
            return None
        guess=model@np.r_[p,1.]
        shift=guess-p
        inward=shift[0]*(1 if i==0 else -1)
        aperture_shift=(2*i-1)*span_change*.5
        motion_ok=(abs(shift[0]-aperture_shift)<=8. and abs(shift[1])<=10. if open_recheck else
                   1.<=inward<=19. and abs(shift[1])<=5.)
        if not motion_ok:
            return None
        shifts.append(shift)
        if visible_pair is None and sleeve_mask is not None:
            direct=(tuple(int(round(v)) for v in guess)
                    if jaw_contour.cover_at(sleeve_mask,i,guess,reference[2]*scale) else None)
        elif visible_pair is None:
            direct=_track_screw(mono,p,patches[i],old_tick,tick,i)
        else:
            direct=visible_pair[i]
        if direct is not None:
            x,y=direct
            core=frame[y-2:y+3,x-2:x+3]
            if (np.linalg.norm(np.subtract(direct,guess))>3.5 or core.shape[:2]!=(5,5)
                    or np.mean(_red_mask(core))>=.60):
                direct=None
        keep.append(direct is not None)
        tip_guesses.append(direct if direct is not None else tuple(float(v) for v in guess))
        reports.append(dict(side=('left','right')[i],features=count,tracked=len(a),inlier_ratio=count/len(a),turn_deg=round(turn,2),
                            scale=round(scale,3),inward_px=round(float(inward),2),shift_px=shift.round(2).tolist(),
                            predicted_tip_px=guess.round(2).tolist(),screw_visible=direct is not None and sleeve_mask is None,
                            cover_visible=direct is not None and sleeve_mask is not None))
    # Excluding the measured opening change, both shafts should move
    # together. Only a confirmed narrowing has a fresh two-sided anchor
    # that allows either screw to serve as the direct observation.
    visible_anchor=any(keep) if sleeve_mask is not None or isinstance(previous,NarrowedJawReference) else keep[0]
    if open_recheck and (not visible_anchor or np.max(np.abs(shifts[1]-shifts[0]-[span_change,0.]))>3.):
        return None
    (lx,ly),(rx,ry)=tip_guesses
    min_span=108 if open_recheck else 96
    max_span=191+max(0.,tick-481)*.88 if open_recheck else 191
    if (not any(keep) or visible_pair is not None and not all(keep)
            or not min_span<=rx-lx<=max_span or abs(ly-ry)>6. or abs((lx+rx)*.5-box['cx'])>WAREHOUSE_JAW_CENTER_LIMIT_PX
            or lx>=box['cx']-25. or rx<=box['cx']+25.):
        return None
    if diagnostics is not None:
        diagnostics['jaw_linkage']=dict(features=reports,predicted_sides=[s for s,k in zip(('left','right'),keep) if not k],
                                        open_tick=old_tick,probe_tick=tick)
        if open_recheck:
            diagnostics['jaw_linkage'].update(mode='open_recheck',reference_tick=old_tick,actual_tick=tick,
                                              expected_span_change_px=round(span_change,2))
    return tip_guesses


@lru_cache(maxsize=1)
def _open_linkage_calibration():
    """Known open jaw poses with both screws visible, including the far reach."""
    fixtures=Path(__file__).resolve().parent/'fixtures'
    measurements=(('618',618,469,((250,242),(411,242))),
                  ('625',625,474,((247,228),(414,228))),
                  ('634',634,469,((249,216),(413,216))),
                  ('641-far',641,470,((258,130),(385,131))),
                  ('642',642,469,((249,199),(412,199))))
    return tuple((name,tilt,jaw_tip_reference(cv2.imread(str(fixtures/f'warehouse-linkage-{name}.jpg')),points,tick))
                 for name,tilt,tick,points in measurements)


def _open_linkage_pair(frame,box,tilt,tick,previous,visible_pair,diagnostics):
    references=[]
    if isinstance(previous,NarrowedJawReference):
        if abs(tilt-previous.pose[4])<=2 and abs(tick-previous.pose[3])<=2 and 465<=tick<=481:
            references.append(('live_narrowing',previous))
    elif previous is not None:
        references.append(('live',previous))
    nearest=sorted(_open_linkage_calibration(),key=lambda item:abs(tilt-item[1]))[:2]
    references.extend((name,ref) for name,_,ref in nearest)
    tried=[]
    for name,ref in references:
        if name=='live' and abs(ref[2]-tick)>2:
            continue
        tried.append(name)
        detail={}
        pair=_linkage_tip_pair(frame,box,tick,ref,visible_pair,open_recheck=True,
                               calibrated=name!='live',diagnostics=detail)
        if pair is not None:
            trace=dict(detail['jaw_linkage'],reference_source=name)
            if name=='live_narrowing':
                trace.update(commanded_tick=473,confirmed_tick=ref.pose[3],delta_ticks=tick-ref.tick)
            if diagnostics is not None:
                if visible_pair is None:
                    diagnostics['jaw_linkage']=trace
                else:
                    diagnostics['open_linkage_check']=trace
            return pair
    if diagnostics is not None:
        diagnostics['open_linkage_check']=dict(reason='no_verified_linkage_projection' if tried else
                                               'no_reference_near_current_open_pose',
                                               attempted=tried,tilt_tick=tilt,actual_tick=tick)
    return None


def _visible_jaw_pair(frame, box, tilt, tick, probe=False, previous=None, *, min_bottom=205, diagnostics=None,
                      allow_linkage=False,camera=None):
    px=None
    tracked,templates,paired=({},{},{}) if diagnostics is not None else (None,None,None)
    overlaps=[]

    def metal_centers(points, detail):
        if points is None:
            return None
        blocked=[]
        for i,(x,y) in enumerate(points):
            # A gray template can lock on the cube's edge when the jaw
            # moves. Only rule out a center clearly inside cube color;
            # a thin reflection or a partially occluded edge is not enough.
            core=frame[max(0,y-2):y+3,max(0,x-2):x+3]
            if core.shape[:2]!=(5,5):
                continue
            fraction=float(np.mean(_red_mask(core)))
            if fraction>JAW_TIP_COLOR_MAX:
                if detail is not None:
                    detail.update(reason='jaw_tip_on_cube_color',side=('left','right')[i],pixel=[x,y],
                                  cube_color_fraction=round(fraction,2),reject_above=JAW_TIP_COLOR_MAX)
                blocked.append(i)
        if blocked:
            if len(blocked)==1 and 611<=tilt<=646 and tick<=481:
                overlaps.append((points,blocked[0]))
            return None
        return points

    contour={}
    outline=warehouse_jaw_contour(frame,box,tilt,tick,probe,min_bottom,contour,camera)
    if diagnostics is not None:
        diagnostics['contour']=contour
    covered=contour.get('method')=='yellow_cover'
    if covered:
        px=outline
    elif outline is not None and previous is not None:
        px=metal_centers(_tracked_tip_pair(frame,box,tick,previous,probe,diagnostics=tracked),tracked)
    if px is None and outline is not None:
        px=metal_centers(warehouse_jaw_pixels(frame,box,tilt,tick,probe=probe,mid_near=True,
                                             min_bottom=min_bottom,diagnostics=templates),templates)
        if px is None:
            px=metal_centers(warehouse_paired_fasteners(frame,box,tilt,tick,probe=probe,
                                                       min_bottom=min_bottom,diagnostics=paired),paired)
        if px is None and overlaps:
            fitted=[]
            for points,side in overlaps:
                overlap=_partly_covered_fastener(frame,points,side)
                if overlap is None:
                    continue
                tips,info=overlap
                (lx,ly),(rx,ry)=tips
                if ((96 if probe else 108)<=rx-lx<=191 and abs(ly-ry)<=6 and
                        abs((lx+rx)*.5-box['cx'])<=WAREHOUSE_JAW_CENTER_LIMIT_PX):
                    fitted.append((tips,info))
            if fitted and all(np.max(np.abs(np.subtract(tips,fitted[0][0])))<=4 for tips,_ in fitted):
                px,info=max(fitted,key=lambda pair:pair[1]['template_score'])
                if diagnostics is not None:
                    diagnostics['overlap_tip']=info
    px=jaw_contour.refine(outline,px,contour)
    if px is not None and contour['method']=='contour':
        px=metal_centers(px,contour)
    if px is None and diagnostics is not None:
        diagnostics.update(reason='no_visible_jaw_pair',tracker=tracked,template_search=templates,
                           pair_search=paired or dict(reason='unverified_contour'),had_previous_pair=previous is not None)
    if px is not None:
        if previous is not None:
            points=previous[0]
            tip_limit_px=40
            if any(abs(new[0]-old[0])>tip_limit_px or abs(new[1]-old[1])>tip_limit_px
                   for new,old in zip(px,points)):
                if diagnostics is not None:
                    diagnostics.update(reason='reacquired_tips_disagree_with_previous',tips=px,
                                       previous=points,limits_px=[tip_limit_px,tip_limit_px],tracker=tracked)
                if not allow_linkage:
                    return None
                px=None
        if px is not None and diagnostics is not None and tracked:
            diagnostics['tracker_fallback']=tracked
    if allow_linkage and 611<=tilt<=646 and not (covered and px is not None):
        # An outline alone does not certify that both screws were seen.
        # Let the independent linkage track identify an occluded side.
        confirmed=px if contour.get('method')=='contour_refined' else None
        if probe:
            supported=_linkage_tip_pair(frame,box,tick,previous,confirmed,diagnostics=diagnostics)
        else:
            supported=_open_linkage_pair(frame,box,tilt,tick,previous,confirmed,diagnostics)
        if confirmed is None and supported is not None:
            if px is not None and np.max(np.abs(np.subtract(px,supported)))>6.:
                if diagnostics is not None:
                    diagnostics.update(reason='contour_linkage_disagreement',linkage_px=supported,
                                       contour_px=px,limit_px=6.)
                return None
            px=supported
            trace=(diagnostics or {}).get('jaw_linkage',{})
            contour['method']=('yellow_linkage' if any(f.get('cover_visible') for f in trace.get('features',()))
                               else 'linkage')
            if diagnostics is not None:
                diagnostics.pop('reason',None)
    return px


def jaw_observation(frame, box, camera, tilt, tick, fit, probe=False, previous=None,*,diagnostics=None):
    if diagnostics is None:
        diagnostics={}
    has_sleeve_ref=previous is not None and len(previous)>3 and previous[3] is not None and len(previous[3])>2
    px=_visible_jaw_pair(frame,box,tilt,tick,probe,previous,diagnostics=diagnostics,camera=camera,
                         allow_linkage=has_sleeve_ref)
    if px is None:
        return None
    measured=warehouse_jaw_points(px,camera,tilt,tick,diagnostics=diagnostics)
    if measured is None:
        return None
    result=contact_offsets(fit,*measured)
    if result is None:
        if diagnostics is not None:
            diagnostics.update(reason='jaw_contacts_not_on_opposite_halves',tip_pixels=px,
                               jaws_mm=measured[0].tolist(),cube_center_mm=np.asarray(fit['body_center_mm']).tolist())
        return None
    if diagnostics.get('jaw_linkage'):
        result['jaw_linkage']=diagnostics['jaw_linkage']
    return dict(result,tip_px=px,jaw_contour=diagnostics.get('contour',{}),cx=float(np.mean(result['depth_mm'])),
                bottom=float(np.mean(result['height_mm'])))


def _paired_floor_jaws(px,camera,tilt,tick,open_sample,nominal,*,diagnostics=None):
    """Use the stationary, wide-jaw range when only the aperture changed."""
    open_px=np.asarray(open_sample['tip_px'],float)
    opened=np.asarray(open_sample['jaw_ends_mm'],float)
    raw,gap=nominal
    delta=np.asarray(px,float)-open_px
    # Both tips may stay in the same pixels. Check the encoder here and
    # compare the measured span with the calibrated opening below.
    inward=np.array([delta[0,0],-delta[1,0]])
    minimum,maximum=WAREHOUSE_PROBE_NARROWING_TICKS
    tick_delta=open_sample['jaw_tick']-tick
    if not (minimum<=tick_delta<=maximum and np.min(inward)>=0. and
            np.max(inward)<=19. and np.max(np.abs(delta[:,1]))<=5.):
        if diagnostics is not None:
            diagnostics.update(reason='probe_image_motion_out_of_range',inward_px=inward.tolist(),
                               vertical_delta_px=delta[:,1].tolist(),jaw_tick_delta=tick_delta,
                               limits=dict(inward_px=[0.,19.],vertical_delta_px=[-5.,5.],
                                           jaw_tick_delta=[minimum,maximum]))
        return None
    k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
    uv=cv2.undistortPoints(np.asarray(px,float).reshape(-1,1,2),k,d).reshape(-1,2)
    rays=np.c_[uv,np.ones(2)]@warehouse_basis(tilt)
    if np.any(rays[:,1]>=-.2):
        if diagnostics is not None:
            diagnostics.update(reason='probe_rays_do_not_intersect_depth',ray_depth=rays[:,1].tolist(),limit=-.2)
        return None
    ends=rays*(opened[:,1]/rays[:,1])[:,None]
    span=float(ends[1,0]-ends[0,0])
    open_span=float(opened[1,0]-opened[0,0])
    if not (1.1<=open_span-span<=7.5 and abs(span-(gap+8.))<=1.45 and
            abs(float(raw[:,1].mean()-opened[:,1].mean()))<=3.6 and
            np.max(np.abs(ends[:,2]-opened[:,2]))<=1.65 and
            abs(float((ends-opened)[:,0].mean()))<=1.45):
        if diagnostics is not None:
            diagnostics.update(reason='probe_geometry_disagrees_with_open',span_reduction_mm=open_span-span,
                               span_fit_error_mm=abs(span-(gap+8.)),depth_change_mm=float(raw[:,1].mean()-opened[:,1].mean()),
                               height_delta_mm=(ends[:,2]-opened[:,2]).tolist(),lateral_change_mm=float((ends-opened)[:,0].mean()),
                               limits=dict(span_reduction_mm=[1.1,7.5],span_fit_error_mm=1.45,depth_change_mm=3.6,
                                           height_delta_mm=1.65,lateral_change_mm=1.45))
        return None
    return ends,span-8.


def floor_jaw_observation(frame, box, camera, tilt, tick, floor_edge, probe=False, previous=None,
                          open_sample=None, search_reference=None, *, diagnostics=None):
    """Measure the two contacts on the floor-supported cube's actual side planes."""
    if not 611<=tilt<=646:
        if diagnostics is not None:
            diagnostics.update(reason='camera_tilt_outside_jaw_calibration',tilt=tilt,limits=[611,646])
        return None
    front,bearing=floor_edge
    cos,sin=np.cos(bearing),np.sin(bearing)
    yaw=float(np.degrees(bearing))
    rotation=np.array([[cos,-sin,0.],[sin,cos,0.],[0.,0.,1.]])
    center=np.r_[front+15.*np.array([sin,-cos]),86.81-15.]
    # A perspective-skewed cube rectangle is not the jaw's optical axis.
    # Project the calibrated arm center at the measured target depth to
    # seed the sleeve search. Both measured contacts still need to
    # bracket the two side planes.
    ray=np.array([WAREHOUSE_PROBE_CENTER_X_MM,center[1],center[2]])@warehouse_basis(tilt).T
    if ray[2]<=30.:
        if diagnostics is not None:
            diagnostics.update(reason='jaw_axis_projection_depth',optical_depth_mm=float(ray[2]),minimum_mm=30.)
        return None
    k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
    axis_px=float(cv2.projectPoints(ray.reshape(1,3),np.zeros(3),np.zeros(3),k,d)[0][0,0,0])
    if not 315.<=axis_px<=347. or abs(axis_px-box['cx'])>WAREHOUSE_PICK_TOLERANCE_PX:
        if diagnostics is not None:
            diagnostics.update(reason='projected_jaw_axis_out_of_band' if not 315.<=axis_px<=347.
                               else 'projected_jaw_axis_not_near_cube',axis_px=axis_px,cube_center_px=box['cx'],
                               axis_limits_px=[315.,347.],center_difference_limit_px=WAREHOUSE_PICK_TOLERANCE_PX)
        return None
    jaw_box=dict(box,cx=axis_px)
    # A floor-confirmed cube can appear above the normal search band when
    # the camera tilts down. Project the band's boundary into this frame.
    min_bottom=205
    if box['bottom']<min_bottom and tilt>618:
        boundary=np.float64([[axis_px,min_bottom]])
        min_bottom=float(projected_tilt_pixels(boundary,camera,618,tilt)[0,1])
    allow_linkage=(not probe or previous is not None and open_sample is not None
                   and open_sample['jaw_tick']==previous[2]
                   and np.max(np.abs(np.subtract(open_sample['tip_px'],previous[0])))<=1.)
    live_search={}
    anchor_search=None
    px=_visible_jaw_pair(frame,jaw_box,tilt,tick,probe,previous,min_bottom=min_bottom,diagnostics=live_search,
                         allow_linkage=allow_linkage,camera=camera)
    if (px is None and search_reference is not None
            and all(abs(box[k]-search_reference[k])<=d for k,d in
                    (('cx',7.),('bottom',5.),('y',5.),('width',10.),('height',10.)))):
        # Shadow and a reflective finger can change the cube silhouette by
        # a couple of pixels. Reuse only the search window from the
        # floor-verified cube. The screws and offsets still come from now.
        anchor_search={} if diagnostics is not None or allow_linkage else None
        px=_visible_jaw_pair(frame,dict(search_reference,cx=axis_px),tilt,tick,
                             probe,previous,min_bottom=min_bottom,diagnostics=anchor_search,allow_linkage=allow_linkage,
                             camera=camera)
    if px is None:
        if diagnostics is not None:
            diagnostics.update(reason=(anchor_search or live_search).get('reason','no_visible_jaw_pair'),
                               axis_px=axis_px,live_search=live_search,anchor_search=anchor_search)
        return None
    linkage=(anchor_search or live_search or {}).get('jaw_linkage')
    if diagnostics is not None:
        diagnostics.update(tip_pixels=px,axis_px=axis_px)
        diagnostics['contour']=(anchor_search or live_search or {}).get('contour',{})
        if linkage:
            diagnostics['jaw_linkage']=linkage
        overlap_tip=(anchor_search or live_search).get('overlap_tip')
        if overlap_tip:
            diagnostics['overlap_tip']=overlap_tip
        tracker_fallback=(anchor_search or live_search).get('tracker_fallback')
        if tracker_fallback:
            diagnostics['tracker_fallback']=tracker_fallback
    measured=warehouse_jaw_points(px,camera,tilt,tick,diagnostics=diagnostics)
    if measured is None:
        return None
    raw_ends,raw_gap=measured
    if open_sample is not None:
        if not probe:
            if diagnostics is not None:
                diagnostics.update(reason='open_sample_provided_without_probe')
            return None
        measured=_paired_floor_jaws(px,camera,tilt,tick,open_sample,measured,diagnostics=diagnostics)
        if measured is None:
            return None
    ends,gap=measured
    fit=dict(body_center_mm=center,rotation=rotation,yaw_deg=yaw,tilt_deg=0.)
    result=contact_offsets(fit,ends,gap)
    if result is None:
        if diagnostics is not None:
            diagnostics.update(reason='jaw_contacts_not_on_opposite_halves',cube_center_mm=center.tolist(),jaw_ends_mm=ends.tolist())
        return None
    local=(ends-center)@rotation
    direction=local[1]-local[0]
    if direction[0]<30. or not (local[0,0]<-15. and local[1,0]>15.):
        if diagnostics is not None:
            diagnostics.update(reason='jaw_contacts_do_not_bracket_side_planes',jaw_lateral_mm=local[:,0].tolist(),
                               lateral_span_mm=float(direction[0]),cube_sides_mm=[-15.,15.])
        return None
    # The screws are outside the cube. Their depth is not the depth at
    # which the closing jaw line meets each cube side when it is rotated.
    fraction=(np.array([-15.,15.])-local[0,0])/direction[0]
    contacts=local[0]+fraction[:,None]*direction
    if open_sample is not None:
        raw_contact=contact_offsets(fit,raw_ends,raw_gap)
        if raw_contact is None:
            if diagnostics is not None:
                diagnostics.update(reason='uncorrected_probe_contacts_not_on_opposite_halves',
                                   raw_jaw_ends_mm=raw_ends.tolist(),cube_center_mm=center.tolist())
            return None
        result['open_clearance_mm']=min(result['open_clearance_mm'],raw_contact['open_clearance_mm'])
        result['paired_aperture']=True
        result['raw_depth_shift_mm']=float(((raw_ends-ends)@rotation)[:,1].mean())
    if diagnostics is not None and diagnostics.get('tracker_fallback',{}).get('reason')=='jaw_tip_on_cube_color':
        result['tip_reacquired_after_cube_edge']=diagnostics['tracker_fallback']
    if diagnostics is not None and diagnostics.get('overlap_tip'):
        result['overlap_tip']=diagnostics['overlap_tip']
    if linkage:
        result['jaw_linkage']=linkage
    if (anchor_search or live_search or {}).get('contour',{}).get('method'):
        result['jaw_contour']=(anchor_search or live_search)['contour']
    return dict(result,depth_mm=contacts[:,1].tolist(),height_mm=contacts[:,2].tolist(),
                tip_px=px,cx=float(contacts[:,1].mean()),bottom=float(contacts[:,2].mean()),
                floor_relative=True,jaw_tick=tick,jaw_ends_mm=ends.tolist(),
                floor_center_mm=center.tolist(),floor_center_x_mm=float(center[0]),
                measured_jaw_axis_x_mm=float(ends[:,0].mean()))


def angled_jaw_room(top_deg, floor_deg, tick, offset_mm, *, minimum_mm, measured_gap=None):
    """Envelope of a 30 mm square along the closing axis, including both corners."""
    if (not np.all(np.isfinite([top_deg,floor_deg,tick,offset_mm,minimum_mm])) or
            not 465<=tick<=WAREHOUSE_MAX_OPEN_TICK or abs(top_deg-floor_deg)>4. or
            max(abs(top_deg),abs(floor_deg))>43. or minimum_mm<OPEN_SIDE_CLEARANCE_MM):
        return None
    angle=np.deg2rad(max(abs(top_deg),abs(floor_deg)))
    span=float(30.*(np.cos(angle)+np.sin(angle)))
    gap=39.+(tick-474)*WAREHOUSE_JAW_MM_PER_TICK
    if measured_gap is not None:
        if not np.isfinite(measured_gap) or measured_gap<=0.:
            return None
        gap=min(gap,float(measured_gap))
    left=(gap-span)/2.+offset_mm
    right=(gap-span)/2.-offset_mm
    return dict(top_deg=float(top_deg),floor_deg=float(floor_deg),jaw_tick=tick,
                gap_mm=gap,cube_span_mm=span,offset_mm=float(offset_mm),
                left_mm=float(left),right_mm=float(right),minimum_mm=minimum_mm,
                fits=bool(min(left,right)>=minimum_mm))


def angled_contact_room(reference,observation,minimum_mm):
    """Check the live screw pair in the arm frame, not the rotated cube frame."""
    if not observation.get('floor_relative'):
        return None
    ends=np.asarray(observation.get('jaw_ends_mm'),float)
    if ends.shape!=(2,3) or not np.all(np.isfinite(ends)):
        return None
    offset=observation['floor_center_x_mm']-ends[:,0].mean()
    return angled_jaw_room(reference.fit['yaw_deg'],observation['yaw_deg'],observation['jaw_tick'],
                           offset,minimum_mm=minimum_mm,measured_gap=ends[1,0]-ends[0,0]-8.)


def angled_contact_ready(o):
    # Opposite offsets of +/-15*tan(yaw) are expected for a centered grip.
    # Both contact points must still be well inside their own side faces.
    depth,height=np.asarray(o['depth_mm']),np.asarray(o['height_mm'])
    return bool(depth.shape==height.shape==(2,) and np.all(np.isfinite([depth,height]))
                and abs(depth.mean())<=GRIP_POSITION_LIMIT_MM and max(abs(height))<=GRIP_POSITION_LIMIT_MM
                and np.ptp(height)<=2.8
                and max(np.hypot(depth,height))<=10. and o['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM)


def verify_reframed_yaw(frame,sample,camera,previous_edge,yaw_readings,miss):
    """Match the new top and floor bearings to the stationary cube before descent."""
    if sample is None:
        return None
    ref=sample['ref']
    if ref.floor_edge is None:
        return miss('floor_edge_missing')
    point,bearing=ref.floor_edge
    yaw=warehouse_yaw(frame,sample['box'],camera,ref.tilt)
    yaw_limit=WAREHOUSE_CUBE_YAW_MAX_DEG
    yaw_readings.clear()
    yaw_readings.update(top_deg=None if yaw is None or not np.isfinite(yaw) else float(yaw),
                        floor_deg=float(np.degrees(bearing)),limit_deg=yaw_limit)
    if yaw is None or not np.isfinite(yaw):
        return miss('top_yaw_unavailable')
    if abs(yaw)>yaw_limit:
        return miss('top_yaw_outside_limit')
    if abs(yaw-np.degrees(bearing))>4.:
        return miss('top_floor_yaw_disagree')
    if previous_edge is not None:
        yaw_readings.update(shift_mm=float(np.linalg.norm(point-previous_edge[0])),
                            shift_deg=float(abs(np.degrees(bearing-previous_edge[1]))))
        if yaw_readings['shift_mm']>4. or yaw_readings['shift_deg']>4.:
            return miss('floor_match_changed')
    sample['stability_coordinates']=[*point,yaw]
    return sample


def anchored_floor_reference(frame,box,camera,tilt,*,angled=False):
    """Validate an isolated floor cube when the full six-point pose is unstable."""
    if (not 611<=tilt<=646 or not warehouse_cube_in_view(box['cx']) or not (208 if angled else 245)<=box['bottom']<=(352 if angled else 340)
            or box['clipped'] or box.get('partitioned') or box.get('occluded') or box.get('unresolved')):
        return None
    top=warehouse_top_face(frame,box,camera,tilt)
    if top is None:
        from cube_instances import _red_mask
        from placement_wall_check import _front_top
        try:
            top=_front_top(frame,_red_mask(frame)!=0,box)
        except (ValueError,IndexError):
            return None
    yaw=warehouse_yaw(frame,box,camera,tilt)
    if yaw is None or not (15.<abs(yaw)<=43. if angled else abs(yaw)<=WAREHOUSE_CUBE_YAW_MAX_DEG):
        return None
    try:
        top_xy=warehouse_planar_points(top['top_corners_px'],camera,tilt,30.)
        edge=warehouse_floor_front(frame,box,camera,tilt,yaw,wide_yaw=True)
    except ValueError:
        return None
    lengths=np.linalg.norm(np.roll(top_xy,-1,axis=0)-top_xy,axis=1)
    if (np.min(lengths)<19.5 or np.max(lengths)>36. or np.max(lengths)/np.min(lengths)>1.34
            or edge is None or abs(np.degrees(edge[1])-yaw)>4.
            or np.linalg.norm(top_xy[np.argsort(top_xy[:,1])[-2:]].mean(axis=0)-edge[0])>11.):
        return None
    try:
        return FloorReference(frame,box,None,dict(yaw_deg=yaw,floor_only=True,angled=angled),tilt,camera=camera)
    except ValueError:
        return None


def green_outline_edge(frame,box,camera,tilt):
    """Use the selected green footprint, independent of any top-face crease."""
    from cube_instances import _pickup_footprint
    if (not _pickup_footprint(box) or any(box.get(k) for k in
            ('clipped','partitioned','occluded')) or not 611<=tilt<=646):
        return None
    x,y,w,h=(box[k] for k in ('x','y','width','height'))
    if x<0 or y<0 or x+w>frame.shape[1] or y+h>=frame.shape[0]:
        return None
    # tracking_view maps only the requested colour to the common tracking mask.
    mask=_red_mask(frame[y:y+h,x:x+w])
    if cv2.countNonZero(mask)<max(1550,.30*w*h):
        return None
    edge=warehouse_floor_front(frame,box,camera,tilt,None,wide_yaw=True)
    if edge is not None:
        return edge,False
    # A broken bottom line still gives the front depth from the silhouette.
    # Use the closing axis as the approach direction, not a measured yaw.
    cols=np.flatnonzero(mask.any(axis=0))
    mid=cols[(cols>=.25*w)&(cols<=.75*w)]
    if len(mid)<.25*w:
        return None
    rows=y+h-1-np.argmax(mask[::-1,mid],axis=0)
    bottom=float(np.median(rows))
    if bottom<y+.70*h:
        return None
    front=warehouse_planar_points([[box['cx'],bottom]],camera,tilt)[0]
    if np.all(np.isfinite(front)):
        return (front,0.),True


def green_outline_reference(frame,box,camera,tilt):
    try:
        found=green_outline_edge(frame,box,camera,tilt)
        if found is None:
            return None
        edge,estimated=found
        yaw=float(np.degrees(edge[1]))
        fit=dict(green_outline=True,floor_only=True,yaw_deg=yaw,
                 yaw_estimated=estimated,angled=abs(yaw)>15.)
        return FloorReference(frame,box,None,fit,tilt,camera=camera)
    except ValueError:
        return None


class FloorReference:
    """Ensure the cube has not moved since measuring its complete 30 mm shape."""

    def __init__(self, before, box, marks, fit, tilt, camera=None):
        self.fit,self.tilt,self.box=fit,tilt,box
        self.initial_width=box['width']
        self.floor_camera=(camera if 611<=tilt<=646 and not
                           (box['clipped'] or box.get('partitioned') or box.get('occluded')
                            or box.get('unresolved')) else None)
        self.floor_edge=self._floor_edge(before,box)
        if marks is None:
            if self.floor_edge is None:
                raise ValueError('큐브 밑변 기준을 만들 수 없습니다.')
            return
        self.old=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY)
        m=np.zeros_like(self.old)
        polygon=np.asarray(marks,float)[[0,1,2,3]]
        central=polygon*.63+polygon.mean(axis=0)*.37
        cv2.fillConvexPoly(m,np.rint(central).astype(np.int32),255)
        self.points=cv2.goodFeaturesToTrack(self.old,55,.015,4,mask=m)
        if self.points is None or len(self.points)<12:
            raise ValueError('큐브 앞면에서 정지 여부를 확인할 특징점이 부족합니다.')

    def _floor_edge(self, frame, box, reference_yaw=None, *, yaw_limit_deg=4., diagnostics=None):
        if self.floor_camera is None:
            return None
        yaw=self.fit['yaw_deg'] if reference_yaw is None else reference_yaw
        try:
            options={} if diagnostics is None else dict(diagnostics=diagnostics)
            if self.fit.get('green_outline'):
                found=green_outline_edge(frame,box,self.floor_camera,self.tilt)
                match=found[0] if found is not None else None
                if match is None and diagnostics is not None:
                    diagnostics.update(reason='green_outline_missing')
            else:
                match=warehouse_floor_front(frame,box,self.floor_camera,self.tilt,yaw,wide_yaw=True,**options)
        except ValueError:
            if diagnostics is not None:
                diagnostics.update(reason='floor_edge_projection_failed',tilt_tick=self.tilt)
            return None
        if match is not None:
            measured=float(np.degrees(match[1]))
            absolute_limit=43. if self.fit.get('angled') else CUBE_FACE_ABSOLUTE_YAW_LIMIT_DEG
            if abs(measured)<=absolute_limit and abs(measured-yaw)<=yaw_limit_deg:
                return match
            if reference_yaw is None and abs(measured)<=WAREHOUSE_CUBE_YAW_MAX_DEG and abs(measured-yaw)<=7.5:
                # The separate top and floor rays can agree even when the
                # fit to all six points estimates a slightly different yaw.
                top=warehouse_yaw(frame,box,self.floor_camera,self.tilt)
                if top is not None and abs(top-measured)<=4.:
                    return match
            if diagnostics is not None:
                diagnostics.update(reason='floor_edge_yaw_outside_limit',actual_yaw_deg=measured,
                                   reference_yaw_deg=yaw,delta_deg=abs(measured-yaw),limit_deg=yaw_limit_deg,
                                   excess_deg=max(0.,abs(measured-yaw)-yaw_limit_deg),absolute_limit_deg=absolute_limit,
                                   absolute_excess_deg=max(0.,abs(measured)-absolute_limit))
        return None

    def _nearby_floor_box(self,frame,*,reacquire=False,diagnostics=None):
        from cube_instances import warehouse_instances
        old=self.box
        # An open metal finger can join the color mask at one side. Only
        # tolerate that wider silhouette when top and floor geometry are
        # independently checked by floor_reacquire.
        width_tolerance=max(10.,min(18.,.20*old['width'])) if reacquire else 10.
        center_tolerance=FLOOR_BOX_CENTER_LIMIT_PX
        visible=warehouse_instances(frame,single_cube=True)
        # This is a recheck of an already measured cube. Shape uncertainty
        # alone does not invalidate a unique match to its measured footprint.
        excluded=('clipped','partitioned','occluded')
        boxes=[b for b in visible
               if not any(b.get(key) for key in excluded)
               and abs(b['cx']-old['cx'])<=center_tolerance and abs(b['y']-old['y'])<=FLOOR_BOX_EDGE_LIMIT_PX
               and abs(b['bottom']-old['bottom'])<=FLOOR_BOX_EDGE_LIMIT_PX
               and (abs(b['width']-self.initial_width)<=10. or
                    -10.<=b['width']-old['width']<=width_tolerance)]
        if len(boxes)==1:
            return boxes[0]
        if diagnostics is not None:
            candidates=[]
            for b in sorted(visible,key=lambda b:abs(b['cx']-old['cx'])+abs(b['bottom']-old['bottom']))[:3]:
                candidates.append(dict(
                    center=pick_reference_measurement(b['cx'],old['cx'],center_tolerance),
                    top=pick_reference_measurement(b['y'],old['y'],FLOOR_BOX_EDGE_LIMIT_PX),
                    bottom=pick_reference_measurement(b['bottom'],old['bottom'],FLOOR_BOX_EDGE_LIMIT_PX),
                    width_from_initial=pick_reference_measurement(b['width'],self.initial_width,10.),
                    width_from_reference=pick_reference_measurement(b['width'],old['width'],
                                                                     width_tolerance if b['width']>=old['width'] else 10.),
                    unresolved=bool(b.get('unresolved')),
                    excluded_flags=[key for key in excluded if b.get(key)]))
            diagnostics.update(reason=('cube_candidates_missing' if not visible else
                                       'cube_candidates_ambiguous' if boxes else 'cube_candidate_outside_window'),
                               actual_matching_candidates=len(boxes),required_candidates=1,
                               candidate_count_difference=len(boxes)-1,
                               actual_detected_candidates=len(visible),
                               closest_candidate_px=candidates[0] if candidates else None,candidates_px=candidates)
        return None

    def floor_match(self, frame, *, position_tolerance_mm=FLOOR_RECHECK_POSITION_LIMIT_MM, diagnostics=None):
        """Use the stationary lower outline, which stays visible under jaw shadows."""
        if self.floor_edge is None:
            return None
        options={} if diagnostics is None else dict(diagnostics=diagnostics)
        box=self._nearby_floor_box(frame,**options)
        if box is None:
            return None
        # The original floor edge was already cross-checked against the 3D
        # fit. Track that same measured line during shadows and small changes
        # in edge sampling, rather than reapplying the 3D estimate every time.
        edge=self._floor_edge(frame,box,np.degrees(self.floor_edge[1]),
                              yaw_limit_deg=FLOOR_RECHECK_YAW_LIMIT_DEG,**options)
        if edge is None:
            return None
        if not self._check_floor_reference_delta(edge,position_tolerance_mm,FLOOR_RECHECK_YAW_LIMIT_DEG,
                                                 diagnostics=diagnostics):
            return None
        return box,edge

    def _check_floor_reference_delta(self,edge,position_limit,yaw_limit,*,depth_limit=None,top_yaw=None,diagnostics=None):
        xy,angle=self.floor_edge
        delta=edge[0]-xy
        position=float(np.linalg.norm(delta))
        yaw=float(np.degrees(edge[1]))
        measurements=dict(position=pick_reference_measurement(position,0.,position_limit),
                          yaw=pick_reference_measurement(yaw,np.degrees(angle),yaw_limit))
        if depth_limit is not None:
            measurements['depth']=pick_reference_measurement(edge[0][1],xy[1],depth_limit)
        if top_yaw is not None:
            measurements['floor_top_yaw']=pick_reference_measurement(yaw,top_yaw,3.)
        exceeded={key:value for key,value in measurements.items() if value['excess']>0.}
        if exceeded and diagnostics is not None:
            diagnostics.update(reason='cube_floor_measurement_outside_limit',reference_xy_mm=xy.tolist(),
                               actual_xy_mm=edge[0].tolist(),delta_xy_mm=delta.tolist(),exceeded=exceeded)
        return not exceeded

    def floor_reacquire(self,frame,*,diagnostics=None):
        """Re-measure one nearby cube without assuming its yaw stayed fixed."""
        if self.floor_edge is None:
            return None
        options={} if diagnostics is None else dict(diagnostics=diagnostics)
        box=self._nearby_floor_box(frame,reacquire=True,**options)
        if box is None:
            return None
        if self.fit.get('green_outline'):
            edge=self._floor_edge(frame,box,np.degrees(self.floor_edge[1]),
                                  yaw_limit_deg=FLOOR_RECHECK_YAW_LIMIT_DEG,**options)
            if edge is not None and self._check_floor_reference_delta(
                    edge,FLOOR_RECHECK_POSITION_LIMIT_MM,FLOOR_RECHECK_YAW_LIMIT_DEG,
                    depth_limit=2.2,diagnostics=diagnostics):
                return box,edge
            return None
        top_yaw=warehouse_yaw(frame,box,self.floor_camera,self.tilt)
        top_limit=43. if self.fit.get('angled') else CUBE_FACE_ABSOLUTE_YAW_LIMIT_DEG
        if top_yaw is None or abs(top_yaw)>top_limit:
            if diagnostics is not None:
                diagnostics.update(reason='cube_top_yaw_unavailable' if top_yaw is None else 'cube_top_yaw_outside_limit',
                                   yaw=dict(actual=None,limit=top_limit) if top_yaw is None else
                                   pick_reference_measurement(top_yaw,0.,top_limit))
            return None
        edge=self._floor_edge(frame,box,top_yaw,**options)
        # Both passes share the displacement limit. Reacquisition also
        # checks depth and independent agreement with the top edge.
        if edge is None or not self._check_floor_reference_delta(
                edge,FLOOR_RECHECK_POSITION_LIMIT_MM,FLOOR_RECHECK_YAW_LIMIT_DEG,
                depth_limit=2.2,top_yaw=top_yaw,diagnostics=diagnostics):
            return None
        return box,edge

    def with_floor_match(self,box,edge):
        updated=copy(self)
        updated.box,updated.floor_edge=box,edge
        return updated

    def unchanged(self, frame, *, diagnostics=None):
        if self.floor_edge is not None:
            options={} if diagnostics is None else dict(diagnostics=diagnostics)
            return self.floor_match(frame,**options) is not None
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        opts=dict(winSize=(17,17),maxLevel=1)
        follow,ok,err=cv2.calcOpticalFlowPyrLK(self.old,gray,self.points,None,**opts)
        if follow is None:
            if diagnostics is not None:
                diagnostics.update(reason='cube_features_forward_tracking_failed',actual_matches=0,minimum_matches=12)
            return False
        back,okb,_=cv2.calcOpticalFlowPyrLK(gray,self.old,follow,None,**opts)
        if back is None:
            if diagnostics is not None:
                diagnostics.update(reason='cube_features_reverse_tracking_failed',actual_matches=0,minimum_matches=12)
            return False
        good=(ok.ravel()!=0)&(okb.ravel()!=0)&(err.ravel()<25.)&(
            np.linalg.norm((back-self.points)[:,0],axis=1)<=1.05)
        count=int(np.sum(good))
        if count<12:
            if diagnostics is not None:
                diagnostics.update(reason='cube_feature_matches_insufficient',actual_matches=count,minimum_matches=12,
                                   missing_matches=12-count)
            return False
        delta=(follow-self.points)[good,0]
        motion=np.median(delta,axis=0)
        drift=float(np.max(np.abs(motion)))
        scatter=float(np.median(np.linalg.norm(delta-motion,axis=1)))
        unchanged=drift<=2.4 and scatter<=1.5
        if not unchanged and diagnostics is not None:
            diagnostics.update(reason='cube_feature_motion_outside_limit',
                               drift_px=pick_reference_measurement(drift,0.,2.4),
                               scatter_px=pick_reference_measurement(scatter,0.,1.5))
        return unchanged


def pick_reference_measurement(actual,reference,limit):
    delta=abs(float(actual)-float(reference))
    return dict(actual=float(actual),reference=float(reference),delta=delta,limit=limit,excess=max(0.,delta-limit))
