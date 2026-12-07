"""Verify gripper contact in the cube's own coordinate system."""

from itertools import combinations
from copy import copy

import cv2
import numpy as np

from loading_vision import (projected_tilt_pixels, top_face, warehouse_basis, warehouse_cube_profile,
                            warehouse_floor_front, warehouse_yaw,
                            warehouse_jaw_pixels, warehouse_jaw_points, warehouse_paired_fasteners,
                            warehouse_planar_points, WAREHOUSE_MAX_OPEN_TICK)

# Measured closed-axis reference in the local warehouse floor calibration.
WAREHOUSE_PROBE_CENTER_X_MM = 16.25


def pose(corners, camera, tilt, max_yaw=13.):
    fit=warehouse_cube_profile(corners,camera,tilt,top_visible=True)
    if fit is None or fit['rms_px']>2.6 or fit['tilt_deg']>9. or abs(fit['yaw_deg'])>max_yaw:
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
    top=top_face(frame,box)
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
            box.get('occluded') or not 611<=tilt<=646 or not 315<=box['cx']<=347 or
            not 245<=box['bottom']<=352):
        return None
    top=top_face(frame,box)
    if top is None:
        return None
    uv=np.float64(top['top_corners_px'])
    inferred=warehouse_yaw(frame,box,camera,tilt)
    if inferred is None or abs(inferred)>17.:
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
        fit=pose(marks,camera,tilt,max_yaw=15.5)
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


def centered(observation,isolated_faces=False):
    if observation is None:
        return False
    o=observation
    stable_height=(o['tilt_deg']<=8. and max(abs(v) for v in o['height_mm'])<=3.5 and
                   np.ptp(o['height_mm'])<=2.8)
    if not stable_height:
        return False
    offsets=o['depth_mm']
    if abs(o['lateral_mm'])<=2.8 and abs(o['yaw_deg'])<=9. and max(map(abs,offsets))<=3.5:
        return True
    # Across a 30 mm cube, a 15 degree yaw shifts the two contacts in
    # opposite directions by about 4 mm. Verify both measured contacts,
    # not the angle alone, with a stricter lateral and clearance check.
    floor_contacts=bool(o.get('floor_relative'))
    return (isolated_faces and abs(o['yaw_deg'])<=15.5
            and abs(o['lateral_mm'])<=(1.9 if floor_contacts else 1.5)
            and max(map(abs,offsets))<=(4.5 if floor_contacts else 4.25)
            and abs(np.mean(offsets))<=1.1
            and o['open_clearance_mm']>=(.75 if floor_contacts else .5))


def floor_reach_extension(o,available_mm):
    """Predict an open-jaw forward translation in the measured cube frame."""
    if (not o.get('floor_relative') or not 3.<=o['cx']<=12. or
            abs(o['yaw_deg'])>15.5 or abs(o['lateral_mm'])>4.8 or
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


def floor_visual_feedback_step(o, minimum_mm, maximum_mm, *, keep_height=False):
    """Convert the two measured contact errors into one checked arm step."""
    yaw=np.deg2rad(o['yaw_deg'])
    # Move in the calibrated arm plane. A length along the cube's face is
    # not exactly a length along the arm when the faces are slightly turned.
    advance=float(np.mean(o['depth_mm'])*np.cos(yaw))
    dx=float(np.clip(advance,min(0.,minimum_mm),max(0.,maximum_mm)))
    dz=0. if keep_height else float(np.clip(.8*np.mean(o['height_mm']),-5.,4.5))
    for _ in range(5):
        sideways=o['lateral_mm']-dx*np.sin(yaw)
        clearance=o['open_clearance_mm']+abs(o['lateral_mm'])-abs(sideways)
        if clearance>=.55:
            break
        dx*=.5
    else:
        dx=0.
    return dx,dz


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


def floor_probe_trim(o):
    """Suggest one short translation only if it predicts two cleared center contacts."""
    if (not o.get('floor_relative') or o['open_clearance_mm']<.9 or
            abs(o['yaw_deg'])>15.5 or abs(o['lateral_mm'])>2.3):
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


def centered_for_lift(o):
    """Check actual contacts at the probe aperture, not just a reachable pose."""
    return (abs(o['lateral_mm'])<=1.5 and o['tilt_deg']<=8.
            and abs(o['yaw_deg'])<=10.5 and o['open_clearance_mm']>=1.05
            and max(map(abs,o['depth_mm']))<=3.15 and abs(np.mean(o['depth_mm']))<=1.2
            and max(map(abs,o['height_mm']))<=2.1 and abs(np.mean(o['height_mm']))<=1.25
            and np.ptp(o['height_mm'])<=1.8)


def central_in_both_views(opened,probe):
    """Two measured apertures must place each contact in the central 6 mm."""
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
        if (max(map(abs,obs['depth_mm']))>3. or max(map(abs,obs['height_mm']))>2.1 or
                abs(obs['lateral_mm'])>1.5 or obs['open_clearance_mm']<1.05 or
                obs['tilt_deg']>8. or np.ptp(obs['height_mm'])>1.8):
            return False
    return all(np.max(np.abs(np.subtract(opened[key],probe[key])))<=1.
               for key in ('depth_mm','height_mm'))


def far_midface_contact(opened,probe):
    """Two views of a 30 mm cube, with both probe contacts in its central 6 mm."""
    if not opened or not opened.get('floor_relative') or not probe.get('paired_aperture'):
        return False
    for o in (opened,probe):
        if (abs(o['yaw_deg'])>9. or o['tilt_deg']>6. or abs(o['lateral_mm'])>1.5
                or o['open_clearance_mm']<1.3 or max(map(abs,o['depth_mm']))>3.8
                or max(map(abs,o['height_mm']))>2.6):
            return False
    return (max(map(abs,probe['depth_mm']))<=3. and max(map(abs,probe['height_mm']))<=2. and
            abs(opened['yaw_deg']-probe['yaw_deg'])<=2. and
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


def floor_contact_trim_for_lift(o):
    """Propose an open-jaw trim that would put both contacts inside lift limits."""
    if not o.get('floor_relative') or o['open_clearance_mm']<1.05 or abs(o['yaw_deg'])>10.5:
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
    for dx in choices:
        # If both measured tips overshot in depth, a short retreat is clear
        # of the cube. Keep the smaller bound for any movement toward it.
        retreat=dx<0. and max(o['depth_mm'])<-.75 and min(o['depth_mm'])>=-6.5
        if abs(dx)>(4. if retreat else 2.8) or np.hypot(dx,dz)<(.64 if o.get('paired_aperture') else 1.05):
            continue
        lateral=float(o['lateral_mm']-dx*np.sin(theta))
        predicted=dict(o,depth_mm=(np.asarray(o['depth_mm'])-dx/np.cos(theta)).tolist(),
                       height_mm=(np.asarray(o['height_mm'])-dz).tolist(),lateral_mm=lateral,
                       open_clearance_mm=o['open_clearance_mm']+abs(o['lateral_mm'])-abs(lateral))
        if centered_for_lift(predicted):
            return dx,dz
    return None


def floor_lateral_trim_for_lift(o,opened=None):
    """A small sideways miss with depth and height already recoverable."""
    clear=(o['open_clearance_mm']>=.65 or
           o.get('paired_aperture') and opened is not None and opened.get('floor_relative') and
           opened['open_clearance_mm']>=1.35 and o['open_clearance_mm']>=.20)
    if (o.get('floor_relative') and 1.5<abs(o['lateral_mm'])<=3.2 and
            abs(o['yaw_deg'])<=8. and clear and
            max(map(abs,o['depth_mm']))<=3.8 and max(map(abs,o['height_mm']))<=3.):
        return o['lateral_mm']
    return None


def jaw_tip_reference(frame, points, aperture):
    """Remember each screw patch only from a geometrically accepted pair."""
    mono=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    return (tuple(map(tuple,points)),tuple(mono[y-7:y+8,x-7:x+8].copy() for x,y in points),aperture)


def _tracked_tip_pair(frame, box, aperture, previous, probe):
    points, patches, old_aperture=previous
    mono=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    hits=[]
    for i,((x,y),patch) in enumerate(zip(points,patches)):
        # The jaws can only move a short distance during a single
        # correction or probe; keep each independent screw's identity.
        nudge=int(round(max(-16.,min(16.,.64*(old_aperture-aperture)))))*(1 if i==0 else -1)
        x0,y0=max(0,x+nudge-21),max(0,y-39)
        x1,y1=min(mono.shape[1],x+nudge+22),min(mono.shape[0],y+40)
        if patch.shape!=(15,15) or min(x1-x0,y1-y0)<17:
            return None
        g=cv2.matchTemplate(mono[y0:y1,x0:x1],patch,cv2.TM_CCOEFF_NORMED)
        _,score,_,(xx,yy)=cv2.minMaxLoc(g)
        g[max(0,yy-6):yy+7,max(0,xx-6):xx+7]=-1.
        if score<.72 or score-cv2.minMaxLoc(g)[1]<.055:
            return None
        hits.append((x0+xx+7,y0+yy+7))
    (lx,ly),(rx,ry)=hits
    if (not (96 if probe else 108)<=rx-lx<=191+max(0.,aperture-481)*.88 or abs(ly-ry)>7 or
            abs((lx+rx)*.5-box['cx'])>14. or lx>=box['cx']-25 or rx<=box['cx']+25):
        return None
    return hits


def _visible_jaw_pair(frame, box, tilt, tick, probe=False, previous=None, *, min_bottom=205):
    px=None
    if previous is not None and 611<=tilt<=646 and (436 if probe else 465)<=tick<=WAREHOUSE_MAX_OPEN_TICK:
        px=_tracked_tip_pair(frame,box,tick,previous,probe)
    if px is None:
        px=warehouse_jaw_pixels(frame,box,tilt,tick,probe=probe,mid_near=True,min_bottom=min_bottom)
        if px is None:
            px=warehouse_paired_fasteners(frame,box,tilt,tick,probe=probe,min_bottom=min_bottom)
        if px is not None and previous is not None:
            points,_,old_aperture=previous
            move=abs(old_aperture-tick)
            if any(abs(new[0]-old[0])>22+move*.7 or abs(new[1]-old[1])>40
                   for new,old in zip(px,points)):
                return None
    return px


def jaw_observation(frame, box, camera, tilt, tick, fit, probe=False, previous=None):
    px=_visible_jaw_pair(frame,box,tilt,tick,probe,previous)
    measured=warehouse_jaw_points(px,camera,tilt,tick)
    if measured is None:
        return None
    result=contact_offsets(fit,*measured)
    if result is None:
        return None
    return dict(result,tip_px=px,cx=float(np.mean(result['depth_mm'])),
                bottom=float(np.mean(result['height_mm'])))


def _paired_floor_jaws(px,camera,tilt,tick,open_sample,nominal):
    """Use the stationary, wide-jaw range when only the aperture changed."""
    open_px=np.asarray(open_sample['tip_px'],float)
    opened=np.asarray(open_sample['jaw_ends_mm'],float)
    raw,gap=nominal
    delta=np.asarray(px,float)-open_px
    # A screw may stay in the same pixel while its partner moves inward.
    # Verify narrowing of the pair, then verify its physical span below.
    inward=np.array([delta[0,0],-delta[1,0]])
    if not (4<=open_sample['jaw_tick']-tick<=29 and
            np.min(inward)>=0. and np.max(inward)<=19. and inward.sum()>=3. and
            np.max(np.abs(delta[:,1]))<=5.):
        return None
    k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
    uv=cv2.undistortPoints(np.asarray(px,float).reshape(-1,1,2),k,d).reshape(-1,2)
    rays=np.c_[uv,np.ones(2)]@warehouse_basis(tilt)
    if np.any(rays[:,1]>=-.2):
        return None
    ends=rays*(opened[:,1]/rays[:,1])[:,None]
    span=float(ends[1,0]-ends[0,0])
    open_span=float(opened[1,0]-opened[0,0])
    if not (1.1<=open_span-span<=7.5 and abs(span-(gap+8.))<=1.45 and
            abs(float(raw[:,1].mean()-opened[:,1].mean()))<=3.6 and
            np.max(np.abs(ends[:,2]-opened[:,2]))<=1.65 and
            abs(float((ends-opened)[:,0].mean()))<=1.45):
        return None
    return ends,span-8.


def floor_jaw_observation(frame, box, camera, tilt, tick, floor_edge, probe=False, previous=None,
                          open_sample=None):
    """Measure the two contacts on the floor-supported cube's actual side planes."""
    if not 611<=tilt<=646:
        return None
    front,bearing=floor_edge
    cos,sin=np.cos(bearing),np.sin(bearing)
    yaw=float(np.degrees(bearing))
    rotation=np.array([[cos,-sin,0.],[sin,cos,0.],[0.,0.,1.]])
    center=np.r_[front+15.*np.array([sin,-cos]),86.81-15.]
    # A perspective-skewed cube rectangle is not the jaw's optical axis.
    # Project the calibrated arm center at the measured target depth to
    # seed the fastener search. Each screw still needs a live template
    # match and the measured pair still needs to bracket both side planes.
    ray=np.array([WAREHOUSE_PROBE_CENTER_X_MM,center[1],center[2]])@warehouse_basis(tilt).T
    if ray[2]<=30.:
        return None
    k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
    axis_px=float(cv2.projectPoints(ray.reshape(1,3),np.zeros(3),np.zeros(3),k,d)[0][0,0,0])
    if not 315.<=axis_px<=347. or abs(axis_px-box['cx'])>24.:
        return None
    jaw_box=dict(box,cx=axis_px)
    # A floor-confirmed cube can appear above the normal search band when
    # the camera tilts down. Project the band's boundary into this frame.
    min_bottom=205
    if box['bottom']<min_bottom and tilt>618:
        boundary=np.float64([[axis_px,min_bottom]])
        min_bottom=float(projected_tilt_pixels(boundary,camera,618,tilt)[0,1])
    px=_visible_jaw_pair(frame,jaw_box,tilt,tick,probe,previous,min_bottom=min_bottom)
    measured=warehouse_jaw_points(px,camera,tilt,tick)
    if measured is None:
        return None
    raw_ends,raw_gap=measured
    if open_sample is not None:
        if not probe:
            return None
        measured=_paired_floor_jaws(px,camera,tilt,tick,open_sample,measured)
        if measured is None:
            return None
    ends,gap=measured
    fit=dict(body_center_mm=center,rotation=rotation,yaw_deg=yaw,tilt_deg=0.)
    result=contact_offsets(fit,ends,gap)
    if result is None:
        return None
    local=(ends-center)@rotation
    direction=local[1]-local[0]
    if direction[0]<30. or not (local[0,0]<-15. and local[1,0]>15.):
        return None
    # The screws are outside the cube. Their depth is not the depth at
    # which the closing jaw line meets each cube side when it is rotated.
    fraction=(np.array([-15.,15.])-local[0,0])/direction[0]
    contacts=local[0]+fraction[:,None]*direction
    if open_sample is not None:
        raw_contact=contact_offsets(fit,raw_ends,raw_gap)
        if raw_contact is None:
            return None
        result['open_clearance_mm']=min(result['open_clearance_mm'],raw_contact['open_clearance_mm'])
        result['paired_aperture']=True
        result['raw_depth_shift_mm']=float(((raw_ends-ends)@rotation)[:,1].mean())
    return dict(result,depth_mm=contacts[:,1].tolist(),height_mm=contacts[:,2].tolist(),
                tip_px=px,cx=float(contacts[:,1].mean()),bottom=float(contacts[:,2].mean()),
                floor_relative=True,jaw_tick=tick,jaw_ends_mm=ends.tolist())


def anchored_floor_reference(frame,box,camera,tilt):
    """Validate an isolated floor cube when the full six-point pose is unstable."""
    if (not 611<=tilt<=646 or not 315<=box['cx']<=347 or not 245<=box['bottom']<=325
            or box['clipped'] or box.get('partitioned') or box.get('occluded') or box.get('unresolved')):
        return None
    top=top_face(frame,box)
    if top is None:
        from cube_instances import _red_mask
        from placement_wall_check import _front_top
        try:
            top=_front_top(frame,_red_mask(frame)!=0,box)
        except (ValueError,IndexError):
            return None
    yaw=warehouse_yaw(frame,box,camera,tilt)
    if yaw is None or abs(yaw)>13.:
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
        return FloorReference(frame,box,None,dict(yaw_deg=yaw,floor_only=True),tilt,camera=camera)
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

    def _floor_edge(self, frame, box, reference_yaw=None):
        if self.floor_camera is None:
            return None
        yaw=self.fit['yaw_deg'] if reference_yaw is None else reference_yaw
        try:
            match=warehouse_floor_front(frame,box,self.floor_camera,self.tilt,
                                       yaw,wide_yaw=True)
        except ValueError:
            return None
        if match is not None:
            measured=float(np.degrees(match[1]))
            if abs(measured)<=15.5 and abs(measured-yaw)<=4.:
                return match
            if reference_yaw is None and abs(measured)<=12. and abs(measured-yaw)<=7.5:
                # The separate top and floor rays can agree even when the
                # fit to all six points estimates a slightly different yaw.
                top=warehouse_yaw(frame,box,self.floor_camera,self.tilt)
                if top is not None and abs(top-measured)<=4.:
                    return match
        return None

    def _nearby_floor_box(self,frame,*,reacquire=False):
        from cube_instances import warehouse_instances
        old=self.box
        # An open metal finger can join the color mask at one side. Only
        # tolerate that wider silhouette when top and floor geometry are
        # independently checked by floor_reacquire.
        width_tolerance=max(10.,min(18.,.20*old['width'])) if reacquire else 10.
        boxes=[b for b in warehouse_instances(frame)
               if not (b['clipped'] or b.get('partitioned') or b.get('unresolved') or b.get('occluded'))
               and abs(b['cx']-old['cx'])<=7. and abs(b['y']-old['y'])<=5.
               and abs(b['bottom']-old['bottom'])<=5.
               and (abs(b['width']-self.initial_width)<=10. or
                    -10.<=b['width']-old['width']<=width_tolerance)]
        return boxes[0] if len(boxes)==1 else None

    def floor_match(self, frame):
        """Use the stationary lower outline, which stays visible under jaw shadows."""
        if self.floor_edge is None:
            return None
        box=self._nearby_floor_box(frame)
        if box is None:
            return None
        # The original floor edge was already cross-checked against the 3D
        # fit. Track that same measured line during shadows and small changes
        # in edge sampling, rather than reapplying the 3D estimate every time.
        edge=self._floor_edge(frame,box,np.degrees(self.floor_edge[1]))
        if (edge is None or np.linalg.norm(edge[0]-self.floor_edge[0])>1.45
                or abs(np.degrees(edge[1]-self.floor_edge[1]))>3.5):
            return None
        return box,edge

    def floor_reacquire(self,frame):
        """Re-measure one nearby cube without assuming its yaw stayed fixed."""
        if self.floor_edge is None:
            return None
        box=self._nearby_floor_box(frame,reacquire=True)
        if box is None:
            return None
        top_yaw=warehouse_yaw(frame,box,self.floor_camera,self.tilt)
        if top_yaw is None or abs(top_yaw)>12.:
            return None
        edge=self._floor_edge(frame,box,top_yaw)
        if (edge is None or np.linalg.norm(edge[0]-self.floor_edge[0])>2.2 or
                abs(np.degrees(edge[1]-self.floor_edge[1]))>8. or
                abs(np.degrees(edge[1])-top_yaw)>3.):
            return None
        return box,edge

    def with_floor_match(self,box,edge):
        updated=copy(self)
        updated.box,updated.floor_edge=box,edge
        return updated

    def unchanged(self, frame):
        if self.floor_edge is not None:
            return self.floor_match(frame) is not None
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        opts=dict(winSize=(17,17),maxLevel=1)
        follow,ok,err=cv2.calcOpticalFlowPyrLK(self.old,gray,self.points,None,**opts)
        if follow is None:
            return False
        back,okb,_=cv2.calcOpticalFlowPyrLK(gray,self.old,follow,None,**opts)
        if back is None:
            return False
        good=(ok.ravel()!=0)&(okb.ravel()!=0)&(err.ravel()<25.)&(
            np.linalg.norm((back-self.points)[:,0],axis=1)<=1.05)
        if int(np.sum(good))<12:
            return False
        delta=(follow-self.points)[good,0]
        motion=np.median(delta,axis=0)
        return bool(np.max(np.abs(motion))<=2.4 and np.median(np.linalg.norm(delta-motion,axis=1))<=1.5)
