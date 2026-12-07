"""Shared instance detector for the dashboard and warehouse pick planner."""
import cv2
import numpy as np

from cube_detector import COLORS, HUE_RANGES


def tracking_view(frame, color, hsv=None):
    """Reuse the measured cube geometry without letting another color take its place."""
    if color == 'red':
        return frame
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if hsv is None else hsv.copy()
    h, s, v = cv2.split(hsv)
    selected = np.zeros_like(h, dtype=bool)
    for lo, hi in HUE_RANGES[color]:
        selected |= (lo <= h) & (h <= hi)
    selected &= (s >= 85) & (v >= 52)
    other = ((h < 11) | (h >= 170)) & (s >= 90)
    hsv[:, :, 1][other] = 12
    hsv[:, :, 0][selected] = 1
    hsv[:, :, 1][selected] = np.maximum(s[selected], 115)
    mapped = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    out = frame.copy()
    out[other | selected] = mapped[other | selected]
    return out


def _red_mask(a):
    h,s,v = cv2.split(cv2.cvtColor(a, cv2.COLOR_BGR2HSV))
    mask = (((h<11)|(h>=171)) & (s>=107) & (v>=57)).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))


def _red_box(x,y,w,h,shape):
    height,width=shape
    return dict(x=int(x),y=int(y),width=int(w),height=int(h),cx=x+w/2.,bottom=int(y+h),
                clipped=bool(x<=2 or x+w>=width-2 or y+h>=height-2),color='red')


def _warehouse_markers(group, count=None):
    """Only use distinct interior cores that persist across erosion levels."""
    distance=cv2.distanceTransform(np.pad(group,1,mode='constant'),cv2.DIST_L2,5)[1:-1,1:-1]
    total=np.count_nonzero(group)
    previous=[]
    levels=(.25,.27,.29,.31,.32,.34,.37,.40,.48) if count==3 else (
            .15,.20,.25,.32,.40,.48,.56,.64)
    for ratio in levels:
        level=max(5.,ratio*float(distance.max()))
        n,labels,stats,centers=cv2.connectedComponentsWithStats(np.uint8(distance>=level))
        kept=[]
        for j in range(1,n):
            w,h,area=stats[j,2:]
            if (min(w,h)>=12 and area>=max(120,.035*total)
                    and distance[labels==j].max()>=max(14.,level+5.,1.4*level)):
                kept.append(j)
        if not (len(kept)==count if count else 2<=len(kept)<=4):
            previous=[]
            continue
        current=centers[kept]
        if len(previous)==len(current):
            nearby=np.linalg.norm(current[:,None]-previous[None,:],axis=2)<=12.
            if np.all(nearby.sum(axis=0)==1) and np.all(nearby.sum(axis=1)==1):
                return [np.uint8(labels==j) for j in kept]
        previous=current
    return []


def _warehouse_seam(group, patch):
    """Propose two markers for a wide contact only when an interior seam is visible."""
    h,w=group.shape
    if w<107 or w<1.47*h:
        return []
    lab=cv2.cvtColor(cv2.medianBlur(patch,5),cv2.COLOR_BGR2LAB).astype(np.float32)
    rows=np.arange(round(.15*h),round(.85*h))
    x=np.arange(int(.30*w),int(.70*w))
    if len(rows)<23 or len(x)<8:
        return []
    left,right=x-4,x+4
    m=(group[rows[:,None],left]>0)&(group[rows[:,None],right]>0)
    diff=lab[rows[:,None],right]-lab[rows[:,None],left]
    step=np.median(diff,axis=0)
    strength=np.linalg.norm(step,axis=1)
    support=np.mean(m & (np.sum(diff*step,axis=2)>8.*strength),axis=0)
    scores=np.where((strength>=15.) & (support>=.72),strength*support,0.)
    index=int(np.argmax(scores))
    if scores[index]<=0.:
        return []
    if np.any((scores>=.88*scores[index]) & (abs(x-x[index])>10)):
        return []
    # Leave a narrow unknown band. Neither marker extends into the other side.
    cut=int(x[index])
    points=np.arange(w)[None,:]
    return [group*np.uint8(points<cut-4),group*np.uint8(points>cut+4)]


def _occluding_top_rim(group,patch):
    """Separate a front cube from a partly hidden one using the visible top rim.

    Strong overlap can erase the narrow neck that the distance markers use.
    Accept a rim only if it is both an exposed foreground outline and a
    continuous contrast edge extending into the same-colored overlap.
    The resulting upper region does not have a measured bottom.
    """
    h,w=group.shape
    if h<135 or h<1.43*w:
        return []
    lab=cv2.cvtColor(cv2.medianBlur(patch,5),cv2.COLOR_BGR2LAB).astype(np.float32)
    edges=cv2.Canny(np.uint8(lab[:,:,0]),11,26)
    edges[:int(.24*h)]=0
    edges[int(.66*h):]=0
    lines=cv2.HoughLinesP(edges,1,np.pi/180.,threshold=12,
                          minLineLength=max(26,int(.23*w)),maxLineGap=7)
    if lines is None:
        return []
    cols=np.arange(w)
    rows=np.arange(h)[:,None]
    candidates=[]
    for x0,y0,x1,y1 in lines.reshape(-1,4)[:64]:
        length=abs(x1-x0)
        if length<.23*w or abs(y1-y0)>.32*length:
            continue
        rim=y0+(y1-y0)*(cols-x0)/float(x1-x0)
        if not .29*h<=rim[w//2]<=.59*h or rim.min()<7. or rim.max()>h-8.:
            continue
        center=np.rint(rim).astype(int)
        above=np.mean(group[center+np.array([-5,-4,-3])[:,None],cols],axis=0)>=2./3.
        below=np.mean(group[center+np.array([3,4,5])[:,None],cols],axis=0)>=2./3.
        exposed=np.flatnonzero(below&~above)
        if len(exposed)<max(14,.11*w) or np.ptp(exposed)<.12*w:
            continue
        contrast=(np.median(lab[center+np.array([3,4,5])[:,None],cols],axis=0)-
                  np.median(lab[center+np.array([-5,-4,-3])[:,None],cols],axis=0))
        power=np.linalg.norm(contrast,axis=1)
        valid=above&below&(power>=20.)
        sign=1 if np.sum(valid&(contrast[:,0]>=15.))>=np.sum(valid&(contrast[:,0]<=-15.)) else -1
        links=np.flatnonzero(valid&(contrast[:,0]*sign>=15.))
        runs=np.split(links,np.flatnonzero(np.diff(links)>5)+1)
        strongest=max(runs,key=len)
        if len(strongest)<max(18,.19*w) or np.ptp(strongest)<.20*w:
            continue
        # The part of the line where the rim is exposed should lead into,
        # not be unrelated to, the supported color-to-color contrast.
        if np.min(np.abs(exposed[:,None]-strongest))>max(12,.12*w):
            continue
        top=np.uint8((rows<rim[None,:])&(group!=0))
        front=np.uint8((rows>=rim[None,:])&(group!=0))
        if any(not (48<=b[2]<=166 and 48<=b[3]<=180 and
                    .62<=b[3]/b[2]<=1.68 and p.sum()>=.56*b[2]*b[3])
               for p in (top,front) for b in (cv2.boundingRect(p),)):
            continue
        strength=float(np.median(power[strongest]))
        score=len(strongest)+min(42.,strength)+.22*len(exposed)
        candidates.append((score,rim[w//2],top,front))
    if not candidates:
        return []
    winner=max(candidates,key=lambda item:item[0])
    if any(score>=.89*winner[0] and abs(rim-winner[1])>9. for score,rim,_,_ in candidates):
        return []
    return list(winner[2:])


def _three_depth_rim(group, patch):
    """Remove the far core first, then measure the nearer pair's actual rim."""
    if group.shape[0]<215 or group.shape[0]<1.43*group.shape[1]:
        return []
    markers=_warehouse_markers(group,count=3)
    if not markers:
        return []
    ordered=sorted(markers,key=lambda m:float(np.nonzero(m)[0].mean()))
    centers=[np.array(np.nonzero(m)).mean(axis=1) for m in ordered]
    if not 32.<=centers[1][0]-centers[0][0] or not 53.<=centers[2][0]-centers[1][0]:
        return []
    distances=[cv2.distanceTransform(1-m,cv2.DIST_L2,5) for m in ordered]
    far=np.uint8((np.argmin(distances,axis=0)==0)&(group!=0))
    _,_,fw,fh=cv2.boundingRect(far)
    if not (42<=fw<=115 and 42<=fh<=130 and far.sum()>=.58*fw*fh):
        return []
    close=group&np.uint8(far==0)
    x,y,w,h=cv2.boundingRect(close)
    both=_occluding_top_rim(close[y:y+h,x:x+w],patch[y:y+h,x:x+w])
    if not both:
        return []
    out=[far]
    for part in both:
        padded=np.zeros_like(group)
        padded[y:y+h,x:x+w]=part
        out.append(padded)
    # Discarding the far core must never carve into the measured near face.
    if np.nonzero(far)[0].max()+10>=cv2.boundingRect(out[-1])[1]:
        return []
    return out


def _highlight_mask(frame):
    hue,sat,value=cv2.split(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV))
    mask=np.uint8(((hue<11)|(hue>=171))&(sat>=96)&(value>=57))
    return cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))


def _connect_glossy_faces(mask,frame,stats,labels):
    # A highlight along one cube's top edge can sever the top from the front.
    # Require overlapping horizontal spans and one compact relaxed outline.
    regions=[(i,*map(int,r)) for i,r in enumerate(stats[1:],1) if r[4]>=1550]
    for i,x,y,w,h,_ in regions:
        for j,xx,yy,ww,hh,_ in regions:
            if not (y<yy and abs(y+h-yy)<=15 and abs((x+w/2)-(xx+ww/2))<=8
                    and .7<=w/ww<=1.3 and h<w and hh<ww):
                continue
            left,right=min(x,xx),max(x+w,xx+ww)
            bottom=max(y+h,yy+hh)
            if not (65<=right-left<=166 and .85<=(bottom-y)/(right-left)<=1.48):
                continue
            roi=np.s_[y:bottom,left:right]
            group=np.uint8((labels[roi]==i)|(labels[roi]==j))
            relaxed=_highlight_mask(frame[roi])
            if _single_face_highlight(group,frame[roi],relaxed):
                mask[roi] |= relaxed


def _single_face_highlight(group,patch,relaxed=None):
    """Recover a glossy face split by the saturation cutoff inside one outline."""
    if relaxed is None:
        relaxed=_highlight_mask(patch)
    contours=cv2.findContours(relaxed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return False
    contour=max(contours,key=cv2.contourArea)
    area=cv2.contourArea(contour)
    hull=cv2.contourArea(cv2.convexHull(contour))
    if area<.80*group.size or area<.96*hull:
        return False
    face=cv2.approxPolyDP(contour,.025*cv2.arcLength(contour,True),True)
    outline=np.zeros_like(group)
    cv2.drawContours(outline,[contour],-1,1,cv2.FILLED)
    return (4<=len(face)<=6 and cv2.isContourConvex(face) and
            np.count_nonzero(group & outline)>=.98*np.count_nonzero(group))


def warehouse_instances(a, rim_segments=None):
    """Instance proposals only. A split boundary is never proof of grasp clearance."""
    mask=_red_mask(a)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    if sum(r[4]>=1550 for r in stats[1:])>=2:
        _connect_glossy_faces(mask,a,stats,labels)
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    result=[]
    for j in range(1,n):
        x,y,w,h,area=map(int,stats[j])
        if w<39 or h<44 or area<1550:
            continue
        parent=_red_box(x,y,w,h,mask.shape)
        group=np.uint8(labels[y:y+h,x:x+w]==j)
        contours=cv2.findContours(group,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
        outline=max(contours,key=cv2.contourArea)
        solidity=cv2.contourArea(outline)/max(1.,cv2.contourArea(cv2.convexHull(outline)))
        oversized=w>172 or h>178 or (not parent['clipped'] and w>1.35*h)
        if area<3800 or (not oversized and solidity>=.90 and h<1.63*w):
            result.append(parent)
            continue
        patch=a[y:y+h,x:x+w]
        # Prefer an actual connecting top rim over a distance-only boundary:
        # in broad overlaps the latter can split the foreground cube itself.
        rim_parts=_three_depth_rim(group,patch) or _occluding_top_rim(group,patch)
        if rim_parts:
            for index,part in enumerate(rim_parts):
                u,v,pw,ph=cv2.boundingRect(part)
                box=_red_box(x+u,y+v,pw,ph,mask.shape)
                is_front=index==len(rim_parts)-1
                box.update(partitioned=True,occluded=not is_front,rim_supported=True)
                result.append(box)
                if rim_segments is not None and is_front:
                    rim_segments.append((box,x,y,part))
            continue
        markers=_warehouse_markers(group)
        if not markers and not parent['clipped']:
            markers=_warehouse_seam(group,patch)
        parts=[]
        if markers:
            # Marker zones of influence partition foreground pixels only.
            # Do not reinterpret the generated boundary as an observed edge.
            ds=[cv2.distanceTransform(1-m,cv2.DIST_L2,5) for m in markers]
            owner=np.argmin(ds,axis=0)
            for i in range(len(markers)):
                part=np.uint8((owner==i)&(group!=0))
                u,v,pw,ph=cv2.boundingRect(part)
                # A tiny sliver is not another cube.
                if (not 43<=pw<=166 or not 44<=ph<=180 or not .60<=ph/max(1,pw)<=1.80
                        or int(part.sum())<max(1450,.14*area) or part.sum()<.50*pw*ph):
                    parts=[]
                    break
                box=_red_box(x+u,y+v,pw,ph,mask.shape)
                box['partitioned']=True
                parts.append(box)
        if parts:
            result.extend(parts)
        else:
            single=(not oversized and not parent['clipped'] and .85<=solidity<.90
                    and .85*w<=h<=1.48*w and _single_face_highlight(group,patch))
            if not single and (oversized or solidity<.90 or h>1.63*w):
                parent['unresolved']=True
            result.append(parent)
    return result


def foreground_rim_image(frame,box):
    """Isolate only the foreground cube of a measured occlusion boundary."""
    if not box.get('rim_supported') or box.get('occluded') or box['clipped']:
        return None
    segments=[]
    warehouse_instances(frame,segments)
    matches=[(x,y,part) for b,x,y,part in segments if b==box]
    if len(matches)!=1:
        return None
    x,y,part=matches[0]
    # Keep the original colors and all exterior edges of this instance.
    # Remove only neighboring red pixels, not unrelated background.
    keep=np.zeros(frame.shape[:2],np.uint8)
    h,w=part.shape
    keep[y:y+h,x:x+w]=part
    other=(_red_mask(frame)!=0)&(keep==0)
    neutral=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    out=frame.copy()
    out[other]=neutral[other,None]
    return out


def detect_dashboard_cubes(frame):
    """Apply the warehouse instance detector to all three display colors."""
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    detections=[]
    for color,label in COLORS:
        # These bounds include every pixel admissible to tracking_view.
        matches=np.zeros(hsv.shape[:2],np.uint8)
        sat=107 if color=='red' else 85
        for lo,hi in HUE_RANGES[color]:
            matches=cv2.bitwise_or(matches,cv2.inRange(hsv,(lo,sat,56),(hi,255,255)))
        if cv2.countNonZero(matches)<1400:
            continue
        view=tracking_view(frame,color,hsv=hsv)
        rows=warehouse_instances(view)
        for b in sorted(rows,key=lambda box:-(box['width']*box['height'])):
            caption=label+(' · 겹침, 개수 미확인' if b.get('unresolved') else
                           ' · 일부 가림' if b.get('occluded') else '')
            detections.append(dict(b,color=color,label=caption,
                                   geometry='overlap' if b.get('unresolved') else 'instance',
                                   cy=b['y']+b['height']/2.))
    return detections
