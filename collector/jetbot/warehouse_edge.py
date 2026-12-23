"""Measure the visible far edge of a nearby taped square on a light floor."""
import cv2
import numpy as np

# Inclusive image row in the 640 x 360 warehouse view.
WAREHOUSE_MAX_Y_PX = 300
_MAX_Y_FRACTION = WAREHOUSE_MAX_Y_PX / 360.


def _corners(mask):
    """Each physical inside corner joins a horizontal stripe to a receding side."""
    h, w = mask.shape
    sets = [[], []]
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    for contour in contours:
        if cv2.arcLength(contour, True) < .20*w:
            continue
        points = cv2.approxPolyDP(contour, max(2., .008*h), True).reshape(-1, 2)
        if len(points) < 3:
            continue
        for a, previous, following in zip(points, np.roll(points, 1, axis=0),
                                           np.roll(points, -1, axis=0)):
            x, y = a
            if not .025*w < x < .975*w or not .045*h < y <= _MAX_Y_FRACTION*h:
                continue
            for top, side in ((previous-a, following-a), (following-a, previous-a)):
                dx, dy = top
                sx, sy = side
                # A reflection can break the short stripe next to the
                # corner. _along_top checks the full span between corners.
                if abs(dx) < .038*w or abs(dy) > .25*abs(dx) or sy < .085*h:
                    continue
                if abs(sx) > 1.55*sy:
                    continue
                # Vectors point from an observed corner into its two adjacent edges.
                sets[int(dx < 0)].append((a.astype(float), top.astype(float), side.astype(float)))
    return sets


def _stripe(a, b, inward, gray, sat):
    """Check for light floor on both sides of a strip of dark, neutral tape."""
    h, w = gray.shape
    p = a + (b-a)*np.linspace(.10, .88, 13)[:, None]
    unit = (b-a)/np.linalg.norm(b-a)
    normal = np.array([-unit[1], unit[0]])
    if np.dot(normal, inward) < 0:
        normal = -normal
    distances = np.concatenate(([max(3., .014*h), -max(2., .008*h)],
                                -np.linspace(.027*h, .164*h, 15)))
    xy = np.rint(p[:, None, :] + distances[None, :, None]*normal).astype(np.int32)
    x, y = xy[:, :, 0], xy[:, :, 1]
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = np.clip(x, 0, w-1), np.clip(y, 0, h-1)
    levels = gray[y, x].astype(float)
    neutral = (sat[y, x] < 85) & valid
    inside, tape = levels[:, 0], levels[:, 1]
    on_tape = neutral[:, 1]
    floor = neutral[:, 0] & (inside >= 102) & (inside-tape >= 24)
    outside = neutral[:, 2:] & (levels[:, 2:] >= 105) & (levels[:, 2:] > tape[:, None] + 24)
    return float(np.mean(on_tape & floor & outside.any(axis=1)))


def _along_top(left, right, gray, sat):
    """A gap in the straight stripe may be a colored cube covering it."""
    h = gray.shape[0]
    xy = left + (right-left)*np.linspace(.04, .96, 33)[:, None]
    x = np.rint(xy[:, 0]).astype(int)
    y = np.rint(xy[:, 1] - max(3., .015*h)).astype(int)
    levels, saturation = gray[y, x].astype(float), sat[y, x]
    below = np.rint(xy[:, 1] + max(3., .013*h)).astype(int)
    inside_contrast = gray[below, x] - levels
    dark = (levels < 150) & (saturation < 88) & (inside_contrast > 17)
    # A bright reflection on the tape still has paper above AND below it.
    # Plain paper in a gap, or a single shadow edge, lacks both transitions.
    above = np.clip(np.rint(xy[:, 1] - .06*h).astype(int), 0, h-1)
    glossy = ((saturation < 72) & (sat[above, x] < 72) & (sat[below, x] < 72)
              & (inside_contrast >= 24) & (gray[above, x] - levels >= 24))
    tape = dark | glossy
    cube = saturation >= 72
    if dark.mean() < .25 or tape.mean() < .47 or (tape | cube).mean() < .83:
        return False
    # The two pieces must both reach their physical corner.
    return tape[:7].sum() >= 4 and tape[-7:].sum() >= 4


def _pair(left, right, gray, sat):
    h, w = gray.shape
    a, atop, aside = left
    b, btop, bside = right
    span = b[0]-a[0]
    if not .22*w <= span <= .92*w or abs(b[1]-a[1]) > .19*span:
        return None
    # After the chassis moves, one side may project almost vertically.
    # The measured separation still has to increase toward the camera.
    widening = bside[0]/bside[1] - aside[0]/aside[1]
    if widening < .23:
        return None
    tilt = (b[1]-a[1])/span
    if any(abs(t[1]/t[0]-tilt) > .085 or abs(t[0]) > 1.10*span for t in (atop, btop)):
        return None
    if not _along_top(a, b, gray, sat):
        return None
    evidence = []
    for p, top, side, inward in ((a, atop, aside, [1., 0.]), (b, btop, bside, [-1., 0.])):
        # The cube may touch a side farther down. Verify the stripe near the junction.
        leg = side*min(1., .19*h/side[1])
        horizontal = top*min(1., .30*span/abs(top[0]))
        evidence.extend((_stripe(p, p+horizontal, [0., 1.], gray, sat),
                         _stripe(p, p+leg, inward, gray, sat)))
    if min(evidence) < .42 or np.mean(evidence) < .68:
        return None
    scale = np.array([w, h], dtype=float)
    anchors = np.array([a, b])/scale
    sides = np.array([aside, bside])/scale
    sides /= np.linalg.norm(sides, axis=1)[:, None]
    midpoint = .5*(anchors[0]+anchors[1])
    # Only integrate a slice supported by BOTH observed sides.
    depth = min(aside[1], bside[1], .22*h)
    visible_area = float(depth*(span + .5*depth*widening)/(w*h))
    centered = max(0., 1.-abs(midpoint[0]-.5)*2.)
    score = float(.45*np.mean(evidence) + .30*centered + .25*min(1., span/(.48*w)))
    # Along-track displacement changes horizontal centering by design.
    # Each anchor already has its own edge margin and observed tape support.
    framed = .12 <= midpoint[1] <= _MAX_Y_FRACTION and span >= .27*w and depth >= .105*h
    return dict(kind='far_edge', anchors=anchors.tolist(), sides=sides.tolist(),
                center=midpoint.tolist(), area_fraction=visible_area,
                well_framed=bool(framed), score=score)


def _side_slope(anchor, slope, inward, gray, sat):
    """Fit the tape/paper boundary down a side already validated at its corner."""
    h, w = gray.shape
    ax, ay = anchor
    rows = np.arange(int(np.ceil(ay + .015*h)), min(h, int(ay + .49*h)), 3)
    if len(rows) < 10:
        return None
    dy = rows - ay
    radius = int(round(.059*w))
    offsets = np.arange(-radius, radius + 1)
    xs = np.rint(ax + slope*dy).astype(int)[:, None] + offsets
    step = max(2, int(round(.006*h)))
    near_ray = np.abs(offsets) <= .01*w + .19*dy[:, None]
    in_frame = (xs >= step) & (xs < w-step)
    xs = np.clip(xs, step, w-step-1)
    inside, tape = xs + inward*step, xs - inward*step
    light = gray[rows[:, None], inside]
    contrast = light.astype(np.int16) - gray[rows[:, None], tape]
    valid = (near_ray & in_frame & (light >= 110) & (contrast >= 28)
             & (sat[rows[:, None], inside] < 80) & (sat[rows[:, None], tape] < 85))
    visible = valid.any(axis=1)
    if visible.sum() < 10:
        return None
    # Keep one neutral dark-to-light transition per row. A colored cube may
    # conceal a stretch of rows halfway down an otherwise measurable side.
    strongest = np.argmax(np.where(valid, contrast, -1), axis=1)
    x = xs[np.arange(len(rows)), strongest][visible]
    y = dy[visible]
    if np.ptp(y) < .075*h:
        return None
    first, second = np.where(y[None, :] - y[:, None] >= .05*h)
    fit = np.median((x[second]-x[first]) / (y[second]-y[first]))
    intercept = np.median(x - fit*y)
    inliers = np.abs(x - (intercept + fit*y)) <= max(2., .006*h)
    if inliers.sum() < 10 or np.ptp(y[inliers]) < .075*h:
        return None
    fit, intercept = np.polyfit(y[inliers], x[inliers], 1)
    if abs(intercept-ax) > .02*w or abs(np.arctan(fit)-np.arctan(slope)) > np.deg2rad(10.):
        return None
    return float(fit)


def _refine_sides(target, gray, sat):
    """Replace short contour directions only when both inside edges support a fit."""
    h, w = gray.shape
    scale = np.array([w, h])
    anchors = np.asarray(target['anchors'])*scale
    rays = np.asarray(target['sides'])*scale
    slopes = [_side_slope(a, ray[0]/ray[1], inward, gray, sat)
              for a, ray, inward in zip(anchors, rays, (1, -1))]
    if None in slopes or slopes[1]-slopes[0] < .23:
        return
    sides = np.column_stack((slopes, [1., 1.]))/scale
    target['sides'] = (sides/np.linalg.norm(sides, axis=1)[:, None]).tolist()


def _fit_hidden_side(anchor, vanish, side, gray, sat):
    """Use exposed neutral tape/paper transitions below an occluded joint."""
    h,w=gray.shape
    ax,ay=anchor
    sign=1 if side==0 else -1
    if ay-vanish[1] < .25*h:
        return None
    ray=(ax-vanish[0])/(ay-vanish[1])
    rows=np.arange(int(ay+.025*h),min(h-2,int(ay+.39*h)),2)
    step=max(3,int(.011*h))
    best=None
    for slope in np.linspace(ray-.13,ray+.13,15):
        x=np.rint(ax+slope*(rows-ay)).astype(int)
        frame=(x>=step+1)&(x<w-step-1)
        xs=x[frame];ys=rows[frame]
        if len(xs)<7:
            continue
        inside=xs+sign*step
        outside=xs-sign*step
        light=gray[ys,inside].astype(float)
        tape=gray[ys,outside].astype(float)
        ok=(light>=105)&(tape<150)&(light-tape>=24)&(sat[ys,inside]<76)&(sat[ys,outside]<85)
        n=int(np.sum(ok))
        if n<6:
            continue
        span=int(ys[ok][-1]-ys[ok][0])
        if span<.028*h or n<len(xs)*.15:
            continue
        score=n+.085*min(span,.14*h)-12*abs(slope-ray)
        if best is None or score>best[0]:
            best=(float(score),float(slope),n,span)
    return best


def _occluded_edge(reference, sets, gray, sat):
    """Reconstruct one obstructed junction from a taught outline and actual tape.

    A colored object must explain the missing joint. The opposite joint,
    central tape and exposed fragments of the hidden side each need real
    image support. This path is never used when teaching a new reference.
    """
    if not isinstance(reference, dict) or reference.get('version')!=2 or reference.get('kind')!='far_edge':
        return None
    try:
        taught=np.asarray(reference['anchors'],dtype=float)
        directions=np.asarray(reference['sides'],dtype=float)
    except (KeyError,TypeError,ValueError):
        return None
    if any(x.shape!=(2,2) or not np.isfinite(x).all() for x in (taught,directions)):
        return None
    h,w=gray.shape; scale=np.array([w,h],dtype=float)
    taught=taught*scale
    span=taught[1,0]-taught[0,0]
    if not .24*w<=span<=.78*w:
        return None
    d=directions*scale
    normal=np.column_stack((-d[:,1],d[:,0]))
    lines=np.column_stack((normal,-np.sum(normal*taught,axis=1)))
    cross=np.cross(lines[0],lines[1])
    if abs(cross[2])<1.e-6:
        return None
    vanish=cross[:2]/cross[2]
    taught_slope=(taught[1,1]-taught[0,1])/span
    candidates=[]
    for visible,junctions in enumerate(sets):
        hidden=1-visible
        checked=set()
        for anchor,top,side in junctions:
            if (abs(top[0])<.16*w or abs(anchor[1]-taught[visible,1])>.10*h
                    or abs(anchor[0]-taught[visible,0])>.48*w):
                continue
            top_slope=top[1]/top[0]
            if abs(top_slope-taught_slope)>.065:
                continue
            key=(int(anchor[0]/3),int(anchor[1]/3),round(top_slope,2))
            if key in checked:
                continue
            top_end=anchor+top*min(1.,.32*w/abs(top[0]))
            if _stripe(anchor,top_end,[0.,1.],gray,sat)<.65:
                continue
            inward=1 if visible==0 else -1
            leg=side*min(1.,.22*h/side[1])
            if _stripe(anchor,anchor+leg,[float(inward),0.],gray,sat)<.64:
                continue
            observed=_side_slope(anchor,side[0]/side[1],inward,gray,sat)
            if observed is None:
                continue
            checked.add(key)
            expected=anchor[0]+taught[hidden,0]-taught[visible,0]
            lowest=max(.025*w,expected-.080*w)
            highest=min(.975*w,expected+.080*w)
            inferred=[]
            for x in np.arange(lowest,highest+1.,max(1.,w/320.)):
                y=anchor[1]+top_slope*(x-anchor[0])
                if not .11*h<=y<=_MAX_Y_FRACTION*h or abs(x-anchor[0])<.22*w:
                    continue
                dx,dy=round(.05*w),round(.075*h)
                i,j=int(round(x)),int(round(y))
                colors=sat[max(0,j-dy):min(h,j+dy+1), max(0,i-dx):min(w,i+dx+1)]
                if not colors.size or np.mean(colors>=93)<.15:
                    continue
                p=np.array([x,y])
                fit=_fit_hidden_side(p,vanish,hidden,gray,sat)
                if fit is None:
                    continue
                score=fit[0]-.017*abs(x-expected)
                inferred.append((score,p,fit))
            if not inferred:
                continue
            score,p,fit=max(inferred,key=lambda item:item[0])
            # A second, competing inferred endpoint is not a reliable marker.
            if any(v>=score-1.4 and abs(z[0]-p[0])>.043*w for v,z,_ in inferred):
                continue
            anchors=[None,None];anchors[visible]=anchor;anchors[hidden]=p
            a,b=anchors
            slopes=[0.,0.];slopes[visible]=observed;slopes[hidden]=fit[1]
            if not .22*w<=b[0]-a[0]<=.90*w or slopes[1]-slopes[0]<.28:
                continue
            rays=np.column_stack((slopes,[1.,1.]))/scale
            rays/=np.linalg.norm(rays,axis=1)[:,None]
            anchors=np.array(anchors)/scale
            candidates.append((score, dict(kind='far_edge',anchors=anchors.tolist(),sides=rays.tolist(),
                   center=anchors.mean(axis=0).tolist(),area_fraction=.10*float((b[0]-a[0])/w),
                   well_framed=True,score=.65,image_aspect=w/float(h),
                   inferred_corner='left' if hidden==0 else 'right',
                   supporting_side_rows=fit[2],supporting_side_span_px=fit[3])))
    if not candidates:
        return None
    score,result=max(candidates,key=lambda item:item[0])
    for quality,alternative in candidates:
        difference=np.linalg.norm(np.array(result['anchors'])-alternative['anchors'],axis=1).max()
        if quality>=score-1.7 and difference>.045:
            return None
    return result


def _fragment_edge(reference, gray, sat):
    """Intersect independently visible inside stripe fragments, not blobs."""
    if not isinstance(reference,dict) or reference.get('version')!=2 or reference.get('kind')!='far_edge':
        return None
    h,w=gray.shape; scale=np.array([w,h],dtype=float)
    try:
        anchors=np.asarray(reference['anchors'],dtype=float)*scale
        rays=np.asarray(reference['sides'],dtype=float)*scale
    except (KeyError,TypeError,ValueError):
        return None
    if any(a.shape!=(2,2) or not np.isfinite(a).all() for a in (anchors,rays)):
        return None
    width=anchors[1,0]-anchors[0,0]
    if not .24*w<=width<=.78*w:
        return None
    normal=np.column_stack((-rays[:,1],rays[:,0]))
    v=np.cross(*np.column_stack((normal,-np.sum(normal*anchors,axis=1))))
    if abs(v[2])<1.e-6:
        return None
    vanish=v[:2]/v[2]
    mask=np.uint8((gray<145)&(sat<87))*255
    segments=cv2.HoughLinesP(cv2.Canny(mask,30,80),1,np.pi/180,18,
                             minLineLength=max(24,round(.067*h)),maxLineGap=max(10,round(.028*h)))
    if segments is None:
        return None
    summit=[]; short_summit=[];legs=[]
    slope0=(anchors[1,1]-anchors[0,1])/width
    y0=float(anchors[:,1].mean())
    for xy in segments.reshape(-1,4):
        a,b=xy.reshape(2,2).astype(float)
        dx,dy=b-a
        if abs(dx)>=.065*w and abs(dy/dx-slope0)<=.065 and abs((a[1]+b[1])/2-y0)<=.09*h:
            evidence=_stripe(a,b,[0.,1.],gray,sat)
            if evidence>=.70:
                left,right=(a,b) if a[0]<b[0] else (b,a)
                short_summit.append((left,right,float(evidence)))
                if abs(dx)>=.105*w:
                    summit.append((left,right,float(evidence)))
        if abs(dy)>=.087*h and abs(dx/dy)<1.65 and min(a[1],b[1])>=y0-.09*h:
            legs.append((a,b))
    # Several cubes can break the far stripe into pieces that are each too
    # short on their own. Join only collinear stripes with a colored object
    # in the gap, keeping the independent left/right tape requirements below.
    for a,b,first in short_summit:
        for c,d,second in short_summit:
            gap=c[0]-b[0]
            if not .025*w<=gap<=.19*w or d[0]-a[0]<.18*w:
                continue
            slope=(d[1]-a[1])/(d[0]-a[0])
            if (abs(slope-slope0)>.05 or
                    max(abs(p[1]-a[1]-slope*(p[0]-a[0])) for p in (b,c))>.013*h):
                continue
            xs=np.rint(np.linspace(b[0]+2,c[0]-2,13)).astype(int)
            ys=np.rint(a[1]+slope*(xs-a[0])).astype(int)
            covered=np.stack([sat[np.clip(ys+dy,0,h-1),xs] for dy in (-3,0,3)])
            if (covered.max(axis=0)>=92).mean() < .52:
                continue
            summit.append((a,d,(first+second)*.5))
    candidates=[]
    for a,b,evidence in summit:
        ht=(b[1]-a[1])/(b[0]-a[0])
        hi=a[1]-ht*a[0]
        sides=[[],[]]
        seen=[set(),set()]
        for p,q in legs:
            slope=(q[0]-p[0])/(q[1]-p[1])
            inter=p[0]-slope*p[1]
            divisor=1.-slope*ht
            if abs(divisor)<.25:
                continue
            x=(inter+slope*hi)/divisor
            y=hi+ht*x
            observed=np.array([x,y])
            if not (.025*w<=x<=.975*w and y0-.10*h<=y<=y0+.10*h
                    and y-vanish[1]>=.26*h and abs(slope-(x-vanish[0])/(y-vanish[1]))<=.17
                    and min(p[1],q[1])>=y-8 and max(p[1],q[1])-y>=.09*h):
                continue
            for side,inward in enumerate((1.,-1.)):
                edge=min(a[0],b[0]) if side==0 else max(a[0],b[0])
                if (edge-x)*inward<-.016*w:
                    continue
                support=_stripe(p,q,[inward,0.],gray,sat)
                if support<.44:
                    continue
                key=(round(x/4),round(y/4),round(slope,1))
                if key in seen[side]:
                    continue
                seen[side].add(key)
                sides[side].append((observed,slope,support,abs(q[1]-p[1])))
        for lp,ls,lq,ll in sides[0]:
            for rp,rs,rq,rl in sides[1]:
                ratio=(rp[0]-lp[0])/width
                if not .89<=ratio<=1.11 or rs-ls<.28:
                    continue
                # Evidence of a real foreground occluder along the plate.
                lo=max(0,int(lp[0]-.06*w));end=min(w,int(rp[0]+.06*w))
                row=max(0,int(min(lp[1],rp[1])-.055*h))
                bottom=min(h,int(max(lp[1],rp[1])+.32*h))
                if np.mean(sat[row:bottom,lo:end]>=93)<.085:
                    continue
                rays=np.array([[ls,1.],[rs,1.]])/scale
                rays/=np.linalg.norm(rays,axis=1)[:,None]
                points=np.array([lp,rp])/scale
                score=evidence+.55*(lq+rq)+.35*min(1.,(ll+rl)/(.40*h))-.55*abs(ratio-1.)
                candidates.append((score,dict(kind='far_edge',anchors=points.tolist(),sides=rays.tolist(),
                                      center=points.mean(axis=0).tolist(),area_fraction=.10*(rp[0]-lp[0])/w,
                                      well_framed=True,score=.66,image_aspect=w/float(h),
                                      reconstructed_from_fragments=True)))
    if not candidates:
        return None
    value,best=max(candidates,key=lambda item:item[0])
    for score,other in candidates:
        if score>=value-.12 and np.linalg.norm(np.array(best['anchors'])-other['anchors'],axis=1).max()>.044:
            return None
    return best


def detect_warehouse_edge(frame, reference=None):
    """Return observed far anchors and normalized descending side vectors, or None.

    Anchors are [x/width,y/height], left first. Sides are unit vectors in these
    same coordinates and follow the anchors' ordering. image_aspect is the
    original frame's width/height for measuring angles in pixels. center is the far-edge
    midpoint. area_fraction covers only the visible, supported patch.
    """
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
            frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 64):
        return None
    h, w = frame.shape[:2]
    if max(w, h) > 720:
        scale = 720./max(w, h)
        if min(w, h)*scale < 64:
            return None
        frame = cv2.resize(frame, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[0]
    # Glare at an inside corner can split the tape under Otsu's lower cutoff.
    thresholds = sorted({145} | {max(56, min(150, round(otsu+delta))) for delta in (-18, 0, 16)})
    kernel = np.ones((3, 3), np.uint8)
    # The paper is lit unevenly. The shaded corner can disappear into the
    # floor at the threshold that recovers its glossier counterpart.
    left, right = [], []
    # Reconstruct local paper brightness over narrow stripes. This mask
    # can seed a corner even when the highlight crosses the junction.
    paper_span = max(7, int(round(.13 * min(gray.shape))) | 1)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((paper_span, paper_span), np.uint8))
    local_tape = cv2.subtract(paper, gray) >= 24
    masks = [gray <= limit for limit in thresholds] + [local_tape]
    for dark in masks:
        mask = (dark & (sat < 87)).astype(np.uint8)*255
        found_left, found_right = _corners(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel))
        left.extend(found_left)
        right.extend(found_right)
    best = None
    for a in left:
        for b in right:
            # The continuous stripe, both physical corners and their legs
            # are all checked against the same original image.
            pair = _pair(a, b, gray, sat)
            if pair is None:
                continue
            if best is not None:
                delta = np.array(best['anchors']) - pair['anchors']
                if np.max(np.linalg.norm(delta, axis=1)) > .045:
                    return None
            if best is None or pair['score'] > best['score']:
                best = pair
    if best is not None:
        _refine_sides(best, gray, sat)
        best['image_aspect'] = w / float(h)
        return best
    return (_occluded_edge(reference,(left,right),gray,sat)
            or _fragment_edge(reference,gray,sat))
