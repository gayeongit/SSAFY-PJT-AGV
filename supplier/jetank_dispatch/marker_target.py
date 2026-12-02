"""Fallback placement target using ver9's existing camera distance model."""


def border_mask(frame):
    """Interior of a closed four-sided dark border, with small dashed gaps joined."""
    import cv2
    import numpy as np
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    dark=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV,51,15)
    dark=cv2.morphologyEx(dark,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    contours,hierarchy=cv2.findContours(dark,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)[-2:]
    result=np.zeros(gray.shape,np.uint8)
    options=[]
    if hierarchy is not None:
        for i,c in enumerate(contours):
            area=cv2.contourArea(c)
            if hierarchy[0,i,3]<0 or not .04*gray.size<area<.65*gray.size:
                continue
            x,y,w,h=cv2.boundingRect(c)
            if x<3 or y<3 or x+w>gray.shape[1]-3 or y+h>gray.shape[0]-3:
                continue
            hull=cv2.convexHull(c)
            poly=cv2.approxPolyDP(hull,.035*cv2.arcLength(hull,True),True)
            # 11/18: fisheye bends the near edge when the sheet is close -> 4~6 corners
            if not 4<=len(poly)<=6 or not cv2.isContourConvex(poly):
                continue
            if min(w,h)<30:
                continue
            options.append((area,c))
    if len(options)>1:
        options.sort(key=lambda item:item[0],reverse=True)
        if options[1][0]>.6*options[0][0]:
            raise RuntimeError("검은 사각 테두리가 여러 개 보입니다. 놓을 표식 하나만 보이게 하세요")
    if options:
        # Keep concavities from shadows/occlusions; never fill their convex hull.
        cv2.drawContours(result,[max(options,key=lambda item:item[0])[1]],-1,255,-1)
        result=cv2.erode(result,np.ones((3,3),np.uint8))
    return result


def _fits(mask,u,v,half_u,half_v):
    """11/18: every sampled point of a filled ellipse around (u,v) lies on free floor."""
    import math
    h,w=mask.shape[:2]
    for scale in (.5,1.):
        for k in range(24):
            a=2*math.pi*k/24
            pu=int(round(u+scale*half_u*math.cos(a)))
            pv=int(round(v+scale*half_v*math.sin(a)))
            if not (0<=pu<w and 0<=pv<h) or not mask[pv,pu]:
                return False
    return True


def _azimuth(n,u,v,pose):
    """11/18: left/right angle of a floor pixel seen from the PAN AXIS, using the same calibrated
    CAD camera model as the reach (hfov 83.7, lens ahead of the pan axis).
    pixel_azimuth assumes hfov 160 and no offset: ~2x too large off-center (blue landed outside)."""
    import math
    scan=n["SCAN"]
    m=scan.get("cad_model")
    geom=n.get("CAD_GEOM")
    if scan.get("geom_mode")!="cad" or not m or not geom or "CFG" not in n:
        return n["pixel_azimuth"](u,v,pose["tilt"])
    tilt,pan=pose["tilt"],pose["pan"]
    t=math.radians(tilt+m["delta"])
    fwd=geom["tilt_fwd"]+geom["lens_r"]*math.cos(t)
    height=geom["tilt_h"]-geom["lens_r"]*math.sin(t)
    pr=math.radians(pan)
    pitch=tilt+m["delta"]+m.get("bx",0.)*math.cos(pr)+m.get("by",0.)*math.sin(pr)
    W,H=n["CFG"]["camera"]["width"],n["CFG"]["camera"]["height"]
    k=math.radians(m["hfov"])/W
    du,dv=u-W/2.,v-H/2.
    rr=math.hypot(du,dv)+1e-6
    th=min(rr*k,math.radians(89.))
    xn,yn=math.tan(th)*du/rr,math.tan(th)*dv/rr
    p=math.radians(pitch)
    rx,ry,rz=xn,math.cos(p)-math.sin(p)*yn,-math.sin(p)-math.cos(p)*yn
    if rz>-1e-3:
        return None
    scale=height/-rz
    return math.degrees(math.atan2(scale*rx,fwd+scale*ry))


def estimate_target(namespace,frames,pose,spec,shape="color",debug=None):
    import cv2
    import numpy as np
    n=namespace
    safe=None
    for frame in frames:
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        mask=border_mask(frame) if shape=="black_border" else n["lv"].color_mask(hsv,spec)
        # Keep actual color pixels, not a filled bounding box across reflections.
        if shape!="black_border":
            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        for color in n["OBJECT_COLORS"]:
            obstacle=n["color_mask"](hsv,color)
            obstacle=cv2.dilate(obstacle,np.ones((9,9),np.uint8))
            mask=cv2.bitwise_and(mask,cv2.bitwise_not(obstacle))
        safe=mask if safe is None else cv2.bitwise_and(safe,mask)
    distance=cv2.distanceTransform(safe,cv2.DIST_L2,5)
    candidates=[]
    cube_mm=float(n["SCAN"]["cube_mm"])
    place=n["PICK"].get("place",{})
    # 11/18: free space per direction (mm). Gripper fingers open sideways -> more room sideways.
    side_clear=cube_mm/2.+float(place.get("side_margin_mm",10))
    depth_clear=cube_mm/2.+float(place.get("depth_margin_mm",5))
    row_mm=float(place.get("row_mm",10))
    stats=dict(checked=0,reach=0,space=0)
    model=n["PICK"].get("model",{})
    y=model.get("y",n["PICK"]["grasp_y_default"])
    # 11/18: release ~2cm above the floor: the arm reaches ~10mm farther (204 -> 214mm)
    y_release=y+float(place.get("lift_mm",20))
    lo,hi=n["pan_limits"]()
    for v in range(4,safe.shape[0]-4,3):
        for u in range(4,safe.shape[1]-4,3):
            if distance[v,u]<3:
                continue
            stats["checked"]+=1
            reach=n["reach_of"](u,v,pose["tilt"],pose["pan"])
            if reach is None:
                continue
            reach-=n["SCAN"]["cube_mm"]/2.
            # The same reach model adds half a cube to a bottom-edge floor ray.
            azimuth=_azimuth(n,u,v,pose)
            if azimuth is None:
                continue
            pan=pose["pan"]+azimuth
            x=reach+model.get("c",n["PICK"]["grasp_c_default"])
            if not (lo<=pan<=hi and reach>0 and n["reachable"](x,y_release) and n["arm_safe"](x,y_release)==(x,y_release)):
                stats["reach"]+=1
                continue
            # free space measured on the floor in mm (ellipse), not as a fixed pixel circle.
            px_per_mm=n["SCAN"]["cube_px_150"]*150./max(reach,50)/cube_mm
            half_u=side_clear*px_per_mm
            above=n["reach_of"](u,max(v-3,0),pose["tilt"],pose["pan"])
            below=n["reach_of"](u,min(v+3,safe.shape[0]-1),pose["tilt"],pose["pan"])
            if above is None or below is None:
                stats["space"]+=1
                continue
            # no measurable row-to-row change (flat model): use the sideways scale
            half_v=depth_clear/(abs(above-below)/6.) if abs(above-below)>1e-3 else depth_clear*px_per_mm
            half_u,half_v=min(max(half_u,3),80),min(max(half_v,3),80)
            if not _fits(safe,u,v,half_u,half_v):
                stats["space"]+=1
                continue
            candidates.append(dict(reach=reach,pan=pan,x=x,u=u,v=v))
    if debug is not None:
        debug.update(safe=safe,candidates=candidates,stats=stats)
    if not candidates:
        raise RuntimeError("현재 색 검출 영역 안에 물건 크기의 여유 공간과 팔 도달 범위를 만족하는 추정 지점이 없습니다 "
                           "(안쪽 후보 {checked}개 · 팔 범위 밖 {reach} · 빈자리 부족 {space})".format(**stats))
    # 11/18: pack from the far row, starting at the pan-limit side (cw: left / ccw: right),
    # so the next cube lands beside it instead of the zone being split by a cube in the middle.
    far=max(c["reach"] for c in candidates)
    row=[c for c in candidates if c["reach"]>=far-row_mm]
    start_low=pose["pan"]<0
    best=min(row,key=lambda c:c["pan"] if start_low else -c["pan"])
    if debug is not None:
        debug.update(best=best,row=row)
    return best["x"],y_release,best["pan"],(best["u"],best["v"])


def _floor_point(n,u,v,pose):
    """pixel -> floor point (X right, Y forward) in mm from the pan axis, plus reach and absolute pan"""
    import math
    reach=n["reach_of"](u,v,pose["tilt"],pose["pan"])
    if reach is None:
        return None
    reach-=n["SCAN"]["cube_mm"]/2.          # reach_of = bottom edge ray + half a cube
    azimuth=_azimuth(n,u,v,pose)
    if azimuth is None or reach<=0:
        return None
    pan=pose["pan"]+azimuth
    return reach*math.sin(math.radians(pan)),reach*math.cos(math.radians(pan)),reach,pan


def estimate_slot_target(namespace,frames,pose,debug=None):
    """11/19: fixed slots inside the black border.
    4 slots: far-start, far-other, near-start, near-other / 2 slots: start, other
    (start side = pan-limit side: left for clockwise, right for counter-clockwise).
    Each slot has its own correction (pan deg, x mm) in PICK.place.slot_offsets.
    The camera only checks whether a slot is already taken by a cube."""
    import math
    import cv2
    import numpy as np
    n=namespace
    place=n["PICK"].get("place",{})
    count=int(place.get("slots",4))
    if count not in (1,2,4):
        raise RuntimeError("놓기 자리 수는 1, 2 또는 4입니다")
    border=None
    for frame in frames:
        mask=border_mask(frame)
        border=mask if border is None else cv2.bitwise_and(border,mask)
    if border is None or cv2.countNonZero(border)<500:
        raise RuntimeError("검은 사각 테두리 안쪽을 찾지 못했습니다")
    points=[]
    for v in range(2,border.shape[0]-2,3):
        for u in range(2,border.shape[1]-2,3):
            if border[v,u]:
                p=_floor_point(n,u,v,pose)
                if p:
                    points.append((p[0],p[1],u,v))
    if len(points)<20:
        raise RuntimeError("테두리 안쪽의 바닥 위치를 계산하지 못했습니다")
    floor=np.float32([(p[0],p[1]) for p in points])
    (cx,cy),(w,h),angle=cv2.minAreaRect(floor)
    a=math.radians(angle)
    axes=[(math.cos(a)*w/4.,math.sin(a)*w/4.),(-math.sin(a)*h/4.,math.cos(a)*h/4.)]
    radial=(cx/max(math.hypot(cx,cy),1e-6),cy/max(math.hypot(cx,cy),1e-6))
    # depth axis = the one closer to the robot->centre direction
    depth,side=sorted(axes,key=lambda ax:-abs(ax[0]*radial[0]+ax[1]*radial[1])/max(math.hypot(*ax),1e-6))
    # rows are packed from the NEAR edge (the arm reaches ~140-220mm, the far half of the
    # square is mostly out of reach): near row = near edge + half cube + margin,
    # far row = near row + cube + gap. Sideways the slots sit at the quarter lines.
    cube=float(n["SCAN"]["cube_mm"])
    margin=float(place.get("edge_margin_mm",8))
    gap=float(place.get("row_gap_mm",10))
    dlen=max(math.hypot(*depth),1e-6)
    unit=(depth[0]/dlen,depth[1]/dlen)
    if unit[0]*radial[0]+unit[1]*radial[1]<0:
        unit=(-unit[0],-unit[1])
    half=2*dlen                                   # depth vector is a quarter of the side
    near=-half+cube/2.+margin
    far=min(near+cube+gap,half-cube/2.-margin)
    rows_d=[far,near] if count==4 else [far]          # 11/27: 2 slots use the far row (toward the stacker)
    sides=(1,-1)
    centres=[(cx+d*unit[0]+ss*side[0],cy+d*unit[1]+ss*side[1]) for d in rows_d for ss in sides]
    row_of=[r for r in range(len(rows_d)) for _ in sides]          # 0 = far row (4 slots)
    start_low=pose["pan"]<0
    def info(c):
        reach=math.hypot(*c)
        return dict(fx=c[0],fy=c[1],reach=reach,pan=math.degrees(math.atan2(c[0],c[1])))
    slots=[dict(info(c),far=(count==2 or (count==4 and row_of[i]==0))) for i,c in enumerate(centres)]
    rows=[[s for s in slots if s["far"]],[s for s in slots if not s["far"]]] if count==4 else [slots]
    if count==1:
        # 11/26: one centre slot (the stacking robot takes each cube right away).
        # 11/27: placed as far as the arm reliably reaches = far-row depth, centred sideways.
        # Fallbacks if out of reach: the square centre, then the near-row point on the centre line.
        slots=[dict(info((cx+far*unit[0],cy+far*unit[1])),far=True,fallback=False),
               dict(info((cx,cy)),far=True,fallback=True),
               dict(info((cx+near*unit[0],cy+near*unit[1])),far=False,fallback=True)]
        rows=[slots]
    ordered=[]
    for row in rows:
        ordered+=row if count==1 else sorted(row,key=lambda s:s["pan"] if start_low else -s["pan"])
    # nearest sampled pixel of each slot (for the diagnostic picture)
    for index,slot in enumerate(ordered):
        best=min(points,key=lambda p:(p[0]-slot["fx"])**2+(p[1]-slot["fy"])**2)
        slot.update(index=index,u=best[2],v=best[3],occupied=False)
    spacing=min(math.hypot(*depth),math.hypot(*side))*2 if count==4 else math.hypot(*side)*2
    # occupancy: every cube-colored blob whose base lies inside the border marks the nearest slot
    frame=frames[-1]
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    inside=cv2.dilate(border,np.ones((25,25),np.uint8))
    cubes=[]
    for color in n["OBJECT_COLORS"]:
        mask=n["color_mask"](hsv,color)
        num,labels,stats,_=cv2.connectedComponentsWithStats(mask)
        for i in range(1,num):
            x,y,bw,bh,area=stats[i]
            # 11/19: a real cube is a sizeable blob that sits on the sheet (overlaps the border area);
            # small specks on the black frame / below the sheet are ignored
            if area<300:                    # one cube here is ~1000px; specks are far smaller
                continue
            blob=(labels[y:y+bh,x:x+bw]==i)
            if np.count_nonzero(inside[y:y+bh,x:x+bw][blob])<.15*area:   # cubes on the frame edge overlap only partly
                continue
            bu,bv=int(x+bw/2),int(min(y+bh-1,border.shape[0]-1))
            reach=n["reach_of"](bu,bv,pose["tilt"],pose["pan"])     # base ray -> cube centre
            azimuth=_azimuth(n,bu,bv,pose)
            if reach is None or azimuth is None:
                continue
            pan=math.radians(pose["pan"]+azimuth)
            fx,fy=reach*math.sin(pan),reach*math.cos(pan)
            # 11/19: touching cubes of one colour merge into one blob -> estimate how many cubes it holds
            width=n["SCAN"]["cube_px_150"]*150./max(reach,50)
            many=int(max(1,min(4,round(area/(.65*width*width)))))   # measured: one cube ~0.65*w^2 px
            near=sorted(ordered,key=lambda s:(s["fx"]-fx)**2+(s["fy"]-fy)**2)
            distance=math.hypot(near[0]["fx"]-fx,near[0]["fy"]-fy)
            cubes.append(dict(color=color,u=bu,v=bv,slot=near[0]["index"],distance=distance,count=many))
            for slot in near[:many]:
                if math.hypot(slot["fx"]-fx,slot["fy"]-fy)<=spacing*(1 if slot is near[0] else 1.6):
                    slot["occupied"]=True        # cubes at the sheet edge still block the nearest slot(s)
    if count==1 and cubes:
        for slot in ordered:
            slot["occupied"]=True            # one slot: any cube on the sheet means it is taken
    # 11/27: per-side corrections (left = clockwise loop, right = counter-clockwise); the shared
    # slot_offsets / center_offset stay as the fallback for old configs
    side_key="left" if pose["pan"]<0 else "right"
    by_side=(place.get("offsets_by_side") or {}).get(side_key) or {}
    offsets=by_side.get("slot_offsets",place.get("slot_offsets")) or []
    center=by_side.get("center_offset",place.get("center_offset"))
    model=n["PICK"].get("model",{})
    y=model.get("y",n["PICK"]["grasp_y_default"])
    y_release=y+float(place.get("lift_mm",20))
    lo,hi=n["pan_limits"]()
    chosen=None
    for slot in ordered:
        if count==1:
            off=center or (offsets[0] if offsets else {})
        else:
            off=offsets[slot["index"]] if slot["index"]<len(offsets) else {}
        slot["arm_pan"]=slot["pan"]+float(off.get("pan",0))
        slot["x"]=slot["reach"]+model.get("c",n["PICK"]["grasp_c_default"])+float(off.get("x",0))
        # far row: release a bit higher so the arm reaches farther (arm length limit)
        slot["y"]=y+float(place.get("far_lift_mm" if slot["far"] else "lift_mm",35 if slot["far"] else 20))
        slot["reachable"]=bool(lo<=slot["arm_pan"]<=hi and n["reachable"](slot["x"],slot["y"])
                               and n["arm_safe"](slot["x"],slot["y"])==(slot["x"],slot["y"]))
        if chosen is None and slot["reachable"] and not slot["occupied"]:
            chosen=slot
    if debug is not None:
        debug.update(safe=border,slots=ordered,cubes=cubes,
                     stats=dict(slots=count,side=side_key,occupied=sum(s["occupied"] for s in ordered),
                                unreachable=sum(not s["reachable"] for s in ordered)),best=chosen)
    if chosen is None:
        if count==1 and any(s["occupied"] for s in ordered):
            raise RuntimeError("놓기 칸에 이미 물건이 있습니다. 쌓는 쪽이 가져갈 때까지 기다린 뒤 놓기를 재시도하세요")
        if all(s["occupied"] or not s["reachable"] for s in ordered) and any(s["occupied"] for s in ordered):
            raise RuntimeError("놓기 구역이 가득 찼습니다 (자리 {}개 중 사용 {}개, 팔이 안 닿는 자리 {}개)".format(
                count,sum(s["occupied"] for s in ordered),sum(not s["reachable"] for s in ordered)))
        raise RuntimeError("팔이 닿는 놓기 자리가 없습니다 (자리 {}개)".format(count))
    return chosen["x"],chosen["y"],chosen["arm_pan"],(chosen["u"],chosen["v"])
