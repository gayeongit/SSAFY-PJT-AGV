"""One autonomous, color-selected move using the nine taught lipless poses."""
import argparse
import base64
import json
import math
import re
import signal
import threading
import time
import uuid
from pathlib import Path
from contextlib import contextmanager

# Initialize the board driver's module path before loading the adapter.
from control_diagnostics import (collect_control_rejections, control_stop_fields, observe_control_failures,
                                 record_floor_tag_rejection)
from loading_mission import JawLateralTrim, NoLift, PickTargetLost, Slot, Stop, deliver, pick_from_source, transfer
from loading_markers import (COARSE_TOLERANCE_PX, FLOOR_TILT_RANGE, ZONE_TAGS,
                             bay_observation, confirm_bay, detect_floor_tags)
from loading_motion import (CENTER_BAND, TRAVEL_BAND, EXTENDED_EMPTY_PAN_MIN, EXTENDED_EMPTY_PAN_MAX, at_travel_height, pan_goal,
                            FEEDBACK_GRACE_S, DESCENT_NO_PROGRESS_LIMIT_S, same_pick_footprint,
                            FIRM_PROOF_START_MM, FIRM_PROOF_RISE_MM, FIRM_PROOF_CEILING_MM,
                            EMPTY_READY_BAND, EMPTY_CORRECTION_MIN_MM, EMPTY_READY_MIN_MM, empty_ready_in_band,
                            warehouse_start_pan_ok,
                            LOADING_WALL_TARGET_TOLERANCE_PX, Live, WallSymbolTrack,
                            TRANSPORT_VIEW_AXES, WAREHOUSE_CARRY_PAN_MAX, WAREHOUSE_READY_TILT_MIN,
                            WAREHOUSE_DIRECT_RISE_MIN_MM, WAREHOUSE_DIRECT_RISE_MAX_MM,
                            WAREHOUSE_PICK_TRACKING_FRAMES, WAREHOUSE_SHOULDER_CARRY_MIN_MM,
                            arm_tick_path, closest_open_arm_goal, far_pick_reach, warehouse_carry_lane,
                            measured_transport_edge, near_pick_reach, settings, solve, tip, transport_pose_matches, vis)
from first_floor_descent import FLOOR_BOARD_TILT_RANGE, FLOOR_DESCENT_MIN_Z_MM, FirstFloorDescent
from loading_vision import held_patch, placed_cube_shift, projected_tilt_pixels, zone1_cube_on_board
from lipless_zone2 import cube_pose, project_floor
from warehouse_midface import (FloorReference, NEAR_PAIRED_LATERAL_MM, WAREHOUSE_PROBE_CENTER_X_MM, anchored_floor_reference, contour_landmarks, foreground_floor_yaw,
                               isolated_face_landmarks, landmarks, verify_reframed_yaw)
from cube_instances import detect_dashboard_cubes, foreground_rim_image, tracking_view

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROFILE = HERE / 'loading_profile.json'
CONTACT_RECHECK_LIMIT = 2
WAREHOUSE_PREP_MIN_PAN = 800
WAREHOUSE_PREP_MIN_DEPTH_MM = 100.
# Permit a settled, right-facing startup pose just outside the usual
# 139 mm readiness limit to continue into the warehouse.
WAREHOUSE_STARTUP_HANDOFF_MAX_DEPTH_MM = 141.
# Only for a settled, open, warehouse-facing arm. Do not combine the
# height allowance with the extended depth allowance.
WAREHOUSE_STARTUP_HEIGHT_SLACK_MM = 1.
WAREHOUSE_LIFT_GRIP_WIDTH_TICKS = 12
UNPROVEN_CARGO_VIEW_JAW_WIDTH_TICKS = 6
TRANSPORT_GRIP_WIDTH_TICKS = 10
TRANSPORT_TURN_ELBOW_MAX_TICK = 370
TRANSPORT_TURN_ELBOW_RECENTER_TICK = 347
BASE_ALIGNMENT_LATERAL_LIMIT_PX = 10.0
BOARD_LATERAL_LIMIT_PX = 20.0
BOARD_VERTICAL_LIMIT_PX = 20.0
BOARD_ALIGNMENT_FRAMES = 2
BOARD_MIN_TOTAL_POINTS = 4
ZONE2_FLOOR_BOARD_LATERAL_LIMIT_PX = 30.0
ZONE2_FLOOR_BOARD_VERTICAL_LIMIT_PX = 30.0
FLOOR_TAG_SHIFT_LIMIT_PX = (10.,10.)
FLOOR_GUIDE_SHIFT_LIMIT_PX = (10.,10.)
FLOOR_TAG_AGREEMENT_PX = (2.5,3.)
# Lowest calibrated view for the loading board, subject to the installed tilt stop.
FLOOR_TAG_SEARCH_MAX = 640
FLOOR_TAG_SEARCH_ATTEMPTS = 3
FLOOR_RELEASE_CENTER_LIMIT_PX = 50.0
FLOOR_RELEASE_BOTTOM_MAX_PX = 380.0  # Exclusive, in the pre-tilt view.
ZONE2_FLOOR_LATERAL_LIMIT_MM = 7.0
SEAT_RELEASE_WINDOW_MM = 2.4
FLOOR_TOUCHDOWN_WINDOW_MM = 5.
RELEASE_JAW_TICKS = (400,500)
RELEASE_JAW_GOAL = 478
# All three first-floor bays use the same (target, feedback floor) in mm.
# None keeps the close approach relative to the actual motor target.
FLOOR_APPROACH_STEPS = ((67.,50.),(55.,45.),(49.,None))
TRANSPORT_GRIP_VIEW_SECONDS = .34
WAREHOUSE_STALLED_LIFT_SHOULDER_RATE = 96
WAREHOUSE_NEAR_RECOVERY_MAX_HEIGHT_MM = 100.
WAREHOUSE_BOOST_MAX_DEPTH_MM = 180.
WAREHOUSE_BOOST_SWEEP_MAX_DEPTH_MM = 183.
WAREHOUSE_BOOST_NO_PROGRESS_S = 3.+FEEDBACK_GRACE_S
LOADED_LEFT_PAN_LEAD_TICKS = 24
LOADED_LEFT_PAN_TOLERANCE_TICKS = 5
WAREHOUSE_START_OPEN_TICK = 471
POST_PLACE_HEIGHT_TOLERANCE_MM = 2.5


WAREHOUSE_BOUNDARY_FRAMES = 2
WAREHOUSE_CENTER_X_PX = 320.  # The 640 px view, independent of the jaw/cube offset.
WAREHOUSE_CENTER_TOLERANCE_PX = 30.
# Pixel spread between consecutive images, not a command distance.
WAREHOUSE_EDGE_SPREAD_PX = (8.,8.)
WAREHOUSE_OUTLINE_SPREAD_PX = WAREHOUSE_EDGE_SPREAD_PX * 2
WAREHOUSE_CENTER_MIN_PROGRESS_PX = 1.
STARTUP_POSE_AXES = (0,1,2,4)
STARTUP_POSE_SAMPLE_LIMIT = 2
STARTUP_POSE_RECHECK_LIMITS = (5,8,8,5)
LARGE_CARGO_MAX_WIDTH_PX = 260  # Close raised cube, on the calibrated 640x360 image.
LARGE_CARGO_MAX_BOTTOM_PX = 250
WAREHOUSE_CARGO_MAX_BOTTOM_PX = 270
WAREHOUSE_UPPER_ENTRY_MM = 80.
# Camera tracking during a confirmed warehouse lift only.
WAREHOUSE_LIFT_VIEW_MIN_MM = 70.
WAREHOUSE_LIFT_TILT_MAX = 700
WAREHOUSE_FOLLOW_BAND_PX = (95,210)  # Recenter before losing the edge.
PLACEMENT_CARGO_MAX_WIDTH_PX = 200
LOADING_WALL_TILT_TICK = 545
LOADING_TILT_TOLERANCE_TICKS = 10
LOADING_WALL_MIN_TILT_TICK = 544


def release_in_range(tick):
    return RELEASE_JAW_TICKS[0]<=tick<=RELEASE_JAW_TICKS[1]


class ReleaseReadings:
    """Keep the readings that jaw() would otherwise discard on timeout."""
    def __init__(self,goal,limits):
        self.goal,self.limits=goal,limits
        self.samples=[]
        self.streak=self.best=0

    def __call__(self,tick,load):
        self.samples.append((tick,load))
        ok=self.limits[0]<=tick<=self.limits[1]
        self.streak=self.streak+1 if ok else 0
        self.best=max(self.best,self.streak)
        return ok

    def details(self):
        result=dict(goal_tick=self.goal,tick_limits=self.limits,
                    sample_count=len(self.samples),required_samples=3,longest_streak=self.best,
                    final_streak=self.streak)
        if self.samples:
            ticks,loads=zip(*self.samples)
            result.update(last_tick=ticks[-1],min_tick=min(ticks),max_tick=max(ticks),
                          last_load=loads[-1],min_load=min(loads),max_load=max(loads),
                          below_min_count=sum(t<self.limits[0] for t in ticks),
                          above_max_count=sum(t>self.limits[1] for t in ticks))
        return result

    def failure(self):
        if not self.samples:
            return '집게 열기 목표 {}눈금에서 측정값을 받지 못했습니다.'.format(self.goal)
        tick,load=self.samples[-1]
        lo,hi=self.limits
        reasons=[]
        if tick<lo:
            reasons.append('눈금 하한 {} 미달'.format(lo))
        if tick>hi:
            reasons.append('눈금 상한 {} 초과'.format(hi))
        if not reasons:
            reasons.append('연속 확인 부족' if self.streak<3 else '열림 폭이 안정되지 않음')
        return '집게 열기 목표 {}눈금, 마지막 {}눈금·부하 {}, {} (연속 {}회/필요 3회).'.format(
            self.goal,tick,load,', '.join(reasons),self.streak)


class RaisedFaceCorrection(Stop):
    """Measured yaw from an exposed floor edge, before any arm descent."""
    def __init__(self,box,tilt,yaw):
        super().__init__('CUBE_FACE_NEEDS_TURN','앞 큐브의 옆면에 맞춰 팔 방향을 확인합니다.')
        self.box,self.tilt,self.yaw=box,tilt,yaw


class ContactFluctuation(Stop):
    """A marginal sample before the first lift, eligible for stationary remeasurement."""

class ProofGripDip(Stop):
    """Pause a proof rise and independently check whether the cube already lifted."""

class FloorGripReview(Stop):
    """Leave the camera monitor before looking back at the cargo."""


class _FloorBottomClipped(Exception):
    """Request a fresh camera angle without moving the arm or jaws."""


class WarehouseTiltMiss(Stop):
    """A stationary, in-range camera settled short of the requested angle."""


class WarehouseResampleBlocked(Stop):
    """Keep the public stop code while identifying the failed checks."""
    def __init__(self,message,details):
        super().__init__('WAREHOUSE_RESAMPLE_POSE',message)
        self.details=details


def resample_range(failures,key,label,actual,lower,upper):
    if (lower is not None and actual<lower) or actual>upper:
        expected=dict(min=lower,max=upper)
        display=f'상한 {upper}' if lower is None else f'허용 {lower}~{upper}'
        failures.append(dict(check=key,actual=actual,expected=expected,
                             description=f'{label} {actual} ({display})'))


def resample_equals(failures,key,label,actual,expected):
    if actual!=expected:
        failures.append(dict(check=key,actual=actual,expected=expected,
                             description=f'{label} {actual} (기준 {expected})'))


def parameters(color, zone, layer):
    names = {'r': 'red', 'g': 'green', 'b': 'blue',
             '빨강': 'red', '초록': 'green', '파랑': 'blue'}
    if not isinstance(color, str) or type(zone) is not int or type(layer) is not int:
        raise ValueError('색과 구역·층을 지정해 주세요.')
    color = color.strip().lower()
    color = names.get(color, color)
    if color not in ('red', 'green', 'blue') or zone not in (1, 2, 3) or layer not in (1, 2, 3):
        raise ValueError('색은 R·G·B, 구역과 층은 1~3 중에서 선택하세요.')
    return color, Slot(zone, layer)


def select_candidate(frame, geom, excluded=(), *, isolated_only=False, prefer_framed=False):
    """Rank visible instances separately from their eligibility for pickup."""
    rows = vis.warehouse_objects(frame, geom, instances=True)
    def eligible(b):
        provisional=(b.get('occluded') and b['y']>=105 and b['width']>=75 and b['height']>=64)
        if (b.get('unresolved') or (b['bottom']<219 and not provisional) or not 65<=b['width']<=166
                or not .68<=b['height']/b['width']<=1.76):
            return False
        if any(abs(b['cx']-old['cx'])<30. and abs(b['bottom']-old['bottom'])<26.
               for old in excluded):
            return False
        if isolated_only:
            return not b['clipped'] and not b.get('partitioned') and vis.top_face(frame,b) is not None
        return True

    choices=[b for b in rows if eligible(b)]
    if prefer_framed:
        # Prefer an ordinary, fully measured reach band. A partitioned
        # detection can still guide alignment, never jaw closure.
        choices.sort(key=lambda b:(not b['clipped'] and not b.get('partitioned') and
                                   245<=b['bottom']<=352,
                                   not b.get('occluded'),not b['clipped'],
                                   not b.get('partitioned'),b['bottom']),reverse=True)
    return (choices[0] if choices else None),len(rows)


def warehouse_alignment_entry(frame,geom,box,camera,tilt,*,tracking=False):
    """Check whether straight travel can bring an off-axis floor cube into reach."""
    if (geom is None or not geom[2] or not 612<=tilt<=626 or
            box['clipped'] or box.get('partitioned') or box.get('occluded') or box.get('unresolved') or
            not 175<=box['bottom']<219 or not 65<=box['width']<=125 or
            not .75<=box['height']/box['width']<=1.5 or
            not (6. if tracking else 18.)<=abs(box['cx']-331.)<=215):
        return None
    if box not in vis.warehouse_objects(frame,geom,instances=True):
        return None
    try:
        top=vis.top_face(frame,box)
        yaw=None if top is None else vis.warehouse_top_yaw(top,camera,tilt)
        edge=None if yaw is None else vis.warehouse_floor_front(frame,box,camera,tilt,yaw,wide_yaw=True)
        if edge is None or abs(yaw)>23. or abs(np.degrees(edge[1])-yaw)>5.:
            return None
        anchors=vis.warehouse_planar_points(geom[0],camera,tilt)
        axis=anchors[1]-anchors[0]
        length=np.linalg.norm(axis)
        if not 95.<=length<=195.:
            return None
        axis/=length
        if axis[0]<.95:
            return None
        pt=edge[0]
        along=(WAREHOUSE_PROBE_CENTER_X_MM-pt[0])/axis[0]
        if not (1. if tracking else 5.)<=abs(along)<=100. or np.sign(along)!=np.sign(331.-box['cx']):
            return None
        projected=np.r_[pt+along*axis,86.81]@vis.warehouse_basis(tilt).T
        k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
        uv=cv2.projectPoints(projected[None],np.zeros(3),np.zeros(3),k,d)[0].ravel()
        # This is only a prediction for the wheels. The arm still requires
        # a fresh centered observation and the actual calibrated reach test.
        return float(uv[1]) if 318.<=uv[0]<=344. and (213. if tracking else 219.)<=uv[1]<=344. else None
    except (ValueError,KeyError,TypeError,cv2.error):
        return None


def warehouse_nearest_drive_step(lateral,radial,axis,depth_scale,*,band=1.1,limit=12.):
    """Closest usable arm position on the line the tracks can follow."""
    axis=np.asarray(axis,dtype=float)
    if (axis.shape!=(2,) or not np.all(np.isfinite([lateral,radial,depth_scale,*axis])) or
            not .85<=axis[0]<=1.01 or abs(axis[1])>.47 or not .35<=depth_scale<=1.8):
        return None
    # The local floor coordinates are those of the stationary cube in
    # the camera image. A positive floor y change means less arm reach.
    direction=np.array([axis[0],-depth_scale*axis[1]])
    point=np.array([lateral,radial])
    lo=max(-limit,(-band-lateral)/direction[0])
    hi=min(limit,(band-lateral)/direction[0])
    if lo>hi:
        # This short pulse cannot fully align a larger offset. Leave the
        # existing coarse alignment in charge of that part of the trip.
        return None
    optimum=float(np.clip(-np.dot(point,direction)/np.dot(direction,direction),lo,hi))
    target=point+optimum*direction
    improvement=float(np.linalg.norm(point)-np.linalg.norm(target))
    axis_gain=abs(lateral)-abs(target[0])
    if abs(optimum)<.7 or not (improvement>=.48 or
                              abs(lateral)>band and axis_gain>=.7 and improvement>=-.45):
        return None
    return optimum,improvement


def warehouse_travel_anchors(frame,geom,camera,tilt):
    """Read two stationary tape junctions independently of the cube."""
    if geom is None or not geom[2]:
        return None
    left,right=vis.warehouse_side_support(frame,geom)
    if min(left,right)<.50:
        return None
    try:
        anchors=vis.warehouse_planar_points(geom[0],camera,tilt)
        delta=anchors[1]-anchors[0]
        size=np.linalg.norm(delta)
        if np.isfinite(anchors).all() and 95.<=size<=195. and delta[0]/size>=.89:
            return anchors
    except (ValueError,KeyError,TypeError,cv2.error):
        pass
    return None


def projected_tilt_box(box, camera, old, new):
    """Predict the same stationary cube after changing only camera pitch."""
    x,y,w,h=(box[k] for k in ('x','y','width','height'))
    uv=np.float64([[x,y],[x+w,y],[x,y+h],[x+w,y+h]])
    q=projected_tilt_pixels(uv,camera,old,new)
    lo,hi=q.min(axis=0),q.max(axis=0)
    return dict(cx=float((hi[0]+lo[0])*.5),y=float(lo[1]),bottom=float(hi[1]),width=float(hi[0]-lo[0]))


def projected_warehouse_pan_floor(box,camera,tilt,start_pan,end_pan):
    """Predict only where to look for the same cube, using the measured swivel radius."""
    point=vis.warehouse_planar_points([[box['cx'],box['bottom']]],camera,tilt)[0]
    # Offset from the camera to the swivel, from the warehouse pan calibration.
    pivot=np.array([-9.,92.5])
    yaw=np.deg2rad((end_pan-start_pan)*180./850.)
    c,s=np.cos(yaw),np.sin(yaw)
    xy=(point-pivot)@np.array([[c,-s],[s,c]])+pivot
    ray=np.r_[xy,86.81]@vis.warehouse_basis(tilt).T
    if ray[2]<=0.:
        raise ValueError('Cube projection is behind the camera')
    pixel,_=cv2.projectPoints(ray.reshape(1,3),np.zeros(3),np.zeros(3),
                              np.asarray(camera['intrinsics'],float),np.asarray(camera['distortion'],float))
    return pixel[0,0]


# All bays share a base reach per layer. Positive offsets move toward the robot.
DEPTH_REFERENCE_ZONE = 1
LAYER_OUTWARD_MM = {1: 3., 2: 0., 3: 0.}
ZONE2_LAYER2_OUTWARD_MM = 8.  # Total toward body, including the initial 2 mm.


def load_target(profile, data, slot, model):
    spec = dict(data['cube_transfer_targets']['{}:{}'.format(*slot)])
    # The heading used to verify a placement must match the commanded yaw.
    spec['release'] = [pan_goal(spec['release'][0])] + spec['release'][1:]
    ref = data[spec['ref']] if 'ref' in spec else spec
    if 'ref' in spec and (not ref['approved'] or (ref['zone'], ref['layer']) != tuple(slot)):
        raise ValueError('요청한 구역의 적재 기준을 찾을 수 없습니다.')
    path = profile.parent / ref['image']
    picture = cv2.imread(str(path))
    if picture is None or picture.shape != (360, 640, 3):
        raise ValueError('적재 기준 사진을 읽을 수 없습니다.')
    spec['reference'] = picture
    # The empty guide view must never replace the approved seated cube.
    spec['guide_reference'] = picture
    if slot[0] == 2:
        guide_name = 'zone2-guides-upper.jpg' if slot[1] == 3 else 'zone2-guides-lower.jpg'
        guide = cv2.imread(str(profile.parent / 'fixtures' / guide_name))
        if guide is None or guide.shape != (360, 640, 3):
            raise ValueError('2번 적재판 유도선 기준 사진을 읽을 수 없습니다. ' + guide_name)
        spec['guide_reference'] = guide
    # Keep each bay's own camera, guide and heading. On the second layer
    # use the proven zone 1 seating height instead of the low legacy poses.
    source = data['cube_transfer_targets']['{}:{}'.format(DEPTH_REFERENCE_ZONE,slot[1])]
    if slot[1]==2:
        spec['release'][1:3]=source['release'][1:3]
    base_x, _ = tip(model,source['release'][1:3])
    own_x, _ = tip(model,spec['release'][1:3])
    spec['outward_mm'] = LAYER_OUTWARD_MM[slot[1]]
    if tuple(slot)==(2,2):
        spec['outward_mm'] += ZONE2_LAYER2_OUTWARD_MM
    spec['approach_depth_mm'] = base_x - spec['outward_mm']
    spec['depth_correction_mm'] = spec['approach_depth_mm'] - own_x
    return spec


def placement_axes(model, target, level):
    """Choose a nearby motor tick pair at the shared reach and taught height."""
    taught = tuple(target['release'][1:3])
    _, z = tip(model, taught)
    x = target['approach_depth_mm']
    s, e = solve(model, x, z, taught)
    def error(candidate):
        px, pz = tip(model, candidate)
        return (px-x)**2 + (pz-z)**2
    return min(((u,v) for u in range(s-1,s+2) for v in range(e-1,e+2)), key=error)


# Zone 2, 2026-12-22: frames 74129 (615 ticks) and 74112 (608 ticks).
# The adjacent stack hides the outer half of the left guide. Sample only
# its exposed inner crossings and the six unobstructed right crossings.
ZONE2_LOWER_GUIDES = (((121,12),(129,90),(141,164)),
                      ((500,15),(556,26),(491,85),(545,89),(479,151),(532,151)))
ZONE2_LOWER_CENTER = ((279,79),(362,77),(280,155),(357,153))
# Coordinates of ink intersections in the 640x360 guide images.
# Do not sample the hand, stack, panel outline or anything outside the panel.
GUIDE_COLUMNS = {
    (1,1): (((529,25),(584,36),(518,99),(573,104),(505,167),(558,168)),),
    (1,2): (((515,23),(570,32),(505,95),(560,99),(492,163),(545,163)),),
    (1,3): (((522,27),(576,38),(510,101),(566,105),(498,168),(551,168)),),
    (2,1): ZONE2_LOWER_GUIDES,
    (2,2): ZONE2_LOWER_GUIDES,
    (2,3): (((121,31),(129,112),(141,184)),
            ((500,36),(556,46),(491,106),(545,110),(479,173),(532,172))),
    (3,1): (((82,27),(141,18),(89,97),(147,94),(100,162),(156,163)),),
    (3,2): (((87,27),(148,18),(94,97),(153,94),(106,163),(162,164)),),
    (3,3): (((85,29),(146,19),(92,98),(152,95),(104,164),(160,165)),),
}
# The center column is only usable before the gripper covers it.
CENTER_GUIDES = {
    (2,1): ZONE2_LOWER_CENTER,
    (2,2): ZONE2_LOWER_CENTER,
    (2,3): ((279,103),(362,101),(280,179),(357,178)),
    (1,1): ((300,90),(385,91),(301,166),(379,166)),
    (3,1): ((286,94),(372,95),(285,169),(366,172)),
}


def descent_board_lateral_limit_px(slot):
    """Board offset after base alignment, independent of per-marker drift."""
    return ZONE2_FLOOR_BOARD_LATERAL_LIMIT_PX if slot==Slot(2,1) else BOARD_LATERAL_LIMIT_PX


def board_vertical_limit_px(slot):
    """Absolute offset from the taught image, independent of frame-to-frame tag drift."""
    return ZONE2_FLOOR_BOARD_VERTICAL_LIMIT_PX if slot==Slot(2,1) else BOARD_VERTICAL_LIMIT_PX


def board_image_aligned(shift,slot,allow_base=False):
    lateral=BASE_ALIGNMENT_LATERAL_LIMIT_PX if allow_base else descent_board_lateral_limit_px(slot)
    return (shift is not None and abs(shift['cx'])<=lateral
            and abs(shift['bottom'])<=board_vertical_limit_px(slot))


class Wall:
    """Register the painted grid alone, even when the outer bay has one visible column."""
    def __init__(self, picture, slot):
        self.slot=tuple(slot)
        self.columns=GUIDE_COLUMNS[self.slot]
        self.center=CENTER_GUIDES.get(self.slot,())
        edges=self.edges(picture)
        # Constrain even the live search windows to the interior of the
        # calibrated board. The middle bay narrows towards the floor.
        self.windows={}
        for column in (*self.columns,self.center):
            for x,y in column:
                left,right={1:(270,625),2:(71,607),3:(35,399)}[self.slot[0]]
                if self.slot[0]==2 and y>=140 and self.slot!=(2,3):
                    left,right=87,581
                if self.slot==(2,3) and y>=170:
                    left,right=87,581
                floor=256 if self.slot==(2,3) else 206
                self.windows[x,y]=(max(left,x-43),min(right,x+44),max(0,y-43),min(floor,y+44))
        self.patches={(x,y):tuple(e[y-11:y+12,x-11:x+12].copy() for e in edges)
                      for column in (*self.columns,self.center) for x,y in column}

    @staticmethod
    def edges(frame):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        return tuple(cv2.Sobel(gray,cv2.CV_32F,i,1-i,ksize=3) for i in (0,1))

    def matches(self,frame):
        # Both horizontal and vertical strokes must be present at the same pixel.
        if frame is None or frame.shape!=(360,640,3):
            return {}
        edges=self.edges(frame)
        matched={}
        for (x,y),patch in self.patches.items():
            left,right,top,bottom=self.windows[x,y]
            scores=[cv2.matchTemplate(e[top:bottom,left:right],p,cv2.TM_CCORR_NORMED)
                    for e,p in zip(edges,patch)]
            combined=(scores[0]+scores[1])*.5
            _,peak,_,(u,v)=cv2.minMaxLoc(combined)
            if peak<.62 or min(s[v,u] for s in scores)<.39:
                continue
            combined[max(0,v-4):v+5,max(0,u-4):u+5]=-1.
            if peak-cv2.minMaxLoc(combined)[1]<.025:
                continue
            matched[(x,y)]=(left+u+11-x,top+v+11-y)
        return matched

    def read(self,frame):
        matches=self.matches(frame)
        groups=[[p for p in col if p in matches] for col in self.columns]
        center=[p for p in self.center if p in matches]
        if self.center:
            groups.append(center)
        # Count all visible crossings together. A covered guide may contribute zero.
        points=[p for group in groups for p in group]
        if len(points)<BOARD_MIN_TOTAL_POINTS:
            return None
        src=np.float32(points)
        offsets=np.float32([matches[p] for p in points])
        mat,mask=cv2.estimateAffine2D(src,src+offsets,ransacReprojThreshold=2.6)
        if mat is None or mask is None or not np.isfinite(mat).all():
            return None
        keep=mask.ravel().astype(bool)
        good={p for p,valid in zip(points,keep) if valid}
        counts=[len(good.intersection(group)) for group in groups]
        if (len(good)<BOARD_MIN_TOTAL_POINTS
                or not all(.88<=mat[i,i]<=1.12 for i in range(2))
                or max(abs(mat[0,1]),abs(mat[1,0]))>.085):
            return None
        if sum(n>0 for n in counts)==1:
            if np.any(np.ptp(src[keep],axis=0)<[40,50]):
                return None
            # With only one outlying column, a one-pixel fit error can
            # magnify at the stack. Prefer translation for parallel shifts.
            if np.max(np.ptp(offsets[keep],axis=0))<=4:
                dx,dy=np.median(offsets[keep],axis=0)
            elif np.ptp(src[keep,1])>=100:
                dx,dy=mat@[347.,229.,1.]-[347.,229.]
            else:
                return None
        else:
            dx,dy=mat@[347.,229.,1.]-[347.,229.]
        if abs(dx)>32 or abs(dy)>30:
            return None
        return dict(cx=float(dx),bottom=float(dy),guide=True,guide_points=len(good),
                    guide_counts=counts)

    def guide_drift(self,reference,frame):
        # Both frames must show the SAME taught crossings. Never learn
        # new patches from live pixels as the gripper descends.
        prior,now=self.matches(reference),self.matches(frame)
        common=[p for col in self.columns for p in col if p in prior and p in now]
        if len(common)<3:
            return None
        steps=np.float32([np.subtract(now[p],prior[p]) for p in common])
        delta=np.median(steps,axis=0)
        keep=np.max(np.abs(steps-delta),axis=1)<=1.5
        if (keep.sum()<3 or keep.sum()*2<=len(common)
                or np.any(np.ptp(np.float32(common)[keep],axis=0)<[35,45])):
            return None
        return np.median(steps[keep],axis=0)


def board_pitch_step(actual,reference,bottom):
    """Take up the camera deadband if either height check still fails."""
    delta=round(bottom/1.75)
    if abs(actual-reference)>LOADING_TILT_TOLERANCE_TICKS and abs(delta)<=4:
        delta=8 if actual<reference else -8
    elif abs(bottom)>BOARD_VERTICAL_LIMIT_PX and abs(delta)<=4:
        delta=8 if bottom>0 else -8
    return int(np.clip(actual+delta,reference-11,reference+6))


def board_pitch_recovery_goal(actual,release_tilt,bottom):
    """Aim inside the permitted seating angle instead of at the hard edge."""
    return int(np.clip(actual+round(bottom/1.75),release_tilt-9,release_tilt+5))


def loading_hover_height(slot,seat_z):
    # Leave room for a shoulder lead between travel and the higher approach.
    return max(86.,seat_z+(27. if slot.level==3 else 22.))


def move_pose(bot, goal, radial, vertical, held, clearance=False,*,distance_context=None,monitor=None,
              seat_tolerance=None,seat_tick_limit=None,seat_height_max=None):
    q = bot.q()
    if max(abs(a-b) for a, b in zip(q[1:3], goal)) <= 3:
        return
    try:
        options=dict(empty_recovery=not held,seat_precision=not clearance)
        if distance_context is not None:
            options['distance_context']=distance_context
        if seat_height_max is not None:
            # On a settled final step, hand off to board verification instead
            # of retrying the descent against an already supported stack.
            tx,tz=tip(bot.model,goal)
            limit=bot.seat_release_window()
            def within_seat(p):
                px,pz=tip(bot.model,p[1:3])
                return abs(px-tx)<=limit and tz-limit<=pz<=seat_height_max
            options['distance_context']=dict(confirm=lambda p:not within_seat(p))
            # arm_descent uses this only after 1.1 s without progress.
            options['seat_tolerance']=(limit,min(limit,seat_height_max-tz))
        if monitor is not None:
            options['monitor']=monitor
        if seat_tolerance is not None:
            options['seat_tolerance']=seat_tolerance
        if seat_tick_limit is not None:
            options['seat_tick_limit']=seat_tick_limit
        bot.arm(goal, radial, vertical, held, **options)
    except Stop as e:
        if held and seat_height_max is not None and e.code in ('ARM_STALLED','ARM_DEADLINE'):
            # The arm controller has braked. Only _place can authorize release,
            # after a fresh board/face check and a position check or replan.
            pose=bot.guard(force=True)
            px,pz=tip(bot.model,pose[1:3])
            bot.emit('seat_height_rechecked',trigger=e.code,pose=pose,target_mm=(tx,tz),
                     actual_mm=(px,pz),depth_error_mm=px-tx,height_error_mm=pz-tz,
                     depth_limit_mm=limit,height_limits_mm=(tz-limit,seat_height_max),
                     within_release_window=within_seat(pose))
            return
        pose=bot.q()
        actual = np.asarray(tip(bot.model, pose[1:3]))
        target = np.asarray(tip(bot.model, goal))
        if e.code != 'ARM_STALLED' or np.max(np.abs(actual-target)) > 2.2:
            raise


class TransferRobot(FirstFloorDescent,Live):
    synchronized_descent = True
    recover_pick_target = True
    adaptive_warehouse_jaws = True
    warehouse_face_trigger_deg = 7.5
    warehouse_face_bottom_limit_px = 339
    bounded_far_face_alignment = True
    warehouse_alignment_tolerance_px = vis.WAREHOUSE_PICK_TOLERANCE_PX

    def __init__(self, profile, cancel, emit, evidence, *, color, slot):
        super().__init__(profile, cancel, emit, evidence)
        self.color, self.destination = color, slot
        self.target = load_target(profile, self.p, slot, self.model)
        self.floor_depth=round(self.target['approach_depth_mm'],1)
        self.floor_touchdown_max=self.floor_depth+6.2
        self.wall = Wall(self.target['guide_reference'],slot)
        # Use the existing metric midface + far pickup paths for every destination.
        self.single_cube_recipe = {'mode': 'stack_third'}
        self.p['zones'][str(slot.zone)] = dict(pan=self.target['release'][0],
                                               guide_x=self.target['guide_x'])

    def _transfer_tracking_view(self,frame):
        # Reference and live images must retain the same green silhouette
        # across jaw closure, lifting, rotation and recovery.
        return tracking_view(frame,self.color,warehouse_green=self.color=='green')

    def fresh(self, timeout=2.6):
        f, a = super().fresh(timeout)
        return f, self._transfer_tracking_view(a)

    def pick_from_warehouse(self,dest,emit,selected=None,*,first=None):
        """One warehouse approach per request. Preserve the original failure."""
        try:
            if first is not None:
                target=self._align_detected_warehouse_cube(first)
            elif selected is not None:
                target=selected
            else:
                self.view('warehouse')
                target=self.find('warehouse')
            emit('target_selected',source='warehouse',dest=dest)
            plan=self.plan_pick('warehouse',target)
            emit('pick_start',source='warehouse',dest=dest,attempt=1)
            try:
                return self.pick(plan)
            except NoLift as error:
                emit('lift_failed',source='warehouse',dest=dest,attempt=1,reason=str(error))
                self.leave_failed_pick(plan)
                raise
        except Stop:
            if self.drive is not None:
                self.drive.stop()
            raise

    def block_warehouse_resample(self,phase,reason,q,failures,**extra):
        if not failures:
            return
        details=dict(phase=phase,trigger_code=reason,pose=q,failed_checks=failures,**extra)
        self.emit('warehouse_resample_blocked',**details)
        message='재탐색 중단 · '+' · '.join(check['description'] for check in failures)
        raise WarehouseResampleBlocked(message,details)

    def resample_arm_checks(self,q,failures):
        resample_range(failures,'shoulder_tick','어깨 눈금',q[1],*EMPTY_READY_BAND[0])
        resample_range(failures,'elbow_tick','팔꿈치 눈금',q[2],*EMPTY_READY_BAND[1])
        if self.held is None and empty_ready_in_band(*q[1:3]) and not self.empty_ready_at_height(q):
            try:
                x,z=tip(self.model,q[1:3])
            except ValueError:
                resample_equals(failures,'arm_clearance','집게 끝 경로',q[1:3],'충돌 없는 자세')
            else:
                resample_range(failures,'arm_depth_mm','집게 깊이(mm)',x,118.,139.)
                resample_range(failures,'arm_height_mm','집게 높이(mm)',z,116.,134.)

    def resample_warehouse_checks(self,q,failures):
        resample_equals(failures,'held_cube','큐브 보유 상태',
                        '잡고 있음' if self.held is not None else '비어 있음','비어 있음')
        resample_range(failures,'pan_tick','좌우 회전 눈금',q[0],925,984)
        resample_range(failures,'camera_tilt_tick','카메라 기울기 눈금',q[4],608,647)

    def retry_warehouse_view(self,retry,reason):
        q=self.guard(force=True)
        failures=[]
        resample_equals(failures,'region','현재 구역',self.region,'warehouse')
        self.resample_warehouse_checks(q,failures)
        self.block_warehouse_resample('retry_admission',reason,q,failures)
        jaw_goal=self.bus.read2(4,42)
        jaw_load=self.bus.read2(4,60)&1023
        resample_range(failures,'jaw_tick','집게 실제 열림 눈금',q[3],465,vis.WAREHOUSE_MAX_OPEN_TICK)
        resample_range(failures,'jaw_goal','집게 목표 눈금',jaw_goal,464,vis.WAREHOUSE_MAX_OPEN_TICK)
        if failures:
            if (reason not in ('JAW_CENTER_NOT_VERIFIED','JAW_3D_UNCERTAIN','JAW_REACH_LIMITED')
                    or not 457<=q[3]<=481 or not 464<=jaw_goal<=481):
                self.block_warehouse_resample('retry_jaw_open',reason,q,failures,
                                              jaw_goal=jaw_goal,jaw_load=jaw_load)
            q=self.wait_after_failed_probe(q,reason)
        if not self.empty_ready_at_height(q):
            x,z=tip(self.model,q[1:3])
            if reason=='WAREHOUSE_REACH_DRIFT' and 959<=q[0]<=975 and 611<=q[4]<=646 and 178.<=x<=192. and 30.<=z<35.:
                self.retract_empty_after_reach_drift(q,x)
            self.to_high(startup=True)
        q=self.guard(force=True)
        if not self.empty_ready_at_height(q) and self.near_empty_warehouse_ready(q):
            q=self.hold_empty_warehouse_ready(q,'before_warehouse_retry')
        if not self.empty_ready_at_height(q):
            raise Stop('TRAVEL_HEIGHT','재탐색 전에 어깨·팔꿈치가 운반 허용 위치에 들어오지 않았습니다.',
                       details=dict(pose=q,travel_band=EMPTY_READY_BAND))
        self.axis(1,self.p['warehouse_pan'],False)
        tilt=self.p['warehouse_tilt']+(12,-10,16)[retry-1]
        self.warehouse_scan_reference=None
        tilt_command=self.axis(5,tilt,False,allow_short_warehouse_tilt=True)
        keep_measured_tilt=tilt_command is False
        if keep_measured_tilt:
            self.freeze((5,))
        pose=self.guard(force=True)
        if not keep_measured_tilt and abs(pose[4]-tilt)>5:
            keep_measured_tilt=True
            self.freeze((5,))
        if not self.empty_ready_at_height(pose) and self.near_empty_warehouse_ready(pose):
            pose=self.hold_empty_warehouse_ready(pose,'after_warehouse_retry_tilt')
        if keep_measured_tilt:
            lo,hi=self.bounds[5]
            pose=self.stationary_empty_tilt_anchor(pose,max(lo,608),min(hi,647),
                                                   'warehouse_retry_tilt',tilt)
            self.emit('warehouse_retry_tilt_using_measured',target_tilt=tilt,actual_tilt=pose[4],pose=pose)
        failures=[]
        pan=self.p['warehouse_pan']
        resample_range(failures,'pan_tick','좌우 회전 눈금',pose[0],pan-5,pan+5)
        resample_range(failures,'camera_tilt_tick','카메라 기울기 눈금',pose[4],608,647)
        self.resample_arm_checks(pose,failures)
        resample_range(failures,'jaw_tick','집게 실제 열림 눈금',pose[3],q[3]-3,q[3]+3)
        self.block_warehouse_resample('retry_camera_confirmation',reason,pose,failures,
                                      target_pan=pan,target_tilt=tilt)
        self.emit('warehouse_pick_retry',retry=retry,reason=reason,tilt=pose[4])
        def stationary(frame):
            if max(abs(a-b) for a,b in zip(self.q(),pose))<=2:
                return self._warehouse_observation(frame)
        try:
            _,_,observed=self.stable(stationary,(3.,3.),timeout=2.2)
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            observed=None
        target=observed['target'] if observed else None
        if target is not None:
            actual=self.guard(force=True)
            failures=[]
            axes=(('pan_tick','좌우 회전'),('shoulder_tick','어깨'),('elbow_tick','팔꿈치'),
                  ('jaw_tick','집게'),('camera_tilt_tick','카메라 기울기'))
            for (key,label),value,reference in zip(axes,actual,pose):
                resample_range(failures,key,label+' 눈금',value,reference-2,reference+2)
            jaw_load=self.bus.read2(4,60)&1023
            self.block_warehouse_resample('retry_before_base',reason,actual,failures,
                                          previous_pose=pose,jaw_load=jaw_load)
            error=331.-target['cx']
            sign=(1 if error>0 else -1) if abs(error)>6. else (-1,1,-1)[retry-1]
            self.pulse(sign,min(11.,abs(error)),False,precision=True)
            self.emit('warehouse_pick_retry_base',retry=retry,direction=sign,
                      target_px=[target['cx'],target['bottom']])
        else:
            self.emit('warehouse_pick_retry_stationary',retry=retry,reason='no_verified_target')
        if keep_measured_tilt:
            # Verify the warehouse at the usable pitch, including after a
            # chassis nudge. Do not command another pitch just to resume.
            self.warehouse_scan_reference=None
            self.verified_warehouse_face_pan=None
            self.last_warehouse_align_sign=None
            self.confirm_warehouse_view()
            self.emit('view_ready',location='warehouse')
        else:
            self.view('warehouse')

    def empty_resample_jaw(self,q):
        return (465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                464<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK)

    def wait_after_failed_probe(self,anchor,reason):
        # No commands are sent while confirming the opened jaw. Allow the
        # arm to settle near its measured pose without treating a single
        # encoder sample as proof of continued motion.
        axes=((0,'pan','좌우 회전'),(1,'shoulder','어깨'),(2,'elbow','팔꿈치'),(4,'tilt','카메라 기울기'))
        previous=None
        observations=[]
        for _ in range(12):
            self.cancel.wait(.08)
            q=self.guard(force=True)
            failures=[]
            self.resample_warehouse_checks(q,failures)
            self.block_warehouse_resample('retry_probe_pose',reason,q,failures,anchor=anchor)
            jaw_goal=self.bus.read2(4,42)
            jaw_load=self.bus.read2(4,60)&1023
            for j,key,label in axes:
                resample_range(failures,key+'_from_anchor',label+' 눈금',q[j],anchor[j]-4,anchor[j]+4)
            resample_range(failures,'jaw_tick','집게 실제 열림 눈금',q[3],465,vis.WAREHOUSE_MAX_OPEN_TICK)
            resample_range(failures,'jaw_goal','집게 목표 눈금',jaw_goal,464,vis.WAREHOUSE_MAX_OPEN_TICK)
            settled_at=previous
            previous=None if failures else q
            if settled_at is not None and not failures:
                for j,key,label in axes:
                    resample_range(failures,key+'_between_samples',label+' 연속 측정 눈금',q[j],
                                   settled_at[j]-2,settled_at[j]+2)
            observations.append(dict(pose=q,jaw_goal=jaw_goal,jaw_load=jaw_load,failed_checks=failures))
            if not failures and settled_at is not None:
                self.emit('warehouse_retry_jaw_settled',pose=q,anchor=anchor,jaw_goal=jaw_goal,
                          jaw_load=jaw_load,samples=len(observations),
                          axis_delta={key:q[j]-anchor[j] for j,key,_ in axes})
                return q
        last=observations[-1]
        failures=last['failed_checks'] or [dict(check='stable_sample_count',actual=1,expected=2,
                                                description='조건에 맞는 연속 측정 1회 (필요 2회)')]
        self.block_warehouse_resample('retry_probe_settle',reason,last['pose'],failures,
                                      anchor=anchor,jaw_goal=last['jaw_goal'],jaw_load=last['jaw_load'],
                                      observations=observations)

    def retract_empty_after_reach_drift(self,q,x):
        # A low, open jaw can retract and rise inside the warehouse pocket.
        # Resume camera and wheel searching only after the general lift.
        goal=solve(self.model,x-3.,43.,q[1:3])
        self.emit('warehouse_low_empty_retract',pose=q,goal=goal)
        try:
            self.arm(goal,(x-12.,min(197.,x+10.)),(30.,54.),empty_recovery=True)
        except Stop as error:
            if error.code!='ARM_STALLED':
                raise
            actual=self.guard(force=True)
            xx,zz=tip(self.model,actual[1:3])
            if (max(abs(actual[j]-q[j]) for j in (0,3,4))>2 or
                    not 39.<=zz<=47. or not x-7.<=xx<=x-1.):
                raise
            self.emit('warehouse_low_empty_retract_verified',pose=actual)

    def floor_carry_view(self):
        # This view belongs to the plate. It cannot establish loss of cargo.
        hold=getattr(self,'held',None)
        return bool(hold and hold.get('lift_proven') and isinstance(self.region,Slot)
                    and self.region==self.destination and
                    (getattr(self,'_floor_down_active',False) or hold.get('floor_view_grip') is not None))

    def check_hold(self):
        q=self.q()
        load=self.bus.read2(4,60)&1023
        raw_load=load
        goal=self.bus.read2(4,42)
        expected=self.held['tick'] if self.held is not None else None
        floor=(self.held or {}).get('floor_view_grip')
        if floor is not None:
            return self.check_floor_view_grip(floor,q,goal,raw_load)
        touchdown=getattr(self,'_floor_touchdown',None)
        if (goal==392 and self.floor_touchdown_pose(q,expected,touchdown)):
            if not touchdown.get('grip_logged'):
                touchdown['grip_logged']=True
                self.emit('zone{}_touchdown_grip_verified'.format(self.destination.zone),pose=q,load=load,goal=goal,
                          width_delta_ticks=abs(q[3]-expected),
                          target_mm=touchdown['target'],depth_limit_mm=self.floor_touchdown_max)
            return q
        seating=getattr(self,'_zone1_seat_grip',None)
        if (seating is not None and expected is not None and goal==392 and self.zone1_seat_encoder_safe(q,expected,seating)):
            return q
        if self.held is not None and self.held.get('verified_shoulder_lead'):
            anchor=self.held.get('stationary_pitch_origin') or self.held.get('stationary_board_origin')
            if (anchor is not None and goal==392 and 548<=q[4]<=645
                    and 393<=q[3]<=412 and abs(q[3]-expected)<=2
                    and max(abs(q[j]-anchor[j]) for j in (0,1,2,3))<=2):
                return q
            placing=self.held.get('checked_floor_seat')
            if (placing is not None and self.region==self.destination and self.destination.level==1 and goal==392 and max(abs(q[j]-placing[j]) for j in (0,3,4))<=2):
                x,z=tip(self.model,q[1:3])
                if self.floor_depth-9.<=x<=self.floor_depth+6. and 27.55<=z<=92.:
                    return q
        geometry=expected is not None and abs(q[3]-expected)<=3 and goal==392
        verified=self.held is not None and self.held.get('lift_proven')
        early=self.held is not None and self.held.get('source')=='warehouse' and not self.held.get('lift_proven')
        # A closed, confirmed grasp is a state, not a new image request per
        # joint sample. Keep the latch command interlock and the existing log.
        if goal==392 and (verified or (self.held and self.held.get('warehouse_lift_pending')
                                       and self.held.get('close_confirmed'))):
            if not geometry and not self.held.get('width_change_logged'):
                self.emit('hold_changed_measurement',**self.transport_grip_reading(q,expected,goal,load,raw_load))
                self.held['width_change_logged']=True
            return q
        if self.held is not None and self.held.get('warehouse_lift_pending'):
            width_delta=abs(q[3]-expected)
            failed={}
            if not self.held.get('close_confirmed'):
                failed['close_not_confirmed']=dict(actual=False,expected=True)
            if goal!=392:
                failed['jaw_goal_changed']=dict(actual=goal,expected=392)
            if not 393<=q[3]<=412:
                failed['jaw_tick_outside_window']=dict(actual=q[3],limits=(393,412))
            if width_delta>WAREHOUSE_LIFT_GRIP_WIDTH_TICKS:
                failed['jaw_width_changed']=dict(delta_ticks=width_delta,limit_ticks=WAREHOUSE_LIFT_GRIP_WIDTH_TICKS)
            if not failed:
                return q
            detail=dict(pose=q,goal=goal,expected_tick=expected,load=load,failed_checks=failed)
            self.emit('continuous_lift_grip_lost',**detail)
            raise Stop('HOLD_CHANGED','운반 상승 중 집게 상태가 확인 범위를 벗어났습니다.',details=detail)
        visual_lift=getattr(self,'_visual_contact_lift',None)
        if visual_lift is not None:
            x,z=tip(self.model,q[1:3])
            anchor=visual_lift['pose']
            cx,cz=visual_lift['contact']
            if (early and geometry and 393<=q[3]<=412 and abs(q[3]-anchor[3])<=2 and max(abs(q[j]-anchor[j]) for j in (0,4))<=1
                    and abs(x-cx)<=6. and cz-1.5<=z<=visual_lift['maximum_z']
                    and time.monotonic()<=visual_lift['until']):
                return q
            self.emit('visual_contact_lift_hold_unstable',pose=q,load=load,goal=goal)
            raise Stop('HOLD_CHANGED','짧게 들어보는 중 집게 폭이나 팔 위치가 달라졌습니다.')
        if verified and not geometry and self.transport_grip_in_range(q,goal):
            track=getattr(self,'_wall_track',None)
            if track is not None and self.wall_grip_by_width(track.zone,'hold',q=q,goal=goal):
                return q
            return self.confirm_transport_grip_on_move(q,load)
        if not geometry:
            detail=self.transport_grip_reading(q,expected,goal,load,raw_load)
            if touchdown is not None and self.region==self.destination and self.destination.level==1:
                depth=tip(self.model,q[1:3])[0]
                detail.update(touchdown_depth_mm=round(depth,3),touchdown_depth_limit_mm=self.floor_touchdown_max)
            self.emit('hold_changed_measurement',**detail)
            if (early and self.held.get('contact_rechecks',0)<CONTACT_RECHECK_LIMIT and goal==392 and
                    393<=q[3]<=412 and abs(q[3]-expected)<=6):
                raise ContactFluctuation('HOLD_CHANGED','접촉 직후 집게 폭을 다시 확인합니다.')
            raise Stop('HOLD_CHANGED','운반 중 집게 폭이나 목표 눈금이 변했습니다.',details=detail)
        return q

    def floor_touchdown_pose(self,q,expected,scope):
        if (scope is None or expected is None or self.region!=self.destination or self.destination.level!=1 or self.held is None
                or not self.held.get('lift_proven') or time.monotonic()>scope['until']):
            return False
        origin=scope['pose']
        sx,sz=scope['target']
        x,z=tip(self.model,q[1:3])
        # The tilt may change for the final camera-only touchdown view.
        return (abs(q[0]-origin[0])<=2 and (611<=q[4]<=640 or self.floor_view_matches(q)) and (self.floor_carry_view() or
                (395<=q[3]<=407 and abs(q[3]-expected)<=4)) and sx-5.5<=x<=self.floor_touchdown_max
                and FLOOR_DESCENT_MIN_Z_MM<=z<=self.seat_height_max(sz))

    def arm_floor_touchdown(self,q,seat):
        # Called only for the true seat target, never for approach-only.
        self._floor_touchdown=dict(pose=q,target=tip(self.model,seat),until=time.monotonic()+45.)

    def seat_release_window(self,default=SEAT_RELEASE_WINDOW_MM):
        if self.destination.level==1 and (getattr(self,'_floor_touchdown',None) or {}).get('confirmed'):
            return FLOOR_TOUCHDOWN_WINDOW_MM
        return default

    def zone1_seat_encoder_safe(self,q,expected,seating):
        origin=seating['pose']
        x,z=tip(self.model,q[1:3])
        return (self.region==Slot(1,1) and self.held is not None and self.held.get('lift_proven')
                and time.monotonic()<=seating['until'] and 395<=q[3]<=407 and abs(q[3]-expected)<=4
                and max(abs(q[j]-origin[j]) for j in (0,4))<=2
                and seating['range'][0]<=x<=seating['range'][1]
                and seating['range'][2]<=z<=seating['range'][3])

    def check_floor_view_grip(self,floor,q,goal,raw):
        """The carried cube normally leaves the frame when looking at floor tags."""
        origin=floor['origin']
        if (self.region!=self.destination or not self.travel_ready(q) or
                not 544<=q[4]<=645 or max(abs(q[i]-origin[i]) for i in range(3))>3):
            raise Stop('BOARD_POSE','바닥 마커 확인 중 운반 자세가 바뀌었습니다.',
                       details=dict(pose=q,origin=origin,axis_limit_ticks=3,tilt_limits=(544,645)))
        delta=abs(q[3]-floor['jaw'])
        valid=self.transport_grip_in_range(q,goal)
        review=delta>2
        advisory=bool(self.held.get('lift_proven') and goal==392)
        if (advisory or (valid and not review)) and floor.get('logged'):
            return q
        detail=self.transport_grip_reading(q,self.held['tick'],goal,raw,raw)
        detail.update(phase='floor_markers',anchor_tick=floor['jaw'],anchor_delta_ticks=delta,
                      review_delta_limit_ticks=2,jaw_limits=(393,412),goal_required=392)
        if advisory and (not valid or review):
            self.emit('hold_changed_measurement',**detail)
            floor['logged']=True
            return q
        if not valid:
            self.emit('hold_changed_measurement',**detail)
            raise Stop('HOLD_CHANGED','바닥 마커 확인 중 집게 폭이 운반 범위를 벗어났습니다.',details=detail)
        if review:
            detail.update(width_changed=True)
            raise FloorGripReview('FLOOR_GRIP_RECHECK','바닥 마커 확인 중 집게 상태가 달라져 큐브 밑변 확인이 필요합니다.',
                                  details=detail)
        self.emit('loading_floor_grip_confirmed',**detail)
        floor['logged']=True
        return q

    def wall_grip_by_width(self,zone,phase,*,q=None,goal=None):
        # Only the active wall scan can supply a confirmed target. Never
        # substitute a width reading for a guide, a floor tag or a new lift.
        track=getattr(self,'_wall_track',None)
        if (track is None or track.zone!=zone or track.confirmed_step is None
                or not self.held or not self.held.get('lift_proven')
                or self.held.get('tick') is None or not isinstance(self.region,Slot)
                or self.region!=self.destination or self.region.zone!=zone):
            return False
        if q is None:
            q=self.guard(force=True)
        if not self.travel_ready(q):
            return False
        if goal is None:
            goal=self.bus.read2(4,42)
        expected=self.held['tick']
        if goal!=392:
            raise Stop('HOLD_CHANGED','벽 표식 정렬 중 집게 폭 또는 닫힘 목표가 달라졌습니다.',
                       details=dict(zone=zone,phase=phase,pose=q,jaw_tick=q[3],jaw_range=(393,412),
                                    expected_tick=expected,width_delta_ticks=abs(q[3]-expected),
                                    width_limit_ticks=TRANSPORT_GRIP_WIDTH_TICKS,goal=goal,expected_goal=392))
        # Check every sample but only log the first use per step and phase.
        key=(track.step,phase)
        if getattr(track,'width_logged',None)!=key:
            self.emit('loading_symbol_grip_by_width',zone=zone,phase=phase,
                      confirmed_step=track.confirmed_step,step=track.step,jaw_tick=q[3],
                      expected_tick=expected,width_delta_ticks=abs(q[3]-expected),
                      width_limit_ticks=TRANSPORT_GRIP_WIDTH_TICKS,goal=goal)
            track.width_logged=key
        return True

    def transport_grip_in_range(self,q,goal):
        delta=abs(q[3]-self.held['tick'])
        return goal==392 and 393<=q[3]<=412 and delta<=TRANSPORT_GRIP_WIDTH_TICKS

    def transport_grip_reading(self,q,expected,goal,load,raw_load):
        after_turn = bool(self.held and self.held.get('transport_turn_completed'))
        return dict(pose=q,tick=q[3],expected_tick=expected,goal=goal,load=load,raw_load=raw_load,
                    width_delta_ticks=abs(q[3]-expected) if expected is not None else None,
                    transport_width_limit_ticks=TRANSPORT_GRIP_WIDTH_TICKS,
                    after_transport_turn=after_turn)

    def confirm_transport_grip_on_move(self,q,load):
        """A verified cargo can keep moving through small encoder/output changes."""
        previous=self.held.get('transport_grip_view')
        cached_time=previous.get('time') if previous is not None else None
        if (cached_time is not None and time.monotonic()-cached_time<=TRANSPORT_GRIP_VIEW_SECONDS and
                all(abs(q[j]-previous['pose'][j])<=limit for j,limit in ((0,4),(1,9),(2,9),(3,2),(4,3)))):
            return q
        edge=self.transport_cube_edge()
        actual=self.q()
        actual_goal=self.bus.read2(4,42)
        raw_load=self.bus.read2(4,60)&1023
        if not self.transport_grip_in_range(actual,actual_goal):
            detail=self.transport_grip_reading(actual,self.held['tick'],actual_goal,raw_load,raw_load)
            self.emit('hold_changed_measurement',**detail)
            raise Stop('HOLD_CHANGED','영상을 확인하는 동안 집게 상태가 운반 범위를 벗어났습니다.',details=detail)
        if previous is not None and all(abs(actual[j]-previous['pose'][j])<=2 for j in (0,1,2,4)):
            bottom_limit=50. if self.region==self.destination else 9.
            failed={key:dict(previous=previous['edge'][key],actual=edge[key],limit=limit)
                    for key,limit in (('cx',12.),('bottom',bottom_limit))
                    if abs(edge[key]-previous['edge'][key])>limit}
            if failed:
                raise Stop('CARGO_ATTITUDE','팔 자세가 그대로인데 큐브 영상 측정값이 허용 범위보다 크게 바뀌었습니다.',
                           details=dict(phase='transport_grip_variation',pose=actual,failed_checks=failed))
        self.held['transport_grip_view']=dict(edge=edge,pose=actual,time=time.monotonic())
        self.emit('transport_grip_variation_accepted',pose=actual,expected_tick=self.held['tick'],
                  load=raw_load,initial_load=load,edge=edge)
        return actual

    def contact_hold(self,before):
        try:
            return self.check_hold()
        except ContactFluctuation:
            return self.recheck_contact(before)

    def recheck_contact(self,before):
        # Called with the arm stationary. A failed arm() freezes its joints
        # before the exception reaches proof_lift().
        recheck=self.held.get('contact_rechecks',0)+1
        self.held['contact_rechecks']=recheck
        anchor=self.guard(force=True)
        expected=self.held['tick']
        closed=self.held.get('close_pose')
        samples=[]
        visual_samples=[]
        visual_allowed=(closed is not None and self.held.get('close_confirmed')
                        and self.held.get('source')=='warehouse' and not self.held.get('lift_proven')
                        and not self.held.get('visual_contact_lift_attempted'))
        for attempt in range(1,6):
            self.cancel.wait(.06)
            f,frame=self.fresh()
            q=self.guard(force=True)
            goal=self.bus.read2(4,42)
            load=self.bus.read2(4,60)&1023
            boxes=[b for b in vis.red_boxes(frame) if abs(b['cx']-before['cx'])<=24
                   and before['bottom']-47<=b['bottom']<=before['bottom']+7
                   and .69<=b['width']/before['width']<=1.32]
            edge=vis.transport_cube_edge(frame,boxes[0]) if len(boxes)==1 else None
            self.emit('contact_recheck_sample',recheck=recheck,attempt=attempt,pose=q,tick=q[3],expected_tick=expected,
                      goal=goal,load=load,edge=edge)
            if (goal!=392 or not 393<=q[3]<=412 or abs(q[3]-expected)>6 or
                    any(abs(q[j]-anchor[j])>limit for j,limit in ((0,1),(1,3),(2,3),(4,1)))):
                visual_samples.clear()
                samples.clear()
                break
            settling=(closed is not None and not self.held.get('settled_width') and
                      397<=q[3]<=405 and 4<=expected-q[3]<=5 and
                      max(abs(q[j]-closed[j]) for j in (0,4))<=1 and
                      max(abs(q[j]-closed[j]) for j in (1,2))<=2 and
                      edge is not None and abs(edge['cx']-before['cx'])<=8. and
                      abs(edge['bottom']-before['bottom'])<=7.)
            visual_ok=(visual_allowed and not settling and edge is not None and abs(q[3]-expected)<=3
                       and max(abs(q[j]-closed[j]) for j in (0,4))<=1
                       and max(abs(q[j]-closed[j]) for j in (1,2))<=2
                       and abs(edge['cx']-before['cx'])<=8. and abs(edge['bottom']-before['bottom'])<=7.)
            visual_samples=(visual_samples+[dict(edge,load=load,tick=q[3])])[-3:] if visual_ok else []
            if edge is None or (abs(q[3]-expected)>3 and not settling):
                samples.clear()
                continue
            samples=(samples+[dict(edge,load=load,tick=q[3],settling=settling)])[-3:]
            if len(samples)==3 and not any(s['settling'] for s in samples) and all(
                    np.ptp([s[k] for s in samples])<=tol
                                       for k,tol in (('cx',3.),('bottom',3.),('tilt',4.))):
                self.emit('contact_recheck_verified',recheck=recheck,pose=q,load=load,
                          image=self.capture('contact-recheck-{}'.format(recheck),f))
                if (closed is not None and max(abs(q[j]-closed[j]) for j in (0,4))<=1 and
                        max(abs(q[j]-closed[j]) for j in (1,2))<=2 and
                        np.ptp([s['tick'] for s in samples])<=1 and
                        all(abs(s['cx']-before['cx'])<=8. and abs(s['bottom']-before['bottom'])<=7. for s in samples)):
                    # A validated stationary contact remains valid for the
                    # short proof corridor if the output later dips to 105.
                    self.held['low_load_contact_pose']=q
                    self.held['low_load_contact_time']=time.monotonic()
                    self.emit('warehouse_contact_proof_window_ready',pose=q,load=load)
                return q
        if len(samples)==3 and all(np.ptp([s[k] for s in samples])<=tol
                for k,tol in (('cx',3.),('bottom',3.),('tilt',4.),('tick',2.))):
            if any(s['settling'] for s in samples):
                if not all(s['settling'] for s in samples) or np.ptp([s['tick'] for s in samples])>1:
                    raise Stop('HOLD_CHANGED','집게 폭이 하나의 안정된 접촉값에 정착하지 않았습니다.')
                self.held['tick']=int(np.median([s['tick'] for s in samples]))
                self.held['settled_width']=True
                self.emit('warehouse_contact_width_settled',previous_tick=expected,tick=self.held['tick'],pose=q)
            self.emit('contact_low_load_proof_ready',pose=q,loads=[s['load'] for s in samples],
                      jaw_ticks=[s['tick'] for s in samples],image=self.capture('contact-low-load',f))
            self.held['low_load_contact_pose']=q
            self.held['low_load_contact_time']=time.monotonic()
            return q
        if (len(visual_samples)==3 and attempt==5
                and all(np.ptp([s[k] for s in visual_samples])<=tol for k,tol in
                        (('cx',3.),('bottom',3.),('tilt',2.5),('tick',1.)))):
            self.held['low_load_contact_pose']=q
            self.held['low_load_contact_time']=time.monotonic()
            self.held['visual_contact_lift_ready']=True
            self.emit('contact_visual_proof_ready',pose=q,loads=[s['load'] for s in visual_samples],
                      jaw_ticks=[s['tick'] for s in visual_samples],image=self.capture('visual-contact-proof',f))
            return q
        raise Stop('HOLD_CHANGED','재측정에서 집게 폭과 같은 큐브의 안정된 자세를 함께 확인하지 못했습니다.')

    def prepared_low_load_contact(self):
        # The far route already rechecks at contact to build its floor
        # reference. Do not discard that evidence while the pose is unchanged.
        anchor=self.held.pop('low_load_contact_pose',None)
        if anchor is None or time.monotonic()-self.held.pop('low_load_contact_time',-float('inf'))>.65:
            self.held.pop('visual_contact_lift_ready',None)
            return None
        q=self.guard(force=True)
        load=self.bus.read2(4,60)&1023
        if (max(abs(q[j]-anchor[j]) for j in (0,4))<=1 and max(abs(q[j]-anchor[j]) for j in (1,2))<=2 and
                abs(q[3]-anchor[3])<=1 and abs(q[3]-self.held['tick'])<=3 and 393<=q[3]<=412 and
                self.bus.read2(4,42)==392):
            self.held['low_load_contact_pose']=q
            self.emit('contact_low_load_proof_reused',pose=q,load=load)
            return q
        self.held.pop('visual_contact_lift_ready',None)
        return None

    def attach_held_proof(self,q,checkpoint):
        """Admit only the immediately preceding, still-closed warehouse grasp."""
        prior=checkpoint['pose']
        closed=checkpoint['closed']
        if checkpoint.get('open_seat'):
            if (checkpoint['generation']!=self.gen or self.destination!=Slot(1,1)
                    or max(abs(q[i]-prior[i]) for i in (0,1,2,4))>3
                    or not release_in_range(q[3])
                    or q[3]-closed[3]<=WAREHOUSE_LIFT_GRIP_WIDTH_TICKS):
                raise Stop('RESUME_POSE','큐브를 놓은 위치에 열린 빈 집게가 있는지 확인하지 못했습니다.')
            anchor=cv2.imread(str(checkpoint['seating_board']))
            ref=self.wall.read(anchor) if anchor is not None else None
            if ref is None or abs(ref['cx'])>BOARD_LATERAL_LIMIT_PX or abs(ref['bottom'])>board_vertical_limit_px(self.destination):
                raise Stop('BOARD_POSE','하강 전에 저장한 적재판 기준을 확인하지 못했습니다.')
            self.region=self.destination
            self.loading_board_lock=(anchor,ref,q)
            self.resume_open_seat=checkpoint['open_seat']
            self.resume_closed_tick=closed[3]
            self.emit('open_seat_resumed',previous_job=checkpoint['job_id'],pose=q)
            return
        if checkpoint.get('loading_board'):
            hover=checkpoint.get('paused_hover')
            seating=checkpoint.get('paused_seating')
            seated=checkpoint.get('paused_seated',False)
            low_floor=checkpoint.get('auto_low_floor',False)
            if low_floor:
                x,z=tip(self.model,q[1:3])
                sx,sz=tip(self.model,self.target['release'][1:3])
                pose_ok=(max(abs(a-b) for a,b in zip(q[1:3],seating))<=3
                         and sx-5.5<=x<=sx+2.4 and sz-1.<=z<=self.seat_height_max(sz) and 613<=q[4]<=633)
            elif seated:
                x,z=tip(self.model,q[1:3])
                _,sz=tip(self.model,self.target['release'][1:3])
                pose_ok=(max(abs(a-b) for a,b in zip(q[1:3],seating))<=4
                         and 139.<=x<=149. and 26.<=z<=self.seat_height_max(sz) and 613<=q[4]<=633)
            elif checkpoint.get('auto_intermediate'):
                x,z=tip(self.model,q[1:3])
                pose_ok=(max(abs(a-b) for a,b in zip(q[1:3],seating))<=3
                         and 137.<=x<=150. and 32.<=z<=46. and 613<=q[4]<=633)
            elif checkpoint.get('seating_board'):
                x,z=tip(self.model,q[1:3])
                pose_ok=(max(abs(a-b) for a,b in zip(q[1:3],seating))<=4
                         and 137.<=x<=150. and 38.<=z<=49. and 613<=q[4]<=633)
            elif seating:
                x,z=tip(self.model,q[1:3])
                pose_ok=(max(abs(a-b) for a,b in zip(q[1:3],seating))<=4
                         and 137.<=x<=150. and 57.<=z<=82. and 613<=q[4]<=633)
            elif hover:
                x,z=tip(self.model,q[1:3])
                pose_ok=(max(abs(a-b) for a,b in zip(q[1:3],hover))<=(3 if checkpoint.get('auto_hover') else 5)
                         and 133.<=x<=152. and 82.<=z<=92. and 606<=q[4]<=634)
            else:
                pose_ok=(at_travel_height(*q[1:3]) and (abs(q[4]-self.target['release'][3])<=10 or
                         checkpoint.get('paused_descent') and abs(q[4]-self.p['marker_tilt'])<=6))
            if (checkpoint['generation']!=self.gen or self.destination!=Slot(1,1)
                    or not pose_ok or abs(q[0]-self.target['release'][0])>6 or abs(q[3]-closed[3])>2
                    or self.bus.read2(4,42)!=392):
                raise Stop('RESUME_POSE','적재장 앞의 운반 자세와 같은 집게 접촉을 확인하지 못했습니다.')
            self.region=self.destination
            self.held=dict(tick=q[3],source='warehouse',lift_proven=True)
            if checkpoint.get('auto_hover'):
                lo,hi=checkpoint['tilt_window']
                if not lo<=q[4]<=hi:
                    raise Stop('RESUME_POSE','적재 대기 위치에서 카메라 각도가 바뀌었습니다.')
                self.ensure_visible(high=False)
            if checkpoint.get('seating_board'):
                frame=cv2.imread(str(checkpoint['seating_board']))
                refshift=self.wall.read(frame) if frame is not None else None
                if (refshift is None or abs(refshift['cx'])>BOARD_LATERAL_LIMIT_PX or abs(refshift['bottom'])>board_vertical_limit_px(self.destination)
                        or max(abs(q[i]-closed[i]) for i in (0,4))>1):
                    raise Stop('BOARD_POSE','하강 전 적재판 기준을 재확인하지 못했습니다.')
                self.loading_board_lock=(frame,refshift,q)
            if seated or checkpoint.get('auto_intermediate'):
                self.check_hold()
                self.ensure_visible(high=False)
            if checkpoint.get('paused_descent') and abs(q[4]-self.p['marker_tilt'])<=6:
                self.ensure_visible(high=True)
                try:
                    self.axis(5,closed[4],True)
                except RuntimeError as error:
                    if str(error)!='Camera 5 stalled':
                        raise
                    self.freeze((5,))
                    actual=self.check_hold()
                    if abs(actual[4]-self.target['release'][3])>10:
                        raise
            f,_,shift=self.stable_board_view(self.read_loading_board,(3.,3.),timeout=3.,required_frames=BOARD_ALIGNMENT_FRAMES)
            if (abs(shift['cx'])>descent_board_lateral_limit_px(self.destination) or
                    low_floor and abs(shift['bottom'])>board_vertical_limit_px(self.destination)):
                raise Stop('BOARD_ALIGNMENT','1번 적재장 앞의 기준을 다시 확인하지 못했습니다.')
            q=self.guard(force=True) if low_floor else self.check_hold()
            self.emit('loading_board_resumed',previous_job=checkpoint['job_id'],pose=q,
                      image=self.capture('resume-board',f),wall_shift_px=[shift['cx'],shift['bottom']])
            self.resume_loading_board=True
            self.resume_loading_hover=bool(hover or seating)
            self.resume_loading_seating=bool(checkpoint.get('seating_board'))
            self.resume_loading_seated=seated or low_floor
            self.resume_loading_low_floor=low_floor
            return
        x,z=tip(self.model,q[1:3])
        cx,cz=tip(self.model,closed[1:3])
        transport_only=checkpoint.get('transport_only',False)
        if (self.gen!=checkpoint['generation'] or not (929<=q[0]<=984 and 611<=q[4]<=646)
                or not (128. if transport_only else 131.5)<=x<=177. or not 29.<=z<=(64. if transport_only else 49.)
                or not -1.5<=z-cz<=(22. if transport_only else 14. if checkpoint.get('verify_only') else 7.)
                or abs(x-cx)>5. or not 393<=q[3]<=412 or abs(q[3]-closed[3])>2
                or any(abs(q[j]-prior[j])>bound for j,bound in ((0,1),(1,4),(2,4),(4,2)))
                or self.bus.read2(4,42)!=392):
            raise Stop('RESUME_POSE','지난 집기의 닫힌 집게와 현재 팔 상태가 일치하지 않습니다.')

        frame=cv2.imread(str(checkpoint['photo']))
        if frame is None or frame.shape!=(360,640,3):
            raise Stop('RESUME_LOG','직전 접촉 전 영상이 없습니다.')
        old=[box for box in self.warehouse_tracking_boxes(self._transfer_tracking_view(frame))
             if not box['clipped'] and abs(box['cx']-331.)<=52 and 245<=box['bottom']<=352]
        if len(old)!=1:
            raise Stop('RESUME_LOG','직전 접촉 영상에서 큐브 하나를 확인하지 못했습니다.')
        if transport_only:
            ref=vis.transport_cube_edge(self._transfer_tracking_view(frame),old[0])
            def held_image(pic):
                p=self.guard()
                if (max(abs(a-b) for a,b in zip(p,q))>2 or self.bus.read2(4,42)!=392):
                    return None
                boxes=[b for b in self.warehouse_tracking_boxes(pic) if not b['clipped']
                       and abs(b['cx']-old[0]['cx'])<=20. and abs(b['bottom']-old[0]['bottom'])<=24.
                       and .82<=b['width']/old[0]['width']<=1.22]
                if len(boxes)!=1 or ref is None:
                    return None
                edge=vis.transport_cube_edge(pic,boxes[0])
                if edge is None:
                    return None
                return edge
            _,_,edge=self.stable(held_image,(3.,3.),timeout=3.3)
            self.held=dict(tick=q[3],source='warehouse',contact=[cx,cz],close_pose=q,
                           near_pick=True,far_pick=False,lift_proven=True,
                           transport_grip_view=dict(edge=edge,pose=q),proof_shoulder_room=True)
            self.emit('verified_cargo_resumed',previous_job=checkpoint['job_id'],pose=q,
                      load=self.bus.read2(4,60)&1023)
            return
        if checkpoint.get('verify_only'):
            prior_edge=self.near_floor_edge(self._transfer_tracking_view(frame),old[0],closed[4])
            if (prior_edge is None or prior_edge[4]>2.8 or abs(prior_edge[3])>6.
                    or max(abs(q[j]-closed[j]) for j in (0,4))>1 or not 5.5<=z-cz<=14.):
                raise Stop('RESUME_POSE','이전 상승과 비교할 바닥 기준이나 팔 높이가 올바르지 않습니다.')
            self.held=dict(tick=q[3],source='warehouse',contact=[cx,cz],close_pose=tuple(closed),
                           near_pick=cx<=152.,far_pick=False)
            self.held_proof_baseline=(old[0],dict(edge=prior_edge,pan=closed[0],tilt=closed[4]))
            self.held_proof_verify_only=True
            self.emit('held_proof_verify_resumed',previous_job=checkpoint['job_id'],pose=q,
                      rise_mm=round(z-cz,2),load=self.bus.read2(4,60)&1023)
            return

        predicted=projected_tilt_box(old[0],self.cfg['camera'],closed[4],q[4])
        def still(pic):
            actual=self.guard()
            if (max(abs(a-b) for a,b in zip(actual,q))>2 or abs(actual[3]-closed[3])>2
                    or self.bus.read2(4,42)!=392):
                return None
            boxes=[b for b in self.warehouse_tracking_boxes(pic) if not b['clipped']
                   and not any(b.get(k) for k in ('partitioned','unresolved','occluded'))
                   and abs(b['cx']-predicted['cx'])<=15.
                   and abs(b['bottom']-predicted['bottom'])<=16.
                   and .83<=b['width']/predicted['width']<=1.25]
            if len(boxes)!=1:
                return None
            box=boxes[0]
            edge=self.near_floor_edge(pic,box,actual[4])
            attitude=vis.transport_cube_edge(pic,box)
            if edge is None or edge[4]>2.8 or abs(edge[3])>6. or attitude is None:
                return None
            return dict(box,cube=box,edge=edge,stability_coordinates=[box['cx'],box['bottom'],edge[3]])
        f,_,seen=self.stable(still,(2.5,2.5,1.5),timeout=3.5)
        actual=self.guard(force=True)
        a_x,a_z=tip(self.model,actual[1:3])
        self.held=dict(tick=actual[3],source='warehouse',contact=[a_x,a_z],close_pose=actual,
                       grasp_anchor_radial=cx,near_pick=a_x<=152.,far_pick=False,
                       checked_proof_recovery=True,proof_shoulder_room=True)
        self.held_proof_baseline=(seen['cube'],dict(edge=seen['edge'],pan=actual[0],tilt=actual[4]))
        self.emit('held_proof_resumed',previous_job=checkpoint['job_id'],pose=actual,
                  image=self.capture('resumed-proof-floor',f),load=self.bus.read2(4,60)&1023)

    def finish_held_proof(self):
        if self.held.get('lift_proven'):
            self.check_hold()
            return self.held
        before,baseline=self.held_proof_baseline
        start=self.check_hold()
        if not getattr(self,'held_proof_verify_only',False):
            try:
                self.recover_proof_move(self.held['contact'],self.held['contact'][1]+9.)
            except Stop as error:
                measured=self.check_hold()
                x,z=tip(self.model,measured[1:3])
                cx,cz=self.held['contact']
                if error.code!='ARM_STALLED' or not (5.5<=z-cz<=14. and abs(x-cx)<=6.):
                    raise
                self.emit('proof_verify_after_goal_shortfall',pose=measured,rise_mm=round(z-cz,2))
        return self.verify_proof_lift('warehouse',before,baseline['edge'],baseline['tilt'],
                                     fixed_view=(start[0],start[4]),require_metric=True)

    def recover_proof_move(self,contact,dest_z):
        def enough_for_view(pose):
            x,z=tip(self.model,pose[1:3])
            return abs(x-contact[0])<=12. and (dest_z-z<=1.8 or
                    (dest_z-z<=3.5 and z-contact[1]>=7.))
        for attempt in range(3):
            q=self.check_hold()
            x,z=tip(self.model,q[1:3])
            rise=dest_z-z
            if rise<=1.8 or (rise<=3.5 and z-contact[1]>=7.):
                return
            if rise>13.8 or abs(x-contact[0])>12.:
                raise Stop('LIFT_UNCERTAIN','짧은 확인 상승 범위를 벗어났습니다.')
            # After an under-travel, lift from the measured radius. Asking
            # for both lost extension and height again loads the shoulder.
            # The near wrist can recoil across 133 mm as it settles.
            # Keep the next target at the measured distance (rather than
            # retracting again), and still enforce the real corridor.
            if x<=138. and abs(x-contact[0])<=4.:
                self.held['checked_proof_recovery']=True
                dest_x=max(133.4,x)
            else:
                dest_x=max(x-2.2,contact[0]-4.8) if attempt==0 else x
            goal=solve(self.model,dest_x,dest_z,q[1:3])
            self.emit('proof_recovery_started',pose=q,target=goal,attempt=attempt+1)
            try:
                self.arm(goal,(max(123.,min(x,dest_x)-9.),min(190.,max(x,dest_x)+13.)),
                         (max(27.2,z-3.2),min(57.,dest_z+9.)),gripped=True,proof_raise=True,
                         finish_at_feedback=enough_for_view)
                return
            except Stop as error:
                if error.code!='ARM_STALLED':
                    raise
                actual_x,actual_z=tip(self.model,self.check_hold()[1:3])
                if abs(actual_x-contact[0])>12.:
                    raise
                # Hand off to the independent three-frame cube lift check
                # when the measured short rise is already large enough.
                if dest_z-actual_z<=1.8 or (dest_z-actual_z<=3.5 and actual_z-contact[1]>=7.):
                    return
                if actual_z-z<1.:
                    raise
                if attempt==2:
                    raise

    def proof_lift(self,plan,up,before,baseline,radial,vertical):
        warehouse=plan['source']=='warehouse'
        contact_pose=(self.prepared_low_load_contact() or self.contact_hold(before)) if warehouse else None
        while True:
            if warehouse and 'low_load_contact_pose' in self.held:
                if self.held.pop('visual_contact_lift_ready',False):
                    anchor=self.held.pop('low_load_contact_pose')
                    return self.visual_contact_proof_lift(plan,before,baseline,anchor)
                return self.low_load_proof_lift(plan,up,before,baseline,radial,vertical,contact_pose)
            try:
                return self.move_for_proof(plan,up,before,baseline,radial,vertical,contact_pose if plan.get('far') else None)
            except ContactFluctuation:
                q=self.recheck_contact(before)
                if 'low_load_contact_pose' in self.held:
                    continue
                x,z=tip(self.model,q[1:3])
                gx,gz=tip(self.model,up)
                if z-self.held['contact'][1]>=7. and abs(x-gx)<=4. and abs(z-gz)<=4.:
                    # The caller still requires independent visual lift proof.
                    return
                if gz<=z or abs(x-gx)>12.:
                    raise Stop('LIFT_UNCERTAIN','현재 위치에서 짧은 상승을 이어갈 수 없습니다.')
                self.emit('proof_resume_after_contact',recheck=self.held['contact_rechecks'],pose=q,target=up)

    def firm_warehouse_proof_goal(self,plan,q):
        """Lift the gripped near cube in one continuous, checked rise."""
        x,z=tip(self.model,q[1:3])
        cx,cz=self.held['contact']
        if (plan.get('source')!='warehouse' or plan.get('far') or self.held.get('far_pick')
                or not self.held.get('close_confirmed') or not 929<=q[0]<=984 or not 611<=q[4]<=646
                or not 133.<=x<=174. or not FIRM_PROOF_START_MM[0]<=z<=FIRM_PROOF_START_MM[1]
                or abs(x-cx)>3. or abs(z-cz)>2.):
            return None
        radial=(max(123.,cx-6.),min(190.,cx+6.))
        for rise in (13.5,13.,12.5):
            try:
                goal=solve(self.model,x,z+rise,q[1:3])
            except ValueError:
                continue
            gx,gz=tip(self.model,goal)
            vertical=(max(FIRM_PROOF_START_MM[0],min(z,cz)-1.5),min(FIRM_PROOF_CEILING_MM,gz+4.,cz+18.))
            if (min(q[1]-goal[0],q[2]-goal[1])>0 and FIRM_PROOF_RISE_MM[0]<=gz-z<=FIRM_PROOF_RISE_MM[1] and abs(gx-x)<=2.
                    and all(radial[0]<=px<=radial[1] and vertical[0]<=pz<=vertical[1]
                            for px,pz in (tip(self.model,t) for t in arm_tick_path(q[1:3],goal)))):
                return goal,radial,vertical
        return None

    def checked_proof_shoulder_room(self,q,before,baseline):
        if not isinstance(baseline,dict) or baseline.get('edge') is None:
            return False
        _,view=self.fresh()
        near=[b for b in vis.red_boxes(view) if abs(b['cx']-before['cx'])<=max(85.,1.4*before['width'])
              and abs(b['bottom']-before['bottom'])<=65]
        readback=self.guard(force=True)
        return (len(near)==1 and not near[0]['clipped'] and not near[0].get('occluded')
                and abs(near[0]['cx']-before['cx'])<=14 and abs(near[0]['bottom']-before['bottom'])<=12
                and max(abs(a-b) for a,b in zip(q,readback))<=2)

    def run_firm_warehouse_proof(self,q,goal,radial,vertical,before,baseline):
        self.held['proof_shoulder_room']=self.checked_proof_shoulder_room(q,before,baseline)
        self.held['firm_proof_target']=True
        self.emit('warehouse_firm_proof_started',pose=q,target=goal,
                  planned_rise_mm=round(tip(self.model,goal)[1]-tip(self.model,q[1:3])[1],2),
                  clear_shoulder_lead=self.held['proof_shoulder_room'])
        self.arm(goal,radial,vertical,gripped=True,proof_raise=True,firm_proof=True)

    def visual_contact_proof_lift(self,plan,before,baseline,anchor):
        """One short lift after confirmed closure and a stationary image match."""
        start=self.guard(force=True)
        x,z=tip(self.model,start[1:3])
        if (self.region!='warehouse' or not self.held.get('close_confirmed')
                or not 929<=start[0]<=984 or not 611<=start[4]<=646
                or not 133.<=x<=177. or not 29.<=z<=47.
                or max(abs(start[j]-anchor[j]) for j in (0,3,4))>1
                or max(abs(start[j]-anchor[j]) for j in (1,2))>2):
            raise Stop('LIFT_UNCERTAIN','집게와 큐브의 정지 상태가 확인 상승 전에 바뀌었습니다.')
        target_z=z+9.5
        try:
            goal=solve(self.model,x,target_z,start[1:3])
        except ValueError as error:
            raise Stop('ARM_PATH','현재 자세에서 짧게 들어 올릴 경로를 계산하지 못했습니다.') from error
        self.held['contact']=(x,z)
        firm=self.firm_warehouse_proof_goal(plan,start)
        if firm is not None:
            goal,_,height_band=firm
            cap=height_band[1]
        else:
            cap=min(57.,target_z+3.5)
        self.held['visual_contact_lift_attempted']=True
        self._visual_contact_lift=dict(pose=start,contact=(x,z),maximum_z=cap,
                                       until=time.monotonic()+8.)
        self._low_load_proof_active=True
        try:
            self.check_hold()
            self.emit('warehouse_visual_contact_short_lift',pose=start,target=goal)
            if firm is not None:
                self.run_firm_warehouse_proof(start,*firm,before,baseline)
            else:
                self.arm(goal,(max(123.,x-6.),min(190.,x+6.)),
                         (max(27.2,z-1.5),cap),gripped=True,proof_raise=True)
        except Stop as error:
            if error.code!='ARM_STALLED':
                raise
        finally:
            self._visual_contact_lift=None
            self._low_load_proof_active=False
        return self.verify_low_load_at_rest(before,baseline,plan['target']['box'].get('near_tilt'),
                                            start,still_only=True,balanced=True)

    def low_load_proof_lift(self,plan,up,before,baseline,radial,vertical,contact_pose):
        stationary=self.guard(force=True)
        x,z=tip(self.model,stationary[1:3])
        contact_x,contact_z=self.held['contact']
        gx,gz=tip(self.model,up)
        still_only=False
        if (not -2.<=z-contact_z<=18. or abs(x-contact_x)>6. or
                abs(gx-contact_x)>6. or not 7.<=gz-contact_z<=18. or
                any(abs(stationary[j]-contact_pose[j])>1 for j in (0,4))):
            raise Stop('LIFT_UNCERTAIN','영상으로 검증할 짧은 상승 범위를 벗어났습니다.')
        if z-contact_z<7.:
            firm=self.firm_warehouse_proof_goal(plan,stationary)
            if firm is None and 133.<=x<=174.:
                self.held['proof_shoulder_room']=self.checked_proof_shoulder_room(stationary,before,baseline)
            self.emit('proof_move_with_stable_low_load',pose=stationary,goal=up)
            stalled=False
            self._low_load_proof_active=True
            try:
                if firm is not None:
                    self.run_firm_warehouse_proof(stationary,*firm,before,baseline)
                else:
                    super().proof_lift(plan,up,before,baseline,radial,vertical)
            except ProofGripDip:
                still_only=True
            except Stop as error:
                if error.code!='ARM_STALLED':
                    raise
                stalled=True
            finally:
                self._low_load_proof_active=False
            if stalled:
                self.resume_verified_short_rise(before,baseline,contact_pose,min(gz,contact_z+9.5))
        return self.verify_low_load_at_rest(before,baseline,plan['target']['box'].get('near_tilt'),
                                            contact_pose,still_only=still_only)

    def resume_verified_short_rise(self,before,baseline,contact_pose,target_z):
        """Try once from a stalled but intact grip, without demanding lost reach."""
        q=self.guard(force=True)
        x,z=tip(self.model,q[1:3])
        cx,cz=self.held['contact']
        if (not isinstance(baseline,dict) or baseline.get('edge') is None or
                not (133.<=x<=177. and 29.<=z<=46. and 1.<=z-cz<7. and
                     abs(cx-x)<=4. and 2.<=target_z-z<=10.) or
                abs(q[0]-baseline['pan'])>1 or abs(q[4]-baseline['tilt'])>1 or
                max(abs(q[j]-contact_pose[j]) for j in (0,4))>1):
            return
        rises=[]
        for _ in range(3):
            _,frame=self.fresh()
            p=self.guard(force=True)
            if (max(abs(a-b) for a,b in zip(p,q))>2 or abs(p[3]-self.held['tick'])>2 or
                    self.bus.read2(4,42)!=392):
                return
            candidates=[v for v in vis.red_boxes(frame) if abs(v['cx']-before['cx'])<=14
                        and .85<=v['width']/before['width']<=1.18
                        and abs(v['bottom']-before['bottom'])<=14]
            if len(candidates)!=1:
                return
            box=candidates[0]
            edge=self.near_floor_edge(frame,box,q[4])
            silhouette=vis.transport_cube_edge(frame,box)
            if (edge is None or max(edge[4],baseline['edge'][4])>3. or
                    silhouette is None):
                return
            rise=edge[3]-baseline['edge'][3]
            if not .65<=rise<=7.5 or abs(rise-(z-cz))>2.5:
                return
            rises.append(rise)
        if np.ptp(rises)>1.65:
            return
        dest=min(x,max(x-1.8,cx-3.6))
        try:
            goal=solve(self.model,dest,target_z,q[1:3])
        except ValueError:
            return
        self.emit('warehouse_short_rise_resumed',pose=q,target=goal,rise_before_mm=round(float(np.median(rises)),2))
        try:
            self.arm(goal,(max(123.,cx-6.),min(190.,cx+6.)),
                     (max(27.2,z-1.25),min(57.,target_z+5.)),gripped=True,proof_raise=True)
        except Stop as error:
            if error.code!='ARM_STALLED':
                raise

    def verify_low_load_at_rest(self,before,baseline,tilt,contact_pose,*,still_only,balanced=False):
        stationary=self.guard(force=True)
        x,z=tip(self.model,stationary[1:3])
        contact_x,contact_z=self.held['contact']
        # Braking can take up backlash after the last moving sample. The
        # strictly stationary check must instead match the visible rise.
        minimum_rise=6. if still_only else 7.
        rise=z-contact_z
        radial_delta=x-contact_x
        failures=[]
        if rise<minimum_rise:
            failures.append(dict(check='rise_too_low',actual=round(rise,2),unit='mm',
                                 expected=dict(min=minimum_rise),
                                 description=f'확인 상승량 {rise:.2f}mm (최소 {minimum_rise:.1f}mm)'))
        if rise>18.:
            failures.append(dict(check='rise_too_high',actual=round(rise,2),unit='mm',
                                 expected=dict(max=18.),
                                 description=f'확인 상승량 {rise:.2f}mm (상한 18mm 초과)'))
        if abs(radial_delta)>6.:
            failures.append(dict(check='radial_drift',actual=round(radial_delta,2),unit='mm',
                                 expected=dict(min=-6.,max=6.),
                                 description=f'집게 앞뒤 변위 {radial_delta:+.2f}mm (허용 ±6mm)'))
        if failures:
            details=dict(phase='verify_lift',pose=stationary,rise_mm=round(rise,2),
                         radial_delta_mm=round(radial_delta,2),failed_checks=failures)
            for check in failures:
                self.emit('proof_'+check['check'],pose=stationary,**check)
            message='확인 상승 중단 · '+' · '.join(v['description'] for v in failures)
            raise Stop('LIFT_UNCERTAIN',message,details=details)
        def locked_hold():
            q=self.guard(force=True)
            pose_delta=max(abs(a-b) for j,(a,b) in enumerate(zip(stationary,q)) if j!=3)
            tick_delta=abs(q[3]-self.held['tick'])
            jaw_pose_delta=abs(q[3]-stationary[3])
            goal=self.bus.read2(4,42)
            load=self.bus.read2(4,60)&1023
            if (pose_delta>2 or jaw_pose_delta>2 or tick_delta>3 or
                    goal!=392):
                self.emit('proof_stationary_hold_unstable',pose=q,stationary=stationary,
                          arm_delta_ticks=pose_delta,jaw_delta_ticks=tick_delta,jaw_settle_delta_ticks=jaw_pose_delta,
                          jaw_goal=goal,load=load)
                raise Stop('HOLD_CHANGED','짧은 상승 뒤 집게 폭, 목표 눈금 또는 팔 자세가 안정적이지 않습니다.')
            return q
        self.emit('proof_stationary_grip_check',pose=stationary,metric_required=still_only)
        try:
            hold=self.verify_proof_lift('warehouse',before,baseline,tilt,
                                        fixed_view=(contact_pose[0],contact_pose[4]),hold_check=locked_hold,
                                        require_metric=still_only)
        except NoLift as error:
            raise Stop('NO_VISUAL_LIFT','짧게 들어봤지만 영상에서 큐브가 바닥을 떠난 것이 확인되지 않았습니다.') from error
        if balanced:
            try:
                self.verify_warehouse_grip_balance(before,hold_check=locked_hold)
            except Stop:
                hold.pop('lift_proven',None)
                hold.pop('transport_grip_view',None)
                raise
            hold['lift_balance_verified']=True
        hold['low_load_proof_pose']=stationary
        self.emit('warehouse_low_load_lift_confirmed',pose=stationary,load=self.bus.read2(4,60)&1023)
        return hold

    def pick_only_pose(self,hold):
        # Reporting the stationary, visually proven test is not a transport authorization.
        proof=hold.get('low_load_proof_pose')
        if proof is not None:
            q=self.guard(force=True)
            if (max(abs(a-b) for a,b in zip(proof,q))<=2 and abs(q[3]-hold['tick'])<=3 and
                    self.bus.read2(4,42)==392):
                return q
        return self.check_hold()

    def move_for_proof(self,plan,up,before,baseline,radial,vertical,contact_pose):
        try:
            firm=None
            if plan['source']=='warehouse' and not plan.get('far') and self.held.get('close_confirmed'):
                initial=self.guard(force=True)
                firm=self.firm_warehouse_proof_goal(plan,initial)
            if firm is not None:
                return self.run_firm_warehouse_proof(initial,*firm,before,baseline)
            return super().proof_lift(plan,up,before,baseline,radial,vertical)
        except Stop as e:
            if e.code!='ARM_STALLED' or plan['source']!='warehouse':
                raise
            q=self.contact_hold(before)
            x,measured_z=tip(self.model,q[1:3])
            if contact_pose is not None:
                self.guard(force=True)
                contact_x,contact_z=tip(self.model,contact_pose[1:3])
                goal_x,goal_z=tip(self.model,up)
                if (measured_z-contact_z<4. or abs(x-contact_x)>6. or
                        abs(goal_z-measured_z)>6. or abs(goal_x-x)>4. or
                        max(abs(v-g) for v,g in zip(q[1:3],up))>12):
                    raise
                self.emit('warehouse_proof_recheck',pose=q,target=up,
                          remaining_height_mm=round(goal_z-measured_z,2))
                try:
                    return self.verify_proof_lift('warehouse',before,baseline,plan['target']['box'].get('near_tilt'),
                                                  fixed_view=(contact_pose[0],contact_pose[4]))
                except NoLift as check:
                    # The arm did rise with a loaded jaw; opening to retry
                    # requires separate evidence that the cube is on the floor.
                    raise Stop('LIFT_UNCERTAIN','팔은 올라갔지만 영상에서 큐브의 상승을 확인하지 못했습니다.') from check
            if measured_z-self.held['contact'][1]>=4.:
                try:
                    return self.verify_proof_lift('warehouse',before,baseline,plan['target']['box'].get('near_tilt'))
                except Stop as check:
                    if check.code not in ('NO_VISUAL_LIFT','LIFT_UNCERTAIN'):
                        raise
            z=tip(self.model,up)[1]
            self.recover_proof_move(self.held['contact'],min(z+2.8,measured_z+13.,max(48.,z)))

    def zone2_floor_measurement(self,frame,shift):
        camera=self.cfg['camera']
        corners,_=project_floor(camera)
        corners=corners+[shift['cx'],shift['bottom']]
        return cube_pose(camera,corners,frame,self.target['guide_x'],minimum_bottom=228)

    def refine_zone2_floor(self,seat,board):
        goal=self.zone2_floor_measurement(self.target['reference'],dict(cx=0.,bottom=0.))
        if goal is None:
            raise Stop('SEAT_GEOMETRY','2번 1층의 저장된 바닥 기준을 복원하지 못했습니다.')
        x0,z0=tip(self.model,seat)
        for _ in range(7):
            def observe(a):
                shift=board(a)
                return None if shift is None else self.zone2_floor_measurement(a,shift)
            f,_,actual=self.stable(observe,(2.1,2.1),timeout=3.2)
            depth=actual['xy'][1]-goal['xy'][1]
            gap=actual['gap_mm']-goal['gap_mm']
            lateral=actual['xy'][0]-goal['xy'][0]
            self.emit('floor_seat_geometry',front_error_mm=round(depth,2),
                      height_error_mm=round(gap,2),lateral_mm=round(lateral,2),
                      lateral_limit_mm=ZONE2_FLOOR_LATERAL_LIMIT_MM)
            if abs(lateral)>ZONE2_FLOOR_LATERAL_LIMIT_MM or not -3.<=depth<=15. or not -2.8<=gap<=14.:
                raise Stop('SEAT_GEOMETRY','큐브가 2번 1층에 닿을 위치와 높이로 확인되지 않았습니다.')
            if abs(depth)<=3. and gap<=2.7:
                return self.check_hold()[1:3]
            if (getattr(self,'_floor_touchdown',None) or {}).get('confirmed'):
                raise Stop('SEAT_GEOMETRY','2번 바닥 안착 영상과 위치 측정이 달라 추가 하강 없이 멈췄습니다.',
                           details=dict(depth_mm=depth,gap_mm=gap,depth_limit_mm=3.,gap_limit_mm=2.7))
            q=self.check_hold()
            x,z=tip(self.model,q[1:3])
            nx=x+float(np.clip(depth,-2.2,2.8)) if abs(depth)>3. else x
            nz=z-min(2.8,max(0.,gap-1.3)) if gap>2.7 else z
            if not (x0-7.<=nx<=x0+9. and max(25.,z0-9.)<=nz<=z0+3.):
                raise Stop('SEAT_GEOMETRY','저장된 적재 경로에서 바닥이나 벽을 건드리지 않고 더 맞출 수 없습니다.')
            move_pose(self,solve(self.model,nx,nz,q[1:3]),
                      (x0-8.,x0+10.),(max(24.8,z0-10.),z0+9.),True,
                      seat_tolerance=(3.,3.),seat_tick_limit=10)
        raise Stop('SEAT_GEOMETRY','2번 1층이 바닥에 가깝게 닿을 때까지 맞추지 못했습니다.')

    def prepare_warehouse_transport(self,plan):
        if (not getattr(self,'continuous_warehouse_transfer',False) or plan['source']!='warehouse'
                or plan.get('warehouse_ruler_height_used') or plan.get('warehouse_jaw_linkage_used')
                or plan.get('angled_grip')):
            return None
        q=self.guard(force=True)
        self.held['contact']=tip(self.model,q[1:3])
        self.held['warehouse_lift_pending']=True
        self.held['continuous_transfer_route']=True
        self.check_hold()
        self.emit('warehouse_continuous_lift_queued',pose=q,contact=self.held['contact'])
        return self.held

    def confirm_transport_height(self,hold):
        if self._encoder_lift:
            q=self.check_hold()
            if not self.travel_ready(q):
                raise Stop('TRAVEL_HEIGHT','실측 관절값이 운반 높이에 도달하지 않았습니다.',details=dict(pose=q))
            self.record_carry_height(hold,q)
            hold.pop('transport_edge',None)
            hold.pop('transport_grip_view',None)
            if hold.pop('warehouse_lift_pending',False):
                hold['lift_proven']=True
                self.emit('lift_verified',source='warehouse',pose=q,rise_mm=hold.get('carry_rise_mm'),
                          verification='joint_feedback',cargo_visual_checked=False)
            return
        if not hold.get('warehouse_lift_pending'):
            result=super().confirm_transport_height(hold)
            self.record_carry_height(hold,self.q())
            return result
        q=self.check_hold()
        if not self.travel_ready(q):
            raise Stop('TRAVEL_HEIGHT','창고에서 큐브를 집은 뒤 벽을 넘길 높이까지 팔이 올라가지 않았습니다.')
        frame,view=self.fresh()
        box=vis.cargo(view,True)
        edge=vis.transport_cube_edge(view,box) if box is not None else None
        tracked_carry=hold.get('verified_shoulder_lead') or hold.get('continuous_carry_view')
        if tracked_carry:
            edge=self.carry_edge_at(view,q)
        if edge is None and (box is None or tracked_carry):
            frame,edge,q=self.reacquire_warehouse_carry_view(hold)
            if not self.travel_ready(q):
                raise Stop('TRAVEL_HEIGHT','카메라를 다시 맞춘 뒤 실제 운반 높이를 확인하지 못했습니다.')
        self.note_cargo_tilt(edge,'transport_height')
        hold['lift_proven']=True
        hold.pop('warehouse_lift_pending',None)
        if edge is not None:
            hold['transport_grip_view']=dict(edge=edge,pose=q)
        _,z=tip(self.model,q[1:3])
        self.record_carry_height(hold,q)
        self.emit('lift_verified',source='warehouse',pose=q,rise_mm=round(z-hold['contact'][1],2),
                  image=self.capture('pick-{}'.format(self.sequence),frame))

    def record_carry_height(self,hold,q):
        arm=q[1:3]
        if self.travel_ready(q):
            hold['carry_arm']=arm
            contact=hold.get('contact')
            if contact is None and hold.get('close_pose') is not None:
                contact=tip(self.model,hold['close_pose'][1:3])
            if contact is not None:
                hold['carry_rise_mm']=round(tip(self.model,arm)[1]-contact[1],2)

    def warehouse_lift_view_active(self):
        hold=self.held or {}
        return (self.region=='warehouse' and hold.get('source')=='warehouse'
                and hold.get('warehouse_lift_pending') and hold.get('close_confirmed')
                and (hold.get('continuous_carry_view') or hold.get('verified_shoulder_lead')))

    def warehouse_view_min_height(self):
        return WAREHOUSE_LIFT_VIEW_MIN_MM if self.warehouse_lift_view_active() else WAREHOUSE_UPPER_ENTRY_MM

    def reacquire_warehouse_carry_view(self,hold,*,aim=None,at_loading_bay=False):
        """Look at the held cube again with the drive, pan and both joints stationary."""
        origin=self.guard(force=True)
        x,z=tip(self.model,origin[1:3])
        following=aim is not None
        lifting=not at_loading_bay and not self.travel_ready(origin)
        tracking_lift=lifting and self.warehouse_lift_view_active()
        mode='loading_bay' if at_loading_bay else 'follow' if following else 'sweep'
        # Losing the edge during ascent must not switch from the tracking
        # corridor to the final (100 mm) travel-height camera requirement.
        minimum=80. if at_loading_bay else 100.
        if not at_loading_bay and (tracking_lift or following):
            minimum=self.warehouse_view_min_height()
        failures=[]
        resample_range(failures,'height_mm','높이(mm)',z,minimum,132.)
        resample_range(failures,'radial_mm','깊이(mm)',x,105.,185.)
        if at_loading_bay:
            resample_equals(failures,'at_destination','적재 구역 도착',self.region==self.destination,True)
            resample_equals(failures,'lift_proven','상승 확인',bool(hold.get('lift_proven')),True)
            resample_range(failures,'tilt','카메라 기울기',origin[4],544,645)
        else:
            resample_equals(failures,'at_warehouse','창고 방향',self.region=='warehouse',True)
            resample_range(failures,'pan','회전축',origin[0],929,WAREHOUSE_CARRY_PAN_MAX)
            resample_range(failures,'tilt','카메라 기울기',origin[4],540,WAREHOUSE_LIFT_TILT_MAX)
        confirmed=hold.get('close_confirmed') or (at_loading_bay and hold.get('verified_shoulder_lead')
                                                   and 'floor_view_grip' in hold)
        resample_equals(failures,'same_hold','동일 파지 기록',self.held is hold,True)
        resample_equals(failures,'confirmed','집게 닫힘 확인',bool(confirmed),True)
        if failures:
            for item in failures:
                limits=item['expected']
                if isinstance(limits,dict):
                    lower=item['actual']<limits['min']
                    delta=abs(item['actual']-limits['min' if lower else 'max'])
                    item.update(violation='below_lower' if lower else 'above_upper',difference=round(delta,4))
                    item['description']+=' {} {:.4f}'.format('하한 미달' if lower else '상한 초과',delta)
            raise Stop('CUBE_NOT_VISIBLE','카메라 재확인 불가 — '+', '.join(f['description'] for f in failures),
                       details=dict(pose=origin,height_mm=round(z,4),height_limits_mm=(minimum,132.),
                                    mode=mode,failed_checks=failures,observation='reframe_pose'))

        def stationary(q):
            if max(abs(q[j]-origin[j]) for j in range(4))>3:
                raise Stop('ARM_TRACKING','큐브를 다시 보는 동안 팔 또는 집게 위치가 바뀌었습니다.',
                           details=dict(pose=q,origin=origin))
            if at_loading_bay:
                # The bottom edge is the missing measurement. Use live
                # grip encoders while the camera moves, then verify by video.
                goal=self.bus.read2(4,42)
                raw=self.bus.read2(4,60)&1023
                if not self.transport_grip_in_range(q,goal):
                    detail=self.transport_grip_reading(q,hold['tick'],goal,raw,raw)
                    raise Stop('HOLD_CHANGED','큐브 밑변을 다시 보는 동안 집게 상태가 허용 범위를 벗어났습니다.',
                               details=detail)
            else:
                self.check_hold()
            return q

        # A visible edge outside the preferred framing band still proves
        # visibility. Only the warehouse lift may use the wider tilt range.
        min_bottom=108 if following else 43
        max_bottom=(210 if z<113. else 155) if at_loading_bay else WAREHOUSE_CARGO_MAX_BOTTOM_PX
        tilt_hi=573 if at_loading_bay else WAREHOUSE_LIFT_TILT_MAX if lifting else 560
        def observe(frame):
            q=stationary(self.q())
            if not 544<=q[4]<=tilt_hi or abs(q[4]-looking[4])>2:
                return None
            edge=self.carry_edge_at(frame,q)
            if edge is None and tracking_lift:
                edge=self.large_warehouse_cargo_edge(frame,q,guide_only=True)
            if edge is None:
                edge=self.reframed_warehouse_cargo_edge(frame,bottom_limit=max_bottom)
            if (edge is None or not 284<=edge['cx']<=385
                    or following and abs(edge['cx']-aim['cx'])>20.):
                return None
            bottom_limit=LARGE_CARGO_MAX_BOTTOM_PX if at_loading_bay and 'large_cargo_width_px' in edge else max_bottom
            outside=not min_bottom<=edge['bottom']<=bottom_limit
            if outside:
                trial['bottom_check']=dict(actual_px=round(edge['bottom'],2),min_px=min_bottom,max_px=bottom_limit,
                                           violation='above_upper' if edge['bottom']>bottom_limit else 'below_lower')
                # An out-of-window edge may guide a camera correction only.
                # Require two consistent readings before moving the camera.
                if not lifting:
                    return None
            self.note_cargo_tilt(edge,'camera_reacquired')
            return dict(edge,guide_only=outside,
                        stability_coordinates=[edge['cx'],edge['bottom'],edge['tilt'],int(outside)])

        tried=[]
        stationary(origin)
        if at_loading_bay:
            targets=tuple(t for t in (560,552,545) if t<origin[4]-4)
            if hold.get('floor_view_grip') and origin[4]<=573:
                targets=(origin[4],)+targets
        elif following:
            down=aim['tilt']>origin[4]
            lo=max(544,origin[4]+5 if down else origin[4]-36,self.bounds[5][0])
            hi=min(tilt_hi,origin[4]+36 if down else origin[4]-5,self.bounds[5][1])
            if lo<=hi:
                target=int(np.clip(aim['tilt'],lo,hi))
                targets=tuple(dict.fromkeys((target,min(hi,target+6) if down else max(lo,target-6))))
            else:
                # The tilt can settle between the prediction and the brake.
                # Check two fresh frames at rest if no five-tick move fits.
                targets=(origin[4],) if lifting and 544<=origin[4]<=tilt_hi else ()
        elif tracking_lift and z<100.:
            # First retry at rest. If still missing, search above and below
            # this angle, without changing the arm or driving the chassis.
            targets=tuple(dict.fromkeys((origin[4],max(544,origin[4]-18),
                                         min(tilt_hi,self.bounds[5][1],origin[4]+14))))
        else:
            targets=(560,552,545) if z<113. else (552,560,545)
        targets=list(targets)
        while targets and len(tried)<3:
            target=targets.pop(0)
            if not self.bounds[5][0]<=target<=self.bounds[5][1]:
                continue
            self.emit('warehouse_cargo_camera_reframe',pose=stationary(self.guard(force=True)),target_tilt=target,
                      mode=mode,height_mm=round(z,4),height_limits_mm=(minimum,132.))
            try:
                if at_loading_bay:
                    super().axis(5,target,True,hold_check=lambda:stationary(self.q()))
                elif target!=origin[4] or tried or not (tracking_lift or following):
                    self.axis(5,target,True)
            except RuntimeError as error:
                if isinstance(error,Stop) or str(error) not in ('Camera 5 stalled','Camera did not reach loading_station in time'):
                    raise
                self.freeze((5,))
            looking=stationary(self.guard(force=True))
            trial=dict(target=target,actual=looking[4])
            tried.append(trial)
            if not 544<=looking[4]<=tilt_hi or at_loading_bay and target!=origin[4] and looking[4]>=origin[4]-4:
                trial['reason']='camera_outside_reframe_band'
                continue
            stability={}
            try:
                frame,_,edge=self.measured_view('carry.reframe',observe,(3.,3.,2.,0.),timeout=2.1,diagnostics=stability,required_frames=2,
                                         axes=('center_x_px','bottom_y_px','tilt_deg','outside_window'))
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                rejected=stability.pop('_rejected_frame',None)
                trial['vision_stability']=stability
                if rejected and rejected.get('jpeg'):
                    trial['image']=self.capture('cargo-reframe-miss-{}'.format(len(tried)),rejected)
                continue
            q=stationary(self.guard(force=True))
            if not 544<=q[4]<=tilt_hi or abs(q[4]-looking[4])>2:
                trial['reason']='camera_drift_after_sample'
                continue
            edge.pop('stability_coordinates',None)
            if edge.pop('guide_only',False):
                correction=self.warehouse_cargo_camera_target(q,edge,None,min_bottom=min_bottom)
                targets=[correction['tilt']] if correction else []
                trial['reason']='bottom_outside_window'
                self.emit('warehouse_cargo_bottom_outside_window',pose=q,**trial['bottom_check'],
                          next_tilt=targets[0] if targets and len(tried)<3 else None)
                continue
            hold['warehouse_cargo_view_tilt']=q[4]
            hold['transport_edge']=dict(edge,camera_tick=q[4])
            if at_loading_bay:
                hold['transport_grip_view']=dict(pose=q,edge=edge,time=time.monotonic())
            self.emit('warehouse_cargo_camera_reacquired',pose=q,target_tilt=target,edge=edge)
            return frame,edge,q
        raise Stop('CUBE_NOT_VISIBLE','카메라 각도를 다시 맞춰도 집게에 든 큐브를 확인하지 못했습니다.',
                   details=dict(pose=origin,tilts=tried,
                                observation='tracking_miss' if following else 'sweep_miss'))

    def reframed_warehouse_cargo_edge(self,frame,*,bottom_limit=155):
        # At the observed loss the top-clipped red face was 173 px wide.
        # Allow this only in the stationary, clamped, upward-facing reframe.
        box=vis.cargo(frame,True) or (vis.cargo(frame,False) if bottom_limit>155 else None)
        return (vis.transport_cube_edge(frame,box,max_width=188) if box is not None and
                box['y']<=76 and 43<=box['bottom']<=bottom_limit else None)

    def large_warehouse_cargo_edge(self,frame,q,*,guide_only=False,split=None):
        """Recognize a close raised cube without widening floor-cube detection."""
        hold=self.held
        pending=bool(hold and hold.get('warehouse_lift_pending'))
        limit=(TRANSPORT_GRIP_WIDTH_TICKS if hold and hold.get('lift_proven') else
               WAREHOUSE_LIFT_GRIP_WIDTH_TICKS if pending else UNPROVEN_CARGO_VIEW_JAW_WIDTH_TICKS)
        if (hold is None or hold.get('source')!='warehouse' or not hold.get('close_confirmed')
                or not (hold.get('verified_shoulder_lead') or hold.get('continuous_carry_view'))
                or abs(q[3]-hold.get('tick',-1000))>limit
                or pending and not 393<=q[3]<=412
                or not 544<=q[4]<=(WAREHOUSE_LIFT_TILT_MAX if self.region=='warehouse' else 608)):
            return None
        if not self.travel_ready(q):
            x,z=tip(self.model,q[1:3])
            if self.region!='warehouse' or not (105.<=x<=185. and self.warehouse_view_min_height()<=z<=132.):
                return None
        bottom_limit=WAREHOUSE_CARGO_MAX_BOTTOM_PX if self.region=='warehouse' else LARGE_CARGO_MAX_BOTTOM_PX
        boxes=vis.red_boxes(frame)
        reference=hold.get('carry_face_reference') or hold.get('transport_edge')
        face=vis.carried_face_box(frame,boxes,reference)
        if face is not None:
            if split is not None:
                split.update(face)
            edge=vis.transport_cube_edge(frame,face,max_width=LARGE_CARGO_MAX_WIDTH_PX+1)
            if edge is None or not 284<=edge['cx']<=385:
                return None
            if guide_only:
                # A low edge may steer the camera, never authorize an arm move.
                if not bottom_limit<edge['bottom']<=351:
                    return None
            elif face['y']>76 or not 43<=face['bottom']<=bottom_limit:
                return None
            if not guide_only and not hold.get('face_split_logged'):
                self.emit('transport_face_isolated',pose=q,merged_width_px=face['merged_width_px'],
                          face_width_px=face['width'],support_rows=face['support_rows'],edge=edge)
                hold['face_split_logged']=True
            return dict(edge,large_cargo_width_px=face['width'],merged_width_px=face['merged_width_px'],
                        face_support_rows=face['support_rows'],edge_source='gripped_face')
        if guide_only:
            return None
        candidates=[b for b in boxes
                    if 170<=b['width']<=LARGE_CARGO_MAX_WIDTH_PX and 284<=b['cx']<=385
                    and b['y']<=76 and 43<=b['bottom']<=bottom_limit]
        if not candidates:
            # Remember a smaller face only if the standard detector also
            # verifies it. Keep its normal acceptance and turn checks below.
            small=[b for b in boxes if 55<b['width']<170 and 284<=b['cx']<=385
                   and b['y']<=76 and 84<=b['bottom']<=bottom_limit]
            if len(small)==1:
                edge=vis.transport_cube_edge(frame,small[0])
                if edge is not None:
                    hold['carry_face_reference']=dict(cx=edge['cx'],face_width_px=small[0]['width'])
            return None
        if len(candidates)!=1:
            return None
        box=candidates[0]
        edge=vis.transport_cube_edge(frame,box,max_width=LARGE_CARGO_MAX_WIDTH_PX+1)
        if edge is not None:
            hold['carry_face_reference']=dict(cx=edge['cx'],face_width_px=box['width'])
        return dict(edge,large_cargo_width_px=box['width']) if edge is not None else None

    def warehouse_cargo_camera_target(self,q,edge,previous,*,min_bottom=43):
        """Predict a near-term crop from the observed edge and measured rise."""
        cx,bottom=edge['cx'],edge['bottom']
        if not (284<=cx<=385 and 20<=bottom<=351 and 544<=q[4]<=WAREHOUSE_LIFT_TILT_MAX):
            return None
        z=tip(self.model,q[1:3])[1]
        if not self.warehouse_view_min_height()<=z<=132.:
            return None
        upper,lower=WAREHOUSE_FOLLOW_BAND_PX
        down=bottom>lower
        next_bottom=bottom
        if not down and previous is not None:
            before_q,before_edge=previous
            rise=z-tip(self.model,before_q[1:3])[1]
            if (abs(before_q[4]-q[4])<=1 and .65<=rise<=10. and
                    abs(before_edge['cx']-cx)<=20.):
                earlier=before_edge['bottom']
                if before_q[4]!=q[4]:
                    ray=np.array([[before_edge['cx'],earlier]],dtype=float)
                    earlier=vis.projected_tilt_pixels(ray,self.cfg['camera'],before_q[4],q[4])[0,1]
                rate=float(np.clip((earlier-bottom)/rise,0.,6.))
                next_bottom=bottom-rate*5.
        if not down and next_bottom>upper and bottom>=min_bottom:
            return None
        # Increasing the tilt tick looks down and moves the edge up in the image.
        lo=max(544,q[4]+5 if down else q[4]-36,self.bounds[5][0])
        hi=min(WAREHOUSE_LIFT_TILT_MAX,q[4]+36 if down else q[4]-5,self.bounds[5][1])
        if lo>hi:
            return None
        camera=self.cfg['camera']
        ray=np.array([[cx,bottom]],dtype=float)
        desired=175. if down else 148.
        pitch=min(range(lo,hi+1),key=lambda t:abs(vis.projected_tilt_pixels(ray,camera,q[4],t)[0,1]-desired))
        return dict(tilt=pitch,cx=cx,bottom=bottom,predicted_bottom=round(next_bottom,1))

    def carry_goal_reached(self,q):
        # Finish the commanded lift, not the first sample clear of the wall.
        # Use the existing three-tick motor deadband, never as a stop reason.
        return (max(abs(v-g) for v,g in zip(q[1:3],self.p['high']))<3
                and self.travel_ready(q))

    def raise_warehouse_upper_with_cargo_view(self,hold):
        radial,vertical=(105.,185.),(70.,132.)
        follows=misses=shortfalls=stagnant=0
        while True:
            q=self.check_hold()
            if self.travel_ready(q):
                return
            watch=(not self._encoder_lift and follows<3 and hold.get('close_confirmed')
                   and (hold.get('verified_shoulder_lead') or hold.get('continuous_carry_view'))
                   and self.region=='warehouse' and 929<=q[0]<=WAREHOUSE_CARRY_PAN_MAX and 544<=q[4]<=WAREHOUSE_LIFT_TILT_MAX)
            previous=None
            aim=None
            def observe(p,edge):
                nonlocal previous,aim
                if aim is None and edge is not None:
                    aim=self.warehouse_cargo_camera_target(p,edge,previous)
                    previous=p,edge
            try:
                options=(dict(observe_cargo=observe,finish_at_feedback=lambda p:self.carry_goal_reached(p)
                              or (aim is not None and not self.travel_ready(p))) if watch else {})
                self.arm(tuple(self.p['high']),radial,vertical,True,transport_raise=True,**options)
                if self.travel_ready(self.check_hold()):
                    return
                if aim is None:
                    raise Stop('ARM_STALLED','운반 상승이 목표 높이보다 낮은 자세에서 끝났습니다.')
                _,_,q=self.reacquire_warehouse_carry_view(hold,aim=aim)
                follows+=1
                self.emit('warehouse_cargo_camera_follow',pose=q,observed_bottom_px=round(aim['bottom'],1),
                          predicted_bottom_px=aim['predicted_bottom'],target_tilt=aim['tilt'],
                          direction='down' if aim['bottom']>WAREHOUSE_FOLLOW_BAND_PX[1] else 'up')
            except Stop as error:
                details=getattr(error,'details',{})
                if error.code in ('ARM_STALLED','ARM_DEADLINE'):
                    before=q
                    actual=self.check_hold()
                    if self.travel_ready(actual):
                        return
                    def observe_retry(frame):
                        p=self.check_hold()
                        x,z=tip(self.model,p[1:3])
                        if (max(abs(a-b) for a,b in zip(p,actual))>2 or
                                not radial[0]<=x<=radial[1] or not vertical[0]<=z<=vertical[1]):
                            return None
                        edge=self.carry_edge_at(frame,p)
                        if edge is None:
                            return None
                        return dict(edge,pose=p,stability_coordinates=[edge['cx'],edge['bottom'],edge['tilt']])
                    if self._encoder_lift:
                        actual=self.guard(force=True)
                    else:
                        _,_,rechecked=self.measured_view('carry.recheck',observe_retry,(3.,3.,2.),timeout=2.1,required_frames=2)
                        actual=rechecked['pose']
                    _,height=tip(self.model,actual[1:3])
                    _,previous_height=tip(self.model,before[1:3])
                    _,goal_height=tip(self.model,self.p['high'])
                    remaining=goal_height-height
                    shortfalls+=1
                    stagnant=stagnant+1 if height-previous_height<.6 else 0
                    if stagnant>=2 or shortfalls>=6:
                        raise Stop('ARM_STALLED','운반 높이까지 다시 올렸지만 실제 관절의 상승이 이어지지 않았습니다.',
                                   details=dict(phase='warehouse_upper_lift',pose=actual,attempt=shortfalls,
                                                remaining_mm=round(remaining,2),no_progress=stagnant)) from error
                    self.emit('warehouse_upper_lift_replanned',pose=actual,attempt=shortfalls,
                              remaining_mm=round(remaining,2),trigger_code=error.code)
                    continue
                # Do not repeat a full missed search. One bounded search is
                # still available when the smaller predictive adjustment failed.
                if (error.code!='CUBE_NOT_VISIBLE' or misses>=2 or
                        details.get('observation') in ('sweep_miss','reframe_pose')):
                    raise
                if (details.get('observation')=='tracking_miss' and not self.warehouse_lift_view_active() and
                        tip(self.model,self.check_hold()[1:3])[1]<100.):
                    raise
                _,_,q=self.reacquire_warehouse_carry_view(hold)
                misses+=1
                self.emit('warehouse_upper_lift_resumed_after_camera',pose=q,attempt=misses)

    def raise_for_transport(self,hold):
        # Scope encoder-only feedback to the interval between a confirmed
        # warehouse grasp and the handoff to navigation, including retries.
        previous=self._encoder_lift
        self._encoder_lift=bool(self.region=='warehouse' and hold.get('source')=='warehouse'
                                and (hold.get('close_confirmed') or hold.get('lift_proven')))
        try:
            return self.move_to_transport_height(hold)
        finally:
            self._encoder_lift=previous

    def checked_low_transport_view(self,reference=None):
        """Re-read the braked arm. Only visual routines need a camera frame."""
        if self._encoder_lift:
            self.guard(force=True)
            return None,dict(pose=self.check_hold())
        anchor=self.check_hold()
        rejections={}
        def observe(frame):
            q=self.check_hold()
            if not transport_pose_matches(anchor,q,rejections,shoulder_limit_ticks=5,elbow_limit_ticks=5):
                return None
            edge=measured_transport_edge(frame,rejections,reference=reference)
            if edge is None:
                return None
            return dict(edge,pose=q,stability_coordinates=[edge['cx'],edge['bottom'],edge['tilt']])
        try:
            f,_,edge=self.measured_view('carry.low',observe,(3.,3.,2.),timeout=2.6,axes=TRANSPORT_VIEW_AXES)
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            raise self.cargo_vision_stop('low_transport_view',error,rejections) from error
        self.note_cargo_tilt(edge,'low_transport_view',6.)
        return f,edge

    def low_transport_waypoint(self, q):
        """Use the same warehouse lift lane before the saved 67 mm waypoint."""
        x,z=tip(self.model,q[1:3])
        pending=bool(self.held and self.held.get('warehouse_lift_pending'))
        if not (128.<=x<=(177. if pending else 143.) and (29. if pending else 40.)<=z<=60.):
            raise Stop('ARM_PATH','운반 상승을 시작할 낮은 자세를 확인하지 못했습니다.')
        nx=float(np.clip(max(140.,min(169.,x)) if pending else 140.,x-4.8,x+4.8))
        nz=min(60.,max(55.,z+5.),z+11.5)
        goal=solve(self.model,nx,nz,q[1:3])
        radial=(max(123.,x-6.),min(183. if pending else 165.,x+6.))
        vertical=(max(27.2 if pending else 38.5,z-1.5),min(72.,nz+8.))
        return goal,radial,vertical

    def loaded_shoulder_takeup(self,q,goal,radial,vertical):
        """Make room for shoulder lead without lowering more than the same lane allows."""
        x,z=tip(self.model,q[1:3])
        for step in (8,6,4):
            relief=(q[1],q[2]-step)
            lo,hi=self.bounds[3]
            if relief[1]<goal[1] or not lo<=relief[1]<=hi:
                continue
            rx,rz=tip(self.model,relief)
            if not (1.4<=x-rx<=5. and -1.5<=rz-z<=.2 and
                    all(radial[0]<=px<=radial[1] and vertical[0]<=pz<=vertical[1]
                        for px,pz in map(lambda ticks:tip(self.model,ticks),
                                         arm_tick_path(q[1:3],relief)))):
                continue
            self.emit('loaded_transport_takeup',pose=q,target=relief)
            try:
                self.arm(relief,radial,vertical,gripped=True,seat_precision=True)
            except Stop as error:
                if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                    raise
            return

    def finish_low_transport_shortfall(self,q,goal,radial,vertical):
        """Attempt just the remaining rise once, inside the original lane."""
        x,z=tip(self.model,q[1:3])
        tx,tz=tip(self.model,goal)
        if not 2.5<tz-z<=6. or abs(x-tx)>4.:
            return q
        s,e=q[1:3]
        def fits(ticks):
            try:
                px,pz=tip(self.model,ticks)
            except ValueError:
                return False
            return radial[0]<=px<=radial[1] and vertical[0]<=pz<=vertical[1]
        # Prefer keeping the measured reach. If the asynchronous corner
        # would leave the corridor, lean toward the already checked target.
        for nx in (x,(x+tx)*.5,tx):
            try:
                move=solve(self.model,nx,tz,q[1:3])
            except ValueError:
                continue
            if (move[0]>=s or not all(self.bounds.get(j,(0,1023))[0]<=v<=self.bounds.get(j,(0,1023))[1]
                                      for j,v in zip((2,3),move))
                    or not all(fits(p) for p in arm_tick_path((s,e),move))
                    or not all(fits(p) for p in ((move[0],e),(s,move[1])))):
                continue
            break
        else:
            self.emit('warehouse_low_shortfall_no_path',pose=q,target=goal,remaining_mm=round(tz-z,2))
            return q
        def reached(p):
            px,pz=tip(self.model,p[1:3])
            return abs(px-nx)<=2.5 and tz-1.<=pz<=tz+2.5
        self.emit('warehouse_low_shortfall_redrive',pose=q,target=move,remaining_mm=round(tz-z,2),
                  radial=radial,vertical=vertical)
        stalled=False
        try:
            self.arm(move,radial,vertical,gripped=True,transport_raise=True,loaded_entry_redrive=True,
                     finish_at_feedback=reached)
        except Stop as error:
            if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                raise
            stalled=True
        _,edge=self.checked_low_transport_view()
        actual=edge['pose']
        if not fits(actual[1:3]):
            raise Stop('ARM_TRACKING','남은 높이를 보정한 뒤 팔이 기존 상승 범위를 벗어났습니다.',
                       details=dict(pose=actual,target=move,radial=radial,vertical=vertical))
        _,height=tip(self.model,actual[1:3])
        self.emit('warehouse_low_shortfall_readback',pose=actual,target=move,raised_mm=round(height-z,2),
                  remaining_mm=round(tz-height,2),reached=reached(actual),stalled=stalled)
        return actual

    def loaded_waypoint(self,goal,radial,vertical,*,name,low=False):
        """Hand off inside the next safe lane, even if a nominal waypoint is short."""
        q=self.check_hold()
        fast_entry=bool(low and self.held and self.held.get('continuous_transfer_route'))
        _,entry_height=tip(self.model,q[1:3])
        target_x,target_z=tip(self.model,goal)
        continuous_handoff=(low and self.held is not None
                            and self.can_raise_warehouse_directly(self.held,q,approaching=True))
        def upper_entry(p):
            x,z=tip(self.model,p[1:3])
            return (not low and self.region=='warehouse' and self.held
                    and self.held.get('source')=='warehouse' and self.held.get('close_confirmed')
                    and (self.held.get('lift_proven') or self.held.get('warehouse_lift_pending'))
                    and 929<=p[0]<=WAREHOUSE_CARRY_PAN_MAX and 611<=p[4]<=646
                    and radial[0]<=x<=radial[1] and max(62.,vertical[0])<=z<=vertical[1])
        def ready_to_continue(p):
            # Leave room for the 1.5 mm settling allowance of the low lift.
            return (self.can_raise_warehouse_directly(self.held,p)
                    and tip(self.model,p[1:3])[1]>=WAREHOUSE_DIRECT_RISE_MIN_MM+1.5)
        for attempt in (1,2):
            self.emit(name,attempt=attempt,pose=q,target=goal,
                      target_height_mm=round(target_z,2))
            low_entry=low and attempt==1 and goal[0]<q[1] and goal[1]<q[2]
            _,start_z=tip(self.model,q[1:3])
            try:
                options=dict(finish_at_feedback=ready_to_continue) if continuous_handoff else {}
                if not low and self.held and self.held.get('close_confirmed'):
                    options['finish_at_feedback']=upper_entry
                if fast_entry:
                    options['visual_replan']=True
                self.arm(goal,radial,vertical,gripped=True,loaded_entry=low_entry,
                         transport_raise=not low_entry,warehouse_raise=not low and start_z<=65.,
                         loaded_entry_redrive=low and attempt==2,**options)
            except Stop as error:
                if error.code not in ('ARM_STALLED','ARM_DEADLINE','DRIVE_STATUS_MOTION_PAUSED'):
                    raise
                failure=error
            else:
                q=self.check_hold()
                x,z=tip(self.model,q[1:3])
                if upper_entry(q) or (continuous_handoff and ready_to_continue(q)):
                    self.emit('warehouse_carry_lane_entered',pose=q,height_mm=round(z,2))
                    return q
                if abs(x-target_x)<=2.5 and target_z-2.5<=z<=target_z+2.5:
                    return q
                failure=Stop('ARM_STALLED','운반 상승의 지정 높이에 아직 도착하지 않았습니다.')
            # Re-read both joints and the cube after the current command is
            # frozen. Do not issue anything with a stale grip or tilted cube.
            f,edge=self.checked_low_transport_view()
            q=edge['pose']
            x,z=tip(self.model,q[1:3])
            paused=failure.code=='DRIVE_STATUS_MOTION_PAUSED'
            if paused and not (radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1]):
                raise Stop('ARM_TRACKING','주행 상태가 복구됐지만 멈춘 팔이 기존 상승 범위를 벗어났습니다.',
                           details=dict(pose=q,radial=radial,vertical=vertical)) from failure
            self.emit('loaded_transport_waypoint_readback',waypoint=name,attempt=attempt,pose=q,
                      remaining_mm=round(target_z-z,2),image=self.capture('transport-waypoint',f) if f is not None else None)
            if upper_entry(q) or (continuous_handoff and ready_to_continue(q)):
                self.emit('warehouse_carry_lane_entered',pose=q,height_mm=round(z,2))
                return q
            if abs(x-target_x)<=2.5 and abs(z-target_z)<=2.5:
                return q
            if (fast_entry and not paused and failure.code in ('ARM_STALLED','ARM_DEADLINE')
                    and self.warehouse_shoulder_lead_corridor(self.held,q,recover_deep=True,boosted=True)):
                raise Stop('ARM_STALLED','낮은 상승이 정체되어 확인한 어깨 선행 경로로 전환합니다.',
                           details=dict(phase=name,pose=q,rise_mm=round(z-entry_height,2),
                                        stop_condition='low_lift_undertravel')) from failure
            if attempt==2:
                pending=bool(self.held and self.held.get('warehouse_lift_pending'))
                if (pending and radial[0]<=x<=radial[1] and z>=entry_height+1.
                        and (low and z<60. or not low and z>=62.)):
                    if low and vertical[0]<=z<=vertical[1]:
                        q=self.finish_low_transport_shortfall(q,goal,radial,vertical)
                        x,z=tip(self.model,q[1:3])
                    self.emit('warehouse_lift_continue_from_feedback',pose=q,
                              attained_height_mm=round(z,2),requested_height_mm=round(target_z,2))
                    return q
                if paused:
                    raise failure
                undertravel=(low and pending and z<entry_height+1. and
                             radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1])
                raise Stop('ARM_STALLED','실측 관절 위치에서 재구동했지만 팔이 운반 방향으로 진행하지 않았습니다.',
                           details=dict(phase=name,pose=q,actual_height_mm=round(z,2),
                                        start_height_mm=round(entry_height,2),
                                        requested_height_mm=round(target_z,2),rise_mm=round(z-entry_height,2),
                                        stop_condition=('low_lift_undertravel' if undertravel else
                                                        'transport_waypoint_not_reached'))) from failure
            if paused:
                self.emit('loaded_transport_replan_after_drive_status',pose=q,target=goal,waypoint=name)
            elif low:
                self.loaded_shoulder_takeup(q,goal,radial,vertical)
                _,after=self.checked_low_transport_view(reference=edge)
                q=after['pose']

    def raise_far_warehouse_entry(self,q):
        """Clear the floor in the existing far-grip corridor before pulling inward."""
        for attempt in (1,2):
            x,z=tip(self.model,q[1:3])
            goal=solve(self.model,x-1.5,min(54.,max(45.,z+10.)),q[1:3])
            self.emit('warehouse_far_transport_entry',pose=q,target=goal,attempt=attempt)
            try:
                self.arm(goal,(max(168.,x-8.),min(205.,x+7.)),(max(31.,z-2.),61.),
                         gripped=True,far_proof=True,transport_raise=True)
                return
            except Stop as error:
                if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                    raise
                _,view=self.checked_low_transport_view()
                q=view['pose']
                if tip(self.model,q[1:3])[1]>=43.:
                    return
                if attempt==2:
                    raise

    def warehouse_shoulder_lead_corridor(self,hold,q,*,use_overlap=False,recover_deep=False,boosted=False):
        x,z=tip(self.model,q[1:3])
        if (not hold.get('close_confirmed') or hold.get('alternate_face_pick')
                or not 929<=q[0]<=WAREHOUSE_CARRY_PAN_MAX or not 611<=q[4]<=646):
            return None
        if (boosted and recover_deep and not use_overlap and self.region=='warehouse' and self.held is hold
                and hold.get('warehouse_lift_pending') and 170.5<x<=WAREHOUSE_BOOST_MAX_DEPTH_MM and 35.<=z<46.):
            contact=hold.get('contact')
            if contact is not None and abs(x-contact[0])<=4. and -.35<=z-contact[1]<=6.:
                # A full shoulder lead would sweep outward past the old wall
                # limit here. Short, checked shoulder/elbow steps retract into
                # the ordinary carry lane without extending that limit.
                return ('deep_boost',(max(151.,x-6.),WAREHOUSE_BOOST_SWEEP_MAX_DEPTH_MM),
                        (max(34.5,contact[1]-.35,z-1.5),min(56.,z+17.)))
        if hold.get('far_pick'):
            return None
        # A short reach is not a failed grasp. Allow the measured elbow
        # backlash, then check every shoulder step against the physical lane.
        near_inner=max(123.,x-3.2)
        if not use_overlap and x<=144. and 34.5<=z<=WAREHOUSE_NEAR_RECOVERY_MAX_HEIGHT_MM:
            # Keep the original low sweep. Higher starts need a local window
            # for the shoulder step, including both sides of elbow feedback.
            vertical=(34.5,53.) if z<=41. else (z-1.5,z+16.)
            return 'near',(near_inner,154.),vertical
        if (142.5<=x<=144. if use_overlap else 144.<x<=162.) and 35.<=z<=43.:
            # The load starts farther out, but all corners of the short
            # shoulder-only lead still fit the surveyed warehouse reach.
            contact=hold.get('contact')
            if contact is None or abs(contact[0]-x)>4. or not -1.5<=z-contact[1]<=8.:
                return None
            return 'extended',(max(140.,x-3.2),min(175.,x+14.)),(max(34.5,z-1.5),min(56.,z+17.))
        quick_low=(hold.get('continuous_transfer_route') and x<=144. and 32.5<=z<35.)
        if (boosted and not use_overlap and self.region=='warehouse' and self.held is hold
                and hold.get('warehouse_lift_pending') and (quick_low or 144.<x<=162. and 32.8<=z<35.)):
            contact=hold.get('contact')
            minimum_contact=32.5 if quick_low else 32.8
            if (contact is not None and minimum_contact<=contact[1]<=z and z-contact[1]<=2.
                    and abs(x-contact[0])<=4.):
                # Still near the measured contact pose. Use upward shoulder
                # motion only, with the original floor clearance checked
                # against both possible sides of elbow feedback.
                floor=max(32.2,contact[1]-.5,z-.8) if quick_low else max(32.8,contact[1],z-.8)
                return 'low_boost',(near_inner if quick_low else max(140.,x-3.2),min(175.,x+14.)),(floor,min(56.,z+17.))
        if (recover_deep and not use_overlap and hold.get('warehouse_lift_pending')
                and 162.<x<=170.5 and 35.<=z<41.):
            contact=hold.get('contact')
            if contact is not None and abs(x-contact[0])<=4. and -.5<=z-contact[1]<=6.:
                # Bounded by the existing 183 mm warehouse low-lift lane.
                # Keep the elbow at its measured setpoint until the weight
                # has risen enough for the coordinated retract-and-rise.
                return ('outer_recovery',(max(151.,x-3.2),min(183.,x+14.)),
                        (max(34.5,contact[1]-.35,z-1.5),min(56.,z+17.)))
        return None

    def deep_warehouse_boost_step(self,p,target,radial,vertical):
        """Find a short drive goal safe even when the two joints arrive in either order."""
        from arm_limits import clip_arm_goal
        start=tuple(p[1:3])
        def advances(a,b):
            # Avoid intermediate commands small enough to disappear in gear play.
            sign=1 if b>=a else -1
            return [a]+[a+sign*n for n in range(1,min(16,abs(b-a))+1) if n>=3 or n==abs(b-a)]
        cache={}
        def fits(s,e):
            if (s,e) not in cache:
                cache[s,e]=False
                if all(self.bounds[j][0]<=v<=self.bounds[j][1] for j,v in ((2,s),(3,e))):
                    try:
                        x,z=tip(self.model,(s,e))
                    except ValueError:
                        pass
                    else:
                        cache[s,e]=radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1]
            return cache[s,e]
        candidates=[(s,e) for s in advances(start[0],target[0]) for e in advances(start[1],target[1])
                    if (s,e)!=start]
        candidates.sort(key=lambda g:(sum(abs(a-b) for a,b in zip(g,target)),g[0]))
        def commanded_sweep(a,b):
            # Confirm the forward runout, not hypothetical travel behind the
            # measured starting pose. Runtime readback checks the actual lane.
            return range(min(a,b)-int(b<a),max(a,b)+1+int(b>a))
        for s,e in candidates:
            if not all(fits(a,b) for a in commanded_sweep(start[0],s) for b in commanded_sweep(start[1],e)):
                continue
            if (all(clip_arm_goal(2,start[0],s,peer,p[4])[0]==s for peer in (start[1],e))
                    and all(clip_arm_goal(3,start[1],e,peer,p[4])[0]==e for peer in (start[0],s))):
                return s,e
        return None

    def recover_deep_warehouse_lift(self,hold):
        _,before=self.checked_low_transport_view()
        origin=p=before['pose']
        envelope=self.warehouse_shoulder_lead_corridor(hold,p,recover_deep=True,boosted=True)
        if envelope is None or envelope[0]!='deep_boost':
            return None
        _,radial,vertical=envelope
        x,z=tip(self.model,p[1:3])
        point=max(radial[0]+.5,min(174.5,x-2.)),max(43.2,z+4.5)
        try:
            target=solve(self.model,*point,p[1:3])
        except ValueError as error:
            self.emit('warehouse_deep_boost_no_goal',pose=p,target_mm=point,radial=radial,vertical=vertical,
                      reason=str(error))
            return None
        def checked(a):
            depth,height=tip(self.model,a[1:3])
            if not (radial[0]<=depth<=radial[1] and vertical[0]<=height<=vertical[1]
                    and abs(a[0]-origin[0])<=2 and abs(a[4]-origin[4])<=2):
                raise Stop('ARM_TRACKING','강한 상승 중 실제 팔 자세가 확인한 범위를 벗어났습니다.',
                           details=dict(pose=a,depth_mm=round(depth,2),height_mm=round(height,2),
                                        radial=radial,vertical=vertical,origin=origin))
            return depth,height
        def ready(a):
            depth,height=checked(a)
            return depth<=175. and height>=max(41.,z+3.5)
        p=self.guard(force=True,health=(2,3))
        self.check_hold()
        checked(p)
        goal=self.deep_warehouse_boost_step(p,target,radial,vertical)
        if goal is None:
            self.emit('warehouse_deep_boost_no_goal',pose=p,target=target,radial=radial,vertical=vertical)
            return None
        old=self.bus.read2(2,46)
        self.emit('warehouse_deep_boost_started',pose=p,target=target,radial=radial,vertical=vertical,
                  depth_mm=round(x,2),depth_limit_mm=WAREHOUSE_BOOST_MAX_DEPTH_MM,
                  shoulder_rate=WAREHOUSE_STALLED_LIFT_SHOULDER_RATE)
        try:
            self.bus.write2(2,46,WAREHOUSE_STALLED_LIFT_SHOULDER_RATE)
            self.used.update((2,3))
            for step in range(1,9):
                start=p
                self.emit('warehouse_deep_boost_step',step=step,pose=start,goal=goal)
                self._warehouse_lift_goal(dict(zip((2,3),goal)),start)
                best=sum(abs(a-b) for a,b in zip(p[1:3],goal))
                progress=time.monotonic()
                step_timeout=5.+FEEDBACK_GRACE_S
                deadline=progress+step_timeout
                while True:
                    p=self.guard(health=(2,3))
                    self.check_hold()
                    if any(not min(a,b)-1<=v<=max(a,b)+1 for a,b,v in zip(start[1:3],goal,p[1:3])):
                        raise Stop('ARM_TRACKING','강한 상승 중 실제 관절 눈금이 계획한 이동 범위를 벗어났습니다.',
                                   details=dict(pose=p,start=start,goal=goal,margin_ticks=1))
                    if ready(p):
                        break
                    remaining=sum(abs(a-b) for a,b in zip(p[1:3],goal))
                    now=time.monotonic()
                    if remaining<best:
                        best,progress=remaining,now
                    if p[1:3]!=start[1:3] and remaining<=1:
                        break
                    if now-progress>=WAREHOUSE_BOOST_NO_PROGRESS_S or now>=deadline:
                        raise Stop('ARM_STALLED','강한 상승 후에도 실측 관절이 다음 상승 목표를 따라가지 못했습니다.',
                                   details=dict(phase='warehouse_deep_boost',pose=p,goal=goal,
                                                remaining_ticks=remaining,no_progress_s=round(now-progress,2),
                                                no_progress_limit_s=WAREHOUSE_BOOST_NO_PROGRESS_S,step_timeout_s=step_timeout))
                    self.cancel.wait(.045)
                if ready(p):
                    break
                goal=self.deep_warehouse_boost_step(p,target,radial,vertical)
                if goal is None or step==8:
                    depth,height=checked(p)
                    raise Stop('ARM_PATH','강한 상승 후 기존 운반 경로에 연결할 다음 목표를 찾지 못했습니다.',
                               details=dict(phase='warehouse_deep_boost',pose=p,target=target,steps=step,
                                            depth_mm=round(depth,2),height_mm=round(height,2),
                                            radial=radial,vertical=vertical))
        finally:
            self.freeze((2,3))
            self.bus.write2(2,46,old)
        f,after=self.checked_low_transport_view()
        actual=after['pose']
        ax,az=checked(actual)
        if self._encoder_lift:
            if not ready(actual):
                raise Stop('ARM_STALLED','재구동 후 팔이 다음 상승 구간에 도달하지 않았습니다.',
                           details=dict(pose=actual,rise_mm=round(az-z,2),target=target))
            self.emit('warehouse_deep_boost_verified',pose=actual,depth_mm=round(ax,2),
                      rise_mm=round(az-z,2),verification='joint_feedback')
            return actual
        rise_px=before['bottom']-after['bottom']
        shift_px=abs(before['cx']-after['cx'])
        tilt_delta=abs(before['tilt']-after['tilt'])
        if not ready(actual) or not (9.<=rise_px<=91. and shift_px<=12.):
            raise Stop('CARGO_ATTITUDE','강한 상승 후 큐브가 안정적으로 따라 올라왔는지 확인하지 못했습니다.',
                       details=dict(phase='warehouse_deep_boost',pose=actual,rise_mm=round(az-z,2),
                                    rise_px=round(rise_px,2),rise_px_limits=(9.,91.),
                                    shift_px=round(shift_px,2),shift_limit_px=12.,
                                    tilt_delta_deg=round(tilt_delta,2)))
        self.emit('warehouse_deep_boost_verified',pose=actual,depth_mm=round(ax,2),
                  rise_mm=round(az-z,2),rise_px=round(rise_px,2),image=self.capture('deep-boost',f))
        return actual

    def recover_outer_warehouse_lift(self,hold,q,*,boosted=False):
        try:
            return self.shoulder_led_warehouse_entry(hold,q,recover_deep=True,boosted=boosted)
        except Stop as error:
            if error.code!='ARM_STALLED':
                raise
            _,edge=self.checked_low_transport_view()
            actual=edge['pose']
            if tuple(actual[1:3])!=tuple(q[1:3]) and self.can_raise_warehouse_directly(hold,actual):
                return actual
            self.emit('warehouse_outer_lead_replanned',pose=actual)
            result=self.shoulder_led_warehouse_entry(hold,actual,recover_deep=True,prefer_long=True,boosted=boosted)
            if result is None:
                raise
            return result

    def shoulder_led_warehouse_entry(self,hold,q,*,recover_deep=False,prefer_long=False,boosted=False):
        """Break the paired-start deadband by lifting the shoulder under feedback."""
        if self.warehouse_shoulder_lead_corridor(hold,q,recover_deep=recover_deep,boosted=boosted) is None:
            return None
        from arm_limits import clip_arm_goal
        _,before=self.checked_low_transport_view()
        origin=before['pose']
        envelope=self.warehouse_shoulder_lead_corridor(hold,origin,recover_deep=recover_deep,boosted=boosted)
        if envelope is None:
            return None
        profile,radial,vertical=envelope
        x,z=tip(self.model,origin[1:3])
        requested_min=max(41.35,z+3.8) if profile in ('outer_recovery','low_boost') else max(43.,z+4.5)
        def fits(s,e):
            xx,zz=tip(self.model,(s,e))
            return radial[0]<=xx<=radial[1] and vertical[0]<=zz<=vertical[1]
        def checked_shoulder_goal():
            leads=range(27,20,-1)
            if profile=='outer_recovery':
                leads=range(27,17,-1) if prefer_long else (22,21,20,19,18,23,24,25,26,27)
            return next((s for step in leads
                         for s in (origin[1]-step,)
                         if self.bounds[2][0]<=s<=self.bounds[2][1]
                         and clip_arm_goal(2,origin[1],s,origin[2],origin[4])[0]==s
                         and tip(self.model,(s,origin[2]))[1]>=requested_min+1.
                         and all(fits(k,e) for k in range(s,origin[1]+1)
                                 for e in (origin[2]-2,origin[2]+2))),None)
        shoulder=checked_shoulder_goal()
        if shoulder is None and profile=='near':
            # A one-tick readback near 144 mm can change which lane is used.
            # Before falling back to the weaker paired launch, try the adjacent
            # checked lane from the same contact pose. No extra motion to probe it.
            overlap=self.warehouse_shoulder_lead_corridor(hold,origin,use_overlap=True)
            if overlap is not None:
                profile,radial,vertical=overlap
                shoulder=checked_shoulder_goal()
                if shoulder is not None:
                    self.emit('warehouse_shoulder_lead_overlap',pose=origin,tip=(x,z),
                              target=(shoulder,origin[2]),radial=radial,vertical=vertical)
        if shoulder is None:
            self.emit('warehouse_shoulder_lead_not_in_corridor',pose=origin,tip=(x,z))
            return None
        goal=(shoulder,origin[2])
        rate=WAREHOUSE_STALLED_LIFT_SHOULDER_RATE if boosted else 76
        self.emit('warehouse_shoulder_lead',pose=origin,goal=goal,tip=(x,z),profile=profile,
                  radial=radial,vertical=vertical,shoulder_rate=rate,boosted=boosted)
        old=self.bus.read2(2,46)
        drift_logged=False
        timed_out=False
        try:
            self.bus.write2(2,46,rate)
            self.used.update((2,3))
            self._warehouse_lift_goal(dict(zip((2,3),goal)),origin)
            deadline=time.monotonic()+2.5+FEEDBACK_GRACE_S
            while True:
                p=self.guard()
                self.check_hold()
                if not fits(*p[1:3]):
                    raise Stop('ARM_TRACKING','어깨 먼저 상승하는 중 실측 이동이 창고 범위를 벗어났습니다.',
                               details=dict(pose=p,origin=origin,goal=goal,radial=radial,vertical=vertical))
                if max(abs(p[j]-origin[j]) for j in (0,4))>2:
                    raise Stop('ARM_TRACKING','초기 상승 중 회전축 또는 카메라 기울기가 바뀌었습니다.',
                               details=dict(pose=p,origin=origin,goal=goal))
                _,height=tip(self.model,p[1:3])
                entry_reached=height>=requested_min
                drift=p[2]-origin[2]
                if abs(drift)>2:
                    elbow_lo=min(p[2],goal[1]-2)
                    elbow_hi=max(p[2],goal[1]+2)
                    # When already above the entry height, brake at the actual
                    # pose. Otherwise check the remaining shoulder sweep with
                    # the observed elbow and both sides of its held setpoint.
                    if (abs(drift)>4 or not self.bounds[3][0]<=p[2]<=self.bounds[3][1]
                            or (not entry_reached and not all(
                                fits(s,e) for s in range(min(p[1],goal[0]),max(p[1],goal[0])+1)
                                for e in range(elbow_lo,elbow_hi+1)))):
                        raise Stop('ARM_TRACKING','초기 상승 중 팔꿈치가 벗어나 남은 상승 경로를 확인하지 못했습니다.',
                                   details=dict(pose=p,origin=origin,goal=goal,elbow_drift_ticks=drift,
                                                entry_reached=entry_reached,radial=radial,vertical=vertical))
                    if not drift_logged:
                        self.emit('warehouse_shoulder_lead_elbow_drift_accepted',pose=p,origin=origin,goal=goal,
                                  elbow_drift_ticks=drift,height_mm=round(height,2),entry_reached=entry_reached)
                        drift_logged=True
                if entry_reached:
                    break
                if time.monotonic()>=deadline:
                    timed_out=True
                    break
                self.cancel.wait(.045)
        finally:
            self.freeze((2,3))
            self.bus.write2(2,46,old)
        f,after=self.checked_low_transport_view()
        y_delta=None if self._encoder_lift else before['bottom']-after['bottom']
        ax,az=tip(self.model,after['pose'][1:3])
        if not fits(*after['pose'][1:3]):
            raise Stop('ARM_TRACKING','초기 상승을 마친 실제 자세가 창고 범위를 벗어났습니다.',
                       details=dict(pose=after['pose'],origin=origin,goal=goal,radial=radial,vertical=vertical))
        rise=az-z
        if self._encoder_lift:
            if timed_out and rise<.6:
                raise Stop('ARM_STALLED','어깨 재구동 후 실제 상승량이 부족합니다.',
                           details=dict(pose=after['pose'],rise_mm=round(rise,2),minimum_mm=.6))
            if rise>=3.5:
                hold['verified_shoulder_lead']=True
                hold['shoulder_lead_profile']='extended' if profile=='outer_recovery' else profile
            self.emit('warehouse_shoulder_lead_verified' if rise>=3.5 else 'warehouse_shoulder_lead_partial',
                      pose=after['pose'],rise_mm=round(rise,2),profile=profile,verification='joint_feedback')
            return after['pose']
        consistent=abs(after['cx']-before['cx'])<=12.
        proven=consistent and 3.5<=rise<=16. and 9.<=y_delta<=91.
        if timed_out and not proven and rise<.6:
            raise Stop('ARM_STALLED','어깨를 다시 구동했지만 실측 상승량이 늘지 않았습니다.',
                       details=dict(pose=after['pose'],goal=goal,rise_mm=round(rise,2),
                                    remaining_mm=round(requested_min-az,2)))
        if timed_out and not proven and consistent and .6<=rise<=16. and 2.<=y_delta<=91.:
            self.emit('warehouse_shoulder_lead_partial',pose=after['pose'],rise_mm=round(rise,2),
                      rise_px=round(y_delta,2),remaining_mm=round(requested_min-az,2),boosted=boosted)
            return after['pose']
        if not proven:
            raise Stop('CARGO_ATTITUDE','어깨가 먼저 올라간 뒤 큐브가 같은 높이 변화로 따라오는지 확인하지 못했습니다.',
                       details=dict(rise_mm=round(az-z,2),rise_px=round(y_delta,2),pose=after['pose']))
        hold['verified_shoulder_lead']=True
        hold['shoulder_lead_profile']='extended' if profile=='outer_recovery' else profile
        self.emit('warehouse_shoulder_lead_verified',pose=after['pose'],rise_mm=round(az-z,2),profile=profile,
                  radial_mm=round(ax,2),rise_px=round(y_delta,2),image=self.capture('shoulder-lead-lift',f))
        return after['pose']

    def raise_after_shoulder_lead(self,hold):
        """Reuse the measured 55/68/85 mm path and defer marker pitch until high."""
        extended=hold.get('shoulder_lead_profile')=='extended'
        for h in (55.,68.,85.):
            q=self.check_hold()
            x,z=tip(self.model,q[1:3])
            if z>=h-2.:
                continue
            if h==85.:
                try:
                    self.axis(5,590,True)
                except RuntimeError as error:
                    if str(error)!='Camera 5 stalled' or abs(self.check_hold()[4]-590)>7:
                        raise
                q=self.check_hold()
                x,z=tip(self.model,q[1:3])
            radial_max=170. if extended else 155.
            radial_min=133. if extended else max(123.,min(129.,x-3.2))
            if not radial_min<=x<=radial_max or not WAREHOUSE_SHOULDER_CARRY_MIN_MM<=z<=85.:
                raise Stop('ARM_PATH','어깨 상승을 확인한 뒤 실측 팔 위치가 운반 구간을 벗어났습니다.',
                           details=dict(pose=q,radial_mm=x,radial_limits_mm=[radial_min,radial_max],
                                        height_mm=z,height_limits_mm=[WAREHOUSE_SHOULDER_CARRY_MIN_MM,85.]))
            if extended:
                nx=min(157. if h==85. else 162.,x-(2.5 if h==85. else 1.))
                radial=(max(129.,min(x,nx)-9.),min(182.,max(x,nx)+13.))
            else:
                nx=min(145.,max(141.,x-1.))
                radial=(radial_min,160.)
            goal=solve(self.model,nx,h,q[1:3])
            self.emit('warehouse_shoulder_led_carry',pose=q,target=goal,height_mm=h,radial=radial,extended=extended)
            try:
                self.arm(goal,radial,(max(35.4,z-2.3),h+8.),True,
                         seat_raise=not extended,transport_raise=True,warehouse_loaded_bridge=extended)
            except Stop as error:
                if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                    raise
                f,observed=self.checked_low_transport_view()
                ax,az=tip(self.model,observed['pose'][1:3])
                if az-z<3. or az<h-4. or abs(ax-nx)>3.:
                    raise
                self.emit('warehouse_carry_leg_progress',height_mm=az,target_mm=h,pose=observed['pose'],
                          image=self.capture('shoulder-led-carry',f) if f is not None else None)
        q=self.check_hold()
        x,z=tip(self.model,q[1:3])
        if not 133.<=x<=(161. if extended else 156.) or not 81.<=z<=89.:
            raise Stop('TRAVEL_HEIGHT','저장된 운반 자세로 올리기 전 중간 높이 또는 깊이가 맞지 않습니다.',
                       details=dict(pose=q,radial_mm=x,height_mm=z))
        return self.finish_warehouse_carry(hold)

    def finish_warehouse_carry(self,hold):
        self.raise_warehouse_upper_with_cargo_view(hold)
        q=self.restore_loaded_clearance(self.check_hold(),'lift')
        if not self.travel_ready(q):
            raise Stop('TRAVEL_HEIGHT','실측 어깨와 팔꿈치가 벽을 넘는 높이에 도달하지 않았습니다.',
                       details=dict(pose=q))
        # This is a cargo-visibility angle. The bay guide angle is set after
        # rotating and the final placement angle is independent.
        framed=hold.get('warehouse_cargo_view_tilt')
        if framed is None or not 544<=q[4]<=560 or abs(q[4]-framed)>2:
            try:
                self.axis(5,552,True)
            except RuntimeError as error:
                if isinstance(error,Stop) or str(error) not in ('Camera 5 stalled','Camera did not reach loading_station in time'):
                    raise
                if not self._encoder_lift and abs(self.check_hold()[4]-552)>7:
                    self.reacquire_warehouse_carry_view(hold)
        self.confirm_transport_height(hold)
        self.emit('transport_height_verified',pose=self.q())

    def can_raise_warehouse_directly(self,hold,q,*,approaching=False):
        if (not getattr(self,'continuous_warehouse_transfer',False)
                or self.region!='warehouse' or self.held is not hold
                or not hold.get('close_confirmed') or hold.get('source')!='warehouse'
                or not (hold.get('warehouse_lift_pending') or
                        (hold.get('lift_proven') and not hold.get('angled_pick')
                         and not hold.get('alternate_face_pick')))
                or not 929<=q[0]<=WAREHOUSE_CARRY_PAN_MAX or not 611<=q[4]<=646):
            return False
        x,z=tip(self.model,q[1:3])
        minimum=29. if approaching else WAREHOUSE_DIRECT_RISE_MIN_MM
        return bool(143.<=x<=175. and minimum<=z<WAREHOUSE_DIRECT_RISE_MAX_MM)

    def raise_warehouse_from_feedback(self,hold):
        """Rise through the existing carry lane without stopping at low targets."""
        def upper_clear(p):
            x,z=tip(self.model,p[1:3])
            # This is an overlap between checked corridors, not an exact
            # waypoint. The upper controller starts from the actual pose.
            return 105.<=x<=185. and WAREHOUSE_UPPER_ENTRY_MM<=z<=132.
        self.checked_low_transport_view()
        for attempt in (1,2,3):
            q=self.check_hold()
            if upper_clear(q):
                break
            x,z=tip(self.model,q[1:3])
            if (z<WAREHOUSE_DIRECT_RISE_MIN_MM
                    and self.can_raise_warehouse_directly(hold,q,approaching=True)):
                # A settled joint may cross the handoff threshold. Reuse the
                # short checked lift, never the long rise below its lower bound.
                goal,radial,vertical=self.low_transport_waypoint(q)
                self.emit('warehouse_low_entry_recovery',pose=q,height_mm=z,
                          minimum_mm=WAREHOUSE_DIRECT_RISE_MIN_MM,target=goal,attempt=attempt)
                self.loaded_waypoint(goal,radial,vertical,name='warehouse_low_entry_redrive',low=True)
                self.checked_low_transport_view()
                q=self.check_hold()
                x,z=tip(self.model,q[1:3])
            if not self.can_raise_warehouse_directly(hold,q):
                raise Stop('ARM_PATH','실측 자세에서 창고 운반 상승 범위를 확인하지 못했습니다.',
                           details=dict(pose=q,phase='continuous_warehouse_rise',radial_mm=x,radial_limits_mm=(143.,175.),
                                        height_mm=z,height_min_mm=WAREHOUSE_DIRECT_RISE_MIN_MM,
                                        height_max_exclusive_mm=WAREHOUSE_DIRECT_RISE_MAX_MM))
            # Keep the camera still during the lift. Use the full travel
            # goal only when every interpolated joint pair fits the two
            # existing corridors. The driver also checks asynchronous lag.
            if attempt==1 and (hold.get('continuous_transfer_route') or hold.get('lift_proven')):
                high=tuple(self.p['high'])
                inner=124. if x<155. else 141.
                floor=max(WAREHOUSE_DIRECT_RISE_MIN_MM,min(35.,z-1.5),min(58.,z-5.))
                if all(warehouse_carry_lane(*tip(self.model,p),inner,floor)
                       for p in arm_tick_path(q[1:3],high)):
                    # Both a confirmed contact and a proven pickup use the same
                    # saved destination. Keep the proof state intact.
                    self.emit('warehouse_single_rise',pose=q,target=high,minimum_mm=floor,
                              inner_radius_mm=inner,camera_after_rise=552,
                              lift_already_verified=bool(hold.get('lift_proven')))
                    try:
                        self.arm(high,(105.,190.),(floor,132.),True,warehouse_raise=True,transport_raise=True,
                                 before_travel_height=True,carry_lane=inner,
                                 finish_at_feedback=self.carry_goal_reached)
                    except Stop as error:
                        if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                            raise
                        self.emit('warehouse_single_rise_recheck',pose=self.check_hold(),reason=error.code)
                    q=self.check_hold()
                    if self.travel_ready(q):
                        hold['continuous_carry_view']=True
                        self.emit('warehouse_single_rise_arrived',pose=q,target=high)
                        return self.finish_warehouse_carry(hold)
                    if upper_clear(q):
                        # A stalled full rise may already need the high camera
                        # view. Reacquire at rest before any further arm command.
                        if tip(self.model,q[1:3])[1]>=100.:
                            hold['continuous_carry_view']=True
                            if not self._encoder_lift:
                                self.reacquire_warehouse_carry_view(hold)
                            return self.finish_warehouse_carry(hold)
                        break
                    self.checked_low_transport_view()
                    continue
            nx=min(159.-2.*attempt,max(143.,x-(1. if attempt==1 else 3.)))
            goal=solve(self.model,nx,87.,q[1:3])
            radial=(124. if x<155. else 141.,190.)
            # Keep the previous path floor above 35 mm and limit downward
            # drift near contact to the short lift's existing allowance.
            vertical=(max(WAREHOUSE_DIRECT_RISE_MIN_MM,min(35.,z-1.5),min(58.,z-5.)),104.)
            self.emit('warehouse_continuous_rise',pose=q,target=goal,attempt=attempt,radial=radial,vertical=vertical)
            try:
                self.arm(goal,radial,vertical,True,warehouse_raise=True,transport_raise=True,
                         before_travel_height=True,finish_at_feedback=upper_clear)
                if not upper_clear(self.check_hold()):
                    raise Stop('ARM_STALLED','측정된 높이에서 운반 상승의 다음 구간까지 남았습니다.')
            except Stop as error:
                if error.code not in ('ARM_STALLED','ARM_DEADLINE','DRIVE_STATUS_MOTION_PAUSED'):
                    raise
                _,view=self.checked_low_transport_view()
                q=view['pose']
                if upper_clear(q):
                    break
                if attempt==3:
                    x,z=tip(self.model,q[1:3])
                    raise Stop('ARM_STALLED','실측 자세에서 다른 상승 경로로 다시 올렸지만 팔이 운반 높이 쪽으로 진행하지 않았습니다.',
                               details=dict(phase='continuous_warehouse_rise',pose=q,height_mm=round(z,2),
                                            radial_mm=round(x,2))) from error
                # The 35–41 mm outer recovery now falls within the direct rise.
                # Keep its shoulder-first fallback if the paired drive stalls.
                if attempt==1 and error.code!='DRIVE_STATUS_MOTION_PAUSED':
                    envelope=self.warehouse_shoulder_lead_corridor(hold,q,recover_deep=True)
                    if envelope is not None and envelope[0]=='outer_recovery':
                        _,height=tip(self.model,q[1:3])
                        self.emit('warehouse_low_lift_recovery_started',pose=q,rise_mm=round(height-z,2),
                                  target=goal,profile=envelope[0])
                        q=self.recover_outer_warehouse_lift(hold,q) or q
                elif attempt==2 and error.code=='ARM_STALLED' and z<35.:
                    # Preserve the checked shoulder lead for a stalled low
                    # pickup now that it starts directly in the carry loop.
                    _,height=tip(self.model,q[1:3])
                    if height<hold['contact'][1]-.35:
                        raise
                    envelope=self.warehouse_shoulder_lead_corridor(hold,q,recover_deep=True,boosted=True)
                    if envelope is not None and envelope[0]=='low_boost':
                        restarted=self.shoulder_led_warehouse_entry(hold,q,recover_deep=True,boosted=True)
                        if restarted is None:
                            raise
                        q=restarted
                self.emit('warehouse_continuous_rise_replan',pose=q,trigger_code=error.code)
            else:
                break
        # Reframe only where this camera angle and the upper ascent overlap.
        # There is no requirement to reach the numerical 87 mm target above.
        hold['continuous_carry_view']=True
        try:
            self.axis(5,590,True)
        except RuntimeError as error:
            if isinstance(error,Stop) or str(error) not in ('Camera 5 stalled','Camera did not reach loading_station in time'):
                raise
            q=self.check_hold()
            if not 549<=q[4]<=WAREHOUSE_LIFT_TILT_MAX or not upper_clear(q):
                raise
            self.ensure_visible(high=False)
        return self.finish_warehouse_carry(hold)

    def move_to_transport_height(self,hold):
        q=self.check_hold()
        x,z=tip(self.model,q[1:3])
        pending=bool(hold.get('warehouse_lift_pending'))
        warehouse_carry=((hold.get('lift_proven') or pending) and hold.get('source')=='warehouse'
                         and 929<=q[0]<=WAREHOUSE_CARRY_PAN_MAX)
        if warehouse_carry and 611<=q[4]<=646:
            if self.can_raise_warehouse_directly(hold,q):
                return self.raise_warehouse_from_feedback(hold)
            quick=pending and bool(hold.get('continuous_transfer_route'))
            entry=self.warehouse_shoulder_lead_corridor(hold,q,boosted=quick) if pending else None
            if entry is not None:
                # Already in the upper carry range. Recheck the load and
                # reframe here instead of issuing another low shoulder step.
                if entry[0]=='near' and z>=WAREHOUSE_UPPER_ENTRY_MM:
                    return self.raise_warehouse_from_feedback(hold)
                restarted=self.shoulder_led_warehouse_entry(hold,q,boosted=quick)
                if restarted is not None:
                    q=restarted
                    if (self.can_raise_warehouse_directly(hold,q) or
                            (entry[0]=='near' and tip(self.model,q[1:3])[1]>=WAREHOUSE_UPPER_ENTRY_MM)):
                        return self.raise_warehouse_from_feedback(hold)
                    if hold.get('verified_shoulder_lead'):
                        return self.raise_after_shoulder_lead(hold)
                    x,z=tip(self.model,q[1:3])
            if pending and x>177.:
                far_failure=None
                if hold.get('far_pick') and z<43.:
                    try:
                        self.raise_far_warehouse_entry(q)
                    except Stop as error:
                        if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                            raise
                        far_failure=error
                    q=self.check_hold()
                    x,z=tip(self.model,q[1:3])
                if self.can_raise_warehouse_directly(hold,q):
                    return self.raise_warehouse_from_feedback(hold)
                envelope=self.warehouse_shoulder_lead_corridor(hold,q,recover_deep=True,boosted=True)
                if envelope is not None and envelope[0]=='deep_boost':
                    restarted=self.recover_deep_warehouse_lift(hold)
                    if restarted is not None:
                        q=restarted
                        x,z=tip(self.model,q[1:3])
                        far_failure=None
                if far_failure is not None:
                    raise far_failure
            for _ in range(3 if pending else 2):
                if self.can_raise_warehouse_directly(hold,q):
                    return self.raise_warehouse_from_feedback(hold)
                if not (128.<=x<=(177. if pending else 143.) and (29. if pending else 40.)<=z<60.
                        and (x<136. or z<52.5)):
                    break
                goal,radial,vertical=self.low_transport_waypoint(q)
                try:
                    q=self.loaded_waypoint(goal,radial,vertical,name='loaded_transport_entry',low=True)
                except Stop as failure:
                    detail=getattr(failure,'details',{})
                    if (failure.code!='ARM_STALLED' or detail.get('stop_condition')!='low_lift_undertravel'
                            or not (pending and hold.get('close_confirmed'))):
                        raise
                    # The last arm leg already stopped, and both the grip
                    # and the stationary cube passed the low-view check.
                    # Try the surveyed shoulder-first launch instead of
                    # driving the stalled pair toward the same waypoint.
                    measured=detail['pose']
                    envelope=self.warehouse_shoulder_lead_corridor(hold,measured,recover_deep=True,boosted=True)
                    if envelope is None:
                        px,pz=tip(self.model,measured[1:3])
                        self.emit('warehouse_low_lift_recovery_no_corridor',pose=measured,rise_mm=detail['rise_mm'],
                                  depth_mm=round(px,2),height_mm=round(pz,2),
                                  boost_depth_limit_mm=WAREHOUSE_BOOST_MAX_DEPTH_MM,
                                  near_height_limit_mm=WAREHOUSE_NEAR_RECOVERY_MAX_HEIGHT_MM)
                        raise
                    self.emit('warehouse_low_lift_recovery_started',pose=measured,rise_mm=detail['rise_mm'],
                              target=goal,profile=envelope[0],shoulder_rate=WAREHOUSE_STALLED_LIFT_SHOULDER_RATE)
                    if envelope[0]=='deep_boost':
                        restarted=self.recover_deep_warehouse_lift(hold)
                    elif envelope[0]=='outer_recovery':
                        restarted=self.recover_outer_warehouse_lift(hold,measured,boosted=True)
                    else:
                        restarted=self.shoulder_led_warehouse_entry(hold,measured,boosted=True)
                    if restarted is None:
                        self.emit('warehouse_low_lift_recovery_no_goal',pose=measured)
                        raise
                    if self.can_raise_warehouse_directly(hold,restarted):
                        return self.raise_warehouse_from_feedback(hold)
                    if hold.get('verified_shoulder_lead'):
                        return self.raise_after_shoulder_lead(hold)
                    q=restarted
                x,z=tip(self.model,q[1:3])
            if self.can_raise_warehouse_directly(hold,q):
                return self.raise_warehouse_from_feedback(hold)
            if x<=175. and 36.<=z<62.:
                # The previously measured carry corridor leads to 67 mm,
                # then the saved upper travel pose. The base stays fixed.
                x1=min(160.,max(141.,x-1.))
                goal=solve(self.model,x1,67.,q[1:3])
                self.loaded_waypoint(goal,(max(124.,min(x,x1)-14.),min(185.,max(x,x1)+20.)),
                                     (max(35.5,z-2.8),77.),name='loaded_transport_67mm')
        q=self.check_hold()
        _,z=tip(self.model,q[1:3])
        if (hold.get('lift_proven') or pending) and 929<=q[0]<=WAREHOUSE_CARRY_PAN_MAX and 62.<=z<81.:
            try:
                self.axis(5,590,True)
            except RuntimeError as error:
                if str(error)!='Camera 5 stalled':
                    raise
                actual=self.check_hold()
                if abs(actual[4]-590)>7 or max(abs(a-b) for a,b in zip(actual[:4],q[:4]))>2:
                    raise
                # This is an intermediate cargo-visibility angle, not a
                # navigation target. The final marker angle is still checked.
                self.ensure_visible(high=False)
                self.emit('transport_intermediate_tilt_verified',requested=590,actual=actual[4])
        return super().raise_for_transport(hold)

    def settle_startup_reference(self,origin,actual,phase):
        """Refresh a slightly shifted preparation pose before planning any motion."""
        axes=STARTUP_POSE_AXES
        limit=STARTUP_POSE_SAMPLE_LIMIT
        limits=STARTUP_POSE_RECHECK_LIMITS
        def change(a,b):
            return tuple(abs(a[j]-b[j]) for j in axes)
        if max(change(actual,origin))<=limit:
            return actual

        start_x,start_z=tip(self.model,origin[1:3])
        high=self.empty_ready_at_height(origin)
        def usable(p):
            if any(delta>allowed for delta,allowed in zip(change(p,origin),limits)):
                return False
            try:
                x,z=tip(self.model,p[1:3])
            except ValueError:
                return False
            if high:
                return self.empty_ready_at_height(p)
            return abs(x-start_x)<=6. and abs(z-start_z)<=5. and z>=20.

        self.emit('startup_pose_recheck_started',phase=phase,start=origin,pose=actual,
                  delta_ticks=change(actual,origin),settle_limit_ticks=limit,recheck_limits_ticks=limits)
        previous=actual
        previous_usable=usable(previous)
        for attempt in range(1,7):
            self.cancel.wait(.055)
            p=self.guard(force=True)
            current_usable=usable(p)
            if current_usable and previous_usable and max(change(p,previous))<=limit:
                self.emit('startup_pose_reanchored',phase=phase,attempt=attempt,start=origin,pose=p,
                          delta_ticks=change(p,origin),settled_delta_ticks=change(p,previous),
                          travel_ready=self.empty_ready_at_height(p))
                return p
            previous,previous_usable=p,current_usable
        raise Stop('STARTUP_POSE_UNSETTLED','준비 자세를 다시 읽었지만 안정된 관절 위치를 확인하지 못했습니다.',
                   details=dict(stop_condition='startup_pose_recheck_exhausted',phase=phase,start=origin,pose=previous,
                                axis_names=('pan','shoulder','elbow','camera'),delta_ticks=change(previous,origin),
                                settle_limit_ticks=limit,recheck_limits_ticks=limits,last_pose_usable=previous_usable,
                                samples_rechecked=6))

    def resume_center_alignment(self,q,job,rows):
        """Restore a search window from the same unfinished, pre-pick move only."""
        move=next((i for i in reversed(range(len(rows))) if rows[i].get('event')=='warehouse_center_move'),None)
        if (not move or rows[0].get('event')!='started' or rows[-1].get('event')!='stopped'
                or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(self.color,*self.destination)
                or any(r.get('event') in ('target_selected','pick_start','lift_verified','cube_released','placed',
                       'warehouse_width_contact_confirmed','warehouse_center_verified','view_ready')
                       or (r.get('event')=='mission_stage' and r.get('stage') not in
                           ('pre_warehouse_alignment','warehouse_align')) for r in rows)
                or any(r.get('event')!='control_condition_failed' for r in rows[move+1:-1])):
            raise Stop('RESUME_LOG','집기 전 창고 정렬이 중단된 작업만 재개할 수 있습니다.')
        step,prior=rows[move],rows[move-1]
        direction=step.get('direction')
        points=np.asarray(prior.get('anchors'),float)
        pose=step.get('pose',[])
        if (direction not in (-1,1) or len(pose)!=5 or points.shape!=(2,2) or not np.isfinite(points).all()
                or prior.get('event') not in ('warehouse_center_measured','warehouse_boundary_verified')
                or step.get('center_source')!='rear_edge' or direction*(WAREHOUSE_CENTER_X_PX-points[:,0].mean())<=0
                or abs(points[:,0].mean()-step.get('center_px',-999))>1.
                or rows[-1].get('details',{}).get('steps')!=step.get('step',-2)+1):
            raise Stop('RESUME_LOG','직전 창고 테두리와 마지막 주행 방향이 일치하지 않습니다.')
        if (self.held is not None or not self.empty_ready_at_height(q) or not 465<=q[3]<=490
                or not 464<=self.bus.read2(4,42)<=490 or any(abs(a-b)>4 for a,b in zip(pose,q))):
            raise Stop('RESUME_POSE','정렬 중단 당시의 빈 팔과 카메라 자세가 다릅니다.',
                       details=dict(expected=pose,pose=q))
        self.guard(force=True)
        self.activate_holds(q)
        self.region='warehouse'
        self._warehouse_startup_handoff=None
        self._center_recheck=(points,direction,pose)
        self.emit('warehouse_center_reacquire',previous_job=job,pose=q,direction=direction,anchors=points.tolist())

    def resume_stalled_bay(self,q,job,rows):
        """Resume only the aligned high approach, never pick or release twice."""
        dest=self.destination
        def last(name):
            return next((r for r in reversed(rows) if r.get('event')==name),{})
        stalled=last('arm_descent_stalled')
        ready=last('view_ready')
        lift=last('lift_verified')
        marker=last('loading_markers_seen')
        if (not rows or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(self.color,*dest)
                or rows[-1].get('event')!='stopped' or rows[-1].get('code')!='ARM_STALLED'
                or lift.get('source')!='warehouse' or not stalled
                or ready.get('location')!=dict(zone=dest.zone,layer=dest.level)
                or tuple(marker.get('pair',()))!=ZONE_TAGS[dest.zone]
                or abs(marker.get('error_px',999))>COARSE_TOLERANCE_PX
                or not (lift['seconds']<marker['seconds']<=ready['seconds']<stalled['seconds'])
                or any(r.get('event') in ('seat_verified','jaw_open','cube_released','placed',
                       'post_placement_lift_verified') for r in rows if r.get('seconds',0)>=lift['seconds'])):
            raise Stop('RESUME_LOG','정렬과 집기 기록이 일치하는 하강 시작 자세에서만 재개할 수 있습니다.')
        expected=[ready['pan_actual'],*stalled['actual'],lift['pose'][3],ready['tilt_actual']]
        if (len(expected)!=5 or any(abs(v-w)>d for v,w,d in zip(q,expected,(3,8,5,5,3)))
                or not self.travel_ready(q) or not 393<=q[3]<=412 or self.bus.read2(4,42)!=392
                or any(self.bus.read1(i,40)!=1 for i in range(1,6))):
            raise Stop('RESUME_POSE','하강 전 정지한 팔과 집게 자세가 달라졌습니다.',details=dict(pose=q,expected=expected))
        self.region=dest
        self.held=dict(source='warehouse',tick=q[3],lift_proven=True,verified_shoulder_lead=True,
                       close_confirmed=True,transport_turn_completed=True)
        self.record_carry_height(self.held,q)
        self.register_floor_pitch(q)
        def observe(frame):
            actual=self.guard(force=True)
            if max(abs(x-y) for x,y in zip(q,actual))>3 or self.bus.read2(4,42)!=392:
                raise Stop('RESUME_POSE','바닥 마커 확인 중 자세가 달라졌습니다.',details=dict(pose=actual,expected=q))
            obs=bay_observation(detect_floor_tags(frame,zone=dest.zone),dest.zone)
            if obs and obs['zone']==dest.zone and abs(obs['error_px'])<=COARSE_TOLERANCE_PX:
                return obs
        _,frame,obs=self.measured_view('place.resume_bay',observe,(0.,4.,4.,4.,4.),required_frames=2,timeout=4.)
        self._save_bay_alignment(dest.zone,obs,q,frame)
        self.align_loading_board(dest,allow_base=False)
        self.resume_aligned_descent=True
        self.emit('aligned_descent_resumed',previous_job=job,pose=q,pair=obs['pair'],error_px=obs['error_px'])

    def resume_stalled_lift(self,q,job):
        """Dispatch the selected warehouse checkpoint before any motion."""
        if not re.fullmatch(r'[0-9a-f]{12}',job):
            raise Stop('RESUME_LOG','재개할 작업 번호가 올바르지 않습니다.')
        prior=self.evidence.parent/('transfer-'+job+'.jsonl')
        rows=[json.loads(line) for line in prior.read_text(encoding='utf-8').splitlines()]
        if rows and rows[-1].get('code')=='ARM_STALLED' and any(r.get('event')=='lift_verified' for r in rows):
            return self.resume_stalled_bay(q,job,rows)
        if rows and rows[-1].get('code')=='WAREHOUSE_CENTER_LOST':
            return self.resume_center_alignment(q,job,rows)
        pickups=[v for v in rows if v.get('event')=='warehouse_continuous_lift_queued']
        checks=[v for v in rows if v.get('event')=='loaded_transport_waypoint_readback']
        if (not rows or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(self.color,*self.destination)
                or rows[-1].get('code')!='ARM_STALLED' or len(pickups)!=1 or not checks
                or rows[-1].get('details',{}).get('stop_condition')!='low_lift_undertravel'
                or not any(v.get('event')=='warehouse_width_contact_confirmed' for v in rows)
                or any(v.get('event') in ('jaw_open','cube_released','placed','lift_verified','transport_height_verified')
                       for v in rows[rows.index(pickups[0]):])):
            raise Stop('RESUME_LOG','마지막 창고 집기와 상승 정체 기록이 일치하지 않습니다.')
        last=checks[-1]['pose']
        closed=pickups[0]['pose']
        if (not 929<=q[0]<=WAREHOUSE_CARRY_PAN_MAX or not 611<=q[4]<=646
                or any(abs(q[i]-last[i])>limit for i,limit in enumerate((3,4,4,2,2)))
                or abs(q[3]-closed[3])>2 or self.bus.read2(4,42)!=392
                or any(self.bus.read1(i,40)!=1 for i in range(1,6))):
            raise Stop('RESUME_POSE','정지 당시의 관절과 집게 상태가 다릅니다.',details=dict(pose=q,expected=last))
        photo=prior.with_name(prior.stem+'-transport-waypoint.jpg')
        frame=cv2.imread(str(photo))
        ref=vis.transport_cube_edge(self._transfer_tracking_view(frame)) if frame is not None else None
        if ref is None:
            raise Stop('RESUME_LOG','정지 직전 사진에서 들고 있던 큐브를 확인하지 못했습니다.')
        self.guard(force=True)
        self.region='warehouse'
        self.held=dict(source='warehouse',tick=closed[3],contact=tuple(pickups[0]['contact']),
                       close_pose=tuple(closed),close_confirmed=True,warehouse_lift_pending=True,
                       continuous_transfer_route=True,near_pick=True,far_pick=False)
        _,edge=self.checked_low_transport_view(ref)
        self.resume_loaded_transport_checked=True
        self.emit('loaded_transport_entry_resumed',previous_job=job,pose=edge['pose'],
                  bottom_px=edge['bottom'],previous_bottom_px=ref['bottom'])

    def begin_new_run(self,q):
        """The fresh transfer API starts empty by contract."""
        if getattr(self,'resume_warehouse_job',None) is not None:
            return self.resume_stalled_lift(q,self.resume_warehouse_job)
        if getattr(self,'held_placement_only',False):
            return self.begin_held_placement(q)
        if getattr(self,'loading_approach_only',False):
            return self.begin_loading_approach(q)
        self._warehouse_startup_handoff = None
        self.emit('preparing_travel',pose=q)
        self.emit('mission_stage',stage='pre_warehouse_alignment')
        self.activate_holds(q)
        actual=self.settle_startup_reference(q,self.guard(force=True),'after_activating_holds')
        target=WAREHOUSE_START_OPEN_TICK
        minimum,maximum=vis.WAREHOUSE_PREP_OPEN_MIN_TICK,490
        already_open=minimum<=actual[3]<=maximum
        if already_open:
            self.emit('startup_jaw_already_open',pose=actual,aperture_ticks=(minimum,maximum))
            opened=actual[3]
        else:
            # This phase starts empty. A moderate motor reading is
            # telemetry, not evidence that the jaw has or has not opened.
            self.emit('startup_jaw_opening',pose=actual,goal=target)
            opened=self.jaw(target,lambda tick,_load:minimum<=tick<=target+2,timeout=3.6)
        measured=self.settle_startup_reference(actual,self.guard(force=True),'after_opening_jaw')
        goal=self.bus.read2(4,42)
        limit=maximum if already_open else target+2
        if not minimum<=measured[3]<=limit:
            detail=dict(pose=measured,goal=goal,actual_tick=measured[3],allowed_ticks=(minimum,limit),
                        stop_condition='jaw_aperture_outside_window',timed_out=opened is None)
            self.emit('startup_jaw_not_ready',**detail)
            raise Stop('JAW_APERTURE','집게 실제 눈금이 필요한 열림 범위에 도달하지 않았습니다.',details=detail)
        # Cancel residual opening demand once the measured aperture suffices.
        # Keeping a larger target here stalls a free jaw against its linkage.
        parked=measured[3]
        if goal!=parked or opened is None:
            if goal!=parked:
                self.write(4,parked)
            self.cancel.wait(.058)
            measured=self.settle_startup_reference(measured,self.guard(force=True),'after_latching_jaw')
            feedback_goal=self.bus.read2(4,42)
            if not minimum<=measured[3]<=limit or abs(measured[3]-parked)>2 or feedback_goal!=parked:
                detail=dict(pose=measured,goal=parked,actual_goal=feedback_goal,allowed_ticks=(minimum,limit),
                            stop_condition='open_jaw_did_not_hold',limit_ticks=2)
                self.emit('startup_jaw_latch_failed',**detail)
                raise Stop('JAW_APERTURE','열린 집게가 확인한 눈금에 고정되지 않았습니다.',details=detail)
        self.emit('startup_jaw_ready',pose=measured,goal=parked,opened=True,
                  requested_open=target,jaw_load=self.bus.read2(4,60)&1023,
                  prep_only_aperture=measured[3]<465)
        # A fresh run normalizes the empty arm from its current position.
        # to_high checks each lift path, so the arm need not already match a
        # taught starting pose. The warehouse turn still requires travel height.
        x,z=tip(self.model,measured[1:3])
        self.emit('startup_arm_lift_started',pose=measured,radial_mm=round(x,2),height_mm=round(z,2))
        self.raise_startup_arm_with_feedback()
        if measured[3]<465:
            self.reopen_preparation_jaw_at_height()
        self.fresh()

    def reopen_preparation_jaw_at_height(self):
        """Try the normal pick aperture after clearing a low, tucked start."""
        q=self.guard(force=True)
        if (self.held is not None or not self.empty_ready_at_height(q)
                or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<465):
            return
        result=self.jaw(478,lambda tick,_load:465<=tick<=480,timeout=1.25)
        actual=self.guard(force=True)
        if not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=actual[3]<=vis.WAREHOUSE_MAX_OPEN_TICK:
            raise Stop('JAW_APERTURE','팔을 올린 뒤 집게의 열린 위치가 유지되지 않았습니다.',
                       details=dict(pose=actual,minimum_tick=vis.WAREHOUSE_PREP_OPEN_MIN_TICK))
        if self.bus.read2(4,42)!=actual[3]:
            self.write(4,actual[3])
        self.emit('startup_jaw_pick_width_rechecked',pose=actual,reached_pick_width=actual[3]>=465,
                  requested_tick=478,timed_out=result is None)

    def raise_startup_arm_with_feedback(self):
        """Try the normal rise, then help the lagging joint before resuming it."""
        try:
            return self.to_high(startup=True)
        except Stop as error:
            if error.code not in ('ARM_STALLED','ARM_DEADLINE') and not (
                    error.code=='TRAVEL_HEIGHT' and getattr(error,'details',{}).get('stop_condition')=='startup_raise_incomplete'
                    and getattr(error.__cause__,'code',None) in ('ARM_STALLED','ARM_DEADLINE')):
                raise
            last=error
        if self.accept_warehouse_startup_handoff(last.code):
            return

        # Recover only from the already checked right-side corridor. Never
        # resume a rejected path, overload, lost feedback, or cancelled motion.
        origin=self.guard(force=True)
        stalled_goals=set()
        for attempt in (1,2,3):
            start=self.guard(force=True)
            if self.empty_ready_at_height(start):
                return
            if max(abs(start[j]-origin[j]) for j in (0,3,4))>2:
                self.emit('startup_arm_height_correction_unavailable',reason='fixed_axis_drift',pose=start,
                          origin=origin,limit_ticks=2)
                raise last
            path=self.warehouse_ready_path(start)
            measured=tip(self.model,start[1:3])
            if path is None or measured[1]<58.:
                self.emit('startup_arm_height_correction_unavailable',reason='not_in_correction_corridor',
                          pose=start,measured_mm=measured,minimum_height_mm=58.,path_available=path is not None,
                          tilt_tick=start[4],tilt_limits=(WAREHOUSE_READY_TILT_MIN,647))
                raise last
            correction=self.startup_height_correction(start,path,stalled_goals=stalled_goals)
            if correction is None:
                self.emit('startup_arm_height_correction_unavailable',reason='no_rising_single_axis_path',
                          pose=start,measured_mm=measured,target=path[0],radial=path[1],vertical=path[2])
                raise last
            axis,goal,radial,vertical=correction
            self.emit('startup_arm_height_correction',attempt=attempt,trigger=last.code,pose=start,
                      axis=axis,goal=goal,radial=radial,vertical=vertical,
                      height_mm=round(tip(self.model,start[1:3])[1],2))
            actual=self.run_startup_height_correction(start,*correction,redrive=bool(stalled_goals))
            if self.empty_ready_at_height(actual):
                self.emit('warehouse_startup_ready_verified',pose=actual,target=path[0])
                return
            if (actual[axis-1]-start[axis-1])*(goal-start[axis-1])<=0:
                if self.accept_warehouse_startup_handoff('startup_redrive'):
                    return
                stalled_goals.add((axis,goal))
                detail=dict(attempt=attempt,attempt_limit=3,pose=actual,start=start,axis=axis,
                            commanded_tick=goal,actual_tick=actual[axis-1],
                            gain_mm=round(tip(self.model,actual[1:3])[1]-measured[1],2))
                if attempt<3:
                    self.emit('startup_arm_redrive_requested',**detail)
                    continue
                raise Stop('ARM_STALLED','준비 상승 보정 3회 후에도 관절 {}이 목표 방향으로 움직이지 않았습니다. '
                           '목표 {}눈금, 실측 {}눈금.'.format(axis,goal,actual[axis-1]),
                           details=dict(stop_condition='startup_redrive_exhausted',**detail))
            stalled_goals.clear()
            renewed=self.warehouse_ready_path(actual)
            # A shoulder lead can finish above the final height. Recheck the
            # inward sweep against the original corridor, not a new floor at
            # the peak of the lead.
            if (renewed is None and actual[0]==start[0] and actual[4]==start[4]
                    and self.held is None and vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=actual[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
                target,rx,rz=path
                try:
                    points=(tip(self.model,t) for t in arm_tick_path(actual[1:3],target))
                    if all(rx[0]<=x<=rx[1] and rz[0]<=z<=rz[1] for x,z in points):
                        renewed=path
                except ValueError:
                    renewed=None
            if renewed is None:
                raise Stop('ARM_PATH','팔 높이는 늘었지만 실측 자세에서 다음 안전 경로를 확인하지 못했습니다.',
                           details=dict(stop_condition='startup_height_handoff_path_missing',pose=actual,
                                        measured_mm=tip(self.model,actual[1:3]),target=path[0])) from last
            try:
                return self.raise_empty_warehouse_to_ready(actual,renewed,retry=False)
            except Stop as error:
                if (error.code!='TRAVEL_HEIGHT' or getattr(error.__cause__,'code',None) not in ('ARM_STALLED','ARM_DEADLINE')):
                    raise
                last=error
                if self.accept_warehouse_startup_handoff(last.code):
                    return
        raise last

    def warehouse_startup_handoff_pose(self,q,*,measured=False):
        if (self.held is not None or not WAREHOUSE_PREP_MIN_PAN<=q[0]<=984 or not 607<=q[4]<=647
                or not 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK or not empty_ready_in_band(*q[1:3])):
            return False
        try:
            x,z=tip(self.model,q[1:3])
        except ValueError:
            return False
        lower=EMPTY_READY_MIN_MM
        if measured and x<=139.:
            lower-=WAREHOUSE_STARTUP_HEIGHT_SLACK_MM
        return WAREHOUSE_PREP_MIN_DEPTH_MM<=x<=WAREHOUSE_STARTUP_HANDOFF_MAX_DEPTH_MM and lower<=z<=134.

    def empty_ready_at_height(self,q):
        if super().empty_ready_at_height(q):
            return True
        anchor=getattr(self,'_warehouse_startup_handoff',None)
        return (anchor is not None and max(abs(v-a) for v,a in zip(q[1:3],anchor))<=2
                and self.warehouse_startup_handoff_pose(q,measured=True))

    def accept_warehouse_startup_handoff(self,trigger):
        """Continue from stable measured feedback when only the saved pose was missed."""
        anchor=self.guard(force=True)
        if not self.warehouse_startup_handoff_pose(anchor,measured=True):
            return False
        q=anchor
        for i in range(3):
            if i:
                self.cancel.wait(.055)
                q=self.guard(force=True)
            if (not self.warehouse_startup_handoff_pose(q,measured=True)
                    or max(abs(a-b) for a,b in zip(q,anchor))>2
                    or any(abs(q[j-1]-self.bus.read2(j,42))>2 for j in (2,3,4))):
                return False
        self._warehouse_startup_handoff=q[1:3]
        x,z=tip(self.model,q[1:3])
        self.emit('warehouse_startup_continued_from_actual_pose',trigger=trigger,pose=q,
                  target=tuple(self.p['high']),radial_mm=round(x,2),height_mm=round(z,2),
                  radial_limit_mm=WAREHOUSE_STARTUP_HANDOFF_MAX_DEPTH_MM,samples=3,
                  nominal_min_mm=EMPTY_READY_MIN_MM,
                  measured_min_mm=EMPTY_READY_MIN_MM-(WAREHOUSE_STARTUP_HEIGHT_SLACK_MM if x<=139. else 0.))
        return True

    def startup_height_correction(self,q,path,*,stalled_goals=()):
        """Choose a short single-axis lead whose entire encoder sweep rises."""
        from arm_limits import clip_arm_goal
        high,radial,vertical=path
        start=q[1:3]
        _,z=tip(self.model,start)
        # Stay inside the same floor and radial envelope as the direct rise.
        vertical=(max(vertical[0],z-1.5),min(vertical[1],z+16.))
        fallback=None
        for axis in (2,3):
            current=start[axis-2]
            remaining=high[axis-2]-current
            for lead in (range(24,7,-1) if stalled_goals else (24,20,16,12,8)):
                value=current+int(math.copysign(min(lead,abs(remaining)),remaining))
                if (value==current or not self.bounds[axis][0]<=value<=self.bounds[axis][1]
                        or clip_arm_goal(axis,current,value,q[4-axis],q[4])[0]!=value):
                    continue
                endpoint=(value,start[1]) if axis==2 else (start[0],value)
                try:
                    sweep=arm_tick_path(start,endpoint)
                    points=[tip(self.model,p) for p in sweep]
                    margin=[tip(self.model,(s,e+d) if axis==2 else (s+d,e))
                            for s,e in sweep for d in (-2,2)]
                except ValueError:
                    continue
                if (points[-1][1]>=z+3. and all(radial[0]<=u<=radial[1] and vertical[0]<=v<=vertical[1]
                                                for u,v in points+margin) and
                        all(a[1]<=b[1] for a,b in zip(points,points[1:]))):
                    if (axis,value) not in stalled_goals:
                        return axis,value,radial,vertical
                    if fallback is None:
                        fallback=axis,value,radial,vertical
        return fallback

    def run_startup_height_correction(self,start,axis,goal,radial,vertical,*,redrive=False):
        """Keep the other links fixed and hold at the achieved height."""
        expected=self.guard(force=True)
        old_speed=self.bus.read2(axis,46)
        jaw_goal=self.bus.read2(4,42)
        peer=5-axis
        fixed=tuple(i for i in range(5) if i!=axis-1)
        def check(p):
            x,z=tip(self.model,p[1:3])
            checks=dict(fixed_pose=max(abs(p[j]-start[j]) for j in fixed)<=2,
                        empty_open=self.held is None and vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK,
                        jaw_latched=(vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=jaw_goal<=vis.WAREHOUSE_MAX_OPEN_TICK
                                     and abs(p[3]-jaw_goal)<=2 and self.bus.read2(4,42)==jaw_goal),
                        peer_latched=abs(self.bus.read2(peer,42)-p[peer-1])<=2,
                        path=radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1],
                        command_window=min(start[axis-1],goal)-2<=p[axis-1]<=max(start[axis-1],goal)+2)
            if not all(checks.values()):
                raise Stop('ARM_TRACKING','준비 상승 보정 중 열린 집게 또는 팔 경로가 확인 범위를 벗어났습니다.',
                           details=dict(stop_condition='startup_height_correction_tracking',pose=p,start=start,
                                        goal=goal,radial=radial,vertical=vertical,checks=checks,jaw_goal=jaw_goal))
            return z
        height=check(expected)
        if max(abs(expected[j]-start[j]) for j in (1,2))>1:
            raise Stop('ARM_TRACKING','준비 상승 보정 직전에 관절 위치가 바뀌었습니다.',details=dict(pose=expected,start=start,limit_ticks=1))
        rate=(WAREHOUSE_STALLED_LIFT_SHOULDER_RATE if redrive else 72) if axis==2 else 55
        try:
            self.bus.write2(axis,46,rate)
            self.write(axis,goal)
            deadline=time.monotonic()+2.4+FEEDBACK_GRACE_S
            while time.monotonic()<deadline:
                p=self.guard(health=(2,3))
                if check(p)-height>=4. or self.empty_ready_at_height(p):
                    break
                self.cancel.wait(.055)
        finally:
            self.freeze((axis,))
            if 1<=old_speed<=1500:
                self.bus.write2(axis,46,old_speed)
        p=self.guard(force=True)
        gain=check(p)-height
        self.emit('startup_arm_height_correction_feedback',pose=p,axis=axis,goal=goal,gain_mm=round(gain,2),
                  start_tick=start[axis-1],actual_tick=p[axis-1],rate=rate,redrive=redrive)
        return p

    @staticmethod
    def near_empty_warehouse_ready(q):
        return empty_ready_in_band(*q[1:3])

    def prepare_warehouse_wide_pose(self,q):
        if not self.near_empty_warehouse_ready(q):
            return q
        return self.hold_empty_warehouse_ready(q,'before_warehouse_wide_open',recenter=True)

    def hold_empty_warehouse_ready(self,q,phase,*,recenter=False):
        """Keep stable empty-arm feedback. Only correct with the base stationary."""
        start=self.guard(force=True)
        goal=tuple(self.p['high'])
        band=EMPTY_READY_BAND
        def details(p):
            return dict(phase=phase,pose=p,target=goal,travel_band=band,
                        correction_min_mm=EMPTY_CORRECTION_MIN_MM,ready_min_mm=EMPTY_READY_MIN_MM)
        def check(p):
            jaw_goal=self.bus.read2(4,42)
            if (self.held is not None or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                    or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK-1<=jaw_goal<=vis.WAREHOUSE_MAX_OPEN_TICK):
                raise Stop('JAW_APERTURE','창고 보기 자세를 안정시키는 동안 빈 집게가 열린 상태가 아닙니다.',
                           details=dict(details(p),jaw_goal=jaw_goal))
            near=empty_ready_in_band(*p[1:3])
            if not near or max(abs(p[j]-q[j]) for j in (0,4))>2:
                raise Stop('TRAVEL_HEIGHT','창고 보기 높이를 다시 맞출 수 있는 범위를 벗어났습니다.',details=details(p))
            if recenter and abs(p[3]-q[3])>2:
                raise Stop('JAW_APERTURE','팔 높이를 맞추는 동안 빈 집게 폭이 바뀌었습니다.',
                           details=dict(details(p),jaw_goal=jaw_goal,origin_jaw_tick=q[3],limit_ticks=2))
        # A post-placement correction has a separate measured height target.
        # Other callers only need a stable open arm with travel clearance.
        check(start)
        def can_skip(p):
            return phase!='post_placement' and self.empty_ready_at_height(p)
        if can_skip(start):
            anchor=start
            for _ in range(3):
                self.cancel.wait(.055)
                start=self.guard(force=True)
                check(start)
                if not can_skip(start) or max(abs(start[j]-anchor[j]) for j in (1,2))>2:
                    break
            else:
                self.emit('warehouse_ready_hold_skipped',**details(start),samples=4,
                          height_mm=tip(self.model,start[1:3])[1],reason='already_ready')
                return start
        # Startup has already executed a checked lift. Never command a
        # second, independent joint sweep to match the stored high pose.
        if phase=='startup_raised':
            if self.accept_warehouse_startup_handoff(phase):
                actual=self.guard(force=True)
                check(actual)
                if self.empty_ready_at_height(actual):
                    return actual
            return None
        def settle(origin,target):
            from arm_limits import clip_arm_goal
            check(origin)
            a=origin[1:3]
            if (any(not self.bounds[j][0]<=v<=self.bounds[j][1]
                    or clip_arm_goal(j,origin[j-1],v,origin[4-j],origin[4])[0]!=v
                    for j,v in zip((2,3),target))
                    or not self.warehouse_correction_path_clear(a,target)):
                raise Stop('ARM_PATH','창고 보기 전에 높은 자세를 다시 잡는 경로가 확인되지 않았습니다.',
                           details=dict(details(origin),commanded_target=target))
            samples=0
            last=origin
            self.used.update((2,3))
            self.executor.grouped_arm_goal(dict(zip((2,3),target)))
            deadline=time.monotonic()+25*.055+FEEDBACK_GRACE_S
            while time.monotonic()<deadline:
                p=self.guard()
                check(p)
                if not self._warehouse_hold_clearance(p[1:3],correcting=True):
                    raise Stop('ARM_TRACKING','창고 보기 높이를 다시 맞추는 중 실제 관절이 경로를 벗어났습니다.',
                               details=details(p))
                registers=tuple(self.bus.read2(j,42) for j in (2,3))
                settled=(self.empty_ready_at_height(p) and registers==target
                         and max(abs(p[j]-last[j]) for j in (1,2))<=2)
                samples=samples+1 if settled else 0
                if samples>=4:
                    return True,p
                last=p
                self.cancel.wait(.055)
            return False,last

        self.emit('warehouse_ready_hold_started',**details(start))
        if recenter:
            self.emit('warehouse_wide_open_recenter_started',**details(start),
                      corrected_axes=[k for k,v,w in zip(('shoulder','elbow'),start[1:3],goal) if v!=w])
        target=goal
        try:
            settled,p=settle(start,target)
            if not settled:
                settled,p=settle(self.guard(force=True),target)
            if settled:
                self.emit('warehouse_ready_hold_verified',**dict(details(p),commanded_target=target))
                if recenter:
                    self.emit('warehouse_wide_open_recenter_verified',**details(p))
                return p
        except BaseException:
            self.freeze((2,3))
            raise
        self.freeze((2,3))
        outside=[f'{name} {value}눈금 (허용 {lo}~{hi})'
                 for name,value,(lo,hi) in zip(('어깨','팔꿈치'),p[1:3],band) if not lo<=value<=hi]
        stage='창고 회전 전' if phase=='before_warehouse_view' else '빈 팔 자세 보정 후'
        reason=stage+' '+', '.join(outside)+' 범위 이탈.' if outside else '높은 자세를 잡은 뒤에도 관절 위치가 안정되지 않았습니다.'
        raise Stop('TRAVEL_HEIGHT',reason,details=dict(details(p),commanded_target=target,outside=outside))

    def starting_from_loading_view(self,q):
        return ((getattr(self,'continuous_warehouse_transfer',False) or getattr(self,'_returning_from_middle',False))
                and 20<=q[0]<=78
                and self.p['marker_tilt']-13<=q[4]<=647)

    def prepare_empty_pan(self,q,target):
        # Rebound can occur between the last high sample and the pan command.
        if (self.held is not None or target not in (self.p['warehouse_pan'],self.p.get('warehouse_pick_pan'))
                or not self.near_empty_warehouse_ready(q)
                or not (warehouse_start_pan_ok(q[0]) or self.starting_from_loading_view(q))
                or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK-1<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK):
            return q
        if self.empty_ready_at_height(q) or not self.warehouse_correction_path_clear(q[1:3],tuple(self.p['high'])):
            return q
        return self.hold_empty_warehouse_ready(q,'before_warehouse_pan')

    def face_warehouse(self):
        """Turn only after the fresh run has opened and raised the arm."""
        initial=self.guard(force=True)
        if not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=initial[3]<=vis.WAREHOUSE_MAX_OPEN_TICK:
            raise Stop('JAW_APERTURE','집게가 열린 상태를 확인한 뒤에만 창고를 봅니다.',details=dict(pose=initial))
        if not self.can_rotate(initial,False):
            if isinstance(self.region,Slot):
                self.restore_empty_return(initial)
            else:
                self.prepare_empty_pan(initial,self.p['warehouse_pan'])
            initial=self.guard(force=True)
        if not self.can_rotate(initial,False):
            raise Stop('TRAVEL_HEIGHT','창고 회전 전 빈 팔의 관절 범위 또는 집게 끝 여유가 부족합니다.',
                       details=dict(phase='before_warehouse_view',pose=initial,travel_band=EMPTY_READY_BAND))
        self.view('warehouse')
        measured=self.guard(force=True)
        if (not self.empty_ready_at_height(measured)
                or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=measured[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
            raise Stop('WAREHOUSE_VIEW_POSE','창고를 보는 동안 들어 올린 팔 또는 집게 위치가 바뀌었습니다.',
                       details=dict(pose=measured,target=tuple(self.p['high']),travel_band=EMPTY_READY_BAND))
        self.emit('warehouse_view_ready',pose=measured)
        return measured

    def prepare_start_pose(self,q):
        try:
            return super().prepare_start_pose(q)
        except Stop as error:
            if (error.code=='START_POSE' and self.destination==Slot(1,1) and 53<=q[0]<=65
                    and release_in_range(q[3])):
                opened=self.zone1_open_seat_checkpoint()
                if opened is not None:
                    self.attach_held_proof(q,opened)
                    return q
            if error.code!='START_JAW' or self.bus.read2(4,42)!=392 or not 393<=q[3]<=412:
                raise
            board=self.zone1_hover_checkpoint() if 53<=q[0]<=65 else None
            if board is not None:
                self.attach_held_proof(q,board)
                return q
            if 929<=q[0]<=984 and 611<=q[4]<=646 and self.checkpoint_loaded_warehouse_entry(q):
                return q
            checkpoint=self.unlifted_contact_checkpoint()
            if checkpoint is None:
                raise
        q=self.reset_unlifted_contact(q,checkpoint)
        return super().prepare_start_pose(q)

    def checkpoint_loaded_warehouse_entry(self,q):
        """Continue the same API request only if its proven, unreleased lift is still present."""
        folder=self.evidence.parent
        logs=sorted(folder.glob('transfer-*.jsonl'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
        for prior in logs:
            if prior.stem==self.evidence.name or not re.fullmatch(r'transfer-[0-9a-f]{12}',prior.stem):
                continue
            try:
                rows=[json.loads(line) for line in prior.read_text(encoding='utf-8').splitlines()]
            except (OSError,ValueError):
                return False
            # A blocked admission doesn't supersede the last physical job.
            # Admission below is based on matching actual encoders and a
            # fresh held-cube observation, not the age of that evidence.
            if ([r.get('event') for r in rows]==['started','stopped'] and rows[-1].get('code')=='START_JAW'):
                continue
            break
        else:
            return False
        if (not rows or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(self.color,*self.destination)
                or rows[-1].get('code')!='ARM_STALLED' or any(r.get('event') in (
                    'transport_height_verified','jaw_open','cube_released','placed') for r in rows)):
            return False
        lifts=[i for i,r in enumerate(rows) if r.get('event')=='lift_verified' and r.get('source')=='warehouse']
        if len(lifts)!=1:
            return False
        i=lifts[0]
        entries=[r for r in rows[i+1:] if r.get('event')=='loaded_transport_entry']
        stalls=[r for r in rows[i+1:] if r.get('event')=='arm_stall']
        if not (entries and len(stalls)==1 and rows[-2] is stalls[0]
                and any(r.get('event')=='mission_stage' and r.get('stage')=='lift_to_transport' for r in rows[i+1:])):
            return False
        anchor=entries[-1].get('pose')
        axes=stalls[0].get('actual')
        if (not isinstance(anchor,list) or len(anchor)!=5 or not all(type(t) is int for t in anchor)
                or not isinstance(axes,list) or len(axes)!=2 or not all(type(t) is int for t in axes)
                or max(abs(q[j]-anchor[j]) for j in (0,3,4))>2
                or max(abs(a-b) for a,b in zip(q[1:3],axes))>3):
            return False
        x,z=tip(self.model,q[1:3])
        if not 128.<=x<=145. or not 40.<=z<=58.:
            return False
        photo=Path(rows[i].get('image','')).name
        if not photo.startswith(prior.stem+'-pick-') or not (folder/photo).is_file():
            return False
        frame=cv2.imread(str(folder/photo))
        reference=vis.transport_cube_edge(self._transfer_tracking_view(frame)) if frame is not None else None
        if reference is None:
            return False
        self.region='warehouse'
        self.held=dict(tick=q[3],source='warehouse',lift_proven=True)
        f,edge=self.checked_low_transport_view(reference)
        self.resume_loaded_transport_checked=True
        self.emit('loaded_transport_entry_resumed',previous_job=prior.stem[len('transfer-'):],pose=edge['pose'],
                  image=self.capture('transport-entry-resumed',f))
        return True

    def zone1_open_seat_checkpoint(self):
        folder=self.evidence.parent
        logs=sorted(folder.glob('transfer-*.jsonl'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
        prior=next((p for p in logs if p.stem!=self.evidence.name and re.fullmatch(r'transfer-[0-9a-f]{12}',p.stem)),None)
        if prior is None or not 0.<=time.time()-prior.stat().st_mtime<=600.:
            return None
        try:
            rows=[json.loads(line) for line in prior.read_text(encoding='utf-8').splitlines()]
        except (OSError,ValueError):
            return None
        if (not rows or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(self.color,1,1)
                or rows[-1].get('code')!='JAW_RELEASE'
                or any(r.get('event') in ('cube_released','placed') for r in rows)):
            return None
        seats=[r for r in rows if r.get('event')=='seat_verified']
        views=[r for r in rows if r.get('event')=='view_ready' and r.get('location')=={'zone':1,'layer':1}]
        opened=[r.get('tick') for r in rows if r.get('event')=='jaw_open']
        if (len(seats)!=1 or len(views)!=1 or len(opened)!=2 or not all(type(t) is int for t in opened)
                or not 405<=opened[0]<=420 or not 425<=opened[1]<=449):
            return None
        pose=seats[0].get('pose')
        shift=views[0].get('wall_shift_px')
        photo=prior.with_name(prior.stem+'-seated.jpg')
        board=prior.with_name(prior.stem+'-board.jpg')
        if (not isinstance(pose,list) or len(pose)!=5 or not all(type(t) is int for t in pose)
                or not isinstance(shift,list) or len(shift)!=2 or not all(type(v) in (float,int) for v in shift)
                or abs(shift[0])>BOARD_LATERAL_LIMIT_PX or abs(shift[1])>board_vertical_limit_px(self.destination) or not photo.is_file() or not board.is_file()):
            return None
        return dict(job_id=prior.stem[len('transfer-'):],generation=self.gen,closed=pose,pose=pose,
                    open_seat=photo,seating_board=board,seating_board_shift=dict(cx=shift[0],bottom=shift[1],guide=True))

    def zone1_hover_checkpoint(self):
        # A matching API retry may recheck a proven load at hover. Never
        # restart from a released cube or allow base motion beneath the wall.
        if self.destination!=Slot(1,1):
            return None
        folder=self.evidence.parent
        logs=sorted(folder.glob('transfer-*.jsonl'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
        prior=next((p for p in logs if p.stem!=self.evidence.name
                    and re.fullmatch(r'transfer-[0-9a-f]{12}',p.stem)),None)
        if prior is None or not 0.<=time.time()-prior.stat().st_mtime<=600.:
            return None
        try:
            rows=[json.loads(line) for line in prior.read_text(encoding='utf-8').splitlines()]
        except (OSError,ValueError):
            return None
        intermediate=self.zone1_intermediate_checkpoint(rows,prior)
        if intermediate is not None:
            return intermediate
        low_floor=self.zone1_low_floor_checkpoint(rows,prior)
        if low_floor is not None:
            return low_floor
        if (not rows or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(self.color,1,1)
                or rows[-1].get('event')!='stopped' or rows[-1].get('code')!='BOARD_POSE'
                or any(r.get('event') in ('jaw_open','seat_verified','cube_released','placed') for r in rows)):
            recovered=self.zone1_camera_only_stop(rows,prior)
            if recovered is None:
                return None
            rows,window=recovered
        else:
            window=None
        stack=[i for i,r in enumerate(rows) if r.get('event')=='mission_stage' and r.get('stage')=='stack_cube']
        closed=[r.get('pose') for r in rows if r.get('event')=='transport_height_verified']
        if (len(stack)!=1 or len(closed)!=1 or not isinstance(closed[0],list) or len(closed[0])!=5
                or not all(type(t) is int for t in closed[0])
                or not any(r.get('event')=='lift_verified' and r.get('source')=='warehouse' for r in rows[:stack[0]])
                or not any(r.get('event')=='view_ready' and r.get('location')=={'zone':1,'layer':1}
                           for r in rows[:stack[0]])):
            return None
        tail=rows[stack[0]+1:]
        descents=[r for r in tail if r.get('event') in ('arm_descent_started','arm_descent_verified')]
        tilts=[r.get('actual') for r in tail if r.get('event')=='zone1_board_takeup_recovered']
        if (len(descents)!=2 or descents[0]['event']!='arm_descent_started'
                or descents[1]['event']!='arm_descent_verified' or not tilts or type(tilts[-1]) is not int
                or any(r.get('event')=='arm_stall' for r in tail)):
            return None
        axes=descents[1].get('actual')
        if (not isinstance(axes,list) or len(axes)!=2 or not all(type(t) is int for t in axes)
                or not 710<=axes[0]<=765 or not 415<=axes[1]<=465):
            return None
        return dict(job_id=prior.stem[len('transfer-'):],generation=self.gen,closed=closed[0],
                    pose=closed[0],loading_board=True,paused_hover=axes,auto_hover=True,
                    tilt_window=window or (tilts[-1]-3,tilts[-1]+3))

    def zone1_intermediate_checkpoint(self,rows,prior):
        if (not rows or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(self.color,1,1)
                or rows[-1].get('code')!='ARM_STALLED'
                or any(r.get('event') in ('jaw_open','seat_verified','cube_released','placed') for r in rows)):
            return None
        hold=[r.get('pose') for r in rows if r.get('event')=='loading_board_resumed']
        pitches=[r.get('actual') for r in rows if r.get('event')=='zone1_board_takeup_recovered']
        measured=[r for r in rows if r.get('event')=='arm_descent_stalled']
        if (len(hold)!=1 or not isinstance(hold[0],list) or len(hold[0])!=5 or not all(type(t) is int for t in hold[0])
                or not pitches or type(pitches[-1]) is not int or len(measured)!=1
                or not any(r.get('event')=='view_ready' and r.get('location')=={'zone':1,'layer':1} for r in rows)):
            return None
        stop=measured[0]
        pose=stop.get('actual')
        spec=self.target['release']
        sx,sz=tip(self.model,spec[1:3])
        if (not isinstance(pose,list) or len(pose)!=2 or not all(type(t) is int for t in pose)
                or not 860<=pose[0]<=891 or not 526<=pose[1]<=555
                or not 0.<=stop.get('above_target_mm',-1.)<=2.4
                or abs(stop.get('remaining_radial_mm',99.))>2.4):
            return None
        x,z=tip(self.model,pose)
        if abs(x-sx)>3. or not 6.<=z-sz<=8.4:
            return None
        board=prior.with_name(prior.stem+'-board.jpg')
        if not board.is_file():
            return None
        closed=list(hold[0])
        closed[4]=pitches[-1]
        return dict(job_id=prior.stem[len('transfer-'):],generation=self.gen,closed=closed,pose=closed,
                    loading_board=True,paused_seating=pose,seating_board=board,auto_intermediate=True)

    def zone1_low_floor_checkpoint(self,rows,prior,*,allow_admission_stop=True):
        if (not rows or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(self.color,1,1)
                or any(r.get('event') in ('jaw_open','seat_verified','cube_released','placed') for r in rows)):
            return None
        if allow_admission_stop and rows[-1].get('code')=='HOLD_CHANGED':
            if any(r.get('event') not in ('started','loading_board_resumed','mission_stage','view_ready',
                                         'hold_changed_measurement','stopped') for r in rows):
                return None
            resume=[r for r in rows if r.get('event')=='loading_board_resumed']
            job=resume[0].get('previous_job') if len(resume)==1 else None
            if not isinstance(job,str) or not re.fullmatch(r'[0-9a-f]{12}',job):
                return None
            original=prior.with_name('transfer-'+job+'.jsonl')
            try:
                history=[json.loads(line) for line in original.read_text(encoding='utf-8').splitlines()]
            except (OSError,ValueError):
                return None
            return self.zone1_low_floor_checkpoint(history,original,allow_admission_stop=False)
        final_stall=rows[-1].get('code')=='ARM_STALLED'
        if not final_stall and rows[-1].get('code')!='VISION_UNSTABLE':
            return None
        holds=[r.get('pose') for r in rows if r.get('event')=='loading_board_resumed']
        views=[r for r in rows if r.get('event')=='view_ready' and r.get('location')=={'zone':1,'layer':1}]
        descents=[r for r in rows if r.get('event')=='arm_descent_started']
        trims=[r for r in rows if r.get('event')=='zone1_final_short_shoulder_trim']
        trim_stall=final_stall and len(trims)==1 and not descents
        keys=('arm_stall',) if trim_stall else ('arm_descent_stalled',) if final_stall else ('hold_changed_measurement',)
        stops=[r for r in rows if r.get('event') in keys]
        if (len(holds)!=1 or len(views)!=1 or len(stops)!=1 or rows[-2] is not stops[0]
                or not trim_stall and (len(descents)!=1 or descents[0].get('target')!=self.target['release'][1:3])):
            return None
        stop=stops[0]
        pose,anchor,shift=stop.get('pose'),holds[0],views[0].get('wall_shift_px')
        if final_stall:
            checks=[r for r in rows if r.get('event')=='zone1_seating_grip_rechecked']
            axes=stop.get('actual')
            if len(checks)!=1 or not isinstance(axes,list) or len(axes)!=2 or not all(type(t) is int for t in axes):
                return None
            sx,sz=tip(self.model,self.target['release'][1:3])
            if trim_stall:
                if stop.get('target')!=trims[0].get('target'):
                    return None
                x,z=tip(self.model,axes)
                if not sz<=z<=self.seat_height_max(sz) or abs(x-sx)>2.4:
                    return None
            elif (not 0.<=stop.get('above_target_mm',-1.)<=self.seat_height_max(sz)-sz
                    or abs(stop.get('remaining_radial_mm',99.))>2.4):
                return None
            verified=checks[0].get('pose')
            if not isinstance(verified,list) or len(verified)!=5 or not all(type(t) is int for t in verified):
                return None
            pose=[verified[0],*axes,verified[3],verified[4]]
            stop=dict(goal=392,load=checks[0].get('load',0))
        if (not all(isinstance(v,list) and len(v)==5 and all(type(t) is int for t in v) for v in (pose,anchor))
                or max(abs(pose[j]-anchor[j]) for j in (0,4))>1
                or stop.get('goal')!=392 or abs(pose[3]-anchor[3])>3
                or not isinstance(shift,list) or len(shift)!=2 or not all(type(v) in (int,float) for v in shift)
                or abs(shift[0])>BOARD_LATERAL_LIMIT_PX or abs(shift[1])>board_vertical_limit_px(self.destination)):
            return None
        board=prior.with_name(prior.stem+'-board.jpg')
        if not board.is_file():
            return None
        return dict(job_id=prior.stem[len('transfer-'):],generation=self.gen,closed=anchor,pose=anchor,
                    loading_board=True,paused_seating=pose[1:3],seating_board=board,auto_low_floor=True,
                    seating_board_shift=dict(cx=shift[0],bottom=shift[1],guide=True))

    def zone1_camera_only_stop(self,rows,prior):
        """Trace a failed camera-only correction back to its proven descent."""
        if (not rows or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(self.color,1,1)
                or rows[-1].get('code')!='WAREHOUSE_CAMERA_STALLED' or any(r.get('event') not in (
                    'started','loading_board_resumed','mission_stage','zone1_hover_pitch_fine_reframe',
                    'zone1_board_takeup_recover','zone1_board_takeup_miss','stopped') for r in rows)):
            return None
        history=[r for r in rows if r.get('event')=='loading_board_resumed']
        moves=[r for r in rows if r.get('event')=='zone1_board_takeup_recover']
        if len(history)!=1 or len(moves)!=1:
            return None
        record=history[0].get('previous_job','')
        angles=[moves[0].get(k) for k in ('actual','lead')]
        if (not isinstance(record,str) or not re.fullmatch(r'[0-9a-f]{12}',record)
                or not all(type(t) is int and 605<=t<=637 for t in angles)):
            return None
        try:
            source=prior.with_name('transfer-'+record+'.jsonl')
            original=[json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
        except (OSError,ValueError):
            return None
        if (not original or original[-1].get('code')!='BOARD_POSE'
                or (original[0].get('color'),original[0].get('zone'),original[0].get('layer'))!=(self.color,1,1)
                or any(r.get('event') in ('jaw_open','seat_verified','cube_released','placed') for r in original)):
            return None
        return original,(min(angles)-1,max(angles)+1)

    def unlifted_contact_checkpoint(self):
        """Use the last physical job, ignoring attempts which never passed admission."""
        folder=self.evidence.parent
        logs=sorted(folder.glob('transfer-*.jsonl'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
        for path in logs[:16]:
            if path.stem==self.evidence.name or not re.fullmatch(r'transfer-[0-9a-f]{12}',path.stem):
                continue
            try:
                rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            except (OSError,ValueError):
                return None
            if (rows and rows[0].get('event')=='started' and
                    (len(rows)==1 or len(rows)==2 and rows[1].get('code')=='START_JAW')):
                continue
            if (not rows or rows[0].get('color')!=self.color or rows[-1].get('event')!='stopped'
                    or rows[-1].get('code')!='HOLD_CHANGED'):
                return None
            contacts=[i for i,r in enumerate(rows) if r.get('event')=='jaw_contact_measured']
            if len(contacts)!=1:
                return None
            i=contacts[0]
            close=rows[i]
            if (close.get('goal')!=392 or not any(r.get('event') in ('warehouse_center_grip_verified','warehouse_center_band_contact_attempt')
                               for r in rows[:i])
                    or any(r.get('event') not in ('hold_changed_measurement','contact_recheck_sample','stopped')
                           for r in rows[i+1:])):
                return None
            probes=[r for r in rows[:i] if r.get('event')=='warehouse_metric_midface_probe']
            samples=[r for r in rows[i+1:] if r.get('event')=='contact_recheck_sample']
            if not probes or len(samples)<3:
                return None
            tail=samples[-3:]
            poses=[r.get('pose') for r in (close,*tail)]
            edges=[r.get('edge') for r in tail]
            if (not all(isinstance(p,list) and len(p)==5 and all(type(t) is int for t in p) for p in poses)
                    or not all(isinstance(e,dict) and all(type(e.get(k)) in (int,float) and math.isfinite(e[k])
                               for k in ('cx','bottom','tilt')) for e in edges)
                    or any(r.get('goal')!=392 for r in tail)
                    or max(np.ptp(poses,axis=0))>2 or np.ptp([p[3] for p in poses[1:]])>1
                    or any(np.ptp([e[k] for e in edges])>tol for k,tol in (('cx',3.),('bottom',3.),('tilt',2.5)))):
                return None
            photo=Path(probes[-1].get('image','')).name
            if not photo.startswith(path.stem+'-') or not photo.endswith('.jpg'):
                return None
            return dict(pose=poses[-1],edge=edges[-1],photo=folder/photo,job=path.stem)
        return None

    def reset_unlifted_contact(self,start,checkpoint):
        """Release only a previously unlifted, still floor-supported warehouse cube."""
        x,z=tip(self.model,start[1:3])
        if (not 929<=start[0]<=984 or not 611<=start[4]<=646 or not 133.<=x<=177. or not 29.<=z<=47.
                or max(abs(a-b) for a,b in zip(start,checkpoint['pose']))>2):
            raise Stop('START_JAW','닫힌 집게가 직전 창고 바닥 정지 자세와 다릅니다.')
        previous=cv2.imread(str(checkpoint['photo'])) if checkpoint['photo'].is_file() else None
        if previous is None:
            raise Stop('START_JAW','집기 전 창고 바닥 영상이 없어 집게를 열지 않았습니다.')
        previous=self._transfer_tracking_view(previous)
        reference=checkpoint['edge']
        def floor_box(frame,cx_tol,bottom_tol):
            boxes=[b for b in vis.red_boxes(frame) if not b['clipped'] and abs(b['cx']-reference['cx'])<=cx_tol
                   and abs(b['bottom']-reference['bottom'])<=bottom_tol]
            if len(boxes)!=1:
                return None
            b=boxes[0]
            floor=self.near_floor_edge(frame,b,start[4])
            attitude=vis.transport_cube_edge(frame,b)
            if floor is None or floor[4]>3.2 or attitude is None or abs(attitude['tilt'])>6.:
                return None
            return dict(box=b,edge=attitude,floor=floor)
        baseline=floor_box(previous,12.,7.)
        if baseline is None:
            raise Stop('START_JAW','집기 전 영상에서 큐브가 바닥에 놓인 기준을 확인하지 못했습니다.')
        def read_floor(frame,opening=False):
            q=self.guard()
            goal=self.bus.read2(4,42)
            grip_ok=(465<=q[3]<=481 and abs(goal-q[3])<=3) if opening else (
                abs(q[3]-start[3])<=1 and goal==392)
            if not grip_ok or max(abs(q[j]-start[j]) for j in (0,1,2,4))>2:
                return None
            seen=floor_box(frame,7.,7.)
            if (seen is None or abs(seen['floor'][3]-baseline['floor'][3])>2.5
                    or not .83<=seen['box']['width']/baseline['box']['width']<=1.22):
                return None
            b,e=seen['box'],seen['edge']
            return dict(seen,cx=b['cx'],bottom=e['bottom'],
                        stability_coordinates=[b['cx'],e['bottom'],seen['floor'][3],e['tilt']])
        try:
            f,_,before=self.stable(read_floor,(2.5,2.5,1.8,2.5),timeout=2.7)
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            raise Stop('START_JAW','직전 큐브가 창고 바닥에 그대로 있는지 확인하지 못해 집게를 열지 않았습니다.') from error
        self.emit('startup_unlifted_floor_verified',previous_job=checkpoint['job'],pose=start,
                  floor_delta_mm=round(before['floor'][3]-baseline['floor'][3],2),
                  image=self.capture('startup-unlifted-floor',f))
        q=self.guard(force=True)
        if (max(abs(q[j]-start[j]) for j in (0,1,2,4))>2 or abs(q[3]-start[3])>1
                or self.bus.read2(4,42)!=392):
            raise Stop('START_JAW','집게를 열기 전에 직전 창고 바닥 정지 자세가 바뀌었습니다.')
        q=self.settle_open_probe(q)
        f,_,after=self.stable(lambda frame:read_floor(frame,opening=True),(2.5,2.5,1.8,2.5),timeout=2.7)
        if abs(before['edge']['cx']-after['edge']['cx'])>7. or abs(before['edge']['bottom']-after['edge']['bottom'])>3.:
            raise Stop('START_JAW','집게를 연 뒤 큐브가 움직여 새로운 집기를 시작하지 않았습니다.')
        self.emit('startup_unlifted_contact_reset',pose=q,image=self.capture('startup-unlifted-open',f))
        return q

    def validate_start_pose(self, q):
        x, z = tip(self.model, q[1:3])
        if 925<=q[0]<=984 and z<27.:
            raise Stop('START_POSE','팔이 확인된 창고 바닥 보정 범위보다 아래에 있습니다.')
        try:
            super().validate_start_pose(q)
        except Stop as error:
            open_goal = self.bus.read2(4, 42)
            # After an interrupted empty approach the pan may still be at the
            # angle selected for the cube face, not the nominal warehouse pan.
            empty = (465 <= q[3] <= 490 and 464 <= open_goal <= 490)
            left_raised = (22 <= q[0] <= 78 and 595 <= q[4] <= 634
                           and 115 <= x <= 170 and 95 <= z <= 129)
            left_clearance = self.zone2_empty_departure(q, x, z)
            right_approach = (WAREHOUSE_PREP_MIN_PAN <= q[0] <= 984 and 612 <= q[4] <= 647
                              and WAREHOUSE_PREP_MIN_DEPTH_MM <= x <= 178 and 27. <= z <= 88
                              and 740 <= q[1] <= 943 and 444 <= q[2] <= 630
                              and (z>=33. or 133.<=x<=175.))
            # The empty far-hover path also runs with the downward camera
            # view. Its raised 61–85 mm section has a checked travel recovery.
            right_approach |= (959<=q[0]<=975 and 611<=q[4]<=646 and
                               178.<x<=197. and 51.<=z<=85. and
                               770<=q[1]<=890 and 500<=q[2]<=660)
            # Only the high empty segment between travel height and
            # the first 84 mm waypoint. Startup rises from here, without
            # allowing pan/drive until the normal high posture is verified.
            right_approach |= (WAREHOUSE_PREP_MIN_PAN<=q[0]<=984 and 612<=q[4]<=646
                               and 708<=q[1]<=754 and 410<=q[2]<=455
                               and 132.<=x<=153. and 82.<=z<=99.)
            right_approach |= self.low_far_warehouse_pose(q,x,z)
            right_approach |= self.empty_reach_recovery_pocket(q,x,z)
            right_high=(warehouse_start_pan_ok(q[0]) and 611<=q[4]<=646 and self.empty_ready_at_height(q))
            wide_empty=(465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and 464<=open_goal<=vis.WAREHOUSE_MAX_OPEN_TICK
                        and max(q[3],open_goal)>490)
            if error.code in ('START_POSE','START_JAW') and (empty or wide_empty) and self.warehouse_startup_handoff_pose(q):
                return
            if error.code in ('START_POSE','START_JAW') and wide_empty and (right_approach or right_high):
                return
            if error.code != 'START_POSE' or not (empty and (left_raised or left_clearance or right_approach)):
                raise

    def zone2_empty_departure(self, q, x, z):
        # Before a new warehouse request, clear the floor with a vertical
        # move of the empty fingers. Never pick or inspect a cube here.
        return (26<=q[0]<=39 and 612<=q[4]<=646 and 465<=q[3]<=490
                and 464<=self.bus.read2(4,42)<=490 and 135.<=x<=163. and 25.<=z<=63.)

    @staticmethod
    def low_far_warehouse_pose(q,x,z):
        return (959<=q[0]<=975 and 611<=q[4]<=646 and 178.<x<=197. and 32.<=z<51.)

    @staticmethod
    def empty_reach_recovery_pocket(q,x,z):
        # Bridge the normal and far empty approaches. A stalled reach can
        # recoil across the 178 mm split with its elbow still extended.
        return (959<=q[0]<=975 and 611<=q[4]<=646 and 173.<=x<=182. and 30.<=z<42.
                and 885<=q[1]<=947 and 598<=q[2]<=684)

    def warehouse_ready_path(self,q,*,corridor=None):
        """Aim directly at the saved empty-arm pose when the swept path is clear."""
        start=q[1:3]
        x,z=tip(self.model,start)
        if not (WAREHOUSE_READY_TILT_MIN<=q[4]<=647 and vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
            return None
        # The low extended route starts by rising 8 mm inside a 99 mm ceiling.
        # Above it, check a direct inward sweep with the empty jaw still open.
        extended=(self.held is None and EXTENDED_EMPTY_PAN_MIN<=q[0]<=EXTENDED_EMPTY_PAN_MAX
                  and q[3]>=465 and 185.<x<=197. and z+8.>99. and z<=130.)
        if extended:
            radial=corridor or (123.,min(198.,x+6.))
        elif (WAREHOUSE_PREP_MIN_PAN<=q[0]<=984 and WAREHOUSE_PREP_MIN_DEPTH_MM<=x<=170. and 20.<=z<=130. and (z>=33. or 133.<=x)):
            radial=corridor or (min(123.,x-5.),min(183.,max(133.,x)+15.))
        else:
            return None
        # While retracting a raised empty arm, an elbow-first sample can
        # dip below the initial Z. Keep the workspace and turn checks
        # independent of that transient reading.
        vertical=(20. if extended else max(20.,z-1.5),132.)
        target=tuple(self.p['high'])
        try:
            if not all(radial[0]<=u<=radial[1] and vertical[0]<=v<=vertical[1]
                       for u,v in (tip(self.model,t) for t in arm_tick_path(start,target))):
                return None
        except ValueError:
            return None
        return target,radial,vertical

    def raise_empty_warehouse_to_ready(self,q,path,*,retry=True):
        """Run a single preparation lift, using feedback to resume if a servo pauses."""
        origin=q
        def check_open(p):
            goal=self.bus.read2(4,42)
            if (self.held is not None or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                    or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK-1<=goal<=vis.WAREHOUSE_MAX_OPEN_TICK):
                raise Stop('JAW_APERTURE','준비 상승 중 빈 집게가 열린 위치를 유지하지 못했습니다.',
                           details=dict(pose=p,jaw_goal=goal))
            if not retry and (abs(p[3]-goal)>2 or max(abs(p[j]-origin[j]) for j in (0,3,4))>2):
                raise Stop('ARM_TRACKING','준비 상승을 이어가는 중 열린 집게 또는 고정된 축의 눈금이 바뀌었습니다.',
                           details=dict(stop_condition='startup_raise_fixed_pose_drift',pose=p,origin=origin,
                                        jaw_goal=goal,limit_ticks=2))

        last=None
        move=self.arm if retry else self._arm_leg
        for attempt in range(1,3 if retry else 2):
            goal,radial,vertical=path
            check_open(q)
            self.emit('warehouse_startup_raise_to_ready',attempt=attempt,pose=q,target=goal,
                      radial=radial,vertical=vertical)
            last=None
            try:
                move(goal,radial,vertical,empty_recovery=True,monitor=check_open,
                     finish_at_feedback=lambda p:self.empty_ready_at_height(p) and
                     (warehouse_start_pan_ok(p[0]) or self.empty_ready_at_height(p)))
            except Stop as error:
                if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                    raise
                last=error
            q=self.guard(force=True)
            check_open(q)
            if self.empty_ready_at_height(q) or self.warehouse_startup_handoff_pose(q,measured=True):
                ready=self.hold_empty_warehouse_ready(q,'startup_raised')
                if ready is not None:
                    self.emit('warehouse_startup_ready_verified',pose=ready,target=goal)
                    return
                q=self.guard(force=True)
                check_open(q)
            if retry and attempt==1 and max(abs(q[j]-origin[j]) for j in (0,4))<=2:
                next_path=self.warehouse_ready_path(q,corridor=radial)
                if next_path is not None:
                    self.emit('warehouse_startup_raise_replanned',pose=q,target=goal)
                    path=next_path
                    continue
            break
        xx,zz=tip(self.model,q[1:3])
        raise Stop('TRAVEL_HEIGHT','준비 상승을 구동했지만 저장된 높은 자세에 도달하지 못했습니다.',
                   details=dict(stop_condition='startup_raise_incomplete',pose=q,target=tuple(self.p['high']),
                                radial_mm=round(xx,2),height_mm=round(zz,2))) from last

    def warehouse_empty_raise_path(self,q):
        """The ordinary right-facing rise, starting from actual joint positions."""
        x,z=tip(self.model,q[1:3])
        if not (WAREHOUSE_PREP_MIN_PAN<=q[0]<=984 and 612<=q[4]<=647 and vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                and WAREHOUSE_PREP_MIN_DEPTH_MM<=x<=178. and 27.<=z<82. and (z>=33. or 133.<=x<=175.)):
            return None
        x1=min(164.,max(139.,x))
        return (solve(self.model,x1,88.,q[1:3]),(min(123.,x-8.),min(196.,max(x,x1)+16.)),
                (max(26.8,z-3.),99.))

    def low_empty_warehouse_lift_plan(self,q):
        """Admit only a floor-clearing rise from the low, empty warehouse side."""
        start=q[1:3]
        x,z=tip(self.model,start)
        if not (WAREHOUSE_PREP_MIN_PAN<=q[0]<=984 and 612<=q[4]<=647 and 133.<=x<=175. and 20.<=z<30.):
            return None
        radial=(max(125.,x-4.),min(179.,x+14.5))
        vertical=(max(20.,z-.8),43.)
        def legal(goal):
            try:
                pts=[tip(self.model,t) for t in arm_tick_path(start,goal)]
            except ValueError:
                return False
            return (34.<=pts[-1][1]<=39. and goal[0]<start[0]
                    and all(self.bounds[j][0]<=v<=self.bounds[j][1] for j,v in zip((2,3),goal))
                    and all(radial[0]<=u<=radial[1] and vertical[0]<=v<=vertical[1] for u,v in pts))
        # With the elbow held, the shoulder naturally increases clearance
        # before the elbow can pull the open fingertips back toward the floor.
        for move in range(1,42):
            candidate=(start[0]-move,start[1])
            if legal(candidate):
                return candidate,radial,vertical
        # When farther out, use the narrow part of the existing warehouse
        # corridor. arm() checks both single-axis corners of each command.
        point=(x-1.,36.)
        target=closest_open_arm_goal(self.model,start,solve(self.model,*point,start),point,
                                    radial,vertical,self.bounds)
        return (target,radial,vertical) if target is not None and legal(target) else None

    def raise_empty_warehouse_from_floor(self,q):
        x,z=tip(self.model,q[1:3])
        def check_open(p):
            goal=self.bus.read2(4,42)
            if (self.held is not None or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                    or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK-1<=goal<=vis.WAREHOUSE_MAX_OPEN_TICK):
                raise Stop('JAW_APERTURE','낮은 시작 위치에서 팔을 올리는 동안 열린 집게 상태가 확인되지 않았습니다.',
                           details=dict(pose=p,jaw_goal=goal))

        check_open(q)
        plan=self.low_empty_warehouse_lift_plan(q)
        if plan is None:
            raise Stop('ARM_PATH','20~30mm 시작 위치에서 바닥 여유를 확보할 짧은 상승 경로가 없습니다.',
                       details=dict(pose=q,radial_mm=x,height_mm=z))
        goal,radial,vertical=plan
        self.emit('warehouse_low_start_clearance_lift',pose=q,goal=goal,
                  height_mm=round(z,2),radial=radial,vertical=vertical)
        min_handoff=27.
        checked={}
        def can_handoff(p):
            xx,zz=tip(self.model,p[1:3])
            if (not radial[0]<=xx<=radial[1] or not min_handoff<=zz<=vertical[1]
                    or max(abs(p[j]-q[j]) for j in (0,4))>2):
                return False
            key=tuple(p)
            if key not in checked:
                upcoming=self.warehouse_empty_raise_path(p)
                checked[key]=False
                if upcoming:
                    high,rr,vv=upcoming
                    checked[key]=all(rr[0]<=u<=rr[1] and vv[0]<=v<=vv[1]
                                   and v>=zz-.8 for u,v in
                                   (tip(self.model,t) for t in arm_tick_path(p[1:3],high)))
            return checked[key]

        try:
            self.arm(goal,radial,vertical,empty_recovery=True,monitor=check_open,
                     finish_at_feedback=can_handoff)
        except Stop as error:
            if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                raise
            actual=self.guard(force=True)
            check_open(actual)
            if not can_handoff(actual):
                raise
            self.emit('warehouse_low_start_clearance_readback',pose=actual,
                      height_mm=round(tip(self.model,actual[1:3])[1],2))
        actual=self.guard(force=True)
        check_open(actual)
        xx,zz=tip(self.model,actual[1:3])
        if not can_handoff(actual):
            raise Stop('TRAVEL_HEIGHT','첫 상승 뒤 일반 상승으로 이어갈 바닥 여유를 확인하지 못했습니다.',
                       details=dict(pose=actual,radial_mm=xx,height_mm=zz,minimum_mm=min_handoff))
        self.emit('warehouse_low_start_clearance_verified',pose=actual,height_mm=round(zz,2),
                  handoff_min_mm=round(min_handoff,2))
        return actual

    def tucked_empty_start_path(self,q):
        """Check a rising bridge into the ordinary empty-arm corridor."""
        x,z=tip(self.model,q[1:3])
        if (self.region!='warehouse' or self.held is not None or not WAREHOUSE_PREP_MIN_PAN<=q[0]<=984
                or not 612<=q[4]<=647 or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=490
                or not WAREHOUSE_PREP_MIN_DEPTH_MM<=x<125. or not 24.<=z<81.):
            return None
        radial=(max(WAREHOUSE_PREP_MIN_DEPTH_MM,x-5.),135.)
        vertical=(z-.65,93.)
        try:
            goal=solve(self.model,128.,86.,q[1:3])
            if not all(self.bounds[j][0]<=v<=self.bounds[j][1] for j,v in zip((2,3),goal)):
                return None
            if not all(radial[0]<=u<=radial[1] and vertical[0]<=v<=vertical[1]
                       for u,v in (tip(self.model,t) for t in arm_tick_path(q[1:3],goal))):
                return None
        except ValueError:
            return None
        return goal,radial,vertical

    def raise_tucked_empty_start(self,q,path):
        goal,radial,vertical=path
        def hold_empty(p):
            latch=self.bus.read2(4,42)
            if (max(abs(p[j]-q[j]) for j in (0,4))>2 or abs(p[3]-q[3])>2
                    or p[3]<vis.WAREHOUSE_PREP_OPEN_MIN_TICK or abs(latch-p[3])>2):
                raise Stop('START_POSE','접힌 팔을 올리는 중 카메라나 빈 집게 고정 위치가 바뀌었습니다.',
                           details=dict(start=q,pose=p,jaw_goal=latch,limit_ticks=2))
        hold_empty(q)
        self.emit('warehouse_tucked_start_raise',pose=q,target=goal,radial=radial,vertical=vertical)
        def measured_handoff(p):
            x,z=tip(self.model,p[1:3])
            return WAREHOUSE_PREP_MIN_DEPTH_MM<=x<=135. and 82.<=z<=93.
        try:
            self.arm(goal,radial,vertical,empty_recovery=True,monitor=hold_empty,
                     finish_at_feedback=measured_handoff)
        except Stop as error:
            if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                raise
            p=self.guard(force=True)
            hold_empty(p)
            if not measured_handoff(p):
                raise
        actual=self.guard(force=True)
        hold_empty(actual)
        direct=self.warehouse_ready_path(actual) if measured_handoff(actual) else None
        if direct is None:
            raise Stop('ARM_PATH','접힌 팔을 올린 뒤에도 기존 준비 상승 경로로 이어갈 자세가 확인되지 않았습니다.',
                       details=dict(pose=actual,target=goal,radial=radial,vertical=vertical))
        self.raise_empty_warehouse_to_ready(actual,direct)

    def loading_departure_raise_path(self,q):
        """Recover a high-but-tucked empty arm without sweeping it sideways."""
        if (self.held is not None or not self.starting_from_loading_view(q)
                or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=490):
            return None
        start=q[1:3]
        goal=tuple(self.p['high'])
        x,z=tip(self.model,start)
        if not (82.<=x<125. and 77.<=z<=125. and goal[0]<start[0]):
            return None
        radial=(max(80.,x-4.),135.)
        vertical=(max(75.,z-2.),132.)
        point=tip(self.model,goal)
        if closest_open_arm_goal(self.model,start,goal,point,radial,vertical,self.bounds)!=goal:
            return None
        return goal,radial,vertical

    def raise_empty_loading_to_ready(self,start,path):
        goal,radial,vertical=path
        def fixed_open_pose(q):
            jaw_goal=self.bus.read2(4,42)
            if (self.held is not None or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=490
                    or abs(q[3]-jaw_goal)>2 or max(abs(q[j]-start[j]) for j in (0,3,4))>2):
                raise Stop('START_POSE','적재장 쪽에서 팔을 올리는 중 카메라나 열린 집게 위치가 바뀌었습니다.',
                           details=dict(start=start,pose=q,jaw_goal=jaw_goal,limit_ticks=2))
        fixed_open_pose(self.guard(force=True))
        self.emit('loading_departure_raise_started',pose=start,target=goal,radial=radial,vertical=vertical)
        self.arm(goal,radial,vertical,empty_recovery=True,monitor=fixed_open_pose,
                 finish_at_feedback=lambda p:self.empty_ready_at_height(p))
        actual=self.guard(force=True)
        fixed_open_pose(actual)
        if not self.empty_ready_at_height(actual):
            raise Stop('TRAVEL_HEIGHT','적재장 쪽에서 팔을 올렸지만 오른쪽으로 돌릴 높이에 도달하지 못했습니다.',
                       details=dict(pose=actual,target=goal,travel_band=EMPTY_READY_BAND))
        self.emit('loading_departure_raise_verified',pose=actual)

    def to_high(self, hold=None, startup=False):
        if startup and hold is None:
            q = self.q()
            x,z = tip(self.model,q[1:3])
            if (not self.empty_ready_at_height(q) and self.warehouse_startup_handoff_pose(q,measured=True)
                    and self.accept_warehouse_startup_handoff('before_startup_raise')):
                return
            if self.empty_ready_at_height(q):
                if q[3]>490:
                    self.open_jaw()
                return
            if self.held is None:
                departure=self.loading_departure_raise_path(q)
                if departure is not None:
                    self.raise_empty_loading_to_ready(q,departure)
                    return
                tucked=self.tucked_empty_start_path(q)
                if tucked is not None:
                    self.raise_tucked_empty_start(q,tucked)
                    return
                direct=self.warehouse_ready_path(q)
                if direct is not None:
                    self.raise_empty_warehouse_to_ready(q,direct)
                    if self.q()[3]>490:
                        self.open_jaw()
                    return
            if (self.held is None and WAREHOUSE_PREP_MIN_PAN<=q[0]<=984 and 612<=q[4]<=647 and 133.<=x<=175. and 20.<=z<27.):
                q=self.raise_empty_warehouse_from_floor(q)
                x,z=tip(self.model,q[1:3])
            if (self.empty_reach_recovery_pocket(q,x,z) and self.held is None and
                    465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                    464<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK):
                self.emit('warehouse_empty_reach_pocket_recovery',pose=q,radial_mm=round(x,2),height_mm=round(z,2))
                self.retract_empty_after_reach_drift(q,x)
                q=self.guard(force=True)
                x,z=tip(self.model,q[1:3])
            if (self.low_far_warehouse_pose(q,x,z)
                    and self.held is None and 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
                self.arm(solve(self.model,x-2.,57.,q[1:3]),
                         (x-9.,min(205.,x+10.)),(z-2.5,68.),empty_recovery=True)
                q=self.guard(force=True)
                x,z=tip(self.model,q[1:3])
            if self.zone2_empty_departure(q,x,z):
                x1=x-1.
                self.arm(solve(self.model,x1,67.,q[1:3]),
                         (max(125.,x-9.),min(174.,x+10.)),(max(24.8,z-2.8),78.),
                         empty_recovery=True)
            elif (959<=q[0]<=975 and 611<=q[4]<=646 and 178.<x<=197. and 51.<=z<=85.
                  and 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
                # Clear the cube by retracting and rising together. A vertical
                # lift at this extension leaves too little lead for the elbow.
                self.arm(solve(self.model,160.,88.,q[1:3]),(145.,min(205.,x+12.)),
                         (z-3.,100.),empty_recovery=True)
            else:
                path=self.warehouse_empty_raise_path(q)
                if path is not None:
                    self.emit('warehouse_open_recovery',pose=q)
                    # Clear the upper transition before the saved travel pose.
                    self.arm(*path,empty_recovery=True)
        result=super().to_high(hold,startup)
        if startup and hold is None and self.q()[3]>490:
            self.open_jaw()
        return result

    def axis(self,id,target,holding=False,*,allow_short_warehouse_tilt=False,warehouse_survey_origin=None):
        q=self.q()
        try:
            if warehouse_survey_origin is not None:
                return super().axis(id,target,holding,warehouse_survey_origin=warehouse_survey_origin)
            return super().axis(id,target,holding)
        except RuntimeError as e:
            if (allow_short_warehouse_tilt and id==5 and not holding and self.region=='warehouse'
                    and self.held is None and self.empty_ready_at_height(q)
                    and str(e) in ('Camera 5 stalled','Camera did not reach loading_station in time')):
                # Retry only needs a fresh, usable angle. Its caller will
                # freeze this axis and verify the measured view, not push it.
                return False
            if str(e)!='Camera 5 stalled' or id!=5:
                raise
            if (target==self.p['marker_tilt'] and (self.travel_ready(q,holding))
                    and self.region in ('warehouse',self.destination)
                    and (holding and self.held is not None or not holding and self.held is None
                         and vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=490)):
                return self.settle_transfer_tilt(target,q,holding=holding,window=(target-10,target+13),
                                                 marker=True)
            if (holding or self.region!='warehouse'
                    or self.held is not None or not 611<=target<=646
                    or not self.empty_ready_at_height(q) or not warehouse_start_pan_ok(q[0])
                    or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=490):
                raise
            return self.settle_empty_warehouse_tilt(target,q)

    def settle_empty_warehouse_tilt(self,target,initial):
        # The overview is registered from the actual angle, not the saved
        # target. Small stationary servo error is fine if tape vision passes.
        tolerance=6 if target==self.p['warehouse_tilt'] else 4
        return self.settle_transfer_tilt(target,initial,holding=False,window=(608,647),
                                         settle_ticks=tolerance,accept_ticks=max(5,tolerance))

    def stationary_empty_tilt_anchor(self,initial,lo,hi,prefix,target):
        """Re-latch settled arm feedback after braking the camera."""
        anchor=None
        consecutive=0
        for _ in range(6):
            q=self.guard(force=True)
            goal=self.bus.read2(4,42)
            checks=dict(arm_raised=self.empty_ready_at_height(q),pan_fixed=abs(q[0]-initial[0])<=3,
                        jaw_open=(self.held is None and vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                                  and vis.WAREHOUSE_PREP_OPEN_MIN_TICK-1<=goal<=vis.WAREHOUSE_MAX_OPEN_TICK),
                        tilt_in_range=lo<=q[4]<=hi)
            if not all(checks.values()):
                anchor=None
                consecutive=0
            elif anchor is None or max(abs(a-b) for a,b in zip(anchor,q))>2:
                anchor=q
                consecutive=1
            else:
                consecutive+=1
                if consecutive>=3:
                    return q
            self.cancel.wait(.055)
        self.emit(prefix+'_recheck_failed',pose=q,initial=initial,target=target,checks=checks,jaw_goal=goal)
        if not checks['arm_raised']:
            raise Stop('TRAVEL_HEIGHT','카메라를 보정하기 전에 팔이 올라간 높이를 다시 확인하지 못했습니다.')
        if not checks['jaw_open']:
            raise Stop('JAW_APERTURE','카메라를 보정하기 전에 열린 집게 폭을 다시 확인하지 못했습니다.')
        if not checks['tilt_in_range']:
            raise Stop('WAREHOUSE_CAMERA_STALLED','실측 카메라 각도가 보정 범위를 벗어났습니다.')
        raise Stop('ARM_TRACKING','카메라를 보정하기 전에 관절 위치가 계속 변했습니다.')

    def settle_transfer_tilt(self,target,initial,*,holding,window,marker=False,
                             settle_ticks=4,accept_ticks=5,prefix=None,lead_ticks=9,reframe=False):
        if holding and isinstance(self.region,Slot) and self.region.zone in (1,2,3):
            settle_ticks=accept_ticks=LOADING_TILT_TOLERANCE_TICKS
        # After the normal servo path stalls, rehold the real position and
        # take up play with one bounded lead. Verify before using the angle.
        self.freeze((5,))
        lo,hi=self.bounds[5]
        lo,hi=max(lo,window[0]),min(hi,window[1])
        prefix=prefix or ('transfer_marker_tilt' if marker else 'warehouse_tilt')
        if holding:
            q=self.guard(force=True)
            self.check_hold()
            if not lo<=q[4]<=hi:
                raise Stop('WAREHOUSE_CAMERA_STALLED','실측 카메라 각도가 보정 범위를 벗어났습니다.')
            if max(abs(q[j]-initial[j]) for j in range(4))>3:
                raise Stop('ARM_TRACKING','큐브를 잡은 팔이나 집게가 카메라 조정 중 움직였습니다.')
        else:
            q=self.stationary_empty_tilt_anchor(initial,lo,hi,prefix,target)
        a=q[4]
        # A separate visual guide error can still require a small deliberate move.
        if abs(a-target)<=settle_ticks and not (reframe and a!=target):
            self.emit(prefix+'_using_measured',actual=a,target=target,pose=q,
                      error_ticks=abs(a-target),limit_ticks=settle_ticks)
            return
        sign=1 if target>a else -1
        lead=int(np.clip(target+sign*lead_ticks,lo,hi))
        if not 0<sign*(lead-a)<=27:
            raise Stop('WAREHOUSE_CAMERA_STALLED','카메라 보정량이 확인한 이동 범위를 벗어났습니다.')
        self.cam.guard({1:q[0],5:lead})
        self.emit(prefix+'_recover',actual=a,target=target,lead=lead)
        achieved=False
        moving=a
        try:
            self.write(5,lead)
            deadline=time.monotonic()+1.8+FEEDBACK_GRACE_S
            while time.monotonic()<deadline:
                f=self.guard()
                if holding:
                    self.check_hold()
                if (max(abs(f[j]-q[j]) for j in range(4))>3 or
                        not max(lo,min(a,lead)-2)<=f[4]<=min(hi,max(a,lead)+2)):
                    raise Stop('WAREHOUSE_CAMERA_STALLED','카메라를 다시 맞추는 중 확인 범위를 벗어났습니다.')
                moving=f[4]
                if abs(moving-target)<=settle_ticks and (not reframe or sign*(moving-a)>0):
                    achieved=True
                    break
                self.cancel.wait(.035)
        finally:
            self.freeze((5,))
        self.cancel.wait(.15)
        settled=self.guard(force=True)
        if max(abs(settled[j]-q[j]) for j in range(4))>3:
            raise Stop('ARM_TRACKING','카메라 보정이 끝날 때 팔이나 집게 위치가 바뀌었습니다.')
        if holding:
            self.check_hold()
        actual=settled[4]
        detail=dict(moving_tick=moving,moving_error_ticks=abs(moving-target),moving_limit_ticks=settle_ticks,
                    settled_error_ticks=abs(actual-target),settled_limit_ticks=accept_ticks)
        if reframe and not achieved and abs(moving-target)<=settle_ticks and abs(actual-target)<=accept_ticks:
            # A small command may sit inside servo backlash. The next image
            # must independently confirm alignment before descent.
            self.emit(prefix+'_remeasure',actual=actual,target=target,**detail)
            return
        if not achieved or abs(actual-target)>accept_ticks:
            phase,value,limit=('보정 후',actual,accept_ticks) if achieved else ('보정 중',moving,settle_ticks)
            self.emit(prefix+'_miss',actual=actual,target=target,lead=lead,phase=phase,**detail)
            raise WarehouseTiltMiss('WAREHOUSE_CAMERA_STALLED',
                f'카메라 기울기 {phase} 목표 {target}눈금, 실측 {value}눈금, 오차 {abs(value-target)}눈금이 상한 {limit}눈금을 넘었습니다.',
                details=dict(target=target,actual=actual,phase=phase,**detail))
        self.emit(prefix+'_recovered',requested=target,actual=actual,**detail)

    def can_frame_near(self,q):
        # A stationary camera tilt does not require the precise travel
        # posture, nominal pitch, or a cached face-correction pan.
        if (self.region!='warehouse' or self.held is not None or not 925<=q[0]<=984
                or not self.empty_ready_at_height(q)
                or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
            return False
        try:
            tip(self.model,q[1:3])
        except ValueError:
            return False
        return True

    def _near_radius_from_depth(self,depth):
        (y0,x0),(y1,x1)=self.p['pickup_bands'][-2:]
        camera=self.cfg['camera']
        d0=vis.warehouse_point((331.,y0),camera)[1]
        d1=vis.warehouse_point((331.,y1),camera)[1]
        radius=float(x1+(x0-x1)*(d1-depth)/(d1-d0))
        if not self.p['warehouse_near_min_radial_mm']<=radius<=self.p['pick_radial_range_mm'][1]:
            raise Stop('OUT_OF_REACH_NEAR','실측 밑변이 근거리 집기 범위 안에 있지 않습니다.')
        return radius

    def warehouse_near_measure(self,frame,box,tilt,fit=None,reference=None):
        view=frame
        if box.get('rim_supported'):
            view=foreground_rim_image(frame,{k:v for k,v in box.items() if k!='near_tilt'})
            if view is None or self.near_floor_edge(frame,box,tilt) is None:
                raise Stop('NEAR_GEOMETRY','앞 큐브의 모서리와 실제 밑면을 함께 확인하지 못했습니다.')
        try:
            return super().warehouse_near_measure(view,box,tilt)
        except Stop as error:
            if error.code!='NEAR_GEOMETRY' or not 631<=tilt<=646 or box['clipped']:
                raise
            camera=self.cfg['camera']
            edge=self.near_floor_edge(frame,box,tilt)
            if edge is None or edge[4]>2.7 or not vis.warehouse_pick_centered(box['cx']):
                raise
            try:
                ray,silhouette=vis.warehouse_planar_points(
                    [edge[:2],[box['cx'],box['bottom']-.5]],camera,tilt)
                def measure(floor,yaw):
                    error_mm=float(np.linalg.norm(floor-ray))
                    if abs(yaw)>vis.WAREHOUSE_CUBE_YAW_MAX_DEG or error_mm>3.2 or abs(silhouette[1]-floor[1])>3.8:
                        return None
                    return self._near_radius_from_depth(float(np.mean([floor[1],ray[1]]))),yaw,error_mm

                if reference is None:
                    data=fit if fit is not None else (landmarks(view,box,camera,tilt)
                                                      or contour_landmarks(view,box,camera,tilt))
                    if data is not None:
                        marks,observed=data
                        if observed['rms_px']<=vis.WAREHOUSE_CUBE_REPROJECTION_MAX_PX and observed['tilt_deg']<=7.5:
                            floor=vis.warehouse_planar_points([np.mean(marks[2:4],axis=0)],camera,tilt)[0]
                            result=measure(floor,observed['yaw_deg'])
                            if result is not None:
                                return result
                ref=reference or anchored_floor_reference(frame,box,camera,tilt)
                if ref is not None and ref.floor_edge is not None and abs(ref.tilt-tilt)<=1:
                    floor,bearing=ref.floor_edge
                    result=measure(floor,float(np.degrees(bearing)))
                    if result is not None:
                        return result
            except ValueError:
                raise error
            raise

    def warehouse_tracking_boxes(self,frame):
        return [b for b in vis.warehouse_instances(frame,single_cube=True) if not b.get('unresolved')]

    def frame_close_warehouse_target(self,f,a,box):
        if box.get('rim_supported') and not box.get('occluded'):
            # The overlap-aware metric scan works on the front cube, while
            # the standard third-party view must see an isolated silhouette.
            return f,a,box
        if (getattr(self,'verified_warehouse_face_pan',None) is not None and
                not box.get('partitioned') and not box['clipped'] and box['bottom']<=352):
            tilt=self.q()[4]
            if 631<=tilt<=646:
                return f,a,dict(box,near_tilt=tilt)
        return super().frame_close_warehouse_target(f,a,box)

    def frame_near(self,original,*,bottom_retry=False):
        if self.drive is not None:
            self.drive.stop()
        q0=self.guard(force=True)
        jaw_goal=self.bus.read2(4,42)
        if not self.can_frame_near(q0) or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK-1<=jaw_goal<=vis.WAREHOUSE_MAX_OPEN_TICK:
            self.emit('warehouse_near_scan_blocked',pose=q0,region=self.region,
                      carrying=self.held is not None,jaw_goal=jaw_goal)
            raise Stop('NEAR_SCAN_CLEARANCE','근거리 카메라를 조정할 수 있는 창고 쪽 열린 집게 자세가 아닙니다.')
        self.emit('warehouse_near_scan_started',pose=q0,jaw_goal=jaw_goal,
                  jaw_load=self.bus.read2(4,60)&1023)
        attempted=set()

        def check_fixed(q):
            if any(abs(q[j]-q0[j])>3 for j in range(4)) or self.bus.read2(4,42)!=jaw_goal:
                raise Stop('JAW_CUBE_MOVED','카메라를 맞추는 동안 팔 또는 집게 위치가 달라졌습니다.')

        goals=(None,639,643,646) if 631<=q0[4]<=646 else (639,643,646)
        if bottom_retry:
            # Keep the first look inside the calibrated 940-pan view. Only
            # lower further if the same cube is still not fully framed.
            goals=(633,*self.p['warehouse_near_tilts'],646)
            self.warehouse_scan_reference=None
        for goal in goals:
            before=self.guard(force=True)
            check_fixed(before)
            if bottom_retry and goal<=before[4]+4:
                continue
            if goal is not None:
                try:
                    self.axis(5,goal,False)
                except WarehouseTiltMiss:
                    self.emit('warehouse_near_tilt_miss',requested=goal)
                except RuntimeError as error:
                    if str(error)!='Camera 5 stalled':
                        raise
                    self.freeze((5,))
                    self.emit('warehouse_near_tilt_miss',requested=goal)
            q=self.guard(force=True)
            check_fixed(q)
            tilt=q[4]
            if not 631<=tilt<=646 or tilt in attempted:
                continue
            attempted.add(tilt)
            self.emit('warehouse_near_frame_retry',tilt_tick=tilt,requested_tilt=goal,
                      initial_bottom_retry=bottom_retry)
            last={}

            def observe(frame):
                q=self.q()
                check_fixed(q)
                if abs(q[4]-tilt)>2:
                    return None
                expected=projected_tilt_box(original,self.cfg['camera'],q0[4],tilt)
                rows=vis.warehouse_instances(frame,single_cube=True) if bottom_retry else self.warehouse_tracking_boxes(frame)
                hits=[b for b in rows
                      if not (b['clipped'] or b.get('partitioned') or b.get('occluded') or b.get('unresolved'))
                      and (not bottom_retry or (65<=b['width']<=166 and .68<=b['height']/b['width']<=1.76))
                      and (219 if bottom_retry else 205)<=b['bottom']<=352
                      and abs(b['cx']-expected['cx'])<=13.
                      and abs(b['y']-expected['y'])<=15.
                      and .79<=b['width']/expected['width']<=1.24
                      and (-25. if original['clipped'] else -13.)
                          <=b['bottom']-expected['bottom']
                          <=(40. if original['clipped'] else 13.)]
                if bottom_retry:
                    last.update(expected=expected,matches=len(hits),candidates=rows)
                return hits[0] if len(hits)==1 else None
            try:
                f,a,b=self.measured_view('pick_px.near',observe,(3.,3.),timeout=2.,
                                  required_frames=WAREHOUSE_PICK_TRACKING_FRAMES if bottom_retry else 3)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                if bottom_retry:
                    self.emit('warehouse_bottom_retry_miss',tilt_tick=tilt,bottom_range_px=[219,352],
                              center_limit_px=13,top_limit_px=15,width_ratio=[.79,1.24],
                              width_range_px=[65,166],height_ratio=[.68,1.76],bottom_delta_px=[-25,40],
                              required_frames=WAREHOUSE_PICK_TRACKING_FRAMES,**last)
                continue
            self.emit('near_bottom_visible',tilt_tick=tilt,bottom_px=b['bottom'],
                      image=self.capture('near-floor-{}'.format(self.sequence),f))
            return f,a,dict(b,near_tilt=tilt)
        if bottom_retry:
            raise Stop('NEAR_NOT_FRAMED','카메라를 내린 뒤 같은 큐브의 밑변을 연속 두 장에서 확인하지 못했습니다.',
                       details=dict(initial_tilt=q0[4],attempted_tilts=sorted(attempted),
                                    initial_box=original,bottom_range_px=[219,352],max_tilt_tick=646))
        raise Stop('NEAR_NOT_FRAMED','카메라를 내려도 같은 큐브의 밑면이 다 보이지 않습니다.')

    def same_floor(self,a,target):
        box=target['box']
        if not box.get('rim_supported') or box.get('occluded'):
            return super().same_floor(a,target)
        ref=target.get('metric_view_reference')
        if ref is None or not ref.unchanged(a):
            return None
        edge=self.near_floor_edge(a,box,ref.tilt)
        return box if edge is not None and abs(edge[1]-box['bottom'])<=7. else None

    def same_warehouse_tracking_target(self,prior,box):
        if not (prior.get('occluded') or box.get('occluded')):
            return super().same_warehouse_tracking_target(prior,box)
        # An occluder can move the visible bottom without moving the cube.
        # Track the still-visible top and width instead of that artificial edge.
        return (abs(box['cx']-prior['cx'])<=56 and abs(box['y']-prior['y'])<=15
                and .74<=box['width']/prior['width']<=1.29)

    def _current_warehouse_geometry(self,frame,q,tilt):
        saved=getattr(self,'warehouse_scan_reference',None)
        if saved is not None and q is not None and max(abs(a-b) for a,b in zip(q,saved[0]))<=2:
            left,right=vis.warehouse_side_support(frame,saved[1])
            if max(left,right)>=.53:
                return saved[1]
        return vis.warehouse(frame,self.wref,camera=self.cfg['camera'],tilt=tilt)

    def _warehouse_observation(self,frame,excluded=(),allow_partial=False,*,initial=False):
        q=self.q() if getattr(self,'bus',None) is not None else None
        tilt=q[4] if q is not None else self.p['warehouse_tilt']
        # Use the confirmed floor outline for the first colour search. A
        # chassis pulse clears this reference and a new view needs a new fit.
        saved=getattr(self,'warehouse_scan_reference',None)
        if initial and saved is not None and q is not None and max(abs(a-b) for a,b in zip(q,saved[0]))<=2:
            geom=saved[1]
        else:
            geom=self._current_warehouse_geometry(frame,q,tilt)
        if geom is None or (not geom[2] and not allow_partial):
            return None
        first,seen=select_candidate(frame,geom,excluded,prefer_framed=True)
        if initial and seen and geom[2] and (first is None or first['bottom']>=frame.shape[0]-2):
            # The detector can alternate between "unresolved" and two parts
            # on the same bottom crop. The unsplit color region is only a
            # camera tracking hint, never a grasp or chassis target.
            h,w=frame.shape[:2]
            crops=[b for b in vis.warehouse_objects(frame,geom)
                   if b['bottom']>=h-2 and b['x']>2 and b['x']+b['width']<w-2
                   and (first is None or abs(b['cx']-first['cx'])<=13.)]
            if len(crops)==1:
                b=crops[0]
                return dict(cx=b['cx'],bottom=b['bottom'],target=None,seen=seen,
                            bottom_crop=b,stability_coordinates=(b['cx'],b['y']))
        if first is None and seen and geom[2]:
            candidates=[]
            for box in vis.warehouse_objects(frame,geom,instances=True):
                if any(abs(box['cx']-old['cx'])<30. and abs(box['bottom']-old['bottom'])<26. for old in excluded):
                    continue
                if (208<=box['bottom']<219 and vis.warehouse_pick_centered(box['cx']) and
                        not any(box.get(k) for k in ('clipped','partitioned','occluded','unresolved'))):
                    try:
                        far_pick_reach(self.p,box,self.cfg['camera'],tilt)
                    except Stop:
                        pass
                    else:
                        return dict(cx=box['cx'],bottom=box['bottom'],target=box,seen=seen)
                expected=warehouse_alignment_entry(frame,geom,box,self.cfg['camera'],tilt)
                if expected is not None:
                    candidates.append(dict(box,alignment_only=True,expected_centered_bottom=expected))
            if candidates:
                first=max(candidates,key=lambda box:box['expected_centered_bottom'])
        return dict(cx=first['cx'] if first else 0.,bottom=first['bottom'] if first else 0.,
                    target=first,seen=seen)

    def warehouse_range_alignment_possible(self,frame,box):
        q=self.guard(force=True)
        if (self.held is not None or not self.empty_ready_at_height(q)
                or not (945<=q[0]<=982 or self.at_warehouse_pick_pan(q[0]))
                or not 465<=q[3]<=481):
            return False
        geom=self._current_warehouse_geometry(frame,q,q[4])
        return warehouse_alignment_entry(frame,geom,box,self.cfg['camera'],q[4],tracking=True) is not None

    def pulse(self,*args,**kwargs):
        # A floor registration is valid only while the chassis stays still.
        self.warehouse_scan_reference=None
        self._clear_bay_alignment()
        return super().pulse(*args,**kwargs)

    def turn_elbow_limit(self):
        return TRANSPORT_TURN_ELBOW_MAX_TICK

    def restore_empty_return(self,q):
        # Do not move the base or pan to correct an arm that has sagged.
        if (self.held is not None or not isinstance(self.region,Slot) or not 20<=q[0]<=78
                or not self.empty_resample_jaw(q) or self.empty_ready_at_height(q)
                or not empty_ready_in_band(*q[1:3])
                or not self.warehouse_correction_path_clear(q[1:3],tuple(self.p['high']))):
            return q
        if self.cancel.is_set():
            raise InterruptedError('빈 팔 높이 보정 전 정지 요청')
        self.emit('empty_return_recover',pose=q,actual_mm=self.measured_tip(q[1:3]),
                  failed_checks=self.travel_failures(q,False))
        self.hold_empty_warehouse_ready(q,'before_return',recenter=True)
        return self.guard(force=True)

    def restore_loaded_clearance(self,q,phase):
        turning=phase in ('turn','direct_turn')
        # Once the measured sweep is clear, do not chase the nominal lift
        # endpoint again. It was already commanded on the way up.
        if self.held is None or self.travel_ready(q,turn=turning):
            return q
        # Only correct a measured shortfall at rest in the checked upper lane.
        # A misread or a low pickup must never start a long unsupervised sweep.
        q=self.check_hold()
        failures=self.travel_failures(q,True,turn=turning)
        if not failures or set(failures)-{'height_mm'}:
            return q
        x,z=self.measured_tip(q[1:3])
        if z<EMPTY_CORRECTION_MIN_MM or self.road_margin(z,True)<=0:
            return q
        target=tuple(self.p['high'])
        if not self.warehouse_correction_path_clear(q[1:3],target):
            return q
        # Check both extreme asynchronous orders, not just the ideal diagonal.
        corners=((q[1],target[1]),(target[0],q[2]))
        if any(self.road_margin(self.measured_tip(a)[1],True)<=0 for a in corners):
            return q
        self.emit('carry_clearance_recover',phase=phase,pose=q,actual_mm=(x,z),
                  target=target,failed_checks=failures)
        def fixed(p):
            if max(abs(p[j]-q[j]) for j in (0,3,4))>2 or self.road_margin(self.measured_tip(p[1:3])[1],True)<=0:
                raise Stop('ARM_TRACKING','높이 보정 중 집게나 고정 축이 움직였거나 벽 여유가 부족합니다.',
                           details=dict(origin=q,pose=p,limit_ticks=2))
        self._verified_pre_pan_lift=bool(turning and self.held.get('lift_proven'))
        try:
            self.arm(target,(118.,139.),(EMPTY_CORRECTION_MIN_MM,134.),gripped=True,
                     transport_raise=True,monitor=fixed,
                     finish_at_feedback=lambda p:self.travel_ready(p,turn=turning))
        except Stop as error:
            if not turning or error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                raise
            # A missed fine adjustment isn't a failed pickup. Verify the
            # actual sweep envelope below, with both arm motors at rest.
            self.emit('warehouse_single_rise_recheck',pose=self.check_hold(),reason=error.code)
        finally:
            self._verified_pre_pan_lift=False
        actual=self.check_hold()
        fixed(actual)
        if not self.travel_ready(actual,turn=turning):
            raise Stop('TRAVEL_HEIGHT','보정 후 큐브 통과 여유가 부족합니다.',
                       details=dict(phase=phase,pose=actual,failed_checks=self.travel_failures(actual,True,turn=turning)))
        return actual

    def _empty_warehouse_pulse(self,q,left,holding):
        return (not left and not holding and self.held is None and self.region=='warehouse'
                and 925<=q[0]<=984 and 608<=q[4]<=647 and empty_ready_in_band(*q[1:3])
                and 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                and 464<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK)

    def pulse_travel_band(self,q,*,left,holding):
        if self._empty_warehouse_pulse(q,left,holding) and self.empty_ready_at_height(q):
            return EMPTY_READY_BAND
        return TRAVEL_BAND

    def prepare_pulse_pose(self,q,*,left,holding):
        if holding:
            return self.restore_loaded_clearance(q,'drive')
        if left:
            return self.restore_empty_return(q)
        if not self._empty_warehouse_pulse(q,left,holding) or self.empty_ready_at_height(q):
            return q
        phase='before_warehouse_pulse'
        self.emit('warehouse_pre_pulse_recenter',phase=phase,pose=q,travel_band=EMPTY_READY_BAND)
        # A larger shoulder tick lowers the tip. Restore clearance with the
        # chassis stationary before the normal four-sample hold check.
        high=tuple(self.p['high'])
        if not self.warehouse_correction_path_clear(q[1:3],high):
            x,z=tip(self.model,q[1:3])
            def check_empty(p):
                if (not self._empty_warehouse_pulse(p,left,holding)
                        or max(abs(p[j]-q[j]) for j in (0,3,4))>2):
                    raise Stop('ARM_TRACKING','차체 정렬 전 빈 팔을 올리는 동안 자세가 바뀌었습니다.',
                               details=dict(pose=p,origin=q,travel_band=EMPTY_READY_BAND,limit_ticks=2))
            self.emit('warehouse_pre_pulse_raise',pose=q,height_mm=z,minimum_height_mm=EMPTY_READY_MIN_MM,radial_mm=x)
            self.arm(high,(x-5.,139.),(z-1.5,134.),empty_recovery=True,
                     monitor=check_empty,finish_at_feedback=lambda p:self.near_empty_warehouse_ready(p)
                     and self._warehouse_hold_clearance(p[1:3]))
            actual=self.guard(force=True)
            check_empty(actual)
            q=actual
        ready=self.hold_empty_warehouse_ready(q,phase)
        if self.empty_ready_at_height(ready):
            self.emit('warehouse_pre_pulse_recovered',phase=phase,before=q,pose=ready,travel_band=EMPTY_READY_BAND)
        return ready

    def _reacquire_at_warehouse_pick_pan(self,first):
        """Turn with the base stopped, then associate the cube from fresh images."""
        target=self.p['warehouse_pick_pan']
        origin=self.guard(force=True)
        checks=(self.region=='warehouse' and self.held is None and 933<=target<=984
                and 925<=origin[0]<=984 and 608<=origin[4]<=647
                and self.empty_ready_at_height(origin)
                and 465<=origin[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                and 464<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK)
        if not checks:
            raise Stop('WAREHOUSE_PICK_PAN_UNCONFIRMED','집기 각도로 돌리기 전 빈 팔 자세가 확인되지 않았습니다.',
                       details=dict(pose=origin,target_pan=target,travel_band=EMPTY_READY_BAND))
        self.warehouse_scan_reference=None
        self.verified_warehouse_face_pan=None
        if abs(origin[0]-target)>4:
            self.axis(1,target)
        actual=self.guard(force=True)
        if not self.at_warehouse_pick_pan(actual[0]) or max(abs(a-b) for a,b in zip(origin[1:],actual[1:]))>2:
            raise Stop('WAREHOUSE_PICK_PAN_UNCONFIRMED','회전축이 집기 각도에 도달했는지 확인하지 못했습니다.',
                       details=dict(start=origin,pose=actual,target_pan=target,pan_limit_ticks=5,
                                    fixed_axis_limit_ticks=2))
        camera=self.cfg['camera']
        try:
            predicted=projected_warehouse_pan_floor(first,camera,actual[4],origin[0],actual[0])
        except (ValueError,cv2.error) as error:
            raise Stop('WAREHOUSE_PICK_PAN_TARGET_LOST','회전 뒤 같은 큐브를 찾을 위치를 계산하지 못했습니다.',
                       details=dict(start=origin,pose=actual,old_target_px=[first['cx'],first['bottom']])) from error

        diagnostics={}
        window=(30.,23.) if first.get('occluded') or first['clipped'] else (24.,17.)
        self.emit('warehouse_pick_pan_recheck',start=origin,pose=actual,target_pan=target,
                  old_target_px=[first['cx'],first['bottom']],predicted_target_px=predicted.tolist(),
                  search_window_px=window)

        def same(frame):
            if max(abs(a-b) for a,b in zip(self.q(),actual))>2:
                return None
            matches=[box for box in self.warehouse_tracking_boxes(frame)
                     if abs(box['cx']-predicted[0])<=window[0]
                     and abs(box['bottom']-min(360.,predicted[1]))<=window[1]
                     and .69<=box['width']/first['width']<=1.43]
            return matches[0] if len(matches)==1 else None

        try:
            _,frame,box=self.measured_view('pick_px.pan',same,(3.,3.),timeout=3.2,required_frames=2,diagnostics=diagnostics)
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            raise Stop('WAREHOUSE_PICK_PAN_TARGET_LOST','집기 각도에서 같은 큐브를 새 영상 두 장으로 확인하지 못했습니다.',
                       details=dict(pose=actual,target_pan=target,predicted_target_px=predicted.tolist(),
                                    search_window_px=window,**error.details)) from error
        yaw=vis.warehouse_yaw(frame,box,camera,actual[4])
        self.emit('warehouse_pick_pan_target_verified',pose=actual,target_pan=target,
                  target_px=[box['cx'],box['bottom']],yaw_deg=yaw)
        if first.get('alignment_only') or box['bottom']<219:
            geom=self._current_warehouse_geometry(frame,actual,actual[4])
            expected=warehouse_alignment_entry(frame,geom,box,camera,actual[4],tracking=True)
            if expected is not None:
                box=dict(box,alignment_only=True,expected_centered_bottom=expected)
        return box

    def _align_warehouse_candidate(self,first):
        near_tilt=first.get('near_tilt')
        if getattr(self,'use_warehouse_pick_pan',False) and self.p.get('warehouse_pick_pan') is not None:
            first=self._reacquire_at_warehouse_pick_pan(first)
        if first.get('alignment_only'):
            self.emit('warehouse_range_alignment',target_px=[first['cx'],first['bottom']],
                      expected_centered_bottom=round(first['expected_centered_bottom'],1))
        f,a,box=self.align_pick(initial=first)
        # Pan and wheel tracking return new boxes. Never interpret a close
        # view as an overview pixel distance after aligning the chassis.
        if near_tilt is not None and 'near_tilt' not in box:
            actual=self.guard(force=True)[4]
            if abs(actual-near_tilt)>2:
                raise Stop('NEAR_TILT','차체 정렬 중 근거리 카메라 기울기가 바뀌었습니다.',
                           details=dict(confirmed_tilt=near_tilt,actual_tilt=actual,tolerance_ticks=2))
            box=dict(box,near_tilt=actual)
        try:
            return self._measure_aligned_warehouse_cube(f,a,box)
        except Stop as error:
            if not hasattr(error,'aligned_box'):
                error.aligned_box=box
            raise

    def warehouse_approach_error_px(self,frame,box,raw_error):
        """Project the rear bias for wheel approach only, not for a grasp decision."""
        bias=self.p.get('warehouse_pick_rear_bias_mm',0.)
        if (not bias or self.held is not None or getattr(self,'bus',None) is None
                or getattr(frame,'shape',None)!=(360,640,3)
                or any(box.get(k) for k in ('clipped','partitioned','occluded','unresolved'))):
            return raw_error
        q=self.q()
        if not self.empty_ready_at_height(q) or not (925<=q[0]<=984 and 612<=q[4]<=646):
            return raw_error
        camera=self.cfg['camera']
        geom=self._current_warehouse_geometry(frame,q,q[4])
        anchors=warehouse_travel_anchors(frame,geom,camera,q[4])
        if anchors is None:
            return raw_error
        rear_axis=anchors[1]-anchors[0]
        rear_axis/=np.linalg.norm(rear_axis)
        try:
            point=vis.warehouse_planar_points([[box['cx'],box['bottom']]],camera,q[4])[0]
            rays=np.c_[np.vstack((point,point+bias*rear_axis)),[86.81,86.81]]@vis.warehouse_basis(q[4]).T
            k,d=(np.asarray(camera[key],float) for key in ('intrinsics','distortion'))
            px=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
            shift=float(px[1,0]-px[0,0])
        except (ValueError,KeyError,cv2.error):
            return raw_error
        if not 0.<shift<=36.:
            return raw_error
        biased=raw_error-shift
        # Near the measured center, the estimate can disagree with the
        # actual correction direction. Keep a short real-centering step;
        # a bias is never permission to reverse an otherwise centered cube.
        error=(biased if biased*raw_error>0 and abs(biased)>=6.
               else math.copysign(min(10.,abs(raw_error)),raw_error))
        self.emit('warehouse_pick_rear_bias_applied',phase='approach',bias_mm=bias,
                  projected_shift_px=round(shift,2),raw_error_px=round(raw_error,2),
                  corrected_error_px=round(biased,2),command_error_px=round(error,2))
        return error

    def _green_warehouse_reference(self,a,box,q):
        if (getattr(self,'color',None)!='green' or a is None or self.held is not None
                or self.region!='warehouse' or not self.at_warehouse_pick_pan(q[0])
                or not self.p.get('warehouse_use_metric_midface') or not vis.warehouse_pick_centered(box['cx'])):
            return None
        from warehouse_midface import green_outline_reference
        ref=green_outline_reference(a,box,self.cfg['camera'],q[4])
        if ref is not None:
            self.emit('warehouse_green_outline',target_px=[box['cx'],box['bottom']],
                      tilt_tick=q[4],yaw_deg=ref.fit['yaw_deg'],yaw_estimated=ref.fit['yaw_estimated'],
                      rear_top_required=False)
        return ref

    def _measure_aligned_warehouse_cube(self,f,a,box):
        if box.get('partitioned'):
            # A severed color mask is sufficient to follow a cube while the
            # arm is raised. Obtain a real top and floor edge before planning.
            try:
                measured,ref=self.read_pick_from_new_tilt(dict(box=box,frame=f,pic=a),overlap=True)
            except RaisedFaceCorrection as correction:
                f,a,box=self._turn_raised_front_rim(correction)
                measured,ref=self.read_pick_from_new_tilt(dict(box=box,frame=f,pic=a),
                                                        overlap=True,allow_turn=False)
            measured['metric_view_reference']=ref
            return measured
        if getattr(self,'use_warehouse_pick_pan',False):
            q=self.guard(force=True)
            if not self.at_warehouse_pick_pan(q[0]):
                raise Stop('WAREHOUSE_PICK_PAN_UNCONFIRMED','차체 정렬 후 집기 회전축이 목표를 벗어났습니다.',
                           details=dict(pose=q,target_pan=self.p['warehouse_pick_pan'],pan_limit_ticks=5))
            if self.p.get('warehouse_use_metric_midface') and a is not None:
                camera=self.cfg['camera']
                green=self._green_warehouse_reference(a,box,q)
                if green is not None:
                    return dict(box=box,frame=f,pic=a,metric_view_reference=green)
                ref=anchored_floor_reference(a,box,camera,q[4],angled=True)
                if ref is None and not any(box.get(k) for k in ('clipped','unresolved','occluded','rim_supported')):
                    yaw=vis.warehouse_yaw(a,box,camera,q[4])
                    if yaw is not None and abs(yaw)>15.:
                        # Re-measure the aligned target here. A noisy edge does
                        # not invalidate the warehouse or require another pan.
                        def reread(pic):
                            current=self.q()
                            if not self.at_warehouse_pick_pan(current[0]) or max(abs(x-y) for x,y in zip(current,q))>2:
                                return None
                            rows=[b for b in self.warehouse_tracking_boxes(pic)
                                  if vis.warehouse_pick_centered(b['cx']) and (same_pick_footprint(box,b) or
                                  abs(b['cx']-box['cx'])<=4. and abs(b['bottom']-box['bottom'])<=4.
                                  and abs(b['width']-box['width'])<=6.)]
                            if len(rows)!=1:
                                return None
                            measured=anchored_floor_reference(pic,rows[0],camera,current[4],angled=True)
                            if measured is None or abs(measured.fit['yaw_deg']-yaw)>4.:
                                return None
                            return dict(cx=rows[0]['cx'],bottom=rows[0]['bottom'],box=rows[0],ref=measured)
                        try:
                            f,a,sample=self.measured_view('pick_px.angled',reread,(2.5,2.5),timeout=2.5,required_frames=2)
                        except Stop as error:
                            if error.code!='VISION_UNSTABLE':
                                raise
                            raise Stop('WAREHOUSE_ANGLED_REFERENCE','집기 각도에서 같은 큐브의 윗면과 밑변을 함께 확인하지 못했습니다.',
                                       details=dict(pose=q,top_deg=yaw,target_px=[box['cx'],box['bottom']],
                                                    agreement_limit_deg=4.,required_frames=2,vision=error.details)) from error
                        ref=sample['ref']
                        box=dict(ref.box,near_tilt=ref.tilt) if 'near_tilt' in box else dict(ref.box)
                if ref is not None:
                    self.emit('warehouse_angled_floor_verified',pose=q,top_deg=ref.fit['yaw_deg'],
                              floor_deg=float(np.degrees(ref.floor_edge[1])),target_px=[box['cx'],box['bottom']])
                    return dict(box=box,frame=f,pic=a,metric_view_reference=ref)
        else:
            f,a,box=self.align_taught_cube_face(f,a,box)
        if 'near_tilt' not in box:
            f,a,box=self._center_warehouse_contact_before_lowering(f,a,box)
        target=dict(box=box,frame=f,pic=a)
        if 'near_tilt' in box:
            try:
                target,ref=self.read_pick_from_new_tilt(target)
            except RaisedFaceCorrection as correction:
                f,a,box=self._turn_raised_front_rim(correction)
                if 'near_tilt' not in box:
                    q=self.q()
                    if not 631<=q[4]<=646 or box['clipped'] or box.get('partitioned'):
                        raise Stop('NEAR_NOT_FRAMED','회전 뒤 가까운 큐브의 밑면을 확인하지 못했습니다.')
                    box=dict(box,near_tilt=q[4])
                try:
                    target,ref=self.read_pick_from_new_tilt(dict(box=box,frame=f,pic=a),allow_turn=False)
                except Stop as error:
                    if not hasattr(error,'aligned_box'):
                        error.aligned_box=box
                    raise
            target['metric_view_reference']=ref
        return target

    def _center_warehouse_contact_before_lowering(self,f,a,box,reference=None):
        """Match the floor center to the measured closing axis before lowering."""
        q=self.guard(force=True)
        final_view=reference is not None
        if (self.held is not None or not self.empty_ready_at_height(q) or not 925<=q[0]<=984
                or not (611 if final_view else 612)<=q[4]<=(646 if final_view else 626)
                or not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=481
                or box['clipped'] or box.get('partitioned') or
                not (208 if final_view else 245)<=box['bottom']<=(344 if final_view else 321)):
            return f,a,box
        c=self.cfg['camera']
        tilt=q[4]
        def center(pic,b):
            if b['clipped'] or b.get('partitioned') or b.get('occluded'):
                return None
            if final_view and getattr(reference,'fit',{}).get('angled'):
                # The selected cube was already verified inside the warehouse.
                # Track it over each short pulse even if it hides a tape corner.
                pose=self.q()
                if not self.at_warehouse_pick_pan(pose[0]) or abs(reference.tilt-pose[4])>2:
                    return None
                live=anchored_floor_reference(pic,b,c,tilt,angled=True)
                if live is None or abs(live.fit['yaw_deg']-reference.fit['yaw_deg'])>4.:
                    return None
                xy,bearing=live.floor_edge
                if abs(np.degrees(bearing-reference.floor_edge[1]))>4.:
                    return None
                return xy+15.*np.array([np.sin(bearing),-np.cos(bearing)])
            g=self._current_warehouse_geometry(pic,self.q(),tilt)
            if g is None or not g[2]:
                return None
            if final_view:
                inside=[v for v in vis.warehouse_objects(pic,g,instances=True)
                        if same_pick_footprint(b,v) or abs(v['cx']-b['cx'])<=5 and abs(v['bottom']-b['bottom'])<=5]
                if len(inside)!=1 or abs(reference.tilt-tilt)>2:
                    return None
                edge=reference._floor_edge(pic,b,float(np.degrees(reference.floor_edge[1])))
                if edge is None:
                    return None
            else:
                yaw=vis.warehouse_yaw(pic,b,c,tilt)
                # Keep tracking a rotated cube when the top and floor agree.
                if yaw is None or not np.isfinite(yaw):
                    return None
                try:
                    edge=vis.warehouse_floor_front(pic,b,c,tilt,yaw,wide_yaw=True)
                except ValueError:
                    return None
                if edge is None or abs(np.degrees(edge[1])-yaw)>4.:
                    return None
            return edge[0]+15.*np.array([np.sin(edge[1]),-np.cos(edge[1])])
        point=center(a,box)
        if point is None:
            return f,a,box
        metric_centering=final_view and self.p.get('warehouse_metric_reverse_alignment',False)
        lateral_limit=self.p.get('warehouse_alignment_lateral_mm',self.p.get('warehouse_side_grip_attempt',{}).get('lateral_mm',1.65))
        axis_x=self.warehouse_pick_axis(q)
        def wheel_error(p):
            return float(axis_x-p[0])
        reverse_seconds=0.
        if metric_centering:
            self.emit('warehouse_arm_axis_checked',target_px=[box['cx'],box['bottom']],
                      lateral_error_mm=round(wheel_error(point),2))
        still=0
        last_sign=getattr(self,'last_warehouse_align_sign',None)
        recent_rate=None
        pulses=0
        stop_reason='pulse_budget'
        for attempt in range(5 if final_view else 6):
            error=wheel_error(point)
            if abs(error)<=(.85 if final_view else 1.1):
                return f,a,box
            short_reverse=metric_centering and error<0.
            # In the final floor view both the same cube and its metric
            # center are verified. A large offset calls for a bounded step,
            # not the coarse-view pixel/error cutoff or a larger blind move.
            if not metric_centering and (abs(error)>6.8 or not vis.warehouse_pick_centered(box['cx'])):
                if not final_view and self.p.get('warehouse_use_metric_midface'):
                    # Leave this larger correction to the measured view
                    # used by _position_warehouse_for_grip before descent.
                    self.emit('warehouse_contact_center_deferred',lateral_error_mm=round(error,3),
                              target_px=[box['cx'],box['bottom']],pulses=pulses)
                    return f,a,box
                stop_reason='coarse_view_offset'
                break
            sign=1 if error>0. else -1
            prev=box
            reversing=last_sign is not None and sign!=last_sign
            duration=.05+.006*abs(error)
            if recent_rate is not None:
                duration=min(duration,.83*abs(error)/recent_rate)
            if reversing:
                duration=min(duration,.061)
                still=0
            else:
                duration+=.014*min(still,2)
            duration=float(np.clip(duration,.05,.095))
            # The short command may be entirely consumed by track take-up.
            # Increase it only after a measured no-motion step in the same direction.
            takeup=min(still,2) if (final_view and abs(error)>1.65 and not reversing and
                                    (recent_rate is None or still>=2)) else 0
            if takeup:
                duration=(.135,.17)[takeup-1]
            if short_reverse:
                # The camera looks sideways here. Signed displacement on
                # the measured floor, not the screen center, selects reverse.
                if reverse_seconds+duration>.32:
                    stop_reason='reverse_budget'
                    break
                reverse_seconds+=duration
                self.emit('warehouse_arm_axis_reverse',attempt=attempt+1,offset_mm=round(-error,2),
                          pulse_ms=round(1000.*duration),target_px=[prev['cx'],prev['bottom']])
            self.emit('warehouse_contact_centering',error_mm=round(error,2),attempt=attempt+1,
                      direction=sign,reverse=reversing,pulse_ms=round(1000.*duration),final_view=final_view,
                      stationary_samples=takeup)
            if takeup:
                self.pulse(sign,min(11.,3.6*abs(error)),False,precision=True,stationary_samples=takeup)
            else:
                self.pulse(sign,min(11.,3.6*abs(error)),False,precision=True,trim_duration=duration)
            pulses+=1
            def observe(pic):
                actual=self.q()
                if abs(actual[0]-q[0])>3 or abs(actual[4]-tilt)>2:
                    return None
                matches=[b for b in self.warehouse_tracking_boxes(pic)
                         if same_pick_footprint(prev,b) or
                         (-3.<=sign*(b['cx']-prev['cx'])<=19. and abs(b['bottom']-prev['bottom'])<=9.
                          and .88<=b['width']/prev['width']<=1.13)]
                if len(matches)!=1:
                    return None
                found=matches[0]
                p=center(pic,found)
                if p is not None:
                    return dict(cx=found['cx'],bottom=found['bottom'],box=found,point=p)
            try:
                f,a,obs=self.measured_view('pick_px.final_axis',observe,(3.,3.),timeout=2.5,required_frames=2)
            except Stop as error:
                if error.code=='VISION_UNSTABLE':
                    raise PickTargetLost(prev,sign) from error
                raise
            shift=float(obs['point'][0]-point[0])
            new_error=wheel_error(obs['point'])
            still=still+1 if abs(shift)<.55 else 0
            if abs(shift)>=.55:
                recent_rate=abs(shift)/duration
            self.emit('warehouse_contact_center_measured',moved_mm=round(shift,2),
                      error_mm=round(new_error,2))
            if metric_centering and sign*shift<-.55:
                self.emit('warehouse_arm_axis_reverse_no_gain' if short_reverse else
                          'warehouse_arm_axis_forward_no_gain',signed_shift_mm=round(shift,2),
                          lateral_error_mm=round(new_error,2),direction=sign)
                raise PickTargetLost(prev,sign)
            last_sign=sign
            box,point=obs['box'],obs['point']
        remaining=wheel_error(point)
        if final_view:
            # Only the residual after chassis correction. Keep the tighter
            # no-drive threshold and the independent jaw contact checks.
            lateral_limit=self.p.get('warehouse_final_alignment_residual_mm',lateral_limit)
        if abs(remaining)>lateral_limit:
            raise Stop('JAW_CENTER_NOT_VERIFIED','팔을 내리기 전에 큐브 중심을 집게 중심축에 맞추지 못했습니다.',
                       details=dict(lateral_error_mm=round(remaining,3),limit_mm=lateral_limit,pulses=pulses,
                                    reason=stop_reason,final_view=final_view))
        return f,a,box

    def recover_front_rim_pan_stall(self,start,target):
        """Use a stopped, in-sector partial turn only after measured progress."""
        self.freeze((1,))
        samples=[]
        for _ in range(3):
            actual=self.guard(force=True)
            samples.append(actual)
            self.cancel.wait(.055)
        actual=samples[-1]
        sign=1 if target>start[0] else -1
        moved=sign*(actual[0]-start[0])
        remaining=abs(target-actual[0])
        pan_goal=self.bus.read2(1,42)
        checks=dict(raised=all(self.empty_ready_at_height(q) for q in samples),
                    same_arm_and_jaw=all(max(abs(q[j]-start[j]) for j in (1,2,3,4))<=2 and
                                         465<=q[3]<=490 for q in samples),
                    stationary=all(max(abs(a-b) for a,b in zip(samples[0],q))<=2 for q in samples)
                               and abs(pan_goal-actual[0])<=2,
                    in_sector=all(933<=q[0]<=984 and min(start[0],target)-2<=q[0]<=max(start[0],target)+2
                                  for q in samples),
                    enough_progress=moved>=4 and remaining<=10)
        self.emit('warehouse_front_rim_pan_stall',start_pan=start[0],target_pan=target,
                  actual_pan=actual[0],remaining_ticks=remaining,pan_goal=pan_goal,checks=checks)
        if not all(checks.values()):
            if not checks['raised'] or not checks['same_arm_and_jaw'] or not checks['stationary']:
                raise Stop('ARM_TRACKING','좌우 회전이 멈춘 뒤 팔과 집게가 고정된 자세를 확인하지 못했습니다.')
            if not checks['in_sector']:
                raise Stop('ARM_TRACKING','좌우 회전이 확인한 창고 구간을 벗어났습니다.')
            raise Stop('CUBE_FACE_UNALIGNED',
                       f'좌우 회전 목표 {target}에 실제 {actual[0]}까지 움직여 큐브 면을 다시 맞춰야 합니다.')
        return actual

    def _turn_raised_front_rim(self,measurement):
        q=self.guard(force=True)
        if (self.region!='warehouse' or self.held is not None or
                not 957<=q[0]<=977 or not self.empty_ready_at_height(q) or not 465<=q[3]<=490
                or not 631<=q[4]<=646 or abs(q[4]-measurement.tilt)>2):
            raise Stop('CUBE_FACE_UNALIGNED','빈 팔을 올린 창고 자세에서만 방향을 보정할 수 있습니다.')
        pan=int(np.clip(q[0]+round(measurement.yaw*3.2),933,984))
        self.emit('warehouse_front_rim_turn',yaw_deg=round(measurement.yaw,1),target_pan=pan,
                  isolated=not measurement.box.get('partitioned',False))
        partial=False
        try:
            self.axis(1,pan,False)
        except RuntimeError as error:
            if str(error)!='Camera 1 stalled':
                raise
            actual=self.recover_front_rim_pan_stall(q,pan)
            partial=True
        else:
            actual=self.guard(force=True)
            if abs(actual[0]-pan)>5 or abs(actual[4]-q[4])>2:
                raise Stop('CUBE_FACE_UNALIGNED','확인된 방향으로 카메라와 팔이 함께 움직이지 않았습니다.')
        sign=1 if actual[0]<q[0] else -1
        shift_limit=min(125.,14.+4.5*abs(actual[0]-q[0])) if partial else 125.
        old=measurement.box
        def same(a):
            if partial and max(abs(x-y) for x,y in zip(self.q(),actual))>2:
                return None
            rows=[b for b in self.warehouse_tracking_boxes(a) if not b.get('occluded')
                  and 5.<=sign*(b['cx']-old['cx'])<=shift_limit
                  and abs(b['y']-old['y'])<=28. and .75<=b['width']/old['width']<=1.28]
            return rows[0] if len(rows)==1 else None
        try:
            _,_,first=self.measured_view('pick_px.rim',same,(3.,3.),timeout=3.8)
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            # Directions have changed, so the old pixels cannot identify a
            # substitute. The caller can resurvey from a stationary pose.
            raise PickTargetLost(old,None) from error
        self.verified_warehouse_face_pan=actual[0]
        if partial:
            self.emit('warehouse_front_rim_measured_pan',actual_pan=actual[0],target_pan=pan,
                      target_px=[first['cx'],first['bottom']])
        return self.align_pick(initial=first)

    def find(self, source, same=None, count=1):
        if same is not None or source!='warehouse':
            matched=super().find(source,same,count)
            if same is not None and 'metric_range_box' in same:
                matched.update(metric_range_box=same['metric_range_box'],
                               metric_range_tilt=same['metric_range_tilt'])
            return matched
        return self._align_detected_warehouse_cube(self.detect_warehouse_cube())

    def detect_warehouse_cube(self):
        # Only camera pitch may change during recognition, never the chassis.
        try:
            _,_,observed=self.measured_view('pick_px.locate',lambda a:self._warehouse_observation(a,initial=True),timeout=5.)
        except Stop as error:
            if error.code=='VISION_UNSTABLE':
                raise Stop('WAREHOUSE_BOUNDARY_UNKNOWN','창고 테두리를 확인하지 못해 색상 판정을 중단했습니다.') from error
            raise
        first=observed['target']
        crop=observed.get('bottom_crop')
        if first is None and crop is not None:
            self.emit('warehouse_bottom_clipped',color=self.color,box=crop,clip_threshold_px=358,
                      initial_tilt=self.q()[4],required_frames=WAREHOUSE_PICK_TRACKING_FRAMES)
            _,_,first=self.frame_near(crop,bottom_retry=True)
        if first is None:
            if observed['seen']:
                raise Stop('NO_REACHABLE_CUBE','창고 안에 색은 보이지만 큐브별 차체 정렬을 시작할 후보를 확인하지 못했습니다.')
            raise Stop('COLOR_NOT_FOUND','확인된 창고 안에서 선택한 색의 큐브를 찾지 못했습니다.')
        self.emit('color_found',color=self.color,target_px=[first['cx'],first['bottom']],
                  instances=observed['seen'])
        return first

    def _align_detected_warehouse_cube(self,first):
        for attempt in (1,2):
            try:
                return self._align_warehouse_candidate(first)
            except Stop as error:
                if isinstance(error,PickTargetLost):
                    pivot,direction=error.box,error.direction
                    skip=None  # A tracking failure does not disqualify the cube.
                elif error.code in ('JAW_CUBE_3D','NEAR_GEOMETRY','OUT_OF_REACH','OUT_OF_REACH_NEAR','NEAR_NOT_FRAMED'):
                    pivot,direction=getattr(error,'aligned_box',first),None
                    skip=pivot
                else:
                    raise
                if attempt==2:
                    if self.drive is not None:
                        self.drive.stop()
                    raise Stop('WAREHOUSE_REALIGN_LIMIT','다시 탐색했지만 집을 큐브의 위치를 확인하지 못했습니다.') from error
                try:
                    first=self.search_warehouse_again(pivot,direction,error.code,skip=skip,trigger_message=str(error))
                except Stop as search:
                    if search.code=='WAREHOUSE_NO_PICK_CANDIDATE' and skip is not None:
                        raise error from search
                    raise

    def search_warehouse_again(self,lost,direction,reason,skip=None,*,trigger_message=None):
        # No searching by driving. Only a stable new identification may
        # authorize the next bounded alignment pulse, including the old cube.
        candidate=[lost.get('cx'),lost.get('bottom')]
        self.emit('warehouse_resample_requested',trigger_code=reason,trigger_message=trigger_message,
                  candidate_px=candidate,direction=direction)
        if self.drive is not None:
            self.drive.stop()
        q0=self.guard(force=True)
        jaw_load=self.bus.read2(4,60)&1023
        failures=[]
        self.resample_arm_checks(q0,failures)
        self.resample_warehouse_checks(q0,failures)
        resample_range(failures,'jaw_tick','집게 실제 열림 눈금',q0[3],465,490)
        self.block_warehouse_resample('rescan_admission',reason,q0,failures,
                                      trigger_message=trigger_message,jaw_load=jaw_load,candidate_px=candidate)
        self.emit('warehouse_target_lost',reason=reason,previous=[lost['cx'],lost['bottom']],
                  direction=direction,wheel_stopped=True)
        self.cancel.wait(.22)
        self.guard(force=True)
        if q0[4]>629:
            self.axis(5,self.p['warehouse_tilt'],False)
            if skip is not None and all(k in skip for k in ('x','y','width','height')):
                prior_tilt=skip.get('near_tilt',skip.get('observation_tilt',self.p['warehouse_tilt']))
                skip=projected_tilt_box(skip,self.cfg['camera'],prior_tilt,self.q()[4])
        excluded=(skip,) if skip is not None else ()
        near_loss=(skip is None and reason=='PICK_TARGET_LOST' and
                   (lost.get('bottom',0)>=300 or q0[4]>=631))
        try:
            _,_,observed=self.measured_view('pick_px.search',lambda a:self._warehouse_observation(a,excluded,allow_partial=True),
                                     (4.,4.),timeout=4.,required_frames=WAREHOUSE_PICK_TRACKING_FRAMES)
        except Stop as error:
            if not near_loss or error.code!='VISION_UNSTABLE':
                raise
            observed=dict(target=None,seen=0)
        if observed['target'] is None and near_loss:
            observed=self._rescan_close_warehouse()
        chosen=observed['target']
        if chosen is None:
            raise Stop('WAREHOUSE_NO_PICK_CANDIDATE','정지 후 다시 탐색했지만 집기 후보를 확인하지 못했습니다.')
        self.emit('warehouse_reselected',reason=reason,color=self.color,instances=observed['seen'],
                  target_px=[chosen['cx'],chosen['bottom']],partitioned=bool(chosen.get('partitioned')))
        return chosen

    def _rescan_close_warehouse(self):
        """Find a fresh warehouse candidate after loss at the face-alignment angle."""
        self.warehouse_scan_reference=None
        self.verified_warehouse_face_pan=None
        self.axis(1,self.p['warehouse_pan'],False)
        overview=self.p['warehouse_tilt']

        def visible(frame):
            obs=self._warehouse_observation(frame)
            return obs if obs is not None and obs['target'] is not None else None

        for goal in (overview,*self.p['warehouse_near_tilts']):
            self.axis(5,goal,False)
            pose=self.guard(force=True)
            self.emit('warehouse_stationary_rescan',pan=pose[0],tilt=pose[4])
            try:
                _,_,obs=self.measured_view('pick_px.rescan',visible,(3.,3.),timeout=2.4,required_frames=WAREHOUSE_PICK_TRACKING_FRAMES)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                continue
            if goal==overview:
                return obs
            # The normal pickup planner consumes overview pixels. Match
            # the measured cube again after undoing only the camera pitch.
            b=obs['target']
            self.axis(5,overview,False)
            actual=self.guard(force=True)
            if abs(actual[0]-pose[0])>2 or abs(actual[4]-overview)>5:
                raise Stop('WAREHOUSE_CAMERA_STALLED','창고 기준 시점 복귀를 확인하지 못했습니다.')
            expected=projected_tilt_box(b,self.cfg['camera'],pose[4],actual[4])
            def same(frame):
                matches=[v for v in self.warehouse_tracking_boxes(frame)
                         if not v.get('occluded') and abs(v['cx']-expected['cx'])<=12.
                         and abs(v['y']-expected['y'])<=14.
                         and .82<=v['width']/expected['width']<=1.20
                         and abs(v['bottom']-min(360.,expected['bottom']))<=15.]
                return matches[0] if len(matches)==1 else None
            try:
                _,_,box=self.measured_view('pick_px.overview',same,(3.,3.),timeout=2.4,required_frames=WAREHOUSE_PICK_TRACKING_FRAMES)
                return dict(target=box,seen=obs['seen'])
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
        self.axis(5,overview,False)
        return dict(target=None,seen=0)

    def plan_pick(self, source, target, retry=False):
        try:
            return self._plan_candidate(source,target,retry)
        except Stop as error:
            if (source!='warehouse' or retry or error.code not in
                    ('OUT_OF_REACH','OUT_OF_REACH_NEAR','FAR_CUBE_POSE','CUBE_FACE_UNALIGNED','JAW_CUBE_3D')):
                raise
            box=getattr(error,'aligned_box',target['box'])
            try:
                other=self.search_warehouse_again(box,None,error.code,skip=box,trigger_message=str(error))
            except Stop as search:
                if search.code=='WAREHOUSE_NO_PICK_CANDIDATE':
                    raise error from search
                raise
            new_target=self._align_warehouse_candidate(other)
            plan=self._plan_candidate(source,new_target)
            target.clear()
            target.update(new_target)
            plan['target']=target
            return plan

    def _plan_candidate(self, source, target, retry=False):
        if (source=='warehouse' and getattr(self,'color',None)=='green'
                and target.get('metric_view_reference') is None):
            green=self._green_warehouse_reference(target.get('pic'),target['box'],self.q())
            if green is not None:
                target['metric_view_reference']=green
        if (source=='warehouse' and self.p.get('warehouse_use_metric_midface') and
                target.get('metric_view_reference') is None and 'near_tilt' not in target['box']):
            q=self.q()
            if 925<=q[0]<=984 and self.empty_ready_at_height(q) and 465<=q[3]<=490 and self.held is None:
                shot=target.get('pic')
                if shot is not None:
                    box=target['box']
                    camera=self.cfg['camera']
                    def proof(a,b):
                        measured=isolated_face_landmarks(a,b,camera,q[4])
                        if measured is not None and abs(measured[1]['yaw_deg'])>9.:
                            try:
                                return FloorReference(a,b,*measured,q[4],camera=camera)
                            except ValueError:
                                return None
                    ref=proof(shot,box)
                    visual_yaw=vis.warehouse_yaw(shot,box,camera,q[4])
                    if (ref is None and visual_yaw is not None and 12.<=abs(visual_yaw)<=21.
                            and 245<=box['bottom']<=315 and not (box['clipped'] or box.get('partitioned'))):
                        # Allow a briefly noisy corner to resolve in another
                        # stationary frame without rejecting the only cube.
                        def observe(a):
                            if max(abs(t-s) for t,s in zip(self.q(),q))>2:
                                return None
                            rows=[b for b in self.warehouse_tracking_boxes(a)
                                  if same_pick_footprint(box,b) or (abs(b['cx']-box['cx'])<=4.
                                  and abs(b['bottom']-box['bottom'])<=4. and abs(b['width']-box['width'])<=5)]
                            if len(rows)!=1:
                                return None
                            current=proof(a,rows[0])
                            return dict(cx=rows[0]['cx'],bottom=rows[0]['bottom'],box=rows[0],ref=current) if current else None
                        try:
                            _,reframed,found=self.measured_view('pick_px.top',observe,(2.5,2.5),timeout=1.8)
                        except Stop as error:
                            if error.code!='VISION_UNSTABLE':
                                raise
                        else:
                            ref=found['ref']
                            target.update(pic=reframed,box=ref.box)
                    if ref is not None:
                        target['metric_view_reference']=ref
        b=target['box']
        if (source=='warehouse' and self.p.get('warehouse_use_metric_midface') and
                'metric_range_box' not in target and 'near_tilt' not in b and
                208<=b['bottom']<245 and target.get('metric_view_reference') is None):
            q=self.guard(force=True)
            camera=self.cfg['camera']
            def floor_pose(pic):
                if max(abs(v-w) for v,w in zip(self.q(),q))>2:
                    return None
                rows=[v for v in self.warehouse_tracking_boxes(pic) if not v.get('partitioned')
                      and not v['clipped'] and (same_pick_footprint(b,v) or
                      abs(v['cx']-b['cx'])<=3. and abs(v['bottom']-b['bottom'])<=3.)]
                if len(rows)!=1:
                    return None
                box=rows[0]
                fit=contour_landmarks(pic,box,camera,q[4])
                if not fit or abs(fit[1]['yaw_deg'])>vis.WAREHOUSE_CUBE_YAW_MAX_DEG:
                    return None
                try:
                    ref=FloorReference(pic,box,*fit,q[4],camera=camera)
                except ValueError:
                    return None
                if ref.floor_edge is None or abs(np.degrees(ref.floor_edge[1])-fit[1]['yaw_deg'])>4.:
                    return None
                return dict(cx=box['cx'],bottom=box['bottom'],box=box,ref=ref)
            try:
                f,pic,sample=self.measured_view('pick_px.floor',floor_pose,(2.5,2.5),timeout=3.3)
            except Stop as err:
                if err.code!='VISION_UNSTABLE':
                    raise
            else:
                target.update(pic=pic,frame=f,box=sample['box'],metric_view_reference=sample['ref'])
        plan=self._plan_from_pick_view(source,target,retry=retry)
        if source!='warehouse' or not self.p.get('warehouse_use_metric_midface'):
            return plan
        ready=target.get('metric_view_reference')
        if ready is not None and abs(self.q()[4]-ready.tilt)<=2:
            plan['metric_midface_reference']=ready
            if ready.fit.get('isolated_faces'):
                self.emit('warehouse_isolated_faces_verified',tilt_tick=ready.tilt,
                          yaw_deg=round(ready.fit['yaw_deg'],1),reprojection_px=round(ready.fit['rms_px'],2))
            return plan
        try:
            ref=self.metric_grip_reference(target)
            plan['metric_midface_reference']=ref
            target['metric_view_reference']=ref
            self.emit('warehouse_metric_reference',tilt_tick=ref.tilt,fit=ref.fit,box=ref.box)
            return plan
        except Stop as e:
            if e.code!='JAW_CUBE_3D':
                raise
        if plan.get('far'):
            q=self.q()
            box=target['box']
            fit=contour_landmarks(target['pic'],box,self.cfg['camera'],q[4])
            if fit is not None and abs(fit[1]['yaw_deg']-plan['midface_yaw'])<=4.:
                try:
                    ref=FloorReference(target['pic'],box,*fit,q[4],camera=self.cfg['camera'])
                except ValueError:
                    pass
                else:
                    if ref.floor_edge is not None:
                        target['metric_view_reference']=ref
                        plan['metric_midface_reference']=ref
                        self.emit('warehouse_far_contour_verified',tilt_tick=q[4],rms_px=fit[1]['rms_px'])
                        return plan
        if not plan.get('far') and 'near_tilt' not in target['box'] and target.get('pic') is not None:
            current=self.q()[4]
            ref=anchored_floor_reference(target['pic'],target['box'],self.cfg['camera'],current)
            if ref is not None:
                target['metric_view_reference']=ref
                plan['metric_midface_reference']=ref
                self.emit('warehouse_floor_only_reference',tilt_tick=current,yaw_deg=round(ref.fit['yaw_deg'],1))
                return plan
        origin=target['box']
        revised,ref=self.read_pick_from_new_tilt(target)
        # Preserve the pre-scan floor-distance measurement for nominal and
        # far pickups. The new pixel row is from a different camera angle.
        # For a calibrated near pickup, recheck range at its new live angle.
        if 'near_tilt' in origin:
            plan=super().plan_pick(source,revised,retry)
        else:
            revised.update(metric_range_box=target.get('metric_range_box',origin),
                           metric_range_tilt=target.get('metric_range_tilt',revised['scan_origin_tilt']))
        target.update(revised)
        plan.update(target=target,metric_midface_reference=ref)
        return plan

    def pick(self,plan):
        try:
            self._position_warehouse_for_grip(plan)
        except PickTargetLost as lost:
            first=self.search_warehouse_again(lost.box,lost.direction,lost.code,trigger_message=str(lost))
            target=self._align_warehouse_candidate(first)
            fresh_plan=self.plan_pick('warehouse',target)
            self._position_warehouse_for_grip(fresh_plan)
            plan.clear()
            plan.update(fresh_plan)
        if plan.get('source')=='warehouse' and self.p.get('warehouse_use_metric_midface'):
            plan['warehouse_wide_approach']=True
        try:
            return super().pick(plan)
        except JawLateralTrim as error:
            # Do not raise, drive and descend again after the API's one approach.
            if getattr(self,'use_warehouse_pick_pan',False):
                raise
            ref=plan.get('metric_midface_reference')
            if (self.held is not None or plan['source']!='warehouse' or plan.get('far')
                    or getattr(ref,'floor_edge',None) is None):
                raise
            if error.near_base_realign:
                return self._realign_near_open_pick(plan,ref,error.mm)
            if 'near_tilt' in plan['target']['box']:
                raise
            return self._realign_open_pick(plan,ref,error.mm)

    def _shorten_far_warehouse_reach(self,f,a,box,ref,radial):
        """Search the straight driving line with the arm raised and empty."""
        fixed=self.guard(force=True)
        tilt=fixed[4]
        if (self.region!='warehouse' or self.held is not None or
                not self.empty_ready_at_height(fixed) or not (955<=fixed[0]<=975 or self.at_warehouse_pick_pan(fixed[0])) or
                not 612<=tilt<=626 or abs(tilt-ref.tilt)>1 or
                not self.empty_resample_jaw(fixed) or not 174.<=radial<=197.):
            return f,a,box
        camera=self.cfg['camera']
        try:
            marks=self.p['pickup_bands'][:2]
            xy=vis.warehouse_planar_points([[331.,r[0]] for r in marks],camera,tilt)
            scale=float((marks[0][1]-marks[1][1])/(xy[1,1]-xy[0,1])) if abs(xy[1,1]-xy[0,1])>1. else 0.
        except (ValueError,TypeError,KeyError,cv2.error):
            return f,a,box
        yaw=float(np.degrees(ref.floor_edge[1]))

        def observe(pic,prior,sign=None):
            q=self.q()
            if max(abs(v-w) for v,w in zip(q,fixed))>2 or not self.empty_ready_at_height(q):
                return None
            geom=self._current_warehouse_geometry(pic,q,tilt)
            anchors=warehouse_travel_anchors(pic,geom,camera,tilt)
            if anchors is None:
                return None
            choices=[b for b in vis.warehouse_objects(pic,geom,instances=True)
                     if not any(b.get(k) for k in ('clipped','occluded','partitioned','unresolved'))
                     and (same_pick_footprint(prior,b) or .87<=b['width']/prior['width']<=1.15
                     and abs(b['bottom']-prior['bottom'])<=(16. if sign else 5.)
                     and (-3.<=sign*(b['cx']-prior['cx'])<=24. if sign else abs(b['cx']-prior['cx'])<=5.))]
            if len(choices)!=1:
                return None
            b=choices[0]
            edge=ref._floor_edge(pic,b,yaw)
            if edge is None or abs(float(np.degrees(edge[1]))-yaw)>3.:
                return None
            point=np.asarray(edge[0])+15.*np.array([np.sin(edge[1]),-np.cos(edge[1])])
            return dict(box=b,point=point,anchors=anchors,cx=b['cx'],bottom=b['bottom'],
                        stability_coordinates=[b['cx'],b['bottom'],*point,*anchors.ravel()])

        current=observe(a,box)
        if current is None:
            return f,a,box
        origin=current['point']
        axis=current['anchors'][1]-current['anchors'][0]
        axis/=np.linalg.norm(axis)
        seconds=0.
        still=0
        last_sign=None
        for attempt in range(4):
            lateral=float(current['point'][0]-self.warehouse_pick_axis(fixed))
            reach=float(radial-scale*(current['point'][1]-origin[1]))
            step=warehouse_nearest_drive_step(lateral,reach,axis,scale)
            if step is None:
                break
            travel,gain=step
            sign=1 if travel>0. else -1
            reverse=last_sign is not None and sign!=last_sign
            takeup=still==1 and not reverse
            duration= .135 if takeup else float(np.clip(.053+.006*abs(travel),.053,.10))
            if reverse:
                duration=min(duration,.062)
            if seconds+duration>.45:
                break
            q=self.guard(force=True)
            if max(abs(v-w) for v,w in zip(q,fixed))>2 or not self.empty_resample_jaw(q):
                raise Stop('BASE_TRACKING','빈 팔과 집게의 정지 자세가 바뀌어 먼 큐브 접근을 중단했습니다.')
            seconds+=duration
            prior=current['box']
            self.emit('warehouse_far_drive_step',attempt=attempt+1,direction=sign,
                      planned_mm=round(travel,2),planned_gain_mm=round(gain,2),
                      radial_mm=round(reach,2),arm_axis_error_mm=round(lateral,2),pulse_ms=round(1000.*duration))
            if takeup:
                self.pulse(sign,10.,False,precision=True,stationary_samples=1)
            else:
                self.pulse(sign,10.,False,precision=True,trim_duration=duration)
            try:
                f1,a1,got=self.measured_view('pick_px.far_drive',lambda pic:observe(pic,prior,sign),(2.8,2.8,1.6,1.6,2.,2.,2.,2.),timeout=2.5)
            except Stop as error:
                if error.code=='VISION_UNSTABLE':
                    raise PickTargetLost(prior,sign) from error
                raise
            anchors=got['anchors']-current['anchors']
            displacement=np.mean(anchors,axis=0)
            cube_shift=got['point']-current['point']
            speed=float(np.linalg.norm(displacement))
            if (np.linalg.norm(anchors[0]-anchors[1])>3.2 or np.linalg.norm(displacement-cube_shift)>3.6 or
                    sign*displacement[0]<-1. or speed>15.):
                raise PickTargetLost(prior,sign)
            if speed>=1.6:
                measured=sign*displacement/speed
                if axis@measured<.90:
                    raise PickTargetLost(prior,sign)
                axis=.55*axis+.45*measured
                axis/=np.linalg.norm(axis)
            still=still+1 if speed<.75 else 0
            f,a,box=f1,a1,got['box']
            current=got
            actual_lateral=float(current['point'][0]-self.warehouse_pick_axis(fixed))
            actual_reach=float(radial-scale*(current['point'][1]-origin[1]))
            actual_gain=float(math.hypot(lateral,reach)-math.hypot(actual_lateral,actual_reach))
            self.emit('warehouse_far_drive_measured',attempt=attempt+1,base_mm=round(speed,2),
                      radial_mm=round(actual_reach,2),radial_gain_mm=round(reach-actual_reach,2),
                      gain_mm=round(actual_gain,2),arm_axis_error_mm=round(actual_lateral,2))
            if (still>=2 or (speed>=.75 and actual_gain<-.9 and
                             abs(actual_lateral)>=abs(lateral)-.6)):
                break
            last_sign=sign
        return f,a,box

    def _realign_near_open_pick(self,plan,ref,error):
        """Close the camera-measured lateral error along the chassis driving line."""
        q=self.guard(force=True)
        if (self.region!='warehouse' or self.held is not None or plan.get('warehouse_near_base_realign_done')
                or not 0.<abs(error)<=3.2 or not 631<=q[4]<=646 or abs(q[4]-ref.tilt)>2
                or not self.empty_resample_jaw(q)):
            raise Stop('JAW_CENTER_NOT_VERIFIED','차체를 정렬하기 전에 빈 집게와 가까운 큐브 자세를 확인하지 못했습니다.')
        camera=self.cfg['camera']
        plan['warehouse_near_base_realign_done']=True
        floor_tolerance=self.p.get('warehouse_open_realign_floor_tolerance_mm',1.45)

        def same_floor(pic):
            match=ref.floor_match(pic,position_tolerance_mm=floor_tolerance)
            if match is not None:
                b,edge=match
                return dict(box=b,edge=edge,cx=b['cx'],bottom=b['bottom'])

        _,_,baseline=self.measured_view('pick_px.near_baseline',same_floor,(2.5,2.5),timeout=3.)
        self.to_high(startup=True)
        fixed=self.guard(force=True)
        if (not self.empty_ready_at_height(fixed) or not self.empty_resample_jaw(fixed)
                or max(abs(fixed[j]-q[j]) for j in (0,4))>2):
            raise Stop('BASE_TRACKING','차체를 움직이기 전에 빈 집게를 든 상태와 카메라 각도를 확인하지 못했습니다.')
        f,a,original=self.measured_view('pick_px.near_recheck',same_floor,(2.5,2.5),timeout=3.)
        tilt=fixed[4]

        def floor_marks(pic):
            geom=self._current_warehouse_geometry(pic,self.q(),tilt)
            anchors=warehouse_travel_anchors(pic,geom,camera,tilt)
            return geom,anchors

        geom,anchors=floor_marks(a)
        def same_candidate(rows,b):
            return sum(r['color']==b['color'] and (same_pick_footprint(b,r) or
                       abs(r['cx']-b['cx'])<=3. and abs(r['bottom']-b['bottom'])<=3.) for r in rows)==1

        if anchors is None or not same_candidate(vis.warehouse_objects(a,geom,instances=True),original['box']):
            # No wheel command without independent floor references. There
            # was no base movement, so the normal paired grasp can try again.
            self.emit('warehouse_near_base_realign_skipped',reason='warehouse_anchors_or_cube')
            return super().pick(plan)
        axis=anchors[1]-anchors[0]
        axis/=np.linalg.norm(axis)
        yaw=baseline['edge'][1]
        jaw_axis=np.array([np.cos(yaw),np.sin(yaw)])
        response=float(axis@jaw_axis)
        if response<.75:
            self.emit('warehouse_near_base_realign_skipped',reason='unconfirmed_drive_axis')
            return super().pick(plan)
        target_projection=float(baseline['edge'][0]@jaw_axis+error)
        origin_marks=anchors
        current=original
        travelled=0.
        still=0
        previous_sign=None
        rate=None
        for attempt in range(3):
            error=target_projection-float(current['edge'][0]@jaw_axis)
            budget=5.-travelled
            if abs(error)<=1.15 or budget<=.8:
                break
            needed=error/response
            sign=1 if needed>0. else -1
            reversing=previous_sign is not None and sign!=previous_sign
            planned=min(abs(needed),budget)
            if reversing:
                still=0
            p=self.guard(force=True)
            if max(abs(v-w) for v,w in zip(p,fixed))>2 or not self.empty_resample_jaw(p):
                raise Stop('BASE_TRACKING','차체 미세 정렬 전에 팔 또는 집게 자세가 바뀌었습니다.')
            prior=current
            before=anchors
            duration=.054+.011*planned
            if rate is not None:
                duration=min(duration,.9*planned/rate)
            duration=float(np.clip(duration,.05,.061 if reversing else .087))
            takeup=still>=2 and not reversing
            self.emit('warehouse_near_base_realign_step',attempt=attempt+1,direction=sign,
                      estimated_lateral_mm=round(error,2),planned_mm=round(planned,2),
                      remaining_budget_mm=round(budget,2),reversing=reversing,
                      pulse_ms=135 if takeup else round(duration*1000.))
            opts=dict(stationary_samples=1) if takeup else dict(trim_duration=duration)
            self.pulse(sign,10.,False,precision=True,**opts)
            def observe(pic):
                if max(abs(v-w) for v,w in zip(self.q(),fixed))>2:
                    return None
                geom,marks=floor_marks(pic)
                if marks is None:
                    return None
                b=prior['box']
                candidates=[r for r in vis.warehouse_objects(pic,geom,instances=True)
                            if r['color']==b['color'] and not any(r.get(k) for k in ('clipped','occluded','partitioned','unresolved'))
                            and (same_pick_footprint(b,r) or -3.<=sign*(r['cx']-b['cx'])<=26.
                                 and abs(r['bottom']-b['bottom'])<=10. and .90<=r['width']/b['width']<=1.10)]
                if len(candidates)!=1:
                    return None
                r=candidates[0]
                edge=ref._floor_edge(pic,r,math.degrees(original['edge'][1]))
                if edge is None or abs(math.degrees(edge[1]-original['edge'][1]))>3.5:
                    return None
                return dict(box=r,edge=edge,marks=marks,cx=r['cx'],bottom=r['bottom'],
                            stability_coordinates=[r['cx'],r['bottom'],*edge[0],*marks.ravel()])
            try:
                f,a,current=self.measured_view('pick_px.near_alignment',observe,(2.5,2.5,1.15,1.15,1.7,1.7,1.7,1.7),timeout=2.7)
            except Stop as failure:
                if failure.code!='VISION_UNSTABLE':
                    raise
                raise PickTargetLost(prior['box'],sign) from failure
            anchors=current['marks']
            displacement=np.mean(anchors-before,axis=0)
            delta=current['edge'][0]-prior['edge'][0]
            step=float(displacement@axis)
            travelled+=abs(step)
            total_shift=np.mean(anchors-origin_marks,axis=0)
            if (np.linalg.norm((anchors-before)[0]-(anchors-before)[1])>2.6 or
                    np.linalg.norm(displacement-delta)>2.7 or sign*step<-.65 or travelled>7.5 or
                    np.linalg.norm(total_shift-float(total_shift@axis)*axis)>2.2):
                raise PickTargetLost(prior['box'],sign)
            if sign*step>=.65:
                rate=abs(step)/(.135 if takeup else duration)
            still=still+1 if sign*step<.65 else 0
            previous_sign=sign
            error=target_projection-float(current['edge'][0]@jaw_axis)
            self.emit('warehouse_near_base_realign_measured',attempt=attempt+1,direction=sign,
                      step_mm=round(step,2),travel_mm=round(travelled,2),estimated_lateral_mm=round(error,2))
        if abs(error)>NEAR_PAIRED_LATERAL_MM:
            raise Stop('JAW_CENTER_NOT_VERIFIED','차체를 다시 맞췄지만 집게와 큐브의 좌우 오차가 허용 범위를 벗어났습니다.',
                       details=dict(lateral_mm=error,limit_mm=NEAR_PAIRED_LATERAL_MM,travel_mm=travelled))
        box=dict(current['box'],near_tilt=tilt)
        renewed=ref.with_floor_match(box,current['edge'])
        target=dict(box=box,frame=f,pic=a,metric_view_reference=renewed)
        measure=self._centered_near_measure(plan['x'],original['edge'],current['edge'],measured_lateral=error)
        revised=super().plan_pick('warehouse',target,near_measure=measure)
        plan.clear()
        plan.update(revised,metric_midface_reference=renewed,warehouse_near_base_realign_done=True,
                    warehouse_wide_approach=True)
        return super().pick(plan)

    def _position_warehouse_for_grip(self,plan):
        """Trim the base against the grip center in the final, measured view."""
        target=plan.get('target',{})
        ref=plan.get('metric_midface_reference')
        if (plan.get('source')!='warehouse' or target.get('metric_view_reference') is None or
                getattr(ref,'floor_edge',None) is None or self.held is not None):
            return
        q=self.guard(force=True)
        if not (self.empty_ready_at_height(q) and abs(q[4]-ref.tilt)<=2 and 465<=q[3]<=481):
            return
        f,initial=self.fresh()
        match=ref.floor_match(initial)
        if match is None:
            return
        old=match[0]
        raw_center_x=float(match[1][0][0]+15.*np.sin(match[1][1]))
        axis_x=self.warehouse_pick_axis(q)
        raw_error=axis_x-raw_center_x
        lateral_limit=self.p.get('warehouse_alignment_lateral_mm',self.p.get('warehouse_side_grip_attempt',{}).get('lateral_mm',1.65))
        if plan.get('angled_grip'):
            lateral_limit=min(lateral_limit,.85)
        if not plan.get('far') and abs(raw_error)<=lateral_limit:
            self.emit('warehouse_final_axis_ready_without_drive',target_px=[old['cx'],old['bottom']],
                      lateral_error_mm=round(raw_error,3),limit_mm=lateral_limit)
            return
        a,b=initial,old
        aligned_ref=ref
        far_aligned=False
        if plan.get('far') and self.p.get('warehouse_far_chassis_approach'):
            f,a,b=self._shorten_far_warehouse_reach(f,a,b,ref,plan['x'])
            if a is not initial:
                measured=ref._floor_edge(a,b,float(np.degrees(ref.floor_edge[1])))
                if measured is None:
                    raise PickTargetLost(b,None)
                aligned_ref=ref.with_floor_match(b,measured)
                center_x=float(measured[0][0]+15.*np.sin(measured[1]))
                far_aligned=abs(center_x-axis_x)<=1.1+.001
        if not far_aligned:
            f,a,b=self._center_warehouse_contact_before_lowering(f,a,b,reference=aligned_ref)
        if a is initial:
            return
        edge=ref._floor_edge(a,b,float(np.degrees(ref.floor_edge[1])))
        if edge is None:
            raise PickTargetLost(b,None)
        revised=self._warehouse_grip_plan_from_floor_match(plan,ref,f,a,(b,edge),q[4],before=match)
        self.emit('warehouse_final_pose_replanned',target_px=[b['cx'],b['bottom']],
                  prior_radial_mm=round(plan['x'],2),radial_mm=round(revised['x'],2))
        plan.update(revised)

    def _realign_open_pick(self,plan,ref,error):
        # The narrowed probe did not close on the cube. Reopen, verify it is
        # still on the same floor, and only move the base with the arm raised.
        q=self.guard(force=True)
        if not (465<=q[3]<=481):
            raise Stop('JAW_CENTER_NOT_VERIFIED','빈 집게가 열린 상태를 확인하지 못했습니다.')
        floor_tolerance=self.p.get('warehouse_open_realign_floor_tolerance_mm',1.45)
        def on_original_floor(a):
            found=ref.floor_match(a,position_tolerance_mm=floor_tolerance)
            if found is not None:
                box,edge=found
                return dict(box=box,edge=edge,cx=box['cx'],bottom=box['bottom'])
        _,_,baseline=self.measured_view('pick_px.open_baseline',on_original_floor,(2.5,2.5),timeout=3.1,required_frames=2)
        self.to_high(startup=True)
        f,a,current=self.measured_view('pick_px.open_recheck',on_original_floor,(2.5,2.5),timeout=3.1,required_frames=2)
        stalled=0
        for it in range(4):
            if abs(error)<=1.15:
                break
            if abs(error)>3.6:
                raise Stop('JAW_CENTER_NOT_VERIFIED','한 번의 안전한 차체 보정으로 중앙을 맞출 수 없습니다.')
            sign=1 if error>0 else -1
            before=current
            self.emit('warehouse_probe_lateral_realign',attempt=it+1,error_mm=round(error,2))
            self.pulse(sign,min(11.,3.6*abs(error)),False,precision=True)
            def adjusted(pic):
                pose=self.q()
                if abs(pose[0]-q[0])>3 or abs(pose[4]-ref.tilt)>2:
                    return None
                options=[b for b in self.warehouse_tracking_boxes(pic)
                         if not (b['clipped'] or b.get('partitioned') or b.get('occluded'))
                         and -3.<=sign*(b['cx']-before['cx'])<=16.
                         and abs(b['bottom']-before['bottom'])<=6.
                         and .90<=b['width']/before['box']['width']<=1.11]
                if len(options)!=1:
                    return None
                b=options[0]
                edge=ref._floor_edge(pic,b,np.degrees(baseline['edge'][1]))
                if (edge is None or abs(edge[0][1]-before['edge'][0][1])>2.4 or
                        abs(np.degrees(edge[1]-baseline['edge'][1]))>4.):
                    return None
                return dict(box=b,edge=edge,cx=b['cx'],bottom=b['bottom'])
            f,a,current=self.measured_view('pick_px.open_adjusted',adjusted,(2.5,2.5),timeout=3.)
            delta=current['edge'][0]-before['edge'][0]
            # Convert the floor edge movement into the cube's lateral axis.
            yaw=current['edge'][1]
            moved=float(delta[0]*np.cos(yaw)+delta[1]*np.sin(yaw))
            stalled=stalled+1 if sign*moved<.20 else 0
            error-=moved
            if stalled>=2:
                break
        if abs(error)>1.6:
            raise Stop('JAW_CENTER_NOT_VERIFIED','차체를 다시 맞췄지만 양쪽 면 중앙은 확인되지 않았습니다.')
        target=plan['target']
        measured=dict(box=current['box'],frame=f,pic=a,
                      metric_view_reference=ref.with_floor_match(current['box'],current['edge']))
        if 'metric_range_box' in target:
            original=target['metric_range_box']
            original_tilt=target.get('metric_range_tilt',ref.tilt)
            before,after=projected_tilt_pixels(
                np.float64([[baseline['box']['cx'],baseline['box']['bottom']],
                            [current['box']['cx'],current['box']['bottom']]]),
                self.cfg['camera'],ref.tilt,original_tilt)
            measured.update(metric_range_box=dict(original,cx=original['cx']+after[0]-before[0],
                                                  bottom=original['bottom']+after[1]-before[1]),
                            metric_range_tilt=original_tilt)
        revised=self._plan_candidate('warehouse',measured)
        plan.clear()
        plan.update(revised)
        plan['warehouse_wide_approach']=bool(self.p.get('warehouse_use_metric_midface'))
        return super().pick(plan)

    def read_pick_from_new_tilt(self, target, overlap=False, allow_turn=True, *, recheck_yaw=False):
        if self.drive is not None:
            self.drive.stop()
        q0=self.guard(force=True)
        allow_turn=allow_turn and not self.at_warehouse_pick_pan(q0[0])
        if not (self.empty_ready_at_height(q0) and 925<=q0[0]<=984 and 608<=q0[4]<=647
                and self.held is None and vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q0[3]<=490):
            raise Stop('JAW_CUBE_3D','팔과 바퀴를 멈춘 집기 준비 자세에서만 카메라를 다시 맞출 수 있습니다.')
        old=target['box']
        near=overlap or 'near_tilt' in old
        origin_tilt=old.get('near_tilt',old.get('observation_tilt',q0[4]))
        camera=self.cfg['camera']
        attempted=set()
        # Folded arm and stationary chassis; vary only vertical camera pitch.
        goals=((None,639,646,632) if near and 631<=q0[4]<=646 else
               (639,646,632) if near else (None,639,631,646,611))
        if recheck_yaw:
            origin_tilt=q0[4]
            low=631 if near else 611
            goals=[origin_tilt+d for d in (8,-8,14,-14) if low<=origin_tilt+d<=646][:3]
            attempted.add(origin_tilt)
            previous_edge=getattr(target.get('metric_view_reference'),'floor_edge',None)
            failures=[]
        for goal in goals:
            if goal is not None and abs(self.q()[4]-goal)>4:
                try:
                    self.axis(5,goal,False)
                except WarehouseTiltMiss:
                    # The axis was frozen within bounds. Use the real angle if
                    # new, or move on to a different angle if already tried.
                    self.emit('warehouse_pick_view_tilt_short',requested=goal,actual=self.q()[4])
            q=self.guard(force=True)
            tilt=q[4]
            if (max(abs(q[j]-q0[j]) for j in (0,1,2,3))>3 or
                    not (631 if near else 611)<=tilt<=646):
                if max(abs(q[j]-q0[j]) for j in (0,1,2,3))>3:
                    raise Stop('JAW_CUBE_MOVED','카메라 각도를 바꾸는 동안 팔 또는 집게 위치가 달라졌습니다.')
                continue
            if any(abs(tilt-v)<=2 for v in attempted):
                continue
            attempted.add(tilt)
            projected=projected_tilt_box(old,camera,origin_tilt,tilt)
            misses={}
            yaw_readings={}
            last_frame=None
            def miss(reason):
                misses[reason]=misses.get(reason,0)+1
                return None
            self.emit('warehouse_pick_view_retry', tilt_tick=tilt, target_px=[old['cx'],old['bottom']])

            def observe(frame):
                nonlocal last_frame
                last_frame=frame
                actual=self.q()
                if max(abs(actual[j]-q[j]) for j in (0,1,2,3,4))>2:
                    return miss('pose_changed')
                rows=[b for b in self.warehouse_tracking_boxes(frame) if vis.warehouse_cube_in_view(b['cx'])
                      and not b['clipped'] and
                      (not b.get('partitioned') or overlap and old.get('rim_supported')
                       and not old.get('occluded') and b.get('rim_supported') and not b.get('occluded'))
                      and (min(205.,projected['bottom']-10.) if not near and old['bottom']<245 else 205.)<=b['bottom']<=352
                      and abs(b['cx']-projected['cx'])<=9.
                      and abs(b['y']-projected['y'])<=14.
                      and -13.<=b['bottom']-projected['bottom']<=(39. if old.get('occluded') or old['clipped'] else 13.)
                      and .81<=b['width']/projected['width']<=1.19]
                if len(rows)!=1:
                    return miss('same_cube_missing' if not rows else 'ambiguous_cubes')
                box=rows[0]
                if not vis.warehouse_pick_centered(box['cx']):
                    return miss('outside_pick_center')
                view=foreground_rim_image(frame,box) if box.get('rim_supported') else frame
                if view is None:
                    return miss('foreground_mask')
                fit=landmarks(view,box,camera,actual[4])
                if fit is None:
                    fit=contour_landmarks(view,box,camera,actual[4])
                if (fit is None or abs(fit[1]['yaw_deg'])>9.) and not box.get('partitioned'):
                    fit=isolated_face_landmarks(frame,box,camera,actual[4]) or fit
                if (allow_turn and near and 957<=actual[0]<=977 and
                        (fit is None or abs(fit[1]['yaw_deg'])>8.)):
                    yaw=foreground_floor_yaw(frame,view,box,camera,actual[4])
                    if yaw is not None:
                        return dict(cx=box['cx'],bottom=box['bottom'],yaw=yaw,box=box)
                if fit is not None:
                    try:
                        ref=FloorReference(frame,box,*fit,actual[4],camera=camera)
                        if near:
                            self.warehouse_near_measure(frame,box,actual[4],fit)
                    except (ValueError,Stop) as error:
                        miss(getattr(error,'code','front_features'))
                    else:
                        center=ref.fit['body_center_mm']
                        return dict(cx=center[0],bottom=center[1],ref=ref,box=box)
                if not box.get('partitioned'):
                    # A unique cube with a measured top and floor line may
                    # remain usable when the fit to all six points is noisy.
                    ref=anchored_floor_reference(frame,box,camera,actual[4])
                    if ref is not None:
                        if near:
                            try:
                                self.warehouse_near_measure(frame,box,actual[4],reference=ref)
                            except Stop as error:
                                return miss(error.code)
                        center,bearing=ref.floor_edge
                        center=center+15.*np.array([np.sin(bearing),-np.cos(bearing)])
                        return dict(cx=center[0],bottom=center[1],ref=ref,box=box)
                return miss('no_anchored_faces')

            def observe_yaw(frame):
                return verify_reframed_yaw(frame,observe(frame),camera,previous_edge,yaw_readings,miss)

            try:
                f,a,value=self.measured_view('pick.reframed_pose',observe_yaw if recheck_yaw else observe,
                                      (2.2,2.4,1.6) if recheck_yaw else (2.2,2.4),
                                      timeout=2.8,required_frames=WAREHOUSE_PICK_TRACKING_FRAMES)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':
                    raise
                if recheck_yaw:
                    window=getattr(e,'details',{}).get('vision_window',{})
                    failures.append(dict(tilt_tick=tilt,checks=misses,last_yaw=yaw_readings,
                                         reason=window.get('reason','unstable_view'),
                                         last_spread=window.get('last_window_spread')))
                if overlap:
                    evidence,_=self.fresh()
                    self.emit('overlap_view_unresolved',tilt_tick=tilt,
                              image=self.capture('overlap-view-{}-{}'.format(tilt,self.sequence),evidence))
                else:
                    evidence={}
                    if last_frame is not None and self.evidence.name.startswith('transfer-'):
                        ok,encoded=cv2.imencode('.jpg',last_frame)
                        if ok:
                            try:
                                evidence['image']=self.capture('pick-view-{}-{}'.format(tilt,self.sequence),
                                                               dict(jpeg=base64.b64encode(encoded)))
                            except OSError:
                                pass
                    self.emit('warehouse_pick_view_unresolved',tilt_tick=tilt,checks=misses,
                              projected=projected,**evidence)
                continue
            if 'yaw' in value:
                raise RaisedFaceCorrection(value['box'],tilt,value['yaw'])
            ref=value['ref']
            box=dict(value['box'])
            if near:
                box['near_tilt']=ref.tilt
            self.emit('warehouse_pick_view_verified',tilt_tick=ref.tilt,
                      method='anchored_floor' if ref.fit.get('floor_only') else 'metric_faces',
                      reprojection_px=(round(ref.fit['rms_px'],2) if 'rms_px' in ref.fit else None),
                      target_px=[box['cx'],box['bottom']])
            return dict(box=box,frame=f,pic=a,scan_origin_tilt=origin_tilt),ref
        if recheck_yaw:
            raise Stop('WAREHOUSE_YAW_UNRESOLVED','카메라 기울기를 바꾼 뒤에도 같은 큐브의 방향을 확인하지 못했습니다.',
                       details=dict(origin_tilt=origin_tilt,requested_ticks=goals,measured_ticks=sorted(attempted),
                                    target_px=[old['cx'],old['bottom']],views=failures,
                                    floor_shift_limit_mm=4.,yaw_delta_limit_deg=4.,yaw_spread_limit_deg=1.6))
        error=Stop('JAW_CUBE_3D','카메라 각도를 바꿔도 같은 큐브의 윗면과 밑면을 함께 확인하지 못했습니다.')
        error.aligned_box=dict(old,observation_tilt=origin_tilt)
        raise error

    def ensure_visible(self, high):
        if self._encoder_lift:
            self.check_hold()
            return None
        # Camera pitch is chosen for navigation until the board handoff.
        if self.loading_lift_confirmed() and (getattr(self,'_loading_navigation',False)
                                             or getattr(self,'_wall_track',None) is not None):
            self.check_hold()
            return None
        if self.floor_carry_view() or getattr(self,'_verified_pre_pan_lift',False):
            return None
        try:
            return self._observe_cargo(high)
        except Stop as error:
            track=getattr(self,'_wall_track',None)
            if (error.code=='CUBE_NOT_VISIBLE' and track is not None
                    and (high or getattr(self,'_symbol_raise_monitor',None) is not None)
                    and self.wall_grip_by_width(track.zone,'visibility_lift')):
                return None
            raise

    def _observe_cargo(self, high):
        if not high and getattr(self,'_stack_descent_active',False) and self.tracking_upper_stack():
            # The colour patch can include the supporting cube. Measure the
            # carried edge before either the patch or the generic box check.
            self.check_hold()
            return self.transport_cube_edge()
        if high and self.held and (self.held.get('verified_shoulder_lead') or self.held.get('continuous_carry_view')):
            edge=self.transport_cube_edge()
            self.note_cargo_tilt(edge,'ensure_visible')
            return edge
        if self.held is not None and self.region == self.destination and not high:
            self.check_hold()
            _, a = self.fresh()
            x0, y0, x1, y1 = self.target['face']
            # A held third-layer cube can enter from above at the floor angle.
            cap = int(np.clip(y0+32, 42, 284))
            patch = a[:cap, max(0,x0-39):min(640,x1+41)]
            h,s,v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
            mask = (((h<11)|(h>=171))&(s>=102)&(v>=53)).astype('uint8')
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            if any(62 <= w <= 165 and n >= 520 for x,y,w,k,n in stats[1:]):
                return dict(cx=(x0+x1)/2., bottom=cap)
        try:
            return super().ensure_visible(high)
        except Stop as error:
            if (error.code!='CUBE_NOT_VISIBLE' or high or self.region!='warehouse' or self.held is None
                    or self.held.get('warehouse_cargo_view_tilt') is None):
                raise
            q=self.check_hold()
            # Use the same detector immediately after a mid-rise reframe.
            # Otherwise a large cube verified twice can fail on the next arm sample.
            mid_rise=(self.warehouse_lift_view_active() and not self.travel_ready(q)
                      and abs(q[4]-self.held['warehouse_cargo_view_tilt'])<=2 and 544<=q[4]<=WAREHOUSE_LIFT_TILT_MAX)
            if mid_rise:
                x,z=tip(self.model,q[1:3])
                if not (105.<=x<=185. and self.warehouse_view_min_height()<=z<=132.):
                    raise
            elif not self.travel_ready(q) or not 544<=q[4]<=560:
                raise
            _,frame=self.fresh()
            edge=self.carry_edge_at(frame,q)
            if mid_rise and (edge is None or not 284<=edge['cx']<=385
                             or not 43<=edge['bottom']<=WAREHOUSE_CARGO_MAX_BOTTOM_PX):
                raise
            if edge is None:
                raise
            return edge

    def _warehouse_outline_sample(self,a,tilt,*,survey=False):
        quality={}
        geom=vis.warehouse(a,self.wref,camera=self.cfg['camera'],tilt=tilt,diagnostics=quality)
        if geom is None or not geom[2]:
            return None
        left,right=vis.warehouse_side_support(a,geom)
        if survey and quality.get('method')!='clipped_tape_rectangle':
            if min(left,right)<.42:
                return None
        elif max(left,right)<.53:
            return None
        anchors=geom[0]
        evidence={k:quality[k] for k in ('occluded_side','bridged_gap_px','occluder_coverage','clipped_side',
                                         'taught_width_mm','rear_support','visible_side_support') if k in quality}
        return dict(cx=float(anchors[0,0]),bottom=float(anchors[1,0]),anchors=anchors.tolist(),
                    method=quality.get('method'),geom=geom,stability_coordinates=vis.warehouse_alignment_coordinates(geom),**evidence)

    def _survey_warehouse(self,origin,*,expanded=False):
        def stationary(reference=origin):
            return self.check_warehouse_survey_pose(self.guard(force=True),reference)
        stationary()
        home=self.p['warehouse_pan']
        home_low=min(938,home-5)
        # Measured pan can settle just outside the allowed command window.
        # Keep the actual image pose for registration, never replay it as a goal.
        def survey_pan_goal(pan):
            return pan if 938<=pan<=986 else home
        def usable_survey_view(pose):
            return (home_low<=pose[0]<=982 and 612<=pose[4]<=626)
        if not 938<=origin[0]<=986:
            self.emit('warehouse_survey_pan_adjusted',actual_tick=origin[0],
                      return_target=survey_pan_goal(origin[0]),command_limits_ticks=(938,986))
            if not home_low<=origin[0]<=986:
                self.axis(1,survey_pan_goal(origin[0]),False,warehouse_survey_origin=origin)
                origin=stationary()
                if not home_low<=origin[0]<=986:
                    return None
        _,initial=self.fresh()
        camera=self.cfg['camera']
        # Two short horizontal looks and one alternate tilt. Keep the base
        # fixed. Prefer the original view if it still shows the surveyed tape.
        if expanded:
            # Mix pan and tilt inside the existing warehouse view window,
            # including separate valid pickup angles on both sides.
            poses=((origin[0],622),(max(945,origin[0]-12),622),(min(982,origin[0]+12),622),
                   (max(945,origin[0]-22),618),(min(982,origin[0]+18),618),(origin[0],626))
        else:
            poses=((max(942,origin[0]-19),origin[4]),(min(982,origin[0]+15),origin[4]),
                   (origin[0],635 if origin[4]<628 else 612))
        views=[]
        confirmed_poses=[]
        surveyed=[]
        retained_in_place=False
        def look(axis,goal,tolerance):
            if axis==1:
                goal=survey_pan_goal(goal)
            try:
                self.axis(axis,goal,False,warehouse_survey_origin=origin)
            except RuntimeError as error:
                if str(error)!=('Camera {} stalled'.format(axis)) and getattr(error,'code',None)!='WAREHOUSE_CAMERA_STALLED':
                    raise
            return abs(stationary()[axis-1]-goal)<=tolerance
        def confirm_at_view(pose,prior):
            def reobserve(a):
                if max(abs(v-w) for v,w in zip(stationary(),pose))>2:
                    return None
                seen=self._warehouse_outline_sample(a,pose[4])
                if seen is None:
                    return None
                geom=seen['geom']
                if (np.max(np.abs(geom[0]-prior[0]))>20. or
                        np.max(np.abs(geom[1]/geom[1][:,1:]-prior[1]/prior[1][:,1:]))>.20 or
                        (seen['method']!='clipped_tape_rectangle' and min(vis.warehouse_side_support(a,geom))<.42)):
                    return None
                return seen
            try:
                frame,_,observed=self.stable(reobserve,WAREHOUSE_OUTLINE_SPREAD_PX,timeout=2.6,
                                             required_frames=WAREHOUSE_BOUNDARY_FRAMES)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                self.emit('warehouse_boundary_survey_recheck_failed',pan_tick=pose[0],tilt_tick=pose[4],
                          expanded=expanded,required_frames=WAREHOUSE_BOUNDARY_FRAMES,
                          vision_window=getattr(error,'details',{}).get('vision_window'))
                return None
            evidence=self.capture('warehouse-survey-retained-{}-{}'.format(pose[0],pose[4]),frame) if frame else None
            self.emit('warehouse_boundary_survey_retained',pan_tick=pose[0],tilt_tick=pose[4],
                      original_pan_tick=origin[0],original_tilt_tick=origin[4],image=evidence,
                      expanded=expanded,required_frames=WAREHOUSE_BOUNDARY_FRAMES)
            self.warehouse_scan_reference=(pose,observed['geom'])
            if observed['method']=='clipped_tape_rectangle':
                return observed
            return dict(anchors=observed['anchors'],method='survey_retained_view',views=len(views)+1)
        try:
            for pan,tilt in poses:
                stationary()
                if not look(1,pan,5) or not look(5,tilt,5):
                    continue
                actual=stationary()
                if (abs(actual[0]-pan)>5 or abs(actual[4]-tilt)>5
                        or max(abs(actual[j]-origin[j]) for j in (0,4))<(4 if expanded else 7)
                        or any(max(abs(actual[j]-p[j]) for j in (0,4))<3 for p in surveyed)):
                    continue
                surveyed.append(actual)
                self.emit('warehouse_boundary_survey_view',pan_tick=actual[0],tilt_tick=actual[4],expanded=expanded)
                def sample_at_pose(pic):
                    if max(abs(a-b) for a,b in zip(self.guard(),actual))>2:
                        return None
                    return self._warehouse_outline_sample(pic,actual[4],survey=True)
                try:
                    frame,a,seen=self.stable(sample_at_pose,WAREHOUSE_OUTLINE_SPREAD_PX,timeout=2.6 if expanded else 1.9,
                                             required_frames=WAREHOUSE_BOUNDARY_FRAMES)
                except Stop as error:
                    if error.code=='VISION_UNSTABLE':
                        frame,pic=self.fresh()
                        evidence=self.capture('warehouse-survey-unresolved-{}-{}'.format(actual[0],actual[4]),frame) if frame else None
                        self.emit('warehouse_boundary_survey_unresolved',pan_tick=actual[0],tilt_tick=actual[4],image=evidence)
                        # A cropped corner is a direction hint only. Reacquire it in
                        # two fresh frames with the empty arm before any wheel pulse.
                        if (expanded and not views and usable_survey_view(actual)
                                and not getattr(self,'_partial_warehouse_moved',False)
                                and vis.warehouse_partial_approach(pic) is not None):
                            self.emit('warehouse_survey_partial_recheck',pose=actual)
                            found=self._recover_partial_warehouse(stationary())
                            if found is not None:
                                retained_in_place=True
                                return found
                            # Once the chassis moves, no stationary survey image
                            # can be used again, even if the tape is later lost.
                            if getattr(self,'_partial_warehouse_moved',False):
                                return None
                        continue
                    raise
                if max(abs(self.q()[j]-actual[j]) for j in (0,4))>2:
                    continue
                if seen['method']=='clipped_tape_rectangle':
                    # A projected off-screen side cannot register another
                    # view. Independently verify the two stripes here.
                    if usable_survey_view(actual):
                        found=confirm_at_view(actual,seen['geom'])
                        if found is not None:
                            retained_in_place=True
                            return found
                    continue
                views.append((a,seen['geom']))
                if usable_survey_view(actual):
                    confirmed_poses.append((actual,seen['geom']))
                    # After registration at home already failed, use the
                    # usable view without losing it to a second head turn.
                    if expanded:
                        found=confirm_at_view(actual,seen['geom'])
                        if found is not None:
                            retained_in_place=True
                            return found
                registered=vis.warehouse_survey_outline(initial,views,camera,origin[4]) is not None
                evidence=self.capture('warehouse-survey-{}-{}'.format(actual[0],actual[4]),frame) if frame else None
                self.emit('warehouse_boundary_survey_observed',pan_tick=actual[0],tilt_tick=actual[4],
                          anchors=seen['anchors'],matched_native=registered,image=evidence)
                if registered and not expanded:
                    break
        finally:
            if not retained_in_place:
                stationary()
                pan_home=look(1,origin[0],4)
                tilt_home=look(5,origin[4],6)

        def retain_observed_pose():
            # Never transfer pixel coordinates from the first visit. Read
            # the actual pose and reacquire all three tape edges there.
            retained=False
            try:
                for previous,prior in confirmed_poses:
                    if not look(1,previous[0],2) or not look(5,previous[4],2):
                        continue
                    pose=stationary()
                    if (not usable_survey_view(pose) or
                            max(abs(pose[j]-previous[j]) for j in (0,4))>2):
                        continue

                    found=confirm_at_view(pose,prior)
                    if found is not None:
                        retained=True
                        return found
            finally:
                if not retained and confirmed_poses:
                    stationary()
                    look(1,origin[0],4)
                    look(5,origin[4],6)
            return None

        actual=stationary()
        # Backlash can leave the pitch a few ticks away from the requested
        # home. Use measured pitch, but only inside the existing pick window.
        if (not pan_home or not tilt_home or abs(actual[0]-origin[0])>4 or abs(actual[4]-origin[4])>6
                or not 612<=actual[4]<=626 or not views):
            return retain_observed_pose()
        _,native=self.fresh()
        geom=vis.warehouse_survey_outline(native,views,camera,actual[4])
        if geom is None:
            self.emit('warehouse_boundary_registration_failed',pan_tick=actual[0],tilt_tick=actual[4],
                      alternate_views=len(views))
            return retain_observed_pose()
        def verify(a):
            if max(abs(q-p) for q,p in zip(self.q(),actual))>2:
                return None
            left,right=vis.warehouse_side_support(a,geom)
            if max(left,right)<.53:
                return None
            return dict(cx=geom[0][0,0],bottom=geom[0][1,0])
        try:
            self.stable(verify,WAREHOUSE_EDGE_SPREAD_PX,timeout=2.,required_frames=WAREHOUSE_BOUNDARY_FRAMES)
        except Stop as error:
            if error.code=='VISION_UNSTABLE':
                self.emit('warehouse_boundary_native_recheck_failed',pan_tick=actual[0],tilt_tick=actual[4],
                          alternate_views=len(views))
                return retain_observed_pose()
            raise
        self.warehouse_scan_reference=(actual,geom)
        return dict(anchors=geom[0].tolist(),method='survey_registered_tape',views=len(views)+1)

    def _recover_clipped_warehouse(self,origin):
        """Center a clipped warehouse by its two connected tape legs only."""
        if (getattr(self,'warehouse_clipped_recenter_done',False)
                or not self.empty_ready_at_height(origin) or not (960<=origin[0]<=977 or abs(origin[0]-self.p['warehouse_pan'])<=5)
                or not 611<=origin[4]<=628 or not self.empty_resample_jaw(origin)):
            return None
        self.warehouse_clipped_recenter_done=True

        def fixed(reference):
            q=self.q()
            return max(abs(v-w) for v,w in zip(q,reference))<=3 and self.empty_resample_jaw(q)

        def tape(frame,reference,low,high,prior=None):
            if not fixed(reference):
                return None
            right=vis.warehouse_right_corner(frame)
            if right is None or not low<=right['cx']<=high:
                return None
            if prior is not None and (abs(right['bottom']-prior['bottom'])>24.
                    or abs(right['top_slope']-prior['top_slope'])>.20
                    or abs(right['side_slope']-prior['side_slope'])>.40):
                return None
            return right

        def sample(read,timeout,tolerance=WAREHOUSE_EDGE_SPREAD_PX):
            try:
                return self.stable(read,tolerance,timeout=timeout,required_frames=WAREHOUSE_BOUNDARY_FRAMES)[2]
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                return None

        native=sample(lambda a:tape(a,origin,130.,315.),1.3)
        if native is None:
            return None

        moved=False
        try:
            self.axis(1,928,False)
            wide=self.guard(force=True)
            if not (925<=wide[0]<=933 and max(abs(wide[j]-origin[j]) for j in (1,2,3,4))<=3):
                return None
            seen=sample(lambda a:tape(a,wide,150.,min(450.,native['cx']+130.)),2.)
            if (seen is None or abs(seen['bottom']-native['bottom'])>36.
                    or abs(seen['top_slope']-native['top_slope'])>.25):
                return None
            self.emit('warehouse_clipped_tape_confirmed',pan=wide[0],right_tape_px=round(seen['cx'],1))
            start=seen['cx']
            still=0
            for step in range(8):
                if seen['cx']>=391. or seen['cx']-start>=151.:
                    break
                self.guard(force=True)
                if not fixed(wide):
                    return None
                self.pulse(1,40. if seen['cx']<367. else 24.,False)
                moved=True
                next_seen=sample(lambda a:tape(a,wide,seen['cx']-3.,min(450.,seen['cx']+90.),seen),2.)
                if next_seen is None:
                    return None
                delta=next_seen['cx']-seen['cx']
                self.emit('warehouse_clipped_recenter',step=step+1,shift_px=round(delta,1),
                          right_tape_px=round(next_seen['cx'],1))
                still=still+1 if delta<5. else 0
                if still>=2:
                    return None
                seen=next_seen
        finally:
            self.axis(1,origin[0],False)
        if not moved:
            return None
        actual=self.guard(force=True)
        if abs(actual[0]-origin[0])>5 or max(abs(actual[j]-origin[j]) for j in (1,2,3,4))>3:
            return None
        # A tape corner has two coordinates, the restored outline has four.
        found=sample(lambda a:self._warehouse_outline_sample(a,actual[4]) if fixed(actual) else None,
                     2.5,WAREHOUSE_OUTLINE_SPREAD_PX)
        if found is None:
            return None
        self.warehouse_scan_reference=(actual,found['geom'])
        return dict(found,method='clipped_tape_recenter')

    def _recover_partial_warehouse(self,origin):
        """Advance toward the only visible clipped outline, under fresh tape feedback."""
        if (self.region!='warehouse' or self.held is not None or not self.empty_ready_at_height(origin)
                or not 925<=origin[0]<=984 or not 611<=origin[4]<=646
                or not self.empty_resample_jaw(origin)):
            return None

        def fixed(q=None):
            if q is None:
                q=self.guard()
            return (self.held is None and self.empty_ready_at_height(q) and self.empty_resample_jaw(q)
                    and 925<=q[0]<=984 and 611<=q[4]<=646
                    and max(abs(q[j]-origin[j]) for j in (1,2,3))<=2)

        def sample(read,timeout,tolerance):
            try:
                return self.stable(read,tolerance,timeout=timeout,required_frames=WAREHOUSE_BOUNDARY_FRAMES)[2]
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                return None

        def initial(frame):
            candidate=vis.warehouse_partial_approach(frame) if fixed() else None
            if candidate is not None:
                return dict(candidate,stability_coordinates=(candidate['direction'],candidate['cx'],candidate['bottom']))
            return None

        seen=sample(initial,2.2,(0.,)+WAREHOUSE_EDGE_SPREAD_PX)
        if seen is None:
            return None
        sign=seen['direction']
        self.emit('warehouse_partial_edge_confirmed',pose=origin,side=seen['screen_side'],direction=sign,
                  corner_px=round(seen['cx'] if sign==1 else 639.-seen['cx'],1),
                  edge_support=round(seen['edge_support'],2))

        def observe(frame):
            actual=self.guard()
            if not fixed(actual):
                return None
            view=frame if sign==1 else cv2.flip(frame,1)
            corner=vis.warehouse_right_corner(view)
            if (corner is None or not -4.<=corner['cx']-seen['cx']<=90.
                    or abs(corner['bottom']-seen['bottom'])>24.
                    or abs(corner['top_slope']-seen['top_slope'])>.20
                    or abs(corner['side_slope']-seen['side_slope'])>.40):
                return None
            complete=None
            if corner['cx']>=170.:
                complete=self._warehouse_outline_sample(frame,actual[4])
                if complete is not None:
                    p=complete['geom'][0][1] if sign==1 else complete['geom'][0][0]
                    px=p[0] if sign==1 else 639.-p[0]
                    if abs(px-corner['cx'])>30. or abs(p[1]-corner['bottom'])>24.:
                        complete=None
            return dict(corner,complete=complete,
                        stability_coordinates=(corner['cx'],corner['bottom']))

        def complete_outline(frame):
            observation=observe(frame)
            return observation['complete'] if observation is not None else None

        stagnant=step=0
        while seen['cx']<423. and fixed():
            self._partial_warehouse_moved=True
            self.pulse(sign,36. if seen['cx']<290. else 28.,False)
            step+=1
            updated=sample(observe,2.6,WAREHOUSE_EDGE_SPREAD_PX)
            if updated is None:
                self.emit('warehouse_partial_edge_lost',step=step,direction=sign)
                return None
            delta=updated['cx']-seen['cx']
            self.emit('warehouse_partial_approach_step',step=step,direction=sign,shift_px=round(delta,1),
                      corner_px=round(updated['cx'] if sign==1 else 639.-updated['cx'],1))
            if updated['complete'] is not None:
                result=sample(complete_outline,1.5,WAREHOUSE_OUTLINE_SPREAD_PX)
                if result is not None:
                    q=self.guard(force=True)
                    if not fixed():
                        return None
                    self.warehouse_scan_reference=(q,result['geom'])
                    return dict(result,method='partial_tape_approach')
            stagnant=stagnant+1 if delta<3. else 0
            if stagnant>=2:
                self.emit('warehouse_partial_approach_stalled',step=step,direction=sign)
                return None
            seen=updated
        return None

    def confirm_warehouse_view(self):
        """The empty-arm view is complete only after centering the chassis."""
        self.warehouse_scan_reference=None
        boundary_method=self._confirm_warehouse_boundary()
        if self.held is not None:
            return  # A return with cargo has its own placement alignment.
        reference,geom=self.warehouse_scan_reference
        target=WAREHOUSE_CENTER_X_PX
        tolerance=WAREHOUSE_CENTER_TOLERANCE_PX
        steps=stalled=0
        last_sign=None
        while True:
            q=self.guard(force=True)
            x=vis.warehouse_center_x(geom)
            error=target-x
            metrics=dict(step=steps,center_px=round(x,2),target_px=target,
                         center_source='panel_sides' if isinstance(geom,vis.WarehousePanel) else 'rear_edge',
                         error_px=round(error,2),tolerance_px=tolerance,pose=q)
            near=abs(error)<=tolerance
            restore=near and abs(q[0]-self.p['warehouse_pan'])>5
            failures=[]
            resample_equals(failures,'region','현재 구역',self.region,'warehouse')
            self.resample_warehouse_checks(q,failures)
            self.resample_arm_checks(q,failures)
            if not near or restore:
                resample_range(failures,'jaw_tick','집게 눈금',q[3],465,vis.WAREHOUSE_MAX_OPEN_TICK)
                resample_range(failures,'jaw_goal','집게 목표',self.bus.read2(4,42),464,vis.WAREHOUSE_MAX_OPEN_TICK)
            if failures:
                raise Stop('WAREHOUSE_CENTER_POSE','창고 중앙 정렬 중단 · '+' · '.join(f['description'] for f in failures),
                           details=dict(metrics,reference=reference,failed_checks=failures))
            # The boundary measurement already used stable frames. Reuse it
            # before any wheel movement or change of viewing angle.
            if (steps==0 and near and not restore and self.warehouse_scan_reference is not None
                    and max(abs(q[j]-reference[j]) for j in (0,4))<=2):
                self.emit('warehouse_center_verified',steps=0,center_px=round(x,2),target_px=target,
                          error_px=round(error,2),tolerance_px=tolerance,pose=q,method=boundary_method,
                          required_frames=WAREHOUSE_BOUNDARY_FRAMES,reused_boundary=True)
                return
            if restore:
                # An alternate survey angle can guide approach, but cannot
                # establish arrival at the working pan.
                self.warehouse_scan_reference=None
                self.axis(1,self.p['warehouse_pan'],False)
                q=self.guard(force=True)
                if abs(q[0]-self.p['warehouse_pan'])>5:
                    raise Stop('WAREHOUSE_CENTER_PAN','창고 중앙 확인 전 회전축이 기준 각도에 도달하지 못했습니다.',
                               details=dict(actual=q[0],target=self.p['warehouse_pan'],tolerance=5))
                last_sign=None
                stalled=0
            elif not near:
                # Looking right, forward chassis travel shifts tape to the right.
                sign=1 if error>0 else -1
                self.emit('warehouse_center_move',direction=sign,**metrics)
                self.alignment_pulse(float(np.clip(error,-40.,40.)),False,previous_sign=last_sign)
                last_sign=sign
                steps+=1
            self.guard(force=True)
            previous=geom[0]
            def observe(frame):
                actual=self.guard()
                if not self.empty_ready_at_height(actual):
                    return None
                # Keep only the last verified geometry of this alignment.
                # A camera turn requires a new independent measurement.
                found=None
                if (not near and not restore and isinstance(geom,vis.WarehousePanel)
                        and max(abs(actual[j]-reference[j]) for j in (0,4))<=4):
                    found=vis.track_warehouse_panel(frame,geom,sign,self.cfg['camera'],actual[4])
                elif (not near and not restore and not isinstance(geom,vis.WarehousePanel)
                      and max(abs(actual[j]-reference[j]) for j in (0,4))<=4):
                    found=vis.track_warehouse_tape(frame,previous,sign,self.cfg['camera'],actual[4])
                if found is None:
                    found=self._warehouse_outline_sample(frame,actual[4])
                if found is None:
                    return None
                points=found['geom'][0]
                frame_center=vis.warehouse_center_x(found['geom'])
                if not restore and (abs(frame_center-x)>100.
                        or np.max(np.abs(points[:,1]-previous[:,1]))>36.
                        or abs(np.diff(points[:,0])[0]-np.diff(previous[:,0])[0])>75.):
                    return None
                # Both frames must agree on arrival, not just the last frame.
                inside=abs(frame_center-target)<=tolerance
                return dict(found,inside=inside,observed_pose=tuple(actual),
                            stability_coordinates=tuple(vis.warehouse_alignment_coordinates(found['geom']))+(int(inside),))
            try:
                _,_,seen=self.stable(observe,WAREHOUSE_OUTLINE_SPREAD_PX+(0.,),timeout=3.5,
                                     required_frames=WAREHOUSE_BOUNDARY_FRAMES)
            except Stop as exc:
                if exc.code!='VISION_UNSTABLE':
                    raise
                raise Stop('WAREHOUSE_CENTER_LOST','창고 중앙 정렬 중 같은 테두리를 연속 두 장에서 확인하지 못했습니다.',
                           details=dict(metrics,steps=steps,vision_window=getattr(exc,'details',{}).get('vision_window'))) from exc
            reference=seen['observed_pose']
            geom=seen['geom']
            current=vis.warehouse_center_x(geom)
            remaining=target-current
            shift=current-x
            progress=abs(error)-abs(remaining)
            self.emit('warehouse_center_measured',step=steps,center_px=round(current,2),
                      target_px=target,error_px=round(remaining,2),tolerance_px=tolerance,
                      progress_px=round(progress,3) if not near else None,
                      minimum_progress_px=WAREHOUSE_CENTER_MIN_PROGRESS_PX,
                      shift_px=round(shift,2),method=seen['method'],anchors=seen['anchors'],
                      side_support=seen.get('side_support'),side_shift_px=seen.get('side_shift_px'),
                      pose=reference,pan_delta_ticks=reference[0]-q[0],tilt_delta_ticks=reference[4]-q[4])
            if not near:
                if shift*sign < -6.:
                    raise Stop('BASE_TRACKING','창고 테두리가 예상 방향과 반대로 움직였습니다.',
                               details=dict(metrics,direction=sign,shift_px=shift,min_signed_shift_px=-6.))
                stalled=stalled+1 if progress<WAREHOUSE_CENTER_MIN_PROGRESS_PX else 0
                if stalled>=2 and not seen['inside']:
                    raise Stop('BASE_STALL',
                               f'창고 중앙 정렬 오차 {abs(remaining):.2f}px (상한 {tolerance:g}px), '
                               f'감소량이 2회 연속 하한 {WAREHOUSE_CENTER_MIN_PROGRESS_PX:g}px 미만입니다. '
                               f'마지막 감소량 {progress:.3f}px.',
                               details=dict(metrics,step=steps,center_px=current,error_px=remaining,
                                            previous_error_px=error,remaining_px=remaining,progress_px=progress,
                                            minimum_progress_px=WAREHOUSE_CENTER_MIN_PROGRESS_PX,stalled=stalled))
            if seen['inside'] and abs(reference[0]-self.p['warehouse_pan'])<=5:
                self.warehouse_scan_reference=(reference,geom)
                self.emit('warehouse_center_verified',steps=steps,center_px=round(current,2),
                          target_px=target,error_px=round(remaining,2),tolerance_px=tolerance,
                          required_frames=WAREHOUSE_BOUNDARY_FRAMES,pose=reference,method=seen['method'])
                return

    def _confirm_warehouse_boundary(self):
        origin=self.guard(force=True)
        self._partial_warehouse_moved=False
        recheck=getattr(self,'_center_recheck',None)
        self._center_recheck=None
        anchor=None
        def native(a):
            nonlocal anchor
            actual=tuple(self.guard())
            found=None
            if recheck is not None and self.held is None:
                points,direction,pose=recheck
                if max(abs(pose[j]-actual[j]) for j in (0,4))<=4:
                    found=vis.track_warehouse_tape(a,points,direction,self.cfg['camera'],actual[4])
            if found is None:
                found=self._warehouse_outline_sample(a,actual[4])
            fixed_axes=(1,2,3) if self.held is None else range(5)
            if found is None or any(abs(actual[j]-origin[j])>2 for j in fixed_axes):
                anchor=None
                return None
            if found['method'] in ('tape_occlusion_bridge','clipped_tape_rectangle','white_panel_inner_edges','tracked_inner_tape'):
                # Recheck the same physical side edges on each fresh frame.
                anchor=None
                return dict(found,observed_pose=actual)
            if (anchor is None or any(actual[j]!=anchor['observed_pose'][j] for j in (0,4)) or
                    np.max(np.abs(found['geom'][0]-anchor['geom'][0]))>12. or
                    min(vis.warehouse_side_support(a,anchor['geom']))<.60):
                anchor=dict(found,observed_pose=actual)
            # A fitted corner can wander along a thick tape junction.
            # Keep the geometry and the camera pose from the same frame.
            return dict(anchor,observed_pose=actual,stability_coordinates=found['geom'][0].ravel())
        try:
            _,_,found=self.stable(native,WAREHOUSE_OUTLINE_SPREAD_PX,timeout=4.,required_frames=WAREHOUSE_BOUNDARY_FRAMES)
            self.warehouse_scan_reference=(found['observed_pose'],found['geom'])
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            found=None
            attempted=['native']
            if self.held is None:
                origin=self.guard(force=True)
                attempted.append('clipped_tape')
                found=self._recover_clipped_warehouse(origin)
                if found is None:
                    attempted.append('partial_tape')
                    found=self._recover_partial_warehouse(self.guard(force=True))
                if found is None:
                    attempted.append('survey')
                    found=self._survey_warehouse(self.guard(force=True))
                if found is None:
                    attempted.append('expanded_survey')
                    retry_pose=self.guard(force=True)
                    self.emit('warehouse_boundary_survey_expanding',pose=retry_pose,
                              required_frames=WAREHOUSE_BOUNDARY_FRAMES)
                    found=self._survey_warehouse(retry_pose,expanded=True)
            if found is None:
                native_window=getattr(error,'details',{}).get('vision_window',{})
                raise Stop('WAREHOUSE_BOUNDARY_UNKNOWN','주변을 확인했지만 창고 테두리를 확정하지 못했습니다.',
                           details=dict(stop_condition='warehouse_boundary_views_exhausted',attempted=attempted,
                                        required_frames=WAREHOUSE_BOUNDARY_FRAMES,
                                        native_valid_frames=native_window.get('valid_frames'),
                                        native_longest_streak=native_window.get('longest_valid_streak'))) from error
        info={k:found[k] for k in ('method','anchors','views','occluded_side','bridged_gap_px','occluder_coverage',
                                   'clipped_side','taught_width_mm','rear_support','visible_side_support') if k in found}
        self.emit('warehouse_boundary_verified',**info)
        return found.get('method')

    def tracking_upper_stack(self):
        return self.held is not None and self.region==self.destination and self.destination.level in (2,3)

    def carry_edge_at(self,frame,q):
        if self.tracking_upper_stack() and not self.travel_ready(q):
            return vis.stacked_cargo_edge(self.floor_reference_frame(frame),self.target,self.held.get('transport_grip_view'),q,
                                          max_width=PLACEMENT_CARGO_MAX_WIDTH_PX+1)
        split={}
        large=self.large_warehouse_cargo_edge(frame,q,split=split)
        # A failed fit on an isolated face must not use the combined outline.
        if large is not None or split:
            return large
        recent=self.held.get('warehouse_cargo_view_tilt') if self.held is not None else None
        if self.travel_ready(q):
            edge=vis.raised_cargo_edge(frame,q[4]) or vis.transport_cube_edge(frame)
            if edge is None and recent is not None and 544<=q[4]<=560 and abs(q[4]-recent)<=2:
                return self.reframed_warehouse_cargo_edge(frame)
            return edge
        if self.held is not None and isinstance(self.region,Slot):
            # The edge detector uses an exclusive bound. Include 200 px
            # while lowering to the bay, without widening other stages.
            edge=vis.transport_cube_edge(frame,max_width=PLACEMENT_CARGO_MAX_WIDTH_PX+1)
        else:
            edge=vis.transport_cube_edge(frame)
        tilt_hi=WAREHOUSE_LIFT_TILT_MAX if self.region=='warehouse' else 608
        if edge is None and recent is not None and 544<=q[4]<=tilt_hi and abs(q[4]-recent)<=2:
            z=tip(self.model,q[1:3])[1]
            if self.warehouse_view_min_height()<=z<=132.:
                limit=WAREHOUSE_CARGO_MAX_BOTTOM_PX if self.region=='warehouse' else (210 if z<113. else 155)
                return self.reframed_warehouse_cargo_edge(frame,bottom_limit=limit)
        return edge

    def transport_cube_edge(self):
        if not self.held or not (self.tracking_upper_stack() or self.held.get('verified_shoulder_lead')
                                 or self.held.get('continuous_carry_view')):
            return super().transport_cube_edge()
        rejected={}
        attempts=5
        for _ in range(attempts):
            item,frame=self.fresh()
            q=self.q()
            with collect_control_rejections() as predicates:
                edge=self.carry_edge_at(frame,q)
            if edge is not None:
                if getattr(self,'_stack_descent_active',False) and self.tracking_upper_stack():
                    # Retain the measured seam as a hint, not a cached grip check.
                    self.held['transport_grip_view']=dict(pose=q,edge=edge)
                    self.emit('stack_descent_edge',zone=self.destination.zone,layer=self.destination.level,
                              pose=q,detector=edge.get('detector','single_face'),
                              bottom_px=edge['bottom'],combined_bottom_px=edge.get('combined_bottom_px'))
                return edge
            for branch,trace in predicates.items():
                if branch in rejected or len(rejected)<24:
                    record=rejected.setdefault(branch,{'count':0})
                    record.update(count=record['count']+1,**trace)
        vision=dict(reason='edge_missing',frames_sampled=attempts,required_frames=1,longest_valid_streak=0,
                    missing_frames=attempts,rejected_guards=rejected)
        if self.tracking_upper_stack() and not self.travel_ready(q):
            vision.update(reason='held_stack_edge_missing',zone=self.destination.zone,level=self.destination.level)
        self.emit('transport_cube_edge_unverified',pose=q,image=self.capture('transport-edge-unverified',item),
                  vision_window=vision)
        raise Stop('CUBE_NOT_VISIBLE','연속 영상에서 집게에 든 큐브의 밑변을 확인하지 못했습니다.',
                   details=dict(pose=q,observation='edge_missing',vision_window=vision))

    def transport_turn_edge(self,frame,q):
        # A moving background can join the held cube's color blob. At the
        # measured travel pose prefer the calibrated local bottom edge.
        raised=vis.raised_cargo_edge(frame,q[4])
        edge=raised or self.carry_edge_at(frame,q)
        if edge is not None:
            return dict(edge,detector='raised_bottom_edge' if raised else 'carry_fallback')
        return None

    def follow_loaded_pan(self,target,anchor,hold_pose,*,phase):
        """Advance the turn from encoder feedback without running ahead of the motor."""
        target=pan_goal(target)
        pan=anchor[0]
        tilt=anchor[4]
        direction=-1 if target<pan else 1
        start=time.monotonic()
        deadline=start+max(12.,abs(target-pan)/23.+6.)+FEEDBACK_GRACE_S
        progress_at=start
        best=direction*pan
        last_goal=None
        lead=LOADED_LEFT_PAN_LEAD_TICKS-8
        next_boost=start+.5
        settled=0
        guard=self.cam.guard
        self.emit('loading_pan_started',phase=phase,pose=anchor,target_pan=target,lead_ticks=LOADED_LEFT_PAN_LEAD_TICKS)
        while True:
            q=hold_pose()
            pan=q[0]
            guard({1:pan,5:q[4]})
            now=time.monotonic()
            error=abs(target-pan)
            settled=settled+1 if error<=LOADED_LEFT_PAN_TOLERANCE_TICKS else 0
            if settled>=3:
                self.emit('loading_pan_reached',phase=phase,pose=q,target_pan=target,error_ticks=error)
                return
            progress=direction*pan
            if progress>=best+2:
                best=progress
                progress_at=now
                next_boost=now+.5
            if not min(anchor[0],target)-5<=pan<=max(anchor[0],target)+5:
                raise Stop('ARM_TRACKING','왼쪽 보기 중 회전축이 확인된 각도 범위를 벗어났습니다.',
                           details=dict(pose=q,origin=anchor,target_pan=target))
            no_progress_s=now-progress_at
            if now>=deadline or error>LOADED_LEFT_PAN_TOLERANCE_TICKS and no_progress_s>WAREHOUSE_BOOST_NO_PROGRESS_S:
                raise Stop('LOADING_LEFT_VIEW_STALLED','실측 회전축이 왼쪽 보기 방향으로 더 움직이지 않았습니다.',
                           details=dict(pose=q,target_pan=target,error_ticks=error,last_command=last_goal,
                                        no_progress_s=round(no_progress_s,3),no_progress_limit_s=WAREHOUSE_BOOST_NO_PROGRESS_S))
            # Keep a small reserve within the original 24-tick turn envelope.
            # hold_pose has just read the pan encoder and checked the carried arm.
            boost=(now>=next_boost and error>lead and lead<LOADED_LEFT_PAN_LEAD_TICKS)
            if boost:
                lead=min(LOADED_LEFT_PAN_LEAD_TICKS,lead+4)
                next_boost=now+.5
            goal=int(np.clip(target,pan-lead,pan+lead))
            # Ignore encoder chatter while a checked turn is still in progress.
            # Never retract the active goal or exceed the existing lead window.
            if last_goal is None or (direction*(goal-last_goal)>0 and
                                     (goal==target or abs(goal-last_goal)>=3)):
                guard({1:goal,5:tilt})
                self.bus.write2(1,42,goal)
                if boost:
                    self.emit('loading_pan_replanned',phase=phase,pose=q,previous=last_goal,goal=goal,
                              target_pan=target,lead_ticks=lead,no_progress_s=round(no_progress_s,3))
                last_goal=goal
            self.cancel.wait(.04)

    def turn_with_verified_cargo(self,target,*,direct_left_view=False):
        """Use frequent encoder feedback without blocking each pan setpoint on video."""
        target=pan_goal(target)
        from functools import lru_cache
        anchor=self.guard(force=True)
        band=(TRAVEL_BAND[0],(TRAVEL_BAND[1][0],TRANSPORT_TURN_ELBOW_MAX_TICK))
        @lru_cache(maxsize=128)
        def modeled_margin(arm):
            try:
                return self.transport_turn_wall_margin(arm)
            except ValueError:
                return None
        def turn_height_failures(q):
            if self.can_rotate(q,True):
                return {}
            return self.travel_failures(q,True,turn=True) or dict(missing_cargo=True)
        anchor=self.restore_loaded_clearance(anchor,'direct_turn' if direct_left_view else 'turn')
        failures=turn_height_failures(anchor)
        if (not failures and abs(anchor[4]-552)>8 and direct_left_view
                and self.held and self.held.get('lift_proven') and self.can_rotate(anchor,True)):
            # Reframe at rest; no pan command until the height and grip
            # have been checked again at the measured camera angle.
            self.emit('turn_camera_recenter',pose=anchor,target=552)
            self.check_hold()
            self.axis(5,552,True)
            anchor=self.check_hold()
            failures=turn_height_failures(anchor)
        if not direct_left_view and abs(anchor[4]-552)>8:
            failures['camera_tick']=dict(actual=anchor[4],target=552,tolerance=8)
        if failures:
            raise Stop('TRAVEL_HEIGHT','돌아보기 전에 팔 높이와 큐브가 보이는 카메라 각도를 확인하지 못했습니다.',
                       details=dict(pose=anchor,turn_band=band,failed_checks=failures))

        extended_logged=False
        def hold_pose(*,recentering=False,recheck=True):
            nonlocal extended_logged
            q=self.guard()
            failures=turn_height_failures(q)
            latch=self.bus.read2(4,42)
            # Direct pan uses the measured sweep, not drift from one snapshot.
            # Keep all arm commands outside the rotation.
            if not direct_left_view:
                lower_drift=min(anchor[2],TRAVEL_BAND[1][1])-3
                if not recentering and q[2]<lower_drift:
                    failures['elbow_backward_drift_ticks']=dict(actual=q[2],min=lower_drift)
                for name,j,limit in (('shoulder_drift_ticks',1,3),('camera_drift_ticks',4,3)):
                    delta=abs(q[j]-anchor[j])
                    if delta>limit:
                        failures[name]=dict(actual=delta,max=limit)
            if latch!=392:
                failures['jaw_goal_tick']=dict(actual=latch,expected=392)
            if (failures and recheck and set(failures)<=
                    {'camera_drift_ticks','shoulder_drift_ticks','elbow_backward_drift_ticks'}):
                # A single read can jump even inside the verified sweep
                # corridor. No new motor goal between the two measurements.
                self.emit('turn_pose_recheck',pose=q,origin=anchor,failed_checks=failures)
                return hold_pose(recentering=recentering,recheck=False)
            if failures:
                raise Stop('HOLD_CHANGED','돌아보는 중 실측 높이나 집게 자세가 허용 범위를 벗어났습니다.',
                           details=dict(pose=q,origin=anchor,load=self.bus.read2(4,60)&1023,turn_band=band,failed_checks=failures))
            if q[2]>CENTER_BAND[1][1] and not extended_logged:
                self.emit('transport_turn_elbow_extension_accepted',pose=q,origin=anchor,
                          elbow_max_tick=TRANSPORT_TURN_ELBOW_MAX_TICK,
                          modeled_wall_margin_mm=round(modeled_margin(tuple(q[1:3])),2))
                extended_logged=True
            return q

        def stationary_view(phase):
            diagnostics={}
            last_rejection={}
            def observe(frame):
                q=hold_pose()
                edge=self.transport_turn_edge(frame,q)
                if edge is None:
                    last_rejection.clear()
                    last_rejection.update(pose=q,condition='cargo_edge_not_verified',edge=edge)
                    return None
                self.note_cargo_tilt(edge,phase)
                return dict(edge,stability_coordinates=[edge['cx'],edge['bottom'],edge['tilt']])
            try:
                item,_,edge=self.measured_view('turn.cargo',observe,(3.,3.,2.),timeout=2.1,diagnostics=diagnostics,
                                        axes=TRANSPORT_VIEW_AXES,required_frames=2)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                last_frame=diagnostics.pop('_rejected_frame',None)
                detail=dict(phase=phase,last_rejection=last_rejection,**error.details)
                if last_frame and last_frame.get('jpeg'):
                    detail['image']=self.capture('turn-'+phase+'-unverified',last_frame)
                self.emit('transport_turn_vision_failed',**detail)
                raise Stop('CARGO_ATTITUDE',str(error),details=detail) from error
            edge.pop('stability_coordinates',None)
            self.emit('transport_turn_view_confirmed',phase=phase,frame_id=item.get('frame_id'),
                      required_frames=2,edge=edge)
            return edge

        use_cargo_video=not direct_left_view and not self.loading_lift_confirmed()
        before=stationary_view('before_turn') if use_cargo_video else None
        latest,miss=0.,0
        view_failures=[]
        def monitor():
            nonlocal latest,miss
            q=hold_pose()
            if not use_cargo_video:
                return
            now=time.monotonic()
            if now-latest<.24:
                return
            latest=now
            item,frame=self.fresh()
            edge=self.transport_turn_edge(frame,q)
            failed={}
            if edge is None:
                failed['cargo_edge_not_verified']=True
            else:
                self.note_cargo_tilt(edge,'transport_turn')
                for key,axis,limit in (('cx','center',20.),('bottom','bottom',22.)):
                    delta=edge[key]-before[key]
                    if abs(delta)>limit:
                        failed['cargo_reference_'+axis+'_shift']=dict(actual_px=edge[key],reference_px=before[key],
                                                                     delta_px=delta,limit_px=limit)
            if failed:
                miss+=1
                view_failures.append(dict(frame_id=item.get('frame_id'),failed_checks=failed,edge=edge))
            else:
                miss=0
                view_failures.clear()
            if miss>=3:
                detail=dict(phase='transport_turn',pose=q,consecutive_failures=miss,
                            vision_failures=view_failures,image=self.capture('turn-edge-lost',item))
                self.emit('transport_turn_vision_failed',**detail)
                raise Stop('CARGO_ATTITUDE','회전 중 큐브 영상이 세 번 연속 확인 기준을 통과하지 못했습니다.',
                           details=detail)
        goal={1:target,5:anchor[4]}
        self.used.add(1)
        try:
            self.cam._prepare((1,),[('carry_left',goal)],speed=125)
            if direct_left_view:
                self.follow_loaded_pan(target,anchor,hold_pose,phase='left_view')
            else:
                self.cam.move('carry_left',goal,(1,),monitor=monitor,rate_deg_s=12)
        finally:
            self.freeze((1,))
        actual=hold_pose()
        if actual[2]>TRAVEL_BAND[1][1]:
            # The larger range belongs only to the loaded pan sweep. Bring
            # the elbow back to the unchanged wheel-travel band after pan stops.
            goal_arm=(actual[1],TRANSPORT_TURN_ELBOW_RECENTER_TICK)
            points=arm_tick_path(actual[1:3],goal_arm)
            if any((margin is None or not math.isfinite(margin) or margin<=0.) for margin in map(modeled_margin,points)):
                raise Stop('ARM_PATH','회전 후 팔꿈치를 복귀시킬 경로의 벽 여유를 확인하지 못했습니다.',
                           details=dict(pose=actual,target=goal_arm))
            coords=np.asarray([tip(self.model,p) for p in points])
            radial=(float(coords[:,0].min()-1.),float(coords[:,0].max()+1.))
            vertical=(float(coords[:,1].min()-1.),float(coords[:,1].max()+1.))
            def fixed_recenter(_):
                q=hold_pose(recentering=True)
                if abs(q[0]-actual[0])>2 or abs(q[1]-actual[1])>1:
                    raise Stop('ARM_TRACKING','회전 후 팔꿈치를 복귀시키는 중 회전축이나 어깨가 움직였습니다.',
                               details=dict(pose=q,origin=actual,target=goal_arm))
                margin=modeled_margin(tuple(q[1:3]))
                if margin is None or not math.isfinite(margin) or margin<=0.:
                    raise Stop('ARM_TRACKING','회전 후 팔꿈치 복귀 중 벽 여유가 확인 범위를 벗어났습니다.',
                               details=dict(pose=q,modeled_wall_margin_mm=margin))
            self.emit('transport_turn_elbow_recenter',pose=actual,target=goal_arm,travel_band=TRAVEL_BAND)
            self.arm(goal_arm,radial,vertical,True,monitor=fixed_recenter,
                     finish_at_feedback=lambda p:self.travel_ready(p))
            restored=hold_pose(recentering=True)
            if not self.travel_ready(restored):
                raise Stop('TRAVEL_HEIGHT','회전 후 바퀴 주행에 필요한 팔꿈치 위치를 확인하지 못했습니다.',
                           details=dict(pose=restored,target=goal_arm,travel_band=TRAVEL_BAND))
            # The original turn anchor's elbow is not used to judge a
            # deliberate, verified post-turn recenter.
            anchor=restored
        # The continuous route hands off to wall-symbol alignment immediately.
        # Never reuse a warehouse image as cargo evidence at the new heading.
        if not use_cargo_video:
            actual=hold_pose()
            self.held.pop('transport_grip_view',None)
            edge=None
        else:
            edge=stationary_view('after_turn')
            actual=hold_pose()
            self.held['transport_grip_view']=dict(pose=actual,edge=edge,time=time.monotonic())
        previous_tick=self.held['tick']
        self.held['tick']=actual[3]
        self.held['transport_turn_completed']=True
        self.emit('transport_turn_verified',pose=actual,target=target,edge=edge,
                  previous_jaw_tick=previous_tick,jaw_tick=actual[3],jaw_load=self.bus.read2(4,60)&1023)

    def alternate_guide_alignment(self,zone):
        """Use the requested wall symbol and keep a continuous guide track."""
        previous=None
        sign,stalls=0,0
        track=getattr(self,'_wall_track',None) or WallSymbolTrack(zone)
        symbol={1:'square',2:'circle',3:'triangle'}[zone]
        def locate(frame):
            q=self.check_hold()
            if not self.travel_ready(q):
                return None
            if not self.loading_lift_confirmed(zone) and self.carry_edge_at(frame,q) is None:
                return None
            guides=vis.long_loading_guides(frame)
            linked=({1:vis.square_loading_guide(frame,guides)} if zone==1 else
                    vis.outlined_loading_guides(frame,guides))
            target_guide=linked.get(zone)
            witnesses=()
            raw=None
            if previous is None:
                chosen=target_guide
                if chosen is None and track.anchor is not None:
                    raw=vis.wall_loading_symbols(frame)
                    if zone not in raw:
                        chosen,witnesses=track.match({},guides,raw)
            else:
                candidates=[p for p in guides if abs(p['y']-previous['y'])<=12.
                            and .69<=p['w']/previous['w']<=1.43
                            and -7.<=sign*(previous['x']-p['x'])<=62.]
                chosen=candidates[0] if len(candidates)==1 else None
            if chosen is None and track.confirmed_step is not None and target_guide is None:
                if raw is None:
                    raw=vis.wall_loading_symbols(frame)
                chosen=track.arrival_guide(self.target['guide_x'],{},guides,raw)
            if (chosen is None or target_guide is not None and abs(target_guide['x']-chosen['x'])>4.
                    or any(k!=zone and abs(g['x']-chosen['x'])<=22. for k,g in linked.items())):
                return None
            symbol_confirmed=target_guide is not None and abs(target_guide['x']-chosen['x'])<=4.
            aligned=(track.confirmed_step is not None and
                     abs(chosen['x']-self.target['guide_x'])<=LOADING_WALL_TARGET_TOLERANCE_PX)
            identity=(0,-1) if aligned else (symbol_confirmed,sum(1<<n for n in witnesses))
            return dict(cx=chosen['x'],bottom=chosen['y'],guide=chosen,symbol_confirmed=symbol_confirmed,
                        recovery_neighbors=witnesses,stability_coordinates=(chosen['x'],chosen['y'],*identity))
        for step in range(21):
            _,_,obs=self.measured_view('place.guide',locate,(4.,4.,0.,0.),timeout=4.,required_frames=2,
                                axes=('center_x_px','bottom_y_px','symbol_seen','neighbor_mask'))
            guide=obs['guide']
            if previous is not None:
                delta=sign*(previous['x']-guide['x'])
                stalls=stalls+1 if delta<2. else 0
                if stalls>=3:
                    raise Stop('BASE_STALL',f'{zone}번 유도선이 차체 보정에 따라 움직이지 않았습니다.')
            previous=guide
            error=guide['x']-self.target['guide_x']
            track.observe(dict(cx=guide['x'],y=guide['y'],w=guide['w'],z=zone,shape_only=False,
                               symbol_confirmed=obs['symbol_confirmed'],symbol_retained=not obs['symbol_confirmed'],
                               recovery_neighbors=obs['recovery_neighbors']))
            self.emit(f'zone{zone}_verified_guide_track',step=step,guide=guide,error_px=error,
                      symbol_confirmed=obs['symbol_confirmed'],recovery_neighbors=obs['recovery_neighbors'])
            if abs(error)<=LOADING_WALL_TARGET_TOLERANCE_PX:
                if track.confirmed_step is None:
                    raise Stop('BAY_NOT_VISIBLE',f'{zone}번 유도선은 맞았지만 해당 표식을 다시 확인하지 못했습니다.',
                               details=dict(zone=zone,stop_condition=f'target_{symbol}_not_seen',
                                            guide_error_px=round(error,2),
                                            alignment_limit_px=LOADING_WALL_TARGET_TOLERANCE_PX))
                if not obs['symbol_confirmed']:
                    self.emit(f'loading_{symbol}_confirmed_track_arrived',zone=zone,step=track.step,
                              confirmed_step=track.confirmed_step,error_px=round(error,2),
                              alignment_limit_px=LOADING_WALL_TARGET_TOLERANCE_PX)
                return True
            if step==20:
                raise Stop('BASE_LIMIT',f'허용된 이동 횟수에서 {zone}번 유도선을 가운데에 맞추지 못했습니다.')
            sign=1 if error>0 else -1
            self.pulse(sign,abs(error),True,True,precision=abs(error)<=18.)
            track.moved(sign)

    def pitch_over_aligned_bay(self,target):
        """Camera-only reframe may place the cube outside the frame while the arm is stationary."""
        try:
            q=self.check_hold()
        except Stop as error:
            if (error.code!='CUBE_NOT_VISIBLE' or self.held is None or self.region!=self.destination):
                raise
            _,_,q=self.reacquire_warehouse_carry_view(self.held,at_loading_bay=True)
        if not self.held.get('verified_shoulder_lead'):
            return self.axis(5,target,True)
        self.held['stationary_pitch_origin']=q
        try:
            return self.axis(5,target,True)
        finally:
            self.held.pop('stationary_pitch_origin',None)
            self.held['stationary_board_origin']=q

    def pitch_for_loading_board(self,target,carrying_reviewed):
        """Retry a short final camera move from its live encoder position."""
        origin=self.guard(force=True)
        pitch=self.pitch_over_aligned_bay if carrying_reviewed else lambda goal:self.axis(5,goal,True)
        try:
            return pitch(target)
        except RuntimeError as error:
            if isinstance(error,Stop) or str(error) not in ('Camera 5 stalled','Camera did not reach loading_station in time'):
                raise
            last=error
        # Keep the held cube at travel height and adjust only the tilt axis.
        # Limit take-up to the calibrated placement view and close it with
        # fresh feedback instead of accepting the last commanded angle.
        margin=LOADING_TILT_TOLERANCE_TICKS
        window=(max(596,min(origin[4],target)-margin),min(645,max(origin[4],target)+margin))
        for attempt,lead in enumerate((4,8),1):
            q=self.check_hold()
            remaining=target-q[4]
            detail=dict(target_tick=target,actual_tick=q[4],remaining_ticks=remaining,pose=q)
            if (not isinstance(self.region,Slot) or not self.travel_ready(q) or
                    max(abs(q[j]-origin[j]) for j in range(4))>3):
                raise Stop('BOARD_POSE','카메라를 다시 맞추기 전에 팔과 집게의 정지 자세를 확인하지 못했습니다.',
                           details=detail) from last
            if not window[0]<=q[4]<=window[1] or not window[0]<=target<=window[1] or abs(remaining)>18:
                raise Stop('LOADING_BOARD_CAMERA_RANGE','적재장 카메라의 남은 각도가 보정 범위를 벗어났습니다.',
                           details=dict(detail,window=window,remaining_limit_ticks=18)) from last
            self.emit('loading_board_camera_retry',attempt=attempt,**detail)
            try:
                return self.settle_transfer_tilt(target,origin,holding=True,window=window,
                                                 prefix='loading_board_camera',lead_ticks=lead)
            except WarehouseTiltMiss as error:
                last=error
        q=self.check_hold()
        remaining=abs(target-q[4])
        raise Stop('LOADING_BOARD_CAMERA_STALLED',
                   '카메라를 다시 움직였지만 적재장 각도까지 도달하지 못했습니다. 목표 {}눈금, 현재 {}눈금, 남은 차이 {}눈금, 허용 {}눈금.'.format(target,q[4],remaining,LOADING_TILT_TOLERANCE_TICKS),
                   details=dict(target_tick=target,actual_tick=q[4],remaining_ticks=remaining,
                                limit_ticks=LOADING_TILT_TOLERANCE_TICKS,attempts=2,pose=q)) from last

    def floor_camera_goal(self):
        # Increasing tilt looks down. Never push against the mechanical stop.
        lo,hi=self.bounds[5]
        goal=min(hi,FLOOR_TAG_SEARCH_MAX)
        if goal<max(lo,FLOOR_TILT_RANGE[0]):
            raise Stop('LOADING_BOARD_CAMERA_RANGE','설치된 카메라 범위에서 바닥을 볼 수 없습니다.',
                       details=dict(bounds=(lo,hi),target=goal,minimum=FLOOR_TILT_RANGE[0]))
        return goal

    def floor_reference_frame(self,frame):
        # Only the taught guide / cube templates use the virtual camera.
        # ArUco IDs, motion tracking and clipping always use the full native image.
        view=getattr(self,'_floor_projection',None)
        if view is None or self.region!=view[0] or self.destination!=view[0]:
            return frame
        return cv2.remap(frame,view[2],None,cv2.INTER_LINEAR)

    def register_floor_pitch(self,pose):
        reference=self.target['release'][3]
        current=pose[4]
        self._floor_down_active=True
        self.loading_board_pitch_goal=current
        self._floor_projection=None
        if current!=reference:
            self._floor_projection=(self.destination,current,self.floor_projection_map(reference,current))

    def aim_at_floor(self,reviewed,phase):
        goal=self.floor_camera_goal()
        q=self.guard(force=True)
        if q[4]!=goal:
            try:
                if reviewed:
                    self.pitch_over_aligned_bay(goal)
                else:
                    self.axis(5,goal,True)
            except RuntimeError as error:
                if isinstance(error,Stop) or str(error) not in ('Camera 5 stalled','Camera did not reach loading_station in time'):
                    raise
                self.freeze((5,))
        actual=self.guard(force=True)
        if max(abs(q[j]-actual[j]) for j in range(3 if self.floor_carry_view() else 4))>3:
            raise Stop('BOARD_POSE','바닥을 보는 중 팔이나 집게 위치가 바뀌었습니다.',details=dict(origin=q,pose=actual))
        if goal-actual[4]>=3:
            actual=self.lower_floor_marker_view(self.destination.zone,q,actual,1,board_view=True) or actual
        self.emit('loading_floor_pitch',phase=phase,zone=self.destination.zone,layer=self.destination.level,
                  target_tick=goal,actual_tick=actual[4],remaining_ticks=goal-actual[4])
        if not FLOOR_TILT_RANGE[0]<=actual[4]<=FLOOR_TAG_SEARCH_MAX:
            raise Stop('LOADING_BOARD_CAMERA_RANGE','바닥을 향해 재구동한 뒤에도 마커 확인 각도에 도달하지 못했습니다.',
                       details=dict(phase=phase,pose=actual,target_tick=goal,actual_tick=actual[4]))
        self.register_floor_pitch(actual)
        self.fresh()
        return actual

    def lower_floor_marker_view(self,zone,origin,pose,attempt,*,at_release=False,after_release=False,board_view=False,bottom_recheck=False):
        """Only tilt down. A tag at the bottom edge can lose its border."""
        lo,hi=self.bounds[5][0],self.floor_camera_goal()
        limit=2 if at_release else 3
        current=self.guard(force=True)
        if not lo<=current[4]<=hi or hi-current[4]<3:
            return None
        def verify(q):
            if after_release:
                safe=self.held is None and self.empty_ready_at_height(q) and release_in_range(q[3])
            elif at_release:
                safe=self.floor_touchdown_pose(q,(self.held or {}).get('tick'),self._floor_touchdown)
            elif board_view:
                safe=self.held is not None and self.region==self.destination
            else:
                safe=self.travel_ready(q)
            if (not safe or max(abs(q[i]-origin[i]) for i in range(3 if self.floor_carry_view() else 4))>limit
                    or not lo<=q[4]<=hi):
                raise Stop('BOARD_POSE','바닥 마커 재확인 중 팔, 집게 또는 카메라가 허용 범위를 벗어났습니다.',
                           details=dict(pose=q,origin=origin,fixed_limit_ticks=limit,tilt_range=(lo,hi),at_release=at_release))
            if not after_release:
                self.check_hold()
        verify(current)
        if abs(current[4]-pose[4])>limit:
            raise Stop('BOARD_POSE','바닥 마커 재확인 전 카메라 각도가 달라졌습니다.',
                       details=dict(pose=current,expected=pose,tilt_limit_ticks=limit))
        goal=hi
        if goal-current[4]<3:
            return None
        self.emit('loading_markers_tilt_down',zone=zone,attempt=attempt,actual_tick=current[4],
                  target_tick=goal,tilt_limits=(lo,hi),at_release=at_release,after_release=after_release,
                  board_view=board_view)
        # The generic axis helper skips differences <=4 ticks. Here even
        # three ticks can bring the lower corners back inside the frame.
        target={1:current[0],5:goal}
        self.used.add(5)
        self.cam._prepare((5,),[('loading_station',target)],speed=90)
        try:
            self.cam.move('loading_station',target,(5,),monitor=lambda:verify(self.guard()),rate_deg_s=18)
        except RuntimeError as error:
            if isinstance(error,Stop) or str(error) not in ('Camera 5 stalled','Camera did not reach loading_station in time'):
                raise
        finally:
            self.freeze((5,))
        self.cancel.wait(.15)
        actual=self.guard(force=True)
        verify(actual)
        self.emit('loading_markers_tilt_measured',zone=zone,attempt=attempt,initial_tick=current[4],
                  target_tick=goal,actual_tick=actual[4],delta_ticks=actual[4]-current[4],
                  remaining_ticks=goal-actual[4],moved_down=actual[4]>current[4])
        self.register_floor_pitch(actual)
        # Drop the last buffered frame before starting a new stable window.
        self.fresh()
        return actual

    def align_slot_by_floor_markers(self, zone, carrying_reviewed,*,target_only=False):
        """With the camera down, align the identified bay using its floor tags."""
        self._clear_bay_alignment()
        origin=self.guard(force=True)
        if not self.travel_ready(origin):
            raise Stop('TRAVEL_HEIGHT','적재장 마커로 정렬하기 전에 팔을 주행 높이까지 올려야 합니다.')
        q=self.aim_at_floor(carrying_reviewed,'marker_pair')
        if not self.travel_ready(q) or max(abs(q[i]-origin[i]) for i in range(3 if self.floor_carry_view() else 4))>3:
            raise Stop('BOARD_POSE','마커용 카메라를 맞추는 중 팔 또는 집게 위치가 바뀌었습니다.')

        detected={}
        tag_sets={}
        tilt_attempts=0
        measured_pose=None
        def locate(frame):
            nonlocal measured_pose
            actual=self.guard()
            measured_pose=tuple(actual)
            if (not self.travel_ready(actual) or
                    max(abs(actual[i]-q[i]) for i in (0,1,2,3,4))>3):
                raise Stop('BOARD_POSE','적재장 마커를 찾는 중 주행 자세가 바뀌었습니다.')
            tags=detect_floor_tags(frame,zone=zone)
            detected.clear()
            detected.update(sorted(tags.items()))
            key=','.join(map(str,detected)) or 'none'
            tag_sets[key]=tag_sets.get(key,0)+1
            obs=bay_observation(tags,zone)
            if target_only and (obs is None or obs['zone']!=zone):
                # A neighboring pair is not permission to drive to another
                # lane during placement. The known bay's board can take over.
                return None
            return obs

        previous=None
        stalled=0
        step=0
        best_error=None
        not_converging=0
        while True:
            if (getattr(self,'held',None) or {}).get('floor_view_grip'):
                self.check_hold()
            try:
                stats={}
                tag_sets.clear()
                detected.clear()
                _,marker_frame,obs=self.measured_view('place.tag_pair',locate,(0.,4.,4.,4.,4.),timeout=1.6,
                                                      diagnostics=stats,required_frames=BOARD_ALIGNMENT_FRAMES)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                last=stats.get('_rejected_frame') or {}
                evidence=None
                if last.get('jpeg'):
                    try:
                        evidence=self.capture(f'floor-tags-{zone}-{step}-{tilt_attempts}',last)
                    except (OSError,ValueError) as e:
                        self.emit('loading_marker_capture_failed',zone=zone,reason=str(e))
                retry=(tilt_attempts<FLOOR_TAG_SEARCH_ATTEMPTS and q[4]<=FLOOR_TAG_SEARCH_MAX-3)
                self._last_floor_tag_failure=dict(zone=zone,expected_tags=ZONE_TAGS[zone],
                    visible_ids=sorted(detected),missing_ids=sorted(set(ZONE_TAGS[zone])-set(detected)),
                    camera_tick=q[4],search_upper_tick=FLOOR_TAG_SEARCH_MAX,tilt_attempts=tilt_attempts,
                    valid_frames=stats.get('valid_frames'),required_frames=stats.get('required_frames'))
                self.emit('loading_markers_recheck' if retry else 'loading_markers_fallback',
                          zone=zone,reason='no_stable_pair',step=step,tilt_attempts=tilt_attempts,
                          target_only=target_only,visible_ids=sorted(detected),
                          expected_ids=ZONE_TAGS[zone],missing_ids=sorted(set(ZONE_TAGS[zone])-set(detected)),
                          tag_sets_by_frame_count=dict(tag_sets),valid_frames=stats.get('valid_frames'),
                          required_frames=stats.get('required_frames'),longest_streak=stats.get('longest_valid_streak'),
                          rejection=stats.get('reason'),image=evidence,rejected_frame_id=last.get('frame_id'),
                          marker_centers_px=detected,camera_tilt=q[4])
                if not retry:
                    return False
                tilt_attempts+=1
                moved=self.lower_floor_marker_view(zone,origin,q,tilt_attempts)
                if moved is None:
                    self.emit('loading_markers_fallback',zone=zone,reason='tilt_limit',camera_tilt=q[4],
                              visible_ids=sorted(detected),expected_ids=ZONE_TAGS[zone])
                    return False
                if previous is not None and moved[4]!=q[4]:
                    # Keep wheel tracking in one camera frame, including
                    # when the pair disappeared immediately after a pulse.
                    prior,sign=previous
                    ids=list(prior['anchors'])
                    uv=np.float64([prior['anchors'][i] for i in ids])
                    xy=projected_tilt_pixels(uv,self.cfg['camera'],q[4],moved[4])
                    if not np.isfinite(xy).all():
                        raise Stop('BASE_TRACKING','카메라 하강 후 이전 마커 위치를 변환하지 못했습니다.')
                    previous=(dict(prior,anchors=dict(zip(ids,map(tuple,xy.tolist())))),sign)
                q=moved
                continue
            tilt_attempts=0
            error=obs['error_px']
            self.emit('loading_markers_seen',zone=zone,observed_zone=obs['zone'],
                      ids=obs['ids'],pair=obs['pair'],error_px=round(error,2),step=step)
            if previous is not None:
                prior,sign=previous
                shared=prior['anchors'].keys() & obs['anchors'].keys()
                signed=[sign*(prior['anchors'][i][0]-obs['anchors'][i][0]) for i in shared]
                if not signed or any(d < -7. or d > 62. for d in signed):
                    raise Stop('BASE_TRACKING','적재장 마커로 차체의 이동 방향이나 이동량을 확인하지 못했습니다.')
                stalled=stalled+1 if float(np.median(signed))<2. else 0
                if stalled>=3:
                    raise Stop('BASE_STALL','차체를 움직여도 적재장 마커 위치가 바뀌지 않았습니다.')
            if obs['zone']==zone:
                magnitude=abs(error)
                if magnitude<=COARSE_TOLERANCE_PX:
                    self._save_bay_alignment(zone,obs,measured_pose,marker_frame)
                    self.emit('loading_marker_zone_identified',zone=zone,ids=obs['ids'],pair=obs['pair'],step=step)
                    return True
                # Only the requested pair gives a measured position error.
                # A neighboring pair reports a fixed steering hint, not a
                # distance. Keep driving through neighbors with valid motion.
                if best_error is None or best_error-magnitude>=.5:
                    best_error=magnitude
                    not_converging=0
                else:
                    not_converging+=1
                if not_converging>=3:
                    detail=dict(zone=zone,step=step,error_px=round(error,2),best_error_px=round(best_error,2),
                                target_tolerance_px=COARSE_TOLERANCE_PX,readings_without_improvement=not_converging)
                    self.emit('loading_marker_alignment_not_converging',**detail)
                    raise Stop('BASE_ALIGNMENT_NOT_CONVERGING','차체는 움직였지만 목표 마커의 정렬 오차가 줄지 않았습니다.',
                               details=detail)
            sign=1 if error>0 else -1
            self.alignment_pulse(float(np.clip(error,-36.,36.)),True,True,
                                 previous_sign=previous[1] if previous is not None else None)
            previous=(obs,sign)
            step+=1

    def begin_loading_approach(self,q):
        """Admit an already-held cube on the loading side, never an empty-jaw start."""
        actual=self.guard(force=True)
        if max(abs(a-b) for a,b in zip(q,actual))>2 or not 20<=actual[0]<=80:
            raise Stop('LOADING_APPROACH_POSE','적재장을 보는 정지 자세에서만 구역 이동을 시작할 수 있습니다.',
                       details=dict(pose=actual,initial=q))
        load=self.bus.read2(4,60)&1023
        goal=self.bus.read2(4,42)
        if not (goal==392 and 393<=actual[3]<=412):
            raise Stop('LOADING_APPROACH_GRIP','이미 큐브를 잡고 있는 집게 상태를 확인하지 못했습니다.',
                       details=dict(pose=actual,jaw_goal=goal,jaw_load=load))
        self.region=self.destination
        if not self.travel_ready(actual):
            prior=self.loading_approach_checkpoint(actual)
            if prior is None:
                raise Stop('TRAVEL_HEIGHT','주행 높이 또는 직전 구역 이동의 놓기 직전 자세가 아닙니다.',
                           details=dict(pose=actual))
            self.region=prior
        self.held=dict(tick=actual[3],source='warehouse',lift_proven=True,
                       verified_shoulder_lead=True,stationary_board_origin=actual)
        if not self.travel_ready(actual):
            self.emit('loading_approach_raising',pose=actual,previous_zone=self.region.zone)
            # The measured pose matches our previous non-contact approach.
            # Retract up the existing loaded departure path before driving.
            super().to_high(self.held)
        q=self.guard(force=True)
        if not self.travel_ready(q):
            raise Stop('TRAVEL_HEIGHT','구역 이동 전에 큐브를 운반 높이까지 올리지 못했습니다.',
                       details=dict(pose=q))
        if not 544<=q[4]<=560:
            self.pitch_over_aligned_bay(552)
        self.check_hold()

    def begin_held_placement(self,initial):
        """Continue from the stopped, loaded wall view without regripping or turning."""
        q=self.guard(force=True)
        pan=pan_goal(self.target['release'][0])
        wall_tilt_range=(LOADING_WALL_MIN_TILT_TICK,self.p['marker_tilt']+13)
        goal=self.bus.read2(4,42)
        load=self.bus.read2(4,60)&1023
        if (max(abs(a-b) for a,b in zip(q,initial))>2 or abs(q[0]-pan)>6
                or not wall_tilt_range[0]<=q[4]<=wall_tilt_range[1] or not self.travel_ready(q)
                or goal!=392 or not 393<=q[3]<=412):
            raise Stop('HELD_PLACEMENT_START','목표 적재장을 보면서 큐브를 잡고 있는 운반 자세가 아닙니다.',
                           details=dict(pose=q,initial=initial,pan_target=pan,pan_limit_ticks=6,
                                        tilt_target=LOADING_WALL_TILT_TICK,tilt_range=wall_tilt_range,
                                        travel_band=TRAVEL_BAND,jaw_goal=goal,jaw_load=load))
        self.region=self.destination
        self.held=dict(tick=q[3],source='warehouse',lift_proven=True,verified_shoulder_lead=True)
        def observe(frame):
            actual=self.guard(force=True)
            if (max(abs(a-b) for a,b in zip(q,actual))>2 or not self.travel_ready(actual)
                    or self.bus.read2(4,42)!=392):
                return None
            edge=self.carry_edge_at(frame,actual)
            if edge is None:
                return None
            return dict(edge=edge,pose=actual,stability_coordinates=[edge['cx'],edge['bottom'],edge['tilt']])
        item,_,reading=self.measured_view('place.held',observe,(3.,3.,2.),timeout=2.6,axes=TRANSPORT_VIEW_AXES,required_frames=2)
        self.record_carry_height(self.held,reading['pose'])
        self.emit('held_placement_start_verified',pose=reading['pose'],edge=reading['edge'],
                  frame_id=item.get('frame_id'),jaw_load=load)

    def loading_approach_checkpoint(self,q):
        folder=self.evidence.parent
        logs=(p for p in folder.glob('*.jsonl') if p.stem!=self.evidence.name and
              re.fullmatch(r'(?:transfer|warehouse-view|loading-approach)-[0-9a-f]{12}',p.stem))
        last=max(logs,key=lambda p:p.stat().st_mtime_ns,default=None)
        if last is None or not last.name.startswith('loading-approach-'):
            return None
        try:
            rows=[json.loads(line) for line in last.read_text(encoding='utf-8').splitlines()]
        except (OSError,ValueError):
            return None
        if not rows or rows[0].get('color')!=self.color or rows[-1].get('event')!='loading_approach_ready':
            return None
        saved=rows[-1].get('pose')
        if (not isinstance(saved,list) or len(saved)!=5 or not all(type(v) is int for v in saved)
                or max(abs(a-b) for a,b in zip(q,saved))>2):
            return None
        zone,layer=rows[0].get('zone'),rows[0].get('layer')
        return Slot(zone,layer) if zone in (1,2,3) and layer in (1,2,3) else None

    def reframe_loading_symbols(self,target,carrying_reviewed):
        """Change only camera pitch, remaining in the upper wall-symbol view."""
        before=self.guard(force=True)
        if not self.travel_ready(before):
            raise Stop('TRAVEL_HEIGHT','벽 표식을 다시 보기 전에 운반 자세를 확인하지 못했습니다.')
        pitch=self.pitch_over_aligned_bay if carrying_reviewed else lambda goal:self.axis(5,goal,True)
        try:
            pitch(target)
        except RuntimeError as error:
            if isinstance(error,Stop) or str(error) not in ('Camera 5 stalled','Camera did not reach loading_station in time'):
                raise
            self.freeze((5,))
        q=self.guard(force=True)
        if (not self.travel_ready(q) or max(abs(q[j]-before[j]) for j in range(4))>3
                or not LOADING_WALL_MIN_TILT_TICK<=q[4]<=self.p['marker_tilt']+13):
            raise Stop('LOADING_SYMBOL_POSE','벽 표식을 다시 보는 중 카메라 또는 팔 자세가 확인 범위를 벗어났습니다.',
                       details=dict(pose=q,from_pose=before))
        self.emit('loading_symbol_camera_reframe',target=target,actual=q[4],from_tilt=before[4])
        return abs(q[4]-before[4])>=3

    def raise_loading_symbol_view(self):
        """Lift the held cube out of the wall view while the base is stopped."""
        q=self.guard(force=True)
        bay_pan=self.target['release'][0]
        if (self.held is None or not self.held.get('lift_proven') or not isinstance(self.region,Slot)
                or self.region.zone not in (1,2,3) or not self.travel_ready(q)
                or not max(20,bay_pan-10)<=q[0]<=bay_pan+6
                or not LOADING_WALL_MIN_TILT_TICK<=q[4]<=self.p['marker_tilt']+13):
            return False
        if self.drive is not None:
            self.drive.stop()
        self.check_hold()
        origin=tuple(q)
        x,z=tip(self.model,q[1:3])
        # Leave room at both encoder bounds, so the wheels can still use
        # the ordinary travel posture after this stationary visibility lift.
        for goal in ((595,350),(596,350),(595,349)):
            gx,gz=tip(self.model,goal)
            if gz-z<2.5 or self.transport_turn_wall_margin(goal)<=0.:
                continue
            path=[(s,e) for s in range(min(q[1],goal[0]),max(q[1],goal[0])+1)
                  for e in range(min(q[2],goal[1]),max(q[2],goal[1])+1)]
            points=[]
            for p in path:
                px,pz=tip(self.model,p)
                if (not at_travel_height(*p) or abs(px-x)>6. or pz<z-.6 or
                        self.transport_turn_wall_margin(p)<=0.):
                    break
                points.append((px,pz))
            else:
                # The wheels are stopped. Include two ticks of joint play
                # along the lift, even across a wheel-travel boundary.
                for shoulder in range(min(q[1],goal[0])-2,max(q[1],goal[0])+3):
                    for elbow in range(min(q[2],goal[1])-2,max(q[2],goal[1])+3):
                        pair=(shoulder,elbow)
                        px,pz=tip(self.model,pair)
                        if (abs(px-x)<=6. and z-.6<=pz<=gz+1.7 and
                                self.transport_turn_wall_margin(pair)>0.):
                            points.append((px,pz))
                coords=np.asarray(points)
                radial=tuple(map(float,(coords[:,0].min()-.6,coords[:,0].max()+.6)))
                vertical=tuple(map(float,(coords[:,1].min()-.6,coords[:,1].max()+.6)))
                break
        else:
            self.emit('loading_symbol_cargo_raise_unavailable',pose=q)
            return False

        excursion_logged=False
        def fixed_arm_view(p):
            nonlocal excursion_logged
            for j,axis,tolerance in ((0,'회전축',10),(3,'집게',2),(4,'카메라',2)):
                delta=abs(p[j]-origin[j])
                if delta>tolerance:
                    raise Stop('ARM_TRACKING','벽 표식 확인 중 {} 변화가 {}눈금으로 허용치 {}눈금을 넘었습니다.'.format(axis,delta,tolerance),
                               details=dict(pose=p,origin=origin,axis=axis,delta_ticks=delta,limit_ticks=tolerance))
            traveling=self.travel_ready(p)
            margin=self.transport_turn_wall_margin(p[1:3])
            if not math.isfinite(margin) or margin<=0.:
                raise Stop('ARM_TRACKING','벽 표식 확인 중 팔 또는 큐브의 경로가 도로벽과 겹칩니다.',
                           details=dict(pose=p,wall_margin_mm=margin))
            if not traveling and not excursion_logged:
                self.emit('loading_symbol_stationary_adjustment',pose=p,origin=origin,goal=goal,
                          wall_margin_mm=round(margin,2),travel_band=TRAVEL_BAND)
                excursion_logged=True

        def gained(p):
            # Height ends the stationary lift. Wheel permission is checked
            # separately after the servos have settled.
            return tip(self.model,p[1:3])[1]>=gz-1.

        self.emit('loading_symbol_cargo_raise_started',zone=self.region.zone,pose=q,target=goal,target_height_mm=round(gz,2))
        self._symbol_raise_monitor=fixed_arm_view
        try:
            try:
                self.arm(goal,radial,vertical,True,monitor=fixed_arm_view,finish_at_feedback=gained)
            except Stop as error:
                if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                    raise
            actual=self.check_hold()
            fixed_arm_view(actual)
            if not self.travel_ready(actual):
                # Re-read after freezing. A one-sample recoil often settles
                # without a new motor command.
                self.cancel.wait(.12)
                self.guard(force=True)
                actual=self.check_hold()
                fixed_arm_view(actual)
            if not self.travel_ready(actual):
                # Aim inside the travel band instead of chasing its edge.
                # Keep the lift high and check both possible joint leads.
                center=(597,TRANSPORT_TURN_ELBOW_RECENTER_TICK)
                corners=[(s,e) for s in (actual[1],center[0]) for e in (actual[2],center[1])]
                coords=np.array([tip(self.model,pair) for pair in corners])
                clearance=min(self.transport_turn_wall_margin(pair) for pair in corners)
                if not math.isfinite(clearance) or clearance<=0. or max(abs(coords[:,0]-x))>6.:
                    raise Stop('ARM_PATH','표식 확인 후 주행 자세로 복귀할 경로가 벽 여유 또는 도달 범위를 벗어납니다.',
                               details=dict(pose=actual,target=center,margin_mm=clearance,
                                            radial_delta_mm=float(max(abs(coords[:,0]-x))),radial_limit_mm=6.))
                self.emit('loading_symbol_travel_recenter',pose=actual,target=center,travel_band=TRAVEL_BAND)
                self.arm(center,(float(coords[:,0].min()-.6),float(coords[:,0].max()+.6)),
                         (float(coords[:,1].min()-.6),float(coords[:,1].max()+.6)),True,
                         monitor=fixed_arm_view,finish_at_feedback=lambda p:self.travel_ready(p))
                actual=self.check_hold()
                fixed_arm_view(actual)
                if not self.travel_ready(actual):
                    raise Stop('TRAVEL_HEIGHT','표식 확인 후 주행 자세 복귀 미완료. 어깨 {} ({}~{}), 팔꿈치 {} ({}~{}).'.format(actual[1],*TRAVEL_BAND[0],actual[2],*TRAVEL_BAND[1]),
                               details=dict(pose=actual,target=center,travel_band=TRAVEL_BAND))
            if excursion_logged:
                self.emit('loading_symbol_travel_restored',pose=actual,travel_band=TRAVEL_BAND)
        finally:
            self._symbol_raise_monitor=None
        if tip(self.model,actual[1:3])[1]-z<2.:
            self.emit('loading_symbol_cargo_raise_not_reached',pose=actual,origin=q,target=goal,
                      raised_mm=round(tip(self.model,actual[1:3])[1]-z,2))
            return False
        self.ensure_visible(high=True)
        self.emit('loading_symbol_cargo_raise_verified',pose=actual,raised_mm=round(tip(self.model,actual[1:3])[1]-z,2))
        return True

    def try_clear_wall_symbol(self,zone,reason):
        if (getattr(self,'_symbol_raise_attempted',False) or not getattr(self,'held',None)
                or not self.held.get('lift_proven')):
            return False
        self._symbol_raise_attempted=True
        self.emit('loading_symbol_check_occlusion',zone=zone,reason=reason)
        return self.raise_loading_symbol_view()

    def align_loading_symbols(self,zone,carrying_reviewed):
        self._wall_track=WallSymbolTrack(zone)
        try:
            self._scan_loading_symbols(zone,carrying_reviewed)
            if self._wall_track.inferred_from_circle or self._wall_track.inferred_from_flanks:
                source='square_and_triangle' if self._wall_track.inferred_from_flanks else 'circle_and_right_guide'
                self.emit('loading_zone_pending_floor_tags',zone=zone,source=source,
                          required_tags=ZONE_TAGS[zone])
                return True
            self.emit('loading_symbol_zone_identified',zone=zone,
                      symbol={1:'square',2:'circle',3:'triangle'}[zone])
            return self._wall_track.recovered or self._wall_track.arrived_from_history
        finally:
            self._wall_track=None

    def _scan_loading_symbols(self,zone,carrying_reviewed):
        wall_angle=self.p['marker_tilt']
        symbol={1:'square',2:'circle',3:'triangle'}[zone]
        last=None
        self._symbol_raise_attempted=False
        for target_tilt in (LOADING_WALL_TILT_TICK,wall_angle-9,wall_angle+9):
            angle_changed=self.reframe_loading_symbols(target_tilt,carrying_reviewed)
            if target_tilt!=LOADING_WALL_TILT_TICK and not angle_changed:
                continue
            while True:
                try:
                    if self.align_slot(zone,True,symbol_approach=True) is True:
                        return
                    raise Stop('BAY_NOT_VISIBLE','요청한 구역의 벽 표식 또는 연결된 유도선을 확인하지 못했습니다.')
                except Stop as error:
                    if error.code not in ('VISION_UNSTABLE','BAY_NOT_VISIBLE','CUBE_NOT_VISIBLE'):
                        raise
                    last=error
                    self._wall_track.interrupted=True
                    self.emit('loading_symbol_scan_miss',zone=zone,expected_symbol=symbol,
                              requested_pitch=target_tilt,code=error.code)
                if last.code=='CUBE_NOT_VISIBLE' or not self.try_clear_wall_symbol(zone,last.code):
                    break
        if carrying_reviewed:
            try:
                if self.alternate_guide_alignment(zone) is True:
                    return
            except Stop as error:
                if error.code not in ('VISION_UNSTABLE','BAY_NOT_VISIBLE','CUBE_NOT_VISIBLE'):
                    raise
                last=error
        raise Stop('LOADING_SYMBOL_NOT_CONFIRMED','요청한 적재 구역을 벽 표식으로 확인하지 못해 바닥을 보지 않았습니다.',
                   details=dict(zone=zone,expected_symbol=symbol,last_code=getattr(last,'code',None))) from last

    def view(self, location, hold=None):
        if location=='warehouse' or hold is None or not hold.get('lift_proven'):
            return self._view_location(location,hold)
        self._loading_navigation=True
        try:
            return self._view_location(location,hold)
        finally:
            self._loading_navigation=False

    def _view_location(self, location, hold=None):
        self.warehouse_scan_reference=None
        if location == 'warehouse':
            self.verified_warehouse_face_pan=None
            self.last_warehouse_align_sign=None
            q=self.guard(force=True)
            if hold is None and self.held is None and not self.empty_ready_at_height(q):
                q=self.prepare_empty_pan(q,self.p['warehouse_pan'])
            empty_raised=(hold is None and self.held is None and self.empty_ready_at_height(q))
            from_loading=self.starting_from_loading_view(q)
            on_warehouse_side=warehouse_start_pan_ok(q[0]) and 465<=q[3]<=490
            open_goal_min=vis.WAREHOUSE_PREP_OPEN_MIN_TICK-1 if from_loading else 464
            if (empty_raised and (from_loading or on_warehouse_side)
                    and vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=490
                    and open_goal_min<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK):
                self.region=location
                self.drive_time=0.
                self.last_pad=None
                self.wing_verified=False
                if from_loading:
                    # A single right look at the current tilt. Frame and
                    # confirm the warehouse only after the pan ends.
                    self.emit('warehouse_right_look_from_loading',pose=q,target_pan=self.p['warehouse_pan'])
                    self.axis(1,self.p['warehouse_pan'],False)
                    self.axis(5,self.p['warehouse_tilt'],False)
                elif getattr(self,'_center_recheck',None) is None:
                    self.axis(5,self.p['warehouse_tilt'],False)
                    self.axis(1,self.p['warehouse_pan'],False)
                self.confirm_warehouse_view()
                self.emit('view_ready',location=location)
                return
            return super().view(location, hold)
        self._warehouse_startup_handoff = None
        self.region = location
        pan, _, _, tilt = self.target['release']
        carrying_reviewed=bool(hold and hold.get('verified_shoulder_lead'))
        direct_left_view=bool(hold and hold.get('lift_proven') and
                              (hold.get('continuous_transfer_route') or hold.get('source')=='warehouse'))
        if direct_left_view:
            # Reuse the dashboard's calibrated left view in this active
            # transfer. A second HTTP job would reacquire the same hardware.
            from look_around import load_view_left
            left=load_view_left()
            self.turn_with_verified_cargo(pan_goal(pan if left is None else left),direct_left_view=True)
        elif carrying_reviewed:
            self.turn_with_verified_cargo(pan_goal(pan))
        else:
            self.axis(1,pan_goal(pan),True)
            if hold is not None and self.held is hold and hold.get('lift_proven'):
                hold['transport_turn_completed']=True
        self.finish_loading_alignment(location,carrying_reviewed or direct_left_view)

    def finish_loading_alignment(self,location,carrying_reviewed):
        # First identify the lane with its wall symbol at the raised camera
        # angle. Floor tags are only for positioning in that selected bay.
        require_pair=self.align_loading_symbols(location.zone,carrying_reviewed)
        hold=getattr(self,'held',None)
        if not (hold and hold.get('lift_proven') and (hold.get('close_confirmed') or hold.get('verified_shoulder_lead'))
                and getattr(self,'region',None)==location==self.destination):
            return self.align_loading_floor(location,carrying_reviewed,require_pair)
        if hold.get('continuous_transfer_route') and hold.get('transport_turn_completed'):
            self.aim_loading_bay_pan()
        origin=tuple(self.guard(force=True))
        last=(hold.get('transport_grip_view') or {}).get('pose')
        jaw=last[3] if last and max(abs(last[i]-origin[i]) for i in (0,1,2,4))<=3 else origin[3]
        hold['floor_view_grip']=dict(origin=origin,jaw=jaw)
        try:
            while True:
                try:
                    self.align_loading_floor(location,carrying_reviewed,require_pair)
                    self.check_hold()
                    return
                except FloorGripReview as error:
                    self.review_floor_grip(error)
                    # Re-read the tags and board after moving the camera. Never
                    # replay a wheel command calculated from the previous view.
        except Exception:
            hold.pop('floor_view_grip',None)
            raise

    def aim_loading_bay_pan(self):
        """Keep the left heading while switching from wall symbols to floor tags."""
        anchor=self.check_hold()
        target=pan_goal(self.target['release'][0])
        if abs(anchor[0]-target)<=LOADED_LEFT_PAN_TOLERANCE_TICKS:
            return
        def hold_pose():
            q=self.check_hold()
            if not self.travel_ready(q) or max(abs(q[j]-anchor[j]) for j in (1,2,4))>3:
                raise Stop('ARM_TRACKING','적재 구역 각도를 맞추는 중 팔의 운반 자세가 달라졌습니다.',
                           details=dict(pose=q,origin=anchor,target_pan=target))
            return q
        hold_pose()
        goal={1:target,5:anchor[4]}
        self.used.add(1)
        try:
            self.cam._prepare((1,),[('loading_bay',goal)],speed=125)
            self.follow_loaded_pan(target,anchor,hold_pose,phase='bay_floor_heading')
        finally:
            self.freeze((1,))

    def review_floor_grip(self,error):
        self.freeze((5,))
        floor=self.held['floor_view_grip']
        if floor.get('reviewed'):
            raise Stop('HOLD_CHANGED','밑변 재확인 후 집게 상태가 다시 달라졌습니다.',details=error.details) from error
        self.emit('loading_floor_grip_recheck',**error.details)
        _,_,actual=self.reacquire_warehouse_carry_view(self.held,at_loading_bay=True)
        floor.update(reviewed=True,jaw=actual[3],logged=False)

    def align_loading_floor(self,location,carrying_reviewed,require_pair):
        for attempt in range(2):
            try:
                return self._align_loading_floor_once(location,carrying_reviewed,require_pair or attempt>0)
            except Stop as exc:
                if (attempt or exc.code!='BOARD_MARKER_MOVED' or self.region!=location
                        or not self.travel_ready(self.guard(force=True))):
                    raise
                self.emit('loading_marker_realign',zone=location.zone,layer=location.level,
                          details=getattr(exc,'details',{}))

    def _align_loading_floor_once(self,location,carrying_reviewed,require_pair):
        # A wheel correction invalidates all image offsets from the last view.
        self.loading_board_lock=None
        self._floor_seat_board_anchors=()
        self._floor_projection=None
        self._floor_down_active=False
        self._last_floor_tag_failure=None
        marker_ok=self.align_slot_by_floor_markers(location.zone,carrying_reviewed,target_only=True)
        if not marker_ok and (require_pair or location.zone==1 or getattr(self,'loading_approach_only',False)
                              or getattr(self,'held_placement_only',False)):
            detail=self._last_floor_tag_failure or dict(zone=location.zone,expected_tags=ZONE_TAGS[location.zone])
            reason='{}번 구역 바닥 마커 {} 확인 실패.'.format(location.zone,ZONE_TAGS[location.zone])
            if 'visible_ids' in detail:
                reason+=' 확인 {}, 누락 {}, 하강 재확인 {}회, 카메라 {}눈금(상한 {}).'.format(
                    detail['visible_ids'],detail['missing_ids'],detail['tilt_attempts'],detail['camera_tick'],FLOOR_TAG_SEARCH_MAX)
            raise Stop('LOADING_TARGET_TAGS',reason,details=detail)
        # Keep the marker view. Reverting to the taught angle can crop a tag.
        self.align_loading_board(location)

    def board_after_pitch_miss(self,location,*,allow_base):
        """Check fresh images at rest before retrying an incomplete tilt command."""
        self.freeze((5,))
        origin=self.check_hold()
        if self.region!=location or self.destination!=location:
            return False
        try:
            _,_,shift=self.measured_view('place.pitch',self.read_loading_board,(3.,3.),timeout=2.,
                                  required_frames=BOARD_ALIGNMENT_FRAMES)
        except Stop as error:
            if error.code=='VISION_UNSTABLE':
                return False
            raise
        actual=self.check_hold()
        if max(abs(a-b) for a,b in zip(origin,actual))>2:
            raise Stop('BOARD_POSE','적재판 영상 확인 중 팔이나 카메라가 움직였습니다.',
                       details=dict(origin=origin,actual=actual,limit_ticks=2))
        return board_image_aligned(shift,location,allow_base)

    def stable_board_view(self,read,*args,**kwargs):
        """Reframe only a missing board observation at a stationary handoff.

        Never move the camera from a per-frame detector, during a motor leg,
        or because an intact pair disagrees with the guide measurement.
        """
        kwargs.setdefault('required_frames',BOARD_ALIGNMENT_FRAMES)
        origin=None
        for attempt in range(FLOOR_TAG_SEARCH_ATTEMPTS+1):
            self._missing_board_tags=None
            try:
                return self.measured_view('place.board',read,*args,**kwargs)
            except Stop as error:
                missing=self._missing_board_tags
                if (error.code!='VISION_UNSTABLE' or not missing or attempt==FLOOR_TAG_SEARCH_ATTEMPTS
                        or not self.held or self.region!=self.destination or getattr(self,'_floor_touchdown',None)):
                    raise
                q=self.guard(force=True)
                origin=origin or q
                self.emit('loading_board_tags_recheck',zone=self.destination.zone,missing_ids=missing,
                          actual_tick=q[4],attempt=attempt+1)
                moved=self.lower_floor_marker_view(self.destination.zone,origin,q,attempt+1,board_view=True)
                if moved is None:
                    raise
                if moved[4]!=q[4]:
                    self.loading_board_lock=None
                    self._floor_seat_board_anchors=()

    def _clear_bay_alignment(self):
        self._bay_alignment=None
        self.loading_board_lock=None
        self._floor_seat_board_anchors=()

    def _save_bay_alignment(self,zone,obs,pose,frame):
        # Called only after a stable, in-band pair, never for a steering hint.
        slot=getattr(self,'destination',None)
        hold=getattr(self,'held',None)
        if (not hold or slot is None or slot.zone!=zone or self.region!=slot or pose is None
                or tuple(obs['pair'])!=ZONE_TAGS[zone] or not isinstance(frame,np.ndarray)):
            return
        self._bay_alignment=dict(slot=slot,hold=hold,pose=pose,frame=frame.copy(),
            tags={i:tuple(obs['anchors'][i]) for i in ZONE_TAGS[zone]},error=float(obs['error_px']))

    def _retained_bay_shift(self,frame,tags,reference_tilt):
        """Measure drift from the last aligned pair, never from a previous fallback."""
        saved=getattr(self,'_bay_alignment',None)
        if saved is None:
            return None
        if (self.region!=saved['slot'] or self.destination!=saved['slot']
                or self.held is not saved['hold'] or self.held is None):
            self._clear_bay_alignment()
            return None
        q=self.q()
        pan,tilt=saved['pose'][0],saved['pose'][4]
        actual=q[4] if reference_tilt is None else reference_tilt
        if abs(q[0]-pan)>3 or abs(actual-tilt)>45:
            return None
        shared=[i for i in saved['tags'] if i in tags]
        if not shared:
            return None
        xy=np.float64([tags[i] for i in shared])
        if actual!=tilt:
            xy=projected_tilt_pixels(xy,self.cfg['camera'],actual,tilt)
        if not np.isfinite(xy).all():
            return None
        steps=xy-np.float64([saved['tags'][i] for i in shared])
        delta=np.mean(steps,axis=0)
        drift=self.wall.guide_drift(saved['frame'],frame) if actual==tilt else None
        if (np.any(np.max(np.abs(steps),axis=0)>FLOOR_TAG_SHIFT_LIMIT_PX)
                or np.any(np.ptp(steps,axis=0)>FLOOR_TAG_AGREEMENT_PX)
                or (drift is not None and np.any(np.abs(drift-delta)>FLOOR_TAG_AGREEMENT_PX))):
            detail=dict(zone=self.destination.zone,ids=shared,shift_px=steps.tolist(),
                        max_shift_px=FLOOR_TAG_SHIFT_LIMIT_PX,agreement_px=FLOOR_TAG_AGREEMENT_PX,
                        guide_shift_px=None if drift is None else np.asarray(drift).tolist())
            self._clear_bay_alignment()
            raise Stop('BOARD_MARKER_MOVED','정렬한 마커와 현재 적재판 위치가 달라 재정렬이 필요합니다.',
                       details=detail)
        if not saved.get('reported'):
            self.emit('loading_marker_alignment_retained',zone=self.destination.zone,layer=self.destination.level,
                      aligned_error_px=saved['error'],visible_ids=shared,shift_px=steps.tolist())
            saved['reported']=True
        # Offsets are relative to the accepted pose. Applying the old centering
        # error a second time would move the base after a successful alignment.
        return dict(cx=float(delta[0]),bottom=float(delta[1]),guide=False,
                    anchor_method='aligned_floor_tags',aligned_error_px=saved['error'])

    def read_loading_board(self,frame,*,tags=None,reference_tilt=None):
        if tags is None:
            tags=detect_floor_tags(frame,zone=self.destination.zone)
        zone=self.destination.zone
        observed=bay_observation(tags,zone)
        self._missing_board_tags=sorted(set(ZONE_TAGS[zone])-set(tags)) if observed is None else None
        if observed is not None and observed['zone'] not in (0,zone):
            return None
        if all(i in tags for i in ZONE_TAGS[zone]) and (observed is None or observed['zone']!=zone):
            return None
        lock=getattr(self,'loading_board_lock',None)
        prefer_sides=bool(self.held and self.held.get('checked_floor_seat'))
        anchors=getattr(self,'_floor_seat_board_anchors',()) if prefer_sides and self.region==self.destination and self.destination.level==1 else ()
        if anchors:
            q=self.q()
            if reference_tilt is not None:
                q=(*q[:4],reference_tilt)
            usable=sorted((a for a in anchors if max(abs(q[i]-a[2][i]) for i in (0,4))<=1),
                          key=lambda a:sum(abs(q[i]-a[2][i]) for i in (0,4)))
            conflicts=[]
            for anchor in usable:
                shift=self.read_floor_fixed_flank(anchor,frame,tags,conflicts=conflicts)
                if conflicts:
                    return None
                if shift is not None:
                    return shift
            # A new absolute guide measurement is valid only at the locked
            # camera pose. Do not apply a stale offset after a camera move.
            found=self.wall.read(self.floor_reference_frame(frame) if reference_tilt is None else frame) if usable else None
            return found or self._retained_bay_shift(frame,tags,reference_tilt)
        found=self.wall.read(self.floor_reference_frame(frame) if reference_tilt is None else frame)
        if (getattr(self,'_floor_down_active',False) and found is not None
                and abs(found['bottom'])>board_vertical_limit_px(self.destination)
                and all(i in tags for i in ZONE_TAGS[zone])):
            # A pitch-dependent guide offset must not tilt a confirmed pair out of view.
            retained=self._retained_bay_shift(frame,tags,reference_tilt)
            if retained is not None:
                return retained
        if lock is None or (found is not None and not prefer_sides):
            return found or self._retained_bay_shift(frame,tags,reference_tilt)
        reference,shift,pose=lock
        q=self.q()
        if reference_tilt is not None:
            q=(*q[:4],reference_tilt)
        if max(abs(q[i]-pose[i]) for i in (0,4))>1:
            return found or self._retained_bay_shift(frame,tags,reference_tilt)
        conflicts=[]
        tracked=self.read_floor_fixed_flank(self.floor_fixed_flank_anchor(reference,shift,pose),
                                            frame,tags,conflicts=conflicts)
        if conflicts:
            return None
        return tracked or found or self._retained_bay_shift(frame,tags,reference_tilt)

    def floor_fixed_flank_anchor(self,reference,shift,pose):
        tags=detect_floor_tags(reference,zone=self.destination.zone)
        selected=bay_observation(tags,self.destination.zone)
        tags={i:tags[i] for i in ZONE_TAGS[self.destination.zone]} if (
            selected is not None and selected['zone']==self.destination.zone and
            abs(selected['error_px'])<=COARSE_TOLERANCE_PX) else {}
        return reference,dict(shift),tuple(pose),tags

    def remember_floor_fixed_flank(self,reference,shift,pose):
        # Only independent guide matches can establish an absolute
        # anchor. Keeping the high and hover frames avoids chaining errors
        # through progressively more occluded low frames.
        if shift.get('anchor_method'):
            return
        anchors=getattr(self,'_floor_seat_board_anchors',())
        self._floor_seat_board_anchors=(*anchors[-1:],self.floor_fixed_flank_anchor(reference,shift,pose))
        self.emit('zone{}_fixed_flank_saved'.format(self.destination.zone),pose=pose,has_bay_tags=bool(self._floor_seat_board_anchors[-1][3]))

    def read_floor_fixed_flank(self,anchor,frame,tags=None,*,conflicts=None):
        reference,shift,_,prior_tags=anchor
        d=self.wall.guide_drift(reference,frame)
        if prior_tags:
            tags=detect_floor_tags(frame,zone=self.destination.zone) if tags is None else tags
            pair=ZONE_TAGS[self.destination.zone]
            if all(i in tags for i in pair):
                steps=np.array([np.subtract(tags[i],prior_tags[i]) for i in pair])
                delta=[dict(id=i,dx_px=float(x),dy_px=float(y)) for i,(x,y) in zip(pair,steps)]
                def reject(reason,actual,limits):
                    if conflicts is not None:
                        conflicts.append(reason)
                    data=dict(zone=self.destination.zone,markers=delta,limit_xy_px=list(limits),
                              actual_abs_xy_px=actual.tolist(),excess_xy_px=np.maximum(actual-limits,0.).tolist())
                    if not record_floor_tag_rejection(reason,data):
                        self.emit('floor_tag_tracking_rejected',reason=reason,**data)
                    return None
                max_shift=np.max(np.abs(steps),axis=0)
                if np.any(max_shift>FLOOR_TAG_SHIFT_LIMIT_PX):
                    return reject('floor_tag_displacement',max_shift,FLOOR_TAG_SHIFT_LIMIT_PX)
                disagreement=np.abs(steps[0]-steps[1])
                if np.any(disagreement>FLOOR_TAG_AGREEMENT_PX):
                    return reject('floor_tag_pair_disagreement',disagreement,FLOOR_TAG_AGREEMENT_PX)
                tag_shift=steps.mean(axis=0)
                if d is not None and np.any(np.abs(d-tag_shift)>FLOOR_TAG_AGREEMENT_PX):
                    return reject('guides_and_tags_disagree',np.abs(d-tag_shift),FLOOR_TAG_AGREEMENT_PX)
                # Each tag already passed the displacement limit, so their
                # mean cannot exceed it. The separate gate below is guide-only.
                return dict(cx=float(shift['cx']+tag_shift[0]),bottom=float(shift['bottom']+tag_shift[1]),
                            guide=True,anchor_method='fixed_floor_tags',markers=delta)
        if d is None:
            return None
        absolute=np.abs(d)
        outside=bool(np.any(absolute>FLOOR_GUIDE_SHIFT_LIMIT_PX))
        data=dict(zone=self.destination.zone,dx_px=float(d[0]),dy_px=float(d[1]),
                  actual_abs_xy_px=absolute.tolist(),limit_xy_px=list(FLOOR_GUIDE_SHIFT_LIMIT_PX),
                  excess_xy_px=np.maximum(absolute-FLOOR_GUIDE_SHIFT_LIMIT_PX,0.).tolist())
        self.emit('floor_guide_shift',within_limit=not outside,**data)
        if outside:
            record_floor_tag_rejection('guide_displacement',data)
            self._missing_board_tags=None  # A measured guide shift is not a missing tag.
            if conflicts is not None:
                conflicts.append('guide_displacement')
            return None
        return dict(cx=float(shift['cx']+d[0]),bottom=float(shift['bottom']+d[1]),guide=True,anchor_method='guide_intersections')

    def recover_loading_board_pitch(self,target,initial,*,fine=False,reframe=False):
        _,shoulder,elbow,release_tilt=self.target['release']
        actual=self.check_hold()
        x,z=tip(self.model,actual[1:3])
        seat_x,seat_z=tip(self.model,(shoulder,elbow))
        hover_x=seat_x+self.target['depth_correction_mm']
        hover_z=loading_hover_height(self.destination,seat_z)
        at_hover=(133.<=x<=152. and 81.<=z<=93. if self.region==Slot(1,1) else
                  abs(x-hover_x)<=8. and -5.<=z-hover_z<=7.)
        if (self.region!=self.destination
                or not (self.travel_ready(actual) or at_hover)
                or not release_tilt-10<=target<=release_tilt+5
                or max(abs(actual[i]-initial[i]) for i in range(4))>3):
            raise Stop('BOARD_POSE','큐브를 든 채 카메라만 보정할 수 있는 자세가 아닙니다.')
        self.settle_transfer_tilt(target,actual,holding=True,window=(release_tilt-18,release_tilt+17),
                                  prefix=f'zone{self.region.zone}_board_takeup',lead_ticks=4 if fine else 9,reframe=reframe)

    def hover_close_enough(self,pose,origin,x,z):
        px,pz=tip(self.model,pose[1:3])
        return (self.region==self.destination and self.held is not None and self.held.get('lift_proven')
                and max(abs(pose[j]-origin[j]) for j in (0,4))<=2
                and abs(px-x)<=3. and 0.<=pz-z<=3.5)

    def recheck_hover_board(self,anchor,hover):
        """Check the same guide intersections or floor tags after the camera looks down again."""
        reference,shift,pose=anchor
        actual=self.check_hold()
        if max(abs(actual[j]-hover[j]) for j in range(3 if self.floor_carry_view() else 4))>2:
            raise Stop('BOARD_POSE','적재판을 다시 보는 동안 차체 또는 팔 자세가 바뀌었습니다.')
        if max(abs(actual[j]-pose[j]) for j in (0,4))>1:
            return False
        flank_anchor=self.floor_fixed_flank_anchor(reference,shift,pose)

        def observe(frame):
            p=self.check_hold()
            if max(abs(p[j]-actual[j]) for j in (0,1,2,4))>2 or max(abs(p[j]-pose[j]) for j in (0,4))>1:
                return None
            result=self.read_floor_fixed_flank(flank_anchor,frame)
            return result if result is not None and abs(result['cx'])<=descent_board_lateral_limit_px(self.destination) and abs(result['bottom'])<=board_vertical_limit_px(self.destination) else None

        try:
            f,_,verified=self.measured_view('place.hover',observe,(2.,2.),timeout=2.5,required_frames=2)
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            self.emit(f'zone{self.destination.zone}_hover_board_anchor_missing',pose=actual,
                      vision=getattr(error,'details',{}).get('vision_window'))
            return False
        self.loading_board_lock=anchor
        self.emit(f'zone{self.destination.zone}_hover_board_reacquired',pose=actual,shift=verified,image=self.capture('hover-board-reacquired',f))
        return True

    def align_loading_board(self,location,*,allow_base=True):
        pan,_,_,tilt=self.target['release']
        lateral_limit=BASE_ALIGNMENT_LATERAL_LIMIT_PX if allow_base else descent_board_lateral_limit_px(location)
        attempts=0
        previous_sign=None
        max_pulses,max_reframes=6,3
        for step in range(max_pulses+max_reframes+1):
            _,frame,shift=self.stable_board_view(self.read_loading_board,(3.,3.),timeout=4.5,required_frames=BOARD_ALIGNMENT_FRAMES)
            q=self.q()
            tilt_margin=LOADING_TILT_TOLERANCE_TICKS
            # Meet the descent camera window while still at hover, before
            # lowering the arm would make camera recovery unavailable.
            floor_hover=not allow_base and location.level==1
            outside_floor=floor_hover and not FLOOR_BOARD_TILT_RANGE[0]<=q[4]<=FLOOR_BOARD_TILT_RANGE[1]
            # A stable image of this bay overrides a taught pitch mismatch.
            # Keep the recovery limits when either image axis is out of range.
            image_aligned=board_image_aligned(shift,location,allow_base)
            pitch_miss=abs(q[4]-tilt)>tilt_margin or outside_floor
            out_of_tilt=pitch_miss and not image_aligned
            can_reframe=(shift.get('guide') and abs(q[4]-tilt)<=17)
            # Use the measured board for lateral alignment. The taught pan
            # is a steering target, not a second check on an aligned board.
            if getattr(self,'_floor_down_active',False):
                if abs(shift['bottom'])>board_vertical_limit_px(location):
                    raise Stop('BOARD_ALIGNMENT','최하단 영상에서 적재판의 상하 위치가 기준과 다릅니다.',
                               details=dict(shift=shift,limit_px=board_vertical_limit_px(location),tilt_tick=q[4]))
                out_of_tilt=False
            if out_of_tilt and not can_reframe:
                raise Stop('BOARD_POSE','적재판 확인 중 카메라 기울기를 보정할 수 없습니다.',
                           details=dict(tilt_tick=q[4],target_tick=tilt,tilt_limit=tilt_margin,
                                        outside_floor=outside_floor,guide=bool(shift.get('guide'))))
            vertical_margin=board_vertical_limit_px(location)
            if out_of_tilt or abs(shift['bottom'])>vertical_margin:
                # Reframe a registered guide, never an unverified or missing board.
                if not shift.get('guide') or attempts>=max_reframes or abs(shift['bottom'])>30.:
                    raise Stop('BOARD_POSE','적재판 상하 오차를 보정할 수 없습니다.',
                               details=dict(zone=location.zone,layer=location.level,attempts=attempts,
                                            vertical_px=shift['bottom'],limit_px=vertical_margin,
                                            guide=bool(shift.get('guide')),tilt_tick=q[4],target_tick=tilt))
                # A four-tick command is a no-op on this servo. Use
                # the measured guide position to take up that backlash.
                goal=board_pitch_step(q[4],tilt,shift['bottom'])
                # An old frame cannot anchor the next pitch. Re-read the board
                # at the new angle without reusing an obsolete tag/guide lock.
                self.loading_board_lock=None
                if not allow_base:
                    # At hover, 8 ticks shifted the guides by 26 pixels.
                    # Prefer measured image displacement to the travel-height gain.
                    correction=int(np.clip(q[4]+round(shift['bottom']/3.25),tilt-10,tilt+5))
                    if floor_hover:
                        correction=tilt if outside_floor else int(np.clip(correction,*FLOOR_BOARD_TILT_RANGE))
                    if correction!=q[4]:
                        attempts+=1
                        self.emit(f'zone{location.zone}_hover_pitch_fine_reframe',actual=q[4],target=correction,
                                  guide_y_px=shift['bottom'])
                        try:
                            self.recover_loading_board_pitch(correction,q,fine=True,reframe=True)
                        except WarehouseTiltMiss:
                            after=self.check_hold()
                            if (max(abs(a-b) for a,b in zip(q[:4],after[:4]))>3 or
                                    not tilt-18<=after[4]<=tilt+17):
                                raise
                            # The measured image and pitch, not the requested
                            # tick, decide whether descent can safely continue.
                            self.emit(f'zone{location.zone}_hover_pitch_remeasure',actual=after[4],requested=correction)
                        continue
                    raise Stop('BOARD_POSE','카메라 각도와 유도선 높이를 함께 맞추지 못했습니다.')
                if abs(goal-q[4])<=4:
                    correction=board_pitch_recovery_goal(q[4],tilt,shift['bottom'])
                    if correction!=q[4]:
                        attempts+=1
                        self.recover_loading_board_pitch(correction,q,fine=True,reframe=True)
                        continue
                    raise Stop('BOARD_POSE','적재판 높이를 기준 위치로 맞추지 못했습니다.')
                attempts+=1
                self.emit(f'zone{location.zone}_board_pitch_reframe',actual=q[4],target=goal,guide_y_px=shift['bottom'])
                try:
                    self.axis(5,goal,True)
                except RuntimeError as error:
                    if isinstance(error,Stop) or str(error) not in ('Camera 5 stalled','Camera did not reach loading_station in time'):
                        raise
                    self.freeze((5,))
                    settled=self.check_hold()
                    if abs(settled[4]-q[4])<2:
                        correction=board_pitch_recovery_goal(settled[4],tilt,shift['bottom'])
                        self.recover_loading_board_pitch(correction,settled,reframe=True)
                        goal=correction
                self.loading_board_pitch_goal=goal
                continue
            if image_aligned:
                self.loading_board_pitch_goal=q[4]
                # Never chain relative corrections across frames.
                if shift.get('guide') and not shift.get('anchor_method'):
                    self.loading_board_lock=(frame,shift,q)
                self.emit('view_ready',location=dict(zone=location.zone,layer=location.level),
                          pan_target=pan,pan_actual=q[0],pan_error_ticks=abs(q[0]-pan),
                          tilt_target=tilt,tilt_actual=q[4],tilt_error_ticks=abs(q[4]-tilt),
                          tilt_nominal_limit_ticks=tilt_margin,tilt_override_by_image=pitch_miss,
                          image_limits_px=[lateral_limit,vertical_margin],
                          wall_shift_px=[shift['cx'],shift['bottom']],method=shift.get('anchor_method','guide_intersections'),
                          guide_points=shift.get('guide_points'),guide_counts=shift.get('guide_counts'),
                          expected_tags=ZONE_TAGS[location.zone])
                return
            if step-attempts>=max_pulses or not allow_base:
                break
            self.loading_board_lock=None
            self.alignment_pulse(shift['cx'],True,True,previous_sign=previous_sign)
            previous_sign=1 if shift['cx']>0 else -1
        raise Stop('BOARD_ALIGNMENT',
                   f"적재판 좌우 오차 {shift['cx']:+.2f}px, 허용 ±{lateral_limit:g}px를 벗어났습니다.",
                   details=dict(stop_condition='board_lateral_error',zone=location.zone,layer=location.level,
                                lateral_px=shift['cx'],limit_px=lateral_limit,
                                excess_px=abs(shift['cx'])-lateral_limit,
                                vertical_px=shift['bottom'],allow_base=allow_base,step=step,pose=q))

    def verify_zone1_floor_grip(self,board,refbox,anchor,scope):
        def observe(frame):
            q=self.guard(force=True)
            load=self.bus.read2(4,60)&1023
            if (not self.zone1_seat_encoder_safe(q,self.held['tick'],scope)
                    or self.bus.read2(4,42)!=392 or max(abs(q[j]-anchor[j]) for j in (1,2,3))>2):
                return None
            shift=board(frame)
            cube=zone1_cube_on_board(frame,shift,refbox) if shift is not None else None
            if (cube is not None and abs(cube['cx']-refbox['cx'])<=14.
                    and abs(cube['bottom']-refbox['bottom'])<=24.):
                return dict(cube,pose=q,load=load,shift=shift)
            return None
        return self.measured_view('place.floor_grip',observe,(2.,2.5,2.),timeout=3.)

    def recheck_arm_distance_context(self,q,gripped):
        monitor=getattr(self,'_symbol_raise_monitor',None)
        if gripped and monitor is not None:
            # The floor board cannot be inspected at the wall camera pitch.
            monitor(q)
            monitor(self.check_hold())
            self.ensure_visible(high=True)
            return
        super().recheck_arm_distance_context(q,gripped)
        if gripped and isinstance(self.region,Slot):
            anchor=getattr(self,'_aligned_hover',None)
            if anchor is not None:
                slot,board_pose=anchor
                if (self.region!=slot or slot!=self.destination or abs(q[0]-board_pose[0])>3 or
                        abs(q[4]-board_pose[4])>LOADING_TILT_TOLERANCE_TICKS):
                    raise Stop('BOARD_POSE','적재 접근 중 구역 또는 회전축·카메라 자세가 바뀌었습니다.',
                               details=dict(pose=q,board_pose=board_pose,pan_limit=3,
                                            marker_tilt=board_pose[4],tilt_limit=LOADING_TILT_TOLERANCE_TICKS))
                self.emit('hover_board_check_deferred',zone=slot.zone,layer=slot.level,
                          pose=q,aligned_pose=board_pose)
                return
            def same_board(frame):
                shift=self.read_loading_board(frame)
                if (shift is not None and abs(shift['cx'])<=descent_board_lateral_limit_px(self.region)
                        and abs(shift['bottom'])<=board_vertical_limit_px(self.region)):
                    return shift
            self.measured_view('place.arm_recheck',same_board,(3.,3.),timeout=2.5,required_frames=2)

    def recover_zone1_floor_grip(self,seat,board,refbox):
        # A load drop above the station is still a stop. This handoff is
        # only after arm_descent froze beside the verified floor position.
        q=self.guard(force=True)
        x,z=tip(self.model,q[1:3])
        sx,sz=tip(self.model,seat)
        if (refbox is None or self.held is None or not self.held.get('lift_proven')
                or self.region!=Slot(1,1)
                or (abs(q[4]-self.target['release'][3])>10 and not self.floor_view_matches(q))
                or not sx-5.5<=x<=sx+2.4 or not sz-1.0<=z<=self.seat_height_max(sz)):
            raise Stop('HOLD_CHANGED','적재 바닥 가까이에서 큐브를 다시 확인할 조건이 아닙니다.')
        limits=(max(sx-8.,min(x,sx)-2.0),min(sx+7.,max(x,sx)+4.5),sz-1.,self.seat_height_max(sz))
        scope=dict(pose=q,range=limits,until=time.monotonic()+5.)
        f,_,reading=self.verify_zone1_floor_grip(board,refbox,q,scope)
        self.emit('zone1_seating_grip_rechecked',pose=reading['pose'],load=reading['load'],
                  image=self.capture('seat-grip-rechecked',f))
        # Keep the lower load exception inside the same short, low corridor
        # and clear it before opening the jaw or performing any travel.
        scope['until']=time.monotonic()+11.
        self._zone1_seat_grip=scope
        try:
            limit=self.seat_release_window()
            if abs(sx-x)>limit or not sz-limit<=z<=self.seat_height_max(sz):
                if (getattr(self,'_floor_touchdown',None) or {}).get('confirmed'):
                    raise Stop('SEAT_POSE','안착 확인 뒤 팔 위치가 달라져 큐브를 누르지 않고 멈췄습니다.',
                               details=dict(pose=q,actual_mm=(x,z),target_mm=(sx,sz),limit_mm=limit))
                trim=self.zone1_short_seat_goal(q,seat,limits)
                if trim is not None:
                    self.apply_zone1_short_seat_trim(trim,seat,limits)
                else:
                    try:
                        with self.final_seat_speed(self.held,True):
                            move_pose(self,seat,limits[:2],limits[2:],True)
                    except Stop as error:
                        if error.code!='ARM_STALLED':
                            raise
                        actual=self.check_hold()
                        if max(abs(v-goal) for v,goal in zip(tip(self.model,actual[1:3]),(sx,sz)))>2.4:
                            trim=self.zone1_short_seat_goal(actual,seat,limits)
                            if trim is None:
                                raise
                            self.apply_zone1_short_seat_trim(trim,seat,limits)
            actual=self.guard(force=True)
            return self.verify_zone1_floor_grip(board,refbox,actual,scope)
        finally:
            self._zone1_seat_grip=None

    def zone1_short_seat_goal(self,q,seat,limits):
        sx,sz=tip(self.model,seat)
        x,z=tip(self.model,q[1:3])
        if not 2.4<z-sz<=3.2 or abs(x-sx)>1.5:
            return None
        # Elbow-only gain moves the cube upward/outward here. Choose the
        # smallest arm angle change that brings its actual height within
        # the placement tolerance, preserving an extra tick of clearance.
        def geometry(s):
            px,pz=tip(self.model,(s,q[2]))
            return (max(limits[0],sx-2.4)<=px<=min(limits[1],sx+2.4)
                    and max(limits[2],sz)<=pz<=min(limits[3],sz+2.4))
        return next(((q[1]+step,q[2]) for step in (2,3) if geometry(q[1]+step) and geometry(q[1]+step+1)),None)

    def apply_zone1_short_seat_trim(self,goal,seat,limits):
        from arm_limits import clip_arm_goal
        fixed=self.check_hold()
        sx,sz=tip(self.model,seat)
        s,e=fixed[1:3]
        self.emit('zone1_final_short_shoulder_trim',pose=fixed,target=goal)
        if not 1<=goal[0]-s<=3 or abs(e-goal[1])>1:
            raise Stop('SEAT_POSE','마지막 어깨 보정 전 관절 위치가 바뀌었습니다.')
        # The two-tick request can be absorbed by play. Use a slower, bounded
        # lead and stop at measured height instead of waiting for that lead.
        scope=self._zone1_seat_grip
        narrow=scope['range']
        verified=(min(limits[0],sx-4.5),limits[1],limits[2],limits[3])
        def clear(a,b):
            x,z=tip(self.model,(a,b))
            return verified[0]<=x<=verified[1] and verified[2]<=z<=verified[3]
        lead=next((v for v in range(min(s+6,goal[0]+3),s+3,-1)
                   if clip_arm_goal(2,s,v,e,fixed[4])[0]==v
                   and all(clear(a,b) for a in (s,v+1) for b in (e-1,e+1))),None)
        if lead is None:
            raise Stop('SEAT_POSE','바닥 여유를 유지하는 어깨 보정 경로가 없습니다.')
        old=self.bus.read2(2,46)
        scope['range']=verified
        self.emit('zone1_final_shoulder_takeup',pose=fixed,target=goal,lead=lead)
        try:
            self.bus.write2(2,46,20)
            self.write(2,lead)
            end=time.monotonic()+1.5+FEEDBACK_GRACE_S
            while time.monotonic()<end:
                self.guard()
                current=self.check_hold()
                if abs(current[2]-e)>1 or not clear(*current[1:3]):
                    raise Stop('ARM_TRACKING','마지막 어깨 보정 중 확인 경로를 벗어났습니다.')
                x,z=tip(self.model,current[1:3])
                if abs(x-sx)<=2.4 and -.5<=z-sz<=2.2:
                    break
                self.cancel.wait(.025)
        finally:
            self.freeze((2,))
            if 1<=old<=1500:
                self.bus.write2(2,46,old)
            scope['range']=narrow
        current=self.check_hold()
        if max(abs(v-w) for v,w in zip(tip(self.model,current[1:3]),(sx,sz)))>2.4:
            raise Stop('ARM_STALLED','어깨를 보정한 뒤에도 큐브가 최종 적재 높이에 닿지 않았습니다.')
        self.emit('zone1_final_shoulder_takeup_verified',pose=current)

    @staticmethod
    def first_floor_seating_cube(frame):
        ordinary=vis.cargo(frame,False)
        if ordinary is not None:
            return ordinary
        # Camera 618 crops the bottom near touchdown. Only use this view for
        # lowering, never to decide release or a successful placement.
        choices=[b for b in vis.red_boxes(frame) if b['bottom']>=350 and b['y']>=136
                 and 303.<=b['cx']<=380. and 95<=b['width']<=158 and b['height']>=85]
        return choices[0] if len(choices)==1 else None

    def first_floor_seat_observation(self,frame):
        shift=self.read_loading_board(frame)
        if self.floor_carry_view():
            if (shift is not None and abs(shift['cx'])<=descent_board_lateral_limit_px(self.destination)
                    and abs(shift['bottom'])<=board_vertical_limit_px(self.destination)):
                return dict(cx=shift['cx'],bottom=shift['bottom'],shift=shift)
            return None
        cube=self.first_floor_seating_cube(frame)
        if (shift is not None and abs(shift['cx'])<=descent_board_lateral_limit_px(self.destination)
                and abs(shift['bottom'])<=board_vertical_limit_px(self.destination)
                and cube is not None and 303.<=cube['cx']<=380.):
            return dict(cx=cube['cx'],bottom=cube['bottom'],shift=shift)

    def verify_first_floor_seat_tracking(self,timeout=2.5):
        diagnostics={}
        try:
            return self.stable_board_view(self.first_floor_seat_observation,(3.,3.),timeout=timeout,
                               diagnostics=diagnostics,required_frames=2)
        except Stop as error:
            if error.code=='VISION_UNSTABLE':
                rejected=diagnostics.pop('_rejected_frame',None)
                self.emit('zone{}_seat_tracking_lost'.format(self.destination.zone),pose=self.q(),
                          anchors=[a[2] for a in getattr(self,'_floor_seat_board_anchors',())],
                          vision=getattr(error,'details',{}).get('vision_window'),
                          image=self.capture('seat-tracking-lost',rejected) if rejected and rejected.get('jpeg') else None)
            raise

    def check_stopped_floor_seat(self,origin,goal_mm):
        """Check the cube bottom against the registered floor before further trim."""
        zone=self.destination.zone
        refs=[b for b in vis.red_boxes(self.target['reference'])
              if not b['clipped'] and abs(b['cx']-self.target['guide_x'])<=30.]
        if len(refs)!=1:
            raise Stop('SEAT_VIEW','바닥에 놓인 기준 큐브의 밑변을 구분하지 못했습니다.',
                       details=dict(zone=zone,candidates=len(refs)))
        ref=refs[0]
        def observe(frame):
            shift=self.read_loading_board(frame)
            if (shift is None or abs(shift['cx'])>descent_board_lateral_limit_px(self.destination)
                    or abs(shift['bottom'])>board_vertical_limit_px(self.destination)):
                return None
            cube=zone1_cube_on_board(frame,shift,ref)
            if cube is None or abs(cube['cx']-ref['cx'])>14.:
                return None
            delta=cube['bottom']-ref['bottom']
            # Do not average an above-floor frame with a seated one.
            return dict(cube,delta_px=delta,shift=shift,
                        stability_coordinates=[cube['cx'],cube['bottom'],cube['tilt'],int(delta>=0.)])
        f,_,reading=self.measured_view('place.seat',observe,(2.,2.5,2.,0.),timeout=2.5,required_frames=2)
        live=self.check_hold()
        xy=tip(self.model,live[1:3])
        detail=dict(zone=zone,pose=live,origin=origin,actual_mm=xy,target_mm=goal_mm,
                    tolerance_mm=FLOOR_TOUCHDOWN_WINDOW_MM,height_max_mm=self.seat_height_max(goal_mm[1]),
                    edge_delta_px=reading['delta_px'],
                    min_delta_px=0.,tilt_deg=reading['tilt'],shift=reading['shift'],
                    load=self.bus.read2(4,60)&1023,image=self.capture('floor-brake',f))
        if (max(abs(a-b) for a,b in zip(live,origin))>2 or
                abs(xy[0]-goal_mm[0])>FLOOR_TOUCHDOWN_WINDOW_MM or
                not goal_mm[1]-FLOOR_TOUCHDOWN_WINDOW_MM<=xy[1]<=self.seat_height_max(goal_mm[1])):
            raise Stop('SEAT_POSE','바닥 확인 중 팔이 놓기 범위를 벗어나 추가 하강을 중단했습니다.',details=detail)
        confirmed=reading['delta_px']>=0.
        self.emit('floor_touchdown_rechecked',confirmed=confirmed,**detail)
        return live,confirmed

    def verify_floor_release_view(self,pose,*,after_release=False):
        """The arm is braked at the seat. Never open on a previous marker lock."""
        zone=self.destination.zone
        scope={} if after_release else self._floor_touchdown
        if after_release and getattr(self,'_floor_release_view',None) is not None:
            scope['marker_reference_tilt']=self._floor_release_view[0]
        current=pose
        new_tilt=None
        goal=self.floor_camera_goal()
        if goal-pose[4]>=3:
            moved=self.lower_floor_marker_view(zone,pose,pose,1,at_release=not after_release,after_release=after_release)
            if moved is not None:
                current=moved
                new_tilt=current[4]
        self.register_floor_pitch(current)
        reference=scope.setdefault('marker_reference_tilt',self.target['release'][3])
        self.set_floor_release_view(reference,current[4])
        self.emit('floor_release_pitch',zone=zone,target_tick=goal,actual_tick=current[4],
                  remaining_ticks=goal-current[4],reference_tick=reference)
        while True:
            seen=dict(frames=0,pairs=0,ids=[],streak=0,longest=0)
            def observe(frame):
                seen.pop('cropped_bottom_px',None)
                reading=self.floor_release_observation(frame,seen=seen)
                if 'cropped_bottom_px' in seen:
                    seen['crop_streak']=seen.get('crop_streak',0)+1
                    if not after_release and seen['crop_streak']>=2 and not scope.get('bottom_rechecked'):
                        raise _FloorBottomClipped()
                else:
                    seen['crop_streak']=0
                return reading
            try:
                result=self.measured_view('place.release',observe,(2.,2.5,2.,0.),timeout=3.,required_frames=2)
                return result,new_tilt
            except _FloorBottomClipped:
                scope['bottom_rechecked']=True
                detail=dict(zone=zone,tilt_tick=current[4],native_bottom_px=seen['cropped_bottom_px'],
                            exclusive_max_px=FLOOR_RELEASE_BOTTOM_MAX_PX,attempt=1,attempt_limit=1)
                self.emit('floor_release_bottom_clipped',**detail)
                moved=self.lower_floor_marker_view(zone,pose,current,1,at_release=True,bottom_recheck=True)
                if moved is None:
                    raise Stop('SEAT_VIEW','큐브 밑면이 잘렸고 카메라를 더 내릴 여유가 없습니다.',details=detail)
                current=moved
                new_tilt=moved[4]
                self.set_floor_release_view(scope.setdefault('marker_reference_tilt',pose[4]),new_tilt)
            except Stop as error:
                if error.code=='VISION_UNSTABLE' and seen.get('crop_streak',0)>=2:
                    self.emit('floor_release_bottom_still_clipped',zone=zone,tilt_tick=current[4],
                              native_bottom_px=seen['cropped_bottom_px'],exclusive_max_px=FLOOR_RELEASE_BOTTOM_MAX_PX)
                if error.code!='VISION_UNSTABLE' or not seen['frames'] or seen['longest']>=2:
                    raise
                attempt=scope.get('marker_attempts',0)+1
                detail=dict(zone=zone,expected_ids=ZONE_TAGS[zone],last_ids=seen['ids'],
                            frames=seen['frames'],pair_frames=seen['pairs'],longest_pair_streak=seen['longest'],required_frames=2,
                            tilt_tick=current[4],tilt_upper=FLOOR_TAG_SEARCH_MAX,after_release=after_release,
                            attempts=attempt-1,attempt_limit=FLOOR_TAG_SEARCH_ATTEMPTS)
                self.emit('floor_release_tags_missing',**detail)
                moved=None
                if attempt<=FLOOR_TAG_SEARCH_ATTEMPTS and current[4]<=FLOOR_TAG_SEARCH_MAX-3:
                    scope['marker_attempts']=attempt
                    moved=self.lower_floor_marker_view(zone,pose,current,attempt,at_release=not after_release,
                                                       after_release=after_release)
                if moved is None:
                    if after_release:
                        raise
                    raise Stop('LOADING_TARGET_TAGS',
                               '집게 열기 전 {}번 구역 마커 {} 확인 부족. 마지막 ID {}, 쌍 확인 {}/{}장, 연속 2장 필요. 카메라 {}눈금, 하강 재확인 {}회.'.format(
                                   zone,ZONE_TAGS[zone],seen['ids'],seen['pairs'],seen['frames'],current[4],attempt-1),
                               details=detail) from error
                current=moved
                new_tilt=moved[4]
                self.set_floor_release_view(scope.setdefault('marker_reference_tilt',pose[4]),new_tilt)

    def set_floor_release_view(self,reference,actual):
        # Project marker and bottom-edge coordinates, not a fixed face patch.
        self._floor_release_view=None if actual==reference else (reference,actual)

    def floor_projection_map(self,reference,actual):
        y,x=np.mgrid[0:360:8,0:640:8]
        grid=np.column_stack((x.ravel(),y.ravel())).astype(np.float64)+3.5
        xy=projected_tilt_pixels(grid,self.cfg['camera'],reference,actual)
        if not np.isfinite(xy).all():
            raise Stop('BOARD_POSE','집게 열기 전 카메라 각도에 따른 유도선 좌표 변환에 실패했습니다.')
        displacement=cv2.resize((xy-grid).reshape(45,80,2).astype(np.float32),(640,360))
        displacement[:,:,0]+=np.arange(640,dtype=np.float32)
        displacement[:,:,1]+=np.arange(360,dtype=np.float32)[:,None]
        return displacement

    def floor_release_observation(self,frame,*,seen=None):
        """Use the tag pair for lateral alignment and image Y for the release minimum."""
        zone=self.destination.zone
        tags=detect_floor_tags(frame,zone=zone,at_release=True)
        left,right=ZONE_TAGS[zone]
        if seen is not None:
            seen.update(frames=seen['frames']+1,ids=sorted(tags))
            pair=bay_observation(tags,zone)
            if pair is None or pair['zone']!=zone:
                seen['streak']=0
                return None
            seen['streak']+=1
            seen['longest']=max(seen['longest'],seen['streak'])
            seen['pairs']+=1
        if left not in tags or right not in tags:
            return None
        view=getattr(self,'_floor_release_view',None)
        if view is not None:
            reference,actual=view
            q=self.q()
            if abs(q[4]-actual)>2:
                return None
            shift=self.read_loading_board(frame,tags=tags)
            ids=list(tags)
            coords=projected_tilt_pixels(np.float64([tags[i] for i in ids]),self.cfg['camera'],actual,reference)
            if not np.isfinite(coords).all():
                return None
            tags=dict(zip(ids,map(tuple,coords.tolist())))
        else:
            shift=self.read_loading_board(frame,tags=tags)
        if (shift is None or abs(shift['cx'])>descent_board_lateral_limit_px(self.destination) or
                abs(shift['bottom'])>board_vertical_limit_px(self.destination)):
            return None
        a,b=tags[left],tags[right]
        mid_x=(a[0]+b[0])/2.
        # The coloured pads can join the outline. Fit the bottom edge below them.
        # Fit the edge in the native image. Mapping a newly visible edge
        # back into the old image first could crop it off a second time.
        boxes=[]
        for c in vis.red_boxes(frame):
            if not (85<=c['width']<=170 and 80<=c['height']<=170):
                continue
            # A one-pixel border can still show a complete edge. Reject side
            # clipping but never treat the last image row as a measured bottom.
            if c['clipped'] and (c['x']<=2 or c['x']+c['width']>=frame.shape[1]-2):
                continue
            cx,bottom=c['cx'],c['bottom']
            if view is not None:
                cx,bottom=map(float,projected_tilt_pixels(np.float64([[cx,bottom]]),
                                    self.cfg['camera'],actual,reference)[0])
            if (abs(cx-mid_x)<=FLOOR_RELEASE_CENTER_LIMIT_PX and
                    abs(cx-self.target['guide_x']-shift['cx'])<=FLOOR_RELEASE_CENTER_LIMIT_PX):
                boxes.append((c,cx,bottom))
        if len(boxes)!=1:
            return None
        c,cx,bottom=boxes[0]
        if c['clipped'] and c['bottom']>=frame.shape[0]:
            if seen is not None:
                seen['cropped_bottom_px']=c['bottom']
            return None
        if not bottom<FLOOR_RELEASE_BOTTOM_MAX_PX:
            return None
        edge=vis.transport_cube_edge(frame,c)
        if edge is None or abs(edge['bottom']-c['bottom'])>5.:
            return None
        self.note_cargo_tilt(edge,'floor_release',5.)
        threshold=self.p['first_floor_descent']['release_bottom_min_px']
        delta=bottom-threshold
        return dict(cx=cx,bottom=bottom,native_bottom=c['bottom'],tilt=edge['tilt'],delta_px=delta,
                    threshold_px=threshold,shift=shift,tag_ids=[left,right],
                    stability_coordinates=[cx,bottom,edge['tilt'],int(delta>=0.)])

    def lower_first_floor_leg(self,end):
        """Advance from feedback, giving a lagging elbow a checked depth-only lead."""
        from arm_limits import clip_arm_goal
        q=self.check_hold()
        x0,z0=tip(self.model,q[1:3])
        x_dest,z_dest=tip(self.model,end)
        zone=self.destination.zone
        depth=self.floor_depth
        lo,hi=depth-9.,depth+6.
        # Match the programmed waypoint after rounding to motor ticks.
        feedback_floor=next((floor for height,floor in FLOOR_APPROACH_STEPS
                             if abs(z_dest-height)<=.75),None)
        moving_min=feedback_floor if feedback_floor is not None else max(27.55,z_dest-1.)
        settled_min=(max(27.55,z_dest-2.3) if feedback_floor is None and z_dest>=48. else moving_min)
        final=tuple(end)==tuple(self.target['release'][1:3])
        if not (self.destination.level==1 and self.region==self.destination and
                (self.floor_view_matches(q) or FLOOR_BOARD_TILT_RANGE[0]<=q[4]<=FLOOR_BOARD_TILT_RANGE[1])
                and lo<=x0<=hi-.15 and
                27.2<=z_dest<z0+2.<=93. and abs(x_dest-depth)<=3.):
            raise Stop('ARM_PATH',f'{zone}번 적재 보정을 시작할 깊이·높이 또는 카메라 각도가 확인 범위를 벗어났습니다.',
                       details=dict(pose=q,tip=(x0,z0),target=(x_dest,z_dest)))
        from functools import lru_cache
        point=lru_cache(maxsize=8192)(lambda a,b:tip(self.model,(a,b)))
        def pcheck(q1,*,settled=False):
            expected=self.held['tick'] if self.held is not None else None
            touchdown=self.floor_touchdown_pose(q1,expected,getattr(self,'_floor_touchdown',None))
            # Allow a fresh board check after braking at an upper waypoint.
            # No additional motion or relaxation at touchdown.
            lower=settled_min if settled else moving_min
            if (max(abs(q1[k]-q[k]) for k in (0,4))>2 or (abs(q1[3]-q[3])>2 and not touchdown and not self.floor_carry_view()) or
                    not lo<=point(*q1[1:3])[0]<=hi or
                    not lower<=point(*q1[1:3])[1]<=z0+4.5):
                raise Stop('ARM_TRACKING',f'{zone}번 바닥으로 내리는 중 실측 관절이 허용 경로를 벗어났습니다.',
                           details=dict(pose=q1,tip=point(*q1[1:3]),origin=q,target=end,
                                        height_limits_mm=(lower,z0+4.5),depth_limits_mm=(lo,hi)))
        self.emit('zone{}_measured_seat_path'.format(zone),pose=q,target=list(end),target_mm=(x_dest,z_dest),
                  height_min_mm=moving_min,settled_min_mm=settled_min,depth_limits_mm=(lo,hi))
        old=[self.bus.read2(j,46) for j in (2,3)]
        try:
            gentle=getattr(self,'_gentle_seat',False)
            self.bus.write2(2,46,19 if gentle else 38)
            self.bus.write2(3,46,37 if gentle else 74)
            self.used.update((2,3))
            last_xy=(-100.,-100.)
            last_moved=time.monotonic()
            last_obs=-100.
            last_goal=None
            elbow_takeup=False
            distance_reseed=False
            touchdown=getattr(self,'_floor_touchdown',None) if final else None
            floor_checked=False
            check_window=FLOOR_TOUCHDOWN_WINDOW_MM
            last_source=None
            deadline=time.monotonic()+22.+FEEDBACK_GRACE_S
            while time.monotonic()<deadline:
                p=self.guard()
                # Brake before camera/hold I/O and before an elbow lead can
                # drag a cube that is already supported by the board.
                if (touchdown and not floor_checked and
                        abs(point(*p[1:3])[0]-x_dest)<=check_window and
                        z_dest-check_window<=point(*p[1:3])[1]<=(self.seat_height_max(z_dest)
                            if check_window==FLOOR_TOUCHDOWN_WINDOW_MM else z_dest+check_window)):
                    self.freeze((2,3))
                    pcheck(p)
                    self.cancel.wait(.12)
                    stopped=self.check_hold()
                    pcheck(stopped,settled=True)
                    live,confirmed=self.check_stopped_floor_seat(stopped,(x_dest,z_dest))
                    pcheck(live,settled=True)
                    if confirmed:
                        touchdown['confirmed']=True
                        self.emit('zone{}_seat_waypoint_verified'.format(zone),pose=live,
                                  target_mm=(x_dest,z_dest),actual_mm=point(*live[1:3]),source='floor_edge')
                        return live[1:3]
                    # If the first view was still above the board, keep the
                    # original closer inspection before the final descent.
                    floor_checked=(check_window==SEAT_RELEASE_WINDOW_MM or
                                   max(abs(a-b) for a,b in zip(point(*live[1:3]),(x_dest,z_dest)))<=SEAT_RELEASE_WINDOW_MM)
                    check_window=SEAT_RELEASE_WINDOW_MM
                    last_goal=None
                    elbow_takeup=False
                    last_moved=time.monotonic()
                    continue
                self.check_hold()
                pcheck(p)
                ss,ee=p[1:3]
                x,z=point(ss,ee)
                now=time.monotonic()
                if max(abs(a-b) for a,b in zip((x,z),last_xy))>.55:
                    last_moved=now
                    last_xy=x,z
                if now-last_obs>.52:
                    _,a=self.fresh()
                    observation=self.first_floor_seat_observation(a)
                    if observation is None:
                        self.freeze((2,3))
                        last_goal=None
                        self.verify_first_floor_seat_tracking()
                        pcheck(self.check_hold())
                        last_obs=time.monotonic()
                        continue
                    source=observation['shift'].get('anchor_method','guide_intersections')
                    if source!=last_source:
                        self.emit('zone{}_seat_tracking_reference'.format(self.destination.zone),pose=p,method=source,shift=observation['shift'])
                        last_source=source
                    last_obs=time.monotonic()
                # A lower reading is permission to brake and recheck, not
                # permission to command the arm down to the tracking floor.
                min_z=moving_min if feedback_floor is not None else z_dest-.6
                waypoint_max=self.seat_height_max(z_dest) if final else z_dest+2.3
                if abs(x-x_dest)<=(1.8 if final else 2.5) and min_z<=z<=waypoint_max:
                    self.freeze((2,3))
                    self.cancel.wait(.12)
                    a=self.check_hold()
                    pcheck(a,settled=True)
                    x,z=point(*a[1:3])
                    if z_dest>=48. and z<z_dest-(.6 if feedback_floor is not None else .75):
                        self.verify_first_floor_seat_tracking()
                        check=self.check_hold()
                        pcheck(check,settled=True)
                        xx,zz=point(*check[1:3])
                        if abs(xx-x_dest)>2.5 or not settled_min<=zz<=z_dest+2.3 or max(abs(xx-x),abs(zz-z))>1.:
                            raise Stop('ARM_TRACKING',f'{zone}번 중간 하강 후 실제 안착 경로를 다시 확인하지 못했습니다.',
                                       details=dict(pose=check,tip=(xx,zz),target_mm=(x_dest,z_dest),
                                                    depth_error_limit_mm=2.5,height_limits_mm=(settled_min,z_dest+2.3),settle_limit_mm=1.))
                        self.emit('zone{}_stopped_waypoint_rechecked'.format(self.destination.zone),pose=check,target_mm=(x_dest,z_dest),
                                  actual_mm=(xx,zz))
                        return check[1:3]
                    if abs(x-x_dest)<=(2.1 if final else 2.5) and z_dest-.75<=z<=waypoint_max:
                        self.emit('zone{}_seat_waypoint_verified'.format(self.destination.zone),pose=a,target_mm=(x_dest,z_dest),actual_mm=(x,z))
                        return a[1:3]
                if now-last_moved>DESCENT_NO_PROGRESS_LIMIT_S:
                    if not getattr(self,'replan_distance_errors',False) or distance_reseed:
                        raise Stop('ARM_STALLED',f'{zone}번 바닥으로 내리는 중 깊이 보정 뒤에도 관절이 더 움직이지 않았습니다.',
                                   details=dict(pose=p,tip=(x,z),last_goal=last_goal))
                    self.freeze((2,3))
                    self.verify_first_floor_seat_tracking()
                    feedback=self.check_hold()
                    pcheck(feedback)
                    distance_reseed=True
                    elbow_takeup=False
                    last_goal=None
                    last_moved=time.monotonic()
                    self.emit('seat_distance_replanned',pose=feedback,target_mm=(x_dest,z_dest))
                    continue
                if elbow_takeup and x>=x_dest-1.15:
                    self.freeze((2,3))
                    self.cancel.wait(.13)
                    elbow_takeup=False
                    last_goal=None
                    continue
                if x<x_dest-2. and z<=z_dest+2.3 and not elbow_takeup and not (touchdown and floor_checked):
                    lead=next((e for e in range(ee+22,ee+9,-1)
                               if self.bounds[3][0]<=e<=self.bounds[3][1]
                               and clip_arm_goal(3,ee,e,ss,p[4])[0]==e
                               and all(lo<=point(ss,k)[0]<=hi-.15 and
                                       max(27.55,z_dest-1.)<=point(ss,k)[1]<=z0+4.5
                                       for k in range(ee,e+1))),None)
                    if lead is not None:
                        self.executor.grouped_arm_goal({2:ss,3:lead})
                        self.emit('zone{}_seat_elbow_takeup'.format(self.destination.zone),pose=p,goal=(ss,lead),tip=(x,z))
                        last_goal=(ss,lead)
                        elbow_takeup=True
                if elbow_takeup:
                    self.cancel.wait(.045)
                    continue
                choices=[]
                lower=max(27.55,z_dest-.7,z-7.)
                # Approach the inspection window first, not the deepest point.
                target=(x_dest,max(z_dest+(1.5 if touchdown and not floor_checked else 0.),z-4.5))
                initials=abs(z-z_dest)+abs(x-x_dest)*1.25
                e_start=ee-5 if (x>x_dest+1.8 or distance_reseed) and z>z_dest+.8 else ee
                s_start=ss-4 if distance_reseed and z>z_dest+.8 else ss
                for u in range(s_start,max(ss,min(ss+17,end[0]+5))+1):
                    for v in range(e_start,max(ee,min(ee+23,end[1]+6))+1):
                        if (u,v)==(ss,ee):
                            continue
                        if any(not lo<=point(a,b)[0]<=hi-.15 or
                                   not lower<=point(a,b)[1]<=min(z0+4.5,z+4.2)
                               for a in (ss,u) for b in (ee,v)):
                            continue
                        px,pz=point(u,v)
                        progress=abs(pz-z_dest)+1.25*abs(px-x_dest)
                        if progress>=initials-.12:
                            continue
                        if any(not self.bounds[j][0]<=g<=self.bounds[j][1]
                                or clip_arm_goal(j,p[j-1],g,p[4-j],p[4])[0]!=g
                               for j,g in ((2,u),(3,v))):
                            continue
                        err=abs(px-target[0])*1.28+abs(pz-target[1])
                        choices.append((err,-min(v-ee,15),u,v))
                if choices:
                    _,_,u,v=min(choices)
                    chosen=(u,v)
                    if chosen!=last_goal:
                        self.executor.grouped_arm_goal({2:u,3:v})
                        last_goal=chosen
                self.cancel.wait(.055)
            raise Stop('ARM_DEADLINE',f'{zone}번 바닥으로 내리는 동작이 제한 시간에 끝나지 않았습니다.')
        finally:
            self.freeze((2,3))
            for j,v in zip((2,3),old):
                self.bus.write2(j,46,v)

    def release_reviewed_zone_one(self,x,z,hover_z):
        """Reframe at verified touchdown, then compare before and after withdrawal."""
        pose=self.check_hold()
        slot=self.destination
        upper=slot.level>1
        if upper:
            # Keep the floor pitch and compare the projected upper face.
            actual=pose
        else:
            try:
                self.pitch_over_aligned_bay(self.floor_camera_goal())
            except RuntimeError as error:
                if str(error)!='Camera 5 stalled' or not 627<=self.check_hold()[4]<=FLOOR_TAG_SEARCH_MAX:
                    raise
            actual=self.check_hold()
            xx,zz=tip(self.model,actual[1:3])
            limit=self.seat_release_window()
            height_limit=self.seat_height_max(z)
            if (max(abs(actual[j]-pose[j]) for j in (0,1,2,3))>2 or not 626<=actual[4]<=FLOOR_TAG_SEARCH_MAX or
                    abs(xx-x)>limit or not z-.8<=zz<=height_limit):
                raise Stop('SEAT_POSE','밑면을 다시 보려는 동안 실측 안착 자세가 바뀌었습니다.',
                           details=dict(pose=actual,tip=(xx,zz),target=(x,z)))
        def observe(frame,reference=None):
            q=self.guard()
            if max(abs(q[j]-actual[j]) for j in (0,4))>2:
                return None
            return vis.placed_edge_view(self.floor_reference_frame(frame),reference,self.target if upper else None,q,
                                        previous=(self.held or {}).get('transport_grip_view'))
        f,_,before=self.measured_view('place.before_release',observe,(3.,3.,2.),timeout=3.8)
        self.emit('upper_cube_before_open' if upper else 'zone1_full_cube_before_open',zone=slot.zone,layer=slot.level,pose=actual,edge=before,image=self.capture('before-open',f))
        released=self.release_at_target(x,z,hover_z)
        if released['parked']:
            try:
                f,_,after=self.measured_view('place.after_release',lambda a:observe(a,before['box']),(3.,3.,2.),timeout=3.8)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
            else:
                result=dict(verified=True,**placed_cube_shift(before,after),image=self.capture('after-jaw-withdrawal',f))
                self.emit('placement_verified',zone=slot.zone,layer=slot.level,**result)
                return dict(released,placement_check=result)
        self.emit('placement_unverified',zone=slot.zone,layer=slot.level,reason='cube_or_withdrawal_not_verified')
        return dict(released,placement_check=dict(verified=False))

    @contextmanager
    def final_seat_speed(self,hold,final):
        """Limit speed only on the last approach, including a seating retry."""
        quality=hold.get('contact_quality') if hold else None
        slow=bool(final and hold and (quality['off_center'] if quality else hold.get('source')=='warehouse'))
        previous=getattr(self,'_gentle_seat',False)
        self._gentle_seat=slow
        try:
            if slow:
                self.emit('gentle_final_descent',zone=self.destination.zone,layer=self.destination.level,
                          quality=quality,reason='off_center' if quality else 'contact_not_measured')
            yield
        finally:
            self._gentle_seat=previous

    def run_placement_leg(self, goal, run, *, final=False, floor_reference=False):
        # Limit echo-only handling to monitored descent, never opening or travel.
        executor=getattr(self,'executor',None)
        previous=getattr(executor,'placement_goal_observer',None)
        prior_stack=getattr(self,'_stack_descent_active',False)
        self._stack_descent_active=self.tracking_upper_stack()
        if executor is not None:
            executor.placement_goal_observer=self.emit
        try:
            return self._run_placement_leg(goal,run,final=final,floor_reference=floor_reference)
        finally:
            self._stack_descent_active=prior_stack
            if executor is not None:
                executor.placement_goal_observer=previous

    def _run_placement_leg(self, goal, run, *, final, floor_reference):
        """Resume a braked, aligned descent. Only the caller may verify and open."""
        origin=self.q()
        for attempt in range(2):
            try:
                return run()
            except Stop as error:
                # Live.guard has already checked ownership, stop generation,
                # stationary feedback and servo health after a successful GET.
                if error.code!='DRIVE_STATUS_MOTION_PAUSED':
                    raise
                axes=error.details.get('moving_axes',())
                if (not axes or not set(axes).issubset({2,3,5}) or
                        self.region!=self.destination or not self.held):
                    raise
                self.freeze((2,3))
                stopped=self.guard(force=True)
                pose=self.check_hold()
                if (max(abs(a-b) for a,b in zip(stopped,pose))>2 or
                        abs(pose[0]-origin[0])>2 or abs(pose[4]-origin[4])>2):
                    raise
                x,z=tip(self.model,pose[1:3])
                gx,gz=tip(self.model,goal)
                # The floor routine must always run its own image/marker check,
                # which it performs before issuing any further descent commands.
                limit=self.seat_release_window() if final else 2.2
                ceiling=self.seat_height_max(gz) if final else gz+limit
                reached=not floor_reference and abs(x-gx)<=limit and gz-limit<=z<=ceiling
                action='verify' if reached else 'resume'
                if not reached and (attempt or (not floor_reference and z<=gz)):
                    action='hold'
                self.emit('placement_status_rechecked',zone=self.destination.zone,
                          layer=self.destination.level,pose=pose,moving_axes=axes,
                          target_mm=(gx,gz),actual_mm=(x,z),height_above_mm=z-gz,
                          depth_error_mm=x-gx,action=action,final=final)
                if reached:
                    return
                if action=='hold':
                    raise
                # Restart just this leg from measured joints, never replay
                # a servo command or repeat an opening/withdrawal sequence.

    def completed_floor_placement(self,released,reading):
        # Called only after release_at_target has verified jaw opening.
        zone=self.destination.zone
        result=dict(verified=False,reason='cube_or_withdrawal_not_verified')
        if released['parked']:
            try:
                (f,_,after),_=self.verify_floor_release_view(self.guard(force=True),after_release=True)
                result=dict(verified=True,**placed_cube_shift(reading,after),
                            image=self.capture('after-jaw-withdrawal',f))
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                result.update(reason=error.code,detail=str(error)[:160])
            except (KeyError,IndexError,TypeError,ValueError,cv2.error) as error:
                result.update(reason='post_release_observation_error',
                              error_type=type(error).__name__,detail=str(error)[:160])
        self.emit('placement_verified' if result['verified'] else 'placement_unverified',
                  zone=zone,layer=1,**result)
        return dict(released,placement_check=result)

    def return_via_middle_bay(self):
        """Back out of bay 3 using fresh wall marks, then run normal warehouse centering."""
        from loading_motion import LOADING_SYMBOL_MAX_STEP_PX
        center=320.
        band=45.
        def ready():
            if self.cancel.is_set():
                raise InterruptedError('창고 복귀 중 정지 요청')
            q=self.guard(force=True)
            if not self.empty_ready_at_height(q):
                q=self.restore_empty_return(q)
            if (self.held is not None or not self.empty_ready_at_height(q)
                    or not self.empty_resample_jaw(q) or not 20<=q[0]<=78):
                raise Stop('RETURN_EMPTY_POSE','3번 복귀 전 빈 팔 높이와 열린 집게, 왼쪽 자세를 확인하지 못했습니다.',
                           details=dict(pose=q,travel_band=EMPTY_READY_BAND))
            return q

        def read(frame):
            marks=vis.wall_loading_symbols(frame)
            # A triangle can authorize approach from the known departure bay.
            # Only the circle can complete the return.
            zone=2 if 2 in marks else 3 if 3 in marks else None
            if zone is None:
                return None
            x,y=float(marks[zone]['x']),float(marks[zone]['y'])
            return dict(zone=zone,cx=x,bottom=y,stability_coordinates=(zone,x,y))

        self.emit('zone3_return_started',via=2,target_x_px=center,tolerance_px=band)
        if self.cancel.is_set():
            raise InterruptedError('창고 복귀 중 정지 요청')
        self.reopen_preparation_jaw_at_height()
        ready()
        self.axis(5,self.p['marker_tilt'],False)
        previous=None
        stalled=0
        moved=0.
        reframed=False
        step=0
        while True:
            q=ready()
            if not self.p['marker_tilt']-13<=q[4]<=self.p['marker_tilt']+13:
                raise Stop('RETURN_WALL_VIEW','복귀 중 벽 표식을 보는 각도를 확인하지 못했습니다.',details=dict(pose=q))
            try:
                _,_,mark=self.stable(read,(0.,6.,6.),timeout=1.6,required_frames=2,
                                     axes=('zone','center_x_px','center_y_px'))
            except Stop as error:
                if error.code!='VISION_UNSTABLE' or reframed:
                    raise
                ready()
                self.axis(5,self.p['marker_tilt']-8,False)
                reframed=True
                continue
            zone,x=mark['zone'],mark['cx']
            if previous is not None:
                if previous['zone']==2 and zone!=2:
                    raise Stop('RETURN_CIRCLE_LOST','후진 중 원 표식을 놓쳐 추가로 이동하지 않았습니다.')
                if zone==previous['zone']:
                    delta=x-previous['cx']
                    if delta < -7. or delta>LOADING_SYMBOL_MAX_STEP_PX:
                        raise Stop('BASE_TRACKING','복귀 표식의 이동 방향 또는 거리가 예상과 다릅니다.',
                                   details=dict(delta_px=delta,limits_px=(-7.,LOADING_SYMBOL_MAX_STEP_PX)))
                    stalled=stalled+1 if delta<1.8 else 0
                    moved+=max(0.,delta)
                else:
                    stalled=0
            self.emit('zone3_return_observation',step=step,observed_zone=zone,x_px=x,offset_px=x-center)
            if zone==2 and abs(x-center)<=band:
                ready()
                self.emit('zone3_middle_circle_confirmed',steps=step,x_px=x,offset_px=x-center,frames=2)
                self._returning_from_middle=True
                try:
                    self.face_warehouse()
                finally:
                    self._returning_from_middle=False
                self.emit('zone3_warehouse_return_complete',steps=step)
                return
            # No blind travel after passing the center, losing progress or
            # exceeding one observed lane spacing plus one bounded pulse.
            if (zone==2 and x>center+band) or (zone==3 and x>555.) or stalled>=3 or moved>325.+LOADING_SYMBOL_MAX_STEP_PX:
                raise Stop('RETURN_ROUTE_LOST','2번 원 복귀 중 위치 또는 이동량을 확인하지 못했습니다.',
                           details=dict(zone=zone,x_px=x,travel_px=moved,stalled=stalled,step=step))
            ready()
            self.pulse(-1, min(70.,center-x) if zone==2 else 36.,True,False)
            previous=mark
            step+=1

    def place(self, dest, hold, *, approach_only=False):
        self._floor_touchdown=None
        self._floor_release_view=None
        self._floor_seat_board_anchors=()
        try:
            record=self._place(dest,hold,approach_only=approach_only)
            if not approach_only and dest.zone==3 and record.get('parked') and self.held is None:
                # Finish all before/after placement images before moving the chassis.
                # A failed return must not cause a second delivery of this cube.
                try:
                    self.return_via_middle_bay()
                except (Stop, InterruptedError, OSError, RuntimeError, ValueError, cv2.error) as error:
                    code=getattr(error,'code','RETURN_STOPPED')
                    record.update(warehouse_ready=False,return_code=code,return_reason=str(error))
                    self.emit('zone3_return_stopped',code=code,**control_stop_fields(error))
                else:
                    record.update(warehouse_ready=True,returned_via=2)
            return record
        finally:
            if hold:
                hold.pop('floor_view_grip',None)
                hold.pop('checked_floor_seat',None)
            self._floor_touchdown=None
            self._floor_projection=None
            self._floor_down_active=False
            self._floor_release_view=None
            self._floor_seat_board_anchors=()

    def _place(self, dest, hold, *, approach_only=False):
        reviewed=bool(hold and hold.get('verified_shoulder_lead'))
        pan, shoulder, elbow, tilt = self.target['release']
        low_floor=(dest==Slot(1,1) and getattr(self,'resume_loading_low_floor',False))
        if not low_floor:
            try:
                self.check_hold()
            except FloorGripReview as error:
                self.review_floor_grip(error)
                self.align_loading_floor(dest,bool(hold.get('verified_shoulder_lead')),True)
        seat = placement_axes(self.model,self.target,dest.level)
        x, z = tip(self.model, seat)
        floor_route=self.first_floor_route() if dest.level==1 else None
        release_axes=floor_route[-1] if floor_route else seat
        self.emit('placement_depth_target',zone=dest.zone,layer=dest.level,
                  depth_reference_zone=DEPTH_REFERENCE_ZONE,approach_depth_mm=self.target['approach_depth_mm'],
                  outward_mm=self.target['outward_mm'],release_ticks=release_axes,
                  release_target_mm=tip(self.model,release_axes))
        if not (130. <= x <= 168. and 26. <= z <= 91.):
            raise Stop('SEAT_RECIPE', '가르친 적재 좌표가 확인 범위를 벗어납니다.')

        def board(a):
            shift = self.read_loading_board(a)
            return shift if board_image_aligned(shift,dest) else None

        reference_box=None
        if dest==Slot(1,1):
            choices=[b for b in vis.red_boxes(self.target['reference'])
                     if abs(b['cx']-self.target['guide_x'])<=30. and not b['clipped']]
            reference_box=choices[0] if len(choices)==1 else None
        grip_rechecked=None
        try:
            f, board_frame, board_shift = self.stable_board_view(board)
        except Stop as error:
            if (error.code not in ('VISION_UNSTABLE','BOARD_MARKER_MOVED') or low_floor or not hold.get('transport_turn_completed')
                    or not hold.get('lift_proven') or self.region!=dest or dest!=self.destination
                    or not self.travel_ready(self.check_hold())):
                raise
            # Reacquire this bay's pair before allowing a wheel correction.
            # Never drive from a lowered hover or from a stale board lock.
            self.loading_board_lock=None
            self.emit('placement_entry_realign',zone=dest.zone,layer=dest.level)
            self.align_loading_floor(dest,reviewed,True)
            f, board_frame, board_shift = self.stable_board_view(board)
        self.capture('board', f)
        board_pose=self.q()
        board_anchor=(board_frame,board_shift,board_pose) if reviewed else None
        if board_anchor is not None:
            self.remember_floor_fixed_flank(*board_anchor)
        if low_floor:
            grip_rechecked=self.recover_zone1_floor_grip(seat,board,reference_box)
        # Keep the aligned floor view while the chassis remains stationary.
        hover_z=loading_hover_height(dest,z)
        if dest.level==3:
            self.emit('stack_approach_height',zone=dest.zone,layer=dest.level,
                      seat_mm=z,hover_mm=hover_z,clearance_mm=hover_z-z)
        if not getattr(self,'resume_loading_hover',False):
            if hold:
                hold.pop('floor_view_grip',None)
            q=self.check_hold()
            hover_origin=q
            # The base is stationary between this board observation and the
            # hover. Never reuse it for another movement, even on failure.
            options=(dict(distance_context=dict(confirm=lambda actual:
                        not self.hover_close_enough(actual,hover_origin,x,hover_z))) if reviewed else {})
            self._aligned_hover=(dest,board_pose)
            try:
                move_pose(self,solve(self.model,x,hover_z,q[1:3]),
                          (105.,x+16.),(hover_z-6.,133.),True,clearance=True,**options)
            except Stop as error:
                if not reviewed or error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                    raise
                q=self.check_hold()
                xx,zz=tip(self.model,q[1:3])
                if not self.hover_close_enough(q,hover_origin,x,hover_z):
                    raise
                self.ensure_visible(False)
                self.emit(f'zone{dest.zone}_hover_from_feedback',pose=q,radial_error_mm=xx-x,above_mm=zz-hover_z,
                          trigger_code=error.code)
            finally:
                self._aligned_hover=None
            hover=self.check_hold()
            if self.floor_camera_goal()-hover[4]>=3:
                self.aim_at_floor(reviewed,'hover')
            if board_anchor is not None:
                self.recheck_hover_board(board_anchor,hover)
            self.align_loading_board(dest,allow_base=False)
        elif not getattr(self,'resume_loading_seated',False):
            self.aim_at_floor(reviewed,'resume_hover')
            self.align_loading_board(dest,allow_base=False)
        if dest.level==1 and not getattr(self,'resume_loading_seated',False):
            _,reference,shift=self.stable_board_view(board)
            q=self.check_hold()
            hold['checked_floor_seat']=q
            if not shift.get('anchor_method'):
                self.loading_board_lock=(reference,shift,q)
            self.remember_floor_fixed_flank(reference,shift,q)
            # All bays share the same descent. Only the taught seat varies.
            for height,_ in FLOOR_APPROACH_STEPS:
                q=self.check_hold()
                if tip(self.model,q[1:3])[1]<=height+2.3:
                    continue
                leg=solve(self.model,x,height,q[1:3])
                self.run_placement_leg(leg,lambda: self.lower_first_floor_leg(leg))
                self.verify_first_floor_seat_tracking(timeout=3.)
            route=floor_route
            seat=route[-1]
            x,z=tip(self.model,seat)
            verified=self.run_placement_leg(seat,lambda: self.lower_from_floor_reference(
                route,approach_only=approach_only),final=not approach_only,floor_reference=True)
            if not approach_only:
                item,before,reading=verified
                pose=self.guard(force=True)
                latest=self.check_hold()
                if (not self._floor_touchdown['confirmed'] or
                        any(max(abs(p[i]-self._floor_touchdown['verified_pose'][i]) for i in (0,1,2,4))>2
                            for p in (pose,latest))):
                    raise Stop('SEAT_POSE','집게를 열기 전 확인된 안착 자세가 달라졌습니다.',
                               details=dict(pose=latest,verified_pose=self._floor_touchdown['verified_pose'],limit_ticks=2))
                self.emit('seat_verified',pose=pose,image=self.capture('seated',item),
                          floor_markers=confirm_bay(before,dest.zone),reference_zone=2)
                released=self.release_at_target(x,z,hover_z)
                return self.completed_floor_placement(released,reading)
        elif dest.level>1 and not getattr(self,'resume_loading_seated',False):
            # Give the synchronized controller one endpoint. Its feedback loop
            # still checks both joints and the swept path on every command.
            self.stable_board_view(board)
            q=self.check_hold()
            rise=6. if approach_only else 0.
            goal=solve(self.model,x,z+rise,q[1:3]) if approach_only else seat
            current=tip(self.model,q[1:3])
            self.emit('stack_descent_target',zone=dest.zone,layer=dest.level,pose=q,
                      start_mm=current,target_mm=tip(self.model,goal),target_ticks=goal,
                      approach_only=approach_only)
            with self.final_seat_speed(hold,not approach_only):
                self.run_placement_leg(goal,lambda: move_pose(
                    self,goal,(x-8.,x+7.),(max(25.,z+rise-2.7),max(hover_z+5.,current[1]+4.)),True,
                    seat_height_max=None if approach_only else self.seat_height_max(z)),final=not approach_only)
        if approach_only:
            f,before,shift=self.stable_board_view(board)
            q=self.check_hold()
            px,pz=tip(self.model,q[1:3])
            clearance=pz-z
            if abs(px-x)>2.4 or not 3.6<=clearance<=8.4:
                raise Stop('LOADING_APPROACH_VIEW','내려놓기 직전의 깊이 또는 높이 간격이 허용 범위를 벗어났습니다.',
                           details=dict(pose=q,depth_error_mm=px-x,depth_limit_mm=2.4,
                                        clearance_mm=clearance,clearance_limits_mm=(3.6,8.4)))
            return dict(pose=q,clearance_mm=round(clearance,2),image=self.capture('before-release',f),
                        jaw_opened=False)
        if grip_rechecked is None:
            f,before,shift=self.stable_board_view(board)
            try:
                self.check_hold()
            except Stop as error:
                if dest!=Slot(1,1) or error.code!='HOLD_CHANGED':
                    raise
                grip_rechecked=self.recover_zone1_floor_grip(seat,board,reference_box)
        if grip_rechecked is not None:
            f,before,reading=grip_rechecked
            latest=self.guard(force=True)
            if (max(abs(a-b) for a,b in zip(latest,reading['pose']))>2
                    or self.bus.read2(4,42)!=392):
                raise Stop('HOLD_CHANGED','집게를 열기 직전에 측정한 큐브 자세가 바뀌었습니다.')
            shift=reading['shift']
        actual = self.q()
        ax,az=tip(self.model,actual[1:3])
        # Replan from measured arm position within the original corridor.
        while (dest.level>1 and grip_rechecked is None
                and x-8.<=ax<=x+7. and z+2.7<=az<=hover_z+5.
                and (az>self.seat_height_max(z) or abs(ax-x)>self.seat_release_window())):
            # Limit lateral correction close to the supporting cube.
            if az<=self.seat_height_max(z) and abs(ax-x)>4.:
                break
            self.emit('seat_distance_replanned',pose=actual,target_mm=(x,z),measured_mm=(ax,az))
            with self.final_seat_speed(hold,True):
                self.run_placement_leg(seat,lambda: move_pose(
                    self,seat,(x-8.,x+7.),(max(25.,z-2.7),max(hover_z+5.,az+4.)),True,
                    seat_height_max=self.seat_height_max(z)),final=True)
            f,before,shift=self.stable_board_view(board)
            actual=self.check_hold()
            previous_z=az
            ax,az=tip(self.model,actual[1:3])
            if previous_z-az<.5:
                break
        limit=self.seat_release_window()
        ceiling=self.seat_height_max(z)
        if not (abs(ax-x)<=limit and z-limit<=az<=ceiling):
            raise Stop('SEAT_POSE', '집게를 열기 전 적재 자세를 확인하지 못했습니다.',
                       details=dict(pose=actual,actual_mm=(ax,az),target_mm=(x,z),depth_limit_mm=limit,
                                    height_limits_mm=(z-limit,ceiling),pan_target=pan,tilt_target=tilt,
                                    pan_actual=actual[0],tilt_actual=actual[4]))
        self.emit('seat_verified', pose=actual, image=self.capture('seated', f),
                  floor_markers=confirm_bay(before,dest.zone))
        seated=zone1_cube_on_board(before,shift,reference_box) if reference_box is not None else None
        # The higher approach applies only with cargo. Keep the empty-arm retreat.
        retreat_z=max(86.,z+22.)
        if reviewed:
            return self.release_reviewed_zone_one(x,z,retreat_z)
        released=self.release_at_target(x,z,retreat_z)
        if dest!=Slot(1,1):
            return released
        verified=dict(verified=False)
        if seated is not None and released['parked']:
            def observed(frame):
                q=self.q()
                if not self.empty_ready_at_height(q) or max(abs(q[j]-actual[j]) for j in (0,4))>2:
                    return None
                shift=board(frame)
                return zone1_cube_on_board(frame,shift,reference_box) if shift is not None else None
            try:
                item,_,after=self.measured_view('place.withdrawal',observed,(2.,2.5,2.2),timeout=4.)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
            else:
                verified=dict(verified=True,**placed_cube_shift(seated,after),image=self.capture('after-jaw-withdrawal',item))
                self.emit('placement_verified',zone=1,layer=1,**verified)
        if not verified['verified']:
            self.emit('placement_unverified',zone=1,layer=1,reason='cube_or_withdrawal_not_verified')
        return dict(released,placement_check=verified)

    def finish_open_seat(self):
        """Verify the released cube and withdraw without another jaw movement."""
        pan,s,e,tilt=self.target['release']
        x,z=tip(self.model,self.first_floor_route()[-1])
        refbox,=vis.red_boxes(self.target['reference'])
        previous=cv2.imread(str(self.resume_open_seat))
        def observed(frame):
            shift=self.read_loading_board(frame)
            if shift is None or abs(shift['cx'])>BOARD_LATERAL_LIMIT_PX or abs(shift['bottom'])>board_vertical_limit_px(self.destination):
                return None
            return zone1_cube_on_board(frame,shift,refbox)
        before=observed(previous) if previous is not None else None
        f,_,current=self.measured_view('place.open_seat',observed,(2.,2.5,2.2),timeout=4.)
        if before is None:
            raise Stop('SEAT_VIEW','집게를 빼기 전에 큐브가 바닥에 반듯하게 놓였는지 확인하지 못했습니다.')
        self.note_cargo_tilt(current,'before_withdrawal',5.)
        self.emit('release_clear_verified',image=self.capture('before-jaw-withdrawal',f))
        withdrawn=self.release_at_target(x,z,max(86.,z+22.),already_open=True)
        result=dict(verified=False)
        if withdrawn['parked']:
            try:
                frame,_,after=self.measured_view('place.open_check',observed,(2.,2.5,2.2),timeout=4.)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
            else:
                result=dict(verified=True,**placed_cube_shift(before,after),image=self.capture('after-jaw-withdrawal',frame))
                self.emit('placement_verified',zone=1,layer=1,**result)
        if not result['verified']:
            self.emit('placement_unverified',zone=1,layer=1,reason='cube_or_withdrawal_not_verified')
        return dict(withdrawn,placement_check=result)

    def prepare_warehouse_after_placement(self,released,x,z,hover_z,carry_arm=None,carry_rise_mm=None):
        """Clear the placed cube and restore the outbound travel height, without turning."""
        release_height=tip(self.model,released[1:3])[1]
        target=tuple(carry_arm or ())
        reuse=len(target)==2 and at_travel_height(*target)
        if not reuse:
            target=tuple(self.p['high'])
        target_height=tip(self.model,target)[1]
        self.emit('post_placement_lift_started',pose=released,target=target,target_height_mm=round(target_height,2),
                  release_height_mm=round(release_height,2),pick_rise_mm=carry_rise_mm,reused_carry_pose=reuse)

        def verify_empty(p):
            load=self.bus.read2(4,60)&1023
            if (self.held is not None or not release_in_range(p[3])
                    or max(abs(p[j]-released[j]) for j in (0,4))>2):
                raise Stop('POST_PLACE_EMPTY_POSE','빈 집게를 올리는 중 집게나 고정 축이 허용 범위를 벗어났습니다.',
                           details=dict(pose=p,release_pose=released,jaw_load=load,
                                        tick_limits=RELEASE_JAW_TICKS,fixed_limit_ticks=2))

        # Keep the tested near-vertical withdrawal before retracting above the stack.
        retreat=solve(self.model,x,hover_z,released[1:3])
        retreat_min=max(24.8,z-2.8)
        if self.destination.level==1 and FLOOR_DESCENT_MIN_Z_MM<=release_height<retreat_min:
            retreat_min=release_height
        move_pose(self,retreat,(x-9.,x+7.),(retreat_min,hover_z+7.),False,clearance=True,monitor=verify_empty)
        actual=self.guard(force=True)
        verify_empty(actual)
        radial,vertical=(105.,185.),(80.,132.)
        def reached(p):
            return self.empty_ready_at_height(p)
        def fits(axes):
            px,pz=tip(self.model,axes)
            return radial[0]<=px<=radial[1] and vertical[0]<=pz<=vertical[1]
        # Use the same checked upper corridor as the outbound lift. On a
        # delayed joint, derive the second attempt from the measured pose.
        for attempt in (1,2):
            if reached(actual):
                break
            if not reuse or not all(fits(p) for p in arm_tick_path(actual[1:3],target)):
                self.to_high(startup=True)
                actual=self.guard(force=True)
                verify_empty(actual)
                break
            try:
                self._arm_leg(target,radial,vertical,empty_recovery=True,monitor=verify_empty,
                              finish_at_feedback=reached)
            except Stop as error:
                if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                    raise
                self.emit('post_placement_lift_recheck',attempt=attempt,trigger=error.code,target=target)
            actual=self.guard(force=True)
            verify_empty(actual)
        if not self.empty_ready_at_height(actual):
            actual=self.restore_empty_return(actual)
            verify_empty(actual)
        height=self.measured_tip(actual[1:3])[1]
        if not self.empty_ready_at_height(actual):
            raise Stop('POST_PLACE_TRAVEL_HEIGHT','빈 팔 복귀 후 집게 위치가 주행 범위를 벗어났습니다.',
                       details=dict(pose=actual,target=target,height_mm=height,target_height_mm=target_height,
                                    failed_checks=self.travel_failures(actual,False)))
        self.emit('post_placement_lift_verified',pose=actual,height_mm=round(height,2),
                  rise_mm=round(height-release_height,2),target_height_mm=round(target_height,2))

    def release_at_target(self,x,z,hover_z,*,already_open=False):
        """Release the cube, withdraw without regripping, and prepare the empty arm."""
        carry=self.held or {}
        carry_arm=carry.get('carry_arm')
        carry_rise=carry.get('carry_rise_mm')
        closed_tick=getattr(self,'resume_closed_tick',None) if already_open else carry.get('tick')
        if not already_open:
            # Only reached after seating verification. Cancellation must leave the jaws closed.
            before=self.guard(force=True)
            self.emit('seat_settle_started',pose=before,seconds_to_open=.5)
            if self.cancel.wait(.5):
                raise InterruptedError('안착 대기 중 정지 요청이 들어와 집게를 열지 않았습니다.')
            after=self.guard(force=True)
            reference=(getattr(self,'_floor_touchdown',None) or {}).get('verified_pose',before)
            drift=max(abs(a-b) for a,b in zip(after,reference))
            window=self.seat_release_window()
            if not self.can_release(after,reference,window):
                raise Stop('SEAT_POSE','안착 후 집게 위치 또는 파지 상태가 바뀌었습니다.',
                           details=dict(reference=reference,pose=after,drift_ticks=drift,limit_ticks=2,
                                        actual_mm=self.measured_tip(after[1:3]),limit_mm=window,
                                        reference_mm=self.measured_tip(reference[1:3]),holding=self.held is not None))
            self.emit('seat_settled',pose=after,settle_seconds=.5)
        steps=() if already_open else ((414,(405,489)),(437,(425,489)),
                                       (RELEASE_JAW_GOAL,RELEASE_JAW_TICKS))
        actual_jaw=None
        for release_goal, limits in steps:
            readings=ReleaseReadings(release_goal,limits)
            final=release_goal==RELEASE_JAW_GOAL
            settling=dict(open_from_tick=actual_jaw) if final else {}
            if final:
                settling['timeout']=4.2
            try:
                actual_jaw=self.jaw(release_goal,readings,**settling)
            finally:
                self.freeze((4,))
            if actual_jaw is None and final:
                # A transitioning sample can miss jaw()'s deadline even
                # when the actual opening then settles beyond threshold.
                votes=[]
                for _ in range(10):
                    q=self.guard(force=True)
                    load=self.bus.read2(4,60)&1023
                    if readings(q[3],load):
                        votes=(votes+[q[3]])[-3:]
                        if len(votes)==3 and max(votes)-min(votes)<=2:
                            break
                    else:
                        votes.clear()
                    self.cancel.wait(.07)
                if len(votes)==3 and max(votes)-min(votes)<=2:
                    actual_jaw=votes[-1]
                    self.emit('jaw_release_settled',ticks=votes,load=load)
            if actual_jaw is None:
                raise Stop('JAW_RELEASE',readings.failure(),details=readings.details())
            self.emit('jaw_open',tick=actual_jaw,**readings.details())

        q = self.guard(force=True)
        load=self.bus.read2(4,60)&1023
        if not release_in_range(q[3]):
            raise Stop('JAW_NOT_CLEAR','회수 전 집게 {}눈금. 허용 {}~{}눈금.'.format(q[3],*RELEASE_JAW_TICKS),
                details=dict(tick=q[3],load=load,tick_limits=RELEASE_JAW_TICKS))
        # The new encoder window overlaps a loaded grasp. A reading that is
        # still within the measured grip variation cannot prove separation.
        if closed_tick is None or q[3]-closed_tick<=WAREHOUSE_LIFT_GRIP_WIDTH_TICKS:
            raise Stop('JAW_NOT_CLEAR','잡을 때 {}눈금, 회수 전 {}눈금. 집게가 {}눈금 넘게 벌어진 것을 확인하지 못했습니다.'.format(
                closed_tick,q[3],WAREHOUSE_LIFT_GRIP_WIDTH_TICKS),
                details=dict(closed_tick=closed_tick,tick=q[3],load=load,grip_variation_ticks=WAREHOUSE_LIFT_GRIP_WIDTH_TICKS))
        self.held=None
        self._floor_touchdown=None
        self.emit('cube_released', pose=q)
        try:
            self.prepare_warehouse_after_placement(q,x,z,hover_z,carry_arm,carry_rise)
        except (Stop, InterruptedError, OSError, RuntimeError, ValueError) as e:
            self.emit('park_stopped',**control_stop_fields(e),code=getattr(e,'code','PARK_STOPPED'))
            return dict(parked=False,warehouse_ready=False)
        return dict(parked=True,warehouse_ready=True)


def transfer_json(payload):
    def measurement(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        return str(value)
    return json.dumps(payload, ensure_ascii=False, default=measurement)


def claim_held_proof(log,color,slot):
    """A one-shot, local continuation for the unchanged, stopped grasp."""
    if log.parent.name!='loading-test-runs' or not re.fullmatch(r'transfer-[0-9a-f]{12}\.jsonl',log.name):
        return None
    pending=log.parent/'resume-held-proof.json'
    try:
        ticket=json.loads(pending.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    if not isinstance(ticket,dict):
        raise Stop('RESUME_LOG','집기 이어받기 기록의 형식이 잘못되었습니다.')
    if (ticket.get('color')!=color or ticket.get('zone')!=slot.zone or ticket.get('layer')!=slot.level):
        return None
    claimed=log.with_suffix('.resume-claimed')
    try:
        pending.replace(claimed)
    except FileNotFoundError:
        return None
    try:
        job=ticket.get('job_id','')
        created=ticket.get('created')
        if (not isinstance(job,str) or not re.fullmatch('[0-9a-f]{12}',job)
                or type(ticket.get('generation')) is not int or type(created) not in (int,float)
                or not 0.<=time.time()-created<=180.):
            raise Stop('RESUME_LOG','현재 요청에 유효한 집기 이어받기 기록이 아닙니다.')
        prior=log.parent/('transfer-'+job+'.jsonl')
        rows=[json.loads(line) for line in prior.read_text(encoding='utf-8').splitlines()]
        transported=[r for r in rows if r.get('event') in ('transport_height_verified','loading_board_resumed')]
        if (slot==Slot(1,1) and rows[-1].get('code')=='JAW_RELEASE' and len(transported)==1
                and (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))==(color,*slot)
                and not any(r.get('event') in ('cube_released','placed') for r in rows)):
            seats=[r for r in rows if r.get('event')=='seat_verified']
            openings=[r.get('tick') for r in rows if r.get('event')=='jaw_open']
            prior_id=transported[0].get('previous_job','')
            if (len(seats)==1 and len(openings)==2 and 405<=openings[0]<=420 and 425<=openings[1]<=449
                    and isinstance(prior_id,str) and re.fullmatch('[0-9a-f]{12}',prior_id) and prior_id!=job):
                pose=seats[0].get('pose')
                older=[json.loads(line) for line in (log.parent/('transfer-'+prior_id+'.jsonl')).read_text().splitlines()]
                board=[r.get('previous_job','') for r in older if r.get('event')=='loading_board_resumed']
                if (isinstance(pose,list) and len(pose)==5 and all(type(q) is int for q in pose)
                        and len(board)==1 and isinstance(board[0],str) and re.fullmatch('[0-9a-f]{12}',board[0])):
                    before=log.parent/('transfer-'+job+'-seated.jpg')
                    anchor=log.parent/('transfer-'+board[0]+'-resume-board.jpg')
                    if before.is_file() and anchor.is_file():
                        return dict(job_id=job,generation=ticket['generation'],closed=pose,pose=pose,
                                    open_seat=before,seating_board=anchor)
        if transported:
            camera_short=(rows[-1].get('code')=='LOADING_BOARD_CAMERA_STALLED' or
                          rows[-1].get('code')=='STOPPED' and rows[-1].get('reason')=='Camera 5 stalled')
            descents=[r for r in rows if r.get('event')=='arm_descent_stalled']
            completed=[r for r in rows if r.get('event')=='arm_descent_verified']
            paused_hover=None
            paused_seating=None
            seating_board=None
            paused_seated=False
            if (slot==Slot(1,1) and rows[-1].get('code')=='VISION_UNSTABLE'
                    and len(completed)==2 and sum(r.get('event')=='arm_descent_started' for r in rows)==2
                    and len(transported)==1 and transported[0].get('event')=='loading_board_resumed'
                    and completed[-1].get('target')==[892,554]):
                axes=completed[-1].get('actual')
                anchor=transported[0].get('previous_job','')
                if (isinstance(anchor,str) and re.fullmatch('[0-9a-f]{12}',anchor) and anchor!=job
                        and isinstance(axes,list) and len(axes)==2
                        and all(type(q) is int for q in axes)
                        and max(abs(a-b) for a,b in zip(axes,(892,554)))<=7):
                    candidate=log.parent/('transfer-'+anchor+'-resume-board.jpg')
                    if candidate.is_file():
                        paused_seating=axes
                        seating_board=candidate
                        paused_seated=True
            if (slot==Slot(1,1) and rows[-1].get('code')=='ARM_STALLED' and len(descents)==1
                    and any(r.get('event')=='mission_stage' and r.get('stage')=='stack_cube' for r in rows)):
                stopped=descents[0]
                axes=stopped.get('actual')
                goal=stopped.get('target')
                if (isinstance(axes,list) and isinstance(goal,list) and len(axes)==len(goal)==2
                        and all(type(q) is int for q in axes+goal)
                        and 745<=axes[0]<=826 and 447<=axes[1]<=499
                        and 850<=goal[0]<=864 and 517<=goal[1]<=531
                        and 16.<=stopped.get('above_target_mm',0)<=40.
                        and abs(stopped.get('remaining_radial_mm',99))<=5.):
                    paused_seating=axes
            if (slot==Slot(1,1) and rows[-1].get('code')=='VISION_UNSTABLE' and len(completed)==1
                    and sum(r.get('event')=='arm_descent_started' for r in rows)==1):
                axes=completed[0].get('actual')
                if isinstance(axes,list) and len(axes)==2 and 710<=axes[0]<=765 and 415<=axes[1]<=465:
                    paused_hover=axes
                elif (isinstance(axes,list) and len(axes)==2 and 846<=axes[0]<=861
                        and 512<=axes[1]<=530 and len(transported)==1
                        and transported[0].get('event')=='loading_board_resumed'):
                    candidate=log.parent/('transfer-'+job+'-resume-board.jpg')
                    if candidate.is_file():
                        paused_seating=axes
                        seating_board=candidate
            if (slot==Slot(1,1) and rows[-1].get('code')=='BOARD_POSE' and not completed
                    and not any(r.get('event')=='arm_descent_started' for r in rows)
                    and len(transported)==1 and transported[0].get('event')=='loading_board_resumed'):
                resume=transported[0]
                original=resume.get('previous_job','')
                pose=resume.get('pose')
                if (isinstance(original,str) and re.fullmatch('[0-9a-f]{12}',original)
                        and original!=job and isinstance(pose,list) and len(pose)==5
                        and all(type(q) is int for q in pose)):
                    ancestry=[json.loads(line) for line in (log.parent/('transfer-'+original+'.jsonl')).read_text(
                              encoding='utf-8').splitlines()]
                    proof=[r for r in ancestry if r.get('event')=='arm_descent_verified']
                    axes=proof[0].get('actual') if len(proof)==1 else None
                    if (ancestry[-1].get('code')=='VISION_UNSTABLE'
                            and (ancestry[0].get('color'),ancestry[0].get('zone'),ancestry[0].get('layer'))==(color,*slot)
                            and not any(r.get('event') in ('seat_verified','cube_released','jaw_open') for r in ancestry)
                            and isinstance(axes,list) and len(axes)==2 and all(type(q) is int for q in axes)
                            and 710<=axes[0]<=765 and 415<=axes[1]<=465
                            and max(abs(a-b) for a,b in zip(axes,pose[1:3]))<=5):
                        paused_hover=axes
            paused_descent=(slot==Slot(1,1) and rows[-1].get('code')=='ARM_STALLED'
                            and len(descents)==1 and descents[0].get('above_target_mm',0)>=33.
                            and at_travel_height(*descents[0].get('actual',(0,0))))
            if (len(transported)!=1 or
                    not (paused_descent or paused_seating or camera_short or rows[-1].get('code') in ('VISION_UNSTABLE','BOARD_POSE','BOARD_ALIGNMENT'))
                    or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(color,*slot)
                    or not any(r.get('event')=='mission_stage' and r.get('stage')=='align_loading_zone' for r in rows)
                    or any(r.get('event') in ('placed','seat_verified','cube_released','jaw_open') for r in rows)):
                raise Stop('RESUME_LOG','적재장 앞에서 정렬 중 멈춘 기록이 아닙니다.')
            closed=transported[0].get('pose')
            if not (isinstance(closed,list) and len(closed)==5 and all(type(q) is int and 0<=q<=1023 for q in closed)):
                raise Stop('RESUME_LOG','운반 높이에서 읽은 관절값이 없습니다.')
            return dict(job_id=job,generation=ticket['generation'],closed=closed,pose=closed,loading_board=True,
                        paused_descent=paused_descent,paused_hover=paused_hover,paused_seating=paused_seating,
                        seating_board=seating_board,paused_seated=paused_seated)
        confirmed=[r for r in rows if r.get('event')=='lift_verified' and r.get('source')=='warehouse']
        if confirmed:
            resumed=[r for r in rows if r.get('event') in ('held_proof_resumed','held_proof_verify_resumed',
                                                         'verified_cargo_resumed')]
            stalls=[r for r in rows if r.get('event')=='arm_stall']
            if (len(confirmed)!=1 or len(resumed)!=1 or not stalls or rows[-1].get('code')!='ARM_STALLED'
                    or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(color,*slot)
                    or any(r.get('event') in ('placed','seat_verified','cube_released','jaw_open') or
                           r.get('event')=='mission_stage' and r.get('stage')=='align_loading_zone' for r in rows)):
                raise Stop('RESUME_LOG','운반 높이로 올리는 중 멈춘 확인된 큐브 기록이 아닙니다.')
            before=resumed[0].get('pose')
            axes=stalls[-1].get('actual')
            photo=Path(confirmed[0].get('image','')).name
            if (not photo.startswith('transfer-'+job+'-pick-') or not photo.endswith('.jpg')
                    or not all(isinstance(v,list) and len(v)==n and all(type(q) is int and 0<=q<=1023 for q in v)
                               for v,n in ((before,5),(axes,2)))):
                raise Stop('RESUME_LOG','확인 상승 영상이나 현재 정지 관절값이 없습니다.')
            return dict(job_id=job,generation=ticket['generation'],closed=before,
                        pose=[before[0],*axes,before[3],before[4]],photo=log.parent/photo,transport_only=True)
        contact_resume=[r for r in rows if r.get('event')=='held_proof_resumed']
        recovery=[r for r in rows if r.get('event')=='proof_recovery_started']
        if contact_resume:
            stalls=[r for r in rows if r.get('event')=='arm_stall']
            if (len(contact_resume)!=1 or not recovery or not stalls or not rows
                    or rows[-1].get('code')!='ARM_STALLED'
                    or (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(color,*slot)
                    or any(r.get('event') in ('lift_verified','placed','cube_released','jaw_open') for r in rows)):
                raise Stop('RESUME_LOG','이어받은 큐브의 확인 상승에서 멈춘 기록이 아닙니다.')
            before=contact_resume[0]
            probe=Path(before.get('image','')).name
            closed=before.get('pose')
            pose=recovery[-1].get('pose')
            axes=stalls[-1].get('actual')
            if (probe!='transfer-'+job+'-resumed-proof-floor.jpg'
                    or not all(isinstance(p,list) and len(p)==n and all(type(v) is int and 0<=v<=1023 for v in p)
                               for p,n in ((closed,5),(pose,5),(axes,2)))):
                raise Stop('RESUME_LOG','상승 전 영상이나 정지 자세 기록이 없습니다.')
            return dict(job_id=job,generation=ticket['generation'],closed=closed,
                        pose=[pose[0],*axes,pose[3],pose[4]],photo=log.parent/probe,verify_only=True)
        contacts=[r for r in rows if r.get('event')=='jaw_contact_measured']
        probes=[r for r in rows if r.get('event')=='warehouse_metric_midface_probe']
        if (not rows or rows[0].get('event')!='started' or
                (rows[0].get('color'),rows[0].get('zone'),rows[0].get('layer'))!=(color,*slot)
                or rows[-1].get('event')!='stopped' or rows[-1].get('code') not in ('ARM_PATH','ARM_STALLED')
                or len(contacts)!=1 or not recovery or not probes
                or contacts[0].get('goal')!=392 or not probes[-1].get('seconds',0)<contacts[0].get('seconds',0)<recovery[-1].get('seconds',0)
                or any(r.get('event') in ('lift_verified','placed','cube_released','jaw_open') and
                       r.get('seconds',0)>contacts[0].get('seconds',0) for r in rows)):
            raise Stop('RESUME_LOG','기존 집기가 짧은 상승 직전 닫힌 상태로 끝나지 않았습니다.')
        probe=Path(probes[-1].get('image','')).name
        if not probe.startswith('transfer-'+job+'-') or not probe.endswith('.jpg'):
            raise Stop('RESUME_LOG','직전 집기 영상 경로를 확인하지 못했습니다.')
        closed,pose=contacts[0].get('pose'),recovery[-1].get('pose')
        if not all(isinstance(p,list) and len(p)==5 and all(type(v) is int and 0<=v<=1023 for v in p)
                   for p in (closed,pose)):
            raise Stop('RESUME_LOG','직전 집기 관절값이 올바르지 않습니다.')
        return dict(job_id=job,generation=ticket['generation'],closed=closed,pose=pose,photo=log.parent/probe)
    finally:
        claimed.unlink()

def execute(color, zone, layer, profile=PROFILE, log=None, robot_factory=TransferRobot,
            cancel=None, progress=None, *, pick_only=False, transport_height=False,
            resume_held_proof=False, warehouse_view_only=False, loading_approach_only=False,
            held_placement_only=False,resume_warehouse_job=None):
    if resume_warehouse_job is not None and any((pick_only,transport_height,resume_held_proof,
                                                warehouse_view_only,loading_approach_only,held_placement_only)):
        raise ValueError('상승 재개와 다른 작업 모드를 동시에 지정할 수 없습니다.')
    if held_placement_only and any((pick_only,transport_height,resume_held_proof,warehouse_view_only,loading_approach_only)):
        raise ValueError('들고 있는 큐브의 적재는 다른 작업 모드와 동시에 실행할 수 없습니다.')
    color,slot=('red',Slot(1,1)) if warehouse_view_only else parameters(color,zone,layer)
    profile = Path(profile)
    cancel = cancel if cancel is not None else threading.Event()
    prefix=('warehouse-view-' if warehouse_view_only else 'loading-approach-' if loading_approach_only
            else 'held-placement-' if held_placement_only else 'transfer-')
    log = Path(log) if log else profile.parent / 'runs' / (prefix+uuid.uuid4().hex[:12]+'.jsonl')
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log.open('x',encoding='utf-8',buffering=1) as stream, observe_control_failures(lambda *a,**kw:emit(*a,**kw)):
        def emit(event, **data):
            row = dict(event=event, seconds=round(time.monotonic()-started,3), **data)
            stream.write(transfer_json(row)+'\n')
            if progress is not None:
                progress(row)
        if warehouse_view_only:
            emit('started',operation='warehouse_view')
        elif loading_approach_only:
            emit('started',operation='loading_approach',color=color,zone=zone,layer=layer)
        elif held_placement_only:
            emit('started',operation='held_placement',color=color,zone=zone,layer=layer)
        else:
            emit('started',color=color,zone=zone,layer=layer)
        try:
            handoff=(claim_held_proof(log,color,slot)
                     if resume_held_proof and not (pick_only or warehouse_view_only or loading_approach_only) else None)
            robot=robot_factory(profile,cancel,emit,log.with_suffix(''),color=color,slot=slot)
            robot.replan_distance_errors=True
            if resume_warehouse_job is not None:
                robot.resume_warehouse_job=resume_warehouse_job
            robot.use_warehouse_pick_pan=not (warehouse_view_only or loading_approach_only or held_placement_only)
            robot.continuous_warehouse_transfer=not (pick_only or warehouse_view_only or loading_approach_only
                                                     or held_placement_only) and handoff is None
            robot.loading_approach_only=loading_approach_only
            robot.held_placement_only=held_placement_only
            if handoff is not None:
                robot.resume=dict(held_proof=handoff)
            with robot:
                if warehouse_view_only:
                    emit('mission_stage',stage='warehouse_align')
                    pose=robot.face_warehouse()
                    return dict(status='ready',operation='warehouse_view',pose=pose,log=log.name)
                if loading_approach_only:
                    emit('mission_stage',stage='align_loading_zone',dest=slot)
                    robot.view(slot,hold=robot.held)
                    emit('mission_stage',stage='approach_loading_target',dest=slot)
                    evidence=robot.place(slot,robot.held,approach_only=True)
                    emit('loading_approach_ready',zone=zone,layer=layer,**evidence)
                    return dict(status='ready',operation='loading_approach',color=color,zone=zone,layer=layer,
                                evidence=evidence,log=log.name)
                if held_placement_only:
                    emit('mission_stage',stage='align_loading_zone',dest=slot)
                    robot.finish_loading_alignment(slot,carrying_reviewed=True)
                    emit('mission_stage',stage='stack_cube',dest=slot)
                    evidence=robot.place(slot,robot.held)
                    emit('placed',source='held',dest=slot,evidence=evidence)
                    return dict(status='placed',operation='held_placement',color=color,zone=zone,layer=layer,
                                evidence=evidence,log=log.name)
                if getattr(robot,'resume_aligned_descent',False):
                    emit('mission_stage',stage='stack_cube',dest=slot)
                    evidence=robot.place(slot,robot.held)
                    emit('placed',source='warehouse',dest=slot,evidence=evidence)
                    return dict(status='placed',color=color,zone=zone,layer=layer,log=log.name,evidence=evidence)
                if getattr(robot,'resume_loaded_transport_checked',False):
                    evidence=deliver(robot,'warehouse',slot,robot.held,emit)
                    return dict(status='placed',color=color,zone=zone,layer=layer,log=log.name,evidence=evidence)
                if handoff is not None or getattr(robot,'resume_loading_board',False) or getattr(robot,'resume_open_seat',None):
                    if getattr(robot,'resume_open_seat',None):
                        emit('mission_stage',stage='stack_cube',dest=slot)
                        evidence=robot.finish_open_seat()
                        emit('placed',source='warehouse',dest=slot,evidence=evidence)
                    elif getattr(robot,'resume_loading_board',False):
                        hold=robot.held if getattr(robot,'resume_loading_low_floor',False) else robot.finish_held_proof()
                        emit('mission_stage',stage='align_loading_zone',dest=slot)
                        robot.align_loading_board(slot,allow_base=not robot.resume_loading_hover)
                        emit('mission_stage',stage='stack_cube',dest=slot)
                        evidence=robot.place(slot,hold)
                        emit('placed',source='warehouse',dest=slot,evidence=evidence)
                    else:
                        hold=robot.finish_held_proof()
                        evidence=deliver(robot,'warehouse',slot,hold,emit)
                    return dict(status='placed',color=color,zone=zone,layer=layer,log=log.name,evidence=evidence)
                if pick_only:
                    hold=pick_from_source(robot,'warehouse',slot,emit)
                    if not hold.get('lift_proven'):
                        raise Stop('LIFT_UNCERTAIN','영상으로 큐브 상승을 확인하지 못했습니다.')
                    if transport_height:
                        robot.raise_for_transport(hold)
                    emit('picked',pose=robot.check_hold() if transport_height else robot.pick_only_pose(hold))
                    return dict(status='picked',color=color,log=log.name)
                evidence = transfer(robot,'warehouse',slot,emit)
            return dict(status='placed', color=color, zone=zone, layer=layer, log=log.name, evidence=evidence)
        except (Stop, OSError, ValueError, RuntimeError, InterruptedError) as e:
            code = getattr(e,'code','CANCELLED' if isinstance(e,InterruptedError) else 'STOPPED')
            status = ('not_found' if code == 'COLOR_NOT_FOUND' else
                      'cancelled' if code == 'CANCELLED' else 'stopped')
            error_fields=control_stop_fields(e)
            emit(status,code=code,**error_fields)
            result=dict(status=status,code=code,log=log.name,**error_fields)
            if warehouse_view_only:
                return dict(result,operation='warehouse_view')
            if loading_approach_only:
                result['operation']='loading_approach'
            if held_placement_only:
                result['operation']='held_placement'
            return dict(result,color=color,zone=zone,layer=layer)


def preflight(profile=PROFILE):
    data, cfg, _ = settings(profile)
    from grasp_kinematics import ArmModel
    model = ArmModel(cfg)
    expected = {'{}:{}'.format(z,l) for z in (1,2,3) for l in (1,2,3)}
    if set(data['cube_transfer_targets']) != expected:
        raise ValueError('Missing taught placement coordinates')
    # Exercise instance separation with the installed OpenCV and NumPy
    # before switching the live release pointer. No camera or motors needed.
    sample=np.full((360,640,3),220,np.uint8)
    sample[130:247,150:248]=(22,34,198)
    sample[170:286,255:355]=(22,34,198)
    sample[204:213,248:255]=(22,34,198)
    props=vis.warehouse_instances(sample)
    if len(props)!=2 or not all(b.get('partitioned') for b in props):
        raise ValueError('The installed cube detector did not separate touching candidates')
    overlay=detect_dashboard_cubes(sample)
    if len(overlay)!=2 or not all(b['color']=='red' and b.get('partitioned') for b in overlay):
        raise ValueError('Dashboard overlay does not match instance separation')
    sample[:]=220
    cv2.fillConvexPoly(sample,np.int32([[252,130],[328,130],[340,158],[338,224],[254,230]]),(29,36,145))
    cv2.fillConvexPoly(sample,np.int32([[202,230],[299,217],[339,278],[331,359],[220,359]]),(32,48,205))
    cv2.fillConvexPoly(sample,np.int32([[215,303],[339,278],[331,359],[220,359]]),(29,41,164))
    overlap=detect_dashboard_cubes(sample)
    if len(overlap)!=2 or sum(bool(b.get('occluded')) for b in overlap)!=1:
        raise ValueError('The installed detector did not recover the occluded cube')
    for z in (1,2,3):
        for l in (1,2,3):
            target = load_target(profile, data, Slot(z,l), model)
            wall = Wall(target['guide_reference'],Slot(z,l))
            if wall.read(target['guide_reference']) is None:
                raise ValueError('Missing guide intersections for {}:{}'.format(z,l))
            if held_patch(target['reference'],target['face'],dict(cx=0,bottom=0)) is None:
                raise ValueError('The taught face is not visible for {}:{}'.format(z,l))
            pan, s, e, tilt = target['release']
            x, h = tip(model,(s,e))
            if not (22<=pan<=75 and 598<=tilt<=627 and 130<=x<=168 and 26<=h<=91):
                raise ValueError('Unexpected calibrated pose {}:{} {}'.format(z,l,(x,h)))
            for dz in (0,6,13,22):
                tip(model,solve(model,x+target['depth_correction_mm'],h+dz,(s,e)))
            if l==1:
                bot=TransferRobot(profile,threading.Event(),lambda *a,**kw:None,profile.parent,
                                  color='red',slot=Slot(z,l))
                path=bot.first_floor_route()
                previous=49.
                for axes in path:
                    depth,height=tip(model,axes)
                    if not (bot.floor_depth-9.<depth<bot.floor_depth+6. and 31.<=height<previous):
                        raise ValueError('Invalid floor descent for zone {}'.format(z))
                    previous=height
                if abs(previous-34.27)>.35:
                    raise ValueError('First-floor height differs from the measured zone 2 release')
    return dict(status='preflight_ok',targets=len(expected), hardware_commanded=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--warehouse-view',action='store_true')
    mode.add_argument('--loading-approach',action='store_true')
    mode.add_argument('--resume-warehouse-job')
    parser.add_argument('--log', type=Path)
    parser.add_argument('color', nargs='?')
    parser.add_argument('zone', nargs='?', type=int)
    parser.add_argument('layer', nargs='?', type=int)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(),ensure_ascii=False))
        return
    cancel=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,lambda *_:cancel.set())
    def progress(event):
        print(transfer_json(dict(progress=event)),flush=True)
    result=execute(args.color,args.zone,args.layer,log=args.log,cancel=cancel,progress=progress,
                   resume_warehouse_job=args.resume_warehouse_job,
                   warehouse_view_only=args.warehouse_view,loading_approach_only=args.loading_approach)
    print(transfer_json(dict(result=result)),flush=True)


if __name__ == '__main__':
    main()
