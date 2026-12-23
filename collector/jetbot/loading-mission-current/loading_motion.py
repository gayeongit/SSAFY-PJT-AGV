"""Checked physical adapter for loading_mission. Uses the installed JetBot drivers."""
import base64
from collections import deque
from contextlib import ExitStack
from itertools import chain
import json
import math
from pathlib import Path
from socket import timeout as SocketTimeout
import time
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np

from camera_motion import CameraMotion
from startup_clearance import clear_startup_camera
from center_alignment import TRAVEL_BAND as CENTER_BAND
from control_diagnostics import collect_control_rejections
from grasp_hardware import Executor, angle, ticks
from grasp_kinematics import ArmModel
from line_follow import load_robot
from loading_mission import JawLateralTrim, NoLift, PickTargetLost, Slot, Stop
import loading_vision as vis
from look_hardware import chassis_ownership, new_servo_bus
from shoulder_peak import api_status, check_station_idle
from warehouse_red_pilot import image
from warehouse_midface import (CONTACT_TRIM_CLEARANCE_MM, GRIP_POSITION_LIMIT_MM, STALL_FACE_LIMIT_MM, stalled_contact_report,
                               MAX_PROBE_TIP_DEPTH_MM, MAX_PROBE_YAW_DEG,
                               OPEN_SIDE_CLEARANCE_MM, PROBE_AIM_DEPTH_MM, PROBE_AIM_HEIGHT_MM)

HERE = Path(__file__).resolve().parent
CONFIG = (HERE.parent/'grasp_calibration.json' if (HERE.parent/'grasp_calibration.json').exists()
          else HERE.parent/'look-around'/'app'/'grasp_calibration.json')
# Raw drive effort is advisory. Status and torque-enable are separate signals.
LOAD = (500,345,265,None,218)
# Extra time to obtain feedback. Motor speeds, pulse lengths and spatial
# guards use their own limits.
FEEDBACK_GRACE_S = 1.5
ARM_PROGRESS_LIMIT_S = 3.0+FEEDBACK_GRACE_S
FIRM_PROOF_START_MM = (20.,80.)
FIRM_PROOF_RISE_MM = (11.5,14.)
FIRM_PROOF_CEILING_MM = FIRM_PROOF_START_MM[1]+FIRM_PROOF_RISE_MM[1]+4.
TRANSPORT_ENTRY_SHOULDER_TICKS = 20
TRANSPORT_RECOVERY_TILT_DELTA_LIMIT_DEG = 20.0
TRANSPORT_ENTRY_TRIM_MM = (10.,10.)  # Depth, height after correction.


def transport_entry_within_limits(actual,end,remaining):
    return (abs(actual[0]-end[0])<=TRANSPORT_ENTRY_SHOULDER_TICKS
            and abs(actual[1]-end[1])<=12
            and abs(remaining[0])<=TRANSPORT_ENTRY_TRIM_MM[0]
            and abs(remaining[1])<=TRANSPORT_ENTRY_TRIM_MM[1])


# The loading API tolerates more elbow travel than standalone centering.
TRAVEL_BAND = (CENTER_BAND[0], (CENTER_BAND[1][0], 360))
# Empty warehouse preparation and withdrawal feedback only, never motor targets.
EMPTY_READY_BAND = ((500,700),(300,400))
EMPTY_CORRECTION_MIN_MM = 100.
EMPTY_READY_MIN_MM = 116.
EMPTY_STARTUP_PATH_CEILING_MM = 300.
# Initial feedback only. The commanded view and its alignment window stay calibrated.
EMPTY_WAREHOUSE_START_PAN = (800,1000)


def warehouse_start_pan_ok(pan):
    lo,hi=EMPTY_WAREHOUSE_START_PAN
    return lo<=pan<=hi


def empty_ready_in_band(shoulder,elbow):
    return all(lo<=value<=hi for value,(lo,hi) in zip((shoulder,elbow),EMPTY_READY_BAND))


def at_travel_height(shoulder, elbow):
    return all(lo <= v <= hi for v, (lo, hi) in zip((shoulder, elbow), TRAVEL_BAND))


def warehouse_carry_lane(x,z,inner,minimum):
    """Union of the checked lower and upper lanes for one uninterrupted lift."""
    return ((inner<=x<=190. and minimum<=z<=104.) or
            (105.<=x<=185. and 80.<=z<=132.))


# Stationary, empty, already facing the warehouse. Never for a road crossing.
WAREHOUSE_SURVEY_BAND = EMPTY_READY_BAND
SEAT_POSITION_TOLERANCE_MM = (1.7, 1.5)
SEAT_DESCENT_TICK_LIMIT = 7
PLACEMENT_DESCENT_TICK_LIMIT = 20  # Per axis, all bays and layers with a carried cube.
PLACEMENT_DESCENT_LIMITS_MM = (10.0, 10.0)  # Depth and height before precision seating.
WAREHOUSE_UPPER_TICK_LIMIT = 20
WAREHOUSE_DESCENT_MIN_TICKS = 3
WAREHOUSE_APPROACH_CEILING_MM = 150.
WAREHOUSE_UPPER_LIMITS_MM = (10.,10.)  # Absolute depth and height at the empty 84 mm waypoint.
GRIP_OFFSET_TICK_LIMITS = dict(shoulder=30, elbow=30)
# The handoff tolerance does not increase the travel of a single correction.
OPEN_ELBOW_STEP_LIMIT = 15
GRIP_OFFSET_POSITION_LIMIT_MM = GRIP_POSITION_LIMIT_MM
GRIP_LATERAL_LIMIT_MM = 4.
FLOOR_REACQUIRE_MIN_JAW_TICK = 400
# Agreement between predicted and observed depth after an open-jaw correction.
# The absolute contact position and height still use GRIP_POSITION_LIMIT_MM.
GRIP_DEPTH_CHANGE_LIMIT_MM = 8.0
RAW_PAD_DEPTH_LIMIT_MM = 15.0
RAW_PAD_HEIGHT_LIMIT_MM = 14.5
# Reopened probe before trimming only. Closing still uses the contact limits.
REOPENED_PROBE_ERROR_LIMIT_MM = 20.0
# Aim precisely while the arm is moving. Use the wider envelope only
# when handing a settled, open gripper over to the visual contact check.
GRIP_TRIM_AIM_MM = 1.5
# Open warehouse correction only, ordered as radial depth and height.
OPEN_TRIM_LIMITS_MM = (2., GRIP_TRIM_AIM_MM)
GRIP_REFERENCE_HEIGHT_MM = 3.
PROBE_HEIGHT_LIMIT_MM = GRIP_POSITION_LIMIT_MM
GRIP_OFFSET_ELBOW_RATE = 74
GRIP_OFFSET_SHOULDER_RECOIL_TICKS = 5
EMPTY_RISE_REDRIVE_RATE = 96
UPPER_REDRIVE_RATE = 96
UPPER_REDRIVE_LEAD = 24
UPPER_REDRIVE_WINDOW_S = .80+FEEDBACK_GRACE_S
JAW_CONTACT_CONFIRM_SAMPLES = 2
# Measured encoder band for contact with the station's 30 mm cubes.
CUBE_CONTACT_TICKS = (396,409)
WIDTH_CONTACT_SAMPLES = 3
JAW_CONTACT_TIMEOUT_S = 2.7
PICK_GRIP_SETTLE_SECONDS = .5
NEAR_PROBE_TRIM_MIN_RADIAL_MM = 130.
ZONE2_FLOOR = Slot(2,1)
ZONE2_DEPTH_TOL = 1.
ZONE2_WALL_MIN = 1.
TRANSPORT_VIEW_AXES=('center_x_px','bottom_y_px','tilt_deg')
DRIVE_STATUS_ENDPOINT='/api/drive/status'
DRIVE_STATUS_TIMEOUT_S=2.+FEEDBACK_GRACE_S
FINAL_PICK_SHOULDER_RECOIL_TICKS=2
UPPER_DESCENT_SHOULDER_TOLERANCE_TICKS=10
UPPER_DESCENT_ELBOW_MIN_GAIN_TICKS=2
DESCENT_REBALANCE_WAIT_S=1.25+FEEDBACK_GRACE_S
PLACEMENT_REBALANCE_ELBOW_MIN_GAIN_TICKS=2
PLACEMENT_REBALANCE_SHOULDER_TOLERANCE_TICKS=50
DESCENT_NO_PROGRESS_LIMIT_S=3.4+FEEDBACK_GRACE_S
WAREHOUSE_MIDFACE_DESCENT_RETRIES=1
WAREHOUSE_RETRY_POSE_TOLERANCE=3
# Observed load with open jaws during a descent retry, not a motor command.
WAREHOUSE_CARRY_PAN_MAX=985
WAREHOUSE_READY_TILT_MIN=500
STARTUP_WAYPOINT_DEPTH_LIMIT_MM=10.
EXTENDED_EMPTY_PAN_MIN=900
EXTENDED_EMPTY_PAN_MAX=975
WAREHOUSE_DIRECT_RISE_MIN_MM=30.
WAREHOUSE_DIRECT_RISE_MAX_MM=90.  # Exclusive. Upper carry can take over from 80 mm.
WAREHOUSE_SHOULDER_CARRY_MIN_MM=30.
WAREHOUSE_PICK_TRACKING_FRAMES=2
WAREHOUSE_PICK_FINE_PX=vis.WAREHOUSE_PICK_TOLERANCE_PX
WAREHOUSE_PICK_MIN_STEP_PX=1.8
LOADING_SYMBOL_MAX_STEP_PX=70.
LOADING_NEIGHBOR_STEP_PX=18.
LOADING_WALL_TARGET_TOLERANCE_PX=23.
TRANSPORT_VIEW_AXIS_LABELS=dict(center_x_px='가로 위치',bottom_y_px='밑변 높이',tilt_deg='기울기')
TRANSPORT_POSE_AXIS_LABELS=dict(pan='회전축',shoulder='어깨',elbow='팔꿈치',jaw='집게',camera_tilt='카메라 기울기')
CARGO_REJECTION_LABELS=dict(
    cargo_pose_drift='관절 위치 변화가 허용 눈금을 넘었습니다.',
    cargo_box_missing='운반 영상에서 큐브 영역이 검출되지 않았습니다.',
    cargo_width_outside_window='영상에서 검출한 큐브 폭이 검색 범위를 벗어났습니다.',
    cargo_edge_coverage_low='큐브 밑변에 해당하는 유효 영상 구간이 부족합니다.',
    cargo_edge_samples_low='밑변을 이루는 유효 점이 부족합니다.',
    cargo_edge_span_short='밑변을 확인한 구간이 너무 짧습니다.',
    cargo_edge_fit_angle_outside_window='밑변으로 추정한 선의 각도가 검출 범위를 벗어났습니다.',
    cargo_edge_fit_bottom_disagrees='검출한 밑변과 큐브 영역의 아랫부분이 일치하지 않습니다.',
    cargo_edge_not_verified='영상에서 큐브 밑변을 검출하지 못했습니다.',
    cargo_tilt_over_limit='영상에서 읽은 큐브 기울기가 허용 각도를 넘었습니다.',
    cargo_reference_center_shift='기준 영상보다 큐브 가로 위치가 많이 바뀌었습니다.',
    cargo_reference_bottom_shift='기준 영상보다 큐브 밑변 위치가 많이 바뀌었습니다.',
    cargo_reference_tilt_shift='기준 영상보다 큐브 기울기가 많이 바뀌었습니다.',
    cargo_lift_candidate_count='짧은 상승 뒤 기존 큐브와 일치하는 후보를 하나로 확인하지 못했습니다.')


def transfer_drive_status():
    with urlopen('http://127.0.0.1:8080'+DRIVE_STATUS_ENDPOINT,timeout=DRIVE_STATUS_TIMEOUT_S) as response:
        return json.load(response)


def warehouse_probe_width_accepted(goal,tick,load,*,opened=None,near_min=None):
    minimum,maximum=vis.WAREHOUSE_PROBE_NARROWING_TICKS
    return (goal-6<=tick<=goal+6 and (near_min is None or tick>=near_min)
            and (opened is None or minimum<=opened-tick<=maximum))


def record_measurement_rejection(rejections,reason,**readings):
    record=rejections.setdefault(reason,dict(count=0))
    record.update(count=record['count']+1,last=readings)
    return None


def transport_pose_matches(anchor,pose,rejections,limit_ticks=2,*,shoulder_limit_ticks=None,elbow_limit_ticks=None):
    axes=('pan','shoulder','elbow','jaw','camera_tilt')
    limits=dict.fromkeys(axes,limit_ticks)
    if shoulder_limit_ticks is not None:
        limits['shoulder']=shoulder_limit_ticks
    if elbow_limit_ticks is not None:
        limits['elbow']=elbow_limit_ticks
    exceeded={axis:dict(reference=want,actual=got,delta=got-want,limit_ticks=limits[axis])
              for axis,want,got in zip(axes,anchor,pose)
              if abs(got-want)>limits[axis]}
    if exceeded:
        record_measurement_rejection(rejections,'cargo_pose_drift',exceeded_axes=exceeded,default_limit_ticks=limit_ticks,
                                     axis_limit_ticks={axis:limits[axis] for axis in exceeded})
    return not exceeded


def measured_transport_edge(frame,rejections,*,box=None,reference=None):
    vision={}
    edge=vis.transport_cube_edge(frame,box,diagnostics=vision)
    if edge is None:
        return record_measurement_rejection(rejections,vision.pop('reason','cargo_edge_not_verified'),**vision)
    accepted=True
    if reference is not None:
        for name,key,limit,unit in (('center','cx',16.,'px'),('bottom','bottom',14.,'px')):
            delta=abs(edge[key]-reference[key])
            if delta>limit:
                record_measurement_rejection(rejections,'cargo_reference_'+name+'_shift',
                                             reference=reference[key],actual=edge[key],delta=delta,limit=limit,unit=unit)
                accepted=False
    return edge if accepted else None


def elbow_reach_limits(radial,x,nx,clearance,*,stationary_trim=False):
    # Taking up elbow slack can briefly retract the fingertip by one tick.
    # Preserve the tight start boundary for an approach near a corner.
    recoil=1.2 if clearance>=1.25 else .4
    lower=x-recoil
    if stationary_trim and clearance>=1.25:
        # Let the open jaws take up recoil during measured side alignment;
        # still honor the original outer warehouse corridor.
        lower=min(lower,140.)
    return max(radial[0],lower),min(radial[1],nx+1.25)


def level_open_reach_limits(radial,x,nx,*,lower_cap_mm=None):
    """Relax an overly tight local tracking band without extending the outer corridor."""
    lower=x-1.5
    if lower_cap_mm is not None:
        lower=min(lower,lower_cap_mm)
    return max(radial[0],lower),min(radial[1],nx+1.5)


def transport_goals(start,end,actual,led,trim=None):
    """Pace each joint from the other encoder's fraction of this lift segment."""
    travel=[abs(b-a) for a,b in zip(start,end)]
    direction=[1 if b>a else -1 for a,b in zip(start,end)]
    done=[(a-s)*sign for a,s,sign in zip(actual,start,direction)]
    fraction=[min(1.,max(0.,n/total)) if total else 1. for n,total in zip(done,travel)]
    for lead in (max(led),16,10,6,3):
        goal=[]
        for j in (0,1):
            step=min(lead,led[j])
            ahead=done[j]-fraction[1-j]*travel[j]
            if trim is not None:
                # Keep the measured take-up while settling. Dropping it as
                # soon as the encoder moves would recreate the under-travel.
                offset=trim[j] if done[j]<=travel[j]+1 else 0
                demand=end[j]+direction[j]*offset
            elif abs(end[j]-actual[j])<=3 or done[j]>=travel[j]:
                goal.append(end[j])
                continue
            else:
                # A small position lead near the endpoint takes up gear play.
                demand=end[j]+direction[j]*(4 if abs(end[j]-actual[j])>5 else 0)
            # Use the slow joint to set the pace. Once ahead, hold this
            # joint at its measured position until the other catches up.
            if min(travel)>=6 and ahead>2 and (demand-actual[j])*direction[j]>0:
                step=min(step,max(0,int(8-ahead)))
            goal.append(int(np.clip(demand,actual[j]-step,actual[j]+step)))
        yield tuple(goal)


def loaded_entry_redrive_goals(start,end,actual,lead):
    """Keep the shoulder lead if the elbow's full lead would dip too low."""
    for s,e in transport_goals(start,end,actual,lead):
        yield s,e
        direction=1 if e>actual[1] else -1
        for amount in range(min(2,abs(e-actual[1])-1),-1,-1):
            yield s,actual[1]+direction*amount


def upper_warehouse_launch_goals(start,end,actual,*,hold_elbow=False):
    """Give the shoulder a bounded lead when a paired start would dip below the lane."""
    s,e=actual
    if not (0<=start[0]-s<8 and s-end[0]>=12 and e>end[1]):
        return
    for lead in (18,15,12):
        for elbow in ((0,) if hold_elbow else (3,2,0)):
            yield max(end[0],s-lead,start[0]-23),max(end[1],e-elbow)


def transport_midrise_shoulder_lag(start,end,actual,command,remaining):
    """Detect an under-driven shoulder on the warehouse's 86–87 mm waypoint."""
    if command is None or not (end[0]<actual[0]<start[0] and end[1]<actual[1]<start[1]):
        return False
    shoulder_progress=(start[0]-actual[0])/(start[0]-end[0])
    elbow_ahead=start[1]-actual[1]-shoulder_progress*(start[1]-end[1])
    return (actual[0]-command[0]>=12 and 0<=actual[1]-command[1]<=5
            and actual[0]-end[0]>=18 and elbow_ahead>=2.5
            and abs(remaining[0])<=4. and 8.<=remaining[1]<=18.)


def check_firm_proof(held,gripped,proof_raise,pose,end,source,target,radial,vertical,retry):
    """Recheck the measured start, without asking for another full rise on resume."""
    sx,sz=source
    ex,ez=target
    phase='재시도' if retry else '최초'
    info=dict(retry=retry,pose=pose,target=end,start_height_mm=sz,target_height_mm=ez,
              remaining_height_mm=ez-sz,depth_change_mm=abs(ex-sx))
    def reject(key,message,**values):
        raise Stop('ARM_PATH',f'창고 확인 상승({phase}) {message}',
                   details=dict(stop_condition='firm_proof_'+key,**values,**info))
    if not proof_raise or not gripped or not held or held.get('source')!='warehouse':
        reject('source','창고에서 집은 큐브의 확인 상승 경로가 아닙니다.')
    if not held.get('close_confirmed'):
        reject('contact','집게 접촉이 확인되지 않았습니다.')
    if held.get('far_pick'):
        reject('far_pick','먼 큐브에 일반 확인 상승 경로를 사용할 수 없습니다.')
    low,high=FIRM_PROOF_START_MM
    for key,label,value,lower,upper,unit in (
            ('start_height','시작 높이',sz,low,high,'mm'),
            ('start_radius','시작 깊이',sx,133.,174.,'mm'),
            ('pan','회전축',pose[0],929,984,'눈금'),
            ('tilt','카메라 기울기',pose[4],611,646,'눈금'),
            ('rise','남은 상승량',ez-sz,0. if retry else FIRM_PROOF_RISE_MM[0],FIRM_PROOF_RISE_MM[1],'mm'),
            ('radial_min','경로 최소 깊이',radial[0],123.,190.,'mm'),
            ('radial_max','경로 최대 깊이',radial[1],123.,190.,'mm'),
            ('vertical_min','경로 최소 높이',vertical[0],low,FIRM_PROOF_CEILING_MM,'mm'),
            ('vertical_max','경로 최대 높이',vertical[1],low,FIRM_PROOF_CEILING_MM,'mm')):
        if not lower<=value<=upper:
            side='하한 미달' if value<lower else '상한 초과'
            reject(key,f'{label} {value:.3f}{unit}, 허용 {lower:g}~{upper:g}{unit} ({side})',
                   actual=value,limits=[lower,upper],violation=side)
    # The original target is unchanged on resume. Encoder drift changes the
    # remaining reach, not the planned lift. _arm_leg checks every path point.
    if not retry and abs(ex-sx)>2.:
        reject('depth_change',f'깊이 변화량 {abs(ex-sx):.3f}mm, 허용 0~2mm (상한 초과)',
               actual=abs(ex-sx),limits=[0.,2.],violation='상한 초과')
    if ez<=sz:
        reject('direction',f'목표 높이 {ez:.3f}mm가 현재 높이 {sz:.3f}mm보다 높아야 합니다.',
               actual=ez,lower_exclusive=sz)
    if end[0]>=pose[1]:
        reject('shoulder',f'어깨 목표 {end[0]}눈금이 현재 {pose[1]}눈금보다 작아야 합니다.',
               actual=end[0],upper_exclusive=pose[1])
    return info


def paired_lift_rates(start,end,caps):
    """Give both moving axes the same nominal arrival time, within their rate caps."""
    distance=tuple(abs(x-y) for x,y in zip(start,end))
    duration=max(d/c for d,c in zip(distance,caps))
    return tuple(min(c,max(1,round(d/duration))) if d else c for d,c in zip(distance,caps))


def lift_lead_ticks(start,end,actual):
    """Difference in progress expressed in ticks of the shorter axis."""
    ds,de=start[0]-end[0],start[1]-end[1]
    return ((start[0]-actual[0])*de-(start[1]-actual[1])*ds)/max(ds,de)


def carry_feedback_rates(nominal, current, skew):
    """Ease the leading axis before the independent-axis brake is needed."""
    # One tick of noise should not flip the speed registers back and forth.
    # The sign is positive when the shoulder is ahead. Never boost the
    # lagging joint past its original synchronized rate.
    output=[]
    for cap,old,lead in zip(nominal,current,(skew,-skew)):
        fraction=min(.38,max(0.,lead-1.5)*.085)
        target=max(1,round(cap*(1.-fraction)))
        change=max(1,round(cap*.12))
        if abs(target-old)<=2 and target!=cap:
            target=old
        output.append(min(cap,max(old-change,min(old+change,target))))
    return tuple(output)


def steady_carry_goals(commands,start,end,actual,last):
    """Keep a live catch-up goal across small encoder rebounds."""
    skew=lift_lead_ticks(start,end,actual)
    if last is not None and abs(skew)>=6:
        leader=0 if skew>0 else 1
        lag=1-leader
        # While the leader is held, do not keep retargeting it to each
        # noisy reading or pull the lagging motor backwards by 1-2 ticks.
        if abs(last[leader]-actual[leader])<=2 and 3<=actual[lag]-last[lag]<=18:
            return
        # Offer a checked catch-up demand now, before waiting for a stall.
        # All proposals still pass the common bound and swept-corner checks.
        yield from lagging_axis_goals(start,end,actual,last,1)
    for goal in commands:
        if last is not None and abs(skew)<6 and goal!=end and max(abs(u-v) for u,v in zip(goal,last))<=2:
            continue
        yield goal


def lift_restart_goals(start,end,actual,last,stage):
    """Increase position lead, not motor limits. The caller checks each swept path."""
    s,e=actual
    skew=lift_lead_ticks(start,end,actual)
    if skew>=6 or last==end:
        return  # The elbow must catch up, or the final goal is already active.
    ds,de=start[0]-end[0],start[1]-end[1]
    # Low down, elbow-first motion can dip below the floor corridor. Shorten
    # only that part of the pair until the independent-axis sweep fits.
    for step in range(min((14,20)[stage],s-end[0]),max(2,s-last[0]+2),-1):
        paired=max(0,round((start[0]-s+step)*de/ds)-(start[1]-e))
        for advance in range(min(paired,e-end[1],14),-1,-1):
            goal=(s-step,e-advance)
            if abs(lift_lead_ticks(start,end,goal))<=12:
                yield goal


def lagging_axis_goals(start,end,actual,last,attempt):
    """Restart only the lagging servo. Never increase torque or cross the endpoint."""
    skew=lift_lead_ticks(start,end,actual)
    if abs(skew)<6:
        return
    behind=0 if skew<0 else 1
    span=min(14 if attempt==1 else 18,actual[behind]-end[behind])
    # Never weaken a longer buffered command when restarting the elbow.
    pending=min(18,actual[behind]-last[behind])
    for ticks in range(max(span,pending),8,-1):
        goal=list(actual)
        goal[behind]-=ticks
        if abs(lift_lead_ticks(start,end,goal))<=max(12,abs(skew)):
            yield tuple(goal)


def paired_lift_goals(start,end,actual,last,at_command,stalled,echo_due,shoulder_room,
                      recovering=False):
    """One rising trajectory. Every candidate still passes the independent-axis sweep."""
    ds,de=start[0]-end[0],start[1]-end[1]
    skew=lift_lead_ticks(start,end,actual)
    lead=0 if skew>0 else 1
    behind=1-lead
    catching=False
    if last is not None:
        near_origin=max(abs(x-y) for x,y in zip(actual,at_command))<=2
        # Recheck the previous demand through the normal sweep and motor limits.
        # A one-tick bounce must not cancel a restart. Still brake a runaway leader.
        if (recovering or echo_due) and near_origin and not stalled and (
                abs(skew)<6 or abs(last[lead]-actual[lead])<=2):
            yield last
        # Enter catch-up at 6 ticks and leave at 3. Do not alternate between
        # holding and advancing the leader on adjacent feedback samples.
        catching=(abs(skew)>3 and abs(actual[lead]-last[lead])<=2
                  and actual[behind]-last[behind]>2)
    if last is not None and (abs(skew)>=6 or catching):
        # Hold only the leading axis. Advance the lagging one to the same phase.
        goal=list(actual)
        gap=round(abs(skew)*max(ds,de)/(ds,de)[lead])
        pending=actual[behind]-last[behind]
        if 0<pending<=18 and last!=end:
            gap=max(gap,pending)
        for step in range(min(gap,actual[behind]-end[behind]),0,-1):
            goal[behind]=actual[behind]-step
            yield tuple(goal)
        return
    if last is not None and not stalled:
        if last==end:
            return
        # Ignore encoder jitter. Overlap the next safe command before either
        # motor has to brake, without rewriting an already valid final goal.
        remaining=max(a-b for a,b in zip(actual,last))
        span=max(a-b for a,b in zip(at_command,last))
        if remaining>max(2,span*.55) and min(a-b for a,b in zip(actual,last))>2:
            return
    # Do not reverse an axis which has already passed its endpoint.
    yield tuple(min(a,g) for a,g in zip(actual,end))
    # A long move can leave the floor/wall corridor if either motor stalls.
    # Extend the buffered part of the same line only as feedback permits.
    if shoulder_room and (last is None or stalled):
        for step in (18,16,14,12):
            yield tuple(min(a,max(g,a-d)) for a,g,d in zip(actual,end,(step,6)))
    total=max(ds,de)
    progress=max((start[0]-actual[0])/ds,(start[1]-actual[1])/de)
    first=max(0,round(progress*total))
    for k in range(min(total-1,first+56),first,-1):
        goal=(start[0]-round(k*ds/total),start[1]-round(k*de/total))
        if any(g>a or (last is not None and g>prev) for g,a,prev in zip(goal,actual,last or start)):
            continue
        if last is not None and goal!=end and max(p-g for p,g in zip(last,goal))<3:
            continue
        yield goal
    if stalled and last is not None:
        yield last


def close_contact_lift_goals(start,end,actual,shoulder_reserve=False):
    """Limit elbow lead while the cube is breaking contact with the floor."""
    s,e=actual
    ds,de=start[0]-end[0],start[1]-end[1]
    if ds<=0 or de<=0:
        return
    shoulder_fraction=max(0.,min(1.,(start[0]-s)/ds))
    elbow_ahead=start[1]-e-shoulder_fraction*de
    elbow_lead=min(8,max(0,int(6-elbow_ahead)))
    if shoulder_reserve:
        elbow_lead=max(5,elbow_lead)
    shoulder_steps=(22,20,18,16,14,13,10,7,4,2,0) if shoulder_reserve else (18,13,10,7,4,2,0)
    shoulder_limit=end[0]-(6 if shoulder_reserve else 0)
    for shoulder_step in shoulder_steps:
        for elbow_step in (elbow_lead,min(elbow_lead,4),min(elbow_lead,2),0):
            goal=(min(s,max(shoulder_limit,s-shoulder_step)),min(e,max(end[1],e-elbow_step)))
            if goal!=actual:
                yield goal


def empty_upper_waypoint_reached(ticks_error,tip_delta):
    """Accept the measured approach pose only for the next checked descent."""
    return ticks_error<=WAREHOUSE_UPPER_TICK_LIMIT and np.all(np.abs(tip_delta)<=WAREHOUSE_UPPER_LIMITS_MM)


def open_retreat_pair_goals(actual,end,lead):
    """Try shorter paired retreat commands before holding either joint still."""
    shoulders=range(max(end[0],actual[0]-lead[0]),actual[0]-1)
    elbows=range(max(end[1],actual[1]-lead[1]),actual[1]-1)
    return sorted(((s,e) for s in shoulders for e in elbows),
                  key=lambda goal:((goal[0]-end[0])**2+(goal[1]-end[1])**2,goal[1],goal[0]))


def close_contact_corners_clear(actual,goal,ordinary,shoulder_corner=None):
    s,e=goal
    shoulder=(s,actual[1])
    return (ordinary((actual[0],e)) and ordinary(goal) and
            (ordinary(shoulder) or shoulder_corner is not None and shoulder_corner(shoulder)))


def keep_close_contact_goal(previous,requested,at_command,actual):
    """Do not restart a short lift setpoint for one tick of encoder noise."""
    return (previous is not None and at_command is not None
            and max(abs(a-b) for a,b in zip(previous,requested))<=1
            and max(abs(a-b) for a,b in zip(at_command,actual))<=1)


def open_shoulder_center_goal(model,joints,observation):
    """Select one upward step only when forward motion also improves centering."""
    from warehouse_midface import centered
    o=observation
    if not (o.get('floor_relative') and 'jaw_ends_mm' in o and
            0.<=min(o['depth_mm'])<=max(o['depth_mm'])<=4.8 and
            2.5<=min(o['height_mm'])<=max(o['height_mm'])<=5.4 and
            o['open_clearance_mm']>=1.8 and abs(o['lateral_mm'])<=1.55 and abs(o['yaw_deg'])<=8.):
        return None
    x,z=tip(model,joints)
    yaw=math.radians(o['yaw_deg'])
    for step in (5,6,7,4):
        goal=(joints[0]-step,joints[1])
        xx,zz=tip(model,goal)
        dx,dz=xx-x,zz-z
        if not (.7<=dx<=3.25 and 2.<=dz<=4.4):
            continue
        lateral=o['lateral_mm']-dx*math.sin(yaw)
        adjusted=dict(o,depth_mm=np.asarray(o['depth_mm'])-dx/math.cos(yaw),
                      height_mm=np.asarray(o['height_mm'])-dz,lateral_mm=lateral,
                      open_clearance_mm=o['open_clearance_mm']+abs(o['lateral_mm'])-abs(lateral))
        if adjusted['open_clearance_mm']>=1.4 and centered(adjusted,True):
            return goal
    return None


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


MIN_LOADING_PAN_TICK = 60


def pan_goal(tick):
    """Bound requested yaw only. Never alter measured positions or emergency holds."""
    return max(MIN_LOADING_PAN_TICK, tick)


def settings(path):
    p=load_json(path)
    if p['schema']!=1 or p['station']!='fixed-55mm-road-1cm-loading-floor':
        raise ValueError('This program requires the surveyed loading station')
    cfg=load_json(CONFIG)
    refs={}
    for zone in (1,2):
        v=p['zones'][str(zone)]
        refs[zone]=cv2.imread(str(path.parent/'fixtures'/v['template']))
        if refs[zone] is None or refs[zone].shape!=(360,640,3):
            raise ValueError('The surveyed placement reference is missing')
        vis.Pad(cfg['camera'],v['pad'])
    zone2_floor_depth(p['zones']['2'])
    if p['wall_mm']!=55 or p['high']!=[598,344]:
        raise ValueError('The previously exercised travel posture has changed')
    if p['warehouse_near_tilts']!=[639,643] or p['warehouse_near_min_radial_mm']!=130:
        raise ValueError('Near-pick calibration is outside its station envelope')
    return p,cfg,refs


def tip(model,q):
    x,_,z=model.check_pose([angle(v) for v in q])
    return float(x),float(z)


def solve(model,x,z,prev):
    branches=model.inverse([x,0.,z])
    return tuple(map(ticks,min(branches,key=lambda q:np.linalg.norm(np.asarray(q)-[angle(v) for v in prev]))))


def arm_tick_path(start,end):
    """The same integer waypoints used by the arm driver and the goal planner."""
    d=max(abs(a-b) for a,b in zip(start,end))
    return [tuple(int(round(a+(b-a)*k/max(1,d))) for a,b in zip(start,end)) for k in range(d+1)]


OPEN_ARM_SEARCH_TICKS=4


def closest_open_arm_goal(model,start,rounded,point,radial,vertical,bounds,*,fixed_shoulder=False,refine=False,
                          fits=None,exclude=(),improve=False,endpoint_ok=None):
    """Find the closest legal nearby encoder goal without changing the corridor."""
    cache={}
    def checked(pose):
        if pose not in cache:
            try:
                x,z=tip(model,pose)
                cache[pose]=(x,z) if (radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1]
                    and (fits is None or fits(pose))
                    and all(bounds.get(j,(0,1023))[0]<=v<=bounds.get(j,(0,1023))[1]
                            for j,v in zip((2,3),pose))) else None
            except ValueError:
                cache[pose]=None
        return cache[pose]
    if checked(start) is None:
        return None
    if not refine and not improve and rounded not in exclude and all(checked(p) is not None for p in arm_tick_path(start,rounded)):
        return rounded
    x,z=checked(start)
    initial_error=math.hypot(x-point[0],z-point[1])
    offsets=range(-OPEN_ARM_SEARCH_TICKS,OPEN_ARM_SEARCH_TICKS+1)
    shoulder_offsets=(0,) if fixed_shoulder else offsets
    candidates=[]
    for ds in shoulder_offsets:
        for de in offsets:
            goal=(rounded[0]+ds,rounded[1]+de)
            actual=checked(goal)
            if (goal==start or goal in exclude or actual is None
                    or (endpoint_ok is not None and not endpoint_ok(*actual))):
                continue
            error=math.hypot(actual[0]-point[0],actual[1]-point[1])
            if improve and (error>=initial_error or (point[1]<z and actual[1]>=z)):
                continue
            candidates.append((error,abs(ds)+abs(de),goal))
    for _,_,goal in sorted(candidates):
        if all(checked(p) is not None for p in arm_tick_path(start,goal)):
            return goal
    return None


# The middle third of a 30 mm face is the preferred contact area.
# This is a quality target only. The existing close checks own acceptance.
MIDFACE_PREFERENCE_MM = 5.


def contact_quality(sample):
    if not sample:
        return None
    d,h=np.asarray(sample.get('depth_mm',[])),np.asarray(sample.get('height_mm',[]))
    if d.shape!=(2,) or h.shape!=(2,) or not np.isfinite([d,h]).all():
        return None
    errors=np.hypot(d,h)
    return dict(face_error_mm=errors.tolist(),depth_mm=d.tolist(),height_mm=h.tolist(),
                off_center=bool(max(errors)>MIDFACE_PREFERENCE_MM or abs(sample['lateral_mm'])>1.5),
                lateral_mm=float(sample['lateral_mm']))


LOWER_PAD_AIM_MM = 10.
PAD_FORWARD_REACH_MM = 10.
PAD_EXTRA_DROP_MM = 5.


def pad_face_heights(height):
    # Extend the old 6 mm preference only along the downward axis. Keep
    # both pad depths, their height difference and the raw edge guards.
    shift=min(LOWER_PAD_AIM_MM-6.,max(0.,min(height)-6.))
    return [h-shift for h in height]


def yellow_cover_close_ready(sample,lateral_limit,*,calibrated=False):
    """Always bound the raw contacts. Check centering in the active frame."""
    from warehouse_midface import extended_grip_probe_candidate
    if (not sample or sample.get('jaw_contour',{}).get('method')!='yellow_cover'
            or sample.get('ruler_height_control') or sample.get('jaw_linkage',{}).get('predicted_sides')
            or len(sample.get('tip_px',()))!=2):
        return False
    depth,height=sample.get('raw_contact_mm',(sample['depth_mm'],sample['height_mm']))
    centered=sample if calibrated else dict(sample,depth_mm=depth,height_mm=pad_face_heights(height))
    return (raw_pads_on_faces(depth,height)
            and abs(sample['lateral_mm'])<=lateral_limit
            and extended_grip_probe_candidate(centered))


def lower_pad_path(model,start,sample,radial,vertical,bounds,lateral_limit,remaining_reach,*,wide=False,recover=False,center=False,level_drop=False):
    """Plan an elbow lead and a shoulder descent from the *measured* open pads.

    In the cube frame positive height points down. Use the unshifted pad
    observations here, never the requested forward/down calibration twice.
    """
    x,z=tip(model,start)
    depth,height=sample.get('raw_contact_mm',(sample['depth_mm'],sample['height_mm']))
    yaw=math.radians(sample['yaw_deg'])
    target_down=min(LOWER_PAD_AIM_MM-min(height),z-vertical[0]-.6,LOWER_PAD_AIM_MM)
    target_forward=max(0.,min(PAD_FORWARD_REACH_MM if center else 5.,remaining_reach,radial[1]-x-.7))
    cache={}
    def clear(pair):
        if pair in cache:
            return cache[pair]
        if any(not bounds[j][0]<=v<=bounds[j][1] for j,v in zip((2,3),pair)):
            return False
        try:
            px,pz=tip(model,pair)
        except ValueError:
            return False
        dx=px-x
        drift=dx*math.sin(yaw)
        projected=[(d-dx/math.cos(yaw),h+z-pz) for d,h in zip(depth,height)]
        pd,ph=zip(*projected)
        checked_h=ph if wide else pad_face_heights(ph)
        face_ok=all(math.hypot(d,h)<=(STALL_FACE_LIMIT_MM if wide else 10.) for d,h in zip(pd,checked_h))
        if center and not face_ok:
            # The floor-anchored center and the unshifted sleeve edge are
            # different references. Keep both raw edges on the cube below.
            face_ok=all(math.hypot(d-dx/math.cos(yaw),h+z-pz)<=10.
                        for d,h in zip(sample['depth_mm'],sample['height_mm']))
        # A wide, two-frame stall handoff uses the same face envelope
        # as stalled_contact_report, including for the final remeasurement.
        on_faces=(wide and level_drop and max(map(abs,ph))<=RAW_PAD_HEIGHT_LIMIT_MM
                  or raw_pads_on_faces(pd,ph))
        ok=(radial[0]<=px<=radial[1] and vertical[0]<=pz<=vertical[1]
            and sample['open_clearance_mm']-abs(drift)>=OPEN_SIDE_CLEARANCE_MM
            and abs(sample['lateral_mm']-drift)<=lateral_limit
            and face_ok
            and on_faces)
        cache[pair]=ok
        return ok
    if level_drop:
        # Preserve the measured reach across all legs. Lowering the shoulder
        # alone retracts the pads, so extend the elbow in the same command.
        drop=min(PAD_EXTRA_DROP_MM,target_down)
        def candidates(actual):
            s,e=actual
            _,az=tip(model,actual)
            for ds in range(3,9):
                for de in range(3,9):
                    end=(s+ds,e+de)
                    if not clear(end):
                        continue
                    px,pz=tip(model,end)
                    if (abs(px-x)>1.2 or pz>az-.6 or z-pz>drop+.2
                            or abs(drop-(z-pz))>=abs(drop-(z-az))):
                        continue
                    # Neither motor may cut through the floor or a cube edge
                    # even if it finishes before the other motor starts.
                    if not all(clear((u,v)) for u in range(s,end[0]+1) for v in range(e,end[1]+1)):
                        continue
                    yield end,px,pz
        def paired(actual,legs=3):
            if not clear(actual):
                return None
            # A greedy first step can leave less than the minimum motor
            # increment. Look ahead, then replan from the encoder feedback.
            frontier={actual:None}
            visited=set()
            choices=[]
            for n in range(legs):
                following={}
                for state,first in frontier.items():
                    for end,px,pz in candidates(state):
                        if end in visited:
                            continue
                        visited.add(end)
                        following[end]=first or end
                        if abs(px-x)<=.6:
                            choices.append((math.hypot(drop-(z-pz),2.*(px-x)),n,first or end))
                frontier=following
            return min(choices)[2] if choices else None
        return paired,clear
    if center:
        # Plan the three legs together, but command only the next axis.
        # After each leg the measured ticks replace the predicted endpoint.
        def elbow_clear(s,e,end):
            return all(clear((u,v)) for u in (s-1,s,s+1) for v in range(e-2,end+3))
        def finish(s,e,lower):
            choices=[]
            for ds in (range(3,13) if lower else (0,)):
                # Brake one tick early and reserve four ticks of run-on.
                if ds and not all(clear((u,v)) for u in range(s,s+ds+4) for v in range(e-2,e+2)):
                    break
                for de in (0,*range(3,13)):
                    if de and not elbow_clear(s+ds,e,e+de):
                        break
                    end=(s+ds,e+de)
                    px,pz=tip(model,end)
                    gain,down=px-x,z-pz
                    if not (.8<=gain<=target_forward+.3 and 0.<=down<=target_down+.4):
                        continue
                    cost=math.hypot(2.*(target_forward-gain),min(2.,target_down)-down)
                    choices.append((cost,end))
            return min(choices) if choices else None
        def next_leg(actual,leg):
            s,e=actual
            if not clear(actual) or target_down<0.:
                return None
            if leg==0:
                choices=[]
                for ee in range(e+3,e+13):
                    if not elbow_clear(s,e,ee) or tip(model,(s,ee))[0]-x>target_forward+.3:
                        break
                    result=finish(s,ee,True)
                    if result:
                        choices.append((result[0],-ee))
                return (s,-min(choices)[1]) if choices else None
            if e-start[1]<3 or (leg==2 and s-start[0]<2):
                return None
            result=finish(s,e,leg==1)
            if not result:
                return None
            end=result[1]
            return (end[0],e) if leg==1 else (end if end!=actual else None)
        return next_leg,clear
    def distance(pair):
        px,pz=tip(model,pair)
        return math.hypot(max(0.,target_down)-(z-pz),target_forward-(px-x))
    def choose(actual,allow_lead,split=False):
        s,e=actual
        choices=[]
        if not clear(actual) or (target_down<.65 and target_forward<.8):
            return None
        stalled_lead=not allow_lead and actual==start
        if recover and (wide or stalled_lead or target_forward<.8):
            return None  # Never repeat a shoulder-only retreat.
        if (wide or stalled_lead) and max(depth)<-2. and target_down>=.65:
            # Already past the side centre with open sleeves. A shoulder
            # descent brings both pads closer to the centre in depth too.
            # Brake one tick early, leaving four coast ticks after braking.
            for ds in range(3,9):
                goal=(s+ds,e)
                if not all(clear((u,v)) for u in range(s,s+ds+4) for v in range(e-2,e+3)):
                    break
                px,pz=tip(model,goal)
                if (0.<=x-px<=min(2.5,-max(depth)*math.cos(yaw)) and .65<=z-pz<=target_down+.4):
                    choices.append((abs(target_down-(z-pz)),goal))
            return min(choices)[1] if choices else None
        # Check both paths with elbow recoil and shoulder run-on before
        # asking the elbow to make room. Repeat after its actual response.
        # A short reach can need more elbow travel than the downward trim.
        # Use the full checked single-axis leg only with fresh pad feedback.
        leads=list(range(3,13)) if recover else [0]+list(range(3,11))
        for de in (leads if allow_lead else [0]):
            ee=e+de
            if de and not all(clear((ss,v)) for ss in (s-1,s,s+1) for v in range(e-2,ee+3)):
                continue
            for ds in range(3,12):
                goal=(s+ds,ee)
                # Recovery brakes one tick before the shoulder goal. Keep
                # the same four ticks of run-on from that braking point.
                brake_at=s+ds-int(recover)
                if not all(clear((u,v)) for u in range(s,brake_at+5) for v in range(ee-2,ee+2)):
                    break
                px,pz=tip(model,goal)
                gain,down=px-x,z-pz
                # Never buy a lower pose by pulling back from a short reach.
                # If already low, extend at level instead of descending again.
                min_down=0. if recover or target_down<.65 else .65
                if not ((.8 if recover else 0.)<=gain<=max(.6,target_forward+.6) and
                        min_down<=down<=max(0.,target_down)+.4):
                    continue
                cost=distance(goal)
                if recover:
                    # Prioritize restoring depth. The shoulder follows only
                    # far enough to keep or lower the measured contact height.
                    cost=math.hypot(2.*(target_forward-gain),max(0.,target_down)-down)
                choices.append((cost,de,goal))
        if not choices:
            return None
        cost,_,best=min(choices)
        # The full elbow arc may leave the side face before the shoulder
        # follows. A partial descent can make room for a second short arc.
        if split and not allow_lead:
            for mid_s in range(s+3,best[0]):
                mid=(mid_s,e)
                if z-tip(model,mid)[1]<.3:
                    continue
                follow=choose(mid,True)
                if follow and follow[1]>e and distance(follow)+.3<cost:
                    return mid
        return best
    return choose,clear


def check_reopened_probe_error(opened):
    depth,height=opened['depth_mm'],opened['height_mm']
    maximum=float(np.max(np.abs([depth,height])))
    if not maximum<=REOPENED_PROBE_ERROR_LIMIT_MM:
        raise Stop('JAW_3D_PROBE','집게를 다시 연 뒤 접촉점 깊이 또는 높이 오차가 허용 범위를 벗어났습니다.',
                   details=dict(depth_mm=depth,height_mm=height,max_error_mm=maximum,
                                upper_limit_mm=REOPENED_PROBE_ERROR_LIMIT_MM))


def raw_pads_on_faces(depth,height):
    """Check both raw pad coordinates before applying the grip offset."""
    return (np.all(np.abs(depth)<=RAW_PAD_DEPTH_LIMIT_MM)
            and np.all(np.abs(height)<=RAW_PAD_HEIGHT_LIMIT_MM))


def within_offset_grip_limits(sample):
    """Use the same corrected contact limits before and after narrowing."""
    return (abs(np.mean(sample['depth_mm']))<=GRIP_POSITION_LIMIT_MM
            and max(map(abs,sample['height_mm']))<=PROBE_HEIGHT_LIMIT_MM)


def midface_preference_goal(model,start,o,radial,vertical,bounds,failed,lateral_limit):
    """Minimize the worse pad error, accepting only improvements for both pads."""
    quality=contact_quality(o)
    if (not quality or max(quality['face_error_mm'])<=MIDFACE_PREFERENCE_MM
            or not o.get('floor_relative') or len(o.get('tip_px',()))!=2
            or o.get('jaw_linkage',{}).get('predicted_sides') or o.get('ruler_height_control')
            or not abs(o['yaw_deg'])<=10.5 or not abs(o['tilt_deg'])<=7.5
            or not abs(o['lateral_mm'])<=lateral_limit or not o['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM):
        return None
    x,z=tip(model,start)
    yaw=math.radians(o['yaw_deg'])
    c,s=math.cos(yaw),math.sin(yaw)
    d,h=np.asarray(o['depth_mm']),np.asarray(o['height_mm'])
    raw_d,raw_h=np.asarray(o.get('raw_contact_mm',(d,h)))
    before=np.hypot(d,h)
    # Only move along the open approach. Do not drag a pad across a side.
    candidates=[]
    for ds in range(-8,11):
        for de in range(-10,15):
            goal=(start[0]+ds,start[1]+de)
            if goal in failed or goal==start:
                continue
            if not all(bounds.get(j,(0,1023))[0]<=v<=bounds.get(j,(0,1023))[1]
                       for j,v in zip((2,3),goal)):
                continue
            try:
                px,pz=tip(model,goal)
            except ValueError:
                continue
            dx,down=px-x,z-pz
            if not (abs(dx)<=2.8 and abs(down)<=2.4 and max(abs(dx),abs(down))>=.8):
                continue
            after=np.hypot(d-dx/c,h+down)
            if np.any(after>before+.001) or max(after)>max(before)-.65:
                continue
            candidates.append((max(after),sum(after),abs(ds)+abs(de),goal))
    def safe(pose):
        px,pz=tip(model,pose)
        dx,down=px-x,z-pz
        return (radial[0]<=px<=radial[1] and vertical[0]+.6<=pz<=vertical[1]
                and o['open_clearance_mm']-abs(dx*s)>=OPEN_SIDE_CLEARANCE_MM
                and abs(o['lateral_mm']-dx*s)<=lateral_limit
                and raw_pads_on_faces(raw_d-dx/c,raw_h+down)
                and max(np.hypot(d-dx/c,h+down))<=10.)
    for _,_,_,goal in sorted(candidates):
        if all(safe(pair) for pair in arm_tick_path(start,goal)):
            return goal
    return None


def paired_open_reach_goal(model,start,observation,radial,vertical,bounds,failed,*,remaining_mm=None):
    """Choose a short, measured forward/down step after an open grip stall."""
    from warehouse_midface import floor_visual_feedback_step
    o=observation
    if (not o.get('floor_relative') or len(o.get('tip_px',()))!=2 or
            not np.all(np.isfinite([*o['depth_mm'],*o['height_mm'],o['yaw_deg'],o['tilt_deg'],
                                     o['open_clearance_mm'],o['lateral_mm']])) or
            abs(o['yaw_deg'])>vis.WAREHOUSE_CUBE_YAW_MAX_DEG or abs(o['tilt_deg'])>7.5 or o['open_clearance_mm']<.65 or
            (remaining_mm is None and (max(o['height_mm'])>=0. or min(o['depth_mm'])<0.))):
        return None
    x,z=tip(model,start)
    dx,dz=floor_visual_feedback_step(o,0.,min(4.,radial[1]-x),remaining_mm=remaining_mm)
    down=min(-dz,3.,z-vertical[0]-.6)
    if dx<.65 or down<.65:
        return None
    point=(x+dx,z-down)
    try:
        target=solve(model,*point,start)
    except ValueError:
        return None
    # Both ticks increase on this arm. Verify the actual tip displacement
    # after rounding and the clearance lost along a rotated cube face.
    candidates=[]
    for s in range(max(start[0]+1,target[0]-4),min(start[0]+10,target[0]+4)+1):
        for e in range(max(start[1]+1,target[1]-4),min(start[1]+14,target[1]+4)+1):
            goal=(s,e)
            if goal in failed:
                continue
            try:
                px,pz=tip(model,goal)
            except ValueError:
                continue
            gain,drop=px-x,z-pz
            if not (.5<=gain<=dx+.25 and .5<=drop<=down+.25):
                continue
            if gain<=OPEN_TRIM_LIMITS_MM[0] and drop<=OPEN_TRIM_LIMITS_MM[1]:
                continue
            clearance=o['open_clearance_mm']-abs(gain*math.sin(math.radians(o['yaw_deg'])))
            if clearance<.5 or pz<vertical[0]+.6:
                continue
            candidates.append((math.hypot(dx-gain,down-drop),goal))
    for _,goal in sorted(candidates):
        if closest_open_arm_goal(model,start,goal,point,radial,vertical,bounds)==goal:
            return goal
    return None


def open_retreat_shoulder_goal(model,start,point,radial,vertical,bounds,*,depth_slack=.35):
    """Take a small retreat/lower step without waiting for a second joint."""
    x,z=tip(model,start)
    nx,nz=point
    if nx>=x-.65 or nz>=z-.65:
        return None
    candidates=[]
    for step in range(3,9):
        goal=(start[0]+step,start[1])
        try:
            ax,az=tip(model,goal)
        except ValueError:
            continue
        if not (max(radial[0],nx-depth_slack)<=ax<=x-.65 and max(vertical[0],nz-.35)<=az<=z-.65):
            continue
        if closest_open_arm_goal(model,start,goal,(ax,az),radial,vertical,bounds)==goal:
            candidates.append((math.hypot(ax-nx,az-nz),goal))
    return min(candidates)[1] if candidates else None


def pick_reach(profile,box):
    marks=profile['pickup_bands']
    if box['clipped'] or not marks[0][0]<=box['bottom']<=marks[-1][0]:
        raise Stop('OUT_OF_REACH','큐브가 검증된 집기 거리 범위 밖에 있어요.')
    x=float(np.interp(box['bottom'],[v[0] for v in marks],[v[1] for v in marks]))
    if not profile['pick_radial_range_mm'][0]<=x<=profile['pick_radial_range_mm'][1]:
        raise Stop('OUT_OF_REACH','팔이 닿는지 먼저 확인했으며, 검증 범위 밖입니다.')
    return x


def far_pick_reach(profile,box,camera,tilt):
    """Extend only as far as the previously exercised, isolated rear pocket."""
    if (not 612<=tilt<=626 or box['clipped'] or not 208<=box['bottom']<245 or
            not vis.warehouse_pick_centered(box['cx']) or not 72<=box['width']<=106 or
            not 83<=box['height']<=120):
        raise Stop('FAR_CUBE_POSE','멀리 있는 큐브의 중심과 밑면을 확인하지 못했습니다.')
    rows=profile['pickup_bands'][:2]
    planes=vis.warehouse_planar_points([[331.,r[0]] for r in rows]+[[box['cx'],box['bottom']]],camera,tilt)
    slope=(rows[0][1]-rows[1][1])/(planes[1,1]-planes[0,1])
    depth=rows[0][1]+slope*(planes[0,1]-planes[2,1])
    if not 174.<=depth<=197.:
        raise Stop('OUT_OF_REACH','실측으로 확인한 창고 안쪽 집기 범위를 벗어납니다.')
    return float(depth)


def too_close_for_pick(profile,box):
    return vis.warehouse_pick_centered(box['cx']) and box['bottom']>profile['pickup_bands'][-1][0]


def warehouse_reach_step(observation, x, limit):
    """Return a bounded open-jaw advance or None when already at mid-face."""
    if (not np.all(np.isfinite([observation[k] for k in
                                ('forward_mm','lateral_mm','tip_height_mm')])) or
            abs(observation['lateral_mm'])>5. or not 8.<=observation['tip_height_mm']<=22.):
        raise Stop('JAW_GEOMETRY','열린 집게가 큐브 옆면 중앙의 높이·좌우 범위를 벗어났습니다.')
    short=observation['forward_mm']
    if -3.<=short<=3.:
        return None
    if short< -3.:
        raise Stop('JAW_GEOMETRY','집게가 큐브 옆면 중앙보다 더 안쪽으로 들어가 있어 닫지 않았습니다.')
    nxt=x+min(7.,max(3.,short-1.))
    if nxt>limit:
        raise Stop('OUT_OF_REACH','팔의 확인된 도달 범위에서 집게가 큐브 옆면 중앙까지 닿지 않습니다.')
    return nxt


def warehouse_jaw_clearance(observation):
    yaw=math.radians(observation['floor_yaw_deg'])
    half_cube_width=15.*(abs(math.cos(yaw))+abs(math.sin(yaw)))
    return float(observation['inner_gap_mm']*.5-half_cube_width-abs(observation['lateral_mm']))


def warehouse_centered_jaws(observation):
    """A 30 mm cube must be bracketed near the middle of both side faces."""
    heights=observation['jaw_heights_mm']
    return (abs(observation['forward_mm'])<=3.2 and abs(observation['lateral_mm'])<=2.8 and
            abs(observation['floor_yaw_deg'])<=8. and all(11.5<=h<=18.5 for h in heights) and
            abs(observation['tip_height_mm']-15.)<=2.8 and np.ptp(heights)<=3.)


def placement_step(slot, target, current, depth, gap):
    x,z=target
    rx,rz=current
    fine=slot==Slot(1,1) and 4.2<gap<=9. and abs(depth)<=4.7
    low=max(36.5,z-5.5) if fine else max(31.,z-3.)
    nx=rx if fine else rx+float(np.clip(depth*.55,-3.2,4.2))
    nz=rz-float(np.clip(gap-2.2,0.,1.9 if fine else 7.))
    if fine:
        nz=max(low,nz)
        if nz>=rz-.6:
            raise Stop('PLACE_CORRIDOR','마지막 하강의 바닥 여유가 확인되지 않았습니다.')
    if not x-8.<=nx<=x+7. or nz<low:
        raise Stop('PLACE_CORRIDOR','더 내리려면 검증된 팔 또는 벽 여유를 벗어납니다.')
    return nx,nz,(max(31.,low-.9),z+23.)


def zone2_floor_depth(zone):
    inset=float(zone['floor_inset_mm'])
    target=float(zone['front_depth_mm'])-inset
    if not 0.<inset <= 2. or not math.isfinite(target) or target < 32.:
        raise ValueError('Zone 2 floor inset is outside the surveyed pad')
    return target


def zone2_level_face(pose):
    return pose is not None and abs(pose['yaw_deg'])<=4. and pose['tilt_deg']<=8.


def zone2_floor_step(target,current,depth,gap,pose):
    x,z=target
    rx,rz=current
    nx=rx
    nz=rz
    upright=zone2_level_face(pose)
    if gap<=18. and not upright:
        raise Stop('ZONE2_LEVEL','큐브가 반듯한지 확인되지 않아 집게를 열지 않았습니다.')
    if upright and pose['rear_clearance_mm']<ZONE2_WALL_MIN and gap>=12.:
        # Only back out at this height. Do not rotate the cube downward or
        # advance based on a marginal wall reading.
        nx=max(x-10.,rx-2.5)
        nz=min(z+22.5,rz+6.)
        if rx-nx<1.5 or nz-rz<3.:
            raise Stop('ZONE2_WALL','2번 뒤벽에서 물러날 여유를 확인하지 못했습니다.')
    elif gap>6. and abs(depth)>ZONE2_DEPTH_TOL:
        shift=float(np.clip(depth,-2.5,2.5))
        if shift<0.:
            nx+=shift
            if upright and pose['rear_clearance_mm']>=ZONE2_WALL_MIN and gap>=12.:
                # A small radial-only target can sit inside the servo's
                # stopping tolerance. Pair the retreat with a short descent
                # while still above the lip, never with a step toward the wall.
                nz-=min(3.5,gap-8.)
        elif upright:
            nx+=max(0.,min(shift,pose['rear_clearance_mm']-ZONE2_WALL_MIN))
            if nx-rx>=.8 and gap>=10.:
                nz+=2.5
        if abs(nx-rx)<.8:
            # Do not creep towards the wall based on a tilted face or a
            # sub-millimetre servo target. Check the pose again lower down.
            nx=rx
    if nx==rx:
        if gap<=6. and abs(depth)>ZONE2_DEPTH_TOL:
            raise Stop('ZONE2_DEPTH','2번 바닥 안쪽 목표에 맞지 않아 집게를 열지 않았습니다.')
        if upright and pose['rear_clearance_mm']<ZONE2_WALL_MIN:
            raise Stop('ZONE2_WALL','2번 뒤벽과의 여유가 확인되지 않아 멈췄습니다.')
        step=float(np.clip(gap-1.,1.2,2.7 if gap<=9. else 6.))
        nz-=step if upright else min(step,gap-18.)
    low=max(31.,z-3.)
    if not x-10.5<=nx<=x+7. or nz<low:
        raise Stop('PLACE_CORRIDOR','2번 바닥과 뒤벽의 여유를 확인하지 못했습니다.')
    return nx,nz,(max(31.,low-.9),z+23.)


def near_pick_reach(profile,frame,box,camera,tilt):
    if not 631<=tilt<=647:
        raise Stop('NEAR_TILT','카메라가 가까운 집기용 측정 각도에 있지 않습니다.')
    try:
        depth,yaw,error=vis.near_cube_floor(frame,box,camera,tilt)
    except ValueError as e:
        raise Stop('NEAR_GEOMETRY','가까운 큐브의 바닥 위치와 두 면을 함께 확인하지 못했습니다. ({})'.format(e)) from e
    (y0,x0),(y1,x1)=profile['pickup_bands'][-2:]
    d0=vis.warehouse_point((331.,y0),camera)[1]
    d1=vis.warehouse_point((331.,y1),camera)[1]
    x=float(x1+(x0-x1)*(d1-depth)/(d1-d0))
    if not profile['warehouse_near_min_radial_mm']<=x<=profile['pick_radial_range_mm'][1]:
        raise Stop('OUT_OF_REACH_NEAR','카메라를 내려 실측했지만 큐브가 집기 경로 범위를 벗어납니다.')
    return x,yaw,error


def preflight(path):
    p,cfg,refs=settings(path)
    m=ArmModel(cfg)
    allowed=[]
    for d in p['pick_radial_range_mm']:
        for z in (34.,44.,63.):
            q=solve(m,d,z,(875,550))
            tip(m,q)
        allowed.append(d)
    for h in (35.5,46.5,55.5,67.,84.):
        tip(m,solve(m,p['warehouse_near_min_radial_mm'],h,(875,550)))
    recipes=p.get('single_cube_recipes',{})
    if '1:2' in recipes:
        ref=recipes['1:1']['floor_reference']
        frame=cv2.imread(str(path.parent/ref['image']))
        if (frame is None or frame.shape!=(360,640,3) or abs(ref['wall_yaw_deg'])>6. or
                not all(map(math.isfinite,ref['front_pad_xy_mm']))):
            raise ValueError('The measured zone-1 floor reference is unavailable')
        for h in recipes['1:2']['hover_z_mm']+[recipes['1:2']['minimum_z_mm']]:
            tip(m,solve(m,recipes['1:2']['radial_mm'],h,(800,480)))
    if '1:3' in recipes:
        from stack_zone1_third import support_top
        ref=recipes['1:2']['approved_reference'];a=cv2.imread(str(path.parent/ref['image']))
        if a is None or support_top(vis.Pad(cfg['camera'],ref['pad_corners_px']),a) is None:
            raise ValueError('The approved two-layer reference does not show a square support')
        for h in recipes['1:3']['hover_z_mm']+[recipes['1:3']['minimum_z_mm']]:
            tip(m,solve(m,recipes['1:3']['radial_mm'],h,(760,460)))
    poses={k:tip(m,p['zones'][k]['floor']) for k in ('1','2')}
    return dict(outcome='offline_preflight_ok',profile=p['station'],pick_range_mm=allowed,
                near_radial_min_mm=p['warehouse_near_min_radial_mm'],
                zone2_floor_front_mm=zone2_floor_depth(p['zones']['2']),
                release_model=poses, hardware_commanded=False)



def warehouse_descent_step(actual,goal,end):
    """Hold a settled joint. Never round a tiny command out past its checked path."""
    return tuple(q if min(abs(g-q),abs(t-q))<WAREHOUSE_DESCENT_MIN_TICKS else g
                 for q,g,t in zip(actual,goal,end))


def descent_goal(start, end, actual, allowed, *, extra=False, elbow_takeup=False, paired=False):
    """Use encoder progress on both joints before advancing the faster one."""
    span = np.asarray(end, float)-start
    # Both joints run forward during the taught vertical descent.
    if np.min(span) <= 0:
        return None
    scale = span.max()/span
    ds, de = (np.asarray(actual)-start)*scale
    s, e = actual
    # The elbow controls the inward drift. Give it a small head start, then
    # hold whichever axis is ahead of the measured path on the other axis.
    elbow_started=(de>=3. or (elbow_takeup and e-start[1]>=2 and de>=2. and ds<=de))
    shoulder = s if not elbow_started or ds > de+4. else max(s,min(end[0], s+10,
                int(start[0]+(de+6.)/scale[0])))
    elbow = e if de > ds+10. else max(e,min(end[1], e+15,
                int(start[1]+(ds+17.)/scale[1])))
    if extra:
        # A near-end goal can fall inside the servo dead band. Small lead
        # is still subject to the same axis and wall checks as normal.
        if de >= 3. and ds <= de+4. and 0 < end[0]-s <= 8:
            shoulder = max(shoulder,min(s+9,end[0]+3))
        if de <= ds+10. and 0 < end[1]-e <= 8:
            elbow = max(elbow,min(e+11,end[1]+3))
    if elbow_takeup and de<3. and ds<=4. and end[1]-e>=11:
        # At the start, path ratio can reduce the elbow command to a
        # handful of ticks. Give only the lagging elbow enough lead to
        # break static friction; allowed() still checks all swept corners.
        elbow=max(elbow,min(e+12,end[1]))
    if paired:
        # Move both endpoints on the same normalized path. An axis can take
        # up play at the endpoint only while its partner is on that path.
        if ds<=de+3.:
            shoulder=max(shoulder,min(end[0]+(4 if extra else 0),s+12,
                                      int(start[0]+(de+15.)/scale[0])))
        if de<=ds+3.:
            elbow=max(elbow,min(end[1]+(5 if extra else 0),e+15,
                                int(start[1]+(ds+17.)/scale[1])))
    candidates = []
    for ss in range(shoulder,s-1,-1):
        for ee in range(elbow,e-1,-1):
            if (ss,ee)==actual:
                continue
            d1,d2 = (ss-s)*scale[0],(ee-e)*scale[1]
            # Prefer a coupled command and the correcting direction over
            # simply maximizing output. Never trade the physical corridor.
            preference = (2.*min(d1,d2) + d1+d2 - .23*abs(ds+d1-de-d2)
                          + .10*d2)
            candidates.append((preference,ss,ee))
    for _,ss,ee in sorted(candidates,reverse=True):
        if allowed((ss,ee)):
            return ss,ee
    return None


def open_elbow_candidate(obs):
    """Both pads already flank a floor cube, short in depth and low in height."""
    return bool(obs and obs.get('floor_relative') and not obs.get('ruler_height_control')
                and not obs.get('jaw_linkage',{}).get('predicted_sides')
                and len(obs.get('tip_px',()))==2 and 466<=obs.get('jaw_tick',0)<=481
                and abs(obs['yaw_deg'])<=7.5 and abs(obs['tilt_deg'])<=7.5
                and abs(obs['lateral_mm'])<1.65 and obs['open_clearance_mm']>2.7
                and 0.<np.mean(obs['depth_mm'])<3.8
                and np.all(np.abs(obs['depth_mm'])<5.)
                and np.all((np.asarray(obs['height_mm'])>.5) & (np.asarray(obs['height_mm'])<5.)))


def corrected_contact_matches(before,now,*,probe=False,lateral_limit_mm=GRIP_LATERAL_LIMIT_MM):
    """Check both pads against the 940 target using a stationary floor anchor."""
    if (not offset_probe_ready(now,before if probe else None,lateral_limit_mm=lateral_limit_mm)
            or not np.all(np.abs(now['depth_mm'])<=(MAX_PROBE_TIP_DEPTH_MM if probe else GRIP_POSITION_LIMIT_MM))):
        return False
    a,b=(np.asarray(o.get('floor_center_mm',()),dtype=float) for o in (before,now))
    return bool(a.shape==b.shape==(3,) and np.linalg.norm(a-b)<=2.
                and abs(before['yaw_deg']-now['yaw_deg'])<=3.)


def offset_probe_ready(obs,opened=None,*,lateral_limit_mm=GRIP_LATERAL_LIMIT_MM):
    """Measured side contacts, independent of the nominal tool height."""
    if not obs or not obs.get('floor_relative') or len(obs.get('tip_px',()))!=2:
        return False
    d,h=np.asarray(obs['depth_mm']),np.asarray(obs['height_mm'])
    if not (d.shape==h.shape==(2,) and abs(obs['tilt_deg'])<=7.5
            and abs(obs['yaw_deg'])<=(MAX_PROBE_YAW_DEG if opened is not None else 7.5)
            and abs(obs['lateral_mm'])<=lateral_limit_mm
            and (opened is not None or obs['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM)
            and np.all(np.abs(h)<=PROBE_HEIGHT_LIMIT_MM)
            and (np.all(np.abs(d)<=MAX_PROBE_TIP_DEPTH_MM) if opened is not None else np.all(np.hypot(d,h)<=7.))):
        return False
    if opened is None:
        return True
    return bool(obs.get('paired_aperture') and offset_probe_ready(opened,lateral_limit_mm=lateral_limit_mm)
                and np.all(np.abs(d-opened['depth_mm'])<=GRIP_POSITION_LIMIT_MM)
                and np.all(np.abs(h-opened['height_mm'])<=GRIP_POSITION_LIMIT_MM)
                and abs(obs['yaw_deg']-opened['yaw_deg'])<=3.)


def stationary_probe_contact(opened,open_pose,pose,probe_tick,edge,diag,load,lateral_limit):
    """A weak span change can support a contact attempt, never proof of a grip."""
    if (diag.get('reason')!='probe_geometry_disagrees_with_open' or
            not 0.<=diag['span_reduction_mm']<diag['limits']['span_reduction_mm'][0] or
            not offset_probe_ready(opened,lateral_limit_mm=lateral_limit) or
            opened.get('ruler_height_control') or opened.get('jaw_linkage',{}).get('predicted_sides') or
            diag.get('jaw_linkage',{}).get('predicted_sides')):
        return None
    raw=opened.get('raw_contact_mm',(opened['depth_mm'],opened['height_mm']))
    if not raw_pads_on_faces(*raw):
        return None
    closed=opened['jaw_tick']-pose[3]
    clearance=opened['open_clearance_mm']-closed*vis.WAREHOUSE_JAW_MM_PER_TICK*.5
    if (not 8<=closed<=20 or abs(pose[3]-probe_tick)>1 or not clearance>=1.15 or max(abs(pose[i]-open_pose[i]) for i in (0,1,2,4))>2):
        return None
    # Compare the two directly observed pads and the floor anchor. Depth
    # inferred from a sub-pixel width change is not a new range reading.
    pixels=np.asarray(diag.get('tip_pixels',()),float)
    old=np.asarray(opened.get('floor_center_mm',()),float)
    if pixels.shape!=(2,2) or old.shape!=(3,):
        return None
    front,yaw=edge
    center=front+15.*np.array([math.sin(yaw),-math.cos(yaw)])
    delta=pixels-np.asarray(opened['tip_px'],float)
    drift=float(np.linalg.norm(center-old[:2]))
    if not (np.max(np.abs(delta))<=3. and drift<=2. and
            abs(math.degrees(yaw)-opened['yaw_deg'])<=3. and
            np.max(np.abs(diag['height_delta_mm']))<=diag['limits']['height_delta_mm'] and
            abs(diag['lateral_change_mm'])<=diag['limits']['lateral_change_mm']):
        return None
    return dict(stability_coordinates=[*center,1.],contact_only=True,pose=pose,
                inward_px=[float(delta[0,0]),float(-delta[1,0])],jaw_tick_delta=closed,
                span_reduction_mm=diag['span_reduction_mm'],floor_drift_mm=drift,
                clearance_mm=clearance,load=load)


def near_grip_offset(profile,plan,radius,sample):
    """Use the measured floor range and the live, yaw-corrected face depth."""
    projected=float(np.mean(sample['depth_mm']))*math.cos(math.radians(sample['yaw_deg']))
    near_limit=profile['pick_radial_range_mm'][0]
    near_view='near_tilt' in plan.get('target',{}).get('box',{})
    near=not plan.get('far') and (radius+projected<=near_limit or
                                 near_view and plan.get('x',radius)<=near_limit)
    return near,radius+projected


def warehouse_pick_frame(profile,pose):
    """The camera, arm and gripper share a pan axis. Tilt was removed by warehouse_basis."""
    frame=profile.get('warehouse_pick_frame')
    if (not frame or profile.get('warehouse_pick_pan')!=frame['pan_tick']
            or abs(pose[0]-frame['pan_tick'])>frame['pan_tolerance']
            or not frame['tilt_ticks'][0]<=pose[4]<=frame['tilt_ticks'][1]):
        return None
    return frame


def floor_center_in_arm(frame,center):
    # Warehouse +Y points inwards toward the camera and +Z points down.
    lateral,depth,height=map(float,center)
    return (lateral-frame['axis_x_mm'],frame['radius_origin_mm']-depth,
            frame['height_origin_mm']-height)


def pick_pan_target(profile,center):
    """Absolute contact point in the same arm coordinates as the initial hover."""
    pad=profile['warehouse_grip_offset_mm']
    extra=profile.get('warehouse_pick_contact_extra_mm',{})
    return (center[0]+pad['forward']+extra.get('forward',0.),
            center[1]-pad['down']-extra.get('down',0.))


def pick_pan_solution(profile,pose,actual,sample):
    """Fuse the absolute floor centre with the two live side-plane intersections.

    All arm coordinates are (reach, height) in mm. The reference is less
    reliable than the live jaws, especially near the edge of the image.
    Recompute from raw observations, never from a previous command.
    """
    offset=profile['warehouse_grip_offset_mm']
    frame=warehouse_pick_frame(profile,pose)
    dx,down=pick_pan_contact_target(sample,offset)
    x,z=actual
    visual=np.array([x+dx-offset['forward'],z-down+offset['down']])
    center=sample.get('floor_center_mm')
    fused=visual.copy()
    anchor=None
    if frame and center is not None and not sample.get('jaw_linkage',{}).get('predicted_sides'):
        anchor=floor_center_in_arm(frame,center)
        disagreement=np.asarray(anchor[1:])-visual
        sigma=np.asarray(frame['median_error_mm'])
        # A single outlying floor ray must not drag both measured pads away.
        fused+=disagreement/(2.+np.square(disagreement/sigma))
    if not np.isfinite(fused).all():
        raise Stop('JAW_3D_UNCERTAIN','큐브 중심 또는 집게 실측 좌표가 유효하지 않습니다.',
                   details=dict(pose=pose,center_mm=center))
    # Classify the approach against the calibrated centre first. Apply the
    # extra pad reach only once, to the absolute 940 contact point.
    extra=profile.get('warehouse_pick_contact_extra_mm',{})
    advance,lower=extra.get('forward',0.),extra.get('down',0.)
    base=fused+np.array([offset['forward'],-offset['down']])
    target=np.asarray(pick_pan_target(profile,fused))
    remaining=(float(target[0]-x),float(z-target[1]))
    correction=(float(target[0]-visual[0]),float(visual[1]-target[1]))
    return dict(visual_center_mm=visual.tolist(),floor_center_arm_mm=anchor,
                increment_mm=extra.get('increment_mm',(0.,0.)),
                center_mm=fused.tolist(),target_mm=target.tolist(),
                remaining_mm=remaining,correction_mm=correction,extra_mm=(advance,lower),
                approach_mm=(float(base[0]-x),float(z-base[1])))


def pick_pan_contact_target(sample,offset):
    """Absolute target relative to the observed cube, in the arm plane."""
    cosine=math.cos(math.radians(sample['yaw_deg']))
    return (float(np.mean(sample['depth_mm']))*cosine+offset['forward'],
            offset['down']-float(np.mean(sample['height_mm'])))


def measured_grip_travel(sample,forward,down,frame):
    """Low-tip recovery: leave a depth uncertainty reserve at the probe."""
    depth_bias=max(0.,forward-frame['median_error_mm'][0])
    height_bias=2.0  # Calibrated low-tip target, independent of acceptance tolerance.
    cosine=math.cos(math.radians(sample['yaw_deg']))
    depth=sample['depth_mm']
    # Keep the normal reach where possible, leaving room for the deeper
    # of the two tips and for the second, narrower measurement.
    dx=min(forward+3.,(6.+min(depth))*cosine,
           max(forward,float(np.mean(depth))*cosine+depth_bias))
    dz=max(-4.,min(down,height_bias-float(np.mean(sample['height_mm']))))
    return max(0.,dx),dz


def grip_offset_step(model,actual,end,allowed,*,near,leading):
    """Re-solve a short tip displacement from feedback, not a fixed tick ratio."""
    s,e=actual
    x,z=tip(model,actual)
    gx,gz=tip(model,end)
    dx,dz=gx-x,gz-z
    if leading and not near and dx>1.5 and end[1]>e:
        # Take up elbow play before lowering. Keep the raised tip inside
        # the final reach envelope and check the separate joint limits.
        for ee in range(min(e+7,end[1]),e,-1):
            pair=(s,ee)
            if allowed(pair) and tip(model,pair)[0]<=gx+.5:
                return pair,'elbow_first'
        return None,'elbow_blocked'
    if not near and end[0]<s and dz>0:
        # If the tips are already too low, lifting the shoulder slightly
        # also extends the reach. Do not pull a lagging elbow back.
        for ss in range(max(s-4,end[0]),s):
            pair=(ss,e)
            if allowed(pair):
                px,pz=tip(model,pair)
                if math.hypot(px-gx,pz-gz)<math.hypot(dx,dz)-.05:
                    return pair,'shoulder_lift'
    if leading and near and dz < -1.5:
        # A small downward arc of the forearm is appropriate only close in.
        # Stop short of the inner radius and keep both jaws around the cube.
        for ee in range(e-3,e):
            pair=(s,ee)
            if allowed(pair) and tip(model,pair)[1]>=gz:
                return pair,'near_lower'
    # Sample the remaining straight tip path. Each new pair comes from
    # inverse kinematics at the current pose. Prefer a paired command and
    # shorten either leg if asynchronous run-on would cross a boundary.
    scale=min(1.,2.4/max(abs(dx),abs(dz),.01))
    try:
        ss,ee=solve(model,x+dx*scale,z+dz*scale,actual)
    except ValueError:
        ss,ee=end
    ds=max(0,min(10,ss-s,end[0]-s))
    de=max(0,min(14,ee-e,end[1]-e))
    if ds==0 and end[0]>s and dz<0:
        ds=1
    if de==0 and end[1]>e and dx>0:
        de=1
    # Prefer matching the measured remaining direction. For a far reach
    # the shoulder must not pull a lagging elbow farther from the cube.
    choices=[]
    for u in range(ds,-1,-1):
        for v in range(de,-1,-1):
            if not (u or v) or (not near and dx>1.5 and u and not v):
                continue
            mismatch=abs(u*de-v*ds)/max(ds,de,1)
            choices.append((2.*mismatch-u-v,s+u,e+v))
    for _,ns,ne in sorted(choices):
        pair=(ns,ne)
        if not allowed(pair):
            continue
        px,pz=tip(model,pair)
        if not near and dx>1.5 and px<x-.15:
            continue
        if math.hypot(gx-px,gz-pz)<math.hypot(dx,dz)-.05:
            return pair,'paired' if ns>s and ne>e else 'feedback_trim'
    # Near the floor the shoulder run-on reserve can prevent the direct
    # step. Advance the elbow within the same corridor, then recompute.
    if end[0]>s and end[1]>e:
        for ne in range(min(end[1],e+6),e,-1):
            if allowed((s,ne)):
                return (s,ne),'elbow_clearance'
    return None,'no_progress'


def grip_offset_tick_errors(actual,end):
    return dict(shoulder=abs(actual[0]-end[0]),elbow=abs(actual[1]-end[1]))


def grip_offset_ticks_ok(actual,end):
    errors=grip_offset_tick_errors(actual,end)
    return all(errors[joint]<=limit for joint,limit in GRIP_OFFSET_TICK_LIMITS.items())


def grip_offset_ready(actual,end,error_mm):
    return (grip_offset_ticks_ok(actual,end) and
            all(abs(value)<=GRIP_OFFSET_POSITION_LIMIT_MM for value in error_mm))


def grip_offset_finish(model,actual,end,allowed):
    """After elbow take-up, find a close, reachable pair of encoder goals."""
    if not grip_offset_ticks_ok(actual,end):
        return None
    x,z=tip(model,end)
    s,e=actual
    ax,az=tip(model,actual)
    distance=math.hypot(x-ax,z-az)
    choices=[]
    for ss in range(s,min(s+4,end[0])+1):
        for ee in range(max(e-5,end[1]-GRIP_OFFSET_TICK_LIMITS['elbow']),min(end[1],e+4)+1):
            if (ss,ee)==actual:
                continue
            px,pz=tip(model,(ss,ee))
            error=math.hypot(px-x,pz-z)
            if max(abs(px-x),abs(pz-z))<=GRIP_TRIM_AIM_MM and error<distance-.05:
                choices.append((error,(ss,ee)))
    return next((pair for _,pair in sorted(choices) if allowed(pair)),None)


def placement_elbow_goal(actual,end,allowed_at,*,seating=False):
    """Largest useful step that still fits the swept path, including run-on."""
    s,e=actual
    top=min(end[1],e+(10 if seating else 13))
    for tick in range(top,e+2,-1):
        if allowed_at(actual,(s,tick)):
            return (s,tick)
    return None


def placement_shoulder_lead(actual,end,allowed_at,above_goal,*,seating=False,repeat=False):
    """Check a feasible elbow step before committing to a shoulder lead."""
    s,e=actual
    steps=range(6,2,-1) if seating else (6,5,4) if repeat else (10,12,14)
    reserve=0 if seating or repeat else 6
    for step in steps:
        lead=(s+step,e)
        if lead[0]>end[0]-reserve or not allowed_at(actual,lead) or not above_goal(lead):
            continue
        settled=(lead[0]-2,e) if reserve else lead
        if (above_goal(settled) and
                placement_elbow_goal(settled,end,allowed_at,seating=seating) is not None):
            return lead
    return None


def descent_unload_shoulder(actual,end,allowed_at,clear_height,*,steps=(10,12,14)):
    """Find a short inward shoulder move that makes room for the elbow."""
    s,e=actual
    if end[1]-e<12:
        return None
    for step in steps:
        shoulder=s+step
        if shoulder>end[0]-6:
            break
        settled=(shoulder-2,e)
        if (clear_height(settled) and allowed_at(actual,(shoulder,e)) and
                allowed_at(settled,(settled[0],e+12))):
            return shoulder,e
    return None


class WallSymbolTrack:
    """One wall alignment, across stationary sampling windows and camera pitches."""
    def __init__(self,zone):
        self.zone=zone
        self.anchor=None
        self.confirmed_step=None
        self.moves=[]
        self.step=0
        self.interrupted=False
        self.recovered=False
        self.arrived_from_history=False
        self.inferred_from_circle=False
        self.inferred_from_flanks=False

    def moved(self,sign):
        self.step+=1
        if self.anchor is not None:
            self.moves.append(sign)

    def observe(self,v):
        # Only commit the result of stable(), never a single sample.
        if v['symbol_confirmed']:
            self.confirmed_step=self.step
        elif not v['symbol_retained']:
            self.interrupted=True
            return
        if v['recovery_neighbors']:
            self.recovered=True
        self.anchor=v
        self.moves.clear()
        self.interrupted=False

    def _movement_bounds(self):
        lo=hi=self.anchor['cx']
        for sign in self.moves:
            lo-=LOADING_SYMBOL_MAX_STEP_PX if sign>0 else 7.
            hi+=LOADING_SYMBOL_MAX_STEP_PX if sign<0 else 7.
        return lo,hi

    def arrival_guide(self,goal,marks,lanes,raw):
        """A confirmed bay needs only its centered guide for the floor-tag handoff."""
        if self.confirmed_step is None or self.anchor is None:
            return None
        def centered(g):
            return not g.get('shape_only') and abs(g['x']-goal)<=LOADING_WALL_TARGET_TOLERANCE_PX
        linked=marks.get(self.zone)
        if linked is not None and not linked.get('shape_only'):
            return linked if centered(linked) else None
        # With no label, accept only one guide in reach of the last anchor.
        # Never substitute an adjacent bay's known guide.
        lo,hi=self._movement_bounds()
        other=[m['x'] for group in (marks,raw) for z,m in group.items() if z!=self.zone]
        candidates=[g for g in lanes if centered(g) and lo<=g['x']<=hi
                    and all(abs(g['x']-x)>27. for x in other)]
        return candidates[0] if len(candidates)==1 else None

    def match(self,marks,lanes,raw):
        """Return a unique measured guide and, after a gap, its wall witnesses."""
        last=self.anchor
        if last is None:
            return None,()
        lo,hi=self._movement_bounds()
        # A pitch change invalidates old image y. Bound x using completed
        # wheel commands, then require independent evidence in the new view.
        gap=self.interrupted
        slack=(27. if last['shape_only'] else 4.) if gap else 0.
        neighbors=tuple(sorted(z for z in raw if z!=self.zone))
        if gap and not any(abs(z-self.zone)==1 for z in neighbors):
            return None,()
        linked=marks.get(self.zone)
        candidates=([linked] if linked and not linked.get('shape_only') else [])+lanes
        valid=[]
        for g in candidates:
            if not lo-slack<=g['x']<=hi+slack:
                continue
            if not gap:
                if last['shape_only']:
                    if not 22.<=g['y']-last['y']<=61.:
                        continue
                elif abs(g['y']-last['y'])>14. or not .69<=g['w']/last['w']<=1.43:
                    continue
            # Use actual shapes, never the inferred labels of slot_lanes.
            # A neighboring symbol can be offset from its guide by 27 px.
            if any(not 148.<=(raw[z]['x']-g['x'])/(z-self.zone)<=312.
                   or not 2.<=g['y']-raw[z]['y']<=81. for z in neighbors):
                continue
            if not any(abs(g['x']-d['x'])<=9. and abs(g['y']-d['y'])<=8. for d in valid):
                valid.append(g)
        if len(valid)!=1:
            return None,()
        return valid[0],neighbors if gap else ()


def _measurement_coordinates(value):
    if 'stability_coordinates' in value:
        return value['stability_coordinates']
    return (value['cx'],value.get('bottom',0.))


def _pick_box(v):
    return v.get('box',v.get('target',v))


def same_pick_footprint(a,b):
    """Both silhouettes must share most of their width and height in this view."""
    if not a or not b or any(box.get('unresolved') for box in (a,b)):
        return False
    if any(a.get(k)!=b.get(k) for k in ('color','track_id')) or any(
            bool(a.get(k))!=bool(b.get(k)) for k in ('partitioned','occluded','clipped')):
        return False
    for box in (a,b):
        if not all(box.get(k) is not None and math.isfinite(box[k]) for k in ('cx','bottom','width','height')):
            return False
        if min(box['width'],box['height'])<=0:
            return False
    def common(start1,size1,start2,size2):
        return (min(start1+size1,start2+size2)-max(start1,start2))/max(size1,size2)
    return (common(a['cx']-a['width']/2,a['width'],b['cx']-b['width']/2,b['width'])>=.80
            and common(a['bottom']-a['height'],a['height'],b['bottom']-b['height'],b['height'])>=.80)


def _pick_observation(samples,tolerance):
    """Match one stationary cube and return its actual image, box and fitted geometry together."""
    values=[s[2] for s in samples]
    boxes=[_pick_box(v) for v in values]
    if any(not same_pick_footprint(a,b) for i,a in enumerate(boxes) for b in boxes[i+1:]):
        return None,dict(reason='silhouettes_disagree')
    for k in ('color','track_id','zone','pair','ids'):
        if any(v.get(k)!=values[-1].get(k) for v in values):
            return None,dict(reason='identity_changed',field=k)
    coords=np.asarray([_measurement_coordinates(v) for v in values],float)
    if not np.isfinite(coords).all() or any(tuple(row[:2])!=(b['cx'],b['bottom'])
                                             for row,b in zip(coords,boxes)):
        return None,dict(reason='missing_box_coordinates')
    spread=np.ptp(coords,axis=0)
    # Metric floor readings, anchors and discrete decisions retain their own checks.
    limits=np.broadcast_to(tolerance,spread.shape)
    if np.any(spread[2:]>limits[2:]) or np.any(spread[limits==0]>0):
        return None,dict(reason='other_measurements_disagree',spread=spread.tolist())
    sizes=np.median([[b['width'],b['height']] for b in boxes],axis=0)
    centers=coords[:,:2]
    if len(samples)>2:
        steps=np.diff(centers,axis=0)
        if np.any((np.all(steps>0,axis=0)|np.all(steps<0,axis=0)) & (spread[:2]>limits[:2])):
            return None,dict(reason='directional_motion')
    # On a tie use the newest frame, including the two-frame alignment case.
    median=np.median(centers,axis=0)
    distance=np.sum(np.abs(centers-median)/sizes,axis=1)
    i=len(samples)-1-int(np.argmin(distance[::-1]))
    item=samples[i][0]
    return samples[i],dict(selected=coords[i].tolist(),median=median.tolist(),samples=len(samples),
                           observed_px=centers.tolist(),size_px=sizes.tolist(),
                           spread=spread.tolist(),frame_id=item.get('frame_id') if isinstance(item,dict) else None,
                           method='same_cube_footprint')


def _stationary_consensus(samples,tolerance,phase):
    """Return a real frame near the median, never a synthetic box or pose."""
    values=[v for _,_,v in samples]
    coords=np.asarray([_measurement_coordinates(v) for v in values],dtype=float)
    limits=np.broadcast_to(tolerance,coords.shape[1:]).astype(float)
    if not np.isfinite(coords).all():
        return None,dict(reason='non_finite')
    center=np.median(coords,axis=0)
    report=dict(median=center.tolist(),spread=np.ptp(coords,axis=0).tolist(),
                latest=coords[-1].tolist(),samples=len(values))
    # Only a matched cube silhouette can fluctuate with a finger covering
    # one side. Never apply pixel margins to mm, angles, encoders or tag IDs.
    if phase.startswith('pick_px.'):
        boxes=[v.get('box',v.get('target',v)) for v in values]
        if any(not b or b.get('unresolved') or not b.get('width') for b in boxes):
            return None,dict(report,reason='no_unique_cube')
        width=float(np.median([b['width'] for b in boxes]))
        if any(not .72*width<=b['width']<=1.30*width for b in boxes):
            return None,dict(report,reason='inconsistent_width')
        limits[0]=max(limits[0],min(18.,width*.10))
    for key in ('zone','pair','ids','color'):
        if any(v.get(key)!=values[-1].get(key) for v in values):
            return None,dict(report,reason='identity_changed',field=key)
    # Zero-tolerance fields encode discrete decisions (zone, edge side,
    # contact), and must match across the entire window.
    if np.any(np.ptp(coords,axis=0)[limits==0]>0):
        return None,dict(report,reason='state_changed')
    delta=np.abs(coords-center)
    votes=np.all(delta<=limits,axis=1)
    report.update(inliers=int(votes.sum()),radius=limits.tolist())
    if not votes[-1] or votes.sum()<4:
        return None,dict(report,reason='latest_or_majority_disagrees')
    # A sustained translation is not jitter. Wait for it to settle before
    # using a measurement from this stationary view.
    steps=np.diff(coords,axis=0)
    drift=(np.all(steps>=0,axis=0)|np.all(steps<=0,axis=0)) & (np.ptp(coords,axis=0)>tolerance)
    if np.any(drift):
        return None,dict(report,reason='directional_motion')
    distance=np.sum(delta/np.where(limits>0,limits,1.),axis=1)
    chosen=min(np.flatnonzero(votes),key=lambda i:(distance[i],-i))
    frame=samples[chosen][0]
    report.update(selected=coords[chosen].tolist(),frame_id=frame.get('frame_id') if isinstance(frame,dict) else None)
    return samples[chosen],report


class Live:
    _encoder_lift=False

    def __init__(self,path,cancel,emit,evidence,resume=None):
        self.p,self.cfg,self.refs=settings(path)
        self.model=ArmModel(self.cfg)
        self.cancel=cancel
        self.emit=emit
        self._load_warnings=set()
        self.evidence=evidence
        self.used=set()
        self.placements={}
        self.returns=0
        self.sequence=-1
        self.last_guard=-100.
        self.deadline=time.monotonic()+720.
        self.region='warehouse'
        self.held=None
        self.drive=None
        self.bus=None
        self.resume=resume
        self.resume_floor_pending=False
        self.resume_hover_pending=False
        self.resume_release_pending=False
        self.wing_verified=False
        self.single_cube_recipe=None
        self.stack=ExitStack()
        self.wref=None
        reference=CONFIG.parent/'warehouse_reference.json'
        if reference.is_file():
            self.wref=load_json(reference)

    def __enter__(self):
        try:
            self.stack.enter_context(chassis_ownership())
            # This query checks ownership/idle. Its boolean return is the
            # legacy general-purpose grasp API enable bit, not the board's
            # motion permission. Leave that independent controller disabled.
            check_station_idle()
            self.gen=api_status('drive')['stop_generation']
            self.bus=new_servo_bus((1,2,3,4,5))
            self.bus.open()
            self.stack.callback(self.bus.close)
            self.bounds={i:(self.bus.read2(i,9),self.bus.read2(i,11)) for i in range(1,6)}
            self.executor=Executor(self.cfg,self.model,self.cancel,lambda *_:None,image)
            self.executor.bus=self.bus
            self.executor.bounds=self.bounds
            self.cam=CameraMotion(cancel=self.cancel,emit=lambda *_:None)
            self.cam.bus,self.cam.bounds=self.bus,self.bounds
            q=self.q()
            if self.resume is not None:
                if self.resume.get('held_proof'):
                    self.attach_held_proof(q,self.resume['held_proof'])
                elif self.resume.get('third_bay'):
                    self.resume_third_bay(q,self.resume)
                elif self.resume.get('zone2_floor'):
                    self.resume_zone2_floor(q,self.resume['zone2_floor'])
                elif self.resume.get('far_retracted'):
                    self.resume_far_retracted(q,self.resume)
                elif self.resume.get('far_lifted'):
                    self.resume_far_lifted(q,self.resume)
                elif self.resume.get('far_retry'):
                    x,z=tip(self.model,q[1:3])
                    if not (960<=q[0]<=975 and 612<=q[4]<=626 and 177.<=x<=197. and
                            39.<=z<=52. and 396<=q[3]<=409 and self.bus.read2(4,42)==392):
                        raise Stop('RESUME_POSE','첫 집기 확인에서 멈춘 창고 자세와 일치하지 않습니다.')
                    self.held=dict(tick=q[3],source='warehouse',far_pick=True)
                    self.guard(force=True)
                    self.check_hold()
                elif self.resume.get('far_approach'):
                    x,z=tip(self.model,q[1:3])
                    if not (960<=q[0]<=975 and 612<=q[4]<=626 and 178.<=x<=197. and
                            33.<=z<=59. and 465<=q[3]<=488):
                        raise Stop('RESUME_POSE','창고 안쪽 큐브 앞의 열린 집게 자세가 아닙니다.')
                    self.guard(force=True)
                elif self.resume.get('held_depth_seat') or self.resume.get('held_depth_lifted'):
                    x,z=tip(self.model,q[1:3])
                    low,high=(65.,74.) if self.resume.get('held_depth_lifted') else (57.,65.)
                    if not (66<=q[0]<=72 and 620<=q[4]<=628 and 141.<=x<=151. and low<=z<=high and
                            396<=q[3]<=410 and self.bus.read2(4,42)==392):
                        raise Stop('RESUME_POSE','윗 큐브를 잡은 2층 미세 이동 자세가 아닙니다.')
                    self.region=Slot(1,2)
                    self.held=dict(tick=q[3],source=Slot(1,2))
                    self.guard(force=True)
                    self.check_hold()
                elif self.resume.get('empty_stack_hover') or self.resume.get('empty_stack_seat'):
                    x,z=tip(self.model,q[1:3])
                    seat=self.resume.get('empty_stack_seat')
                    pose=(66<=q[0]<=72 and 141.<=x<=149. and 57.<=z<=63. and q[3]>=470) if seat else (
                          63<=q[0]<=68 and 124.<=x<=166. and 87.<=z<=130. and q[3]>=474)
                    if not (pose and 620<=q[4]<=628):
                        raise Stop('RESUME_POSE','빈 집게가 2층 위의 확인된 접근 구간에 있지 않습니다.')
                    self.region=Slot(1,2)
                    self.guard(force=True)
                elif self.resume.get('stack_hover') or self.resume.get('stack_release'):
                    self.resume_stack_hover(q,self.resume)
                elif self.resume.get('stack_bay'):
                    self.resume_stack_bay(q,self.resume)
                elif self.resume.get('stack_raise'):
                    self.resume_stack_raise(q,self.resume)
                elif self.resume.get('stack_short'):
                    self.resume_stack_short(q,self.resume)
                elif self.resume.get('single_lift'):
                    self.resume_single_lift(q,self.resume)
                else:
                    self.resume_first_near(q,self.resume)
                return self
            self.begin_new_run(q)
            return self
        except BaseException:
            self.shutdown()
            raise

    def begin_new_run(self,q):
        q=self.prepare_start_pose(q)
        if (getattr(self,'resume_loading_board',False) or getattr(self,'resume_open_seat',None)
                or getattr(self,'resume_loaded_transport_checked',False)):
            return
        fresh_item,a=image()
        if self.startup_has_cargo(a,q):
            raise Stop('START_NOT_EMPTY','시작 자세에 든 물체가 없는지 확인하지 못했습니다.')
        self.sequence=fresh_item['frame_id']
        self.activate_holds(q)
        self.guard(force=True)
        self.emit('preparing_travel',pose=q)
        self.to_high(startup=True)

    def startup_has_cargo(self,frame,q):
        return self.travel_ready(q) and vis.cargo(frame,high=True) is not None

    def prepare_start_pose(self,q):
        self.validate_start_pose(q)
        return q

    def validate_start_pose(self,q):
        if not 465<=q[3]<=490 or not 464<=self.bus.read2(4,42)<=490:
            raise Stop('START_JAW','시작 전에 빈 집게가 열린 것을 확인해야 합니다.')
        x,z=tip(self.model,q[1:3])
        if not (self.travel_ready(q) or self.empty_ready_at_height(q) or
                (959<=q[0]<=975 and 610<=q[4]<=628 and
                 ((850<=q[1]<=972 and 550<=q[2]<=742) or
                  (594<=q[1]<850 and 342<=q[2]<600 and 105<=x<=198 and 55<=z<=132)))):
            raise Stop('START_POSE','확인된 높은 시작 자세나 창고 쪽 빈 팔 자세가 아닙니다.')

    def __exit__(self,*unused):
        self.shutdown()

    def shutdown(self):
        try:
            if self.drive is not None:
                self.drive.stop()
        finally:
            try:
                # Do not replace the regulated jaw goal with encoder position
                # while a verified or possibly suspended load is still held.
                self.freeze(self.used-{4} if self.held is not None else self.used)
            finally:
                self.used.clear()
                self.stack.close()
                self.bus=None

    def q(self):
        return tuple(self.bus.read2(i,56) for i in range(1,6))

    def activate_holds(self, measured):
        '''After a power cycle, enable hold at present feedback, not a saved goal.'''
        for i in range(1,6):
            d=api_status('drive')
            if self.cancel.is_set() or d['stop_generation']!=self.gen or d['running'] or d['armed']:
                raise InterruptedError('정지 요청 또는 다른 주행 제어가 감지됐습니다.')
            actual=self.bus.read2(i,56)
            torque=self.bus.read1(i,40)
            if abs(actual-measured[i-1])>3 or torque not in (0,1) or self.bus.read1(i,65):
                raise Stop('START_SERVO','재부팅 직후 관절 상태를 확인하지 못했습니다.')
            if torque==0:
                self.write(i,actual)
                self.bus.write1(i,40,1)

    def _drive_status_or_recheck(self):
        """A delayed local GET can be retried only with motion held still."""
        def timed_out(error):
            cause=error.reason if isinstance(error,URLError) else error
            return isinstance(cause,(TimeoutError,SocketTimeout))
        try:
            return transfer_drive_status(),None
        except OSError as error:
            if not timed_out(error):
                raise

        pose=self.q()
        # Leave the grip goal intact. Any interrupted arm leg must leave its
        # caller's old trajectory before another move can be planned.
        axes=(1,2,3,5) if self.held is not None else (1,2,3,4,5)
        moving={i for i in axes if abs(self.bus.read2(i,42)-pose[i-1])>3}
        if moving:
            self.freeze(moving)
        if self.drive is not None:
            self.drive.stop()
        paused_pose=self.q() if moving else pose
        self.emit('drive_status_timeout',endpoint=DRIVE_STATUS_ENDPOINT,pose=paused_pose,
                  moving_axes=sorted(moving),request=1,timeout_s=DRIVE_STATUS_TIMEOUT_S)
        for attempt,delay in enumerate((.10,.22),1):
            if self.cancel.wait(delay) or time.monotonic()>=self.deadline:
                raise InterruptedError('주행 상태를 다시 확인하는 중 취소됐습니다.')
            try:
                reply=transfer_drive_status()
            except OSError as error:
                if not timed_out(error):
                    raise
                self.emit('drive_status_retry_timeout',endpoint=DRIVE_STATUS_ENDPOINT,
                          request=attempt+1,timeout_s=DRIVE_STATUS_TIMEOUT_S)
                continue
            # The caller still checks the stop generation and ownership.
            feedback=self.q()
            if (max(abs(a-b) for a,b in zip(feedback,paused_pose))>3 or
                    any(abs(self.bus.read2(i,42)-feedback[i-1])>3 for i in moving)):
                self.freeze(set(axes)&self.used)
                raise Stop('DRIVE_STATUS_POSE_CHANGED','주행 상태를 다시 읽는 동안 관절 위치가 달라졌습니다.')
            self.emit('drive_status_recovered',endpoint=DRIVE_STATUS_ENDPOINT,attempt=attempt)
            return reply,(dict(pose=feedback,moving_axes=sorted(moving),request=attempt+1) if moving else None)
        raise Stop('DRIVE_STATUS_TIMEOUT','멈춘 상태에서 두 번 더 조회했지만 주행 상태가 응답하지 않았습니다.',
                   details=dict(requests=3,timeout_s=DRIVE_STATUS_TIMEOUT_S,pose=paused_pose,moving_axes=sorted(moving)))

    def _observe_joint_load(self,axis):
        value=self.bus.read2(axis,60)&1023
        threshold=LOAD[axis-1]
        if threshold is not None and value>threshold:
            if axis not in self._load_warnings:
                self._load_warnings.add(axis)
                self.emit('joint_load_advisory',axis=axis,load_raw=value,
                          warning_threshold=threshold,excess=value-threshold)
        else:
            self._load_warnings.discard(axis)
        return value

    def _check_joint_feedback(self,axis):
        status=self.bus.read1(axis,65)
        torque=self.bus.read1(axis,40)
        samples=[status]
        if status!=0 and torque==1:
            # No new setpoint until two fresh reads clear an isolated spike.
            for _ in range(2):
                if self.cancel.is_set() or time.monotonic()>=self.deadline:
                    raise InterruptedError('관절 상태 재확인 중 취소 또는 시간 초과.')
                samples.append(self.bus.read1(axis,65))
                torque=self.bus.read1(axis,40)
                if torque!=1 or samples[-1]!=0:
                    break
        if torque!=1:
            raise Stop('SERVO_FEEDBACK','관절 {} 구동 상태 이상 (주소 40). 현재 {}, 정상 1.'.format(axis,torque),
                       details=dict(stop_condition='servo_torque_enable',axis=axis,register=40,
                                    actual=torque,expected=1,status_samples=samples))
        if status!=0:
            if samples[-2:]!=[0,0]:
                raise Stop('SERVO_FEEDBACK','관절 {} 상태값 이상 (주소 65). 측정 {}, 정상 0 연속 2회 필요.'.format(axis,samples),
                           details=dict(stop_condition='servo_status',axis=axis,register=65,actual=samples[-1],
                                        expected=0,status_samples=samples,required_consecutive=2))
            self.emit('joint_status_recovered',axis=axis,register=65,status_samples=samples,torque=torque)

    def guard(self,force=False,health=()):
        if self.cancel.is_set() or time.monotonic()>=self.deadline:
            raise InterruptedError('취소됐거나 실행 시간 한도를 넘겼습니다.')
        now=time.monotonic()
        paused=None
        if force or now-self.last_guard>.37:
            d,paused=self._drive_status_or_recheck()
            if self.cancel.is_set() or time.monotonic()>=self.deadline:
                raise InterruptedError('취소됐거나 실행 시간 한도를 넘겼습니다.')
            self.last_guard=time.monotonic()
            if (d.get('stop_generation')!=self.gen or d.get('running') or d.get('armed')
                    or d.get('stop_confirmed') is not True):
                raise InterruptedError('관제 정지 또는 다른 주행 명령이 감지됐습니다.')
            health=(1,2,3,4,5)
        for i in health:
            self._check_joint_feedback(i)
            if i!=4:
                self._observe_joint_load(i)
        if paused is not None:
            raise Stop('DRIVE_STATUS_MOTION_PAUSED','주행 상태 응답은 복구됐고, 기존 팔 경로는 중단했습니다.',
                       details=paused)
        return self.q()

    def freeze(self,axes):
        if self.bus is None:
            return
        for i in sorted(axes):
            try:
                self.bus.write2(i,42,self.bus.read2(i,56))
            except Exception as e:
                self.emit('hold_unconfirmed', axis=i, reason=str(e))

    def write(self,i,g):
        if i==1:
            g=pan_goal(g)
        if not self.bounds[i][0]<=g<=self.bounds[i][1]:
            raise Stop('SERVO_LIMIT','설치된 관절 범위를 벗어나는 명령입니다.')
        self.used.add(i)
        self.bus.write2(i,42,int(g))
        if self.bus.read2(i,42)!=g and self.bus.read2(i,42)!=g:
            raise Stop('SERVO_GOAL','관절 명령을 확인할 수 없습니다.')

    def fresh(self,timeout=2.6):
        timeout+=FEEDBACK_GRACE_S
        end=time.monotonic()+timeout
        repeated=0
        read_errors=0
        last_frame_id=None
        while time.monotonic()<end:
            self.guard()
            try:
                f,a=image()
            except OSError:
                read_errors+=1
                self.cancel.wait(.08)
                continue
            except RuntimeError as error:
                if str(error)!='Fresh camera frame required':
                    raise
                read_errors+=1
                self.cancel.wait(.08)
                continue
            last_frame_id=f['frame_id']
            if last_frame_id>self.sequence:
                self.sequence=last_frame_id
                return f,a
            repeated+=1
            self.cancel.wait(.045)
        reason='camera_read_failed' if not repeated and read_errors else 'no_new_frame'
        message=('제한 시간 동안 카메라 영상을 읽지 못했습니다.' if reason=='camera_read_failed'
                 else '제한 시간 동안 이전보다 새 영상 번호가 들어오지 않았습니다.')
        raise Stop('STALE_CAMERA',message,details=dict(stop_condition=reason,timeout_s=timeout,
                   previous_frame_id=self.sequence,last_frame_id=last_frame_id,
                   repeated_frames=repeated,camera_read_errors=read_errors))

    def measured_view(self,phase,read,*args,**kwargs):
        """Enable the stationary fallback only for explicit measurement stages."""
        def sample(frame):
            return read(frame)
        sample.stationary_phase=phase
        return self.stable(sample,*args,**kwargs)

    def stable(self,read, tolerance=(4.,5.), timeout=3.7,*,diagnostics=None,axes=None,required_frames=3,
               accept_single=None):
        if required_frames not in (1,2,3):
            raise ValueError('A vision check needs one, two or three fresh frames.')
        timeout+=FEEDBACK_GRACE_S
        end=time.monotonic()+timeout
        tail=[]
        supplied=diagnostics is not None
        stats=diagnostics if supplied else {}
        consensus=getattr(read,'__dict__',{}).get('stationary_phase')
        picking=bool(consensus and consensus.startswith('pick_px.'))
        recent=deque(maxlen=required_frames)
        empty_search=None
        if consensus:
            stats['phase']=consensus
        stats.update(valid_frames=0,missing_frames=0,longest_valid_streak=0,
                     unstable_windows=0,required_frames=required_frames,tolerances=list(tolerance))
        rejected={}
        axes=list(axes) if axes is not None else [
            'center_x_px' if i==0 else 'bottom_y_px' if i==1 else 'axis_'+str(i)
            for i in range(len(tolerance))]
        spreads={}
        last_frame=None
        streak=0
        while time.monotonic()<end:
            f,a=self.fresh()
            last_frame=f.get('frame_id') if isinstance(f,dict) else None
            with collect_control_rejections() as predicates:
                v=read(a)
            # Each stable() call starts after a stop. Never carry boxes across
            # a motor command, camera change or a long gap in fresh images.
            if picking:
                now=time.monotonic()
                while recent and now-recent[0][0]>.75:
                    recent.popleft()
                # A pair of empty (0,0) observations is not a stable cube.
                # Spend the existing rescan window looking for a real candidate.
                if consensus=='pick_px.search' and v is not None and v.get('target') is None:
                    empty_search=(f,a,v)
                    v=None
                if v is not None:
                    box=_pick_box(v)
                    prior=_pick_box(recent[-1][1][2]) if recent else None
                    if box and prior and any(box.get(k)!=prior.get(k) for k in ('color','track_id')):
                        tail=[]
                        recent.clear()
                        streak=0
                    if not box or box.get('unresolved'):
                        recent.clear()
                    else:
                        recent.append((now,(f,a,v)))
            if v is None:
                # Immediately after a change of camera angle the view may still
                # be settling. Require fresh consecutive matches in that view.
                if consensus in ('pick_px.near','pick_px.pan','pick_px.face','pick_px.overview'):
                    recent.clear()
                tail=[]
                streak=0
                stats['missing_frames']+=1
                for branch,trace in predicates.items():
                    if branch in rejected or len(rejected)<24:
                        record=rejected.setdefault(branch,{'count':0})
                        record.update(count=record['count']+1,frame_id=last_frame,**trace)
                if supplied:
                    stats['_rejected_frame']=f
                continue
            streak+=1
            stats['valid_frames']+=1
            stats['longest_valid_streak']=max(streak,stats['longest_valid_streak'])
            if accept_single is not None and accept_single(v):
                return f,a,v
            tail.append((f,a,v))
            if picking and required_frames>=2 and len(recent)==required_frames:
                samples=[pair for _,pair in recent]
                selected,report=_pick_observation(samples,tolerance)
                if selected is not None:
                    if len(tail)>=required_frames and np.all(np.asarray(report['spread'])<=tolerance):
                        return tail[-1]
                    self.emit('stationary_view_recovered',phase=consensus,original_limits=list(tolerance),
                              skipped_frames=stats['missing_frames'],**report)
                    return selected
                stats['consensus_rejection']=report
            if len(tail)<required_frames:
                continue
            tail=tail[-5:] if consensus else tail[-required_frames:]
            nums=np.asarray([_measurement_coordinates(v) for _,_,v in tail[-required_frames:]])
            spread=np.ptp(nums,axis=0)
            if np.all(spread<=tolerance):
                return tail[-1]
            if consensus and len(tail)==5:
                selected,report=_stationary_consensus(tail,tolerance,consensus)
                if selected is not None:
                    self.emit('stationary_view_recovered',phase=consensus,
                              original_limits=list(tolerance),**report)
                    return selected
                stats['consensus_rejection']=report
            stats['unstable_windows']+=1
            stats['last_window_spread']=spread.tolist()
            stats['last_window_exceeded_axes']=np.flatnonzero(spread>tolerance).tolist()
            limits=np.broadcast_to(tolerance,spread.shape)
            for i in stats['last_window_exceeded_axes']:
                axis=axes[i] if i<len(axes) else 'axis_'+str(i)
                record=spreads.setdefault(axis,{'count':0})
                record.update(count=record['count']+1,spread=float(spread[i]),limit=float(limits[i]),
                              values=nums[:,i].tolist())
            if supplied:
                stats['_rejected_frame']=f
        if empty_search is not None and not stats['valid_frames']:
            self.emit('warehouse_rescan_empty',frames=stats['missing_frames'],seen=empty_search[2].get('seen'),
                      last_frame_id=last_frame,timeout_s=timeout)
            return empty_search
        streak_reason=('no_two_consecutive_measurements' if required_frames==2 else
                       'no_three_consecutive_measurements')
        stats['reason']=('no_valid_measurement' if stats['valid_frames']==0 else
                         streak_reason if stats['longest_valid_streak']<required_frames else
                         'measurement_spread_above_tolerance')
        detail=dict((k,v) for k,v in stats.items() if not k.startswith('_'))
        detail.update(observer=getattr(read,'__qualname__',type(read).__name__),
                      timeout_s=timeout,last_frame_id=last_frame,axes=axes,
                      spread_failures=spreads,rejected_guards=rejected)
        messages=dict(no_valid_measurement='제한 시간 동안 측정 조건을 통과한 영상이 없었습니다.',
                      no_two_consecutive_measurements='측정 조건을 통과한 새 영상이 두 장 연속으로 모이지 않았습니다.',
                      no_three_consecutive_measurements='측정 조건을 통과한 새 영상이 세 장 연속으로 모이지 않았습니다.',
                      measurement_spread_above_tolerance='연속 영상의 측정값 차이가 허용 범위를 넘었습니다.')
        raise Stop('VISION_UNSTABLE',messages[stats['reason']],
                   details=dict(vision_window=detail))

    def capture(self,name,f):
        p=self.evidence.with_name(self.evidence.name+'-'+name+'.jpg')
        p.write_bytes(base64.b64decode(f['jpeg']))
        return str(p)

    def note_cargo_tilt(self,edge,phase,former_limit=7.):
        # Keep the actual image angle. Only log once per phase per carried cube.
        if edge is None or abs(edge['tilt'])<=former_limit:
            return
        if self.held is not None:
            logged=self.held.setdefault('tilt_logged_phases',[])
            if phase in logged:
                return
            logged.append(phase)
        self.emit('cargo_tilt_observed',phase=phase,tilt_deg=float(edge['tilt']),
                  previous_limit_deg=former_limit,action='continue')

    def transport_cube_edge(self):
        item,frame=self.fresh()
        diagnostics={}
        edge=vis.transport_cube_edge(frame,diagnostics=diagnostics)
        if edge is not None:
            return edge
        self.emit('transport_cube_edge_unverified',pose=self.q(),
                  image=self.capture('transport-edge-unverified',item),failed_condition=diagnostics)
        cause=diagnostics.get('reason','cargo_edge_not_verified')
        raise Stop('CARGO_ATTITUDE',CARGO_REJECTION_LABELS[cause],
                   details=dict(phase='transport_edge',failed_condition=diagnostics))

    def cargo_vision_stop(self,phase,error,rejections):
        window=getattr(error,'details',{}).get('vision_window',{})
        reason=window.get('reason','vision_unstable')
        primary=max(rejections,key=lambda name:rejections[name]['count']) if rejections else None
        spreads=window.get('spread_failures',{})
        if reason=='measurement_spread_above_tolerance' and spreads:
            metrics=', '.join('{} 차이 {:.2f}{}, 허용 {:.2f}{}'.format(
                TRANSPORT_VIEW_AXIS_LABELS.get(axis,axis),stats['spread'],unit,stats['limit'],unit)
                for axis,stats in spreads.items() for unit in ('°' if axis=='tilt_deg' else 'px',))
            message='연속 영상의 측정값 차이가 허용 범위를 넘었습니다. '+metrics
        elif primary is not None:
            message=CARGO_REJECTION_LABELS[primary]
            if primary=='cargo_pose_drift':
                axes=rejections[primary]['last']['exceeded_axes']
                readings=' / '.join('{} 기준 {}눈금, 현재 {}눈금, 차이 {}눈금, 허용 {}눈금'.format(
                    TRANSPORT_POSE_AXIS_LABELS.get(axis,axis),state['reference'],state['actual'],
                    abs(state['delta']),state['limit_ticks']) for axis,state in axes.items())
                message+=' '+readings
            if len(rejections)>1:
                message='영상 확인에서 가장 자주 실패한 조건은 다음과 같습니다. '+message
        else:
            message='허용 시간 안에 큐브를 확인한 영상이 세 장 연속으로 모이지 않았습니다.'
        detail=dict(phase=phase,stop_condition=reason,most_frequent_rejection=primary,
                    rejections=rejections,vision_window=window,message=message)
        self.emit('cargo_vision_window_failed',**detail)
        return Stop('CARGO_ATTITUDE',message,details=detail)

    def stationary_transport_feedback(self,actual,command,fixed,*,measure_edge=False):
        boxes=[]
        for _ in range(2):
            self.check_hold()
            # During warehouse lift, re-read the joints and motor commands
            # even when the cube edge is out of frame.
            if not self._encoder_lift:
                box=self.transport_cube_edge() if measure_edge else self.ensure_visible(high=False)
                if box is None:
                    return None
                boxes.append(box)
            p=self.guard(force=True)
            if (max(abs(p[j]-fixed[k]) for k,j in enumerate((0,3,4)))>3
                    or max(abs(v-w) for v,w in zip(p[1:3],actual))>2):
                return None
        if boxes and any(key not in boxes[1] or abs(boxes[0][key]-boxes[1][key])>4
               for key in boxes[0] if key in ('cx','bottom','tilt')):
            return None
        if any(abs(self.bus.read2(j+2,42)-c)>2 for j,c in enumerate(command)):
            return None
        return p[1:3],(boxes[-1] if boxes else None)

    def transport_endpoint_trim(self,start,end,actual,command,fixed,*,shoulder_limit=12):
        """Estimate steady servo under-travel from a stationary, held cube."""
        if command is None or abs(actual[0]-end[0])>shoulder_limit or abs(actual[1]-end[1])>12:
            return None
        feedback=self.stationary_transport_feedback(actual,command,fixed)
        if feedback is None:
            return None
        measured,_=feedback
        offset=[]
        for s,g,v,c in zip(start,end,measured,command):
            sign=int(np.sign(g-s))
            offset.append(min(10,max(0,(c-v)*sign)) if (g-v)*sign>0 else 0)
        return (measured,tuple(offset)) if any(offset) else None

    def arm(self,end,radial=(106.,182.),vertical=(31.,132.),gripped=False,*,distance_context=None,visual_replan=False,**options):
        """Replan recoverable API motion from feedback, never from the old command."""
        end=tuple(end)
        if (not gripped and self.held is None and options.get('empty_recovery')
                and end==tuple(self.p['high']) and options.get('monitor') is None):
            def path_mm(start,goal):
                return (tip(self.model,p) for p in arm_tick_path(start,goal))
            clear_startup_camera(self,end,radial,vertical,path_mm)
        if not getattr(self,'replan_distance_errors',False):
            return self._arm_leg(end,radial,vertical,gripped,**options)
        origin=self.q()
        if (not gripped and options.get('empty_recovery') and end==tuple(self.p['high'])
                and self.held is None and 'finish_at_feedback' not in options):
            options['finish_at_feedback']=self.empty_ready_at_height
        try:
            return self._arm_leg(end,radial,vertical,gripped,**options)
        except Stop as error:
            # The caller owns the camera and same-cube reference. A frozen
            # correction needs a new measurement before another command.
            if (options.get('pad_trim') is not None or options.get('carry_lane') is not None
                    or (visual_replan and error.code in ('ARM_STALLED','ARM_DEADLINE'))):
                raise
            kind=getattr(error,'details',{}).get('stop_condition')
            if not (error.code in ('ARM_STALLED','ARM_DEADLINE') or
                    error.code=='ARM_TRACKING' and kind in ('arm_workspace','arm_joint_progress') or
                    error.code=='ARM_PATH' and kind=='arm_path_precheck'):
                raise
            q=self.guard(force=True)
            if max(abs(q[j]-origin[j]) for j in (0,3,4))>2:
                raise
            x,z=tip(self.model,q[1:3])
            nx,nz=tip(self.model,end)
            limits=radial
            goal=end
            if not radial[0]<=x<=radial[1] or not vertical[0]<=z<=vertical[1]:
                # An open-jaw reach may have a narrow local tracking band
                # inside the wider, already verified warehouse corridor.
                # Replan only inward recoil, never a floor or wall breach.
                drift=radial[0]-x
                if (gripped or self.held is not None or self.region!='warehouse' or
                        distance_context is None or kind!='arm_workspace' or
                        not 0.<drift<=1.0 or not vertical[0]<=z<=vertical[1] or
                        not max(distance_context['outer_radial'][0],distance_context.get('recoil_floor_mm',-math.inf))<=x
                        or not radial[0]<nx<=radial[1] or
                        not 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
                    raise
                # Use the floor and far-side bounds of the original leg.
                # Advance a small step at the measured height with both axes.
                limits=(max(distance_context['outer_radial'][0],distance_context.get('recoil_floor_mm',-math.inf),x-1.25),radial[1])
                nx=min(nx,x+2.4)
                nz=z
                goal=solve(self.model,nx,nz,q[1:3])
                options=dict(contact_precision=True,warehouse_midface_trim=True,level_reach=True)
            if distance_context is not None and not distance_context['confirm'](q):
                raise
            self.recheck_arm_distance_context(q,gripped)
            if max(abs(a-b) for a,b in zip(self.q(),q))>2:
                raise
            if (kind=='arm_path_precheck' or limits!=radial):
                goal=closest_open_arm_goal(self.model,q[1:3],goal,(nx,nz),limits,vertical,self.bounds)
                if goal is None or max(abs(a-b) for a,b in zip(tip(self.model,goal),(nx,nz)))>1.5:
                    raise
            if goal==q[1:3] and not self.travel_ready(q,gripped):
                if options.get('firm_proof') and goal==end:
                    self.emit('warehouse_firm_proof_target_reached',pose=q,target=goal,remaining_height_mm=nz-z)
                    return q[1:3]
                raise
            if options.get('firm_proof') and goal==end and kind!='arm_path_precheck':
                options['firm_proof_retry']=True
            self.emit('arm_distance_replanned',reason=error.code,stop_condition=kind,pose=q,target=goal,
                      measured_mm=(x,z),target_mm=tip(self.model,goal),radial=limits,vertical=vertical)
            return self._arm_leg(goal,limits,vertical,gripped,**options)

    def recheck_arm_distance_context(self,q,gripped):
        if gripped:
            self.check_hold()
            self.ensure_visible(high=False)

    def check_transport_recovery_attitude(self,edge,reference,fixed,pose,*,phase,report_shift):
        """Horizontal image motion is not evidence of rotation during retraction."""
        tilt_delta=abs(edge['tilt']-reference['tilt'])
        shift=abs(edge['cx']-reference['cx'])
        if tilt_delta>TRANSPORT_RECOVERY_TILT_DELTA_LIMIT_DEG:
            self.note_cargo_tilt(dict(tilt=tilt_delta),phase+'_delta',TRANSPORT_RECOVERY_TILT_DELTA_LIMIT_DEG)
        if report_shift and fixed[2]==reference['camera_tick'] and shift>22.:
            # Perspective can move the center of the detected face even at
            # fixed camera pitch. Keep it as an observation, not a stop.
            self.emit('transport_recovery_lateral_shift_observed',phase=phase,pose=pose,
                      center_x_px=round(edge['cx'],2),reference_x_px=round(reference['cx'],2),
                      center_shift_px=round(shift,2),old_stop_px=22.,
                      tilt_delta_deg=round(tilt_delta,2),tilt_limit_deg=TRANSPORT_RECOVERY_TILT_DELTA_LIMIT_DEG)
            return True
        return False

    def _warehouse_lift_goal(self,goals,pose):
        """A sent setpoint is not a position measurement. The caller samples both encoders next."""
        try:
            self.executor.grouped_arm_goal(goals)
        except RuntimeError as error:
            hold=self.held or {}
            if (str(error)!='Goal register was not confirmed' or self.region!='warehouse'
                    or hold.get('source')!='warehouse' or not hold.get('continuous_transfer_route')
                    or not hold.get('warehouse_lift_pending') or not hold.get('close_confirmed')):
                raise
            self.emit('warehouse_lift_goal_echo_missed',requested=(goals[2],goals[3]),
                      measured_before=pose[1:3],target=tuple(self.p['high']),action='replan_from_encoders')
            return False
        return True

    def _arm_leg(self,end,radial=(106.,182.),vertical=(31.,132.),gripped=False,
            empty_recovery=False,seat_raise=False,seat_precision=False,warehouse_raise=False,
            monitor=None,far_proof=False,angled_warehouse_lift=False,proof_raise=False,
            floor_pick_entry=False,contact_precision=False,transport_raise=False,level_reach=False,
            before_travel_height=False,startup_waypoint=False,warehouse_approach_waypoint=False,warehouse_midface_trim=False,
            loaded_entry=False,loaded_entry_redrive=False,firm_proof=False,firm_proof_retry=False,warehouse_loaded_bridge=False,
            finish_at_feedback=None,observe_cargo=None,warehouse_pick_descent=False,grip_offset=False,
            offset_near=False,offset_fits=None,pad_trim=None,carry_lane=None,
            seat_tolerance=SEAT_POSITION_TOLERANCE_MM,seat_tick_limit=None):
        """Overlapping joint setpoints with checked asynchronous lead and measured completion."""
        from arm_limits import clip_arm_goal
        q0=self.guard(force=True)
        start=q0[1:3]
        end=tuple(end)
        if carry_lane is not None:
            if not (gripped and warehouse_raise and transport_raise and before_travel_height
                    and self.held and self.held.get('close_confirmed')
                    and ((self.held.get('continuous_transfer_route') and self.held.get('warehouse_lift_pending'))
                         or (self.held.get('lift_proven') and getattr(self,'continuous_warehouse_transfer',False)
                             and not self.held.get('angled_pick') and not self.held.get('alternate_face_pick')))
                    and self.held.get('source')=='warehouse' and self.region=='warehouse'
                    and 929<=q0[0]<=WAREHOUSE_CARRY_PAN_MAX and 611<=q0[4]<=646
                    and end==tuple(self.p['high']) and carry_lane in (124.,141.)
                    and vertical[0]>=WAREHOUSE_DIRECT_RISE_MIN_MM):
                raise Stop('ARM_PATH','회전 높이까지 연속 상승할 시작 자세나 파지 기록이 맞지 않습니다.',
                           details=dict(pose=q0,target=end,inner_radius=carry_lane,vertical=vertical))
        if pad_trim is not None:
            # A prechecked pad adjustment must not get the general arm
            # controller's extra lead beyond its endpoint.
            if (gripped or self.held is not None or self.region!='warehouse' or not contact_precision
                    or not self.at_warehouse_pick_pan(q0[0]) or not 466<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
                raise Stop('ARM_PATH','집기 직전 하강 경로가 확인한 범위를 벗어났습니다.',
                           details=dict(pose=q0,target=end,radial=radial,vertical=vertical))
            if (max(abs(a-b) for a,b in zip(start,end))>12
                    or not all(pad_trim(p) for p in arm_tick_path(start,end))):
                raise Stop('ARM_PATH','집기 직전 추가 하강 경로를 확보하지 못했습니다.',
                           details=dict(stop_condition='pad_trim_sweep',pose=q0,target=end,
                                        radial=radial,vertical=vertical))
        d=max(abs(a-b) for a,b in zip(start,end))
        open_approach=(not gripped and not contact_precision and self.held is None and self.region=='warehouse'
                       and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                       and (warehouse_approach_waypoint or warehouse_pick_descent or floor_pick_entry
                            or tip(self.model,end)[1]<tip(self.model,start)[1]))
        relaxed_trim=(warehouse_midface_trim and contact_precision and not gripped and self.held is None
                      and self.region=='warehouse' and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK)
        contact_tolerance=(OPEN_TRIM_LIMITS_MM if relaxed_trim and not grip_offset else
                           (GRIP_TRIM_AIM_MM,)*2 if relaxed_trim else (.7,.65))
        if d<=2:
            if not contact_precision:
                return start
            delta=np.abs(np.subtract(tip(self.model,start),tip(self.model,end)))
            if not relaxed_trim and np.all(delta<=contact_tolerance):
                return start
        pts=arm_tick_path(start,end)
        recovery_bounds=None
        def ok(q,extra_x=None,z_upper=None):
            try:
                x,z=tip(self.model,q)
            except ValueError:
                return False
            return ((carry_lane is None or warehouse_carry_lane(x,z,carry_lane,vertical[0]))
                    and radial[0]<=x<=(radial[1] if extra_x is None else extra_x)
                    and vertical[0]<=z<=(vertical[1] if z_upper is None else z_upper)
                    and (recovery_bounds is None or x<=recovery_bounds[0] and z>=recovery_bounds[1]))
        if firm_proof:
            proof_info=check_firm_proof(self.held,gripped,proof_raise,q0,end,tip(self.model,start),
                                        tip(self.model,end),radial,vertical,firm_proof_retry)
        bad_point=next((p for p in pts if not ok(p)),None)
        if bad_point is not None:
            try:
                bad_tip=tip(self.model,bad_point)
            except ValueError:
                bad_tip=None
            self.emit('arm_path_precheck_rejected',pose=q0,target=end,first_outside=bad_point,
                      first_outside_mm=bad_tip,radial=radial,vertical=vertical)
            raise Stop('ARM_PATH','시작 전에 팔 경로와 바닥·벽 여유를 확인하지 못했습니다.',
                       details=dict(stop_condition='arm_path_precheck',pose=q0,first_outside_mm=bad_tip))
        if (pad_trim is None and getattr(self,'synchronized_descent',False) and
                (grip_offset and relaxed_trim or
                 min(b-a for a,b in zip(start,end))>=4 and
                 tip(self.model,start)[1]-tip(self.model,end)[1]>=2.)):
            return self.arm_descent(q0,end,radial,vertical,gripped,seat_precision,monitor,
                                    floor_pick_entry=floor_pick_entry,contact_precision=contact_precision,
                                    warehouse_approach_waypoint=warehouse_approach_waypoint,
                                    contact_tolerance=contact_tolerance,warehouse_pick_descent=warehouse_pick_descent,
                                    seat_tolerance=seat_tolerance,seat_tick_limit=seat_tick_limit,grip_offset=grip_offset,
                                    offset_near=offset_near,offset_fits=offset_fits)
        # The shoulder needs a longer position lead than the elbow to move
        # against gravity. Every commanded corner is still bounded below.
        extended=not gripped and (radial[1]>200. or empty_recovery)
        if seat_raise and (not gripped or end[0]>=start[0] or vertical[0]<35.4 or
                           radial[1]>161 or tip(self.model,end)[1]<43.):
            raise Stop('ARM_PATH','추가 어깨 구동은 확인된 적재장 상승 경로에서만 사용할 수 있습니다.')
        offset_far_hold=(self.held is not None and self.held.get('source')=='warehouse' and
                         self.held.get('offset_far_pick') is True and 946<=q0[0]<=954 and
                         615<=q0[4]<=622 and 188.<=tip(self.model,start)[0]<=201. and
                         33.<=tip(self.model,start)[1]<=64.)
        far_hold=(self.held is not None and self.held.get('far_pick') and
                  (955<=q0[0]<=975 or offset_far_hold))
        start_x,start_z=tip(self.model,start)
        end_x,end_z=tip(self.model,end)
        if warehouse_loaded_bridge:
            sx,sz=tip(self.model,start)
            ex,ez=tip(self.model,end)
            if not (gripped and transport_raise and self.held is not None and
                    self.held.get('source')=='warehouse' and self.held.get('verified_shoulder_lead')
                    and self.held.get('shoulder_lead_profile')=='extended'
                    and self.held.get('warehouse_lift_pending') and self.held.get('close_confirmed')
                    and self.region=='warehouse' and 929<=q0[0]<=WAREHOUSE_CARRY_PAN_MAX and 585<=q0[4]<=646
                    and 133.<=sx<=170. and WAREHOUSE_SHOULDER_CARRY_MIN_MM<=sz<=85. and 133.<=ex<=163.
                    and ex<=sx+.8 and 52.<=ez<=89. and sz<ez and end[0]<start[0]
                    and 129.<=radial[0]<=sx<=radial[1]<=182.
                    and 35.4<=vertical[0]<=sz and vertical[1]<=94.):
                raise Stop('ARM_PATH','어깨 상승을 확인한 창고 큐브의 바깥쪽 운반 경로가 아닙니다.',
                           details=dict(pose=q0,target=end,radial=radial,vertical=vertical))
        pending_lift=bool(self.held and self.held.get('warehouse_lift_pending') and self.held.get('close_confirmed'))
        direct_warehouse_rise=(warehouse_raise and before_travel_height and gripped and transport_raise
                               and (pending_lift or carry_lane is not None) and self.held.get('source')=='warehouse'
                               and self.region=='warehouse' and 929<=q0[0]<=WAREHOUSE_CARRY_PAN_MAX
                               and 611<=q0[4]<=646 and 143.<=start_x<=175.
                               and WAREHOUSE_DIRECT_RISE_MIN_MM<=start_z<WAREHOUSE_DIRECT_RISE_MAX_MM
                               and (84.<=end_z<=89. or carry_lane is not None))
        angled_hold=(self.held is not None and self.held.get('angled_pick') and 843<=q0[0]<=858 and
                     ((613<=q0[4]<=621 and 53.<=start_z<=84.) or
                      (abs(q0[4]-self.p['marker_tilt'])<=7 and 80.<=start_z<=128.)))
        alternate_hold=(self.held is not None and self.held.get('alternate_face_pick') and
                        self.held.get('source')=='warehouse' and 732<=q0[0]<=809 and
                        ((613<=q0[4]<=623 and 42.5<=start_z<=88.) or
                         (abs(q0[4]-self.p['marker_tilt'])<=7 and 78.<=start_z<=128.)))
        early_verified_raise=(gripped and self.held is not None and (self.held.get('lift_proven') or pending_lift)
                              and self.held.get('source')=='warehouse' and 929<=q0[0]<=WAREHOUSE_CARRY_PAN_MAX
                              and 611<=q0[4]<=646 and 36.<=start_z<=65.
                              and radial[0]<=tip(self.model,start)[0]<=175.
                              and 65.<=tip(self.model,end)[1]<=69. and radial[1]<=185.
                              and vertical[0]>=35.5 and vertical[1]<=77. and end[0]<start[0])
        rise_floor=WAREHOUSE_DIRECT_RISE_MIN_MM if direct_warehouse_rise else 38.
        if warehouse_raise and not early_verified_raise and (not gripped or not (
                                925<=q0[0]<=975 or direct_warehouse_rise or angled_hold or alternate_hold) or
                                end[0]>=start[0] or vertical[0]<rise_floor or radial[1]>(205. if far_hold else 191.) or
                                tip(self.model,end)[1]<80.):
            raise Stop('ARM_PATH','창고에서 검증된 상승 구간으로만 이동할 수 있습니다.')
        if far_proof and (not gripped or not far_hold or radial[1]>(211. if offset_far_hold else 205.) or vertical[0]<31. or
                          end[0]>=start[0] or not 42.<=tip(self.model,end)[1]<=57.):
            raise Stop('ARM_PATH','창고 안쪽 집기의 확인 상승 구간이 아닙니다.')
        if angled_warehouse_lift:
            sx,sz=tip(self.model,start)
            ex,ez=tip(self.model,end)
            if not (gripped and self.held is not None and self.held.get('source')=='warehouse' and
                    843<=q0[0]<=858 and 613<=q0[4]<=621 and 174.<=sx<=186. and 42.<=sz<=54. and
                    166.<=ex<=183. and 55.<=ez<=67. and end[0]<start[0] and
                    163.<=radial[0]<=ex<=radial[1]<=191. and 41.<=vertical[0]<=sz and vertical[1]<=77.):
                raise Stop('ARM_PATH','방향을 맞춘 창고 큐브의 짧은 확인 상승 구간이 아닙니다.')
        checked_proof=(proof_raise and self.held is not None and self.held.get('checked_proof_recovery') is True)
        if proof_raise and not firm_proof:
            sx,sz=tip(self.model,start)
            ex,ez=tip(self.model,end)
            cx,cz=self.held.get('contact',(0.,0.)) if self.held is not None else (0.,0.)
            anchor_x=self.held.get('grasp_anchor_radial',cx) if self.held is not None else cx
            edge_recovery=(checked_proof and 131.5<=sx<133. and 133.<=anchor_x<=177.
                           and abs(anchor_x-sx)<=5. and -1.5<=sz-cz<=7.)
            gates=dict(warehouse=gripped and self.held is not None and self.held.get('source')=='warehouse'
                       and 929<=q0[0]<=984 and 611<=q0[4]<=646,
                       start_radius=133.<=sx<=177. or edge_recovery, start_height=27.2<=sz<=48.,
                       rise=0.<ez-sz<=14., depth=abs(ex-sx)<=5.,
                       corridor=radial[0]>=123. and radial[1]<=190. and vertical[0]>=27.2 and vertical[1]<=57.,
                       shoulder=end[0]<start[0])
            if not all(gates.values()):
                self.emit('proof_path_rejected',pose=q0,target=end,from_mm=[sx,sz],to_mm=[ex,ez],
                          failed_checks=[key for key,ok_gate in gates.items() if not ok_gate])
                raise Stop('ARM_PATH','재확인 상승은 창고에서 잡은 큐브의 짧은 상승에만 사용합니다.')
        if loaded_entry and not (gripped and self.held is not None and (self.held.get('lift_proven') or pending_lift)
                                 and self.held.get('source')=='warehouse'
                                 and 929<=q0[0]<=WAREHOUSE_CARRY_PAN_MAX and 611<=q0[4]<=646
                                 and 128.<=start_x<=(177. if pending_lift else 143.)
                                 and (29. if pending_lift else 40.)<=start_z<=60.
                                 and 0.<end_z-start_z<=13. and abs(end_x-start_x)<=5.5
                                 and radial[0]>=123. and radial[1]<=(183. if pending_lift else 165.)
                                 and (27.2 if pending_lift else 36.)<=vertical[0]<=start_z
                                 and vertical[1]<=72. and end[0]<start[0] and end[1]<start[1]):
            raise Stop('ARM_PATH','운반에 앞선 낮은 구간에서 팔 상승 범위를 확인하지 못했습니다.')
        if loaded_entry_redrive and not (transport_raise and gripped and self.held is not None and
                                         (self.held.get('lift_proven') or pending_lift) and self.held.get('source')=='warehouse'
                                         and 929<=q0[0]<=WAREHOUSE_CARRY_PAN_MAX and 611<=q0[4]<=646
                                         and 123.<=radial[0]<=start_x<=radial[1]<=(183. if pending_lift else 149.)
                                         and (27.2 if pending_lift else 38.5)<=vertical[0]<=start_z<end_z<=vertical[1]<=72.
                                         and end_z-start_z<=14. and end[0]<start[0]):
            raise Stop('ARM_PATH','측정된 창고 상승 구간에서만 어깨 재구동을 할 수 있습니다.')
        close_contact_pacing=(gripped and (bool(getattr(self,'_low_load_proof_active',False)) or checked_proof or loaded_entry or firm_proof)
                              and self.held is not None and self.held.get('source')=='warehouse'
                              and 929<=q0[0]<=WAREHOUSE_CARRY_PAN_MAX and 611<=q0[4]<=646
                              and (128. if loaded_entry else 131.5 if checked_proof else 133.)<=start_x<=205.
                              and (firm_proof or 27.2<=start_z<=48.)
                              and 0.<end_z-start_z<=18. and abs(end_x-start_x)<=6.
                              and end[0]<start[0] and end[1]<start[1])
        boost=extended or seat_raise or warehouse_loaded_bridge or warehouse_raise or far_proof or angled_warehouse_lift or proof_raise or close_contact_pacing
        if close_contact_pacing:
            origin_x,origin_z=(start_x,start_z) if loaded_entry else self.held['contact']
            radial=(max(radial[0],origin_x-6.),min(radial[1],origin_x+6.))
            vertical=(max(vertical[0],min(start_z,origin_z)-1.5),vertical[1])
            if not all(ok(p) for p in pts):
                raise Stop('ARM_PATH','짧은 확인 상승을 바닥 접촉 범위 안에서 시작할 수 없습니다.')
        if firm_proof and firm_proof_retry:
            self.emit('warehouse_firm_proof_resumed',**proof_info)
        retract=transport_raise and end_x<start_x-2. and end_z>=start_z-1. and end[0]<start[0] and end[1]<start[1]
        paced=bool((warehouse_raise or transport_raise) and gripped and self.held
                   and self.held.get('source')=='warehouse' and (self.held.get('lift_proven') or pending_lift)
                   and (end_z>start_z or retract))
        carry_entry=(paced and before_travel_height and self.region=='warehouse'
                     and end!=tuple(self.p['high']) and end_z>=80.)
        shoulder_limit=TRANSPORT_ENTRY_SHOULDER_TICKS if carry_entry else 9
        depth_limit=(STARTUP_WAYPOINT_DEPTH_LIMIT_MM if startup_waypoint and not gripped
                     and self.held is None else 2.5)
        loaded_descent=self.is_placement_descent(gripped,contact_precision,start_z,end_z)
        placement_descent=loaded_descent and not seat_precision
        if loaded_descent:
            shoulder_limit=seat_tick_limit=PLACEMENT_DESCENT_TICK_LIMIT
        elbow_limit=PLACEMENT_DESCENT_TICK_LIMIT if loaded_descent else 9
        warehouse_midrise=(paced and before_travel_height and self.region=='warehouse'
                           and 929<=q0[0]<=WAREHOUSE_CARRY_PAN_MAX and 587<=q0[4]<=606
                           and 135.<=start_x<=155. and 60.<=start_z<=73.
                           and 135.<=end_x<=155. and 84.<=end_z<=89.)
        warehouse_upper_launch=(paced and retract and end==tuple(self.p['high'])
                                and self.region=='warehouse' and pending_lift
                                and self.held.get('verified_shoulder_lead')
                                and 929<=q0[0]<=WAREHOUSE_CARRY_PAN_MAX and 583<=q0[4]<=608
                                and 133.<=start_x<=161. and 80.<=start_z<=89.)
        warehouse_direct_launch=paced and direct_warehouse_rise
        led=(29 if extended else 24 if boost or loaded_entry_redrive else 15,21)
        last_picture=-100.
        endpoint=np.asarray(tip(self.model,end))
        old={j:self.bus.read2(j,46) for j in (2,3)}
        fixed=(q0[0],q0[3],q0[4])
        now=time.monotonic()
        base_time=min(30.,6+d*.10)+FEEDBACK_GRACE_S
        deadline=now+base_time+(4. if relaxed_trim else 0.)
        last_progress=now;best=-1;last=None;index=0;stable=0;seen=False
        readback_retry=False
        echo_retry_at=None
        transport_trim=None
        recovery_edge=self.held.get('transport_edge') if paced else None
        center_shift_logged=False
        at_command=None
        near_contact_drive=close_contact_pacing and start_x<=178.
        firm_warehouse_transport=bool(gripped and self.region=='warehouse'
                                      and (carry_lane is not None or
                                           (pending_lift and self.held.get('continuous_transfer_route')))
                                      and (loaded_entry or loaded_entry_redrive or paced) and end_z>start_z)
        # A settled pick can start on either side of the calibrated bearing.
        # Keep the window anchored to the original sample, never to the last tick.
        pan_lo,pan_hi=q0[0]-3,q0[0]+3
        if firm_warehouse_transport:
            frame=self.p['warehouse_pick_frame']
            center,span=frame['pan_tick'],frame['pan_tolerance']
            if abs(q0[0]-center)<=span:
                pan_lo,pan_hi=min(pan_lo,center-span),max(pan_hi,center+span)
        lift_shift_logged=False
        shoulder_reserve_started=None
        redrive=None
        redriven=False
        sync_empty=(empty_recovery and not gripped and self.held is None and self.region=='warehouse'
                    and end==tuple(self.p['high']) and EXTENDED_EMPTY_PAN_MIN<=q0[0]<=EXTENDED_EMPTY_PAN_MAX
                    and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and 185.<start_x<=197. and 91.<start_z<=130.
                    and start[0]>end[0] and start[1]>end[1])
        sync_lift=sync_empty or bool(gripped and self.region=='warehouse' and self.held and self.held.get('close_confirmed')
                       and (firm_proof or carry_lane is not None or firm_warehouse_transport)
                       and not loaded_entry_redrive and end_z>start_z
                       and start[0]>end[0] and start[1]>end[1])
        sync_retry_at=None
        restart_sent_at=None
        restart_count=0
        try:
            rates=(80,33) if near_contact_drive else (65 if boost else 53,49)
            if pad_trim is not None:
                rates=(37,74)
            if firm_warehouse_transport:
                rates=(UPPER_REDRIVE_RATE,rates[1])
            if carry_lane is not None and not sync_lift:
                ratio=abs(end[1]-start[1])/max(1,abs(end[0]-start[0]))
                rates=(UPPER_REDRIVE_RATE,min(74,max(49,round(UPPER_REDRIVE_RATE*ratio))))
            if sync_empty:
                rates=paired_lift_rates(start,end,(EMPTY_RISE_REDRIVE_RATE,74))
            elif sync_lift:
                rates=paired_lift_rates(start,end,(80 if firm_proof else UPPER_REDRIVE_RATE,74))
            if gripped and getattr(self,'_gentle_seat',False):
                rates=paired_lift_rates(start,end,(24,25)) if sync_lift else (24,25)
            if sync_empty:
                self.emit('startup_paired_retraction',pose=q0,target=end,rates=rates,radial=radial,vertical=vertical)
            elif sync_lift or carry_lane is not None:
                self.emit('warehouse_carry_rates',pose=q0,goal=end,rates=rates,synchronized=sync_lift)
            smooth_carry=bool(sync_lift and gripped and not firm_proof and
                              (carry_lane is not None or firm_warehouse_transport))
            nominal_rates=rates
            filtered_lead=0.
            for j,speed in zip((2,3),rates):
                self.bus.write2(j,46,speed)
            while time.monotonic()<deadline:
                restart_due=(sync_lift and last is not None and time.monotonic()-last_progress>=.75
                             and (sync_retry_at is None or last_progress>sync_retry_at or
                                  restart_count<2 and time.monotonic()-sync_retry_at>=.85))
                p=self.guard(health=(2,3)) if redrive is not None or restart_due else self.guard()
                if monitor is not None:
                    monitor(p)
                a=p[1:3]
                # The loaded rise already checks jaw width against the actual
                # contact and closed goal below. Don't reject it a second time
                # against a transient reading at the start of the ascent.
                changed={}
                if not pan_lo<=p[0]<=pan_hi:
                    changed['pan']=(p[0],pan_lo,pan_hi)
                if not firm_warehouse_transport and abs(p[3]-fixed[1])>3:
                    changed['jaw']=(p[3],fixed[1]-3,fixed[1]+3)
                if abs(p[4]-fixed[2])>3:
                    changed['tilt']=(p[4],fixed[2]-3,fixed[2]+3)
                if changed or not ok(a):
                    self.emit('arm_tracking_stop',actual=p,start=start,target=end,
                              fixed=fixed,radial=radial,vertical=vertical,command=last,failed_axes=changed)
                    labels={'pan':'회전축','jaw':'집게','tilt':'카메라 기울기'}
                    reason=' / '.join('{} {}눈금, 허용 {}~{}눈금'.format(labels[k],*v)
                                      for k,v in changed.items()) or '팔이 확인한 이동 경로를 벗어났습니다.'
                    raise Stop('ARM_TRACKING',reason,
                               details=dict(stop_condition='fixed_pose_changed' if changed else 'arm_workspace',
                                            pose=p,failed_axes=changed,radial=radial,vertical=vertical))
                if firm_warehouse_transport:
                    if not lift_shift_logged and max(abs(p[j]-q0[j]) for j in (0,3))>3:
                        self.emit('warehouse_lift_settling',pose=p,start=q0,pan_limits=(pan_lo,pan_hi),
                                  pan_delta=p[0]-q0[0],jaw_delta=p[3]-q0[3],target=end)
                        lift_shift_logged=True
                    fixed=(p[0],p[3],fixed[2])
                if redrive is not None:
                    measured,original_height,redrive_start=redrive
                    gain=tip(self.model,a)[1]-original_height
                    elapsed=time.monotonic()-redrive_start
                    latch=self.bus.read2(4,42)
                    jaw_load=self.bus.read2(4,60)&1023
                    if (abs(a[1]-measured[2])>2 or not 465<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                            or not 464<=latch<=vis.WAREHOUSE_MAX_OPEN_TICK or gain< -1.5):
                        raise Stop('ARM_TRACKING','준비 상승 재구동 중 빈 집게 또는 고정한 팔꿈치 위치가 달라졌습니다.',
                                   details=dict(stop_condition='empty_rise_redrive_tracking',pose=p,start=measured,
                                                gain_mm=gain,jaw_goal=latch,jaw_load=jaw_load,elbow_limit_ticks=2))
                    if gain>=4. or elapsed>=ARM_PROGRESS_LIMIT_S and gain>=1.:
                        self.freeze((2,3))
                        self.bus.write2(2,46,rates[0])
                        self.emit('empty_warehouse_rise_redrive_verified',pose=p,gain_mm=round(gain,2),target=end)
                        redrive=None
                        last=None
                        last_progress=time.monotonic()
                        deadline=max(deadline,last_progress+ARM_PROGRESS_LIMIT_S)
                        continue
                    if elapsed>=ARM_PROGRESS_LIMIT_S:
                        raise Stop('ARM_STALLED','어깨를 더 구동했지만 빈 팔이 충분히 올라가지 않았습니다.',
                                   details=dict(stop_condition='empty_rise_redrive_no_progress',pose=p,start=measured,
                                                gain_mm=gain,minimum_gain_mm=1.,seconds_limit=ARM_PROGRESS_LIMIT_S,
                                                target=end,last_command=last,shoulder_rate=EMPTY_RISE_REDRIVE_RATE))
                    self.cancel.wait(.043)
                    continue
                if gripped:
                    self.check_hold()
                    # The low camera angle loses the cargo during the arc.
                    # Keep checking encoders and grip on every cycle, then
                    # point the camera at the high pose before allowing pan.
                    watch_cargo=not self._encoder_lift and carry_lane is None
                    if watch_cargo and recovery_edge is not None:
                        if time.monotonic()-last_picture>.15 or stable:
                            edge=self.transport_cube_edge()
                            center_shift_logged=(self.check_transport_recovery_attitude(
                                edge,recovery_edge,fixed,p,phase='transport_retraction',
                                report_shift=not center_shift_logged) or center_shift_logged)
                            if observe_cargo is not None:
                                observe_cargo(p,edge)
                            last_picture=time.monotonic()
                    elif watch_cargo and time.monotonic()-last_picture>.48:
                        seen_cargo=self.ensure_visible(high=False)
                        if observe_cargo is not None:
                            observe_cargo(p,seen_cargo)
                        last_picture=time.monotonic()
                search=range(len(pts)) if paced else range(max(0,index-8),min(len(pts),index+36))
                index=min(search,
                          key=lambda k:sum((pts[k][j]-a[j])**2 for j in (0,1)))
                if max(abs(pts[index][j]-a[j]) for j in (0,1))>(26 if boost else 20):
                    self.emit('arm_tracking_stop',actual=p,start=start,target=end,
                              waypoint=pts[index],command=last,transport_pacing=paced)
                    raise Stop('ARM_TRACKING','어깨와 팔꿈치가 함께 이동하지 못했습니다.',
                               details=dict(stop_condition='arm_joint_progress',pose=p))
                progress=(sum(abs(g-b)-abs(g-v) for g,b,v in zip(end,start,a)) if sync_lift
                          else sum(abs(a[j]-start[j]) for j in (0,1)))
                if best==-1 or progress>=best+(3 if sync_lift else 1):
                    best=progress;last_progress=time.monotonic()
                reached=max(abs(a[j]-end[j]) for j in (0,1))<=5
                if contact_precision:
                    separation=np.abs(np.asarray(tip(self.model,a))-endpoint)
                    if grip_offset and relaxed_trim:
                        reached=(grip_offset_ready(a,end,separation) and
                                 (max(separation)<=GRIP_TRIM_AIM_MM or time.monotonic()-last_progress>1.1)
                                 and (offset_fits is None or offset_fits(a)))
                    else:
                        reached=np.all(separation<=contact_tolerance)
                        # Let a moving horizontal approach finish. The wider
                        # depth handoff is for settled jaws, not early braking.
                        if (relaxed_trim and level_reach and separation[0]>GRIP_TRIM_AIM_MM
                                and time.monotonic()-last_progress<.45):
                            reached=False
                elif seat_precision:
                    separation=np.abs(np.asarray(tip(self.model,a))-endpoint)
                    # Give the fine correction time to advance before accepting
                    # the wider handoff back to visual seating measurements.
                    limits=seat_tolerance if time.monotonic()-last_progress>1.1 else SEAT_POSITION_TOLERANCE_MM
                    reached=np.all(separation<=limits) and (seat_tick_limit is None or
                                max(abs(v-g) for v,g in zip(a,end))<=seat_tick_limit)
                elif not reached and end!=tuple(self.p['high']):
                    separation=np.abs(np.asarray(tip(self.model,a))-endpoint)
                    limits=(PLACEMENT_DESCENT_LIMITS_MM if placement_descent and time.monotonic()-last_progress>1.1
                            else (depth_limit,4.4 if endpoint[1]>49 else 2.2))
                    reached=(abs(a[0]-end[0])<=shoulder_limit and abs(a[1]-end[1])<=elbow_limit and
                             np.all(separation<=limits))
                if paced and end==tuple(self.p['high']):
                    reached=reached and self.travel_ready(p,gripped)
                elif transport_trim is not None:
                    # A precise arrival needs no fallback. Wider residuals
                    # require a stationary cube and a second encoder sample.
                    error=np.abs(endpoint-np.asarray(tip(self.model,a)))
                    reached=reached and error[0]<=2.5 and error[1]<=2.
                if carry_entry:
                    reached=reached and tip(self.model,a)[1]>=80.
                if finish_at_feedback is not None:
                    # End this leg at a checked handoff. Its caller still
                    # owns any final height, load or vision verification.
                    reached=finish_at_feedback(p)
                if not reached and time.monotonic()-last_progress>ARM_PROGRESS_LIMIT_S:
                    remaining=endpoint-np.asarray(tip(self.model,a))
                    if carry_lane is not None:
                        # A high cube has left the pickup view. Freeze both joints
                        # in finally before the caller tilts and checks the edge.
                        x,z=tip(self.model,a)
                        if 105.<=x<=185. and 80.<=z<=132.:
                            self.emit('warehouse_rise_camera_handoff',pose=p,target=end,
                                      height_mm=round(z,2),remaining_mm=round(float(remaining[1]),2),
                                      pickup_tilt=fixed[2],seconds_limit=ARM_PROGRESS_LIMIT_S)
                            return a
                    midrise_lag=(warehouse_midrise and transport_midrise_shoulder_lag(start,end,a,last,remaining))
                    retract_lag=(paced and retract and last is not None
                            and a[0]-last[0]>=10 and abs(a[1]-last[1])<=3 and a[0]-end[0]>5
                            and start[1]-a[1]-(start[0]-a[0])*(start[1]-end[1])/(start[0]-end[0])>=5)
                    if recovery_bounds is None and (midrise_lag or retract_lag):
                        feedback=self.stationary_transport_feedback(a,last,fixed,measure_edge=True)
                        if feedback is not None:
                            measured,edge=feedback
                            if midrise_lag:
                                self.note_cargo_tilt(edge,'midrise_recovery',5.5)
                            if edge is not None and recovery_edge is None:
                                recovery_edge=dict(edge,camera_tick=fixed[2])
                                self.held['transport_edge']=recovery_edge
                            mx,mz=tip(self.model,measured)
                            forward=(min(radial[1],151.,mx+8.5) if midrise_lag else start_x+4.)
                            recovery_bounds=(forward,mz-1.5)
                            # The paired planner holds the leading elbow. Only
                            # the shoulder gets additional position lead, within
                            # the same 24-tick envelope as the loaded lift.
                            led=(24,led[1])
                            self.emit('transport_shoulder_recovery',actual=measured,target=end,
                                      previous_command=last,cube_tilt_deg=round(recovery_edge['tilt'],2) if edge is not None else None,
                                      segment='warehouse_midrise' if midrise_lag else 'retract')
                            last_progress=time.monotonic()
                            deadline=max(deadline,last_progress+3.5+FEEDBACK_GRACE_S)
                            continue
                    trim_limits=TRANSPORT_ENTRY_TRIM_MM if carry_entry else (4.,6.)
                    if (paced and transport_trim is None and abs(remaining[0])<=trim_limits[0]
                            and abs(remaining[1])<=trim_limits[1] and best>0):
                        retry=self.transport_endpoint_trim(start,end,a,last,fixed,
                                                           shoulder_limit=shoulder_limit if carry_entry else 12)
                        if retry is not None:
                            measured,transport_trim=retry
                            self.emit('transport_endpoint_correction',actual=measured,target=end,
                                      previous_command=last,takeup_ticks=transport_trim,
                                      remaining_height_mm=round(float(remaining[1]),2))
                            last_progress=time.monotonic()
                            stable=0
                            deadline=max(deadline,last_progress+3.5+FEEDBACK_GRACE_S)
                            # Repeat all path, grip and load checks on a new
                            # encoder sample before issuing the correction.
                            continue
                    if (before_travel_height and paced and transport_trim is not None and last is not None
                            and (transport_entry_within_limits(a,end,remaining) if carry_entry
                                 else np.max(np.abs(remaining))<=4.)):
                        # Only hand off inside the transport corridor. The
                        # next leg reads both encoders again after freeze.
                        feedback=self.stationary_transport_feedback(a,last,fixed,measure_edge=True)
                        if feedback is not None:
                            measured,edge=feedback
                            x,z=tip(self.model,measured)
                            within_limits=(transport_entry_within_limits(measured,end,(end_x-x,end_z-z))
                                           if carry_entry else abs(x-end_x)<=4. and abs(z-end_z)<=4.
                                           and max(abs(v-g) for v,g in zip(measured,end))<=12)
                            if ok(measured) and 105.<=x<=185. and 80.<=z<=132. and within_limits:
                                if edge is not None and recovery_edge is not None:
                                    self.check_transport_recovery_attitude(
                                        edge,recovery_edge,fixed,(*p[:1],*measured,*p[3:]),
                                        phase='transport_handoff',report_shift=not center_shift_logged)
                                if edge is not None and recovery_edge is None:
                                    self.held['transport_edge']=dict(edge,camera_tick=fixed[2])
                                self.emit('transport_continue_from_measured',actual=measured,target=end,
                                          remaining_radial_mm=round(end_x-x,2),remaining_height_mm=round(end_z-z,2),
                                          shoulder_limit_ticks=shoulder_limit if carry_entry else 12,
                                          error_limits_mm=TRANSPORT_ENTRY_TRIM_MM if carry_entry else (4.,4.),
                                          cube_tilt_deg=round(edge['tilt'],2) if edge is not None else None)
                                return measured
                    if not sync_empty and not redriven and not gripped and not contact_precision and last is not None:
                        corrected=self.empty_warehouse_rise_redrive(p,end,last,radial,vertical)
                        if corrected is not None:
                            measured=self.guard(force=True)
                            retry=(self.empty_warehouse_rise_redrive(measured,end,last,radial,vertical)
                                   if max(abs(v-w) for v,w in zip(measured,p))<=2 else None)
                            if retry is not None:
                                self.bus.write2(2,46,EMPTY_RISE_REDRIVE_RATE)
                                self.used.update((2,3))
                                seen=True
                                self.executor.grouped_arm_goal(dict(zip((2,3),retry)))
                                self.emit('empty_warehouse_rise_redrive_started',pose=measured,target=end,
                                          previous_command=last,command=retry,shoulder_rate=EMPTY_RISE_REDRIVE_RATE,
                                          old_shoulder_rate=rates[0],seconds_limit=ARM_PROGRESS_LIMIT_S)
                                last=retry
                                redrive=(measured,tip(self.model,measured[1:3])[1],time.monotonic())
                                redriven=True
                                deadline=max(deadline,redrive[2]+ARM_PROGRESS_LIMIT_S+.2)
                                continue
                    feedback=None
                    if close_contact_pacing or sync_empty:
                        feedback=[{'goal':self.bus.read2(j,42),'signed_speed':self.bus.read2(j,58),
                                   'load':self.bus.read2(j,60)&1023,'voltage_raw':self.bus.read1(j,62)}
                                  for j in (2,3)]
                    elif paced:
                        feedback=[{'goal':self.bus.read2(j,42),'signed_speed':self.bus.read2(j,58),
                                   'load':self.bus.read2(j,60)&1023} for j in (2,3)]
                    self.emit('arm_stall',start=start,target=end,actual=a,command=last,feedback=feedback,
                              seconds_limit=ARM_PROGRESS_LIMIT_S,
                              remaining_radial_mm=round(float(remaining[0]),2),
                              remaining_height_mm=round(float(remaining[1]),2))
                    if sync_empty:
                        # Replanning as a new single-axis lift would erase the
                        # lead already taken by the responsive joint.
                        raise Stop('STARTUP_PAIR_STALLED',
                                   f'창고 준비 중 두 관절 재구동 후 {ARM_PROGRESS_LIMIT_S:g}초간 진전 없음. '
                                   f'어깨·팔꿈치 명령 {last}, 실측 {a}.',
                                   details=dict(stop_condition='startup_pair_no_progress',start=start,
                                                actual=a,command=last,feedback=feedback,rechecks=restart_count,
                                                seconds_limit=ARM_PROGRESS_LIMIT_S))
                    reason=('팔은 움직였지만 목표까지 남은 거리가 줄지 않았습니다.' if best>0 else
                            '팔 관절이 목표 쪽으로 움직이지 않았습니다.')
                    raise Stop('ARM_STALLED',reason)
                if reached:
                    if pad_trim is not None and finish_at_feedback is not None:
                        return a  # Brake immediately, verify after the arm settles.
                    stable+=1
                    if stable>=3:
                        if transport_trim is not None:
                            self.emit('transport_endpoint_verified',actual=a,target=end)
                        if relaxed_trim:
                            self.emit('warehouse_midface_target_verified',actual=a,target=end,
                                      error_mm=[round(float(v),2) for v in separation],
                                      tolerance_mm=GRIP_OFFSET_POSITION_LIMIT_MM if grip_offset else contact_tolerance)
                        return a
                    if relaxed_trim or finish_at_feedback is not None:
                        # Do not send an extra correction after reaching
                        # the verified handoff range.
                        self.cancel.wait(.043)
                        continue
                else:
                    stable=0
                shoulder_corner=None
                command_ok=ok
                stalled_shoulder=(last is not None and a[0]-last[0]>=8 and time.monotonic()-last_progress>=.50)
                if (warehouse_upper_launch and stalled_shoulder and not reached
                        and not self.held.get('upper_redrive_used') and transport_trim is None
                        and time.monotonic()-last_progress>=.65 and abs(a[1]-last[1])<=4
                        and 12<=a[0]-last[0]<=20 and a[0]-end[0]>=UPPER_REDRIVE_LEAD
                        and abs(start[0]-a[0])<8 and self.bus.read2(2,58)==0):
                    if self.redrive_upper_shoulder(p,last,fixed,ok,rates[0],monitor):
                        # Resume the paired planner at the measured pose. The
                        # short shoulder command is never the new endpoint.
                        last=None
                        last_progress=time.monotonic()
                        deadline=max(deadline,last_progress+ARM_PROGRESS_LIMIT_S)
                        continue
                launch_shoulder=(firm_proof and not firm_proof_retry and last is None)
                if (near_contact_drive and self.held.get('proof_shoulder_room') and start_x<=174.
                        and (launch_shoulder or stalled_shoulder)):
                    ax,az=tip(self.model,a)
                    if ax<=origin_x+3.5 and origin_z-1.5<=az<=end_z-1.4 and (
                            shoulder_reserve_started is None or time.monotonic()-shoulder_reserve_started<3.6):
                        extra_x=min(184.,origin_x+10.)
                        shoulder_limit_z=min(vertical[1],origin_z+18.,end_z+6.)
                        command_ok=lambda r:ok(r,z_upper=shoulder_limit_z)
                        shoulder_corner=lambda r:ok(r,extra_x=extra_x,z_upper=shoulder_limit_z)
                launch=()
                sync_active=sync_lift and transport_trim is None and recovery_bounds is None
                sync_stall=False
                recovering=False
                if sync_active:
                    now_sync=time.monotonic()
                    sync_stall=restart_due and not reached and now_sync-last_progress>=.75
                    recovering=(restart_sent_at is not None and now_sync-restart_sent_at<.8
                                and not reached and not sync_stall)
                    commands=() if reached and (last==end or finish_at_feedback is not None) else paired_lift_goals(
                        start,end,a,last,at_command,sync_stall,
                        echo_retry_at is not None and now_sync>=echo_retry_at,shoulder_corner is not None,
                        recovering=recovering)
                    if smooth_carry and not reached:
                        skew=lift_lead_ticks(start,end,a)
                        # Filter quantized speed feedback only. Path checks and
                        # the six-tick brake still use instantaneous positions.
                        filtered_lead=.60*filtered_lead+.40*skew
                        if abs(skew)>=5. or skew*filtered_lead<0:
                            filtered_lead=skew
                        adjusted=carry_feedback_rates(nominal_rates,rates,filtered_lead)
                        for j,old_rate,new_rate in zip((2,3),rates,adjusted):
                            if new_rate!=old_rate:
                                self.bus.write2(j,46,new_rate)
                        if adjusted!=rates:
                            self.emit('carry_speed_adjusted',actual=a,lead_ticks=round(skew,2),
                                      previous_rates=rates,rates=adjusted)
                            rates=adjusted
                        if not (sync_stall or recovering or echo_retry_at is not None):
                            commands=steady_carry_goals(commands,start,end,a,last)
                    if sync_stall:
                        if sync_retry_at is None or last_progress>sync_retry_at:
                            restart_count=0
                        sync_retry_at=now_sync
                        restart_count+=1
                        if sync_empty:
                            self.emit('startup_paired_recheck',actual=a,previous=last,attempt=restart_count,
                                      feedback=[dict(axis=j,goal=self.bus.read2(j,42),speed_raw=self.bus.read2(j,58),
                                                     load_raw=self.bus.read2(j,60),voltage_raw=self.bus.read1(j,62))
                                                for j in (2,3)])
                        elif (firm_proof and near_contact_drive and self.held.get('proof_shoulder_room')
                              and abs(lift_lead_ticks(start,end,a))<6 and a[0]-last[0]<8):
                            # Near the floor a six-tick elbow lead can dip too low.
                            # Recompute a shorter elbow step with a longer shoulder
                            # lead, checking the shoulder-only corner without reserve.
                            recovery=lift_restart_goals(start,end,a,last,restart_count-1)
                            commands=chain((g for g in recovery if ok((g[0],a[1]))),commands)
                        elif carry_lane is not None or firm_warehouse_transport:
                            commands=chain(lift_restart_goals(start,end,a,last,restart_count-1),commands)
                        if sync_empty or carry_lane is not None or firm_warehouse_transport:
                            commands=chain(lagging_axis_goals(start,end,a,last,restart_count),commands)
                elif pad_trim is not None:
                    commands=[end]
                elif loaded_entry_redrive and transport_trim is None:
                    commands=loaded_entry_redrive_goals(start,end,a,led)
                elif paced:
                    commands=transport_goals(start,end,a,led,transport_trim)
                    if (warehouse_upper_launch or warehouse_direct_launch) and transport_trim is None and recovery_bounds is None:
                        # Prefer a checked shoulder lead to a 3-tick paired
                        # setpoint that leaves both loaded joints stationary.
                        # At the lower edge of the upper lane, let the shoulder
                        # gain height before asking the elbow to move inward.
                        # Even a two-tick elbow lead can briefly dip under it.
                        hold_elbow=tip(self.model,a)[1]<vertical[0]+2.5
                        launch=list(upper_warehouse_launch_goals(start,end,a,hold_elbow=hold_elbow))
                        commands=chain(launch,commands)
                elif close_contact_pacing:
                    commands=close_contact_lift_goals(start,end,a,shoulder_corner is not None)
                else:
                    commands=[]
                    lead_choices=(35,27,23,16,10,6) if boost else (23,16,10,6)
                    if level_reach:
                        # On a horizontal move, either axis alone can cross
                        # the height boundary before its partner responds.
                        lead_choices+=(4,3,2,1)
                    for k in (min(d,index+n) for n in lead_choices):
                        g=tuple(int(np.clip(pts[k][j],a[j]-led[j],a[j]+led[j])) for j in (0,1))
                        if k==d:
                            extra=tuple(int(np.clip(end[j]+(6 if end[j]>a[j] else -6),
                                                    a[j]-led[j],a[j]+led[j]))
                                        if abs(end[j]-a[j])>5 else end[j] for j in (0,1))
                            if (contact_precision and not gripped and not reached and
                                    time.monotonic()-last_progress>.45 and max(abs(v-w) for v,w in zip(end,a))<=5):
                                # A short position lead takes up joint play; actual
                                # endpoint and the full asynchronous path stay checked.
                                lead=tuple(v+int(np.sign(v-w))*2 for v,w in zip(end,a))
                                offset=np.abs(np.asarray(tip(self.model,lead))-endpoint)
                                if offset[0]<=1.5 and offset[1]<=1.3:
                                    commands.append(lead)
                            commands.append(extra)
                        commands.extend((g,(g[0],a[1]),(a[0],g[1])))
                    if far_proof or (extended and tip(self.model,start)[0]>178. and end[0]<start[0]):
                        # Prefer a smaller paired setpoint to a large single-axis
                        # setpoint when only the latter leaves the radial corridor.
                        # If the elbow acting alone would dip too low, keep the
                        # checked shoulder lead and shorten only the elbow lead.
                        # The next cycle replans from both measured encoders.
                        paired=[]
                        for ss,ee in commands:
                            if ss<a[0] and ee<a[1]:
                                paired.append((ss,ee))
                                paired.extend((ss,a[1]-step) for step in (14,10,7,4)
                                              if ee<a[1]-step)
                        commands=paired+commands
                if (not sync_active and relaxed_trim and end_x<start_x-1.5 and end_z>=start_z-1.
                        and end[0]<a[0]-1 and end[1]<a[1]-1):
                    # When the full elbow endpoint alone would cross the
                    # radial boundary, a shorter paired command can still
                    # retract. All four asynchronous corners are checked
                    # below, just as for the original path.
                    commands=open_retreat_pair_goals(a,end,led)+commands
                for s,e in commands:
                    # Bound independent travel even if one servo stalls. The
                    # shared planner pauses a leading axis until its peer moves.
                    if sync_empty:
                        # Keep an already checked restart across feedback jitter.
                        # New moves still require the shorter normal step limits.
                        shoulder_span,elbow_span=(18,21) if sync_stall else (12,17)
                        if last is not None and not sync_stall:
                            if s==last[0]:
                                shoulder_span=min(18,max(shoulder_span,at_command[0]-s+2))
                            if e==last[1]:
                                elbow_span=min(21,max(elbow_span,at_command[1]-e+2))
                        if a[0]-s>shoulder_span or a[1]-e>elbow_span:
                            continue
                    if pad_trim is not None and not all(
                            pad_trim((u,v)) for u in range(min(s,a[0]),max(s,a[0])+1)
                            for v in range(min(e,a[1]),max(e,a[1])+1)):
                        raise Stop('ARM_PATH','집기 직전 관절 실측값에서 목표까지 경로 여유가 부족합니다.',
                                   details=dict(stop_condition='pad_trim_sweep',pose=p,target=end,
                                                radial=radial,vertical=vertical))
                    if open_approach:
                        s,e=warehouse_descent_step(a,(s,e),end)
                    if recovery_bounds is not None and e<a[1]:
                        shoulder_fraction=(start[0]-a[0])/(start[0]-end[0])
                        if start[1]-a[1]-shoulder_fraction*(start[1]-end[1])>=3:
                            e=a[1]
                    if (s,e)==a or not close_contact_corners_clear(a,(s,e),command_ok,shoulder_corner):
                        continue
                    if any(not self.bounds[j][0]<=v<=self.bounds[j][1] or
                           clip_arm_goal(j,a[j-2],v,a[3-j],p[4])[0]!=v for j,v in ((2,s),(3,e))):
                        continue
                    if (near_contact_drive and not sync_active and keep_close_contact_goal(last,(s,e),at_command,a)
                            and all(ok(r) for r in ((last[0],a[1]),(a[0],last[1]),last))
                            and all(clip_arm_goal(j,a[j-2],g,a[3-j],p[4])[0]==g
                                    for j,g in zip((2,3),last))):
                        break
                    # Keep the selected command long enough to break static
                    # friction; do not alternate two nearly identical goals.
                    if (s,e)!=last or sync_stall or (echo_retry_at is not None and time.monotonic()>=echo_retry_at):
                        if sync_active:
                            if last is None:
                                last_progress=time.monotonic()
                            if sync_stall:
                                self.emit('warehouse_lift_restart',actual=a,previous=last,goal=(s,e),
                                          target=end,attempt=restart_count,stalled_s=round(now_sync-last_progress,3),
                                          lead_ticks=(a[0]-s,a[1]-e),rates=rates)
                            skew=lift_lead_ticks(start,end,a)
                            self.emit('startup_paired_goal' if sync_empty else 'warehouse_paired_lift_goal',actual=a,goal=(s,e),target=end,
                                      lead_ticks=round(skew,2),rates=rates,
                                      reason=('stall' if sync_stall else 'axis_lag' if abs(skew)>=6
                                              else 'endpoint' if (s,e)==end else 'path_buffer'))
                        echo_retry_at=None
                        if (warehouse_upper_launch or warehouse_direct_launch) and (s,e) in launch:
                            launch_event=('warehouse_direct_lift_launch' if warehouse_direct_launch else
                                          'warehouse_upper_lift_launch')
                            self.emit(launch_event,actual=a,goal=(s,e),target=end,
                                      elbow_held=hold_elbow)
                        if shoulder_corner is not None and (not ok((s,a[1])) or s<end[0]):
                            if shoulder_reserve_started is None:
                                shoulder_reserve_started=time.monotonic()
                            self.emit('warehouse_lift_shoulder_reserve',actual=a,goal=(s,e),
                                      radial_command_upper_mm=round(extra_x,2))
                        if close_contact_pacing:
                            self.emit('warehouse_close_contact_lift_step',actual=a,goal=(s,e),rates=rates)
                        self.used.update((2,3))
                        seen=True
                        try:
                            if firm_warehouse_transport:
                                if not self._warehouse_lift_goal({2:s,3:e},p):
                                    # Recheck the full path on fresh feedback before reissuing
                                    # an unchanged demand. Do not reset the progress deadline.
                                    echo_retry_at=time.monotonic()+.25
                            else:
                                self.executor.grouped_arm_goal({2:s,3:e})
                        except RuntimeError as err:
                            if (str(err)!='Goal register was not confirmed' or readback_retry or
                                    not (seat_raise or seat_precision or warehouse_raise or far_proof or angled_warehouse_lift or proof_raise or close_contact_pacing or
                                         ((gripped or empty_recovery) and self.single_cube_recipe is not None))):
                                raise
                            readback_retry=True
                            self.cancel.wait(.04)
                            feedback=self.guard(force=True)
                            ns,ne=feedback[1:3]
                            if (max(abs(feedback[j]-fixed[k]) for k,j in enumerate((0,3,4)))>3 or
                                    not all(ok(v) for v in ((ns,ne),(s,ne),(ns,e),(s,e)))):
                                raise
                            if gripped:
                                self.check_hold()
                            actual_goals=tuple(self.bus.read2(i,42) for i in (2,3))
                            self.emit('servo_goal_recheck',requested=(s,e),reported=actual_goals)
                            if actual_goals!=(s,e):
                                if any(clip_arm_goal(i,feedback[i-1],g,feedback[4-i],feedback[4])[0]!=g
                                       for i,g in ((2,s),(3,e))):
                                    raise
                                self.executor.grouped_arm_goal({2:s,3:e})
                        restart_sent_at=time.monotonic() if sync_stall else None
                        last=(s,e);at_command=a;seen=True
                    break
                self.cancel.wait(.043)
            raise Stop('ARM_DEADLINE','팔 이동의 시간 한도를 넘겼습니다.',
                       details=dict(phase='open_warehouse_midface' if relaxed_trim else 'arm_move',
                                    seconds_limit=round(deadline-now,2),start=start,target=end,last_command=last))
        finally:
            if seen:
                self.freeze((2,3))
            for j,v in old.items():
                if 1<=v<=1500:
                    self.bus.write2(j,46,v)

    def redrive_upper_shoulder(self,pose,last,fixed,ok,rate,monitor):
        """One short stronger position demand per grasp. Keep torque limits intact."""
        from arm_limits import clip_arm_goal
        feedback=self.stationary_transport_feedback(pose[1:3],last,fixed,measure_edge=True)
        if feedback is None:
            return False
        measured,edge=feedback
        self.note_cargo_tilt(edge,'upper_redrive')
        self.check_hold()
        p=self.guard(force=True)
        s,e=p[1:3]
        if (max(abs(v-w) for v,w in zip(p,pose))>2 or max(abs(s-measured[0]),abs(e-measured[1]))>2
                or self.bus.read2(2,58)!=0 or self.bus.read2(3,58)!=0
                or self.bus.read2(2,42)!=last[0] or self.bus.read2(3,42)!=last[1]
                or not 12<=s-last[0]<=20 or abs(e-last[1])>4):
            return False
        # Hold the elbow. Check the full shoulder sweep, including a tick
        # of runout, before committing the fixed setpoint.
        goal=(s-UPPER_REDRIVE_LEAD,e)
        if (goal[0]<self.p['high'][0] or not self.bounds[3][0]<=e<=self.bounds[3][1]
                or clip_arm_goal(3,e,e,s,p[4])[0]!=e
                or any(not self.bounds[2][0]<=v<=self.bounds[2][1] or not ok((v,e))
                       or clip_arm_goal(2,s,v,e,p[4])[0]!=v for v in range(s,goal[0]-2,-1))):
            return False
        start_z=tip(self.model,(s,e))[1]
        load=self._observe_joint_load(2)
        # Keep the bounded position retry, without boosting speed under load.
        retry_rate=min(rate,UPPER_REDRIVE_RATE) if load>LOAD[1] else UPPER_REDRIVE_RATE
        self.held['upper_redrive_used']=True
        self.emit('warehouse_upper_redrive_started',pose=p,previous_command=last,command=goal,
                  old_rate=rate,rate=retry_rate,load=load,warning_threshold=LOAD[1],
                  seconds_limit=UPPER_REDRIVE_WINDOW_S,tilt_deg=edge['tilt'] if edge is not None else None)
        try:
            self.bus.write2(2,46,retry_rate)
            started=time.monotonic()
            self._warehouse_lift_goal({2:goal[0],3:e},p)
            while True:
                q=self.guard(health=(2,3))
                self.check_hold()
                if monitor is not None:
                    monitor(q)
                elapsed=time.monotonic()-started
                if (max(abs(q[j]-fixed[k]) for k,j in enumerate((0,3,4)))>3
                        or abs(q[2]-e)>2 or not goal[0]-1<=q[1]<=s+2 or not ok(q[1:3])):
                    raise Stop('UPPER_REDRIVE_TRACKING','어깨 재구동 중 허용 경로를 벗어났습니다.',
                               details=dict(start=p,pose=q,command=goal,elbow_limit_ticks=2,
                                            fixed_limit_ticks=3,shoulder_limits=[goal[0]-1,s+2]))
                gain=tip(self.model,q[1:3])[1]-start_z
                if s-q[1]>=4 and gain>=1. or elapsed>=UPPER_REDRIVE_WINDOW_S:
                    break
                self.cancel.wait(.035)
        finally:
            self.freeze((2,3))
            self.bus.write2(2,46,rate)
        detail=dict(start=p,pose=q,command=goal,gain_mm=round(gain,2),elapsed_s=round(elapsed,3),
                    rate=retry_rate,load=self.bus.read2(2,60)&1023,minimum_gain_mm=1.)
        if gain<1. or s-q[1]<2:
            raise Stop('UPPER_REDRIVE_STALLED','어깨 재구동 후 상승량이 1mm 또는 어깨 이동이 2눈금 미만입니다.',
                       details=dict(detail,shoulder_gain_ticks=s-q[1],minimum_ticks=2))
        self.check_hold()
        if not self._encoder_lift:
            current=self.transport_cube_edge()
            self.check_transport_recovery_attitude(current,dict(edge,camera_tick=p[4]),fixed,q,
                                                    phase='upper_redrive',report_shift=False)
        self.emit('warehouse_upper_redrive_verified',**detail)
        return True

    def empty_warehouse_rise_redrive(self,q,end,previous,radial,vertical):
        from arm_limits import clip_arm_goal
        if (getattr(self,'region',None)!='warehouse' or self.held is not None or not 925<=q[0]<=984 or not WAREHOUSE_READY_TILT_MIN<=q[4]<=647
                or not 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK or end[0]>=q[1]-7
                or not 464<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK):
            return None
        x,z=tip(self.model,q[1:3])
        _,goal_z=tip(self.model,end)
        if not (125.<=x<=178. and 58.<=z<100. and goal_z>=z+4.):
            return None
        zl,zh=max(vertical[0],z-1.5),min(vertical[1],goal_z+2.)
        for lead in (28,25,22,19,16,12,8):
            shoulder=max(end[0],q[1]-lead)
            if (shoulder>previous[0]-3 or not self.bounds[2][0]<=shoulder<=self.bounds[2][1]
                    or clip_arm_goal(2,q[1],shoulder,q[2],q[4])[0]!=shoulder):
                continue
            goal=(shoulder,q[2])
            path=arm_tick_path(q[1:3],goal)
            if all(radial[0]<=u<=radial[1] and zl<=v<=zh
                   for u,v in (tip(self.model,(s,e+d)) for s,e in path for d in (-2,0,2))):
                return goal
        return None

    def is_placement_descent(self,gripped,contact_precision,start_z,end_z):
        """Loaded approach and precision seating share the same joint limit."""
        return (end_z<start_z and gripped and not contact_precision
                and isinstance(self.region,Slot) and self.held is not None and self.held.get('lift_proven',False))

    def arm_descent(self,q0,end,radial,vertical,gripped,seat_precision,monitor=None,
                    floor_pick_entry=False,contact_precision=False,warehouse_approach_waypoint=False,
                    contact_tolerance=(.7,.65),warehouse_pick_descent=False,grip_offset=False,
                    offset_near=False,offset_fits=None,
                    seat_tolerance=SEAT_POSITION_TOLERANCE_MM,seat_tick_limit=None):
        """Lower under feedback; a sync-write packet alone does not align motion."""
        from arm_limits import clip_arm_goal
        start=q0[1:3]
        fixed=(q0[0],q0[3],q0[4])
        open_warehouse_descent=(not gripped and self.held is None and self.region=='warehouse'
                                and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK)
        # Approach moves have a deadband. Contact trims invert the joint
        # directions independently to preserve the measured face height.
        approach_step=open_warehouse_descent and not contact_precision
        pan_limit=10 if open_warehouse_descent else 3
        fixed_limits=dict(pan=pan_limit,jaw=3,camera=3)
        floor_view=gripped and getattr(self,'floor_carry_view',lambda:False)()
        endpoint=np.asarray(tip(self.model,end))
        _, start_z=tip(self.model,start)
        # This is a handoff to a visual correction, not a declaration that
        # the jaws reached their final position. Never use it to seat cargo.
        far_entry=(seat_precision and 174.<=endpoint[0]<=197. and 955<=q0[0]<=975)
        entry_offset=(self.p.get('warehouse_cube_position_pick',{}).get('pick_height_offset_mm',0.)
                      if floor_pick_entry and getattr(self,'use_warehouse_pick_pan',False) else 0.)
        visual_entry=(floor_pick_entry and not gripped and (not seat_precision or far_entry) and
                      self.held is None and self.region=='warehouse' and
                      925<=q0[0]<=984 and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and 611<=q0[4]<=646 and
                      51.<=start_z<=65. and (143.<=endpoint[0]<=176. or far_entry) and
                      34.<=endpoint[1]<=37.+entry_offset and vertical[0]>=31. and
                      radial[1]<=endpoint[0]+7.)
        # A replan can start below 90 mm while still targeting the same 84 mm waypoint.
        upper_entry=(warehouse_approach_waypoint and not gripped and not seat_precision and not contact_precision
                     and self.held is None and self.region=='warehouse' and getattr(self,'adaptive_warehouse_jaws',False)
                     and 925<=q0[0]<=984 and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and 611<=q0[4]<=646
                     and start_z>=endpoint[1] and 82.<=endpoint[1]<=86.)
        empty_overhead=(not gripped and getattr(self,'adaptive_warehouse_jaws',False)
                        and self.region=='warehouse' and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                        and 54.<=start_z<=70. and endpoint[1]<=40.+entry_offset
                        and 140.<=endpoint[0]<=169. and radial[1]<=endpoint[0]+8.)
        far_pair=(not gripped and self.held is None and self.region=='warehouse' and
                  getattr(self,'adaptive_warehouse_jaws',False) and 955<=q0[0]<=975 and
                  611<=q0[4]<=646 and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                  174.<=endpoint[0]<=197. and 34.<=endpoint[1]<=75.)
        far_hover_entry=(warehouse_approach_waypoint and far_pair and not seat_precision and
                         not contact_precision and start_z>=79. and 70.<=endpoint[1]<=74.)
        near_pick_recovery=(warehouse_pick_descent and not gripped and not seat_precision and not contact_precision
                            and self.held is None and self.region=='warehouse'
                            and getattr(self,'adaptive_warehouse_jaws',False)
                            and 925<=q0[0]<=984 and 611<=q0[4]<=646
                            and 465<=q0[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                            and vertical[0]>=31. and 32.8<=endpoint[1]<=41.+entry_offset
                            and 51.<=start_z<=70. and radial[1]<=endpoint[0]+7.)
        recovery_floor=max(vertical[0],endpoint[1]+8.)
        loaded_bay_upper=(gripped and self.held is not None and self.held.get('lift_proven')
                          and self.region==Slot(1,1) and 50<=q0[0]<=71 and 555<=q0[4]<=638
                          and 79.<=vertical[0]<=94. and 82.<=endpoint[1]<=92.)
        loaded_descent=self.is_placement_descent(gripped,contact_precision,start_z,endpoint[1])
        placement=loaded_descent and not seat_precision
        stack_leg=(loaded_descent and seat_precision and self.region==getattr(self,'destination',None)
                   and self.region.level in (2,3) and not grip_offset)
        descent_tick_limit=PLACEMENT_DESCENT_TICK_LIMIT if loaded_descent else SEAT_DESCENT_TICK_LIMIT
        # The camera may stay down after a floor tag alignment. Use the
        # board pose locked by this placement, not the wall viewing pitch.
        anchor=getattr(self,'_aligned_hover',None)
        aligned_hover=(anchor is not None and anchor[0]==self.region and
                       abs(q0[0]-anchor[1][0])<=3 and
                       abs(q0[4]-anchor[1][4])<=fixed_limits['camera'])
        hover_recovery=(placement and self.region==getattr(self,'destination',None)
                        and (aligned_hover if anchor is not None else abs(q0[4]-self.p['marker_tilt'])<=10)
                        and vertical[0]>=79. and endpoint[1]<start_z)
        zone2_floor_hover=(placement
                          and self.region==Slot(2,1) and 80.<=vertical[0]<=92.
                          and 85.5<=endpoint[1]<=94.)
        loaded_bay_seating=(gripped and self.held is not None and self.held.get('lift_proven')
                           and self.region==Slot(1,1) and 53<=q0[0]<=65 and 613<=q0[4]<=633
                           and 137.<=endpoint[0]<=150. and 27.<=endpoint[1]<=45.
                           and endpoint[1]<start_z<=92. and radial[1]<=endpoint[0]+8.)
        overhead_enabled=False
        def ok(a):
            try:
                x,z=tip(self.model,a)
            except ValueError:
                return False
            hi=radial[1]
            if overhead_enabled and z>=51.:
                hi=min(182.,hi+5.)
            return radial[0]<=x<=hi and vertical[0]<=z<=vertical[1]
        speeds={j:self.bus.read2(j,46) for j in (2,3)}
        now=time.monotonic()
        relaxed_trim=contact_precision and contact_tolerance in (OPEN_TRIM_LIMITS_MM,(GRIP_TRIM_AIM_MM,)*2)
        offset_trim=(grip_offset and relaxed_trim and open_warehouse_descent and not seat_precision
                     and self.at_warehouse_pick_pan(q0[0]) and 611<=q0[4]<=646)
        offset_phase=None
        offset_leading=bool(offset_trim)
        near_lead_until=None
        terminal_pair=None
        offset_attempts=0
        clearance_origin=None
        offset_boosted=False
        minimum_elbow_gain=(PLACEMENT_REBALANCE_ELBOW_MIN_GAIN_TICKS if loaded_descent else
                            UPPER_DESCENT_ELBOW_MIN_GAIN_TICKS if upper_entry else 5)
        deadline=now+min(26.,8.+.12*max(end[0]-start[0],end[1]-start[1]))+(4. if relaxed_trim else 0.)+FEEDBACK_GRACE_S
        best=-float('inf')
        progress_at=now
        last_picture=-100.
        last=None
        last_report=None
        descent_origin=None
        resend_at=None
        stable=0
        visual_stable=0
        upper_stable=0
        retries=0
        balance=None
        balance_attempts=0
        balance_sample=None
        balance_replanned=False
        pick_reanchored=False
        # Track elbow feedback separately. The slower normalized axis can
        # be the shoulder even while the elbow is still making progress.
        elbow_best=start[1]
        elbow_at=now
        hover_lead_origin=None
        placement_retry=None
        retry_remaining=None
        upper_recovery_reason=None
        path_start=start
        touched=False
        self.emit('arm_descent_started',start=start,target=end,radial=radial,vertical=vertical,far_paired=far_pair)
        try:
            gentle=gripped and getattr(self,'_gentle_seat',False)
            self.bus.write2(2,46,19 if gentle else 37)
            self.bus.write2(3,46,28 if gentle else 56)
            while time.monotonic()<deadline:
                recheck_offset=(offset_trim and offset_phase is None and offset_attempts<2
                                and last is not None and time.monotonic()-progress_at>1.1)
                p=self.guard(force=True) if recheck_offset or placement_retry else self.guard()
                a=p[1:3]
                fixed_errors=dict(pan=abs(p[0]-fixed[0]),jaw=abs(p[3]-fixed[1]),camera=abs(p[4]-fixed[2]))
                changed_axes=[axis for axis,error in fixed_errors.items()
                              if error>fixed_limits[axis] and not (floor_view and axis=='jaw')]
                if changed_axes or not ok(a):
                    stop_condition='fixed_pose_changed' if changed_axes else 'arm_workspace'
                    self.emit('arm_tracking_stop',actual=p,start=start,target=end,
                              fixed=fixed,radial=radial,vertical=vertical,command=last,
                              stop_condition=stop_condition,changed_axes=changed_axes,
                              fixed_errors_ticks=fixed_errors,fixed_limits_ticks=fixed_limits)
                    reason=('하강 중 회전축·집게·카메라 중 고정 자세 허용치를 벗어난 축이 있습니다.'
                            if changed_axes else '하강 중 팔이 확인한 경로를 벗어났습니다.')
                    raise Stop('ARM_TRACKING',reason,details=dict(stop_condition=stop_condition,pose=p,
                               changed_axes=changed_axes,fixed_errors_ticks=fixed_errors,fixed_limits_ticks=fixed_limits))
                if monitor is not None:
                    monitor(p)
                now=time.monotonic()
                if gripped:
                    self.check_hold()
                    if now-last_picture>.5:
                        self.ensure_visible(high=False)
                        last_picture=now
                tip_delta=np.asarray(tip(self.model,a))-endpoint
                delta=np.abs(tip_delta)
                ticks_error=max(abs(v-g) for v,g in zip(a,end))
                tick_limit=GRIP_OFFSET_TICK_LIMITS if offset_trim else descent_tick_limit
                measured_ticks=grip_offset_tick_errors(a,end) if offset_trim else ticks_error
                tolerances=(2.1,2.0)
                if contact_precision:
                    tolerances=contact_tolerance
                elif seat_precision:
                    tolerances=SEAT_POSITION_TOLERANCE_MM
                    if now-progress_at>1.1:
                        tolerances=seat_tolerance
                        if seat_tick_limit is not None and not loaded_descent:
                            tick_limit=seat_tick_limit
                elif placement and now-progress_at>1.1:
                    # Let the arm keep approaching while it is making progress.
                    tolerances=PLACEMENT_DESCENT_LIMITS_MM
                ticks_ok=grip_offset_ticks_ok(a,end) if offset_trim else ticks_error<=tick_limit
                reached=ticks_ok and np.all(delta<=tolerances)
                # Try to finish the requested travel before accepting the
                # normal tolerance on a settled, quantized endpoint.
                within_deadband=approach_step and ticks_error<WAREHOUSE_DESCENT_MIN_TICKS
                if within_deadband and not seat_precision:
                    reached=True
                refining=(offset_trim and last is not None and reached and
                          max(delta)>.5 and now-progress_at<.45)
                if refining:
                    reached=False
                # At hover, the next leg starts from measured encoders after
                # restoring the loading camera angle and checking the board.
                at_zone2_hover=zone2_floor_hover and now-progress_at>1.1 and reached
                if (far_pair and now-progress_at>2.2 and 51.<=endpoint[1]<=75. and not contact_precision and
                        ticks_error<=8 and delta[0]<=3.2 and delta[1]<=3.2 and
                        tip(self.model,a)[1]>=49.):
                    # This waypoint remains above the cube. The following
                    # leg checks its entire path from these actual encoders.
                    reached=True
                stable=stable+1 if reached else 0
                # Hold the measured seat while confirming it. Do not send
                # another downward command during the two settling samples.
                if loaded_descent and reached and stable<3:
                    if stable==1:
                        self.freeze((2,3))
                        last=None
                        balance=None
                        placement_retry=None
                        self.emit('second_layer_height_held' if stack_leg and self.region.level==2
                                  else 'placement_height_held',zone=self.region.zone,
                                  actual=a,target=end,actual_mm=tip(self.model,a),
                                  target_mm=endpoint.tolist(),error_mm=delta.tolist())
                    self.cancel.wait(.043)
                    continue
                if stable>=3:
                    if at_zone2_hover:
                        self.emit('zone2_hover_from_feedback',actual=a,target=end,
                                  remaining_ticks=[g-v for v,g in zip(a,end)],tolerance_ticks=tick_limit,
                                  error_mm=[round(float(v),2) for v in delta])
                    self.emit('arm_descent_verified',start=start,target=end,actual=a,
                              error_mm=delta.tolist(),position_limits_mm=tolerances,
                              error_ticks=measured_ticks,limit_ticks=tick_limit,offset_attempts=offset_attempts)
                    if relaxed_trim:
                        self.emit('warehouse_midface_target_verified',actual=a,target=end,
                                  error_mm=[round(float(v),2) for v in delta],
                                  tolerance_mm=GRIP_OFFSET_POSITION_LIMIT_MM if offset_trim else contact_tolerance)
                    return a
                if (relaxed_trim or within_deadband) and reached:
                    self.cancel.wait(.043)
                    continue
                in_visual_entry=(visual_entry and ticks_error<=12
                                 and abs(tip_delta[0])<=2.8 and -.5<=tip_delta[1]<=2.8)
                visual_stable=visual_stable+1 if in_visual_entry else 0
                if visual_stable>=3:
                    self.emit('arm_descent_visual_entry',target=end,actual=a,
                              remaining_radial_mm=round(float(-tip_delta[0]),2),
                              above_target_mm=round(float(tip_delta[1]),2))
                    return a
                # Keep aiming while moving. Only widen the handoff envelope once
                # progress settles, then plan the next leg from the actual encoders.
                if upper_entry:
                    tick_limit=WAREHOUSE_UPPER_TICK_LIMIT
                    tolerances=WAREHOUSE_UPPER_LIMITS_MM
                waypoint_ok=((upper_entry and empty_upper_waypoint_reached(ticks_error,tip_delta)) or
                             (far_hover_entry and ticks_error<=9 and max(delta)<=4.4 and
                              65.<=endpoint[1]+tip_delta[1]<=77.))
                upper_ok=waypoint_ok and now-progress_at>1.1
                upper_stable=upper_stable+1 if upper_ok else 0
                if upper_stable>=3:
                    self.emit('warehouse_approach_waypoint_verified',start=start,target=end,actual=a,
                              tick_error=ticks_error,tick_limit=tick_limit if upper_entry else 9,
                              position_limits_mm=tolerances if upper_entry else (4.4,4.4),
                              jaw_load=self.bus.read2(4,60)&1023,
                              remaining_radial_mm=round(float(-tip_delta[0]),2),
                              above_target_mm=round(float(tip_delta[1]),2))
                    return a
                # Report and time actual encoder feedback, not the requested goals.
                progress=min((a[0]-path_start[0])/max(1,end[0]-path_start[0]),
                             (a[1]-path_start[1])/max(1,end[1]-path_start[1]))
                if offset_trim:
                    progress=-math.hypot(*delta)
                    if (offset_leading and (offset_near and (a[1]<start[1] or
                            near_lead_until is not None and now>=near_lead_until)
                            or not offset_near and a[1]-start[1]>=3)):
                        offset_leading=False
                if progress>best+(.1 if offset_trim else 1e-5):
                    best=progress
                    progress_at=now
                if (upper_entry or hover_recovery) and a[1]>elbow_best:
                    elbow_best=a[1]
                    elbow_at=now
                def allowed_at(actual,g,*,pick_recovery=False,shoulder_recoil=0):
                    if any(not self.bounds[j][0]<=v<=self.bounds[j][1]
                           or clip_arm_goal(j,actual[j-2],v,actual[3-j],p[4])[0]!=v
                           for j,v in zip((2,3),g)):
                        return False
                    if offset_trim and offset_fits is not None and not offset_fits(g):
                        return False
                    # The earlier stop showed shoulder run-on and elbow recoil.
                    # Check corners that include a small real-motion reserve.
                    s,e=actual
                    ss,ee=g
                    s_high=ss+4 if ss>s else s+1
                    e_high=ee+2 if ee>e else e+1
                    s_low=(min(s,ss) if pick_recovery else s)-shoulder_recoil
                    if offset_trim and ss<s:
                        s_low=ss-4
                        if s_low<self.bounds[2][0]:
                            return False
                    if shoulder_recoil and s_low<self.bounds[2][0]:
                        return False
                    for u in (s_low,s_high):
                        for v in ((min(e,ee) if pick_recovery or offset_trim else e)-2,e_high):
                            if not ok((u,v)):
                                return False
                            if pick_recovery:
                                x,z=tip(self.model,(u,v))
                                if x>radial[1] or z<recovery_floor:
                                    return False
                    return True

                def allowed(g):
                    if approach_step and warehouse_descent_step(a,g,end)!=g:
                        return False
                    return allowed_at(a,g)

                def allowed_balance(actual,g):
                    return allowed_at(actual,g,pick_recovery=near_pick_recovery or upper_entry)

                lag=now-progress_at>1.1
                # The contact envelope is a fallback, not a reason to skip a
                # remaining elbow drive. Keep the shoulder still until the
                # elbow advances, then resume the paired descent.
                handoff=(offset_trim and lag and offset_phase is None and grip_offset_ready(a,end,delta)
                         and offset_fits is not None and offset_fits(a))
                reach_lead=None
                if (handoff and recheck_offset and not offset_near and -tip_delta[0]>GRIP_TRIM_AIM_MM
                        and last[1]>a[1] and (self.bus.read2(3,58)&1023)==0):
                    for ee in range(a[1]+1,min(end[1],a[1]+12)+1):
                        trial=(a[0],ee)
                        if (not allowed(trial) or not all(offset_fits((ss,ee+2))
                                                         for ss in (a[0],a[0]+1))):
                            break
                        px,pz=tip(self.model,trial)
                        if px>endpoint[0]+.5 or abs(pz-endpoint[1])>GRIP_OFFSET_POSITION_LIMIT_MM:
                            break
                        if abs(px-endpoint[0])<delta[0]:
                            reach_lead=trial
                if handoff and reach_lead is None:
                    self.freeze((2,3))
                    self.emit('warehouse_offset_visual_handoff',pose=p,target=end,
                              depth_error_mm=float(delta[0]),above_mm=float(tip_delta[1]),
                              tick_error=measured_ticks,tick_limit=tick_limit,
                              limits_mm=[GRIP_OFFSET_POSITION_LIMIT_MM]*2)
                    return a
                loaded_takeup=(lag and (loaded_bay_upper and tip(self.model,a)[1]>=94. or loaded_bay_seating)
                               and self.bus.read2(4,42)==392)
                takeup=(loaded_takeup or lag and not gripped and getattr(self,'adaptive_warehouse_jaws',False)
                        and self.region=='warehouse' and 465<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK)
                def clear_height(pose):
                    try:
                        if upper_entry:
                            return recovery_floor<=tip(self.model,pose)[1]<=vertical[1]
                        if hover_recovery:
                            return endpoint[1]+8.<=tip(self.model,pose)[1]<=vertical[1]
                        lower=(recovery_floor if near_pick_recovery else
                               max(38.,endpoint[1]+8.) if loaded_bay_seating else 58.)
                        return lower<=tip(self.model,pose)[1]<=91.
                    except ValueError:
                        return False

                far_empty_hover=(seat_precision and 174.<=endpoint[0]<=197. and vertical[0]>=31.
                                 and radial[1]<=endpoint[0]+6.)
                recovery_safe=(not gripped and (not seat_precision or far_empty_hover) and not contact_precision and
                               self.held is None and getattr(self,'adaptive_warehouse_jaws',False)
                               and self.region=='warehouse' and 925<=p[0]<=984 and
                               611<=p[4]<=646 and 465<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                               51.<=endpoint[1]<=65. and clear_height(a))
                loaded_rebalance=(loaded_bay_seating and clear_height(a) and self.bus.read2(4,42)==392)
                if hover_recovery:
                    # check_hold above verifies the cargo on each sample.
                    loaded_rebalance=(clear_height(a) and self.bus.read2(4,42)==392)
                pick_window=((near_pick_recovery or upper_entry) and self.held is None and
                             925<=p[0]<=984 and 611<=p[4]<=646 and
                             465<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and clear_height(a))
                # check_hold() and the fixed-axis checks above cover the actual
                # loaded jaw. Do not require the floor-only 392 command here.
                can_rebalance=stack_leg or loaded_rebalance or recovery_safe or pick_window
                goal=None
                # The last few mm have too little floor clearance for the
                # normal 10-14 tick shoulder lead. Recompute every leg from
                # feedback with the same run-on and elbow recoil margins.
                if (recheck_offset and not reached and lag and last[1]>a[1] and end[1]>a[1]
                        and (self.bus.read2(3,58)&1023)==0):
                    s,e=a
                    lead=None
                    if offset_near:
                        lead=next(((ss,e) for ss in range(min(s+4,end[0]),s,-1)
                                   if allowed((ss,e)) and allowed_at((ss,e),(ss,e+1))),None)
                    offset_attempts+=1
                    if lead is not None:
                        offset_phase=('shoulder',a,lead,now+.5+FEEDBACK_GRACE_S)
                        self.emit('grip_offset_shoulder_lead',actual=a,goal=lead,target=end,
                                  attempt=offset_attempts,previous_command=last)
                    else:
                        # A distant cube needs elbow extension before descent.
                        offset_phase=('shoulder',a,a,now)
                    progress_at=now
                if offset_phase is not None:
                    phase,origin,requested,until=offset_phase
                    jaw_load=self.bus.read2(4,60)&1023
                    if not 465<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK:
                        raise Stop('ARM_TRACKING','추가 보정 중 열린 집게 폭이 허용 범위를 벗어났습니다.',
                                   details=dict(pose=p,phase=phase,load=jaw_load,
                                                jaw_tick_limits=[465,vis.WAREHOUSE_MAX_OPEN_TICK]))
                    if phase=='shoulder' and a[0]<requested[0] and now<until and a[1]==origin[1] and allowed(requested):
                        goal=requested
                    elif phase=='shoulder':
                        # Stop advancing the shoulder. Give the elbow a larger
                        # position lead only up to the checked final target.
                        s,e=a
                        follow=reach_lead or next(((s,ee) for ee in range(min(e+12,end[1]),e,-1)
                                                    if allowed((s,ee))),None)
                        if follow is not None:
                            self.bus.write2(3,46,GRIP_OFFSET_ELBOW_RATE)
                            offset_boosted=True
                            offset_phase=('elbow',a,follow,now+.85+FEEDBACK_GRACE_S)
                            goal=follow
                            last=None
                            self.emit('grip_offset_elbow_redrive',actual=a,goal=goal,target=end,
                                      shoulder_gain_ticks=s-origin[0],rate=GRIP_OFFSET_ELBOW_RATE,
                                      normal_rate=56,attempt=offset_attempts,before_handoff=reach_lead is not None,
                                      remaining_depth_mm=round(float(-tip_delta[0]),3))
                        else:
                            offset_phase=None
                            self.emit('grip_offset_elbow_no_clearance',actual=a,target=end,
                                      radial=radial,vertical=vertical)
                    else:
                        # Keep the original timer and origin across recoil. Do
                        # not chase a moving shoulder or accumulate five ticks
                        # per sample. Recheck the elbow arc at the live pose.
                        recoil=a[0]-origin[0]
                        gain=a[1]-origin[1]
                        if gain>=min(3,requested[1]-origin[1]):
                            reason='elbow_advanced'
                        elif now>=until:
                            reason='redrive_timeout'
                        elif abs(recoil)>GRIP_OFFSET_SHOULDER_RECOIL_TICKS:
                            reason='shoulder_recoil_limit'
                        else:
                            goal=next(((a[0],ee) for ee in range(requested[1],a[1],-1)
                                       if allowed((a[0],ee))),None)
                            reason='no_safe_elbow_goal'
                            if goal is not None and goal!=last and goal!=requested:
                                self.emit('grip_offset_shoulder_recoil_accepted',actual=a,origin=origin,
                                          shoulder_delta_ticks=recoil,limit_ticks=GRIP_OFFSET_SHOULDER_RECOIL_TICKS,
                                          requested=requested,goal=goal,attempt=offset_attempts,
                                          rate=GRIP_OFFSET_ELBOW_RATE,remaining_s=round(until-now,3))
                        if goal is None:
                            self.bus.write2(3,46,56)
                            offset_boosted=False
                            offset_phase=None
                            self.emit('grip_offset_elbow_feedback',actual=a,origin=origin,reason=reason,
                                      shoulder_delta_ticks=recoil,limit_ticks=GRIP_OFFSET_SHOULDER_RECOIL_TICKS,
                                      gain_ticks=gain,attempt=offset_attempts)
                            if gain>0:
                                offset_leading=False
                                progress_at=now
                if (offset_trim and offset_leading and not offset_near and goal is None
                        and not reached and a==start and offset_fits is not None
                        and GRIP_TRIM_AIM_MM < -tip_delta[0] <= 3. and tip_delta[1]>GRIP_TRIM_AIM_MM):
                    # The elbow lifts the pads as it extends. Allow a short
                    # lead only if a real shoulder step can then lower them
                    # without giving up all the reach. Re-read before that step.
                    s,e=a
                    ax,az=tip(self.model,a)
                    for ee in range(min(e+7,end[1]),e+WAREHOUSE_DESCENT_MIN_TICKS-1,-1):
                        lead=(s,ee)
                        if not allowed(lead) or not all(offset_fits((s,v)) for v in range(e,ee+3)):
                            continue
                        finish=grip_offset_finish(self.model,lead,end,lambda g:
                            g[0]-s>=WAREHOUSE_DESCENT_MIN_TICKS and g[1]==ee and allowed_at(lead,g))
                        if finish is None:
                            continue
                        fx,fz=tip(self.model,finish)
                        if fx>ax and fz<az:
                            goal=lead
                            self.emit('warehouse_paired_trim_lead',actual=a,goal=goal,
                                      predicted_finish=finish,forward_mm=fx-ax,down_mm=az-fz)
                            break
                if offset_trim and goal is None and not reached:
                    if not offset_leading or refining:
                        # A slow elbow may need several samples for the last
                        # few ticks. Do not reverse an unfinished trim to make
                        # room for another descent while it is still valid.
                        if (terminal_pair is not None and not refining and
                                terminal_pair[0]>=a[0] and allowed(terminal_pair)):
                            goal=terminal_pair
                        else:
                            goal=grip_offset_finish(self.model,a,end,allowed)
                            terminal_pair=goal
                        mode='terminal_trim'
                    if goal is None and not refining:
                        goal,mode=grip_offset_step(self.model,a,end,allowed,near=offset_near,leading=offset_leading)
                        if mode=='near_lower' and near_lead_until is None:
                            near_lead_until=now+.35
                        elif mode not in ('near_lower','elbow_first','elbow_blocked'):
                            offset_leading=False
                    if goal is None:
                        goal=a
                        mode='hold'
                    # Near the floor, the shoulder run-on margin can reduce
                    # both commands to 1-2 ticks. Extend first to make room
                    # for the shoulder, then replan from actual feedback.
                    if (not offset_near and not refining and offset_fits is not None
                            and -tip_delta[0]>3. and tip_delta[1]>GRIP_TRIM_AIM_MM
                            and max(abs(v-u) for u,v in zip(a,goal))<WAREHOUSE_DESCENT_MIN_TICKS
                            and (clearance_origin is None or a[1]-clearance_origin>=WAREHOUSE_DESCENT_MIN_TICKS)):
                        s,e=a
                        for ee in range(min(end[1],e+10),e+WAREHOUSE_DESCENT_MIN_TICKS-1,-1):
                            lead=(s,ee)
                            follow=(s+WAREHOUSE_DESCENT_MIN_TICKS,ee)
                            if (follow[0]>end[0] or tip(self.model,lead)[0]>endpoint[0]+.5
                                    or not allowed(lead) or not allowed_at(lead,follow)
                                    or not all(offset_fits((s,v)) for v in range(e,ee+3))):
                                continue
                            goal,mode=lead,'elbow_clearance_before_lowering'
                            clearance_origin=e
                            break
                    if goal!=last:
                        self.emit('grip_offset_step',mode=mode,near=offset_near,actual=a,goal=goal,
                                  step_ticks=[v-u for u,v in zip(a,goal)],
                                  forward_left_mm=round(float(-tip_delta[0]),2),
                                  down_left_mm=round(float(tip_delta[1]),2))
                if balance is not None:
                    phase,origin,requested,until=balance
                    failed=None
                    settled=True
                    shoulder_delta=a[0]-origin[0]
                    shoulder_error=abs(a[0]-requested[0])
                    if loaded_descent:
                        shoulder_limit=PLACEMENT_REBALANCE_SHOULDER_TOLERANCE_TICKS
                        # The tolerance exceeds the lead itself. Require actual
                        # forward motion before anchoring the elbow to this pose.
                        shoulder_ready=shoulder_error<=shoulder_limit and shoulder_delta>0
                    elif upper_entry:
                        shoulder_limit=UPPER_DESCENT_SHOULDER_TOLERANCE_TICKS
                        shoulder_ready=shoulder_error<=shoulder_limit and shoulder_delta>=WAREHOUSE_DESCENT_MIN_TICKS
                    else:
                        shoulder_limit=FINAL_PICK_SHOULDER_RECOIL_TICKS
                        shoulder_ready=a[0]>=requested[0]-2
                    adjusted_elbow=None
                    if ((near_pick_recovery or upper_entry) and phase=='elbow' and a[0]!=requested[0]
                            and abs(shoulder_delta)<=shoulder_limit):
                        # Hold the measured shoulder instead of fighting its
                        # small recoil. Shorten the elbow leg if needed.
                        adjusted_elbow=next(((a[0],e) for e in range(requested[1],max(a[1],origin[1]+minimum_elbow_gain-1),-1)
                                             if allowed_at(a,(a[0],e),pick_recovery=True,
                                                           shoulder_recoil=FINAL_PICK_SHOULDER_RECOIL_TICKS)),None)
                        if upper_entry and adjusted_elbow is None and a[1]-origin[1]>=minimum_elbow_gain and allowed_balance(a,a):
                            adjusted_elbow=a
                    if near_pick_recovery or hover_recovery or upper_entry or stack_leg:
                        axis=2 if phase=='shoulder' else 3
                        sample=(phase,a) if (self.bus.read2(axis,58)&1023)==0 else None
                        settled=sample is not None and sample==balance_sample
                        balance_sample=sample
                    if not can_rebalance or now>until:
                        failed='clearance_or_jaw' if not can_rebalance else 'feedback_timeout'
                    elif upper_entry and phase=='elbow' and abs(shoulder_delta)>shoulder_limit:
                        failed='shoulder_recoil_above_limit'
                    elif phase=='shoulder' and shoulder_ready and settled and (not stack_leg or shoulder_delta>=2):
                        top=min(a[1]+(10 if stack_leg else 12 if upper_entry else 13),end[1])
                        if loaded_descent:
                            elbow=placement_elbow_goal(a,end,allowed_balance,seating=stack_leg)
                        else:
                            elbow=next(((a[0],e) for e in range(top,a[1]+10,-1)
                                        if allowed_balance(a,(a[0],e))),None) if near_pick_recovery else (a[0],top)
                        if elbow is not None and (loaded_descent or
                                (elbow[1]-a[1]>=11 and allowed_balance(a,elbow))):
                            balance=('elbow',a,elbow,now+DESCENT_REBALANCE_WAIT_S)
                            goal=elbow
                            self.emit('arm_descent_rebalance_elbow',actual=a,goal=elbow,
                                      requested_elbow_tick=top,selected_elbow_step=elbow[1]-a[1],
                                      shoulder_goal_tick=requested[0],shoulder_error_ticks=shoulder_error,
                                      shoulder_tolerance_ticks=shoulder_limit,minimum_elbow_gain_ticks=minimum_elbow_gain,
                                      feedback_wait_s=DESCENT_REBALANCE_WAIT_S)
                        elif loaded_descent:
                            # The shoulder may settle at a different pose than
                            # predicted. Return to checked coordinated motion.
                            balance=None
                            goal=descent_goal(a,end,a,allowed,paired=True)
                            self.emit('arm_descent_rebalance_replanned',actual=a,discarded_goal=(a[0],top),
                                      goal=goal,target=end,reason='no_elbow_only_step')
                        else:
                            failed='elbow_path'
                    elif phase=='elbow' and a[1]-origin[1]>=minimum_elbow_gain and settled:
                        self.emit('arm_descent_rebalanced',actual=a,prior_origin=path_start,
                                  elbow_gain_ticks=a[1]-origin[1],minimum_elbow_gain_ticks=minimum_elbow_gain)
                        path_start=tuple(min(v,g-1) for v,g in zip(a,end))
                        best=0.
                        progress_at=now
                        pick_reanchored=near_pick_recovery or upper_entry or stack_leg
                        if upper_entry or hover_recovery:
                            elbow_at=now
                            elbow_best=a[1]
                            upper_recovery_reason=None
                        balance=None
                    elif adjusted_elbow is not None:
                        # This leg passed the original radial checks at all
                        # corners. Keep that original corridor when it rejoins
                        # the descent rather than using the overhead reserve.
                        overhead_enabled=False
                        balance=('elbow',origin,adjusted_elbow,until)
                        goal=adjusted_elbow
                        self.emit('arm_descent_shoulder_recoil_accepted',actual=a,shoulder_delta_ticks=shoulder_delta,
                                  allowance_ticks=shoulder_limit,discarded_goal=requested,goal=goal)
                    elif (allowed_balance(a,requested) and (not (near_pick_recovery or upper_entry) or phase!='elbow'
                                                           or a[0]==requested[0])):
                        goal=requested
                    elif loaded_descent and phase=='elbow':
                        # If the active step no longer fits, never extend its
                        # deadline or reissue the unreachable goal.
                        goal=placement_elbow_goal(a,(end[0],requested[1]),allowed_balance,seating=stack_leg)
                        if goal is not None:
                            balance=('elbow',origin,goal,until)
                        else:
                            balance=None
                            goal=descent_goal(a,end,a,allowed,paired=True)
                        self.emit('arm_descent_rebalance_replanned',actual=a,discarded_goal=requested,
                                  goal=goal,target=end,reason='elbow_path_changed')
                    elif (near_pick_recovery and phase=='elbow' and not balance_replanned
                          and can_rebalance and end[0]>a[0] and end[1]>a[1]):
                        # Discard the old elbow setpoint after recoil. Try a
                        # new paired step using the original path checks.
                        candidate=descent_goal(a,end,a,allowed,extra=True,elbow_takeup=True,paired=True)
                        if candidate is not None:
                            balance_replanned=True
                            balance=None
                            path_start=a
                            best=0.
                            progress_at=now
                            pick_reanchored=True
                            goal=candidate
                            self.emit('arm_descent_rebalance_replanned',actual=a,discarded_goal=requested,
                                      goal=goal,target=end)
                        else:
                            failed='remaining_path'
                    else:
                        failed='remaining_path'
                    if failed is not None:
                        self.emit('arm_descent_rebalance_failed',phase=phase,cause=failed,actual=a,goal=requested,
                                  target=end,shoulder_error_ticks=shoulder_error,shoulder_delta_ticks=shoulder_delta,
                                  shoulder_tolerance_ticks=shoulder_limit,settled=settled,
                                  elbow_gain_ticks=a[1]-origin[1],minimum_elbow_gain_ticks=minimum_elbow_gain,
                                  feedback_wait_s=DESCENT_REBALANCE_WAIT_S,
                                  recovery_jaw_load=self.bus.read2(4,60)&1023)
                        balance=None
                        if loaded_descent and failed!='clearance_or_jaw':
                            # A missed single-axis step is not an endpoint.
                            # Refresh the pose and run the monitor before rejoining.
                            placement_retry=(phase,failed,requested)
                            continue
                        if upper_entry:
                            raise Stop('ARM_STALLED','창고 상단 접근 중 어깨 선행 또는 팔꿈치 재구동을 확인하지 못했습니다.',
                                       details=dict(phase=phase,cause=failed,actual=a,goal=requested,target=end,
                                                    shoulder_error_ticks=shoulder_error,shoulder_delta_ticks=shoulder_delta,
                                                    shoulder_tolerance_ticks=shoulder_limit,settled=settled,
                                                    elbow_gain_ticks=a[1]-origin[1],
                                                    minimum_elbow_gain_ticks=minimum_elbow_gain,
                                                    feedback_wait_s=DESCENT_REBALANCE_WAIT_S,
                                                    jaw_load=self.bus.read2(4,60)&1023,minimum_z_mm=recovery_floor))
                        if near_pick_recovery:
                            raise Stop('ARM_STALLED','하강 보정 후 안전한 여유 안에서 다음 관절 움직임을 확인하지 못했습니다.')
                if (loaded_descent and not reached and balance is None and
                        (placement_retry or now-progress_at>DESCENT_NO_PROGRESS_LIMIT_S)):
                    if placement_retry is None:
                        placement_retry=('paired','no_progress',last)
                        continue
                    phase,cause,discarded=placement_retry
                    placement_retry=None
                    # A new command is not progress. Allow another recovery
                    # only after the measured arm has closed part of the gap.
                    remaining=tuple(abs(g-v) for g,v in zip(end,a))
                    if retry_remaining is None or (sum(remaining)<=sum(retry_remaining)-2 and
                            all(d<=2 or d<=previous-2 for d,previous in zip(remaining,retry_remaining))):
                        origin=tuple(min(v,g-1) for v,g in zip(a,end))
                        def retry_allowed(pair):
                            return (pair!=discarded and pair!=a and allowed(pair)
                                    and all(v<=g<=max(v,t) for v,g,t in zip(a,pair,end))
                                    and tip(self.model,pair)[1]>=endpoint[1]-.5)
                        candidate=descent_goal(origin,end,a,retry_allowed,paired=True)
                        if candidate is not None:
                            path_start=origin
                            pick_reanchored=True
                            best=0.
                            progress_at=now
                            resend_at=now
                            retry_remaining=remaining
                            balance_sample=None
                            lag=False
                            last=None
                            goal=candidate
                            self.emit('placement_descent_resumed',zone=self.region.zone,level=self.region.level,
                                      phase=phase,cause=cause,actual=a,discarded_goal=discarded,
                                      goal=goal,target=end,remaining_ticks=remaining)
                waiting_for_elbow=(last is not None and abs(last[0]-a[0])<WAREHOUSE_DESCENT_MIN_TICKS
                                   and last[1]>a[1])
                if upper_entry and lag and balance is None and not reached:
                    # The 84 mm waypoint used to be excluded by the 51–65 mm
                    # target and 91 mm current-height limits of the lower leg.
                    # Retain its own corridor, including 8 mm above the waypoint.
                    upper_recovery_reason=(
                        'waypoint_in_tolerance' if waypoint_ok else
                        'outside_recovery_window' if not pick_window else
                        'elbow_progress' if now-elbow_at<=1.1 else
                        'not_waiting_for_elbow' if last is None or abs(last[0]-a[0])>=WAREHOUSE_DESCENT_MIN_TICKS
                        or last[1]-a[1]<WAREHOUSE_DESCENT_MIN_TICKS else
                        'shoulder_moving' if self.bus.read2(2,58)&1023 else None)
                # Only re-arm after a verified elbow recovery. A fixed joint
                # must never walk the shoulder down by itself.
                repeat_hover=(hover_recovery and hover_lead_origin is not None and
                              balance is None and goal is None and not reached and lag and
                              now-elbow_at>1.1 and waiting_for_elbow and
                              a[1]-hover_lead_origin[1]>=minimum_elbow_gain and
                              last[1]-a[1]>=WAREHOUSE_DESCENT_MIN_TICKS and
                              (self.bus.read2(2,58)&1023)==0)
                if (balance is None and goal is None and not reached and lag and can_rebalance and
                        (not upper_entry or upper_recovery_reason is None) and
                        (not near_pick_recovery or waiting_for_elbow) and
                        (not hover_recovery or (waiting_for_elbow and (self.bus.read2(3,58)&1023)==0)) and
                        (upper_entry or repeat_hover or balance_attempts<(2 if loaded_bay_seating or stack_leg else 1))):
                    # Another upper lead is possible only after the preceding
                    # cycle measured elbow progress and reset its clock.
                    if stack_leg:
                        offset=None
                        if (tip_delta[1]>tolerances[1] and last is not None and last[1]>a[1]
                                and (self.bus.read2(3,58)&1023)==0):
                            offset=placement_shoulder_lead(a,end,allowed_balance,
                                    lambda lead:tip(self.model,lead)[1]>=endpoint[1],seating=True)
                    elif loaded_descent:
                        offset=placement_shoulder_lead(a,end,allowed_balance,clear_height,repeat=repeat_hover)
                    else:
                        offset=descent_unload_shoulder(a,end,allowed_balance,clear_height,
                                                       steps=(6,8,10) if upper_entry else (10,12,14))
                    if upper_entry and offset is None:
                        upper_recovery_reason='no_checked_shoulder_elbow_path'
                    if offset is not None:
                        balance_attempts+=1
                        if hover_recovery:
                            hover_lead_origin=a
                        balance_sample=None
                        balance=('shoulder',a,offset,now+DESCENT_REBALANCE_WAIT_S)
                        goal=offset
                        self.emit('arm_descent_rebalance_shoulder',actual=a,goal=offset,holding=gripped,
                                  stack_leg=stack_leg,above_target_mm=float(tip_delta[1]),remaining_elbow_ticks=end[1]-a[1],
                                  final_warehouse_pick=near_pick_recovery,upper_entry=upper_entry,
                                  previous_command=last,attempt=balance_attempts,
                                  elbow_idle_s=round(now-elbow_at,3) if upper_entry or hover_recovery else None,
                                  recovery_jaw_load=self.bus.read2(4,60)&1023)
                if not reached and balance is None and now-progress_at>DESCENT_NO_PROGRESS_LIMIT_S:
                    if offset_trim:
                        tolerances=(GRIP_OFFSET_POSITION_LIMIT_MM,)*2
                    self.emit('arm_descent_stalled',start=start,target=end,actual=a,command=last,
                              upper_recovery_reason=upper_recovery_reason,jaw_load=self.bus.read2(4,60)&1023,
                              no_progress_limit_s=DESCENT_NO_PROGRESS_LIMIT_S,
                              recovery_minimum_z_mm=recovery_floor if upper_entry else None,
                              feedback=[dict(goal=self.bus.read2(j,42),speed=self.bus.read2(j,58),
                                             load=self.bus.read2(j,60)&1023) for j in (2,3)],
                              balance_attempts=balance_attempts,offset_attempts=offset_attempts,
                              tick_error=measured_ticks,tick_limit=tick_limit,position_limits_mm=tolerances,
                              remaining_ticks=[g-v for v,g in zip(a,end)],
                              remaining_radial_mm=round(float(-tip_delta[0]),2),
                              above_target_mm=round(float(tip_delta[1]),2))
                    reason=('관절을 다시 맞춰도 하강 자세가 확인되지 않았습니다.' if balance_attempts else
                            '하강 중 목표에 도달하기 전에 관절 움직임이 멈췄습니다.')
                    if offset_trim:
                        reason=f'집기 추가 보정 중 관절 진행이 {DESCENT_NO_PROGRESS_LIMIT_S:g}초 넘게 멈췄습니다.'
                        raise Stop('ARM_STALLED',reason,details=dict(phase='grip_offset',actual=a,target=end,
                                   tick_error=measured_ticks,tick_limit=tick_limit,offset_attempts=offset_attempts,
                                   error_mm=delta.tolist(),limits_mm=tolerances,stall_seconds=now-progress_at))
                    raise Stop('ARM_STALLED',reason)
                if (takeup and empty_overhead and not overhead_enabled and
                        a[0]-start[0]<=2 and a[1]-start[1]<=2):
                    # The elbow swings outward while taking up slack. Permit
                    # that small extra arc only well above the cube, while the
                    # fingers are open. Below 51 mm the original range applies.
                    overhead_enabled=True
                    self.emit('arm_descent_overhead_recover',actual=a,radial_limit_mm=min(182.,radial[1]+5.))
                if goal is None and not reached:
                    goal=descent_goal(path_start,end,a,allowed,extra=lag,elbow_takeup=takeup,
                                      paired=far_pair or loaded_takeup or pick_reanchored)
                    # At the outer edge the elbow can have no usable head
                    # start. Let the shoulder create room on a checked path.
                    if (loaded_descent and balance is None and a[0]<end[0] and
                            (goal is None or (goal[0]==a[0] and goal[1]-a[1]<3))):
                        paired_goal=descent_goal(a,end,a,allowed,paired=True)
                        if paired_goal is not None and paired_goal[0]>a[0]:
                            goal=paired_goal
                    if (goal is None and upper_entry and a[1]==start[1] and
                            a[0]-start[0]<WAREHOUSE_DESCENT_MIN_TICKS and
                            min(t-q for t,q in zip(end,a))>=WAREHOUSE_DESCENT_MIN_TICKS):
                        # Near the ceiling, an elbow-only start may have less
                        # than three ticks of headroom. Check both legs first.
                        step=WAREHOUSE_DESCENT_MIN_TICKS
                        lead=(a[0]+step,a[1])
                        if allowed(lead) and allowed_at(lead,(lead[0],lead[1]+step)):
                            goal=lead
                            if goal!=last:
                                self.emit('warehouse_descent_shoulder_first',actual=a,goal=goal,
                                          min_step_ticks=step,vertical=vertical)
                    if loaded_takeup and goal is not None and goal!=last:
                        self.emit('zone1_loaded_descent_takeup',actual=a,goal=goal)
                if goal is None:
                    goal=a
                if approach_step:
                    filtered=warehouse_descent_step(a,goal,end)
                    if filtered!=goal:
                        goal=filtered if allowed_balance(a,filtered) else a
                if goal[0]==a[0] and goal[1]>a[1] and last_report!='elbow':
                    self.emit('arm_descent_wait',waiting_for='elbow',actual=a)
                    last_report='elbow'
                elif goal[1]==a[1] and goal[0]>a[0] and last_report!='shoulder':
                    self.emit('arm_descent_wait',waiting_for='shoulder',actual=a)
                    last_report='shoulder'
                # Only ordinary descent may keep/reissue a demand. The explicit
                # braking, seating and shoulder-first phases own their targets.
                ordinary=(not reached and balance is None and offset_phase is None and not offset_trim
                          and last is not None and descent_origin is not None and goal!=a)
                if (ordinary and not lag and goal!=last
                        and max(abs(x-y) for x,y in zip(a,descent_origin))<=1
                        and max(abs(x-y) for x,y in zip(goal,last))<=1
                        and all(g>=v for g,v in zip(last,a)) and allowed(last)):
                    goal=last
                resend=(ordinary and lag and goal==last and max(g-v for g,v in zip(goal,a))>=3
                        and (resend_at is None or resend_at<progress_at) and allowed(goal))
                if goal!=last or resend:
                    if resend:
                        resend_at=now
                        self.emit('arm_descent_refresh',actual=a,goal=goal,stalled_s=round(now-progress_at,3))
                    if takeup and last is not None and goal[0]==a[0] and goal[1]-a[1]>=10:
                        self.emit('arm_descent_elbow_recover',actual=a,goal=goal)
                    self.used.update((2,3))
                    touched=True
                    try:
                        self.executor.grouped_arm_goal({2:goal[0],3:goal[1]})
                    except RuntimeError as e:
                        if str(e)!='Goal register was not confirmed' or retries:
                            raise
                        retries+=1
                        self.freeze((2,3))
                        last=None
                        self.cancel.wait(.045)
                        continue
                    last=goal
                    descent_origin=a
                self.cancel.wait(.038)
            raise Stop('ARM_DEADLINE','하강 중 팔이 확인 시간 안에 목표 위치에 도달하지 못했습니다.')
        finally:
            if touched:
                self.freeze((2,3))
            if offset_boosted:
                self.bus.write2(3,46,56)
            for j,v in speeds.items():
                if 1<=v<=1500:
                    self.bus.write2(j,46,v)

    def arm_at(self,x,z,radial,vertical,gripped=False,**options):
        return self.arm(solve(self.model,x,z,self.q()[1:3]),radial,vertical,gripped,**options)

    def arm_seat_at(self,x,z,radial,vertical):
        return self.arm(solve(self.model,x,z,self.q()[1:3]),radial,vertical,True,seat_precision=True)

    def to_high(self,hold=None,startup=False):
        q=self.q()
        s,e=q[1:3]
        def ready(p):
            if startup and hold is None and self.held is None:
                return self.empty_ready_at_height(p)
            return self.travel_ready(p,hold is not None)
        if ready(q):
            if hold is not None:
                self.ensure_visible(high=True)
            return
        loaded=hold is not None
        transport=dict(transport_raise=True) if loaded else {}
        waypoint=dict(transport_raise=True,before_travel_height=True) if loaded else {}
        if startup and not loaded and self.held is None:
            waypoint['startup_waypoint']=True
        x,z=tip(self.model,(s,e))
        near_route=loaded and hold.get('near_pick') and x<=152. and z>=42.
        if x>185:
            if loaded or not (x<=213 and z>=34 and EXTENDED_EMPTY_PAN_MIN<=q[0]<=EXTENDED_EMPTY_PAN_MAX and q[3]>=465):
                raise Stop('NO_TRAVEL_PATH','현재 위치에서 벽을 넘길 수 있는 상승 경로가 없습니다.')
            # Only the known last warehouse pocket may use extended empty
            # recovery. Rise first, then retract before any yaw or drive.
            rg=(171.,214.)
            zg=(33.,99.)
            for xx,zz in ((min(x,207.),max(z+8,51.)),(197.,58.),(183.,65.)):
                self.arm_at(xx,zz,rg,zg)
            x,z=tip(self.model,self.q()[1:3])
        if near_route and z<83.:
            # The nearby cube starts further inward. Lift through one
            # checked corridor instead of imposing a nearly radial stop
            # at 67 mm that leaves no lead for the shoulder under load.
            self.arm_at(max(136.,x),86.,(126.,161.),(max(36.,min(60.,z-4.)),103.),True,**waypoint)
            x,z=tip(self.model,self.q()[1:3])
        if z<(64. if loaded else 61.):
            rr=(min(x-6.,140.),min(185.,x+7.))
            self.arm_at(x-1.5,67.,rr,(max(30.,z-2.5),83.),loaded,**(transport if loaded else waypoint))
            x,z=tip(self.model,self.q()[1:3])
        # Near the left wall the first movement above the load is upward,
        # with tightly limited forward reach. Retract only after it clears.
        if z<86. and not (startup and not loaded and x<=164. and z>=81.):
            if startup and not loaded and x>171. and z>=61.:
                # Give both axes room to lead within the warehouse pocket.
                self.arm(solve(self.model,159.,86.,self.q()[1:3]),
                         (120.,198.),(55.,105.),empty_recovery=True)
            else:
                self.arm_at(min(x,159.),86.,(120.,min(185.,x+14.)),
                            (61. if loaded else min(61.,z-1.),100.),loaded,**waypoint)
        if loaded:
            self.axis(5,self.p['marker_tilt'],True)
        # An empty arm may start above travel height after power-up. Only
        # its return path uses this ceiling. Turning still requires ready().
        height_limit = EMPTY_STARTUP_PATH_CEILING_MM if startup and not loaded and self.held is None else 132.
        self.arm(tuple(self.p['high']),(105.,185.),(80.,height_limit),loaded,
                 empty_recovery=startup and not loaded,**transport)
        if not ready(self.q()):
            if startup and not loaded:
                # Encoder feedback can settle into the travel band just
                # after arm() freezes. Do not move the base while waiting.
                good=0
                for _ in range(5):
                    self.cancel.wait(.065)
                    q=self.guard(force=True)
                    good=good+1 if ready(q) else 0
                    if good==2:
                        self.emit('warehouse_empty_travel_settled',pose=q)
                        return
            raise Stop('TRAVEL_HEIGHT','실측 운반 높이까지 올라가지 않았습니다.')

    def check_hold(self):
        q=self.q()
        if (self.held is None or abs(q[3]-self.held['tick'])>3 or self.bus.read2(4,42)!=392):
            raise Stop('HOLD_CHANGED','운반 중 집게 폭이나 목표 눈금이 변했습니다.')
        return q

    def ensure_visible(self,high):
        f,a=self.fresh()
        b=vis.cargo(a,high)
        if b is None and not high:
            b=vis.cargo(a,True)
        if (b is None and not high and self.region=='warehouse' and self.single_cube_recipe is not None
                and self.single_cube_recipe.get('mode') in ('stack','stack_third') and self.held is not None):
            self.check_hold()
            b=vis.warehouse_occluded_cargo(a)
        if b is None:
            raise Stop('CUBE_NOT_VISIBLE','새 영상에서 집게에 든 큐브가 확인되지 않았습니다.')
        return b

    def measured_tip(self,ticks):
        """Reuse geometry only. Never cache a grip, camera, or permission to move."""
        pair=tuple(ticks)
        cached=getattr(self,'_tip_sample',None)
        if cached is not None and cached[0] is self.model and cached[1]==pair:
            return cached[2]
        if len(pair)!=2 or not all(math.isfinite(t) for t in pair):
            raise ValueError('관절 위치 측정값이 유효하지 않습니다.')
        point=tip(self.model,pair)
        if not all(math.isfinite(t) for t in point):
            raise ValueError('집게 위치 계산값이 유효하지 않습니다.')
        self._tip_sample=(self.model,pair,point)
        return point

    def road_margin(self,height,holding):
        drop=self.cfg['limits']['link_clearance_radius_mm']
        if holding:
            drop=max(drop,math.sqrt(3.)*self.cfg['cube']['edge_mm'])
        return height-self.cfg['geometry']['floor_z_mm']-drop-self.p['wall_mm']

    def travel_failures(self,q,holding,*,turn=False):
        """Check the modeled sweep at measured feedback, independent of taught targets."""
        try:
            x,z=self.measured_tip(q[1:3])
        except ValueError as e:
            return dict(geometry=str(e))
        failures={}
        if not empty_ready_in_band(*q[1:3]):
            failures['arm_envelope']=dict(actual=q[1:3],limits=EMPTY_READY_BAND)
        if holding:
            # The longer elbow sweep is approved for turning only.
            limit=self.turn_elbow_limit() if turn else TRAVEL_BAND[1][1]
            if q[2]>limit:
                failures['elbow_ticks']=dict(actual=q[2],max=limit)
        if holding or not self.empty_ready_at_height(q):
            if not 118.<=x<=139.:
                failures['depth_mm']=dict(actual=x,min=118.,max=139.)
            ceiling=134.
            if holding and turn:
                if getattr(self,'_sweep_limit',None) is None:
                    self._sweep_limit=max(ceiling,tip(self.model,(TRAVEL_BAND[0][0],limit))[1])
                ceiling=self._sweep_limit
            if not EMPTY_READY_MIN_MM<=z<=ceiling:
                failures['height_mm']=dict(actual=z,min=EMPTY_READY_MIN_MM,max=ceiling)
        margin=self.transport_turn_wall_margin(q[1:3]) if holding and turn else self.road_margin(z,holding)
        # A positive gap is not a fault. Reject only invalid geometry or contact.
        if not math.isfinite(margin) or margin<=0.:
            failures['road_wall_intersection']=dict(gap_mm=margin)
        return failures

    def transport_turn_wall_margin(self,arm):
        return self.road_margin(self.measured_tip(arm)[1],True)

    def turn_elbow_limit(self):
        return TRAVEL_BAND[1][1]

    def travel_ready(self,q,holding=True,*,turn=False):
        return not self.travel_failures(q,holding,turn=turn)

    def can_drive(self,q,*,left,holding):
        if holding!=(self.held is not None) or not self.travel_ready(q,holding):
            return False
        if holding:
            return True  # check_hold() verifies the live latch and width before wheel power.
        if left and not 20<=q[0]<=78:
            return False
        return self.empty_travel_jaw(q)

    def empty_travel_jaw(self,q):
        return (vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                and vis.WAREHOUSE_PREP_OPEN_MIN_TICK-1<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK)

    def can_rotate(self,q,holding):
        return (holding==(self.held is not None) and self.travel_ready(q,holding,turn=True)
                and (holding or self.empty_travel_jaw(q)))

    def can_grasp(self,q,radial,vertical):
        x,z=self.measured_tip(q[1:3])
        return (self.held is None and self.region=='warehouse'
                and radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1])

    def can_release(self,q,reference,window):
        # The caller supplies the verified seating pose, never just a target.
        point=self.measured_tip(q[1:3])
        seat=self.measured_tip(reference[1:3])
        return (self.held is not None and max(abs(a-b) for a,b in zip(q,reference))<=2
                and max(abs(a-b) for a,b in zip(point,seat))<=window)

    def empty_ready_at_height(self,q):
        return (self.held is None and empty_ready_in_band(*q[1:3])
                and self._warehouse_hold_clearance(q[1:3]))

    def _warehouse_hold_clearance(self,ticks,*,correcting=False):
        try:
            x,z=self.measured_tip(ticks)
        except ValueError:
            return False
        lower=EMPTY_CORRECTION_MIN_MM if correcting else EMPTY_READY_MIN_MM
        return 118.<=x<=139. and lower<=z<=134.

    def warehouse_correction_path_clear(self,start,target):
        corners=((start[0],target[1]),(target[0],start[1]))
        return (self._warehouse_hold_clearance(target) and
                all(self._warehouse_hold_clearance(t,correcting=True)
                    for t in chain(arm_tick_path(start,target),corners)))

    def empty_warehouse_pan_ready(self,q,target):
        return (self.region=='warehouse' and 925<=target<=986
                and (warehouse_start_pan_ok(q[0]) or getattr(self,'starting_from_loading_view',lambda p:False)(q))
                and vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                and vis.WAREHOUSE_PREP_OPEN_MIN_TICK-1<=self.bus.read2(4,42)<=vis.WAREHOUSE_MAX_OPEN_TICK
                and self.empty_ready_at_height(q))

    def check_warehouse_survey_pose(self,q,origin):
        if self.region!='warehouse' or self.held is not None:
            raise Stop('WAREHOUSE_BOUNDARY_UNKNOWN','창고 쪽 빈 집게 자세에서만 테두리를 재탐색할 수 있습니다.')
        for axis,value,limits in zip(('shoulder','elbow','pan','tilt','jaw'),
                                    (q[1],q[2],q[0],q[4],q[3]),
                                    WAREHOUSE_SURVEY_BAND+(EMPTY_WAREHOUSE_START_PAN,(607,647),(465,481))):
            if not limits[0]<=value<=limits[1]:
                raise Stop('WAREHOUSE_BOUNDARY_UNKNOWN','창고 재탐색 자세가 허용 범위를 벗어났습니다.',
                           details=dict(axis=axis,actual_tick=value,limits_ticks=limits,pose=q))
        if not self.empty_ready_at_height(q):
            raise Stop('WAREHOUSE_BOUNDARY_UNKNOWN','창고 재탐색 중 집게 끝 여유를 확인하지 못했습니다.',
                       details=dict(pose=q,depth_limits_mm=(118,139),height_limits_mm=(116,134)))
        drift=max(abs(q[j]-origin[j]) for j in (1,2,3))
        if drift>3:
            raise Stop('WAREHOUSE_BOUNDARY_UNKNOWN','창고 재탐색 중 팔이나 집게 위치가 바뀌었습니다.',
                       details=dict(origin=origin,pose=q,drift_ticks=drift,limit_ticks=3))
        return q

    def prepare_empty_pan(self,q,target):
        return q

    def axis(self,id,target,holding=False,*,hold_check=None,warehouse_survey_origin=None):
        if id==1:
            target=pan_goal(target)
        q=self.guard(force=True)
        check_hold=self.check_hold if hold_check is None else hold_check
        if warehouse_survey_origin is not None:
            if holding or not (id==1 and 938<=target<=986 or id==5 and 607<=target<=647):
                raise Stop('TRAVEL_HEIGHT','빈 집게로 창고 안을 둘러보는 각도만 허용합니다.')
            self.check_warehouse_survey_pose(q,warehouse_survey_origin)
        elif id==1:
            warehouse=not holding and self.held is None and self.region=='warehouse' and 925<=target<=986
            if warehouse and not (warehouse_start_pan_ok(q[0]) or 20<=q[0]<=78):
                lo,hi=EMPTY_WAREHOUSE_START_PAN
                raise Stop('TRAVEL_HEIGHT',f'창고 회전 전 좌우 회전축 {q[0]}눈금 (창고 쪽 허용 {lo}~{hi}, 적재 쪽 20~78).',
                           details=dict(stop_condition='warehouse_start_pan',pose=q,target=target,
                                        actual_tick=q[0],limits_ticks=EMPTY_WAREHOUSE_START_PAN))
            if warehouse and not self.can_rotate(q,False):
                q=self.prepare_empty_pan(q,target)
            if not self.can_rotate(q,holding):
                raise Stop('TRAVEL_HEIGHT','회전 전 집게 위치 또는 출발 자세를 확인하지 못했습니다.',
                           details=dict(pose=q,target=target,warehouse_entry=warehouse,holding=holding,
                                        failed_checks=self.travel_failures(q,holding,turn=True)))
        if holding:
            check_hold()
        if abs(q[id-1]-target)<=4:
            return
        self.used.add(id)
        g={1:q[0],5:q[4]}
        g[id]=target
        def watch():
            nonlocal q
            r=self.guard()
            if warehouse_survey_origin is not None:
                self.check_warehouse_survey_pose(r,warehouse_survey_origin)
            if id==1 and warehouse_survey_origin is None and not self.can_rotate(r,holding):
                raise Stop('ARM_TRACKING','회전 중 집게 또는 큐브의 통과 여유가 부족합니다.',
                           details=dict(pose=r,travel_band=EMPTY_READY_BAND))
            if max(abs(r[j]-q[j]) for j in (1,2))>3:
                # During an empty high tilt the elbow may settle after withdrawal.
                # Require a second stationary reading inside the same clear corridor.
                if (holding or id!=5 or warehouse_survey_origin is not None or
                        not self.can_rotate(q,False) or not self.can_rotate(r,False)):
                    raise Stop('ARM_TRACKING','카메라 조정 중 팔 높이가 바뀌었습니다.',
                               details=dict(origin=q,pose=r,failed_checks=self.travel_failures(r,holding)))
                again=self.guard(force=True)
                if not self.can_rotate(again,False) or max(abs(again[j]-r[j]) for j in (0,1,2,3))>2:
                    raise Stop('ARM_TRACKING','카메라 조정 중 빈 팔이 안정되지 않았습니다.',
                               details=dict(origin=q,pose=r,recheck=again,limit_ticks=2))
                q=again
            if holding:
                check_hold()
        if (id==1 and not holding and self.held is None and warehouse_survey_origin is None
                and self.region=='warehouse' and getattr(self,'starting_from_loading_view',lambda p:False)(q)
                and target==self.p['warehouse_pan'] and self.empty_warehouse_pan_ready(q,target)):
            previous_speed=self.bus.read2(1,46)
            started=time.monotonic()
            try:
                self.cam._prepare((1,),[('warehouse_return',g)],speed=226)
                self.cam.move('warehouse_return',g,(1,),monitor=watch,rate_deg_s=30)
            except Exception:
                self.freeze((1,))
                raise
            finally:
                self.bus.write2(1,46,previous_speed)
            self.emit('warehouse_return_complete',start_pan=q[0],target_pan=target,
                      rate_deg_s=30,elapsed_s=round(time.monotonic()-started,3))
        else:
            self.cam._prepare((id,),[('loading_station',g)],speed=113 if id==1 else 92)
            self.cam.move('loading_station',g,(id,),monitor=watch,rate_deg_s=15 if id==1 else 18)
        if holding and id==1:
            self.ensure_visible(True)

    def prepare_pulse_pose(self,q,*,left,holding):
        return q

    def pulse_travel_band(self,q,*,left,holding):
        return TRAVEL_BAND

    def pulse(self,sign,error,left,holding=False,precision=False,stationary_samples=0,trim_duration=None,
              approach_duration=None,short_correction=False):
        q=self.guard(force=True)
        if trim_duration is not None and (left or holding or self.region!='warehouse'
                                          or not .05<=trim_duration<=.10):
            raise Stop('WHEEL_TIMING','짧은 차체 보정 범위를 벗어났습니다.')
        if holding!=(self.held is not None):
            raise Stop('TRAVEL_HEIGHT','주행 요청과 파지 상태가 다릅니다.',
                       details=dict(pose=q,holding=holding,has_cargo=self.held is not None))
        ready=self.can_drive(q,left=left,holding=holding)
        if not ready:
            self.prepare_pulse_pose(q,left=left,holding=holding)
            q=self.guard(force=True)
        if holding:
            q=self.check_hold()
        if (not ready or holding) and not self.can_drive(q,left=left,holding=holding):
            raise Stop('TRAVEL_HEIGHT','주행 전 집게 상태 또는 벽 통과 여유가 부족합니다.',
                       details=dict(phase='before_base_pulse',pose=q,holding=holding,left=left,
                                    has_cargo=self.held is not None,jaw_tick=q[3],
                                    failed_checks=self.travel_failures(q,holding)))

        if approach_duration is not None and (trim_duration is not None or left or holding or
                self.region!='warehouse' or self.held is not None or
                not 465<=q[3]<=481 or approach_duration not in (.18,.24,.30)):
            raise Stop('WHEEL_TIMING','빈 팔과 확인된 큐브에만 창고 접근 동작을 사용할 수 있습니다.')
        if self.drive is None:
            self.drive=load_robot()
        step=.43 if error>75 else .32 if error>32 else .21 if error>15 else .15
        speed=.22 if error>23 else .20
        if precision:
            step=.095 if error<=11 else .135 if error<=18 else step
            speed=.22
        if stationary_samples and precision and not left and not holding:
            # A 95 ms command can be consumed by track take-up. Give it a
            # little more time only after the same target has not moved.
            step=max(step,.135 if stationary_samples==1 else .17)
        if trim_duration is not None:
            step=float(trim_duration)
        if approach_duration is not None:
            step,speed=approach_duration,.22
        if short_correction:
            step=min(step,.075)
        start=time.monotonic()
        try:
            self.drive.set_motors(sign*speed,sign*speed)
            self.cancel.wait(max(0.,start+step-time.monotonic()))
        finally:
            self.drive.stop()
        if time.monotonic()-start>step+.095:
            raise Stop('WHEEL_TIMING','바퀴 정지 응답이 늦었습니다.')
        self.cancel.wait(.18)
        self.guard(force=True)
        if self.region=='warehouse' and not left and not holding:
            self.last_warehouse_align_sign=sign

    def alignment_pulse(self,error,left,holding=False,*,previous_sign=None,precision=True):
        sign=1 if error>0 else -1
        if getattr(self,'replan_distance_errors',False) and previous_sign is not None and sign!=previous_sign:
            self.emit('base_distance_replanned',error_px=round(float(error),2),previous_sign=previous_sign,sign=sign)
            return self.pulse(sign,abs(error),left,holding,precision=True,short_correction=True)
        return self.pulse(sign,abs(error),left,holding,precision=precision)

    def profile(self,slot):
        return self.p['zones'][str(slot.zone)]

    def view(self,location,hold=None):
        self.region=location
        self.drive_time=0.
        self.last_pad=None
        self.wing_verified=False
        carrying=hold is not None
        if location=='warehouse':
            if abs(self.q()[0]-self.p['warehouse_pan'])>4:
                self.axis(5,self.p['marker_tilt'],carrying)
                self.axis(1,self.p['warehouse_pan'],carrying)
            self.axis(5,self.p['warehouse_tilt'],carrying)
            confirm=getattr(self,'confirm_warehouse_view',None)
            if confirm is not None:
                confirm()
        else:
            self.axis(5,self.p['marker_tilt'],carrying)
            p=self.profile(location)
            third=location==Slot(1,3) and self.single_cube_recipe is not None and self.single_cube_recipe.get('mode')=='stack_third'
            pan=(self.p['single_cube_recipes']['1:2']['approved_reference']['camera_pan_tick'] if third else
                 self.p['single_cube_recipes']['1:1']['floor_reference']['camera_pan_tick']
                 if location==Slot(1,2) and self.single_cube_recipe is not None and
                 self.single_cube_recipe.get('mode')=='stack' else p['pan'])
            self.axis(1,pan,carrying)
            if self.resume_floor_pending and carrying and location==Slot(1,1):
                # This checkpoint is admitted only at the measured floor
                # angle after the zone-1 marker pass already completed.
                self.resume_floor_pending=False
            else:
                try:
                    self.align_slot(location.zone,carrying)
                except Stop as e:
                    if not third or e.code not in ('VISION_UNSTABLE','BAY_NOT_VISIBLE'):
                        raise
                    self.emit('stack3_marker_partial',reason=str(e))
            self.axis(5,self.p['floor_tilt'],carrying)
            try:
                if not third:self.align_pad(location,carrying)
            except Stop as e:
                if not (e.code=='VISION_UNSTABLE' and location==Slot(1,2) and
                        self.single_cube_recipe is not None and self.single_cube_recipe.get('mode')=='stack'):
                    raise
                from stack_zone1 import auto_support_alignment
                auto_support_alignment(self)
        self.emit('view_ready', location=location)

    def loading_lift_confirmed(self,zone=None):
        """Use proof from this transfer only, never as evidence of a bay."""
        slot=getattr(self,'region',None)
        hold=getattr(self,'held',None)
        return bool(hold and hold.get('lift_proven') and isinstance(slot,Slot)
                    and slot==getattr(self,'destination',None)
                    and (zone is None or zone==slot.zone))

    def wall_grip_by_width(self,zone,phase):
        # Only the transfer controller has a calibrated transport width.
        return False

    def align_slot(self,zone,holding,*,symbol_approach=False):
        # A distant bay may not be in frame. Follow a positively identified
        # adjacent lane toward the requested lane; do not drive if no lane is known.
        carry=self.held is not None and holding
        previous=None
        stalled=0
        step=0
        max_step_px=LOADING_SYMBOL_MAX_STEP_PX if symbol_approach else 57.
        track=getattr(self,'_wall_track',None)
        if symbol_approach and (track is None or track.zone!=zone):
            track=WallSymbolTrack(zone)
        symbol={1:'square',2:'circle',3:'triangle'}[zone] if symbol_approach else None
        target_x=self.p['zones'][str(zone)]['guide_x']
        while symbol_approach or step<30:
            target_guide=None
            def detect(a):
                nonlocal target_guide
                marks,lanes=vis.slot_lanes(a)
                neighbor_route=None
                raw={}
                actual=None
                if symbol_approach:
                    # Re-read actual wall shapes on every frame, including
                    # after a provisional target guide has entered the track.
                    raw={z:dict(x=m['x'],y=m['y'],w=m['box'][2],shape_only=True)
                         for z,m in vis.wall_loading_symbols(a).items()}
                    neighbor_route=vis.wall_neighbor_route(zone,raw)
                    actual=raw.get(zone)
                    if actual and ((zone==1 and actual['x']<42.) or (zone==3 and actual['x']>598.)):
                        actual=None
                if symbol_approach and zone not in marks and target_guide is None:
                    extended=vis.long_loading_guides(a)
                    outlined=vis.outlined_loading_guides(a,extended)
                    marks={**outlined,**marks}
                    # A guide without a symbol can only continue a known
                    # track or be identified by a linked adjacent symbol.
                    if extended:
                        lanes=lanes+[g for g in extended if not any(abs(d['x']-g['x'])<=9. for d in lanes)]
                    if zone not in marks:
                        adjacent=vis.unique_adjacent_wall_guide(zone,marks,extended)
                        if adjacent is not None:
                            marks[zone]=adjacent
                    if zone not in marks:
                        # A visible shape identifies its own bay even when
                        # cargo covers the top of that bay's guide. Preserve
                        # the known left-to-right order and use the shape only
                        # to navigate, never as a floor placement reference.
                        ordered={**raw,**marks}
                        if sorted(ordered,key=lambda z:ordered[z]['x'])==sorted(ordered):
                            marks=ordered
                            neighbor_route=vis.wall_neighbor_route(zone,raw)
                retained,witnesses=None,()
                arrival=None
                inferred=None
                middle=None
                if symbol_approach and actual is None:
                    retained,witnesses=track.match(marks,lanes,raw)
                    if retained is None:
                        arrival=track.arrival_guide(target_x,marks,lanes,raw)
                    if zone==3 and track.confirmed_step is None:
                        inferred=vis.triangle_guide_from_circle(
                            raw,lanes,target_x,LOADING_WALL_TARGET_TOLERANCE_PX)
                    if zone==2 and retained is None and arrival is None:
                        middle=vis.middle_bay_from_flanks(
                            raw,lanes,target_x,LOADING_WALL_TARGET_TOLERANCE_PX)
                if middle is not None:
                    pick,z=middle,zone
                    neighbor_route=None
                elif inferred is not None:
                    pick,z=inferred[0],zone
                    neighbor_route=None
                elif arrival is not None:
                    pick,z=arrival,zone
                    neighbor_route=None
                elif retained is not None:
                    pick,z=retained,zone
                    neighbor_route=None
                elif neighbor_route is not None:
                    # Only a directional nudge. It cannot confirm arrival,
                    # even when a partly visible target hugs the image edge.
                    ids,direction=neighbor_route
                    z=min(ids,key=lambda candidate:abs(candidate-zone))
                    pick=raw[z]
                    target_guide=None
                elif actual is not None:
                    linked=marks.get(zone)
                    pick=(linked if linked is not None and not linked.get('shape_only')
                          and abs(linked['x']-actual['x'])<=27. and 22.<=linked['y']-actual['y']<=61.
                          else actual)
                    z=zone
                    if not pick.get('shape_only'):
                        target_guide=pick
                elif zone in marks:
                    pick=marks[zone];z=zone
                    if symbol_approach and not pick.get('shape_only'):
                        target_guide=pick
                elif symbol_approach and target_guide is not None:
                    # Keep the target's guide in this stationary sampling
                    # window when the held cube hides its symbol or a bar.
                    options=[d for d in lanes if abs(d['x']-target_guide['x'])<=12.
                             and abs(d['y']-target_guide['y'])<=14. and .69<=d['w']/target_guide['w']<=1.43]
                    if len(options)==1:
                        pick=dict(target_guide,x=options[0]['x']);z=zone
                    elif symbol_approach:
                        target_guide=None
                        nearby={i:m for i,m in {**raw,**marks}.items() if i!=zone}
                        if not nearby:
                            return None
                        z=min(nearby,key=lambda m:abs(m-zone));pick=nearby[z]
                elif marks:
                    z=min(marks,key=lambda m:abs(m-zone));pick=marks[z]
                elif previous is not None and not previous.get('shape_only'):
                    z=previous['z']
                    options=[d for d in lanes if abs(d['x']-previous['cx'])<47
                             and abs(d['y']-previous['y'])<=13 and .62<=d['w']/previous['w']<=1.5]
                    if len(options)!=1:
                        return None
                    pick=options[0]
                else:
                    return None
                cargo=vis.cargo(a,True) if carry else None
                if carry and cargo is None and symbol_approach and self.held.get('lift_proven'):
                    edge=self.carry_edge_at(a,self.q())
                    if edge is not None:
                        cargo=edge
                # Cargo pixels can suggest occlusion. They are not a prerequisite
                # for following a visible lane after this transfer's verified lift.
                if carry and cargo is None and not (
                        self.loading_lift_confirmed(zone) or
                        symbol_approach and self.wall_grip_by_width(zone,'guide')):
                    raise Stop('CUBE_NOT_VISIBLE','주행 중 집게에 든 물체가 보이지 않습니다.')
                found=dict(cx=pick['x'],bottom=pick['y'],y=pick['y'],w=pick['w'],z=z)
                if (symbol_approach and inferred is None and middle is None and cargo and self.held.get('lift_proven')
                        and not getattr(self,'_symbol_raise_attempted',False)):
                    # The cube can mask the guide too. Use the previous lane
                    # only to request a better view, never to confirm arrival.
                    last=track.anchor or previous
                    if z==zone and not pick.get('shape_only'):
                        area=(pick['x'],pick['y']-61.,0.)
                    elif last is not None and last['z']==zone:
                        area=(last['cx'],last['y']-(12. if last['shape_only'] else 61.),max_step_px)
                    else:
                        area=None
                    if (area and abs(area[0]-cargo['cx'])<=cargo.get('width',130.)/2.+12.+area[2]
                            and cargo.get('bottom',0.)>=area[1]):
                        found['possible_occlusion']=actual is None
                if symbol_approach:
                    verified=actual is not None and z==zone
                    # At the destination only the guide needs to remain steady.
                    # Changes in symbol visibility must not restart the window.
                    aligned=(track.confirmed_step is not None and z==zone and not pick.get('shape_only')
                             and (arrival is not None or retained is not None or verified)
                             and abs(pick['x']-target_x)<=LOADING_WALL_TARGET_TOLERANCE_PX)
                    proof=sum(1<<n for n in witnesses) if witnesses else int(retained is not None)
                    identity=(0,-1) if aligned else (verified,proof)
                    found.update(stability_coordinates=(z,pick['x'],pick['y'],*identity),
                                 aligned_after_confirmation=aligned,
                                 shape_only=bool(pick.get('shape_only')),symbol_confirmed=verified,
                                 symbol_retained=retained is not None,recovery_neighbors=witnesses)
                    if zone==2:
                        evidence=(0,0.,0.,0.,0.)
                        if middle is not None:
                            midpoint=bool(middle.get('shape_only'))
                            evidence=(2 if midpoint else 1,raw[1]['x'],raw[1]['y'],raw[3]['x'],raw[3]['y'])
                            found['flank_evidence']=dict(square_x_px=raw[1]['x'],triangle_x_px=raw[3]['x'],
                                center_x_px=middle['x'],center_source='midpoint' if midpoint else 'guide')
                        found['stability_coordinates']+=evidence
                    if zone==3:
                        # Both guides and the circle must persist across the two
                        # fresh frames. Never convert an inference to a sighting.
                        evidence=(0,0.,0.,0.,0.)
                        if inferred is not None:
                            anchor=inferred[1]
                            evidence=(1,raw[2]['x'],raw[2]['y'],anchor['x'],anchor['y'])
                            found['circle_evidence']=dict(circle_x_px=raw[2]['x'],
                                circle_guide_x_px=anchor['x'],right_guide_x_px=pick['x'],
                                spacing_px=round(pick['x']-anchor['x'],2))
                        found['stability_coordinates']+=evidence
                    if zone==1:
                        found.update(square_confirmed=verified,square_retained=retained is not None)
                    if neighbor_route is not None:
                        found.update(ordered_neighbors=ids,direction=direction)
                return found
            if symbol_approach:
                tolerances=(0.,4.,5.,0.,0.)
                axes=('zone','center_x_px','bottom_y_px',symbol+'_seen','guide_identity_source')
                if zone==2:
                    tolerances+=(0.,4.,5.,4.,5.)
                    axes+=('flank_inference','square_x','square_y','triangle_x','triangle_y')
                if zone==3:
                    tolerances+=(0.,4.,5.,4.,5.)
                    axes+=('circle_inference','circle_x','circle_y','circle_guide_x','circle_guide_y')
                try:
                    _,_,v=self.stable(detect,tolerances,axes=axes,required_frames=2,
                                      accept_single=lambda obs:bool(obs.get('ordered_neighbors')))
                except Stop as error:
                    track.interrupted=True
                    if (error.code=='VISION_UNSTABLE' and track.anchor is not None and carry
                            and self.held.get('lift_proven') and self.try_clear_wall_symbol(zone,'track_unstable')):
                        continue
                    raise
                # No wheel pulse was sent. Keep the last confirmed track and
                # re-read fresh frames at the same pitch after lifting.
                if (not v['aligned_after_confirmation'] and v.get('possible_occlusion')
                        and not (v['symbol_retained'] and self.wall_grip_by_width(zone,'retained_guide'))
                        and self.try_clear_wall_symbol(zone,'cargo_over_guide')):
                    continue
            else:
                _,_,v=self.stable(detect)
            if (previous is not None and previous['z']==v['z'] and
                    previous.get('shape_only')==v.get('shape_only')):
                signed=round((previous['cx']-v['cx'])*sign,6)
                if signed < -7.:
                    raise Stop('BASE_TRACKING','적재 유도선이 예상한 방향과 반대로 움직였습니다.',
                               details=dict(stop_condition='guide_reverse_step',signed_step_px=signed,
                                            minimum_px=-7.,zone=v['z'],step=step))
                if signed>max_step_px:
                    raise Stop('BASE_TRACKING','적재 유도선이 한 번에 움직일 수 있는 픽셀 상한을 넘었습니다.',
                               details=dict(stop_condition='guide_forward_step_over_limit',signed_step_px=signed,
                                            maximum_px=max_step_px,zone=v['z'],step=step))
                stalled=stalled+1 if signed<1.8 else 0
                if stalled>=3:
                    raise Stop('BASE_STALL','차체가 유도선을 따라 움직이지 않습니다.')
            else:
                stalled=0
            goal=(target_x if v['z']==zone else
                  (616. if zone<v['z'] else 24.) if symbol_approach else
                  (543. if zone<v['z'] else 104.))
            error=v['cx']-goal
            if symbol_approach:
                data=dict(zone=zone,observed_zone=v['z'],error_px=round(error,2),step=step)
                data.update(symbol=symbol,symbol_confirmed=v['symbol_confirmed'],
                            symbol_retained=v['symbol_retained'],recovery_neighbors=v['recovery_neighbors'],
                            moves_since_anchor=tuple(track.moves),wall_step=track.step)
                if v['aligned_after_confirmation']:
                    track.arrived_from_history=True
                    data['arrival_from_history']=True
                    data['alignment_limit_px']=LOADING_WALL_TARGET_TOLERANCE_PX
                else:
                    track.observe(v)
                data['confirmed_step']=track.confirmed_step
                if v.get('circle_evidence'):
                    data['circle_evidence']=v['circle_evidence']
                if v.get('flank_evidence'):
                    data['flank_evidence']=v['flank_evidence']
                if zone==1:
                    data['square_confirmed']=v['square_confirmed']
                    data['square_retained']=v['square_retained']
                if v.get('ordered_neighbors'):
                    data.update(ordered_neighbors=v['ordered_neighbors'],direction=v['direction'],
                                pulse_error_px=LOADING_NEIGHBOR_STEP_PX)
                self.emit('loading_symbols_seen',**data)
            if abs(error)<=(LOADING_WALL_TARGET_TOLERANCE_PX if symbol_approach else 6.) and v['z']==zone:
                if symbol_approach and zone==2 and v.get('flank_evidence'):
                    track.inferred_from_flanks=True
                    self.emit('loading_circle_inferred_from_flanks',zone=zone,
                              error_px=round(error,2),alignment_limit_px=LOADING_WALL_TARGET_TOLERANCE_PX,
                              required_frames=2,**v['flank_evidence'])
                    return True
                if symbol_approach and zone==3 and v.get('circle_evidence'):
                    track.inferred_from_circle=True
                    self.emit('loading_triangle_inferred_from_circle',zone=zone,
                              error_px=round(error,2),alignment_limit_px=LOADING_WALL_TARGET_TOLERANCE_PX,
                              required_frames=2,**v['circle_evidence'])
                    return True
                if symbol_approach and not (v['symbol_confirmed'] or v['symbol_retained']
                                            or v['aligned_after_confirmation']):
                    raise Stop('BAY_NOT_VISIBLE','유도선은 맞았지만 요청한 벽 표식과 같은 구역인지 확인하지 못했습니다.',
                               details=dict(zone=zone,stop_condition='target_'+symbol+'_not_seen',
                                            confirmed_step=track.confirmed_step,moves_since_anchor=tuple(track.moves),
                                            guide_error_px=round(error,2),alignment_limit_px=LOADING_WALL_TARGET_TOLERANCE_PX))
                if symbol_approach and v['aligned_after_confirmation'] and not v['symbol_confirmed']:
                    self.emit('loading_'+symbol+'_confirmed_track_arrived',zone=zone,step=track.step,
                              confirmed_step=track.confirmed_step,error_px=round(error,2),
                              recovered=track.recovered,track_lost=not v['symbol_retained'],
                              alignment_limit_px=LOADING_WALL_TARGET_TOLERANCE_PX)
                return True
            if v['z']!=zone:
                if v.get('ordered_neighbors'):
                    error=v['direction']*LOADING_NEIGHBOR_STEP_PX
                elif symbol_approach:
                    direction=-1 if zone<v['z'] else 1
                    # Reverse from triangle to circle to square, and use
                    # the opposite direction for increasing bay numbers.
                    # Do not stop at an artificial neighbor center while a
                    # verified landmark is still in the usable image.
                    if direction*error<=5.:
                        raise Stop('BAY_NOT_VISIBLE','인접 표식은 확인했지만 요청 구역의 유도선을 확인하지 못했습니다.',
                                   details=dict(zone=zone,observed_zone=v['z'],step=step,
                                                neighbor_x_px=round(v['cx'],2)))
                    error=direction*min(36.,max(8.,abs(error)*.72))
                elif abs(error)<=8.:
                    raise Stop('BAY_NOT_VISIBLE','인접 유도선은 확인했지만 요청한 적재 구역을 확인하지 못했습니다.')
            self.alignment_pulse(error,True,holding,previous_sign=sign if previous is not None else None,
                                 precision=symbol_approach)
            sign=1 if error>0 else -1
            if symbol_approach:
                track.moved(sign)
            previous=v
            step+=1
        raise Stop('BASE_LIMIT','확인된 적재 구역 이동 범위 안에서 정렬하지 못했습니다.')

    def align_pad(self,slot,holding):
        p=self.profile(slot)
        before=None
        stagnant=0
        for _ in range(7):
            def detect(a):
                guide=vis.floor_guide_shift(a,p['pad'])
                anchors=vis.register(self.refs[slot.zone],a,p['anchors'])
                if guide is not None and anchors is not None and np.any(np.abs(guide-anchors)>[7.,5.]):
                    raise Stop('PAD_GUIDE_CONFLICT','바닥 유도선과 벽 기준점이 같은 위치를 가리키지 않습니다.')
                shift=guide if guide is not None else anchors
                return None if shift is None else dict(cx=float(shift[0]),bottom=float(shift[1]),
                                                       guide=guide is not None,anchors=anchors)
            f,a,d=self.stable(detect,(3.,3.))
            delta=d['cx']
            if abs(delta)<=5.:
                self.last_pad=vis.Pad(self.cfg['camera'],np.asarray(p['pad'])+[delta,d['bottom']])
                self.pad_shift=np.array([delta,d['bottom']])
                self.pad_reference=a
                self.pad_anchor_reference=d['anchors']
                self.pad_patches=vis.floor_guard_patches(a,np.asarray(p['pad'])+self.pad_shift)
                self.pad_wings=vis.floor_wing_patches(a,np.asarray(p['pad'])+self.pad_shift)
                self.emit('pad_aligned',slot=slot,mode='floor_guide' if d['guide'] else 'anchors',
                          shift_px=self.pad_shift.tolist(),image=self.capture(
                              'pad-zone{}-{}'.format(slot.zone,self.sequence),f))
                return
            if before is not None:
                if (before-delta)*np.sign(before)<-2.5:
                    raise Stop('PAD_ALIGNMENT','적재장 바닥선이 예상한 방향과 다르게 움직였습니다.')
                stagnant=stagnant+1 if abs(delta)>=abs(before)-1. else 0
                if stagnant>=3:
                    raise Stop('PAD_ALIGNMENT','바닥 위치의 미세 정렬이 진행되지 않았습니다.')
            previous_sign=(1 if before>0 else -1) if before is not None else None
            before=delta
            self.emit('pad_adjust',slot=slot,shift_px=round(delta,1))
            self.alignment_pulse(delta,True,holding,previous_sign=previous_sign)
        raise Stop('PAD_ALIGNMENT','적재판이 기준 위치에 맞지 않았습니다.')

    def confirm_pad(self,slot,a,allow_unknown=False):
        p=self.profile(slot)
        wings=vis.floor_wing_shift(self.pad_reference,a,self.pad_wings)
        if wings is not None:
            if np.max(np.abs(wings))<=3.5:
                if not self.wing_verified:
                    self.emit('pad_wings_verified',slot=slot,shift_px=wings.tolist())
                    self.wing_verified=True
                return True
            raise Stop('WALL_SHIFT','적재판 양옆 기준점이 함께 움직였습니다.')
        fixed=vis.register(self.refs[slot.zone],a,p['anchors'],radius=14)
        baseline=self.pad_anchor_reference
        if fixed is not None and baseline is not None:
            if np.max(np.abs(fixed-baseline))<=3.5:
                return True
            raise Stop('WALL_SHIFT','벽과 적재판 기준점이 움직였습니다.')
        moved=vis.floor_guard_shift(self.pad_reference,a,self.pad_patches)
        if moved is not None:
            if np.max(np.abs(moved))<=3.5:
                return True
            raise Stop('WALL_SHIFT','벽과 적재판 기준점이 움직였습니다.')
        d=vis.floor_guide_shift(a,p['pad'])
        if d is not None and np.max(np.abs(d-self.pad_shift))<=3.5 and (
                vis.floor_guard_agrees_with_visible_guide(
                    self.pad_reference,a,self.pad_patches,d-self.pad_shift)):
            return True
        if slot==ZONE2_FLOOR:
            # A change of shadow can hide the saved patches. Match each
            # side independently against this run's pre-descent image.
            anchors=p['anchors']
            left,right=(vis._anchor_matches(self.pad_reference,a,side,12)
                        for side in (anchors[:2],anchors[2:]))
            pairs=[(u,v) for u in left for v in right if min(u[2],v[2])>=.81
                   and max(abs(u[j]-v[j]) for j in (0,1))<=2]
            if pairs:
                if all(max(abs(u[0]),abs(u[1]),abs(v[0]),abs(v[1]))<=3 for u,v in pairs):
                    return True
                raise Stop('WALL_SHIFT','적재판 양옆 기준점이 정렬 뒤 움직였습니다.')
        if self.single_cube_recipe is not None and slot.zone==1:
            edge=vis.zone1_board_edge_shift(self.pad_reference,a,np.asarray(p['pad'])+self.pad_shift)
            if edge is not None:
                if np.max(np.abs(edge))<=3.5:
                    return True
                raise Stop('WALL_SHIFT','1번 적재판 양쪽 모서리가 움직였습니다.')
        if allow_unknown:
            return False
        raise Stop('WALL_SHIFT','벽과 적재판 기준점이 고정됐는지 확인할 수 없습니다.')

    def warehouse_sample(self,a,full=False):
        geom=vis.warehouse(a,self.wref)
        if geom is None or (full and not geom[2]):
            return []
        return vis.warehouse_objects(a,geom)

    def check_destination(self,slot):
        # The single-bay diagnostic retains its independent preflight.
        self.view(slot)
        _,a=self.fresh()
        b=self.slot_box(a,slot,allow_absent=True,level_check=False)
        if (slot.level==1 and b is not None) or (slot.level==2 and b is None):
            raise Stop('INITIAL_LAYOUT','적재 구역의 시작 층이 요청과 맞지 않습니다.')

    def reframe_warehouse(self):
        """Recover only the observed left-clipped warehouse, without blind drive."""
        previous=None
        slow=0
        for _ in range(15):
            def observe(a):
                boxes=self.warehouse_sample(a)
                corner=vis.warehouse_right_corner(a)
                ready=bool(boxes and (not boxes[0]['clipped'] or too_close_for_pick(self.p,boxes[0])))
                if corner is None and previous is not None and 'side_slope' in previous:
                    corner=vis.warehouse_track_leg(a,dict(previous,side=1),1)
                if corner is not None:
                    return dict(corner,corner=True,red=ready)
                if ready:
                    return dict(boxes[0],corner=False,red=True)
                return None
            try:
                _,_,v=self.stable(observe)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':
                    raise
                raise Stop('WAREHOUSE_NOT_VISIBLE','창고에서 큐브나 확인 가능한 테이프 모서리가 보이지 않습니다.') from e
            if previous is None:
                if v['red']:
                    return
                if not v['corner'] or v['cx']>249:
                    break
            elif v['corner']:
                dx=v['cx']-previous['cx']
                if not -5.<=dx<=54. or abs(v['bottom']-previous['bottom'])>12.:
                    raise Stop('WAREHOUSE_REFRAME_TRACKING','창고 모서리가 예상한 방향으로 움직이지 않았습니다.')
                slow=slow+1 if dx<1.8 else 0
                if slow>=3:
                    raise Stop('BASE_STALL','창고 모서리를 따라 차체가 이동하지 않았습니다.')
            if v['red']:
                return
            if not v['corner'] or v['cx']>370:
                break
            self.emit('warehouse_reframe',right_edge_px=round(v['cx'],1))
            self.pulse(1,40.,False)
            previous=v
        raise Stop('WAREHOUSE_CUBES_NOT_VISIBLE','확인된 창고 범위에서 빨간 큐브가 보이지 않습니다.')

    def survey_warehouse(self,count):
        """Center the taped area, not any one cube, until the inventory is visible."""
        previous=None
        sign=None
        stall=0
        for _ in range(18):
            def observe(a):
                boxes=self.warehouse_sample(a,full=True)
                visible=vis.red_boxes(a)
                possible=self.warehouse_sample(a) if not boxes else boxes
                if possible and too_close_for_pick(self.p,possible[0]):
                    # One centered foreground cube is already identified.
                    # A side cube may be clipped at this pose, so confirm each
                    # remaining target during its own trip.
                    return dict(possible[0],ready=True,count=len(visible),inventory_full=False)
                if len(boxes)>=count and not any(b['clipped'] for b in boxes[:count]):
                    return dict(boxes[0],ready=True,count=len(boxes),inventory_full=True)
                corners={i:vis.warehouse_corner(a,i) for i in (0,1)}
                if previous is not None and corners[previous['side']] is None:
                    corners[previous['side']]=vis.warehouse_track_leg(a,previous,sign)
                # Correct either clipped side from a physically observed
                # corner, without treating a cube's shadow as an edge.
                choices={}
                if corners[0] is not None and corners[0]['cx']>125.:
                    choices[0]=112.
                if corners[1] is not None and corners[1]['cx']<362.:
                    choices[1]=396.
                if choices:
                    k=max(choices,key=lambda i:abs(choices[i]-corners[i]['cx']))
                    return dict(corners[k],ready=False,side=k,goal=choices[k],
                                seen=len(visible))
                return None
            try:
                f,a,v=self.stable(observe)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':
                    raise
                raise Stop('WAREHOUSE_INVENTORY','창고 테두리 안에서 빨간 큐브 세 개를 확인하지 못했습니다.') from e
            if v['ready']:
                return f,a,v
            if previous is not None:
                if v['side']!=previous['side']:
                    raise Stop('WAREHOUSE_INVENTORY','창고를 한 방향으로 정렬한 뒤에도 큐브 세 개가 확인되지 않았습니다.')
                dx=(v['cx']-previous['cx'])*sign
                if not -5.<=dx<=56. or abs(v['bottom']-previous['bottom'])>13.:
                    raise Stop('WAREHOUSE_REFRAME_TRACKING','창고 테이프가 예상한 방향과 다르게 움직였습니다.')
                stall=stall+1 if dx<1.8 else 0
                if stall>=3:
                    raise Stop('BASE_STALL','창고 모서리를 따라 차체가 이동하지 않았습니다.')
            error=v['goal']-v['cx']
            sign=1 if error>0 else -1
            self.emit('warehouse_survey_align',side='left' if v['side']==0 else 'right',
                      edge_px=round(v['cx'],1),red_regions=v['seen'])
            self.pulse(sign,abs(error),False)
            previous=v
        raise Stop('WAREHOUSE_INVENTORY','확인된 창고 범위에서 빨간 큐브 세 개가 보이지 않습니다.')

    def select_taught_warehouse_cube(self):
        """Get to the taught sight line before committing to one red cube."""
        previous=None
        for _ in range(15):
            def measure(a):
                # A cube already placed at the taught pick center needs no
                # warehouse-edge search. Check its own isolated silhouette.
                centered=[b for b in vis.red_boxes(a)
                          if vis.warehouse_pick_centered(b['cx']) and not b['clipped'] and
                          69<=b['width']<=148 and 72<=b['height']<=179 and
                          self.p['pickup_bands'][0][0]<=b['bottom']<=352]
                if len(centered)==1:
                    return dict(centered[0],candidate=True)
                geom=vis.warehouse(a,self.wref)
                if (self.single_cube_recipe is not None and self.single_cube_recipe.get('mode')=='stack_third'
                        and geom is not None and geom[2]):
                    far=[b for b in vis.warehouse_objects(a,geom) if not b['clipped'] and
                         208<=b['bottom']<245 and vis.warehouse_pick_centered(b['cx']) and 72<=b['width']<=106 and
                         83<=b['height']<=120]
                    if len(far)==1:
                        return dict(far[0],candidate=True)
                right=vis.warehouse_right_corner(a)
                if right is None and geom is not None and geom[2]:
                    right=dict(cx=float(geom[0][1,0]),bottom=float(geom[0][1,1]))
                if right is None and previous is not None and 'side_slope' in previous:
                    right=vis.warehouse_track_leg(a,dict(previous,side=1),1)
                if right is None:
                    return None
                boxes=[b for b in vis.warehouse_objects(a,geom)
                       if 66<=b['width']<=151 and 68<=b['height']<=178 and
                       not b['clipped'] and b['bottom']>=247 and 116<=b['cx']<=529]
                if boxes and (right['cx']>=273. or abs(boxes[0]['cx']-331.)<18.):
                    return dict(boxes[0],candidate=True)
                return dict(right,candidate=False)
            _,_,v=self.stable(measure)
            if v['candidate']:
                return v
            if previous is not None and not -5.<=v['cx']-previous['cx']<=57.:
                raise Stop('WAREHOUSE_REFRAME_TRACKING','창고 테이프가 예상과 다르게 움직였습니다.')
            if v['cx']>=410.:
                break
            self.emit('warehouse_find_single',right_edge_px=round(v['cx'],1))
            self.pulse(1,85. if v['cx']<273. else 39.,False)
            previous=v
        raise Stop('NO_REACHABLE_CUBE','정해진 창고 범위에서 분리되어 보이는 빨간 큐브를 확인하지 못했습니다.')

    def warehouse_tracking_boxes(self,frame):
        return vis.red_boxes(frame)

    def same_warehouse_tracking_target(self,prior,box):
        return (abs(box['cx']-prior['cx'])<=56 and abs(box['bottom']-prior['bottom'])<=19
                and .58<=box['width']/prior['width']<=1.53)

    def frame_close_warehouse_target(self,f,a,box):
        return self.frame_near(box)

    def warehouse_approach_error_px(self,frame,box,raw_error):
        return raw_error

    def warehouse_pick_axis(self,pose):
        from warehouse_midface import WAREHOUSE_PROBE_CENTER_X_MM
        frame=warehouse_pick_frame(self.p,pose) if self.at_warehouse_pick_pan(pose[0]) else None
        return frame['axis_x_mm'] if frame else WAREHOUSE_PROBE_CENTER_X_MM

    def at_warehouse_pick_pan(self,pan):
        target=self.p.get('warehouse_pick_pan')
        return (getattr(self,'use_warehouse_pick_pan',False) and target is not None
                and abs(pan-target)<=5)

    def align_pick(self,initial=None):
        prior=initial
        range_only=bool(initial and initial.get('alignment_only'))
        staged_far=bool(initial and self.p.get('warehouse_far_chassis_approach') and
                        (range_only or not initial['clipped'] and initial['bottom']<245 and
                         not any(initial.get(k) for k in ('occluded','partitioned','unresolved'))))
        sign=None
        stall=0
        fine_step=False
        tolerance=getattr(self,'warehouse_alignment_tolerance_px',vis.WAREHOUSE_PICK_TOLERANCE_PX)
        for _ in range(12 if range_only else 24):
            def measure(a):
                # After an independently identified target, keep tracking its
                # red silhouette rather than letting a new edge fit swap it.
                rows=self.warehouse_tracking_boxes(a) if prior is not None else self.warehouse_sample(a)
                if prior is not None:
                    rows=[b for b in rows if self.same_warehouse_tracking_target(prior,b)]
                    if len(rows)!=1:
                        return None
                if not rows:
                    return None
                return dict(rows[0])
            try:
                f,a,b=self.measured_view('pick_px.chassis',measure,(4,4),required_frames=WAREHOUSE_PICK_TRACKING_FRAMES)
            except Stop as e:
                if (e.code=='VISION_UNSTABLE' and prior is not None and
                        getattr(self,'recover_pick_target',False)):
                    # pulse() stopped the wheels before the stationary image
                    # check. Report the last identity without restarting motors.
                    raise PickTargetLost(prior,sign) from e
                raise
            remaining=vis.WAREHOUSE_PICK_CENTER_PX-b['cx']
            proceed=abs(remaining)<=tolerance
            if sign is not None:
                move=(b['cx']-prior['cx'])*sign
                if not -6<=move<=58:
                    raise Stop('BASE_TRACKING','선택한 창고 큐브가 예상과 다르게 이동했습니다.')
                stall=stall+1 if move<WAREHOUSE_PICK_MIN_STEP_PX else 0
                # A fine pulse may be lost in track slack. Hand the fresh
                # measurement to the contact planner, never fake centering.
                if (fine_step and stall and not proceed and abs(remaining)<=WAREHOUSE_PICK_FINE_PX
                        and (not b['clipped'] or too_close_for_pick(self.p,b))):
                    self.emit('warehouse_fine_alignment_deferred',error_px=round(remaining,2),
                              measured_step_px=round(move,2),minimum_step_px=WAREHOUSE_PICK_MIN_STEP_PX,
                              tolerance_px=tolerance,fine_limit_px=WAREHOUSE_PICK_FINE_PX,
                              target_px=[b['cx'],b['bottom']],direction=sign)
                    proceed=True
                if stall>=3 and not proceed:
                    raise Stop('BASE_STALL','창고에서 차체 정렬이 진행되지 않았습니다.',
                               details=dict(error_px=remaining,measured_step_px=move,stationary_samples=stall,
                                            minimum_step_px=WAREHOUSE_PICK_MIN_STEP_PX,fine_limit_px=WAREHOUSE_PICK_FINE_PX))
            if ((proceed and b['bottom']>self.p['pickup_bands'][-1][0])
                    or (tolerance>=10. and too_close_for_pick(self.p,b))):
                return self.frame_close_warehouse_target(f,a,b)
            if not b['clipped'] and proceed:
                if range_only and b['bottom']<208:
                    raise Stop('OUT_OF_REACH','차체를 맞춘 뒤에도 큐브가 팔의 도달 범위 밖에 있습니다.')
                return f,a,b
            if range_only and b['bottom']<219:
                if not self.warehouse_range_alignment_possible(a,b):
                    raise Stop('OUT_OF_REACH','같은 큐브를 다시 측정했지만 차체 이동으로 도달할 위치가 확인되지 않았습니다.')
            elif not b['clipped'] and not b.get('occluded') and 190<=b['cx']<=466 and b['bottom']<219:
                raise Stop('OUT_OF_REACH','영상에서 먼 큐브로 확인돼 팔이나 집게를 움직이지 않았습니다.')
            # Bias only the size of an in-progress approach. Candidate
            # identity and arrival above are always read from unshifted pixels.
            raw_error=remaining
            error=self.warehouse_approach_error_px(a,b,raw_error)
            previous_sign=sign
            sign=1 if error>0 else -1
            self.emit('warehouse_align',target_px=[round(b['cx'],1),b['bottom']],
                      clipped=b['clipped'])
            reverse=(getattr(self,'replan_distance_errors',False) and previous_sign is not None
                     and previous_sign!=sign)
            fine_step=abs(error)<=WAREHOUSE_PICK_FINE_PX and (reverse or tolerance<10.)
            if fine_step and reverse:
                self.alignment_pulse(error,False,previous_sign=previous_sign)
            elif fine_step:
                if stall and getattr(self,'recover_pick_target',False):
                    self.emit('warehouse_base_recover', stationary_samples=stall,
                              error_px=round(error,1), measured_step_px=round(move,1))
                    self.pulse(sign,abs(error),False,precision=True,stationary_samples=stall)
                else:
                    self.pulse(sign,abs(error),False,precision=True)
            elif staged_far and not b['clipped'] and not any(b.get(k) for k in ('occluded','partitioned','unresolved')):
                # Keep the slow-down based on the actual distance to center.
                # An approach estimate must not extend a coarse pulse near it.
                distance=min(abs(error),abs(raw_error))
                duration=.30 if distance>48 else .24 if distance>21 else .18
                if previous_sign is not None and previous_sign!=sign:
                    duration=.18
                self.emit('warehouse_far_coarse_approach',direction=sign,pulse_ms=round(1000.*duration),
                          axis_error_px=round(error,1))
                self.pulse(sign,min(62.,abs(error)),False,approach_duration=duration)
            else:
                self.pulse(sign,min(62.,abs(error)) if range_only else abs(error),False)
            prior=b
        raise Stop('ALIGN_PICK','선택한 큐브를 집게 가운데에 맞추지 못했습니다.')

    def align_taught_cube_face(self,f,a,b):
        """One empty-arm yaw correction, then reacquire the same cube."""
        if 'near_tilt' in b:
            return f,a,b
        q=self.guard(force=True)
        far=(getattr(self,'bounded_far_face_alignment',False) and 208<=b['bottom']<245 and
             not any(b.get(k) for k in ('partitioned','occluded','unresolved')))
        yaw=vis.warehouse_yaw(a,b,self.cfg['camera'],q[4])
        if yaw is not None and 611<=q[4]<=627 and (far or 245<=b['bottom']<=282):
            floor=(vis.warehouse_floor_front(a,b,self.cfg['camera'],q[4],yaw,wide_yaw=True) if far else
                   vis.warehouse_floor_front(a,b,self.cfg['camera'],q[4],yaw))
            if far and (floor is None or abs(math.degrees(floor[1])-yaw)>4.):
                return f,a,b
            if floor is not None:
                yaw=math.degrees(floor[1])
        if yaw is None or abs(yaw)<=(14.5 if far else getattr(self,'warehouse_face_trigger_deg',10.)) or abs(yaw)>23.:
            return f,a,b
        if not (self.empty_ready_at_height(q) and (955<=q[0]<=975 if far else 963<=q[0]<=976) and
                611<=q[4]<=628 and q[3]>=465 and not b['clipped'] and
                (far or 245<=b['bottom']<=getattr(self,'warehouse_face_bottom_limit_px',330))):
            return f,a,b
        if far and (self.held is not None or q[3]>490):
            return f,a,b
        pan_limits=(955,975) if far else (933,984)
        goal=int(np.clip(q[0]+round(yaw*3.2),*pan_limits))
        if abs(goal-q[0])<(5 if far else 10):
            return f,a,b
        self.emit('warehouse_face_alignment',measured_yaw_deg=round(yaw,1),new_pan_tick=goal)
        self.axis(1,goal)
        actual=self.guard(force=True)
        expected=1 if goal<q[0] else -1
        if far and not (955<=actual[0]<=975 and expected*(q[0]-actual[0])>=2):
            raise PickTargetLost(b,None)
        def same(a2):
            rows=[v for v in self.warehouse_tracking_boxes(a2) if (not v['clipped'] and
                  (2. if far else 7.)<expected*(v['cx']-b['cx'])<(45. if far else 125.) and
                  abs(v['bottom']-b['bottom'])<=31 and .72<=v['width']/b['width']<=1.31)]
            return rows[0] if len(rows)==1 else None
        try:
            _,matched_frame,matched=self.measured_view('pick_px.face',same)
        except Stop as e:
            if e.code=='VISION_UNSTABLE' and getattr(self,'recover_pick_target',False):
                raise PickTargetLost(b,None) from e
            raise
        if abs(actual[0]-goal)<=6:
            self.verified_warehouse_face_pan=actual[0]
        if (far and matched['bottom']<219 and
                abs(matched['cx']-vis.WAREHOUSE_PICK_CENTER_PX)>getattr(self,'warehouse_alignment_tolerance_px',vis.WAREHOUSE_PICK_TOLERANCE_PX) and
                self.warehouse_range_alignment_possible(matched_frame,matched)):
            # A face rotation can shift a reachable cube outside the normal
            # pixel gate. Restore centering from the verified floor geometry.
            matched=dict(matched,alignment_only=True)
        return self.align_pick(initial=matched)

    def can_frame_near(self,q):
        return (self.empty_ready_at_height(q) and 965<=q[0]<=975 and
                abs(q[4]-self.p['warehouse_tilt'])<=9 and 465<=q[3]<=490)

    def warehouse_near_measure(self,frame,box,tilt):
        return near_pick_reach(self.p,frame,box,self.cfg['camera'],tilt)

    def frame_near(self,original):
        q=self.guard(force=True)
        if not self.can_frame_near(q):
            raise Stop('NEAR_VIEW_POSE','창고에서 빈 팔을 올린 자세로만 근거리 카메라를 조정합니다.')
        for goal in self.p['warehouse_near_tilts']:
            self.axis(5,goal)
            observed=self.q()[4]
            shift=observed-q[4]
            def same(a):
                rows=[b for b in self.warehouse_tracking_boxes(a) if abs(b['cx']-original['cx'])<=15.
                      and .78<=b['width']/original['width']<=1.27
                      and -2.7*shift-5.<=b['y']-original['y']<=-.8*shift+5.]
                return rows[0] if len(rows)==1 else None
            try:
                f,a,b=self.measured_view('pick_px.near',same)
            except Stop as e:
                if e.code=='VISION_UNSTABLE' and getattr(self,'recover_pick_target',False):
                    continue
                raise
            if not b['clipped'] and not b.get('partitioned') and b['bottom']<=352:
                self.emit('near_bottom_visible',tilt_tick=observed,
                          bottom_px=b['bottom'],image=self.capture('near-floor-{}'.format(self.sequence),f))
                return f,a,dict(b,near_tilt=observed)
        raise Stop('NEAR_NOT_FRAMED','카메라를 내려도 같은 큐브의 밑면이 다 보이지 않습니다.')

    def slot_box(self,a,slot,allow_absent=False,level_check=True):
        p=self.profile(slot)
        tx,ty=np.asarray(p['standing'])+self.pad_shift
        rows=[b for b in vis.red_boxes(a) if not b['clipped'] and
              abs(b['cx']-tx)<=31 and ty-30<=b['bottom']<=ty+15]
        if not rows and allow_absent:
            return None
        if len(rows)!=1:
            raise Stop('BAY_OCCUPANCY','해당 구역에서 받침 큐브를 하나로 확인하지 못했습니다.')
        b=rows[0]
        if level_check:
            height=(b['height']-125.)/100.
            level=1 if height<.47 else 2
            if level!=slot.level:
                raise Stop('BAY_LEVEL','적재된 층이 요청과 다릅니다.')
        return b

    def find(self,source,same=None,count=1):
        if source=='warehouse':
            if same is None:
                first=None
                if count>1:
                    _,_,first=self.survey_warehouse(count)
                    event='warehouse_inventory_verified' if first['inventory_full'] else 'warehouse_candidates'
                    self.emit(event,cubes=first['count'],
                              target_px=[round(first['cx'],1),first['bottom']])
                else:
                    if self.single_cube_recipe is None:
                        self.reframe_warehouse()
                    else:
                        first=self.select_taught_warehouse_cube()
                # Keep the warehouse survey's candidate while centering.
                f,a,b=self.align_pick(initial=first)
                if self.single_cube_recipe is not None:
                    f,a,b=self.align_taught_cube_face(f,a,b)
            else:
                f,a,b=self.measured_view('pick_px.reselected',lambda a:self.same_floor(a,same),(5.,5.))
                if 'near_tilt' in same['box']:
                    b=dict(b,near_tilt=same['box']['near_tilt'])
            return dict(box=b, frame=f, pic=a)
        def floor(a):
            return self.slot_box(a,source,allow_absent=True)
        f,a,b=self.stable(floor)
        return dict(box=b,frame=f,pic=a)

    def same_floor(self,a,target):
        b=target['box']
        rows=[v for v in vis.red_boxes(a) if
              (self.region=='warehouse' and same_pick_footprint(b,v)) or
              (abs(v['cx']-b['cx'])<=18 and abs(v['bottom']-b['bottom'])<=11
               and .72<=v['width']/b['width']<=1.30)]
        return rows[0] if len(rows)==1 else None

    def near_floor_edge(self,a,b,tilt):
        from warehouse_return_vision import fit_cube_bottom
        rows=fit_cube_bottom(a,self.cfg['camera'],b['cx'],tilt,minbottom=207,min_valid_columns=40)
        rows=[v for v in rows if abs(v[0]-b['cx'])<=15. and
              abs(v[1]-b['bottom'])<=10. and v[4]<=10.]
        return rows[0] if len(rows)==1 else None

    def near_lift_measure(self,a,before,floor_edge,tilt,max_px=75.):
        rows=[v for v in self.warehouse_tracking_boxes(a) if not v['clipped'] and not v.get('occluded') and
              abs(v['cx']-before['cx'])<=35. and .72<=v['width']/before['width']<=1.27 and
              -6.<=before['bottom']-v['bottom']<=max_px]
        if len(rows)!=1:
            return None
        edge=self.near_floor_edge(a,rows[0],tilt)
        if edge is None:
            return None
        return dict(rows[0],rise_mm=edge[3]-floor_edge[3],rise_px=before['bottom']-rows[0]['bottom'])

    def resume_single_lift(self,q,resume):
        x,z=tip(self.model,q[1:3])
        low=609<=q[4]<=628 and 154.<=x<=181. and 40.<=z<=92.
        mid=abs(q[4]-self.p['marker_tilt'])<=5 and 147.<=x<=164. and 81.<=z<=102.
        if not (926<=q[0]<=974 and (low or mid) and 396<=q[3]<=409 and
                self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','짧게 들어 올렸던 큐브와 팔 자세를 확인하지 못했습니다.')
        self.guard(force=True)
        self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
        self.check_hold()
        saved=cv2.imread(str(resume['photo']))
        before=vis.cargo(saved,False) if saved is not None else None
        if before is None:
            raise Stop('RESUME_LOG','들기 확인 영상에 큐브가 보이지 않습니다.')
        def proof(a):
            self.check_hold()
            b=vis.cargo(a,False)
            min_delta,max_delta=(-65.,65.) if mid else (-8.,100.)
            if b is None or abs(b['cx']-before['cx'])>28. or not (
                    not b['clipped'] and .68<=b['width']/before['width']<=1.42 and
                    min_delta<=before['bottom']-b['bottom']<=max_delta):
                return None
            return b
        f,_,_=self.stable(proof)
        self.emit('single_lift_resumed',image=self.capture('single-lift-held',f))

    def resume_stack_short(self,q,resume):
        x,z=tip(self.model,q[1:3])
        if not (926<=q[0]<=974 and 609<=q[4]<=628 and
                143.<=x<=155. and abs(x-resume['radial'])<=4. and 40.<=z<=52. and
                396<=q[3]<=409 and self.bus.read2(4,42)==392 and
                max(abs(a-b) for a,b in zip(q[1:3],resume['pose']))<=5):
            raise Stop('RESUME_POSE','창고에서 짧게 들어 올리다 멈춘 자세와 일치하지 않습니다.')
        self.guard(force=True)
        self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
        self.check_hold()
        def observe(a):
            self.check_hold()
            v=vis.cargo(a,False)
            if v is not None and not v['clipped'] and 84<=v['width']<=152:
                return v
        _,_,before=self.stable(observe)
        end=solve(self.model,max(143.,x-1.),87.,q[1:3])
        self.arm(end,(124.,172.),(max(38.,z-4.),104.),True,warehouse_raise=True)
        f,_,after=self.stable(observe)
        if (not 15.<=before['bottom']-after['bottom']<=150. or
                abs(after['cx']-before['cx'])>32. or not .61<=after['width']/before['width']<=1.44):
            raise Stop('LIFT_UNCERTAIN','큐브가 집게와 함께 오른 것을 확인하지 못했습니다.')
        self.emit('stack_lift_resumed',rise_px=before['bottom']-after['bottom'],
                  image=self.capture('stack-lift-resumed',f))

    def resume_stack_raise(self,q,resume):
        x,z=tip(self.model,q[1:3])
        if not (925<=q[0]<=975 and abs(q[4]-self.p['marker_tilt'])<=5 and 131.<=x<=153. and
                80.<=z<=101. and 396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','들어 올리던 창고 위치와 자세가 맞지 않습니다.')
        self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
        self.guard(force=True)
        def observe(a):
            self.check_hold()
            return vis.cargo(a,False) or vis.warehouse_occluded_cargo(a)
        f,_,_=self.stable(observe)
        self.emit('stack_raise_resumed',image=self.capture('stack-raise-resumed',f))

    def resume_stack_bay(self,q,resume):
        from stack_zone1 import auto_support_alignment
        saved=self.p['single_cube_recipes']['1:1']['floor_reference']
        if not (at_travel_height(*q[1:3]) and abs(q[0]-saved['camera_pan_tick'])<=6 and
                abs(q[4]-self.p['floor_tilt'])<=6 and 396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','큐브를 든 채 1번 적재판 앞에서 멈춘 자세가 아닙니다.')
        self.region=Slot(1,2)
        self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
        self.guard(force=True)
        self.axis(5,self.p['marker_tilt'],True)
        self.ensure_visible(True)
        self.axis(5,self.p['floor_tilt'],True)
        auto_support_alignment(self)

    def resume_stack_hover(self,q,resume):
        from stack_zone1 import auto_support_alignment
        saved=self.p['single_cube_recipes']['1:1']['floor_reference'];x,z=tip(self.model,q[1:3])
        released=resume.get('stack_release')
        goal=self.bus.read2(4,42)
        grip_ok=(406<=q[3]<=480 and 406<=goal<=480 and abs(q[3]-goal)<=5) if released else (396<=q[3]<=409 and goal==392)
        if not (abs(q[0]-saved['camera_pan_tick'])<=6 and abs(q[4]-self.p['floor_tilt'])<=7 and
                137.<=x<=167. and 57.5<=z<=89. and grip_ok):
            raise Stop('RESUME_POSE','2층 하강 중의 검증된 집게 자세와 일치하지 않습니다.')
        self.region=Slot(1,2)
        self.guard(force=True)
        if not released:
            self.held={'tick':q[3],'source':'warehouse','contact':[resume['radial'],35.5]}
            self.check_hold()
        auto_support_alignment(self,resume['photo'])
        self.stack_hover_pending=not released
        self.stack_release_pending=bool(released)

    def resume_zone2_floor(self,q,resume):
        p=self.profile(ZONE2_FLOOR)
        x,z=tip(self.model,q[1:3])
        tx,tz=tip(self.model,p['floor'])
        if not (abs(q[0]-p['pan'])<=7 and abs(q[4]-self.p['floor_tilt'])<=6 and
                tx-10.5<=x<=tx+7. and max(31.,tz-3.)<=z<=tz+23. and
                396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','2번 적재장 위에서 잡고 멈춘 자세가 아닙니다.')
        self.region=ZONE2_FLOOR
        self.held={'tick':q[3],'source':'warehouse'}
        self.guard(force=True)
        self.check_hold()
        reference=cv2.imread(str(resume['photo']))
        shift=np.array(resume['shift'],float)
        real=vis.floor_guide_shift(reference,p['pad']) if reference is not None else None
        if (real is None or shift.shape!=(2,) or not np.all(np.isfinite(shift)) or
                np.max(np.abs(shift))>10. or np.max(np.abs(real-shift))>2.):
            raise Stop('RESUME_LOG','멈추기 직전의 2번 적재판 기준 사진이 맞지 않습니다.')
        pad=np.asarray(p['pad'])+shift
        self.pad_shift=shift
        self.last_pad=vis.Pad(self.cfg['camera'],pad)
        self.pad_reference=reference
        self.pad_anchor_reference=vis.register(self.refs[2],reference,p['anchors'])
        self.pad_patches=vis.floor_guard_patches(reference,pad)
        self.pad_wings=vis.floor_wing_patches(reference,pad)
        if self.slot_box(reference,ZONE2_FLOOR,allow_absent=True,level_check=False) is not None:
            raise Stop('BAY_OCCUPIED','기준 사진의 2번 바닥이 비어 있지 않습니다.')
        f,_,_=self.stable(lambda a:self.placement_observation(ZONE2_FLOOR,a,1),(3.,3.))
        self.emit('resumed_zone2_floor',pose=q,image=self.capture('zone2-held-start',f))

    def resume_first_near(self,q,resume):
        radial=resume['radial']
        if resume.get('bay')=='hover':
            x,z=tip(self.model,q[1:3])
            p=self.p['zones']['1']
            slot_x,slot_z=tip(self.model,tuple(p['floor']))
            partial=resume.get('partial_release',False)
            jaw_goal=self.bus.read2(4,42)
            is_verified_hover=(79.<=z<=90. or
                               (slot_x-7.<=x<=slot_x+9. and max(35.7,slot_z-6.2)<=z<=slot_z+22.))
            jaw_is_expected=(406<=q[3]<=416 and 406<=jaw_goal<=416) if partial else (
                396<=q[3]<=409 and jaw_goal==392)
            if resume.get('release_only'):
                jaw_is_expected=(406<=q[3]<=480 and 406<=jaw_goal<=480 and
                                 abs(q[3]-jaw_goal)<=5)
            if not (145.<=x<=slot_x+9. and is_verified_hover and abs(q[0]-p['pan'])<=5 and
                    abs(q[4]-self.p['floor_tilt'])<=5 and jaw_is_expected):
                raise Stop('RESUME_POSE','들고 있는 첫 큐브의 적재장 공중 자세를 확인하지 못했습니다.')
            self.guard(force=True)
            reference=cv2.imread(str(resume['pad_photo']))
            if reference is None:
                raise Stop('RESUME_LOG','하강 전 적재판 기준 영상을 읽지 못했습니다.')
            self.pad_shift=np.asarray(resume['pad_shift'],float)
            self.last_pad=vis.Pad(self.cfg['camera'],np.asarray(p['pad'])+self.pad_shift)
            self.pad_reference=reference
            self.pad_anchor_reference=vis.register(self.refs[1],reference,p['anchors'])
            self.pad_patches=vis.floor_guard_patches(reference,np.asarray(p['pad'])+self.pad_shift)
            self.pad_wings=vis.floor_wing_patches(reference,np.asarray(p['pad'])+self.pad_shift)
            if partial:
                if resume.get('release_only'):
                    self.resume_release_pending=True
                    return
                self.recover_partial_first_release(radial,(slot_x,slot_z))
                self.resume_hover_pending=True
                return
            self.held={'tick':q[3],'source':'warehouse','contact':[radial,35.5],'near_pick':True}
            self.check_hold()
            def proof(a):
                self.check_hold()
                self.confirm_pad(Slot(1,1),a)
                return vis.cargo(a,False)
            f,_,_=self.stable(proof)
            self.resume_hover_pending=True
            self.emit('near_hover_resumed',image=self.capture('resumed-first-hover',f))
            return
        if resume.get('bay'):
            is_floor=resume['bay']=='floor'
            target_tilt=self.p['floor_tilt'] if is_floor else self.p['marker_tilt']
            if not (at_travel_height(*q[1:3]) and abs(q[0]-self.p['zones']['1']['pan'])<=5 and
                    abs(q[4]-target_tilt)<=5 and 396<=q[3]<=409 and
                    self.bus.read2(4,42)==392):
                raise Stop('RESUME_POSE','첫 큐브를 든 채 1번 앞에서 멈춘 자세와 맞지 않습니다.')
            self.guard(force=True)
            self.held={'tick':q[3],'source':'warehouse','contact':[radial,35.5],'near_pick':True}
            self.check_hold()
            if is_floor:
                self.axis(5,self.p['marker_tilt'],True)
            def proof(a):
                self.check_hold()
                return vis.cargo(a,True)
            f,_,_=self.stable(proof)
            self.resume_floor_pending=is_floor
            self.emit('near_bay_resumed',image=self.capture('resumed-first-bay',f))
            return
        tilt=resume['tilt']
        x,z=tip(self.model,q[1:3])
        if not (965<=q[0]<=975 and abs(q[4]-tilt)<=2 and
                396<=q[3]<=409 and self.bus.read2(4,42)==392 and
                abs(x-radial)<=4. and 42.5<=z<=69.):
            raise Stop('RESUME_POSE','실측 팔 자세나 집게 위치가 이전 짧은 상승 기록과 맞지 않습니다.')
        self.guard(force=True)
        base=cv2.imread(str(resume['photo']))
        if base is None:
            raise Stop('RESUME_LOG','집기 전 영상을 읽지 못했습니다.')
        rows=[b for b in vis.red_boxes(base) if not b['clipped'] and vis.warehouse_pick_centered(b['cx'])]
        if len(rows)!=1:
            raise Stop('RESUME_LOG','집기 전 영상에서 대상 큐브를 하나로 확인하지 못했습니다.')
        before=rows[0]
        planned,_,_=near_pick_reach(self.p,base,before,self.cfg['camera'],tilt)
        edge=self.near_floor_edge(base,before,tilt)
        if edge is None or abs(planned-radial)>1.:
            raise Stop('RESUME_LOG','현재 보정으로 계산한 큐브 위치가 이전 기록과 맞지 않습니다.')
        self.held={'tick':q[3],'source':'warehouse','contact':[radial,35.5],'near_pick':True}
        self.check_hold()
        def proof(a):
            self.check_hold()
            b=self.near_lift_measure(a,before,edge,tilt,max_px=130.)
            return b if b is not None and b['rise_mm']>=7. and b['rise_px']>=9. and (
                abs(b['rise_mm']-(z-35.5))<=9.) else None
        f,_,obs=self.stable(proof)
        image=self.capture('resumed-first-lift',f)
        self.emit('near_lift_resumed',rise_mm=round(obs['rise_mm'],1),
                  rise_px=obs['rise_px'],image=image)

    def recover_partial_first_release(self,radial,target):
        slot=Slot(1,1)
        p=self.profile(slot)
        def observe(a):
            self.confirm_pad(slot,a)
            b=vis.cargo(a,False)
            if b is None:
                return None
            try:
                v=self.last_pad.front(a,b)
            except ValueError:
                return None
            return dict(v,cx=v['x'],box=b)
        f,a,b=self.stable(observe)
        yaw=self.last_pad.yaw(a,b['box'])
        if yaw is None:
            yaw=self.last_pad.upright_edge_yaw(a,b['box'])
        if (not -3.8<=b['height']-p['pad_zero_mm']<=3. or yaw is None or abs(yaw)>6. or
                abs(b['cx']-(p['standing'][0]+self.pad_shift[0]))>8. or
                not 1.<=b['xy'][1]-p['front_depth_mm']<=9.):
            raise Stop('PARTIAL_SEAT_UNCERTAIN','바닥에 놓인 큐브를 한 번 더 안쪽에 놓을 수 있는 자세인지 확인하지 못했습니다.')
        tick=self.jaw(392,lambda t,l:396<=t<=409,closing=True)
        if tick is None:
            raise Stop('REGRIP_CONTACT','적재판 위 큐브의 두 면을 다시 잡았는지 확인하지 못했습니다.')
        self.held={'tick':tick,'source':'warehouse','contact':[radial,35.5],'near_pick':True}
        _,_,closed=self.stable(observe)
        if abs(closed['cx']-b['cx'])>3. or abs(closed['bottom']-b['bottom'])>4.:
            raise Stop('REGRIP_SHIFT','집게를 닫는 동안 큐브가 움직여 상승하지 않습니다.')
        x,z=target
        rx,rz=tip(self.model,self.q()[1:3])
        raised=max(z+9.,rz+12.)
        vertical=(35.4,z+16.)
        self.arm(solve(self.model,rx,raised,self.q()[1:3]),(x-8.,min(160.5,x+12.5)),
                 vertical,True,seat_raise=True)
        _,_,lifted=self.stable(observe)
        if lifted['height']-closed['height']<7. or lifted['height']-p['pad_zero_mm']<8.:
            raise Stop('LIFT_UNCERTAIN','적재판에서 큐브가 충분히 떨어졌는지 확인하지 못했습니다.')
        self.emit('partial_cube_lift_verified',rise_mm=round(lifted['height']-closed['height'],1))
        self.arm_seat_at(x+7.,max(z+1.,raised-7.),(x-8.,x+10.5),(z-1.5,z+16.))
        self.confirm_pad(slot,self.fresh()[1])

    def plan_pick(self,source,target,retry=False,*,near_measure=None):
        b=target['box']
        range_box=target.get('metric_range_box',b)
        near=source=='warehouse' and 'near_tilt' in b
        far=False
        ref=target.get('metric_view_reference')
        angled=bool(source=='warehouse' and getattr(ref,'fit',{}).get('angled'))
        if angled:
            actual=self.q()
            if (not self.at_warehouse_pick_pan(actual[0]) or abs(actual[4]-ref.tilt)>2
                    or not self.p.get('warehouse_use_metric_midface') or ref.floor_edge is None):
                raise Stop('WAREHOUSE_PICK_PAN_UNCONFIRMED','회전한 큐브의 측정 자세가 달라졌습니다.',
                           details=dict(pose=actual,target_pan=self.p.get('warehouse_pick_pan'),
                                        target_tilt=ref.tilt,pan_limit_ticks=5,tilt_limit_ticks=2))
        if source=='warehouse':
            if near:
                if abs(self.q()[4]-b['near_tilt'])>2:
                    raise Stop('NEAR_TILT','가까운 큐브를 측정한 뒤 카메라 각도가 바뀌었습니다.')
                if angled or getattr(ref,'fit',{}).get('green_outline'):
                    front,bearing=ref.floor_edge
                    # Convert the angled face to the equivalent straight front edge.
                    depth=front[1]+15.*(1.-math.cos(bearing))
                    near_measure=(self._near_radius_from_depth(depth),ref.fit['yaw_deg'],
                                  abs(depth-front[1]))
                elif near_measure is None:
                    near_measure=self.warehouse_near_measure(target['pic'],b,b['near_tilt'])
                x,yaw,error=near_measure
                self.emit('near_range_verified',radial_mm=round(x,1),depth_check_mm=round(error,1))
            elif (range_box['bottom']<self.p['pickup_bands'][0][0] and self.single_cube_recipe is not None and
                    self.single_cube_recipe.get('mode')=='stack_third'):
                q0=self.guard(force=True)
                a=target['pic']
                camera=self.cfg['camera']
                region=vis.warehouse(a,self.wref,camera=camera,tilt=q0[4])
                matches=[v for v in vis.warehouse_objects(a,region,instances=True)
                         if not (v['clipped'] or v.get('partitioned') or v.get('occluded') or v.get('unresolved'))
                         and abs(v['cx']-b['cx'])<=5 and abs(v['bottom']-b['bottom'])<=5
                         and .90<=v['width']/b['width']<=1.11]
                if (not (955<=q0[0]<=975 or self.at_warehouse_pick_pan(q0[0])) or region is None or not region[2] or
                        len(matches)!=1):
                    raise Stop('FAR_CUBE_POSE','테두리 안의 창고 안쪽 큐브를 확인하지 못했습니다.')
                x=far_pick_reach(self.p,range_box,camera,target.get('metric_range_tilt',q0[4]));far=True
                ref=target.get('metric_view_reference')
                yaw=(math.degrees(ref.floor_edge[1]) if ref is not None and ref.floor_edge is not None
                     and abs(ref.tilt-q0[4])<=2 else vis.warehouse_yaw(a,b,camera,q0[4]))
                if yaw is not None:
                    floor=vis.warehouse_floor_front(a,b,camera,q0[4],yaw,wide_yaw=True)
                    if floor is not None and abs(math.degrees(floor[1])-yaw)<=4.:
                        yaw=math.degrees(floor[1])
                self.emit('far_range_verified',radial_mm=round(x,1),bottom_px=b['bottom'],yaw_deg=yaw)
            else:
                x=pick_reach(self.p,range_box)
                ref=target.get('metric_view_reference')
                if ref is not None and (ref.fit.get('isolated_faces') or ref.fit.get('green_outline')) and abs(self.q()[4]-ref.tilt)<=2:
                    yaw=ref.fit['yaw_deg']
                else:
                    yaw=vis.warehouse_yaw(target['pic'],b,self.cfg['camera'],self.q()[4])
            isolated=(not near and not far and target.get('metric_view_reference') is not None
                      and target['metric_view_reference'].fit.get('isolated_faces'))
            if angled:
                # Compare total opening to cube width before descent. Estimated
                # left/right margins are diagnostics, not contact measurements.
                from warehouse_midface import angled_jaw_room
                yaw=ref.fit['yaw_deg']
                room=angled_jaw_room(yaw,math.degrees(ref.floor_edge[1]),vis.WAREHOUSE_MAX_OPEN_TICK,0.,
                                      minimum_mm=self.p['warehouse_side_grip_attempt']['clearance_mm'])
                if room is None:
                    raise Stop('CUBE_FACE_UNALIGNED','윗면과 밑변에서 큐브 방향을 확인하지 못했습니다.',
                               details=dict(phase='angled_plan',room=room,top_deg=yaw,
                                            floor_deg=math.degrees(ref.floor_edge[1])))
                if room['gap_mm']<room['cube_span_mm']:
                    raise Stop('JAW_APERTURE','최대 집게 폭 %.2fmm보다 큐브 폭 %.2fmm가 큽니다.' %
                               (room['gap_mm'],room['cube_span_mm']),details=dict(phase='angled_plan',room=room))
            elif yaw is None or abs(yaw)>(vis.WAREHOUSE_CUBE_YAW_MAX_DEG):
                raise Stop('CUBE_FACE_UNALIGNED','창고에서 집게와 평행한 두 면을 확인하지 못했습니다.',
                           details=dict(yaw_deg=yaw,limit_deg=vis.WAREHOUSE_CUBE_YAW_MAX_DEG))
            z=35.5
        else:
            record=self.placements.get((source.zone,source.level))
            if not record:
                raise Stop('PLACEMENT_UNKNOWN','회수할 큐브의 실측 적재 위치가 없습니다.')
            x,z=record['contact']
            yaw=0.
        if retry:
            # A single bounded approach adjustment, not a second trip or a
            # larger squeezing force.
            x+=2.
            z-=1.
        if not (self.p['warehouse_near_min_radial_mm'] if near else 140)<=x<=(199. if far else 176.) or z<32.:
            raise Stop('OUT_OF_REACH','재시도를 포함해 확인된 팔 도달 범위를 벗어났습니다.')
        q=self.q()[1:3]
        try:
            poses=[solve(self.model,x,h,q) for h in (z+20.,z,z+11.)]
            for v in poses:
                xx,zz=tip(self.model,v)
                if any(not self.bounds[j][0]<=v[j-2]<=self.bounds[j][1] for j in (2,3)):
                    raise ValueError('Installed limit')
                if abs(xx-x)>1. or not 31<=zz<=110:
                    raise ValueError('Clearance')
        except ValueError as e:
            raise Stop('OUT_OF_REACH','팔의 접근과 짧은 상승 자세를 함께 계산할 수 없습니다.') from e
        self.emit('reach_verified', source=source, radial_mm=round(x,1), yaw_deg=round(yaw,1),
                  retry=retry, arm_ticks=list(poses[1]))
        return dict(source=source,target=target,x=x,z=z,poses=poses,far=far,angled_grip=angled,
                    midface_yaw=yaw if source=='warehouse' and not near and x>=166. else None)

    def jaw(self,goal,when,closing=False,timeout=JAW_CONTACT_TIMEOUT_S,step_limit=None,
            open_from_tick=None,confirm_samples=None):
        self.used.add(4)
        old=self.bus.read2(4,46)
        try:
            self.bus.write2(4,46,35)
            last=None
            if step_limit is None:
                self.write(4,goal)
                last=goal
            end=time.monotonic()+timeout+FEEDBACK_GRACE_S
            hits=0
            recent_open=[]
            recent_closed=deque(maxlen=WIDTH_CONTACT_SAMPLES)
            required=confirm_samples if confirm_samples is not None else JAW_CONTACT_CONFIRM_SAMPLES if closing else 3
            while time.monotonic()<end:
                q=self.guard()
                l=self.bus.read2(4,60)&1023
                if closing and q[3]<393:
                    raise Stop('JAW_CONTACT','집게가 정상 접촉 범위를 벗어났습니다.')
                accepted=when(q[3],l)
                if closing:
                    if accepted:
                        recent_closed.append(q[3])
                    else:
                        recent_closed.clear()
                hits=hits+1 if accepted else 0
                if open_from_tick is not None:
                    # The preceding opening step is already inside the final
                    # tolerance. Don't freeze the motor on its way to the goal.
                    recent_open=(recent_open+[q[3]])[-required:] if hits else []
                if hits>=required and (not closing or max(recent_closed)-min(recent_closed)<=1):
                    if (open_from_tick is not None and q[3]<goal and
                            (q[3]<=open_from_tick or max(recent_open)-min(recent_open)>2)):
                        self.cancel.wait(.058)
                        continue
                    if closing:
                        self.emit('jaw_contact_measured',tick=q[3],goal=self.bus.read2(4,42),load=l,pose=q)
                    return q[3]
                if step_limit is not None and not hits:
                    # Keep a short lead over measured motion. A target far
                    # from the real servo position can create a load spike.
                    next_goal=max(q[3]-step_limit,min(goal,q[3]+step_limit))
                    if next_goal!=last:
                        self.write(4,next_goal)
                        last=next_goal
                self.cancel.wait(.058)
            if open_from_tick is not None and hits>=required:
                return recent_open[-1]
            return None
        finally:
            if 1<=old<=1500:
                self.bus.write2(4,46,old)

    def open_jaw(self):
        if self.jaw(478,lambda tick,load:tick>=466) is None:
            raise Stop('JAW_OPEN','집게가 충분히 열리지 않았습니다.')
        self.held=None

    def settle_open_probe(self,probe_pose):
        # Only a floor-supported cube is present. Do not keep pushing
        # toward a larger aperture once there is room for visual feedback.
        self.open_jaw()
        end=time.monotonic()+1.8+FEEDBACK_GRACE_S
        point=np.asarray(tip(self.model,probe_pose[1:3]))
        recent=[]
        latched=False
        q=probe_pose
        load=None
        goal=None
        drift=None
        while time.monotonic()<end:
            q=self.guard(force=not recent)
            drift=float(np.linalg.norm(np.asarray(tip(self.model,q[1:3]))-point))
            if (max(abs(q[k]-probe_pose[k]) for k in (0,4))>2 or
                    max(abs(q[k]-probe_pose[k]) for k in (1,2))>5 or drift>1.5):
                break
            if not 465<=q[3]<=481:
                recent=[]
            else:
                goal=self.bus.read2(4,42)
                load=self.bus.read2(4,60)&1023
                if not latched and abs(goal-q[3])>3:
                    self.freeze((4,))
                    latched=True
                    recent=[]
                elif abs(goal-q[3])<=3:
                    recent=(recent+[q])[-3:]
                    if len(recent)==3 and max(np.ptp(recent,axis=0))<=2:
                        self.emit('warehouse_probe_open_verified',pose=q,load=load,drift_mm=round(drift,2))
                        return q
                else:
                    recent=[]
            self.cancel.wait(.065)
        self.emit('warehouse_probe_open_unsettled',probe_pose=probe_pose,pose=q,jaw_goal=goal,
                  jaw_load=load,drift_mm=drift)
        raise Stop('JAW_3D_PROBE','다시 연 집게와 팔의 정지 자세를 확인하지 못했습니다.')

    def prepare_warehouse_wide_pose(self,q):
        """Adapter hook for restoring a slightly shifted empty travel pose."""
        return q

    def open_warehouse_pick_wide(self):
        q=self.guard(force=True)
        def check_empty(p):
            if (self.region!='warehouse' or self.held is not None or
                    not 925<=p[0]<=984 or not 611<=p[4]<=646 or
                    not vis.WAREHOUSE_PREP_OPEN_MIN_TICK<=p[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
                raise Stop('JAW_APERTURE','창고를 보며 빈 집게가 열린 상태에서만 집기 폭으로 넓힐 수 있습니다.',
                           details=dict(phase='before_warehouse_wide_open',pose=p))
        check_empty(q)
        if not self.empty_ready_at_height(q):
            q=self.prepare_warehouse_wide_pose(q)
            check_empty(q)
        if not self.empty_ready_at_height(q):
            raise Stop('TRAVEL_HEIGHT','집게를 더 벌리기 전에 팔이 주행 높이 범위에 돌아오지 못했습니다.',
                       details=dict(phase='before_warehouse_wide_open',pose=q,travel_band=EMPTY_READY_BAND))
        tick=self.jaw(502,lambda v,_load:vis.WAREHOUSE_WIDE_OPEN_TICK-1<=v<=vis.WAREHOUSE_MAX_OPEN_TICK,
                      timeout=6.,step_limit=8)
        if tick is not None:
            self.emit('warehouse_pick_wide_open',actual_tick=tick,
                      make_room_mm=round((tick-470)*vis.WAREHOUSE_JAW_MM_PER_TICK,1))
            return tick
        # Stop asking the servo to open farther. If the present aperture is
        # already usable and holds its encoder position, hand off to visual
        # approach instead of treating extra width as mandatory.
        self.freeze((4,))
        end=time.monotonic()+.85+FEEDBACK_GRACE_S
        pose_limits={0:2,1:2,2:10,4:2}
        actual=q
        previous=None
        settled=0
        while time.monotonic()<end:
            actual=self.guard(force=True)
            if any(abs(actual[j]-q[j])>limit for j,limit in pose_limits.items()):
                break
            load=self.bus.read2(4,60)&1023
            usable=(465<=actual[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                    abs(self.bus.read2(4,42)-actual[3])<=3)
            settled=settled+1 if usable and previous is not None and abs(actual[3]-previous)<=1 else 0
            previous=actual[3]
            if settled>=2:
                self.emit('warehouse_pick_open_fallback',actual_tick=actual[3],wanted_tick=vis.WAREHOUSE_WIDE_OPEN_TICK,
                          jaw_load=load,estimated_extra_mm=round((actual[3]-470)*vis.WAREHOUSE_JAW_MM_PER_TICK,1))
                return actual[3]
            self.cancel.wait(.075)
        raise Stop('JAW_APERTURE','집게가 집기 접근에 필요한 열린 폭을 유지하지 못했습니다.',
                   details=dict(stop_condition='open_aperture_not_stable',start_pose=q,actual_pose=actual,
                                last_jaw_tick=actual[3],allowed_ticks=(465,vis.WAREHOUSE_MAX_OPEN_TICK),
                                elbow_delta_ticks=abs(actual[2]-q[2]),elbow_limit_ticks=pose_limits[2]))

    def square_warehouse_cube(self,target):
        """Square a floor-supported cube with the stationary jaw, without lifting."""
        q0=self.guard(force=True)
        tilt=q0[4]
        x,z=tip(self.model,q0[1:3])
        if not (self.held is None and 925<=q0[0]<=975 and 615<=tilt<=624 and
                172.<=x<=185. and 34.<=z<=47. and 465<=q0[3]<=481):
            raise Stop('SQUARE_POSE','바닥 큐브만 움직이는 정렬 자세가 아닙니다.')
        anchor=target['box']
        camera=self.cfg['camera']
        def observe(a):
            b=self.same_floor(a,target)
            if b is None or abs(b['cx']-anchor['cx'])>8. or abs(b['bottom']-anchor['bottom'])>7.:
                return None
            edge=vis.warehouse_floor_front(a,b,camera,tilt,None,wide_yaw=True)
            if edge is None:
                return None
            xy,bearing=edge
            centre=xy+15.*np.array([math.sin(bearing),-math.cos(bearing)])
            return dict(box=b,centre=centre,yaw=math.degrees(bearing),
                        cx=math.degrees(bearing),bottom=b['bottom'])
        f,a,start=self.stable(observe,tolerance=(3.,3.),timeout=4.)
        yaw=start['yaw']
        pose=vis.warehouse_open_midface(a,start['box'],camera,tilt,q0[3],yaw,wide_yaw=True)
        if not (pose is not None and 15.<=abs(yaw)<=37. and abs(pose['forward_mm'])<=5. and
                abs(pose['lateral_mm'])<=3. and 11.<=pose['tip_height_mm']<=21.):
            raise Stop('SQUARE_GEOMETRY','두 집게 끝이 기울어진 큐브 양옆에 있는지 확인되지 않았습니다.')
        self.emit('warehouse_squaring',yaw_deg=round(yaw,1),depth_mm=round(pose['forward_mm'],1),
                  image=self.capture('square-start',f))
        old=self.bus.read2(4,46)
        try:
            self.bus.write2(4,46,27)
            for i in range(16):
                q=self.guard()
                if max(abs(q[j]-q0[j]) for j in (0,1,2,4))>3:
                    raise Stop('SQUARE_TRACKING','바닥 정렬 중 팔 위치가 달라져 정지했습니다.')
                load=self.bus.read2(4,60)&1023
                if q[3]<=433:
                    break
                self.write(4,max(433,q[3]-8))
                self.cancel.wait(.14)
                self.guard()
                f,a=self.fresh()
                o=observe(a)
                if o is None or np.linalg.norm(o['centre']-start['centre'])>5.:
                    raise Stop('SQUARE_MOVED','정렬 도중 큐브가 원래 바닥 위치에서 벗어났습니다.')
                self.emit('warehouse_square_step',tick=self.q()[3],yaw_deg=round(o['yaw'],1),load=load)
                if abs(o['yaw'])<=6.:
                    break
                if abs(o['yaw'])>abs(yaw)+6.:
                    raise Stop('SQUARE_DIRECTION','큐브가 반대 방향으로 돌아 더 누르지 않았습니다.')
            else:
                raise Stop('SQUARE_NO_TURN','힘을 더 높이지 않고 바닥 정렬을 종료했습니다.')
        finally:
            if 1<=old<=1500:
                self.bus.write2(4,46,old)
            # The only commanded joint was the jaw and the cube was supported.
            self.guard(force=True)
            self.open_jaw()
        f,a,done=self.stable(observe,tolerance=(3.,3.),timeout=4.)
        if abs(done['yaw'])>7. or np.linalg.norm(done['centre']-start['centre'])>5.:
            raise Stop('SQUARE_NOT_FLAT','집게를 다시 연 뒤에도 평행한 두 면이 확인되지 않았습니다.')
        self.emit('warehouse_squared',yaw_deg=round(done['yaw'],1),image=self.capture('square-done',f))
        return dict(box=done['box'],frame=f,pic=a,square_yaw=done['yaw'])

    def correct_warehouse_reach(self,plan,anchor):
        """Close only after fresh vision confirms both open tips reached mid-face."""
        yaw=plan['midface_yaw']
        q0=self.guard(force=True)
        tilt=q0[4]
        # Hold the already open aperture instead of continuing to push
        # against the opening stop during small arm corrections.
        if not 465<=q0[3]<=481:
            raise Stop('JAW_GEOMETRY','집게가 보정할 수 있는 폭으로 열리지 않았습니다.')
        self.write(4,q0[3])
        limit=min(197. if plan.get('far') else 185.,plan['x']+12.)
        previous=None
        centered=plan.get('centered_grip',False)
        for step in range(3):
            def observe(a):
                q=self.q()
                if abs(q[0]-q0[0])>3 or abs(q[4]-tilt)>1:
                    raise Stop('JAW_GEOMETRY','집게 깊이를 확인하는 중 팔 방향이나 카메라 각도가 바뀌었습니다.')
                b=self.same_floor(a,dict(box=anchor))
                if b is None or abs(b['cx']-anchor['cx'])>4. or abs(b['bottom']-anchor['bottom'])>4.:
                    return None
                current_yaw=vis.warehouse_yaw(a,b,self.cfg['camera'],tilt)
                if current_yaw is not None and abs(current_yaw-yaw)>15.:
                    return dict(cx=b['cx'],bottom=b['bottom'],turned=True,yaw=current_yaw)
                o=vis.warehouse_open_midface(a,b,self.cfg['camera'],tilt,q[3],yaw,
                                             mid_near=centered and b['bottom']>282)
                if o is None:
                    return None
                # The stable-frame helper compares the two reported axes.
                # For this check these are the two measured jaw clearances.
                return dict(o,cx=o['forward_mm'],bottom=o['lateral_mm'],box=b)
            try:
                f,_,o=self.stable(observe,tolerance=(2.,2.),timeout=3.9)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':
                    raise
                raise Stop('JAW_GEOMETRY','연속 영상에서 열린 집게 끝과 큐브 밑면을 함께 확인하지 못해 닫지 않았습니다.') from e
            if o.get('turned'):
                self.emit('warehouse_cube_turned',yaw_deg=round(o['yaw'],1),
                          image=self.capture('jaw-cube-turned',f))
                raise Stop('CUBE_MOVED','접근 도중 큐브 방향이 바뀌어 집게를 닫지 않았습니다.')
            x,z=tip(self.model,self.q()[1:3])
            clearance=warehouse_jaw_clearance(o)
            self.emit('warehouse_jaw_depth',forward_mm=round(o['forward_mm'],1),
                      lateral_mm=round(o['lateral_mm'],1),tip_height_mm=round(o['tip_height_mm'],1),
                      jaw_side_clearance_mm=round(clearance,1),
                      radial_mm=round(x,1),step=step,image=self.capture('jaw-depth-{}'.format(self.sequence),f))
            if clearance<.5:
                raise Stop('CUBE_FACE_UNALIGNED','그 각도에서는 열린 집게가 큐브 모서리에 닿을 수 있어 접근을 멈췄습니다.')
            nxt=warehouse_reach_step(o,x,limit)
            if nxt is None and (not centered or warehouse_centered_jaws(o)):
                self.emit('warehouse_jaw_midface_verified',radial_mm=round(x,1))
                return x,z,o['box']
            if step>=2 or (nxt is not None and previous is not None and
                           previous-o['forward_mm']<(.7 if centered else 1.5)):
                raise Stop('JAW_REACH_SHORT','집게를 더 뻗었지만 큐브 옆면 중앙까지 닿지 않아 닫지 않았습니다.')
            forward_move=nxt is not None
            previous=o['forward_mm'] if forward_move else None
            nxt=x if nxt is None else nxt
            dz=(float(np.clip(15.-o['tip_height_mm'],-3.,4.)) if centered else
                float(np.clip(17.-o['tip_height_mm'],1.,4.)))
            if not forward_move and abs(dz)<1.4:
                raise Stop('JAW_GEOMETRY','두 집게가 같은 높이로 옆면 가운데를 잡을 위치인지 확인하지 못했습니다.')
            try:
                q=solve(self.model,nxt,z+dz,self.q()[1:3])
            except ValueError as e:
                raise Stop('OUT_OF_REACH','집게를 더 뻗는 자세가 확인된 범위를 벗어납니다.') from e
            reach=(x-7.,min(limit+2.,nxt+6.))
            height=(max(31.,z-6.),z+7.)
            try:
                self.arm(q,reach,height,seat_precision=True)
            except Stop as e:
                ax,az=tip(self.model,self.q()[1:3])
                if not (centered and e.code=='ARM_STALLED' and reach[0]<=ax<=reach[1] and
                        height[0]<=az<=height[1] and math.hypot(ax-x,az-z)>=.7):
                    raise
                self.emit('centered_approach_partial',radial_mm=ax,height_mm=az)

    def probe_warehouse_center(self,plan,box):
        """Measure the pad tips a second time at a nearly closed, unloaded width."""
        q0=self.guard(force=True)
        yaw=plan['midface_yaw']
        goal=int(plan.get('center_probe_goal',453))
        if not 445<=goal<=453:
            raise Stop('CENTER_PROBE','실측한 좁힘 폭을 벗어났습니다.')
        if self.jaw(goal,lambda tick,load:goal-6<=tick<=goal+6) is None:
            self.open_jaw()
            raise Stop('CENTER_PROBE','접촉 직전 집게 폭을 확인하지 못했습니다.')
        def observe(a):
            b=self.same_floor(a,dict(box=box))
            if b is None or max(abs(b[k]-box[k]) for k in ('cx','bottom'))>3.:
                return None
            q=self.q()
            if max(abs(q[j]-q0[j]) for j in (0,1,2,4))>3:
                raise Stop('CENTER_PROBE','집게를 좁히는 동안 팔 위치가 달라졌습니다.')
            o=vis.warehouse_open_midface(a,b,self.cfg['camera'],q[4],q[3],yaw,probe=True,
                                         mid_near=b['bottom']>282)
            return None if o is None else dict(o,cx=o['forward_mm'],bottom=o['tip_height_mm'])
        try:
            f,_,o=self.stable(observe,tolerance=(1.7,1.7),timeout=4.)
            self.emit('warehouse_middle_probe',depth_mm=round(o['forward_mm'],1),
                      lateral_mm=round(o['lateral_mm'],1),height_mm=round(o['tip_height_mm'],1),
                      heights_mm=o['jaw_heights_mm'],image=self.capture('center-probe',f))
            if not warehouse_centered_jaws(o):
                raise Stop('CENTER_PROBE','좁힌 뒤 집게 끝이 옆면 한가운데에서 벗어나 닫지 않았습니다.')
        except Stop:
            self.guard(force=True)
            self.open_jaw()
            raise
        return o

    def metric_grip_reference(self,target):
        from warehouse_midface import FloorReference,landmarks
        if target.get('pic') is None:
            raise Stop('JAW_CUBE_3D','입체 중앙을 확인한 집기 전 영상이 없습니다.')
        tilt=self.q()[4]
        b=target['box']
        measurement=landmarks(target['pic'],b,self.cfg['camera'],tilt)
        if measurement is None:
            raise Stop('JAW_CUBE_3D','큐브 자체의 윗면과 밑면을 함께 확인하지 못해 집게를 닫지 않았습니다.')
        marks,fit=measurement
        try:
            return FloorReference(target['pic'],b,marks,fit,tilt,camera=self.cfg['camera'])
        except ValueError as e:
            raise Stop('JAW_CUBE_3D',str(e)) from e

    def recheck_trim_center(self, inspect, target, radial, vertical, fixed):
        """Re-measure the same cube with open jaws after a small trim stalls."""
        from warehouse_midface import centered
        def read(frame):
            q=self.guard()
            x,z=tip(self.model,q[1:3])
            if (not radial[0]<=x<=radial[1] or not vertical[0]<=z<=vertical[1] or
                    max(abs(x-target[0]),abs(z-target[1]))>GRIP_POSITION_LIMIT_MM or
                    max(abs(q[i]-fixed[i]) for i in (0,3,4))>2 or
                    not 465<=q[3]<=481):
                return None
            sample=inspect(frame)
            if (not centered(sample,True,limit_mm=GRIP_POSITION_LIMIT_MM) or not sample.get('floor_relative') or
                    sample['open_clearance_mm']<1.35):
                return None
            return dict(sample,stability_coordinates=[*sample['depth_mm'],*sample['height_mm'],x,z])
        try:
            f,a,sample=self.stable(read,(1.45,1.45,1.45,1.45,.9,.9),timeout=3.)
        except Stop as error:
            if error.code!='VISION_UNSTABLE' or self.region!='warehouse' or self.held is not None:
                raise
            self.emit('warehouse_trim_center_unverified',target_mm=target,pose=self.q())
            raise Stop('JAW_3D_UNCERTAIN','미세 보정 후 집게와 같은 큐브를 영상에서 다시 맞추지 못했습니다.') from error
        sample.pop('stability_coordinates')
        self.emit('warehouse_stalled_trim_center_verified',target_mm=target,pose=self.q(),
                  depth_mm=sample['depth_mm'],height_mm=sample['height_mm'],
                  image=self.capture('trim-center-recheck',f))
        return f,a,sample

    def recover_obscured_open_jaw(self,reference,original,radial,low):
        """Unmask the jaw tips without advancing the open fingers into the cube."""
        q=self.guard(force=True)
        if (self.held is not None or not 465<=q[3]<=481 or
                not 464<=self.bus.read2(4,42)<=481 or abs(q[0]-original[0])>2 or abs(q[4]-reference.tilt)>1):
            return False
        _,frame=self.fresh()
        hit=reference.floor_match(frame)
        if hit is None or self.near_floor_edge(frame,hit[0],q[4]) is None:
            return False
        actual=self.guard(force=True)
        if max(abs(a-b) for a,b in zip(actual,q))>2:
            return False
        x,z=tip(self.model,actual[1:3])
        nx,nz=x-2.7,z+3.
        if not (radial[0]+.8<=nx<x<=radial[1]-.8 and low+1.7<=z<=43.):
            return False
        goal=solve(self.model,nx,nz,actual[1:3])
        self.emit('warehouse_open_jaw_unmask',pose=actual,goal=goal)
        try:
            self.arm(goal,(max(radial[0],nx-1.3),min(radial[1],x+2.7)),
                     (max(low,z-1.4),nz+2.),contact_precision=True,warehouse_midface_trim=True)
        except Stop as error:
            if error.code!='ARM_STALLED':
                raise
            q=self.guard(force=True)
            now=tip(self.model,q[1:3])
            if now[0]>x+.5 or now[1]<z-1.:
                raise
            self.emit('warehouse_open_jaw_unmask_remeasure',pose=q)
        return True

    def verify_open_faces_when_probe_occluded(self,reference,opened,open_pose,probe_tick):
        """Allow a checked contact attempt when narrowing hides a measured tip."""
        if (self.held is not None or not opened or not opened.get('floor_relative')
                or self.region!='warehouse' or not 611<=reference.tilt<=646
                or not np.all(np.isfinite([*opened['depth_mm'],*opened['height_mm'],
                                            opened['lateral_mm'],opened['yaw_deg'],opened['open_clearance_mm']]))
                or max(map(abs,opened['depth_mm']))>3.4 or abs(np.mean(opened['depth_mm']))>1.5
                or max(map(abs,opened['height_mm']))>3.0 or np.ptp(opened['height_mm'])>1.55
                or abs(opened['lateral_mm'])>1.35 or abs(opened['yaw_deg'])>8.):
            return None
        def same_floor(frame):
            q=self.q()
            tightened=open_pose[3]-q[3]
            if (max(abs(q[i]-open_pose[i]) for i in (0,1,2,4))>2
                    or abs(q[3]-probe_tick)>1 or not 8<=tightened<=20
                    or opened['open_clearance_mm']-tightened*vis.WAREHOUSE_JAW_MM_PER_TICK*.5<1.15):
                return None
            match=reference.floor_match(frame)
            if match is None:
                return None
            box,edge=match
            return dict(cx=box['cx'],bottom=box['bottom'],
                        stability_coordinates=[*edge[0],float(np.degrees(edge[1])),q[3]])
        try:
            return self.stable(same_floor,(.75,.75,1.1,1.),timeout=1.8)[0]
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            return None

    def confirm_elbow_probe(self,reference,frame,pose):
        """Check the same floor cube twice after narrowing, before applying pressure."""
        match=reference.floor_match(frame)
        if match is None:
            raise Stop('JAW_3D_PROBE','집게를 좁힌 영상에서 기준 큐브 밑변을 확인하지 못했습니다.')
        box=match[0]
        cx,bottom=int(round(box['cx'])),int(round(box['bottom']))
        area=np.s_[max(0,bottom-139):bottom+25,max(0,cx-127):cx+111]
        for index in range(2):
            self.cancel.wait(.13)
            f,current=self.fresh()
            q=self.guard(force=True)
            match=reference.floor_match(current)
            shift=None if match is None else [abs(match[0][k]-box[k]) for k in ('cx','bottom')]
            changed=float(np.mean(cv2.absdiff(current[area],frame[area])>40))
            if (shift is None or max(shift)>=4. or changed>=.04 or
                    max(abs(x-y) for x,y in zip(pose,q))>2 or not 458<=q[3]<=464):
                raise Stop('JAW_3D_PROBE','집게를 닫기 직전 큐브 위치나 집게 자세가 달라졌습니다.',
                           details=dict(frame=index+1,shift_px=shift,shift_limit_px=4.,change=changed,
                                        change_limit=.04,pose=q,reference_pose=pose,pose_limit_ticks=2,
                                        probe_ticks=[458,464]))
        self.emit('warehouse_elbow_cube_still',pose=q,frames=2,shift_px=shift,change=changed)

    def extend_open_elbow(self,origin,sample,radial,vertical,retry=False):
        """Extend only the elbow. Clip the lead to the checked arc and stop on feedback."""
        from arm_limits import clip_arm_goal
        q=self.guard(force=True)
        s,e=q[1:3]
        if (self.held is not None or self.region!='warehouse' or not self.at_warehouse_pick_pan(q[0])
                or max(abs(q[i]-origin[i]) for i in (0,1,3,4))>2 or abs(q[3]-sample['jaw_tick'])>1
                or not 466<=q[3]<=481 or not open_elbow_candidate(sample)):
            return False
        x,z=tip(self.model,(s,e))
        yaw=math.radians(sample['yaw_deg'])
        def clear(ss,ee):
            if not self.bounds[3][0]<=ee<=self.bounds[3][1]:
                return False
            try:
                px,pz=tip(self.model,(ss,ee))
            except ValueError:
                return False
            dx=px-x
            return (radial[0]<=px<=radial[1] and vertical[0]<=pz<=vertical[1]
                    and sample['open_clearance_mm']-abs(dx*math.sin(yaw))>=OPEN_SIDE_CLEARANCE_MM
                    and np.all(np.hypot(np.subtract(sample['depth_mm'],dx/math.cos(yaw)),
                                        np.add(sample['height_mm'],z-pz))<=10.))
        # Observed 576 -> 578 -> 582. A second command takes up play only
        # when a new image still shows the fingertips short of the cube.
        stop_tick=origin[2]+6
        if e>=stop_tick or e<origin[2]-2:
            return False
        goal=min(e+(9 if retry else 7),origin[2]+11)
        goal=clip_arm_goal(3,e,goal,s,q[4])[0]
        while goal>e and not all(clear(ss,ee) for ss in range(s-2,s+3) for ee in range(e-2,goal+3)):
            goal-=1
        if goal<=e:
            return False
        return self._drive_open_elbow(origin,q,goal,stop_tick,clear,radial,vertical,
                                      retry=retry,depth_mm=sample['depth_mm'],height_mm=sample['height_mm'])

    def finish_open_reach(self,q,end,radial,vertical,fits,*,retry=False):
        """Complete only the missing forward travel with the shoulder held."""
        from arm_limits import clip_arm_goal
        s,e=q[1:3]
        gx,gz=tip(self.model,end)
        x=tip(self.model,(s,e))[0]
        if (gx-x<=.7 or self.held is not None or self.region!='warehouse'
                or not self.at_warehouse_pick_pan(q[0]) or not 466<=q[3]<=481):
            return False

        def clear(ss,ee):
            if not all(self.bounds[j][0]<=v<=self.bounds[j][1] for j,v in ((2,ss),(3,ee))):
                return False
            try:
                px,pz=tip(self.model,(ss,ee))
                return radial[0]<=px<=radial[1] and vertical[0]<=pz<=vertical[1] and fits((ss,ee))
            except ValueError:
                return False

        # Check the whole arc, including two ticks of possible run-on.
        # Do not add the camera bias again or copy a previous cube's ticks.
        goal=e
        best=gx-x
        checked_to=e-3
        for tick in range(e+1,min(e+OPEN_ELBOW_STEP_LIMIT,self.bounds[3][1])+1):
            if (clip_arm_goal(3,e,tick,s,q[4])[0]!=tick or
                    not all(clear(ss,ee) for ss in range(s-2,s+3)
                            for ee in range(checked_to+1,tick+3))):
                break
            checked_to=tick+2
            px,pz=tip(self.model,(s,tick))
            if abs(gx-px)>=best or not grip_offset_ready((s,tick),end,(px-gx,pz-gz)):
                break
            best=abs(gx-px)
            goal=tick
        # A short command can disappear into backlash. Only on measured
        # under-travel, allow a small checked lead and brake at the original
        # depth. Include the same two-tick run-on reserve as the first pass.
        command=goal
        if retry and goal>e:
            for tick in range(goal+1,min(goal+2,e+OPEN_ELBOW_STEP_LIMIT,end[1],self.bounds[3][1])+1):
                if (clip_arm_goal(3,e,tick,s,q[4])[0]!=tick or
                        not all(clear(ss,tick+2) for ss in range(s-2,s+3))):
                    break
                px,pz=tip(self.model,(s,tick))
                if px>gx+1.25 or not grip_offset_ready((s,tick),end,(px-gx,pz-gz)):
                    break
                command=tick
        self.emit('warehouse_remaining_reach',pose=q,target=end,depth_short_mm=gx-x,
                  elbow_goal=command,stop_tick=goal,retry=retry,predicted_error_mm=best,
                  height_limit_mm=GRIP_OFFSET_POSITION_LIMIT_MM)
        if goal==e:
            return False
        return self._drive_open_elbow(q,q,command,goal,clear,radial,vertical,
                                      retry=retry,remaining_mm=gx-x)

    def _drive_open_elbow(self,origin,q,goal,stop_tick,clear,radial,vertical,*,retry,**detail):
        e=q[2]
        x=tip(self.model,q[1:3])[0]
        old=self.bus.read2(3,46)
        if not 1<=old<=1500:
            return False
        rate=56 if retry else 45
        self.emit('warehouse_open_elbow_start',pose=q,goal=goal,stop_tick=stop_tick,rate=rate,
                  retry=retry,**detail)
        try:
            self.bus.write2(3,46,rate)
            self.write(3,goal)
            for _ in range(14 if retry else 10):
                self.cancel.wait(.045 if retry else .09)
                live=self.guard(health=(3,))
                if (max(abs(live[i]-q[i]) for i in (0,1,3,4))>2 or not e-2<=live[2]<=goal+2
                        or not clear(*live[1:3])):
                    raise Stop('ARM_TRACKING','팔꿈치를 펴는 동안 측정 자세가 허용 경로를 벗어났습니다.',
                               details=dict(start=q,pose=live,elbow_ticks=[e-2,goal+2],
                                            fixed_limit_ticks=2,radial=radial,vertical=vertical))
                if live[2]>=stop_tick:
                    break
        finally:
            self.freeze((3,))
            self.bus.write2(3,46,old)
        self.cancel.wait(.45)
        actual=self.guard(force=True)
        if (max(abs(actual[i]-q[i]) for i in (0,1,3,4))>2 or not e-2<=actual[2]<=goal+2
                or not clear(*actual[1:3])):
            raise Stop('ARM_TRACKING','팔꿈치를 편 뒤 정지 자세가 허용 경로를 벗어났습니다.',
                       details=dict(start=q,pose=actual,elbow_ticks=[e-2,goal+2],
                                    fixed_limit_ticks=2,radial=radial,vertical=vertical))
        self.emit('warehouse_open_elbow_measured',pose=actual,gain_ticks=actual[2]-origin[2],
                  forward_mm=round(tip(self.model,actual[1:3])[0]-x,2),retry=retry)
        return True

    def offset_open_grip(self,plan,sample,radial,vertical,*,cube_relative=False,solution=None):
        """Apply one tool-space offset after nominal alignment, before narrowing."""
        offset=self.p.get('warehouse_grip_offset_mm')
        if (not offset or plan.get('source')!='warehouse' or not sample or
                not sample.get('floor_relative') or self.held is not None or
                self.region!='warehouse' or not getattr(self,'use_warehouse_pick_pan',False)):
            return None
        q=self.guard(force=True)
        load=self.bus.read2(4,60)&1023
        if (not self.at_warehouse_pick_pan(q[0]) or not 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK or
                abs(q[3]-sample['jaw_tick'])>1):
            raise Stop('JAW_3D_ALIGNMENT','집기 위치 보정 전에 열린 집게 자세가 달라졌습니다.',
                       details=dict(pose=q,open_tick=sample['jaw_tick'],load=load))
        start=tuple(q[1:3])
        x,z=tip(self.model,start)
        forward,down=offset['forward'],offset['down']
        yaw=math.radians(sample['yaw_deg'])
        near,cube_x=near_grip_offset(self.p,plan,x,sample)
        heights=sample['height_mm']
        reference_ok=(not near and 611<=q[4]<=630 and cube_x>=150. and
                      len(sample.get('tip_px',()))==len(heights)==2 and not sample.get('ruler_height_control')
                      and abs(sample['yaw_deg'])<=7.5 and abs(sample['tilt_deg'])<=7.5
                      and abs(sample['lateral_mm'])<=2.
                      and all(math.isfinite(v) for v in (*sample['depth_mm'],*heights)))
        measured=reference_ok and all(abs(h)<=GRIP_REFERENCE_HEIGHT_MM for h in heights)
        # Keep the measured upward arc for low tips. The perpendicular
        # target is selected only with two verified side contacts.
        raise_low_tips=reference_ok and not measured and min(heights)>=0.
        if cube_relative:
            # Already advanced tips need only the remaining distance. Do not
            # cancel the reach by aligning to the uncorrected centre first.
            measured=raise_low_tips=False
            if solution is not None:
                # The arm may have settled after the last frame. Subtract
                # the live end point from the same, absolute tool target.
                tx,tz=solution['target_mm']
                forward,down=tx-x,z-tz
            else:
                forward,down=pick_pan_contact_target(sample,offset)
            forward=max(0.,forward)
            down=max(0.,down)
            if (max(forward,down)<.7 and radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1]):
                self.emit('warehouse_pick_pan_target_reached',pose=q,remaining_mm=[forward,down])
                plan['warehouse_balance_proof']=True
                return 0.,0.
        elif measured or raise_low_tips:
            forward,down=measured_grip_travel(sample,forward,down,self.p['warehouse_pick_frame'])
            if raise_low_tips:
                down=min(down,0.)
        # The pads must still land on the side faces, even at a rotated cube.
        # Test the quantized trajectory, including any intermediate elbow arc.
        def fits(pose):
            px,pz=tip(self.model,pose)
            dx,dz=px-x,z-pz
            return (sample['open_clearance_mm']-abs(dx*math.sin(yaw))>=OPEN_SIDE_CLEARANCE_MM and
                    max(np.hypot(np.subtract(sample['depth_mm'],dx/math.cos(yaw)),
                                 np.add(sample['height_mm'],dz)))<=10.)
        max_down=max(0.,z-vertical[0]-.8)
        max_up=max(0.,vertical[1]-.8-z)
        extra=solution['extra_mm'] if cube_relative and solution is not None else (0.,0.)
        # Search nearby motor ticks against the requested contact point.
        # If the floor clips the downward step, keep the available reach.
        increment=solution.get('increment_mm',(0.,0.)) if cube_relative and solution else (0.,0.)
        # Keep the previous feasible contact as a lower bound on both axes.
        # Scaling a larger diagonal request alone can shorten the actual reach.
        requests=[(forward,down,extra)]
        if any(increment):
            requests.insert(0,(max(0.,forward-increment[0]),max(0.,down-increment[1]),
                               tuple(v-d for v,d in zip(extra,increment))))
        for reach,drop,margin,scale in ((r,d,m,k) for r,d,m in requests for k in (1.,.8,.6,.4,.2)):
            target=(x+min(reach*scale,max(0.,radial[1]-.7-x)),
                    z-max(-max_up,min(drop*scale,max_down)))
            try:
                rounded=solve(self.model,*target,start)
            except ValueError:
                continue
            aim=(x+reach*scale,z-drop*scale) if any(margin) else target
            goal=closest_open_arm_goal(self.model,start,rounded,aim,radial,vertical,self.bounds,
                                       refine=True,fits=fits if any(extra) else None,
                                       exclude=solution.get('failed_goals',()) if solution else ())
            if goal is None or goal==start or not all(fits(v) for v in arm_tick_path(start,goal)):
                continue
            gx,gz=tip(self.model,goal)
            if (gx<x-.3 or gz>z+max(0.,-down)+.3 or max(gx-x,abs(z-gz))<.7 or
                    not -.75<=target[0]-gx<=.75+margin[0] or
                    not -.75<=gz-target[1]<=.75+margin[1]):
                continue
            if any(increment) and margin!=extra:
                base_x,base_z=gx,gz
                tx=max(base_x,min(x+forward,base_x+increment[0],radial[1]-.7))
                tz=min(base_z,max(z-down,base_z-increment[1],vertical[0]+.8))
                # Check the nearest legal ticks along the requested diagonal,
                # including partial steps if the full extension is blocked.
                def improves(px,pz):
                    return (base_x<=px<=base_x+increment[0] and base_z-increment[1]<=pz<=base_z
                            and math.hypot(tx-px,tz-pz)<math.hypot(tx-gx,tz-gz))
                for part in (1.,.5,0.):
                    if math.hypot(tx-gx,tz-gz)<.1:
                        break
                    try:
                        seed=solve(self.model,base_x+part*(tx-base_x),base_z+part*(tz-base_z),start)
                    except ValueError:
                        continue
                    candidate=closest_open_arm_goal(self.model,start,seed,(tx,tz),radial,vertical,
                            self.bounds,refine=True,fits=fits,exclude=solution.get('failed_goals',()),
                            endpoint_ok=improves)
                    if candidate is not None:
                        goal=candidate
                        gx,gz=tip(self.model,goal)
                self.emit('warehouse_contact_increment',requested_mm=increment,
                          planned_gain_mm=[gx-base_x,base_z-gz],previous_goal_mm=[base_x,base_z])
            effective=offset
            if cube_relative and solution is not None:
                # With an independent floor anchor the depth reference stays
                # fixed even if the motor plan is clipped. A jaw-only estimate
                # can verify only the feasible move. Always respect the floor.
                tx,tz=solution['target_mm']
                dx,dz=solution['extra_mm']
                omitted=(min(dx,max(0.,tx-gx)),min(dz,max(0.,gz-tz)))
                forward_bias,down_bias=solution['correction_mm']
                if solution.get('floor_center_arm_mm') is None:
                    forward_bias-=omitted[0]
                else:
                    # Keep the calibrated floor reference. Only credit the new
                    # reach increment where the checked goal can deliver it.
                    forward_bias-=min(omitted[0],max(0.,dx-5.))
                plan['warehouse_contact_correction']=(forward_bias,down_bias-omitted[1])
                effective=dict(forward=offset['forward']+dx,down=offset['down']+dz)
                self.emit('warehouse_contact_goal',requested_mm=[tx,tz],planned_mm=[gx,gz],
                          extra_mm=[dx,dz],limited_mm=omitted,vertical=vertical,radial=radial)
            # A cube can be in the near band while the calibrated contact
            # still lies ahead. Never start by folding the elbow in that case.
            lead_forward=bool(cube_relative and solution and solution.get('floor_center_arm_mm') is not None
                              and solution['target_mm'][0]-x>GRIP_TRIM_AIM_MM and gx>x and goal[1]>start[1])
            self.emit('warehouse_grip_offset_started',pose=q,target=goal,requested_mm=effective,
                      forward_lead=lead_forward,
                      cube_relative=cube_relative,measured_reference=measured,raise_low_tips=raise_low_tips,
                      reference_height_mm=heights,reference_abs_limit_mm=GRIP_REFERENCE_HEIGHT_MM,
                      adjusted_mm=[round(forward,2),round(down,2)],
                      near=near,measured_cube_radius_mm=round(cube_x,2),planned_cube_radius_mm=plan.get('x'),
                      planned_mm=[round(gx-x,2),round(z-gz,2)])
            try:
                self.arm(goal,radial,vertical,contact_precision=True,warehouse_midface_trim=True,
                         grip_offset=True,offset_near=near and not lead_forward,offset_fits=fits,
                         visual_replan=bool(cube_relative and solution))
            except Stop as error:
                if solution is not None and error.code in ('ARM_STALLED','ARM_DEADLINE'):
                    solution['failed_goal']=goal
                    plan.pop('warehouse_contact_correction',None)
                raise
            def settled():
                actual=self.guard(force=True)
                xx,zz=tip(self.model,actual[1:3])
                delta=(xx-x,z-zz)
                error_mm=(xx-gx,zz-gz)
                if (max(abs(actual[i]-q[i]) for i in (0,3,4))>2 or not radial[0]<=xx<=radial[1] or not vertical[0]<=zz<=vertical[1]
                        or not fits(actual[1:3]) or not grip_offset_ready(actual[1:3],goal,error_mm)):
                    raise Stop('JAW_3D_ALIGNMENT','보정 후 열린 집게가 예상한 접촉 범위를 벗어났습니다.',
                               details=dict(pose=actual,target=goal,offset_mm=delta,goal_error_mm=[xx-gx,zz-gz],
                                            goal_limit_mm=GRIP_OFFSET_POSITION_LIMIT_MM,contact_limit_mm=10.,
                                            tick_error=grip_offset_tick_errors(actual[1:3],goal),
                                            tick_limit=GRIP_OFFSET_TICK_LIMITS))
                return actual,delta,error_mm
            actual,delta,error_mm=settled()
            reach_tolerance=GRIP_TRIM_AIM_MM if near else .7
            if cube_relative and error_mm[0]<-reach_tolerance:
                # Latch the actual shoulder, then solve from the settled pair.
                self.freeze((2,3))
                actual,delta,error_mm=settled()
                for retry in ((False,) if near else (False,True)):
                    before=error_mm[0]
                    sent=self.finish_open_reach(actual,goal,radial,vertical,fits,retry=retry)
                    actual,delta,error_mm=settled()
                    self.emit('warehouse_remaining_reach_measured',pose=actual,goal_error_mm=error_mm,
                              command_sent=sent,retry=retry,forward_gain_mm=round(error_mm[0]-before,3),
                              short_mm=round(max(0.,-error_mm[0]),3),aim_mm=reach_tolerance)
                    if (not sent or error_mm[0]>=-reach_tolerance or retry
                            or (error_mm[1]>GRIP_TRIM_AIM_MM and error_mm[0]-before<.3
                                and extra[1]>0 and error_mm[0]<-GRIP_TRIM_AIM_MM)
                            or (self.bus.read2(3,58)&1023)!=0):
                        break
            if extra[1]>0 and error_mm[1]>GRIP_TRIM_AIM_MM:
                # The reach-only correction can leave the pads high even
                # when the relaxed handoff accepts their position. Aim for
                # one short, lower grasp from stationary encoder feedback.
                self.freeze((2,3))
                actual,delta,error_mm=settled()
                remaining=error_mm[1]
                pair=actual[1:3]
                ax,az=tip(self.model,pair)
                aim=(ax+min(2.4,max(0.,gx-ax)),max(gz,az-2.4,vertical[0]+1.2))
                def lower_fits(pose):
                    px,pz=tip(self.model,pose)
                    return fits(pose) and px>=ax-.5 and (near or px<=max(gx,ax)+.5) and pz>=aim[1]-.3
                lower_goal=None
                if remaining>GRIP_TRIM_AIM_MM and az-aim[1]>=.8:
                    try:
                        rounded=solve(self.model,*aim,pair)
                    except ValueError:
                        rounded=None
                    if rounded is not None:
                        lower_goal=closest_open_arm_goal(self.model,pair,rounded,aim,radial,vertical,
                                self.bounds,refine=True,fits=lower_fits,
                                exclude=solution.get('failed_goals',()),improve=True)
                if (lower_goal is not None and az-tip(self.model,lower_goal)[1]>=.8
                        and (near or gx-ax<=GRIP_TRIM_AIM_MM or tip(self.model,lower_goal)[0]-ax>=.8)):
                    self.emit('warehouse_grip_height_trim_started',pose=actual,target=lower_goal,
                              above_goal_mm=remaining,forward_short_mm=gx-ax,near=near,aim_mm=aim,vertical=vertical)
                    try:
                        self.arm(lower_goal,radial,vertical,contact_precision=True,warehouse_midface_trim=True,
                                 grip_offset=True,offset_near=near or gx-ax<=GRIP_TRIM_AIM_MM,
                                 offset_fits=lower_fits,visual_replan=True)
                    except Stop as error:
                        if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                            raise
                        self.freeze((2,3))
                        self.emit('warehouse_grip_height_trim_settled',reason=error.code)
                    actual,delta,error_mm=settled()
                    self.emit('warehouse_grip_height_trim_measured',pose=actual,
                              lowering_mm=round(remaining-error_mm[1],3),
                              forward_gain_mm=round(gx+error_mm[0]-ax,3),
                              above_goal_mm=round(error_mm[1],3))
            visual_handoff=max(map(abs,error_mm))>GRIP_TRIM_AIM_MM
            if not cube_relative and (visual_handoff or measured or raise_low_tips):
                plan['offset_probe_pose']=tuple(actual)
            self.emit('warehouse_grip_offset_measured',pose=actual,forward_mm=round(delta[0],2),
                      down_mm=round(delta[1],2),requested_mm=effective,goal_error_mm=error_mm,
                      goal_limit_mm=GRIP_OFFSET_POSITION_LIMIT_MM,tick_limit=GRIP_OFFSET_TICK_LIMITS,
                      tick_error=grip_offset_tick_errors(actual[1:3],goal))
            if cube_relative:
                plan['warehouse_checked_reach_mm']=gx
                if solution and solution.get('floor_center_arm_mm') is not None:
                    plan['warehouse_full_reach_mm']=float(solution['target_mm'][0])
            plan['warehouse_balance_proof']=True
            return delta
        self.emit('warehouse_grip_offset_limited',pose=q,requested_mm=offset,radial_mm=radial,
                  vertical_mm=vertical,clearance_mm=sample['open_clearance_mm'],contact_limit_mm=10.)
        return None

    def prefer_midface(self,opened,pose,radial,vertical,failed,limit,inspect):
        """One optional adjustment with empty open jaws, then fresh evidence."""
        if (self.held is not None or self.region!='warehouse' or not self.at_warehouse_pick_pan(pose[0])
                or not 466<=pose[3]<=481 or abs(pose[3]-opened['jaw_tick'])>1):
            return None
        measured=self.guard(force=True)
        if (max(abs(v-w) for v,w in zip(measured,pose))>1 or not self.at_warehouse_pick_pan(measured[0])
                or not 466<=measured[3]<=481 or abs(measured[3]-opened['jaw_tick'])>1):
            return None
        pose=measured
        start=tuple(pose[1:3])
        goal=midface_preference_goal(self.model,start,opened,radial,vertical,self.bounds,failed,limit)
        if goal is None:
            self.emit('warehouse_midface_preference_skipped',pose=pose,quality=contact_quality(opened),
                      reason='no_better_clear_path_or_already_centered')
            return None
        self.emit('warehouse_midface_preference_started',pose=pose,target=goal,quality=contact_quality(opened))
        try:
            self.arm(goal,radial,vertical,contact_precision=True,visual_replan=True)
        except Stop as exc:
            if exc.code not in ('ARM_STALLED','ARM_DEADLINE'):
                raise
            self.freeze((2,3))
            self.emit('warehouse_midface_preference_settled',reason=exc.code)
        live=self.guard(force=True)
        x,z=tip(self.model,live[1:3])
        if (not radial[0]<=x<=radial[1] or not vertical[0]<=z<=vertical[1]
                or max(abs(live[k]-pose[k]) for k in (0,3,4))>2):
            raise Stop('ARM_TRACKING','중앙 보정 후 팔 범위 또는 집게·카메라 자세가 달라졌습니다.',
                       details=dict(before=pose,actual=live,radial=radial,vertical=vertical,fixed_limit_ticks=2))
        def remeasure(frame):
            sample=inspect(frame)
            if (sample and sample.get('floor_relative') and len(sample.get('tip_px',()))==2
                    and sample['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM
                    and max(abs(v-w) for v,w in zip(self.q(),live))<=2
                    and abs(sample['yaw_deg']-opened['yaw_deg'])<=1.5):
                return sample
        _,frame,checked=self.stable(remeasure,(1.45,1.45),timeout=3.,required_frames=2)
        self.emit('warehouse_midface_preference_measured',pose=live,before=contact_quality(opened),
                  after=contact_quality(checked),target=goal)
        return frame,checked

    def correct_metric_grip(self,plan,reference):
        """Use cube-relative feedback, then recheck each tip just before closing."""
        from warehouse_midface import (NEAR_PAIRED_LATERAL_MM,centered,centered_for_lift,central_in_both_views,central_after_retreat,confirmed_after_retreat,confirmed_center_band,confirmed_extended_grip_attempt,confirmed_middle_after_trim,confirmed_near_side_probe,confirmed_near_trim_contact,confirmed_paired_probe_close,confirmed_side_grip_attempt,floor_contact_trim_for_lift,
                                       extended_grip_probe_candidate,far_midface_contact,floor_jaw_observation,floor_lateral_trim_for_lift,floor_reach_extension,
                                       floor_midface_settle_step,floor_visual_feedback_step,in_place_midface_probe_ready,jaw_observation,jaw_tip_reference,
                                       near_side_probe_window,open_lateral_realign_candidate,probe_position_error_ratio,reachable_side_grip,ruler_grip_observation,ruler_grip_probe_ready,stationary_lateral_trim_allowed,warehouse_depth_allowance,warehouse_reach_reserve)
        from warehouse_midface import NarrowedJawReference,narrowed_jaw_reference
        plan.pop('warehouse_width_contact',None)
        plan.pop('warehouse_checked_reach_mm',None)
        plan.pop('warehouse_full_reach_mm',None)
        adaptive=getattr(self,'adaptive_warehouse_jaws',False)
        use_floor=getattr(reference,'floor_edge',None) is not None
        anchor=reference
        isolated=bool(reference.fit.get('isolated_faces')) or use_floor
        gref=None
        probe_ref=None
        visibility=dict(cube_changed=0,jaw_unknown=0,camera_changed=0)
        per_check={}
        original=self.guard(force=True)
        angled=plan.get('angled_grip',False)
        if angled:
            from warehouse_midface import angled_contact_room, angled_contact_ready
            if not (use_floor and adaptive and self.at_warehouse_pick_pan(original[0])
                    and self.held is None and reference.fit.get('angled')):
                raise Stop('JAW_3D_ALIGNMENT','회전한 큐브를 집기 전 기준 자세를 확인하지 못했습니다.',
                           details=dict(pose=original,phase='angled_contact'))
        near=631<=reference.tilt<=646
        planned_probe=int(plan.get('center_probe_goal',460 if adaptive else 452))
        near_probe_min=None
        side_limits=self.p.get('warehouse_side_grip_attempt')
        grip_lateral_limit=side_limits['lateral_mm'] if side_limits else GRIP_LATERAL_LIMIT_MM
        alignment_limit=self.p.get('warehouse_alignment_lateral_mm',grip_lateral_limit)
        trim_lateral_limit=self.p.get('warehouse_stationary_lateral_trim_max_mm',grip_lateral_limit)
        # A verified open-jaw approach can correct depth and height before
        # remeasuring lateral alignment. This is not a closing tolerance.
        approach_lateral_limit=(self.p.get('warehouse_open_approach_lateral_max_mm',grip_lateral_limit)
                                if adaptive and use_floor else grip_lateral_limit)
        # This is an approach window, not a request to force a stalled joint.
        low=29. if near else 31.
        high=62.
        radial=(self.p['warehouse_near_min_radial_mm'] if near else max(133.,plan['x']-12.),
                min(197.5 if plan.get('far') else 186.,plan['x']+13.))

        def reject_view(reason,q,**detail):
            entry=per_check.setdefault(reason,{'count':0})
            entry['count']+=1
            entry['last']=dict(detail,pose=q)

        def remember_open_tips(frame,observation,tick):
            nonlocal gref
            linkage=observation.get('jaw_linkage',{})
            predicted=linkage.get('predicted_sides',())
            pair=jaw_tip_reference(frame,observation['tip_px'],tick,predicted_sides=predicted)
            if predicted:
                # Use this frame for the paired aperture check only. Keep the
                # last directly observed pair for tracking at the open width.
                plan['warehouse_jaw_linkage_used']=True
                plan['warehouse_balance_proof']=True
                self.emit('warehouse_linkage_open_estimated',pose=self.q(),**linkage)
            else:
                gref=pair
            return pair

        def report_window(phase,index,stats,axes):
            rejected=stats.pop('_rejected_frame',None)
            named_axes=[axes[i] for i in stats.get('last_window_exceeded_axes',[]) if i<len(axes)]
            counts={key:value['count'] for key,value in per_check.items()}
            dominant=max(counts,key=counts.get) if counts else None
            detail=dict(phase=phase,index=index,stability=dict(stats,axes=axes,exceeded=named_axes),
                        most_frequent_rejection=dominant,rejections=dict(per_check))
            if rejected is not None:
                detail['rejected_frame_id']=rejected.get('frame_id')
                if rejected.get('jpeg'):
                    detail['rejected_image']=self.capture('grip-'+phase+'-rejected-'+str(index),rejected)
            self.emit('warehouse_grip_vision_window_failed',**detail)
            return detail

        def open_vision_message(detail):
            state=detail['stability'].get('reason')
            if state=='measurement_spread_above_tolerance':
                return '영상에서 집게 위치를 읽었지만 연속 측정값의 차이가 허용 범위를 넘었습니다.'
            label={
                'camera_pose_changed':'카메라 또는 팔의 좌우 각도가 기준 자세와 달라졌습니다.',
                'same_cube_floor_not_verified':'같은 큐브의 바닥 기준선을 다시 확인하지 못했습니다.',
                'same_cube_surface_not_verified':'같은 큐브의 면을 다시 확인하지 못했습니다.',
                'camera_tilt_outside_jaw_calibration':'카메라 기울기가 집게 위치 보정 범위를 벗어났습니다.',
                'projected_jaw_axis_out_of_band':'예측된 집게 중심이 영상 검색 범위를 벗어났습니다.',
                'projected_jaw_axis_not_near_cube':'예측된 집게 중심과 영상 속 큐브 중심의 차이가 큽니다.',
                'no_visible_jaw_pair':'영상에서 양쪽 집게 끝을 한 쌍으로 찾지 못했습니다.',
                'reacquired_tips_disagree_with_previous':'다시 찾은 집게 끝 위치가 앞서 검출한 위치와 일치하지 않습니다.',
                'jaw_span_fit_residual':'검출된 집게 끝의 3D 위치가 측정된 집게 폭과 일치하지 않습니다.',
                'jaw_contacts_not_on_opposite_halves':'계산된 두 집게 끝이 큐브 중심을 사이에 두지 않습니다.',
                'jaw_contacts_do_not_bracket_side_planes':'계산된 두 집게 끝이 큐브 양쪽 면 바깥에 있지 않습니다.',
            }.get(detail['most_frequent_rejection'])
            if label:
                return label
            return '집게를 닫기 전 영상 재측정에 실패했습니다.'

        applied_offset=None
        extra_contact=False
        probe_pose=None
        def inspect(a,probe=False,open_sample=None,refresh_pose=None,probe_failure=None):
            nonlocal gref
            q=self.q()
            if isinstance(gref,NarrowedJawReference) and not gref.matches(q):
                self.emit('warehouse_narrowing_reference_expired',expected=gref.pose,pose=q,limit_ticks=2)
                gref=None
            if abs(q[0]-original[0])>3 or abs(q[4]-reference.tilt)>2:
                visibility['camera_changed']+=1
                reject_view('camera_pose_changed',q,reference_pan=original[0],reference_tilt=reference.tilt,
                            pan_error_ticks=q[0]-original[0],tilt_error_ticks=q[4]-reference.tilt,
                            pan_limit_ticks=3,tilt_limit_ticks=2)
                return None
            diagnostic={}
            if use_floor:
                match=reference.floor_match(a)
                renewed=False
                if (match is None and refresh_pose is not None and
                        max(abs(v-w) for v,w in zip(q,refresh_pose))<=2 and FLOOR_REACQUIRE_MIN_JAW_TICK<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK):
                    match=anchor.floor_reacquire(a)
                    renewed=match is not None
                if match is None:
                    visibility['cube_changed']+=1
                    reject_view('same_cube_floor_not_verified',q,reference_box=getattr(reference,'box',None),
                                reacquire_allowed=refresh_pose is not None)
                    return None
                live_box,floor_edge=match
                search_box=getattr(reference,'box',None) if not renewed else None
                search={'search_reference':search_box} if search_box is not None else {}
                found=floor_jaw_observation(a,live_box,self.cfg['camera'],q[4],q[3],
                                            floor_edge,probe=probe,previous=probe_ref if probe else gref,
                                            open_sample=open_sample,
                                            diagnostics=diagnostic,**search)
                if found is None and probe_failure is not None and diagnostic.get('reason')=='probe_geometry_disagrees_with_open':
                    probe_failure.update(pose=q,edge=floor_edge,diag=diagnostic.copy())
                if found is not None and (not probe or open_sample is not None):
                    found,report=ruler_grip_observation(
                        self.p.get('warehouse_right_jaw_height_calibration'),found,q,opened=open_sample)
                    if report is not None:
                        found['_ruler_height_report']=report
                if found is not None and refresh_pose is not None:
                    xy,yaw=floor_edge
                    found['stability_coordinates']=[found['cx'],found['bottom'],*xy,
                                                    math.degrees(yaw),int(renewed)]
                    if renewed:
                        found['floor_refresh']=match
            elif not reference.unchanged(a):
                visibility['cube_changed']+=1
                reject_view('same_cube_surface_not_verified',q,reference_box=reference.box)
                return None
            else:
                found=jaw_observation(a,reference.box,self.cfg['camera'],q[4],q[3],reference.fit,
                                      probe=probe,previous=gref,diagnostics=diagnostic)
            if found is None:
                visibility['jaw_unknown']+=1
                reject_view(diagnostic.pop('reason','jaw_observation_missing'),q,**diagnostic)
            if found is not None and applied_offset is not None:
                # Compare both apertures with the new contact target. Never
                # bias measured lateral clearance, raw tips or cube position.
                dx,down=applied_offset
                depth,height=found['depth_mm'],found['height_mm']
                d=np.add(depth,dx/math.cos(math.radians(found['yaw_deg'])))
                h=np.subtract(height,down)
                # Correct the target, never the physical edges of a 30 mm cube.
                distances=np.hypot(d,h) if extra_contact else np.hypot(depth,height)
                if extra_contact and not raw_pads_on_faces(depth,height):
                    reject_view('offset_pad_outside_cube',q,depth_mm=depth,height_mm=height,
                                half_side_mm=15.,depth_limit_mm=RAW_PAD_DEPTH_LIMIT_MM,
                                height_limit_mm=RAW_PAD_HEIGHT_LIMIT_MM)
                    return None
                # A narrowing jaw can already touch the cube. Only the
                # approach needs free space; both views still need both pads.
                # Corrected depth can exceed the raw pad offset. Keep the
                # physical face check above independent of the target bias.
                if not (np.all(distances<=10.) or (extra_contact and
                        np.all(np.abs(d)<=MAX_PROBE_TIP_DEPTH_MM) and np.all(np.abs(h)<=PROBE_HEIGHT_LIMIT_MM))):
                    reject_view('offset_outside_side_faces',q,depth_mm=depth,height_mm=height,
                                offset_mm=applied_offset,corrected_depth_mm=d.tolist(),
                                corrected_height_mm=h.tolist(),distance_mm=distances.tolist(),
                                probe=probe,limit_mm=10.,corrected_depth_limit_mm=MAX_PROBE_TIP_DEPTH_MM,
                                corrected_height_limit_mm=PROBE_HEIGHT_LIMIT_MM)
                    return None
                if not probe and not found['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM:
                    reject_view('offset_open_clearance',q,clearance_mm=found['open_clearance_mm'],minimum_mm=OPEN_SIDE_CLEARANCE_MM)
                    return None
                found=dict(found,raw_contact_mm=[depth,height],offset_mm=applied_offset,
                           depth_mm=d.tolist(),height_mm=h.tolist(),cx=float(d.mean()),bottom=float(h.mean()))
            return found

        def offset_and_recheck(sample,*,cube_relative=False,solution=None):
            nonlocal applied_offset,gref,probe_pose,reference,extra_contact
            if not (adaptive and use_floor):
                return None
            plan.pop('offset_probe_pose',None)
            travel=self.offset_open_grip(plan,sample,radial,(low,high),cube_relative=cube_relative,solution=solution)
            if travel is None:
                return None
            probe_pose=plan.pop('offset_probe_pose',None)
            # Check calibrated reaches and partial offsets at both widths
            # using raw contacts, without applying the old offset a second time.
            applied_offset=travel if probe_pose is None else None
            extra_contact=bool(cube_relative and solution and any(solution['extra_mm']))
            if cube_relative:
                # Use the same target at both apertures, even if a joint
                # stopped short. Validate actual motion against raw images.
                bias=self.p['warehouse_grip_offset_mm']
                applied_offset=(plan.pop('warehouse_contact_correction',solution['correction_mm'])
                                if solution is not None else (bias['forward'],bias['down']))
            gref=None
            # The last few millimetres can change the measured bottom edge.
            # Only refresh from two consistent views at the stopped pose.
            refresh=None
            if hasattr(anchor,'floor_reacquire') and hasattr(reference,'with_floor_match'):
                pose=self.guard(force=True)
                if FLOOR_REACQUIRE_MIN_JAW_TICK<=pose[3]<=vis.WAREHOUSE_MAX_OPEN_TICK:
                    refresh=pose
            def motion_matches(fresh,**measurements):
                depth,height=fresh['motion_error_mm']
                for name,value,limit in (('offset_depth_change_mm',depth,GRIP_DEPTH_CHANGE_LIMIT_MM),
                                         ('offset_height_change_mm',height,GRIP_POSITION_LIMIT_MM)):
                    if not math.isfinite(value) or value>limit:
                        reject_view(name,self.q(),actual=value,limit=limit,
                                    violation='above_upper' if math.isfinite(value) else 'invalid_measurement',
                                    excess_mm=value-limit if math.isfinite(value) else None,
                                    depth_limit_mm=GRIP_DEPTH_CHANGE_LIMIT_MM,height_limit_mm=GRIP_POSITION_LIMIT_MM,
                                    travel_mm=travel,**measurements)
                        return False
                return True

            def same_faces(pic):
                fresh=inspect(pic,refresh_pose=refresh)
                if fresh is None:
                    return None
                if probe_pose is not None:
                    q=self.guard(force=True)
                    if (max(abs(v-w) for v,w in zip(q,probe_pose))>2
                            or not offset_probe_ready(fresh,lateral_limit_mm=grip_lateral_limit)):
                        reject_view('offset_unconfirmed_side_faces',q,depth_mm=fresh['depth_mm'],
                                    height_mm=fresh['height_mm'],height_limit_mm=GRIP_POSITION_LIMIT_MM,side_limit_mm=7.)
                        return None
                    dx,down=travel
                    travel_depth=dx/math.cos(math.radians(fresh['yaw_deg']))
                    depth_delta=np.subtract(fresh['depth_mm'],sample['depth_mm'])+travel_depth
                    height_delta=np.subtract(fresh['height_mm'],sample['height_mm'])-down
                    fresh['motion_error_mm']=[float(np.max(np.abs(v))) for v in (depth_delta,height_delta)]
                    if not motion_matches(fresh,depth_delta_mm=depth_delta.tolist(),height_delta_mm=height_delta.tolist()):
                        return None
                    return fresh
                expected_depth,expected_height=sample['depth_mm'],sample['height_mm']
                if cube_relative:
                    dx,down=travel
                    raw_depth,raw_height=fresh['raw_contact_mm']
                    expected_depth=np.subtract(expected_depth,dx/math.cos(math.radians(fresh['yaw_deg'])))
                    expected_height=np.add(expected_height,down)
                else:
                    raw_depth,raw_height=fresh['depth_mm'],fresh['height_mm']
                height_change=float(np.max(np.abs(np.subtract(raw_height,expected_height))))
                depth_change=float(np.max(np.abs(np.subtract(raw_depth,expected_depth))))
                fresh['motion_error_mm']=[depth_change,height_change]
                # A second aperture can corroborate a nontrivial correction.
                # This sampling trigger never rejects an otherwise valid frame.
                if cube_relative and PROBE_AIM_HEIGHT_MM<height_change<=GRIP_POSITION_LIMIT_MM:
                    if offset_probe_ready(fresh,lateral_limit_mm=grip_lateral_limit):
                        fresh['verify_contact_at_probe']='corrected'
                    elif ((not solution or solution.get('floor_center_arm_mm') is None) and
                          offset_probe_ready(dict(fresh,depth_mm=raw_depth,height_mm=raw_height),
                                             lateral_limit_mm=grip_lateral_limit)):
                        fresh['verify_contact_at_probe']='raw'
                # Independent two-aperture proof can resolve model disagreement.
                recheck=extra_contact and (depth_change>GRIP_DEPTH_CHANGE_LIMIT_MM or height_change>GRIP_POSITION_LIMIT_MM)
                if (recheck and np.isfinite([depth_change,height_change]).all()
                        and corrected_contact_matches(sample,fresh,lateral_limit_mm=grip_lateral_limit)):
                    fresh['verify_contact_at_probe']='corrected'
                    fresh['target_recheck']=dict(depth_change_mm=float(depth_change),
                        height_change_mm=float(height_change),travel_mm=travel,
                        depth_error_mm=fresh['depth_mm'],height_error_mm=fresh['height_mm'],
                        depth_limit_mm=GRIP_DEPTH_CHANGE_LIMIT_MM,height_limit_mm=PROBE_HEIGHT_LIMIT_MM)
                checks=[('open_width_ticks',abs(fresh['jaw_tick']-sample['jaw_tick']),2),
                        ('lateral_mm',abs(fresh['lateral_mm']),grip_lateral_limit)]
                for name,value,limit in checks:
                    if not np.isfinite(value) or value>limit:
                        reject_view('offset_'+name,self.q(),actual=float(value),limit=limit,
                                    depth_error_mm=fresh['depth_mm'],height_error_mm=fresh['height_mm'],
                                    depth_limit_mm=GRIP_DEPTH_CHANGE_LIMIT_MM,height_limit_mm=PROBE_HEIGHT_LIMIT_MM,
                                    correction_mm=applied_offset,travel_mm=travel)
                        return None
                if 'target_recheck' not in fresh and not motion_matches(
                        fresh,depth_error_mm=fresh['depth_mm'],height_error_mm=fresh['height_mm'],correction_mm=applied_offset):
                    return None
                return fresh
            per_check.clear()
            stats={}
            try:
                tolerances=(1.45,1.45)
                axes=['depth_residual_mm','height_residual_mm']
                if refresh is not None:
                    tolerances+=(.85,.85,1.25,0.)
                    axes+=['floor_x_mm','floor_y_mm','floor_yaw_deg','reacquired']
                photo,frame,live=self.stable(same_faces,tolerances,timeout=3.,required_frames=2,
                                             diagnostics=stats,axes=axes)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                detail=report_window('offset',1,stats,axes)
                message='집기 위치 보정 뒤 같은 큐브 양쪽의 접촉 위치를 확인하지 못했습니다.'
                reason=detail['most_frequent_rejection']
                axis={'offset_depth_change_mm':'깊이','offset_height_change_mm':'높이'}.get(reason)
                if axis and stats.get('valid_frames')==0:
                    last=detail['rejections'][reason]['last']
                    if last.get('violation')=='above_upper':
                        message=('집기 보정 후 영상 탈락의 주된 원인은 {} 변화 오차 상한 초과입니다. '
                                 '해당 검사 마지막 값 {:.3f}mm, 상한 {:.3f}mm, 초과량 {:.3f}mm.').format(
                                     axis,last['actual'],last['limit'],last['excess_mm'])
                raise Stop('JAW_3D_UNCERTAIN',message,details=detail) from error
            renewed=live.pop('floor_refresh',None)
            live.pop('stability_coordinates',None)
            if renewed is not None:
                reference=reference.with_floor_match(*renewed)
                self.emit('warehouse_offset_floor_reacquired',pose=refresh,
                          yaw_deg=round(math.degrees(renewed[1][1]),2),frames=2)
            verify=live.pop('verify_contact_at_probe',None)
            if verify:
                probe_pose=self.guard(force=True)
                if verify=='raw':
                    applied_offset=None
                    live['depth_mm'],live['height_mm']=live.pop('raw_contact_mm')
                    live.pop('offset_mm')
                    live['cx']=float(np.mean(live['depth_mm']))
                    live['bottom']=float(np.mean(live['height_mm']))
                if 'target_recheck' in live:
                    self.emit('warehouse_offset_target_recheck',pose=probe_pose,**live['target_recheck'])
                else:
                    self.emit('warehouse_offset_height_recheck',pose=probe_pose,coordinates=verify,
                              height_limit_mm=GRIP_OFFSET_POSITION_LIMIT_MM,paired_limit_mm=GRIP_POSITION_LIMIT_MM)
            depth_change,height_change=live.pop('motion_error_mm')
            self.emit('warehouse_grip_offset_verified',observation=live,
                      depth_change_mm=depth_change,height_change_mm=height_change,
                      depth_limit_mm=GRIP_DEPTH_CHANGE_LIMIT_MM,height_limit_mm=GRIP_POSITION_LIMIT_MM,
                      image=self.capture('warehouse-offset',photo))
            return frame,live

        def lower_before_close(sample,pose,*,stalled=False,recover=False):
            """Use fresh yellow pads and the same floor cube before closing."""
            nonlocal gref
            wide=stalled and 481<pose[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
            # Called on a stall only after BOTH current views qualified.
            # Do not reject the same wide pose with the narrow 15 mm check.
            level_drop=bool(not recover and max(sample['depth_mm'])<-2.
                            and min(sample['height_mm'])<LOWER_PAD_AIM_MM-.65
                            and sample.get('floor_relative') and 'raw_contact_mm' not in sample)
            def eligible(view,*,calibrated=False):
                if not wide:
                    return yellow_cover_close_ready(view,grip_lateral_limit,calibrated=calibrated)
                return (view.get('jaw_contour',{}).get('method')=='yellow_cover'
                        and not view.get('jaw_linkage',{}).get('predicted_sides')
                        and not view.get('ruler_height_control') and len(view.get('tip_px',()))==2
                        and view['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM
                        and abs(view['lateral_mm'])<=grip_lateral_limit
                        and abs(view['yaw_deg'])<=10.5 and abs(view['tilt_deg'])<=7.5
                        and (raw_pads_on_faces(view['depth_mm'],view['height_mm']) or
                             level_drop and max(map(abs,view['height_mm']))<=RAW_PAD_HEIGHT_LIMIT_MM
                             and max(np.hypot(view['depth_mm'],view['height_mm']))<=STALL_FACE_LIMIT_MM))
            if (not calibrated_pick or self.held is not None or not (466<=pose[3]<=481 or wide)
                    or not eligible(sample)):
                return sample,pose
            raw=sample.get('raw_contact_mm',(sample['depth_mm'],sample['height_mm']))
            start=self.guard(force=True)
            if max(abs(v-w) for v,w in zip(start,pose))>2 or abs(start[3]-sample['jaw_tick'])>1:
                raise Stop('ARM_TRACKING','집기 직전 두 집게의 위치가 측정 자세에서 달라졌습니다.',
                           details=dict(pose=start,reference=pose,limit_ticks=2,jaw_limit_ticks=1))
            vertical=(low,high)
            x0,z0=tip(self.model,start[1:3])
            # A commanded position is not evidence that the elbow reached it.
            # Use only the missing part of the feasible target, never reapply
            # the full calibrated bias to the measured contacts.
            measured_short=float(np.mean(raw[0]))*math.cos(math.radians(sample['yaw_deg']))
            remaining=max(0.,plan.get('warehouse_checked_reach_mm',x0+measured_short)-x0)
            # Anchor a single reach budget at the live open pose, not at the
            # clipped first waypoint. Never add another 10 mm after a retry.
            full=plan.get('warehouse_full_reach_mm',x0)
            reach=min(PAD_FORWARD_REACH_MM,full-x0,radial[1]-x0-.7)
            center=False
            if (not wide and not recover and 'raw_contact_mm' in sample and reach>5.
                    and min(sample['depth_mm'])>=3. and np.mean(sample['depth_mm'])>=5.
                    and min(raw[1])<LOWER_PAD_AIM_MM-.65):
                choose,clear=lower_pad_path(self.model,start[1:3],sample,radial,vertical,self.bounds,
                                            grip_lateral_limit,reach,center=True)
                first=choose(start[1:3],0)
                center=first is not None
                self.emit('warehouse_center_pad_target',pose=start,initial_mm=[x0,z0],
                          requested_forward_mm=PAD_FORWARD_REACH_MM,full_target_mm=full,
                          clipped_first_goal_mm=x0+remaining,reachable_budget_mm=reach,
                          first_command=first,corrected_depth_mm=sample['depth_mm'])
                if center:
                    remaining=reach
            if min(raw[1])>=LOWER_PAD_AIM_MM-.65 and remaining<.8:
                self.emit('warehouse_lower_pad_at_goal',pose=start,below_center_mm=raw[1],
                          target_below_center_mm=LOWER_PAD_AIM_MM,undershoot_tolerance_mm=.65,
                          remaining_forward_mm=remaining)
                return sample,pose
            if level_drop:
                remaining=0.
                choose,clear=lower_pad_path(self.model,start[1:3],sample,radial,vertical,self.bounds,
                                            grip_lateral_limit,0.,wide=wide,level_drop=True)
                self.emit('warehouse_preserve_reach_drop',pose=start,reach_mm=x0,requested_down_mm=PAD_EXTRA_DROP_MM,
                          floor_limit_mm=low,available_down_mm=round(max(0.,z0-low-.6),3),reach_tolerance_mm=.6)
            elif not center:
                choose,clear=lower_pad_path(self.model,start[1:3],sample,radial,vertical,self.bounds,
                                            grip_lateral_limit,remaining,wide=wide,recover=recover)
            def monitor(q):
                if max(abs(q[j]-start[j]) for j in (0,3,4))>2 or not clear(q[1:3]):
                    raise Stop('ARM_TRACKING','아래쪽 집기 보정 중 열린 집게가 확인된 경로를 벗어났습니다.',
                               details=dict(pose=q,start=start,radial=radial,vertical=vertical,fixed_limit_ticks=2))
            current=start
            attempted=False
            for leg in range(3 if center or level_drop else 4):
                lead=leg%2==0
                if level_drop:
                    goal=choose(current[1:3],3-leg)
                    if goal is None and attempted:
                        break
                elif center:
                    goal=first if leg==0 else choose(current[1:3],leg)
                else:
                    goal=choose(current[1:3],lead,split=leg==1 and not recover)
                if goal is None:
                    self.emit('warehouse_lower_pad_limited',pose=current,elbow_commanded=attempted,
                              remaining_forward_mm=max(0.,remaining+x0-tip(self.model,current[1:3])[0]),
                              raw_height_mm=raw[1],vertical=vertical,
                              reason='no_clear_forward_and_lower_path')
                    if recover and not attempted:
                        return sample,pose
                    break
                extend=not level_drop and lead and goal[1]!=current[2]
                command=(current[1],goal[1]) if extend else goal
                if leg==2 and not extend and not level_drop:
                    break
                partial=(not level_drop and leg==1 and (center or goal!=choose(current[1:3],False)))
                previous=current
                attempted=True
                phase='paired_drop' if level_drop else 'elbow' if extend else 'shoulder'
                self.emit('warehouse_lower_pad_step',pose=current,command=command,planned_finish=goal,
                          phase=phase,start_mm=[x0,z0],vertical=vertical,recovery=recover,
                          raw_height_mm=raw[1],target_below_center_mm=LOWER_PAD_AIM_MM,
                          remaining_forward_mm=remaining,planned_tip_mm=tip(self.model,goal))
                brake=not extend and (center or recover or (max(raw[0])<-2. and
                       ((wide and leg==0) or (leg==1 and current[1:3]==start[1:3]))))
                def brake_early(q):
                    if level_drop:
                        return q[1]>=command[0]-1 and q[2]>=command[1]-1
                    return q[1]>=command[0]-1
                try:
                    self.arm(command,radial,vertical,contact_precision=True,visual_replan=True,
                             monitor=monitor,pad_trim=clear,finish_at_feedback=brake_early if brake or level_drop else None)
                except Stop as error:
                    if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                        raise
                    self.freeze((2,3))
                    self.emit('warehouse_lower_pad_settled',phase=phase,
                              reason=error.code,command=command)
                current=self.guard(force=True)
                monitor(current)
                self.emit('warehouse_lower_pad_feedback',phase=phase,
                          command=command,actual=current[1:3],start=previous[1:3],
                          error_ticks=[a-b for a,b in zip(command,current[1:3])],early_brake=brake or level_drop)
                if level_drop:
                    if current[1]<=previous[1] or current[2]<=previous[2]:
                        break
                    continue
                if not extend and (not partial or current[1]-previous[1]<2):
                    break
            # Discard the buffered image from the last joint movement.
            gref=None
            if attempted:
                self.fresh()
            per_check.clear()
            observed=deque(maxlen=2)
            verified_frames=deque(maxlen=2)
            stats={}
            def verify(frame):
                q=self.q()
                if max(abs(v-w) for v,w in zip(q,current))>2:
                    reject_view('lower_pad_pose_changed',q,expected=current,limit_ticks=2)
                    return None
                fresh=inspect(frame)
                if fresh is None:
                    return None
                d,h=fresh.get('raw_contact_mm',(fresh['depth_mm'],fresh['height_mm']))
                shift=float(np.linalg.norm(np.subtract(fresh['floor_center_mm'],sample['floor_center_mm'])))
                yaw_change=abs(fresh['yaw_deg']-sample['yaw_deg'])
                if (not eligible(fresh,calibrated=center)
                        or abs(fresh['jaw_tick']-q[3])>1 or shift>2. or yaw_change>3.):
                    reject_view('lower_pad_contact_changed',q,raw_contact_mm=[d,h],shift_mm=shift,
                                max_shift_mm=2.,yaw_change_deg=yaw_change,max_yaw_change_deg=3.,
                                measured_tick=fresh['jaw_tick'],jaw_limit_ticks=1)
                    return None
                if min(h)<0.:
                    reject_view('pad_above_cube_center',q,below_center_mm=h,minimum_mm=0.)
                    return None
                observed.append([d,h])
                verified_frames.append((self.sequence,q,fresh))
                return dict(fresh,stability_coordinates=[*d,*h])
            axes=['left_depth_mm','right_depth_mm','left_below_center_mm','right_below_center_mm']
            try:
                photo,_,fresh=self.stable(verify,(1.45,)*4,timeout=2.,required_frames=2,
                                          diagnostics=stats,axes=axes)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                detail=report_window('lower_pad',0,stats,axes)
                raise Stop('JAW_3D_ALIGNMENT','보정 후 두 영상에서 같은 큐브의 양쪽 접촉점을 아래쪽에 확인하지 못했습니다.',
                           details=detail) from error
            actual=self.guard(force=True)
            monitor(actual)
            if wide:
                report=stalled_contact_report(verified_frames,actual,grip_lateral_limit,
                                              enabled=allow_reachable_grip,angled=angled)
                self.emit('warehouse_lower_wide_rechecked',pose=actual,**report)
                if not report['ready']:
                    raise Stop('JAW_3D_ALIGNMENT','넓게 벌린 집게를 낮춘 뒤 양쪽 접촉점을 확인하지 못했습니다.',
                               details=report)
                fresh['_lowered_stall_report']=report
            if max(abs(a-b) for a,b in zip(actual,current))>2 or abs(actual[3]-fresh['jaw_tick'])>1:
                raise Stop('ARM_TRACKING','아래쪽 집기 확인 후 관절 위치가 달라졌습니다.',
                           details=dict(pose=actual,reference=current,limit_ticks=2,jaw_limit_ticks=1))
            x1,z1=tip(self.model,actual[1:3])
            heights=fresh.pop('stability_coordinates')[2:]
            short=[round(LOWER_PAD_AIM_MM-h,3) for h in heights]
            detail=dict(pose=actual,start=start,initial_height_mm=raw[1],below_center_mm=heights,
                        below_target_error_mm=short,undershoot_tolerance_mm=.65,
                        both_pads_reached=all(min(h)>=LOWER_PAD_AIM_MM-.65 for _,h in observed),
                        floor_room_at_start_mm=round(z0-vertical[0],3),
                        floor_room_remaining_mm=round(z1-vertical[0],3),
                        arm_ticks_unchanged=actual[1:3]==start[1:3],
                        forward_gain_mm=round(x1-x0,3),lowering_mm=round(z0-z1,3),
                        contact_frames_mm=list(observed),remaining_forward_mm=round(max(0.,remaining+x0-x1),3),
                        target_below_center_mm=LOWER_PAD_AIM_MM,minimum_below_center_mm=0.,
                        recovery=recover,image=self.capture('warehouse-lower-pads-reach' if recover else 'warehouse-lower-pads',photo))
            self.emit('warehouse_lower_pad_measured',**detail)
            if level_drop:
                self.emit('warehouse_preserve_reach_result',pose=actual,requested_down_mm=PAD_EXTRA_DROP_MM,
                          actual_down_mm=round(z0-z1,3),reach_change_mm=round(x1-x0,3),
                          remaining_down_mm=round(max(0.,PAD_EXTRA_DROP_MM-z0+z1),3))
                return fresh,actual
            if center:
                self.emit('warehouse_center_pad_result',start=start,pose=actual,
                          requested_forward_mm=remaining,net_forward_mm=round(x1-x0,3),
                          net_down_mm=round(z0-z1,3),remaining_mm=round(max(0.,remaining+x0-x1),3),
                          corrected_before_mm=sample['depth_mm'],corrected_after_mm=fresh['depth_mm'])
                return fresh,actual
            # A failed elbow drive may leave the pads short even when the
            # ordinary downward planner could not issue any command. Replan
            # once from two fresh observations, never add the offset twice.
            short_reach=remaining+x0-x1
            retreat=attempted and x1<x0-.3 and z1<z0 and short_reach>=.8
            missed_reach=(short_reach>GRIP_TRIM_AIM_MM
                          and min(fresh['depth_mm'])>GRIP_TRIM_AIM_MM)
            if (not recover and not wide and (retreat or missed_reach)
                    and 'warehouse_checked_reach_mm' in plan and max(heights)<LOWER_PAD_AIM_MM-.65):
                self.emit('warehouse_lower_pad_reach_recheck',pose=actual,
                          reason='shoulder_retreat' if retreat else 'short_reach',
                          short_mm=round(short_reach,3),checked_reach_mm=plan['warehouse_checked_reach_mm'],
                          corrected_depth_mm=fresh['depth_mm'],first_trim_commanded=attempted)
                final,settled=lower_before_close(fresh,actual,recover=True)
                xf,zf=tip(self.model,settled[1:3])
                final_h=final.get('raw_contact_mm',(final['depth_mm'],final['height_mm']))[1]
                self.emit('warehouse_lower_pad_reach_result',start=start,before_reach=actual,pose=settled,
                          elbow_gain_ticks=settled[2]-actual[2],depth_before_mm=fresh['depth_mm'],
                          depth_after_mm=final['depth_mm'],
                          recovered_mm=round(xf-x1,3),net_forward_mm=round(xf-x0,3),net_down_mm=round(z0-zf,3),
                          remaining_forward_mm=round(max(0.,remaining+x0-xf),3),below_center_mm=final_h,
                          target_below_center_mm=LOWER_PAD_AIM_MM,
                          improved_both=bool(xf>x0 and zf<z0))
                return final,settled
            return fresh,actual

        def verify_retry_pose(expected,actual):
            for name,before,now in zip(('회전축','어깨','팔꿈치','집게 폭','카메라'),expected,actual):
                delta=abs(now-before)
                if delta>WAREHOUSE_RETRY_POSE_TOLERANCE:
                    raise Stop('JAW_3D_ALIGNMENT',
                               f'하강 재시도 전 {name} 변화 {before}→{now} ({delta}눈금)가 상한 {WAREHOUSE_RETRY_POSE_TOLERANCE}눈금을 초과했습니다.',
                               details=dict(stop_condition='warehouse_retry_pose_drift',axis=name,
                                            expected_pose=expected,pose=actual,retry=descent_retries,
                                            delta_ticks=delta,limit_ticks=WAREHOUSE_RETRY_POSE_TOLERANCE))

        def narrow_for_probe(frame,o):
            nonlocal descent_retry,gref
            q=self.guard(force=True)
            if descent_retry is not None:
                verify_retry_pose(descent_retry[0],q)
            # First come down with the wider fingers. Before the
            # low-force contact probe, measure again at the original
            # opening, where the paired depth calibration is known.
            predicted=o['open_clearance_mm']-max(0.,(q[3]-473)*vis.WAREHOUSE_JAW_MM_PER_TICK*.5)
            if predicted<OPEN_SIDE_CLEARANCE_MM:
                if (use_floor and 1.5<abs(o['lateral_mm'])<=3.2 and
                        abs(o['yaw_deg'])<=8.5 and o['open_clearance_mm']>=1.65):
                    self.open_jaw()
                    raise JawLateralTrim(o['lateral_mm'])
                raise Stop('JAW_APERTURE','넓게 편 집게를 좁히기 전에 양쪽 모서리 여유를 확인하지 못했습니다.')
            normal=self.jaw(473,lambda v,l:468<=v<=478,timeout=5.,step_limit=8)
            actual=self.guard(force=True)
            if normal is None or max(abs(actual[j]-q[j]) for j in (0,1,2,4))>2:
                raise Stop('JAW_APERTURE','널찍한 접근 폭에서 접촉 확인 폭으로 바뀐 상태를 확인하지 못했습니다.')
            if descent_retry is not None:
                # Account only for this confirmed width command. Preserve the
                # stalled arm, pan and tilt references and the original path.
                before,old_r,old_z=descent_retry
                if not (468<=actual[3]<=478 and actual[3]<q[3]):
                    raise Stop('JAW_APERTURE','하강 재시도 중 명령한 집게 폭을 확인하지 못했습니다.',
                               details=dict(before_tick=q[3],actual_tick=actual[3],goal_tick=473,limits_ticks=(468,478)))
                expected=(*before[:3],actual[3],before[4])
                verify_retry_pose(expected,actual)
                descent_retry=(expected,old_r,old_z)
                self.emit('warehouse_retry_jaw_reference_updated',attempt=descent_retries,
                          previous_pose=before,expected_pose=expected,pose=actual,goal_tick=473,
                          commanded_change_ticks=actual[3]-q[3],limit_ticks=WAREHOUSE_RETRY_POSE_TOLERANCE)
            if use_floor:
                gref=narrowed_jaw_reference(frame,o,q,actual)
            self.emit('warehouse_pick_probe_aperture',wide_tick=q[3],actual_tick=actual[3],
                      goal_tick=473,delta_ticks=actual[3]-q[3],
                      live_linkage_ready=isinstance(gref,NarrowedJawReference))

        known_tick=plan.get('warehouse_measured_open_tick')
        keep_open=(known_tick is not None and abs(original[3]-known_tick)<=3 and
                   465<=original[3]<=vis.WAREHOUSE_MAX_OPEN_TICK)
        wide=(keep_open or bool(plan.get('warehouse_wide_approach'))) and 481<original[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
        if not wide and not keep_open:
            self.open_jaw()
        widened_for_reach=False
        reopened_for_view=False
        retreated_for_view=False
        reach_retry=None
        level_target=None
        level_takeup=False
        level_reframe_used=False
        limited_approach=None
        center_raise_used=False
        midface_settle_used=False
        in_place_midface_probe=False
        elbow_probe=False
        relative_rechecked=False
        plan.pop('warehouse_elbow_probe',None)
        best_effort=False
        allow_reachable_grip=adaptive and use_floor and self.p.get('warehouse_try_reachable_grip',False)
        paired_warehouse_grip=(allow_reachable_grip and plan.get('source')=='warehouse'
                               and not plan.get('far') and self.held is None)
        near_pair_allowed=near and paired_warehouse_grip
        no_reach_gain=0
        path_rechecks=0
        retreat_reframe=False
        retreat_attempted=False
        descent_retries=0
        descent_retry=None
        stalled_view=None
        stall_replans=0
        failed_trim_goals=set()
        pan_retries=0
        calibrated_pick=(adaptive and use_floor and not angled and self.held is None and
                         plan.get('source')=='warehouse' and self.region=='warehouse' and
                         self.at_warehouse_pick_pan(original[0]) and self.p.get('warehouse_grip_offset_mm'))
        # A valid pair in one fresh warehouse frame is enough at each
        # aperture. The later geometry comparison and contact check stay.
        jaw_frames=1 if adaptive and use_floor and self.held is None else 3
        step=-1
        correction_limit=8 if adaptive else 5
        can_check_in_place=bool(allow_reachable_grip and calibrated_pick)
        in_place_reason=None
        last_trim_pose=None
        # The budget limits arm motion, not the final observation. Once a
        # trim is exhausted, the next pass can only verify contact or reject.
        while step+1<correction_limit+int(can_check_in_place):
            step+=1
            if can_check_in_place:
                if step>=correction_limit:
                    in_place_reason=in_place_reason or 'correction_budget'
                if last_trim_pose is not None:
                    settled=self.guard(force=True)
                    if all(abs(v-w)<=1 for v,w in zip(last_trim_pose,settled)):
                        in_place_reason=in_place_reason or 'unchanged_after_trim'
                    last_trim_pose=None
                if in_place_reason:
                    if stalled_view is None:
                        stalled_view=(self.guard(force=True),radial,(low,high))
                    self.emit('warehouse_grip_in_place_recheck',reason=in_place_reason,step=step,
                              pose=stalled_view[0],required_frames=2)
            refresh_pose=None
            if (adaptive and use_floor and self.held is None and
                    hasattr(reference,'floor_reacquire')):
                q=self.guard(force=True)
                if FLOOR_REACQUIRE_MIN_JAW_TICK<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK:
                    refresh_pose=q
            per_check.clear()
            stats={}
            axes=['mean_depth_mm','mean_height_mm']
            view_count=2 if failed_trim_goals or stalled_view else jaw_frames
            stall_frames=deque(maxlen=2)
            def read_open(frame):
                sample=inspect(frame,refresh_pose=refresh_pose)
                if stalled_view:
                    if sample is None:
                        stall_frames.clear()
                    else:
                        stall_frames.append((getattr(self,'sequence',None),self.q(),sample))
                return sample
            try:
                if refresh_pose is None:
                    f,a,o=self.stable(read_open,(1.85,1.85),timeout=5.,diagnostics=stats,required_frames=view_count)
                else:
                    axes+=['floor_x_mm','floor_y_mm','floor_yaw_deg','reacquired']
                    f,a,o=self.stable(read_open,
                                      (1.85,1.85,.85,.85,1.25,0.),timeout=5.,diagnostics=stats,
                                      required_frames=view_count)
            except Stop as e:
                if e.code!='VISION_UNSTABLE':raise
                detail=report_window('open',step,stats,axes)
                q=self.guard(force=True)
                if (not in_place_reason and adaptive and use_floor and not reopened_for_view and self.held is None and
                        visibility['jaw_unknown']>=3 and visibility['cube_changed']==0 and
                        visibility['camera_changed']==0 and 465<=q[3]<=475 and
                        abs(q[0]-original[0])<=2 and abs(q[4]-reference.tilt)<=1):
                    # Stationary arm, same camera and cube. A small opening
                    # brings two otherwise ambiguous fasteners into view.
                    reopened_for_view=True
                    opened=self.jaw(481,lambda tick,load:477<=tick<=481)
                    if opened is None:
                        self.freeze((4,))
                    else:
                        actual=self.guard(force=True)
                        if max(abs(actual[j]-q[j]) for j in (0,1,2,4))<=2:
                            self.emit('warehouse_jaw_view_reopened',from_tick=q[3],actual_tick=actual[3])
                            gref=None
                            continue
                if (not in_place_reason and adaptive and use_floor and near and not retreated_for_view and step+1<8
                        and visibility['jaw_unknown']>=3 and visibility['cube_changed']==0
                        and visibility['camera_changed']==0):
                    retreated_for_view=True
                    if self.recover_obscured_open_jaw(reference,original,radial,low):
                        gref=None
                        continue
                f,_=self.fresh()
                self.emit('warehouse_midface_unresolved',pose=self.q(),
                          image=self.capture('unresolved-open-jaws',f),vision=detail,**visibility)
                raise Stop('JAW_3D_UNCERTAIN',open_vision_message(detail),details=detail) from e
            renewed=o.pop('floor_refresh',None)
            o.pop('stability_coordinates',None)
            if renewed is not None:
                self.emit('warehouse_floor_reacquired',previous_yaw_deg=round(math.degrees(reference.floor_edge[1]),2),
                          yaw_deg=round(math.degrees(renewed[1][1]),2),
                          remaining_reach_mm=round(o['cx'],2))
                reference=reference.with_floor_match(*renewed)
                # A live remeasurement of both jaws and the same floor
                # cube justifies the bounded near probe at this angle too.
                if (paired_warehouse_grip and 625<=reference.tilt<=630
                        and near_side_probe_window(o,planned_probe,lateral_mm=NEAR_PAIRED_LATERAL_MM) is not None):
                    near_pair_allowed=True
            ruler_report=o.pop('_ruler_height_report',None)
            photo_name='warehouse-midface-'+str(step)
            if failed_trim_goals:
                photo_name+='-retry-'+str(len(failed_trim_goals))
            self.emit('warehouse_metric_midface',step=step,observation=o,
                      image=self.capture(photo_name,f))
            if ruler_report is not None:
                self.emit('warehouse_right_jaw_ruler_height',step=step,**ruler_report)
            if stalled_view:
                # Qualify the actual resting pose before planning any more travel.
                # finish_pick owns the single close and the width/load confirmation.
                stopped,old_r,old_z=stalled_view
                live=self.guard(force=True)
                report=stalled_contact_report(stall_frames,live,grip_lateral_limit,
                                               enabled=allow_reachable_grip,angled=angled)
                self.emit('warehouse_stall_face_checks',pose=live,retries=stall_replans,**report)
                verify_retry_pose(stopped,live)
                xx,zz=tip(self.model,live[1:3])
                load=self.bus.read2(4,60)&1023
                detail=dict(pose=live,stopped_pose=stopped,tip_mm=(xx,zz),radial=old_r,vertical=old_z,
                            recheck_reason=in_place_reason or 'arm_stalled',
                            jaw_load=load,
                            retries=stall_replans,depth_mm=o['depth_mm'],height_mm=o['height_mm'],
                            face_error_mm=np.hypot(o['depth_mm'],o['height_mm']).tolist(),face_limit_mm=STALL_FACE_LIMIT_MM,
                            lateral_mm=o['lateral_mm'],lateral_limit_mm=grip_lateral_limit,
                            clearance_mm=o['open_clearance_mm'],minimum_mm=OPEN_SIDE_CLEARANCE_MM,
                            floor_shift_limit_mm=2.,**report)
                if (self.held is not None or not 465<=live[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                        or not old_r[0]<=xx<=old_r[1] or not old_z[0]<=zz<=old_z[1]):
                    raise Stop('JAW_3D_ALIGNMENT','하강 정체 후 집게 상태나 팔 경로가 허용 범위를 벗어났습니다.',
                               details=detail)
                if report['ready']:
                    o,live=lower_before_close(o,live,stalled=True)
                    xx,zz=tip(self.model,live[1:3])
                    detail.update(o.pop('_lowered_stall_report',{}))
                    detail.update(pose=live,tip_mm=(xx,zz),depth_mm=o['depth_mm'],height_mm=o['height_mm'],
                                  face_error_mm=contact_quality(o)['face_error_mm'],
                                  lateral_mm=o['lateral_mm'],clearance_mm=o['open_clearance_mm'],
                                  jaw_load=self.bus.read2(4,60)&1023)
                    plan['warehouse_balance_proof']=True
                    plan['warehouse_reach_limited_grip']=True
                    plan['contact_quality']=contact_quality(o)
                    if any(s.get('jaw_linkage',{}).get('predicted_sides') for _,_,s in stall_frames):
                        plan['warehouse_jaw_linkage_used']=True
                    if o.get('ruler_height_control'):
                        plan['warehouse_ruler_height_used']=True
                    self.emit('warehouse_stall_close_ready',frames=2,**detail)
                    return xx,zz
                self.emit('warehouse_stall_faces_unconfirmed',**detail)
                if in_place_reason:
                    failed=[v['failed'] for v in report['frame_checks']]
                    raise Stop('JAW_3D_ALIGNMENT','현재 위치에서 양쪽 접촉을 확인하지 못했습니다. '
                               '영상별 미충족 조건 {} / 두 영상 비교 {}'.format(failed,report['pair_checks']['failed']),
                               details=detail)
                if stall_replans>=WAREHOUSE_MIDFACE_DESCENT_RETRIES:
                    raise Stop('ARM_STALLED','하강 경로를 한 번 바꾼 뒤에도 양쪽 면을 잡을 위치가 확인되지 않았습니다.',
                               details=detail)
                stall_replans+=1
                stalled_view=None
            if adaptive:
                probe_ref=remember_open_tips(a,o,self.q()[3])
            # A fresh pose and raw contacts belong to this observation only.
            # A retry changes the path, never the reference for depth/height.
            pan_solution=None
            if calibrated_pick and o.get('floor_relative') and not o.get('ruler_height_control'):
                pose=self.guard(force=True)
                if not self.at_warehouse_pick_pan(pose[0]) or abs(pose[4]-reference.tilt)>2:
                    raise Stop('JAW_3D_ALIGNMENT','집기 좌표를 다시 계산하기 전에 회전축이나 카메라가 바뀌었습니다.',
                               details=dict(pose=pose,pan_target=self.p['warehouse_pick_pan'],tilt=reference.tilt))
                pan_solution=pick_pan_solution(self.p,pose,tip(self.model,pose[1:3]),o)
                self.emit('warehouse_pick_pan_measurement',pose=pose,step=step,attempt=pan_retries,
                          pan_tick=self.p['warehouse_pick_pan'],wide=wide,yaw_deg=o['yaw_deg'],
                          target_mm=pan_solution['target_mm'],remaining_mm=pan_solution['remaining_mm'],
                          center_mm=pan_solution['center_mm'],floor_center_arm_mm=pan_solution['floor_center_arm_mm'])
                # With no measured floor centre and both tips already low,
                # keep the independently validated elbow-only recovery.
                if (o.get('floor_center_mm') is None and min(o['height_mm'])>=0.
                        and max(o['height_mm'])>GRIP_REFERENCE_HEIGHT_MM):
                    pan_solution=None
            # Before a coupled trim, try the observed elbow-only approach.
            # A near camera angle can make a coupled height correction pull
            # the tips back out even though the jaws already flank the cube.
            if (not failed_trim_goals and adaptive and use_floor and not angled and not wide and planned_probe==460
                    and plan.get('source')=='warehouse' and self.held is None and not plan.get('far')
                    and self.at_warehouse_pick_pan(original[0]) and open_elbow_candidate(o)
                    and (near or not centered(o,isolated))):
                origin=self.guard(force=True)
                for retry in (False,True):
                    if retry and (self.q()[2]>=origin[2]+5 or np.mean(o['depth_mm'])<=1.):
                        break
                    if not self.extend_open_elbow(origin,o,radial,(low,high),retry):
                        break
                    elbow_probe=True
                    gref=None
                    per_check.clear()
                    stats={}
                    try:
                        f,a,o=self.stable(inspect,(1.45,1.45),timeout=3.,required_frames=2,diagnostics=stats)
                    except Stop as error:
                        if error.code!='VISION_UNSTABLE':
                            raise
                        detail=report_window('elbow',int(retry)+1,stats,['depth_mm','height_mm'])
                        raise Stop('JAW_3D_UNCERTAIN','팔꿈치를 편 뒤 같은 큐브 양옆을 다시 확인하지 못했습니다.',
                                   details=detail) from error
                if elbow_probe:
                    open_pose=self.guard(force=True)
                    if (not offset_probe_ready(o,lateral_limit_mm=grip_lateral_limit) or o['open_clearance_mm']<=2.45
                            or abs(o['lateral_mm'])>=1.9 or max(np.hypot(o['depth_mm'],o['height_mm']))>=6.7
                            or abs(open_pose[3]-o['jaw_tick'])>1):
                        raise Stop('JAW_3D_ALIGNMENT','팔꿈치 보정 뒤 양쪽 집게의 접촉 위치나 열린 폭을 확인하지 못했습니다.',
                                   details=dict(pose=open_pose,depth_mm=o['depth_mm'],height_mm=o['height_mm'],
                                                lateral_mm=o['lateral_mm'],clearance_mm=o['open_clearance_mm'],
                                                height_limit_mm=GRIP_POSITION_LIMIT_MM,side_limit_mm=6.7,lateral_limit_mm=1.9,
                                                clearance_min_mm=2.45))
                    open_sample=o
                    probe_pose=open_pose
                    probe_ref=remember_open_tips(a,o,o['jaw_tick'])
                    self.emit('warehouse_open_elbow_ready',pose=open_pose,observation=o,
                              image=self.capture('elbow-ready',f))
                    break
            # At the perpendicular pick pan, solve for the contact point
            # before any nominal-centre retreat. Keep the measured elbow-only
            # route for low tips and the ruler/angled calibrations separate.
            wide_near_ready=False
            bias=self.p.get('warehouse_grip_offset_mm')
            if (pan_solution is not None and len(o.get('tip_px',()))==2 and 'jaw_ends_mm' in o
                    and abs(o['yaw_deg'])<=vis.WAREHOUSE_CUBE_YAW_MAX_DEG and abs(o['tilt_deg'])<=7.5
                    and abs(o['lateral_mm'])<=grip_lateral_limit and o['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM
                    and np.all(np.hypot(o['depth_mm'],o['height_mm'])<=10.)
                    and np.ptp(o['height_mm'])<=2.8):
                solution=pan_solution
                if wide:
                    # A width change affects the tip measurement. Reacquire
                    # before advancing, checking both side planes first.
                    wide_near_ready=(o['open_clearance_mm']-(o['jaw_tick']-473)*vis.WAREHOUSE_JAW_MM_PER_TICK*.5>=OPEN_SIDE_CLEARANCE_MM
                                     and max(map(abs,o['height_mm']))<=3.5)
                elif 466<=o['jaw_tick']<=481:
                    solution['failed_goals']=sorted(failed_trim_goals)
                    self.emit('warehouse_pick_pan_contact_target',pose=pose,step=step,attempt=pan_retries,
                              bias_mm=bias,solution=dict(solution),remaining_mm=[round(v,2) for v in solution['remaining_mm']],
                              raw_depth_mm=o['depth_mm'],raw_height_mm=o['height_mm'])
                    try:
                        adjusted=offset_and_recheck(o,cube_relative=True,solution=solution)
                    except Stop as error:
                        if error.code not in ('ARM_STALLED','ARM_DEADLINE') or 'failed_goal' not in solution:
                            raise
                        actual=self.guard(force=True)
                        rx,rz=tip(self.model,actual[1:3])
                        if (max(abs(actual[j]-pose[j]) for j in (0,3,4))>2 or
                                not self.at_warehouse_pick_pan(actual[0]) or not 466<=actual[3]<=481 or
                                not radial[0]<=rx<=radial[1] or not low<=rz<=high):
                            raise
                        failed_trim_goals.add(tuple(solution['failed_goal']))
                        stalled_view=(actual,radial,(low,high))
                        pan_retries+=1
                        self.emit('warehouse_pick_pan_stall_recheck',attempt=pan_retries,pose=actual,
                                  failed_goal=solution['failed_goal'],reason=error.code,required_frames=2)
                        gref=None
                        step-=1
                        continue
                    if adjusted is not None:
                        a,open_sample=adjusted
                        open_pose=self.guard(force=True)
                        probe_ref=remember_open_tips(a,open_sample,open_sample['jaw_tick'])
                        relative_rechecked=True
                        break
                    if can_check_in_place:
                        # No feasible offset. Reuse the two-view stalled
                        # contact check before any further arm command.
                        in_place_reason='offset_unavailable'
                        stalled_view=(pose,radial,(low,high))
                        continue
            if angled:
                # Keep the fingers wide while verifying both contacts. The
                # usual 473/460 tick probe can already strike a rotated corner.
                q=self.guard(force=True)
                x,z=tip(self.model,q[1:3])
                minimum=side_limits['clearance_mm']
                room=angled_contact_room(reference,o,minimum)
                load=self.bus.read2(4,60)&1023
                detail=dict(pose=q,room=room,depth_mm=o['depth_mm'],height_mm=o['height_mm'],
                            load=load,contact_limit_mm=10.,height_limit_mm=GRIP_POSITION_LIMIT_MM,
                            mean_depth_limit_mm=GRIP_POSITION_LIMIT_MM,height_spread_limit_mm=2.8,reference_tick=o['jaw_tick'])
                self.emit('warehouse_angled_contact_measured',**detail)
                if (not self.at_warehouse_pick_pan(q[0]) or abs(q[3]-o['jaw_tick'])>1 or room is None or not radial[0]<=x<=radial[1]
                        or not low<=z<=high):
                    raise Stop('JAW_3D_ALIGNMENT','회전한 큐브의 접촉점 또는 집게 자세를 확인하지 못했습니다.',
                               details=detail)
                if angled_contact_ready(o):
                    def confirm(pic):
                        sample=inspect(pic)
                        if sample is None or not angled_contact_ready(sample):
                            return None
                        current=angled_contact_room(reference,sample,minimum)
                        if current is None:
                            return None
                        if (abs(current['offset_mm']-room['offset_mm'])>1. or
                                max(abs(np.subtract(sample['depth_mm'],o['depth_mm'])))>1.5 or
                                max(abs(np.subtract(sample['height_mm'],o['height_mm'])))>1.5):
                            return None
                        return sample
                    _,_,final=self.stable(confirm,(1.,1.),timeout=2.5,required_frames=1)
                    actual=self.guard(force=True)
                    if (not self.at_warehouse_pick_pan(actual[0]) or abs(actual[4]-reference.tilt)>2
                            or max(abs(a-b) for a,b in zip(q,actual))>1):
                        raise Stop('JAW_3D_ALIGNMENT','집게를 닫기 직전 자세가 바뀌었습니다.',
                                   details=dict(before=q,actual=actual,limit_ticks=1))
                    plan['warehouse_balance_proof']=True
                    adjusted=offset_and_recheck(final)
                    if adjusted is not None:
                        _,final=adjusted
                        actual=self.guard(force=True)
                        room=angled_contact_room(reference,final,minimum)
                        if room is None or not angled_contact_ready(final):
                            raise Stop('JAW_3D_ALIGNMENT','보정 후 회전한 큐브의 접촉점을 확인하지 못했습니다.',
                                       details=dict(pose=actual,room=room,offset_mm=applied_offset))
                    plan['contact_quality']=contact_quality(final)
                    self.emit('warehouse_angled_close_ready',pose=actual,room=angled_contact_room(reference,final,minimum),
                              depth_mm=final['depth_mm'],height_mm=final['height_mm'])
                    return tip(self.model,actual[1:3])
            if limited_approach is not None:
                q=self.guard(force=True)
                x,z=tip(self.model,q[1:3])
                if (self.held is not None or not 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK or
                        not radial[0]<=x<=radial[1] or not low+.6<=z<=high):
                    raise limited_approach
                if reachable_side_grip(o) or extended_grip_probe_candidate(o):
                    best_effort=True
                else:
                    goal=(open_shoulder_center_goal(self.model,q[1:3],o)
                          if not center_raise_used and level_takeup and step+1<8
                          and max(abs(q[j]-original[j]) for j in (0,4))<=2 else None)
                    if goal is None:
                        raise limited_approach
                    xx,zz=tip(self.model,goal)
                    if not (xx+.85<=radial[1] and zz+.85<=high and self.bounds[2][0]<=goal[0]<=self.bounds[2][1]):
                        raise limited_approach
                    center_raise_used=True
                    self.emit('warehouse_open_center_height_recovery',pose=q,target=goal,
                              depth_mm=round(xx-x,2),rise_mm=round(zz-z,2))
                    self.arm(goal,(max(radial[0],x-1.),xx+.85),(max(low,z-1.),zz+.85),
                             contact_precision=True,warehouse_midface_trim=True)
                    limited_approach=None
                    level_target=None
                    level_takeup=False
                    gref=None
                    continue
            if (allow_reachable_grip and plan.get('far') and reachable_side_grip(o) and
                    max(map(abs,o['depth_mm']))<=5. and max(map(abs,o['height_mm']))<=2.1 and
                    abs(o['lateral_mm'])<=1.15):
                # An open grip can already reach both faces even when the
                # exact depth target is a few mm farther. Probe here before
                # asking a stretched elbow for that last bit of travel.
                q=self.guard(force=True)
                if (self.held is None and 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                        abs(q[0]-original[0])<=2 and abs(q[4]-reference.tilt)<=2):
                    x,z=tip(self.model,q[1:3])
                    best_effort=radial[0]<=x<=radial[1] and low+.6<=z<=high
            ruler_ready=ruler_grip_probe_ready(o)
            if pan_solution is None and near_pair_allowed and abs(o['lateral_mm'])>1.9:
                q=self.guard(force=True)
                xx,zz=tip(self.model,q[1:3])
                if (466<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and abs(q[3]-o.get('jaw_tick',0))<=1
                        and radial[0]<=xx<=radial[1] and low+.6<=zz<=high):
                    candidate=o
                    if wide:
                        lost_clearance=max(0.,(q[3]-473)*vis.WAREHOUSE_JAW_MM_PER_TICK*.5)
                        candidate=dict(o,jaw_tick=473,open_clearance_mm=o['open_clearance_mm']-lost_clearance)
                    window=near_side_probe_window(candidate,planned_probe,lateral_mm=NEAR_PAIRED_LATERAL_MM)
                    wide_near_ready=wide and window is not None
                    if window is not None:
                        self.emit('warehouse_near_in_place_probe_preferred',pose=q,
                                  lateral_mm=round(o['lateral_mm'],2),clearance_mm=round(o['open_clearance_mm'],2),
                                  minimum_probe_tick=window,wide=wide)
                    elif (near and not plan.get('warehouse_near_base_realign_done')
                            and not plan.get('target',{}).get('box',{}).get('rim_supported')
                            and open_lateral_realign_candidate(o,lateral_limit_mm=alignment_limit)):
                        self.emit('warehouse_near_base_realign_requested',pose=q,lateral_mm=round(o['lateral_mm'],2),
                                  depth_mm=o['depth_mm'],clearance_mm=round(o['open_clearance_mm'],2),
                                  in_place_probe_possible=window is not None)
                        raise JawLateralTrim(o['lateral_mm'],near_base_realign=True)
            if not angled and (wide_near_ready or pan_solution is None and abs(o['lateral_mm'])<=grip_lateral_limit and
                    (best_effort or ruler_ready or centered(o,isolated) or retreat_attempted and central_after_retreat(o))):
                if wide:
                    narrow_for_probe(a,o)
                    wide=False
                    continue
                biases=(self.p.get('warehouse_midface_forward_bias_mm',0.),
                        self.p.get('warehouse_midface_lower_bias_mm',0.))
                if (allow_reachable_grip and self.held is None and not ruler_ready and
                        in_place_midface_probe_ready(o,planned_probe)):
                    q=self.guard(force=True)
                    x,z=tip(self.model,q[1:3])
                    in_place_midface_probe=(abs(q[3]-o['jaw_tick'])<=1 and abs(q[0]-original[0])<=2 and abs(q[4]-reference.tilt)<=2
                                            and radial[0]<=x<=radial[1] and low+.6<=z<=high)
                    if in_place_midface_probe:
                        self.emit('warehouse_open_midface_settle_skipped',pose=q,reason='in_place_probe_ready',
                                  probe_tick=planned_probe,depth_mm=o['depth_mm'],height_mm=o['height_mm'],
                                  lateral_mm=round(o['lateral_mm'],2),clearance_mm=round(o['open_clearance_mm'],2))
                if (adaptive and use_floor and any(biases) and not (in_place_midface_probe or best_effort or ruler_ready
                        or retreat_attempted or midface_settle_used)
                        and step+1<8 and self.held is None):
                    delta=floor_midface_settle_step(o,*biases)
                    matched=reference.floor_match(a) if delta is not None else None
                    if matched is not None and matched[0] is not None and matched[1] is not None:
                        q=self.guard(force=True)
                        x,z=tip(self.model,q[1:3])
                        dx,dz=delta
                        nx,nz=x+dx,z+dz
                        if (self.near_floor_edge(a,matched[0],q[4]) is not None and
                                465<=q[3]<=481 and abs(q[0]-original[0])<=2 and abs(q[4]-reference.tilt)<=2 and
                                radial[0]<=nx<=radial[1]-.7 and low+.8<=nz<=high):
                            midface_settle_used=True
                            goal=solve(self.model,nx,nz,q[1:3])
                            self.emit('warehouse_open_midface_settle',pose=q,target=goal,
                                      forward_mm=round(dx,2),down_mm=round(-dz,2))
                            local_r=(max(radial[0],x-2.5),min(radial[1],nx+1.2))
                            local_z=(max(low,nz-1.),min(high,z+1.6))
                            try:
                                self.arm(goal,local_r,local_z,contact_precision=True,
                                         warehouse_midface_trim=True)
                            except Stop as error:
                                local_miss=(error.code=='ARM_TRACKING' and
                                            getattr(error,'details',{}).get('stop_condition')=='arm_workspace')
                                if error.code!='ARM_STALLED' and not local_miss:
                                    raise
                                actual=self.guard(force=True)
                                xx,zz=tip(self.model,actual[1:3])
                                # The trim is optional. A small recoil below its
                                # tighter window may be re-observed at rest, but
                                # not if the physical workspace or jaw pose changed.
                                recoil=.75 if local_miss else 0.
                                if (not (max(radial[0],local_r[0]-recoil)<=xx<=local_r[1] and
                                         max(low+(.6 if local_miss else 0.),local_z[0]-recoil)<=zz<=local_z[1]) or
                                        max(abs(actual[j]-q[j]) for j in (0,3,4))>2):
                                    raise
                                self.emit('warehouse_open_midface_settle_remeasure',pose=actual,
                                          forward_mm=round(xx-x,2),down_mm=round(z-zz,2),reason=error.code,
                                          local_radial_mm=local_r,local_height_mm=local_z,
                                          radial_mm=round(xx,2),height_mm=round(zz,2))
                            # No grip on planned values. Check the same cube
                            # and both open jaws again at the measured pose.
                            gref=None
                            continue
                open_sample=o if use_floor and 'jaw_ends_mm' in o else None
                open_pose=self.q()
                if ruler_ready:
                    self.emit('warehouse_ruler_height_probe_ready',pose=open_pose,
                              depth_mm=o['depth_mm'],height=o['ruler_height_control'])
                break
            q=self.guard(force=True) if failed_trim_goals else self.q()
            x,z=tip(self.model,q[1:3])
            stationary_trim=(adaptive and use_floor and not wide and self.held is None and bool(side_limits)
                             and stationary_lateral_trim_allowed(o,clearance_mm=side_limits['clearance_mm'],
                                                                 lateral_mm=trim_lateral_limit))
            if (pan_solution is None and allow_reachable_grip and (near_pair_allowed or near or stationary_trim) and not wide and self.held is None
                    and 466<=q[3]<=478 and abs(q[3]-o.get('jaw_tick',0))<=1 and radial[0]<=x<=radial[1] and low+.6<=z<=high):
                lateral_limit=NEAR_PAIRED_LATERAL_MM if near_pair_allowed else grip_lateral_limit
                window=near_side_probe_window(o,planned_probe,lateral_mm=lateral_limit)
                if window is not None:
                    near_probe_min=window
                    open_sample,open_pose=o,q
                    self.emit('warehouse_near_center_probe_allowed',pose=q,lateral_mm=round(o['lateral_mm'],2),
                              lateral_limit_mm=lateral_limit,clearance_mm=round(o['open_clearance_mm'],2),
                              minimum_probe_tick=window)
                    break
            if pan_solution is not None:
                # Staged approach, e.g. the open tips are still outside the
                # contact window. Steer toward the same absolute pad target.
                # Keep unmodified raw contacts for every clearance test.
                tx,tz=pan_solution['target_mm']
                pan_remaining=(tx-x,z-tz)
                level_target=None
                if abs(o['lateral_mm'])>grip_lateral_limit and not wide:
                    raise JawLateralTrim(o['lateral_mm'])
            else:
                pan_remaining=None
            if level_target is not None and (level_target[0]-x<.65 or o['cx']<.65):
                level_target=None
            if use_floor and adaptive and self.held is None:
                reserve=warehouse_reach_reserve(plan['x'],x,z,o,far=bool(plan.get('far')))
                if reserve is not None and reserve>radial[1]+.4:
                    self.emit('warehouse_measured_reach_reserve',previous_limit_mm=round(radial[1],2),
                              next_limit_mm=round(reserve,2),remaining_mm=round(o['cx'],2))
                    radial=radial[0],reserve
            planned_extension=(floor_reach_extension(o,radial[1]-x-1.) if pan_solution is None and use_floor and self.held is None
                               and 143.<=x<=175. and 34.<=z<=44. else None)
            if planned_extension is not None and o['open_clearance_mm']<.55 and not widened_for_reach and not wide:
                widened_for_reach=True
                if self.jaw(481,lambda t,l:477<=t<=481) is None:
                    raise Stop('JAW_REACH_CLEARANCE','팔꿈치를 더 펴기 전에 집게가 충분히 열리지 않았습니다.')
                self.emit('warehouse_reach_jaw_widened',actual_tick=self.q()[3])
                gref=None
                continue
            use_extension=planned_extension is not None and o['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM
            if (adaptive and use_floor and not stationary_trim and not use_extension and self.held is None and not wide and
                    not plan.get('far') and 'near_tilt' not in plan.get('target',{}).get('box',{}) and
                    open_lateral_realign_candidate(o,lateral_limit_mm=alignment_limit)):
                self.emit('warehouse_open_lateral_realign_needed',pose=q,lateral_mm=round(o['lateral_mm'],2),
                          depth_mm=o['depth_mm'],height_mm=o['height_mm'],yaw_deg=round(o['yaw_deg'],2),
                          clearance_mm=round(o['open_clearance_mm'],2),lateral_limit_mm=alignment_limit)
                raise JawLateralTrim(o['lateral_mm'])
            yaw_limit=43. if angled else vis.WAREHOUSE_CUBE_YAW_MAX_DEG
            if not use_extension and (o['open_clearance_mm']<OPEN_SIDE_CLEARANCE_MM
                    or abs(o['lateral_mm'])>approach_lateral_limit and not stationary_trim
                    or abs(o['yaw_deg'])>yaw_limit or
                    max(abs(v) for v in o['depth_mm']+o['height_mm'])>18.):
                self.emit('warehouse_alignment_gate_rejected',pose=q,lateral_mm=round(o['lateral_mm'],2),
                          lateral_limit_mm=approach_lateral_limit,
                          closing_lateral_limit_mm=grip_lateral_limit,
                          open_clearance_mm=round(o['open_clearance_mm'],2),clearance_min_mm=OPEN_SIDE_CLEARANCE_MM,
                          yaw_deg=round(o['yaw_deg'],2),yaw_limit_deg=yaw_limit,
                          depth_mm=o['depth_mm'],height_mm=o['height_mm'],offset_limit_mm=18.)
                raise Stop('JAW_3D_ALIGNMENT','집게가 모서리를 스치지 않고 양쪽 면 중앙에 닿을 범위가 아닙니다.')
            if (not use_extension and not stationary_trim
                    and grip_lateral_limit<abs(o['lateral_mm'])<=approach_lateral_limit):
                self.emit('warehouse_open_approach_lateral_accepted',pose=q,step=step,
                          lateral_mm=round(o['lateral_mm'],2),approach_limit_mm=approach_lateral_limit,
                          closing_limit_mm=grip_lateral_limit,clearance_mm=round(o['open_clearance_mm'],2))
            floor_relative=o.get('floor_relative',False)
            if use_extension and o['open_clearance_mm']<.9:
                # Narrow but measured entrance. Retain the tested
                # elbow-first path without a second axis changing height.
                dx,dz=min(planned_extension,3.6),0.
            elif floor_relative:
                clean_advance=(o['open_clearance_mm']>=1.8 and abs(o['lateral_mm'])<=1.3 and abs(o['yaw_deg'])<=8.)
                allowance=warehouse_depth_allowance(o,self.p.get('warehouse_open_reach_extra_mm',0.)) if adaptive else 7.
                advance_cap=min(planned_extension,allowance if clean_advance else 5.5) if use_extension else allowance
                dx,dz=floor_visual_feedback_step(o,max(-4.2,radial[0]-x),min(advance_cap,radial[1]-x),
                                                 remaining_mm=pan_remaining)
                if pan_solution is not None:
                    self.emit('warehouse_pick_pan_approach_trim',pose=q,target_mm=pan_solution['target_mm'],
                              forward_mm=dx,down_mm=-dz,attempt=pan_retries)
                    if o['open_clearance_mm']-abs(dx*math.sin(math.radians(o['yaw_deg'])))<OPEN_SIDE_CLEARANCE_MM:
                        raise JawLateralTrim(o['lateral_mm'])
                if dx>7.2:
                    self.emit('warehouse_deeper_open_approach',remaining_mm=round(o['cx'],2),
                              commanded_mm=round(dx,2),allowance_mm=round(allowance,2))
            else:
                dx=float(np.clip(.79*np.mean(o['depth_mm']),-4.2,5.5))
                dz=float(np.clip(.80*np.mean(o['height_mm']),-5.,4.5))
            if stationary_trim:
                dx=float(np.clip(dx,-2.7,2.7))
                dz=float(np.clip(dz,-2.7,2.4))
                self.emit('warehouse_stationary_lateral_trim',pose=q,step=step,lateral_mm=o['lateral_mm'],
                          clearance_mm=o['open_clearance_mm'],depth_step_mm=dx,height_step_mm=dz,
                          calibrated=bool(o.get('ruler_height_control')))
            forward_reach=adaptive and use_floor and self.held is None and dx>=2.5
            coupled_room=(forward_reach and 1.65<=o['open_clearance_mm'] and
                          abs(o['lateral_mm'])<=1.85 and abs(o['yaw_deg'])<=10.5)
            if forward_reach and reach_retry=='short':
                dx=min(dx, max(1.55,dx*.58))
            if level_target is not None:
                # The original goal is absolute. Subtract the live reach
                # and also cap it by the new measurement of the same cube.
                dx,_=floor_visual_feedback_step(o,0.,min(level_target[0]-x,radial[1]-x),keep_height=True)
                if dx<.65 or abs(z-level_target[1])>2. or o['open_clearance_mm']<.9:
                    raise Stop('WAREHOUSE_REACH_STALLED','현재 높이에서 남은 깊이로 접근할 여유를 확인하지 못했습니다.')
                forward_reach=True
            # Positive depth is toward the camera, so extend the arm to close
            # that error. Positive height error means below the cube centre.
            min_dx=.65 if floor_relative else 1.3
            min_dz=1.3
            nx=x+dx if abs(dx)>=min_dx else x
            floor=low
            if (adaptive and 611<=reference.tilt<=646 and
                    133.<=x<=175. and 27.2<=z<=36.5 and dz<0. and
                    max(o['height_mm'])<=-2.0 and o['open_clearance_mm']>=1.2 and
                    abs(o['yaw_deg'])<=7.5 and o['tilt_deg']<=7.5 and
                    max(abs(v) for v in o['depth_mm'])<=7. and
                    self.near_floor_edge(a,reference.box,reference.tilt) is not None):
                # The two tips are above the cube's half-height and the
                # bottom is independently visible. Resolve the remaining
                # offset in a short checked step, never a blind floor move.
                floor=27.2
                dz=max(-2.7,dz)
                plan['floor_backed_middle']=True
                self.emit('warehouse_floor_backed_midface',model_height_mm=round(z,2),
                          minimum_tip_floor_mm=round(15.-max(o['height_mm']),2))
            nz=max(floor+.6,z+dz if abs(dz)>=min_dz else z)
            if level_target is not None:
                nz=level_target[1]
            elif (self.p.get('warehouse_open_reach_extra_mm',0.)>0 and coupled_room and
                  -3.5<=min(o['height_mm'])<=max(o['height_mm'])<=-2.5 and
                  (plan.get('far') or dx>7.) and z>=floor+.6):
                # When both depth and height are short, reach with open
                # jaws at the measured height first, then read both tips
                # again and correct only the remaining height.
                level_target=(nx,z)
                nz=z
                self.emit('warehouse_deeper_before_lowering',depth_mm=round(dx,2),
                          keep_height_mm=round(z,2),initial_height_error_mm=round(dz,2))
            if (stationary_trim and abs(o['lateral_mm'])>grip_lateral_limit
                    and math.hypot(nx-x,nz-z)<.65):
                self.emit('warehouse_stationary_lateral_trim_needs_realign',pose=q,
                          lateral_mm=o['lateral_mm'],limit_mm=grip_lateral_limit)
                raise JawLateralTrim(o['lateral_mm'])
            if not (radial[0]<=nx<=radial[1] and floor+.6<=nz<=high):
                raise Stop('JAW_3D_RANGE','집게 보정 목표가 팔의 깊이 또는 높이 범위를 벗어났습니다.',
                           details=dict(target_mm=(nx,nz),radial_mm=radial,height_mm=(floor+.6,high)))
            min_move=.65 if floor_relative else .9
            move=math.hypot(nx-x,nz-z)
            if not move>=min_move:
                detail=dict(pose=q,requested_mm=(dx,dz),minimum_axes_mm=(min_dx,min_dz),
                            move_mm=move,minimum_move_mm=min_move)
                if not (abs(dx)<min_dx and abs(dz)<min_dz and level_target is None
                        and not angled and self.held is None and not o.get('ruler_height_control')
                        and plan.get('source')=='warehouse' and self.region=='warehouse'):
                    raise Stop('JAW_3D_RANGE','현재 접근 방식에서 집게 보정 거리가 최소 이동량보다 작습니다.',
                               details=detail)
                # No arm command. Reuse the absolute contact calibration once
                # for both apertures, while keeping the raw cube-edge checks.
                if pan_solution is not None:
                    applied_offset=pan_solution['correction_mm']
                    extra_contact=any(pan_solution['extra_mm'])
                self.emit('warehouse_subthreshold_grip_recheck',**detail,correction_mm=applied_offset)
                def stationary_faces(pic):
                    fresh=inspect(pic)
                    if fresh is None:
                        return None
                    if floor_relative:
                        ready=(corrected_contact_matches(o,fresh,lateral_limit_mm=grip_lateral_limit)
                               and np.ptp(fresh['height_mm'])<=2.8
                               and abs(fresh['jaw_tick']-q[3])<=1)
                    else:
                        ready=centered(fresh,isolated)
                    if not (ready and abs(fresh['lateral_mm'])<=grip_lateral_limit
                            and fresh['open_clearance_mm']>=OPEN_SIDE_CLEARANCE_MM):
                        reject_view('stationary_grip_not_aligned',self.q(),depth_mm=fresh['depth_mm'],
                                    height_mm=fresh['height_mm'],lateral_mm=fresh['lateral_mm'],
                                    lateral_limit_mm=grip_lateral_limit,clearance_mm=fresh['open_clearance_mm'],
                                    clearance_min_mm=OPEN_SIDE_CLEARANCE_MM)
                        return None
                    return fresh
                per_check.clear()
                stats={}
                axes=['mean_depth_mm','mean_height_mm']
                try:
                    f,a,open_sample=self.stable(stationary_faces,(1.45,1.45),timeout=3.,
                                                required_frames=2,diagnostics=stats,axes=axes)
                except Stop as error:
                    if error.code!='VISION_UNSTABLE':
                        raise
                    detail.update(report_window('stationary_grip',step,stats,axes))
                    raise Stop('JAW_3D_UNCERTAIN','현재 자세에서 같은 큐브의 양쪽 접촉점을 다시 확인하지 못했습니다.',
                               details=detail) from error
                open_pose=self.guard(force=True)
                rx,rz=tip(self.model,open_pose[1:3])
                load=self.bus.read2(4,60)&1023
                max_tick=vis.WAREHOUSE_MAX_OPEN_TICK if wide else 481
                if not (max(abs(v-w) for v,w in zip(open_pose,q))<=1 and 465<=open_pose[3]<=max_tick
                        and radial[0]<=rx<=radial[1] and floor+.6<=rz<=high):
                    raise Stop('JAW_3D_ALIGNMENT','제자리 집기 재확인 중 열린 집게나 팔의 상태가 달라졌습니다.',
                               details=dict(before=q,actual=open_pose,limit_ticks=1,jaw_limits=(465,max_tick),
                                            load=load,tip_mm=(rx,rz),radial_mm=radial,height_mm=(floor+.6,high)))
                if wide:
                    narrow_for_probe(a,open_sample)
                    wide=False
                    applied_offset=None
                    extra_contact=False
                    continue
                if floor_relative:
                    probe_ref=remember_open_tips(a,open_sample,open_sample['jaw_tick'])
                    probe_pose=open_pose
                    open_sample['target_recheck']=dict(stationary=True)
                relative_rechecked=True
                plan['warehouse_balance_proof']=True
                self.emit('warehouse_subthreshold_grip_ready',pose=open_pose,depth_mm=open_sample['depth_mm'],
                          height_mm=open_sample['height_mm'],image=self.capture('stationary-grip',f))
                if not floor_relative:
                    # Surface-only observations have no paired aperture model.
                    open_sample=None
                break
            if floor_relative:
                self.emit('warehouse_floor_midface_correction',step=step,measured_depth_mm=round(o['cx'],2),
                          extend_mm=round(nx-x,2),height_mm=round(nz-z,2),max_radial_mm=round(radial[1],2))
            metric_retreat_safe=(not floor_relative and self.region=='warehouse' and 31.<=floor<=z<=44.
                                 and nx<x-.65 and nz<z-1. and len(o.get('tip_px',()))==2
                                 and o['open_clearance_mm']>=1.65 and abs(o['lateral_mm'])<=2.
                                 and abs(o['yaw_deg'])<=8.5 and abs(o['tilt_deg'])<=6.)
            try:
                goal=solve(self.model,nx,nz,q[1:3])
                limits=radial
                mode='coupled'
                heights=(floor,high+5.)
                options={}
                level_lower_cap=None
                if level_target is not None:
                    mode='level_takeup' if level_takeup else 'level'
                    # If a 2 mm ceiling left a 5–6 tick elbow setpoint
                    # inside the servo's deadband, allow one measured
                    # upward arc. Keep the original floor and end height.
                    heights=(max(floor,nz-2.),min(high,nz+(3.55 if level_takeup else 2.)))
                    # The setting is for the ordinary midface approach.
                    # Far-extension grips keep their narrower tracking band.
                    if not plan.get('far'):
                        level_lower_cap=self.p.get('warehouse_level_reach_lower_cap_mm')
                    limits=level_open_reach_limits(radial,x,nx,lower_cap_mm=level_lower_cap)
                    options['level_reach']=True
                    arc_min=4.5 if level_takeup else 5.5
                    if (adaptive and self.held is None and dx>=arc_min and min(o['depth_mm'])>=3.5 and
                            o['open_clearance_mm']>=1.65 and abs(o['lateral_mm'])<=1.85 and abs(o['yaw_deg'])<=9.):
                        # A strict horizontal command can leave the elbow
                        # only 4–6 ticks of lead at this extension. Take a
                        # short *upward* arc with open jaws first, then
                        # remeasure height and the remaining side contacts.
                        for advance in range(12,7,-1):
                            candidate=(q[1],q[2]+advance)
                            if not self.bounds[3][0]<=candidate[1]<=self.bounds[3][1]:
                                continue
                            ax,az=tip(self.model,candidate)
                            sweep=(ax-x)*abs(np.sin(np.deg2rad(o['yaw_deg'])))
                            if (2.8<=ax-x<=min(6.,dx-.35) and .8<=az-z<=3.65 and
                                    ax+.55<=radial[1] and o['open_clearance_mm']-sweep>=1.05):
                                goal=candidate
                                mode='open_elbow_arc'
                                heights=(max(floor,z-1.25),min(high,z+4.05))
                                limits=(max(radial[0],x-1.5),min(radial[1],ax+1.3))
                                self.emit('warehouse_open_elbow_arc',pose=q,goal=goal,
                                          depth_mm=round(ax-x,2),rise_mm=round(az-z,2))
                                break
                elif use_extension and (not coupled_room or reach_retry=='elbow'):
                    # Prefer elbow alone when its small upward arc keeps
                    # both tips near the measured mid-height. The shoulder
                    # should not pull the fingers back into the near corner.
                    elbows=[]
                    for ticks in range(2,15):
                        e=q[2]+ticks
                        if not self.bounds[3][0]<=e<=self.bounds[3][1]:
                            continue
                        alternative=(q[1],e)
                        ax,az=tip(self.model,alternative)
                        if (abs(ax-nx)<=.85 and 0.<az-z<=3.
                                and (abs(dz)<1.3 or abs(az-nz)<=1.25)
                                and max(abs(h-(az-z)) for h in o['height_mm'])<=3.5):
                            elbows.append((abs(ax-nx),alternative))
                    if elbows:
                        goal=min(elbows)[1]
                        mode='elbow'
                    if not coupled_room or mode=='elbow':
                        limits=elbow_reach_limits(radial,x,nx,o['open_clearance_mm'],
                                                  stationary_trim=stationary_trim and self.region=='warehouse')
                    if mode=='elbow':
                        self.emit('warehouse_elbow_reach',palm_clearance_mm=round(o['open_clearance_mm'],2),
                                  elbow_delta=goal[1]-q[2],shoulder_delta=goal[0]-q[1])
                    if goal[1]<=q[2]:
                        raise Stop('JAW_3D_RANGE','팔꿈치를 펴는 확인된 접근 자세를 계산하지 못했습니다.')
                if retreat_reframe:
                    retreat_reframe=False
                    if mode=='coupled' and self.held is None:
                        if not floor_relative and not metric_retreat_safe:
                            raise Stop('JAW_3D_ALIGNMENT','어깨를 먼저 내릴 수 있는 양쪽 집게 여유를 다시 확인하지 못했습니다.')
                        # A short retreat can have less depth error than the
                        # minimum usable shoulder movement. Allow a partial
                        # height correction first, then remeasure the tips.
                        slack=.35 if floor_relative else 1.
                        alternative=open_retreat_shoulder_goal(self.model,q[1:3],(nx,nz),limits,heights,
                                                               getattr(self,'bounds',{}),depth_slack=slack)
                        if alternative is not None:
                            goal=alternative
                            mode='retreat_shoulder'
                            self.emit('warehouse_retreat_shoulder_replan',pose=q,target=goal,
                                      target_mm=tip(self.model,goal))
                if forward_reach:
                    self.emit('warehouse_reach_strategy',mode=mode,retry=reach_retry,
                              from_mm=round(x,2),goal_mm=round(nx,2),min_radial_mm=round(limits[0],2),joint_goal=goal)
                if level_takeup:
                    self.emit('warehouse_level_reach_takeup',pose=q,target=goal,
                              remaining_depth_mm=round(nx-x,2),height_mm=round(nz,2),corridor=heights)
                retreat_attempted=bool(adaptive and floor_relative and self.held is None and nx<x-.6)
                precise_reach=(forward_reach or floor_relative and adaptive
                               or mode=='retreat_shoulder' and metric_retreat_safe)
                if forward_reach and level_target is None:
                    def check_depth(p):
                        px,pz=tip(self.model,p[1:3])
                        if px-x<dx*.55 and z-pz>max(2.5,z-nz+1.5):
                            raise Stop('WAREHOUSE_REACH_DRIFT','앞으로 뻗는 동안 집게 높이가 먼저 낮아졌습니다.')
                    options['monitor']=check_depth
                if descent_retry is not None:
                    last_pose,old_r,old_z=descent_retry
                    limits=(max(limits[0],old_r[0]),min(limits[1],old_r[1]))
                    heights=(max(heights[0],old_z[0]),min(heights[1],old_z[1]))
                    retry_load=self.bus.read2(4,60)&1023
                    verify_retry_pose(last_pose,q)
                    if (self.held is not None
                            or not 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                            or len(o.get('tip_px',()))!=2 or o['open_clearance_mm']<.65
                            or not limits[0]<=x<=limits[1] or not heights[0]<=z<=heights[1]):
                        raise Stop('JAW_3D_ALIGNMENT','하강 재시도 전에 양쪽 집게 여유와 같은 경로를 다시 확인하지 못했습니다.',
                                   details=dict(pose=q,retry=descent_retries,clearance_mm=o['open_clearance_mm']))
                if failed_trim_goals and level_target is None and dz < -GRIP_TRIM_AIM_MM:
                    paired=paired_open_reach_goal(self.model,q[1:3],o,limits,heights,
                                                  getattr(self,'bounds',{}),failed_trim_goals,
                                                  remaining_mm=pan_remaining)
                    if paired is not None:
                        goal=paired
                        mode='paired_reach'
                        nx,nz=tip(self.model,goal)
                        dx=nx-x
                        options.pop('level_reach',None)
                        self.emit('warehouse_paired_reach_replanned',pose=q,goal=goal,
                                  failed_goals=sorted(failed_trim_goals),depth_mm=o['depth_mm'],
                                  height_mm=o['height_mm'],extend_mm=round(dx,2),down_mm=round(z-nz,2))
                if adaptive and (floor_relative or descent_retry is not None) and self.held is None:
                    requested=goal
                    point=(nx,nz) if mode in ('coupled','level','level_takeup') else tip(self.model,requested)
                    # Remeasurement can round back to a stalled vertical goal.
                    # Exclude it during the search, not after selecting it.
                    def retry_fits(pair):
                        if mode=='retreat_shoulder' and pair[1]!=q[2]:
                            return False
                        sweep=abs((tip(self.model,pair)[0]-x)*math.sin(math.radians(o['yaw_deg'])))
                        return o['open_clearance_mm']-sweep>=OPEN_SIDE_CLEARANCE_MM
                    goal=closest_open_arm_goal(self.model,q[1:3],requested,point,limits,heights,
                                              getattr(self,'bounds',{}),
                                              fixed_shoulder=mode in ('elbow','open_elbow_arc'),
                                              exclude=failed_trim_goals,improve=bool(failed_trim_goals),
                                              fits=retry_fits if failed_trim_goals else None)
                    if descent_retry is not None and mode=='retreat_shoulder' and goal is not None and goal[1]!=q[2]:
                        # This is a shoulder-only fallback. Do not let
                        # quantization turn it back into an elbow command.
                        goal=None
                    if goal is None:
                        if failed_trim_goals:
                            detail=dict(pose=q,target=requested,requested_mm=point,radial=limits,vertical=heights,
                                        failed_goals=sorted(failed_trim_goals),search_ticks=OPEN_ARM_SEARCH_TICKS,
                                        mode=mode,retry=descent_retries,clearance_mm=o['open_clearance_mm'])
                            self.emit('warehouse_retry_no_alternative',**detail)
                            raise Stop('WAREHOUSE_REACH_STALLED',
                                       f'실패한 목표를 제외하고 목표 {requested} 주변 ±{OPEN_ARM_SEARCH_TICKS}눈금에서 '
                                       '경로와 집게 여유를 지키며 오차를 줄일 다른 목표를 찾지 못했습니다.',details=detail)
                        self.emit('warehouse_no_quantized_correction_path',pose=q,target=requested,
                                  requested_mm=point,radial=limits,vertical=heights)
                        raise Stop('ARM_PATH','현재 관절값에서 안전 범위 안에 드는 보정 눈금을 찾지 못했습니다.')
                    if goal!=requested:
                        self.emit('warehouse_arm_goal_quantized_inside',pose=q,target=requested,selected=goal,
                                  requested_mm=point,selected_mm=tip(self.model,goal),radial=limits,vertical=heights,
                                  failed_goals=sorted(failed_trim_goals),retry=descent_retries)
                    if getattr(self,'replan_distance_errors',False) and forward_reach:
                        def confirm_same_cube(p):
                            try:
                                _,_,fresh_view=self.stable(lambda frame:inspect(frame,refresh_pose=p),
                                                            (1.85,1.85,.85,.85,1.25,0.),timeout=2.5,required_frames=2)
                            except Stop as failure:
                                if failure.code!='VISION_UNSTABLE':
                                    raise
                                return False
                            return fresh_view['open_clearance_mm']>=.65
                        options['distance_context']=dict(outer_radial=radial,confirm=confirm_same_cube)
                        if (mode in ('level','level_takeup') and level_lower_cap is not None and
                                limits[0]<max(radial[0],x-1.5)):
                            # This leg already has its permitted recoil room.
                            # A replan must not extend that relaxed floor again.
                            options['distance_context']['recoil_floor_mm']=limits[0]
                if goal in failed_trim_goals:
                    raise Stop('WAREHOUSE_REACH_STALLED','재측정 후에도 같은 관절 목표만 가능해 반복 명령을 보내지 않았습니다.',
                               details=dict(pose=q,goal=goal,depth_mm=o['depth_mm'],height_mm=o['height_mm'],
                                            failed_goals=sorted(failed_trim_goals)))
                if descent_retry is not None:
                    self.emit('warehouse_midface_descent_retry_command',attempt=descent_retries,pose=q,
                              goal=goal,mode=mode,radial=limits,vertical=heights,
                              jaw_load=retry_load)
                    descent_retry=None
                self.arm(goal,limits,heights,seat_precision=True,contact_precision=precise_reach,
                         warehouse_midface_trim=adaptive and floor_relative,
                         visual_replan=adaptive and use_floor and floor_relative,**options)
                if can_check_in_place and pan_solution is not None and not wide:
                    last_trim_pose=tuple(q)
                failed_trim_goals.clear()
                no_reach_gain=0
                reach_retry=None
                level_target=None
                level_takeup=False
            except Stop as e:
                if e.code=='ARM_TRACKING' and level_target is not None and self.held is None:
                    stopped=self.guard(force=True)
                    rx,rz=tip(self.model,stopped[1:3])
                    empty_checked=(max(abs(stopped[j]-q[j]) for j in (0,3,4))<=2 and
                                   465<=stopped[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and
                                   floor+.6<=rz<=high and
                                   radial[0]<=rx<=radial[1])
                    if (empty_checked and self.p.get('warehouse_open_reach_extra_mm',0.)>0 and
                            not level_reframe_used and .0<heights[0]-rz<=.5 and limits[0]-.65<=rx<=limits[1]):
                        # A transient dip just outside the local path does not
                        # authorize more motion. Resume only after the next
                        # loop has measured the same cube and both tips anew.
                        level_reframe_used=True
                        level_target=(nx,rz)
                        level_takeup=True
                        gref=None
                        self.emit('warehouse_level_reach_height_remeasure',pose=stopped,
                                  below_local_path_mm=round(heights[0]-rz,2))
                        continue
                    if (empty_checked and limits[0]-1.<=rx<limits[0] and heights[0]<=rz<=heights[1]):
                        if (allow_reachable_grip and limited_approach is None and step+1<8 and
                                (reachable_side_grip(o) or extended_grip_probe_candidate(o))):
                            limited_approach=e
                            self.emit('warehouse_reach_limited_recheck',pose=stopped,reason=e.code)
                            gref=None
                            continue
                        if not level_reframe_used and step+1<8 and nx-rx>=2.5:
                            level_reframe_used=True
                            level_target=(nx,rz)
                            level_takeup=True
                            gref=None
                            self.emit('warehouse_level_reach_radial_remeasure',pose=stopped,
                                      recoil_mm=round(limits[0]-rx,2))
                            continue
                        self.emit('warehouse_level_reach_reframe',pose=stopped,
                                  recoil_mm=round(limits[0]-rx,2))
                        raise Stop('WAREHOUSE_REACH_REFRAME','작은 뒤쪽 반동을 확인해 빈 팔에서 다시 접근합니다.') from e
                stalled_retreat=(e.code in ('ARM_STALLED','ARM_DEADLINE') and mode=='coupled' and dx<-.65 and dz<-.65)
                recheck_metric_retreat=stalled_retreat and metric_retreat_safe
                local_descent_stall=(e.code in ('ARM_STALLED','ARM_DEADLINE') and adaptive
                                     and self.region=='warehouse' and self.held is None
                                     and (nz<z-.65 or (use_floor and floor_relative and not forward_reach))
                                     and len(o.get('tip_px',()))==2
                                     and o['open_clearance_mm']>=.65
                                     and (floor_relative or metric_retreat_safe))
                if local_descent_stall:
                    stopped=self.guard(force=True)
                    rx,rz=tip(self.model,stopped[1:3])
                    stopped_load=self.bus.read2(4,60)&1023
                    stopped_in_path=(max(abs(stopped[j]-q[j]) for j in (0,3,4))<=2
                                     and 465<=stopped[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                                     and limits[0]<=rx<=limits[1] and heights[0]<=rz<=heights[1])
                    if not stopped_in_path:
                        self.emit('warehouse_trim_retry_blocked',pose=stopped,previous_pose=q,
                                  tip_mm=(rx,rz),radial=limits,vertical=heights,
                                  jaw_load=stopped_load,
                                  jaw_limits=(465,vis.WAREHOUSE_MAX_OPEN_TICK),
                                  fixed_tick_limit=2)
                        raise
                    descent_retries+=1
                    descent_retry=(stopped,limits,heights)
                    stalled_view=descent_retry
                    if use_floor and floor_relative:
                        failed_trim_goals.add(tuple(goal))
                        level_target=None
                        level_takeup=False
                        reach_retry=None
                    retreat_reframe=stalled_retreat or mode=='retreat_shoulder'
                    gref=None
                    # A resend is not a new geometry correction. Keep the
                    # separate correction-step budget and take a fresh view.
                    step-=1
                    self.emit('warehouse_midface_descent_stall_recheck',attempt=descent_retries,pose=stopped,
                              jaw_load=stopped_load,
                              reason=e.code,mode=mode,metric_retreat=recheck_metric_retreat)
                    continue
                if ((e.code in ('ARM_PATH','ARM_TRACKING','ARM_DEADLINE') or stalled_retreat)
                        and adaptive and (floor_relative or recheck_metric_retreat) and self.held is None
                        and path_rechecks<2 and step+1<8):
                    stopped=self.guard(force=True)
                    rx,rz=tip(self.model,stopped[1:3])
                    if (max(abs(stopped[j]-q[j]) for j in (0,3,4))<=2
                            and 465<=stopped[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and radial[0]<=rx<=radial[1] and floor<=rz<=high):
                        # The driver has not sent the rejected path, or froze
                        # after a tracking error. Read the same cube and both
                        # tips again before planning from actual encoders.
                        path_rechecks+=1
                        retreat_reframe=stalled_retreat
                        gref=None
                        self.emit('warehouse_arm_path_remeasure',pose=stopped,reason=e.code,attempt=path_rechecks,
                                  metric_retreat=recheck_metric_retreat)
                        continue
                if e.code!='ARM_STALLED' and not (forward_reach and e.code in ('ARM_DEADLINE','WAREHOUSE_REACH_DRIFT')):
                    raise
                actual=self.guard(force=True)
                xx,zz=tip(self.model,actual[1:3])
                if not forward_reach:
                    if retreat_attempted and central_after_retreat(o):
                        continue
                    if math.hypot(xx-x,zz-z)<.65:
                        raise
                    continue
                if use_floor and floor_relative:
                    failed_trim_goals.add(tuple(goal))
                    gref=None
                radial_gain=xx-x
                no_reach_gain=0 if radial_gain>=.65 else no_reach_gain+1
                if (allow_reachable_grip and limited_approach is None and step+1<8 and
                        (no_reach_gain>=2 or level_takeup and radial_gain<.65)
                        and (reachable_side_grip(o) or extended_grip_probe_candidate(o)) and
                        max(abs(actual[j]-q[j]) for j in (0,3,4))<=2 and
                        465<=actual[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and radial[0]<=xx<=radial[1] and floor+.6<=zz<=high):
                    limited_approach=e
                    self.emit('warehouse_reach_limited_recheck',pose=actual,reason=e.code)
                    gref=None
                    continue
                if no_reach_gain>2:
                    raise Stop('WAREHOUSE_REACH_STALLED','집게를 다시 측정하고 접근 경로를 바꿨지만 더 뻗지 못했습니다.') from e
                if level_target is not None or (nx-xx>=.65 and z-zz>=2.5 and radial_gain<dx*.55):
                    if (self.held is not None or not 465<=actual[3]<=vis.WAREHOUSE_MAX_OPEN_TICK or
                            not floor+.6<=zz<=high or
                            not radial[0]<=xx<=radial[1]):
                        raise
                    if level_target is None:
                        level_target=(nx,zz)
                    elif radial_gain<.65 and not level_takeup and o['open_clearance_mm']>=1.65 and abs(o['lateral_mm'])<=1.85:
                        level_takeup=True
                    self.emit('warehouse_level_reach_remeasure',pose=actual,radial_mm=round(xx,2),
                              hold_height_mm=round(level_target[1],2),
                              remaining_depth_mm=round(level_target[0]-xx,2))
                    gref=None
                    continue
                # A single-axis attempt can stop after taking up only part
                # of the slack. Use the measured pose and new vision rather
                # than issuing the same stalled elbow target again.
                reach_retry=('coupled' if mode=='elbow' and coupled_room else
                             'elbow' if reach_retry=='short' and use_extension and coupled_room else 'short')
                self.emit('warehouse_reach_remeasure',mode=mode,next=reach_retry,
                          radial_gain_mm=round(radial_gain,2),height_change_mm=round(zz-z,2))
        else:
            raise Stop('JAW_3D_LIMIT','정해진 보정 횟수 내에 두 옆면 중앙을 맞추지 못했습니다.')

        adjusted=None if elbow_probe or relative_rechecked else offset_and_recheck(open_sample)
        if adjusted is not None:
            a,open_sample=adjusted
            open_pose=self.guard(force=True)
            probe_ref=remember_open_tips(a,open_sample,open_sample['jaw_tick'])
        def ready_to_close(checked,pose):
            # The open pads and the same floor-supported cube must still be
            # visible. Do not require a second measurement at a different width.
            if (not adaptive or not use_floor or self.held is not None or angled or elbow_probe
                    or self.region!='warehouse' or not yellow_cover_close_ready(checked,grip_lateral_limit)):
                return None
            def read(frame):
                live=self.q()
                if max(abs(a-b) for a,b in zip(live,pose))>2 or abs(live[3]-checked['jaw_tick'])>1:
                    return None
                sample=inspect(frame)
                if (not yellow_cover_close_ready(sample,grip_lateral_limit)
                        or np.linalg.norm(np.subtract(checked['floor_center_mm'],sample['floor_center_mm']))>2.
                        or abs(checked['yaw_deg']-sample['yaw_deg'])>3.):
                    return None
                return sample
            try:
                _,_,sample=self.stable(read,(1.45,1.45),timeout=1.8,required_frames=2)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                return None
            actual=self.guard(force=True)
            if (max(abs(a-b) for a,b in zip(actual,pose))>2 or abs(actual[3]-sample['jaw_tick'])>1):
                return None
            sample,actual=lower_before_close(sample,actual)
            plan['warehouse_width_contact']=True
            plan['contact_quality']=contact_quality(sample)
            self.emit('warehouse_close_from_open_faces',pose=actual,quality=plan['contact_quality'],
                      raw_contact_mm=sample.get('raw_contact_mm',[sample['depth_mm'],sample['height_mm']]),
                      clearance_mm=sample['open_clearance_mm'],contact_tick_limits=CUBE_CONTACT_TICKS)
            return tip(self.model,actual[1:3])

        ready=ready_to_close(open_sample,open_pose)
        if ready is not None:
            return ready
        if (calibrated_pick and relative_rechecked and open_sample is not None and not elbow_probe
                and probe_pose is None and not angled and near_probe_min is None):
            # Keep the verified pose and its tip reference for the narrowed
            # view. Moving first would invalidate both, even on a failed trim.
            if (allow_reachable_grip and abs(open_sample['lateral_mm'])<=grip_lateral_limit
                    and extended_grip_probe_candidate(open_sample)
                    and (best_effort or (applied_offset is not None and within_offset_grip_limits(open_sample)))):
                self.emit('warehouse_midface_preference_skipped',pose=open_pose,quality=contact_quality(open_sample),
                          reason='ready_for_paired_probe',clearance_mm=open_sample['open_clearance_mm'])
            else:
                gref=None
                improved=self.prefer_midface(open_sample,open_pose,radial,(low,high),failed_trim_goals,
                                             grip_lateral_limit,inspect)
                if improved is not None:
                    a,open_sample=improved
                    open_pose=self.guard(force=True)
                    probe_ref=remember_open_tips(a,open_sample,open_sample['jaw_tick'])
                    ready=ready_to_close(open_sample,open_pose)
                    if ready is not None:
                        return ready
        squeeze=planned_probe
        if not 445<=squeeze<=(461 if adaptive else 454):
            raise Stop('JAW_3D_PROBE','확인된 집게 검사 폭이 아닙니다.')
        near_trim_allowed=(near and adaptive and use_floor and allow_reachable_grip and
                           not plan.get('far') and self.held is None)
        # Only the final measured contact trim extends inward. The cube
        # selection and the initial approach keep their original limits.
        trim_radial=(NEAR_PROBE_TRIM_MIN_RADIAL_MM,radial[1]) if near_trim_allowed else radial
        try:
            previous_error=None
            checked_open=None
            near_trim_reprobe=False
            repeat_probe=bool(adaptive and use_floor and self.held is None)
            for attempt in range(3 if use_floor and adaptive else 2):
                if attempt and open_sample is not None:
                    _,a,open_sample=checked_open or self.stable(inspect,(1.45,1.45),timeout=3.,required_frames=jaw_frames)
                    checked_open=None
                    open_pose=self.q()
                    probe_ref=remember_open_tips(a,open_sample,open_sample['jaw_tick'])
                contact_from_open=False
                while True:
                    q0=self.guard(force=True)
                    opened=open_sample['jaw_tick'] if open_sample is not None else None
                    def probe_width(tick,load):
                        if elbow_probe:
                            return 458<=tick<=464
                        return warehouse_probe_width_accepted(squeeze,tick,load,opened=opened,near_min=near_probe_min)
                    probe_options=dict(step_limit=5) if near_probe_min is not None else {}
                    actual_probe=self.jaw(squeeze,probe_width,**probe_options)
                    if elbow_probe and actual_probe is not None:
                        self.cancel.wait(.45)
                        self.guard(force=True)
                    if actual_probe is None:
                        actual=self.guard(force=True)
                        limits=vis.WAREHOUSE_PROBE_NARROWING_TICKS
                        delta=opened-actual[3] if opened is not None else None
                        detail=dict(goal=squeeze,actual_tick=actual[3],jaw_load=self.bus.read2(4,60)&1023,
                                    open_tick=opened,closing_delta_ticks=delta,closing_delta_limits=limits,
                                    probe_goal_tolerance_ticks=6,near_min_tick=near_probe_min)
                        if elbow_probe:
                            detail.update(probe_tick_limits=[458,464])
                            detail.pop('probe_goal_tolerance_ticks')
                        self.emit('warehouse_probe_width_missed',**detail)
                        if not elbow_probe and near_probe_min is None and repeat_probe and delta is not None:
                            narrower=max(449,squeeze-5)
                            remaining=open_sample['open_clearance_mm']-(opened-narrower)*vis.WAREHOUSE_JAW_MM_PER_TICK/2
                            if (0<=delta<limits[0] and remaining>=.85 and
                                    max(abs(actual[j]-q0[j]) for j in (0,1,2,4))<=1):
                                repeat_probe=False
                                squeeze=narrower
                                self.emit('warehouse_probe_undertravel_retry',goal=squeeze,clearance_mm=round(remaining,2))
                                continue
                        raise Stop('JAW_3D_PROBE','큐브에 힘을 주지 않는 범위에서 집게 폭을 확인하지 못했습니다.',details=detail)
                    drifted=0
                    previous_visibility=visibility.copy()
                    per_check.clear()
                    stats={}
                    allow_contact=(adaptive and use_floor and self.region=='warehouse' and self.held is None
                                   and open_sample is not None and not angled and not elbow_probe
                                   and near_probe_min is None)
                    axes=['mean_depth_mm','mean_height_mm']
                    tolerances=(1.65,1.65)
                    if allow_contact:
                        axes=['depth_or_floor_x_mm','height_or_floor_y_mm','contact_only']
                        tolerances+=(0.,)  # Never mix a paired reading with an open-pose fallback.
                    def paired_probe(a):
                        nonlocal drifted
                        q=self.q()
                        if open_sample is not None and (
                                max(abs(q[j]-open_pose[j]) for j in (0,4))>1 or
                                np.linalg.norm(np.asarray(tip(self.model,q[1:3]))-
                                               tip(self.model,open_pose[1:3]))>1.):
                            drifted+=1
                            reject_view('arm_or_camera_drift_during_probe',q,open_pose=open_pose,
                                        pan_tilt_limit_ticks=1,tip_drift_limit_mm=1.)
                            return None
                        failure={}
                        measured=inspect(a,True,open_sample,probe_failure=failure)
                        if allow_contact and failure:
                            return stationary_probe_contact(open_sample,open_pose,probe_tick=actual_probe,
                                load=self.bus.read2(4,60)&1023,lateral_limit=grip_lateral_limit,**failure)
                        if (measured is not None and open_sample and 'target_recheck' in open_sample
                                and not corrected_contact_matches(open_sample,measured,probe=True,
                                                                  lateral_limit_mm=grip_lateral_limit)):
                            reject_view('offset_paired_target_mismatch',q,depth_mm=measured['depth_mm'],
                                        height_mm=measured['height_mm'],depth_limit_mm=MAX_PROBE_TIP_DEPTH_MM,
                                        height_limit_mm=PROBE_HEIGHT_LIMIT_MM,floor_shift_limit_mm=2.)
                            return None
                        if (probe_pose is not None and measured is not None
                                and not offset_probe_ready(measured,open_sample,lateral_limit_mm=grip_lateral_limit)):
                            reject_view('offset_paired_faces_disagree',q,depth_mm=measured['depth_mm'],
                                        height_mm=measured['height_mm'],agreement_mm=GRIP_POSITION_LIMIT_MM,
                                        depth_limit_mm=MAX_PROBE_TIP_DEPTH_MM,yaw_limit_deg=MAX_PROBE_YAW_DEG)
                            return None
                        if allow_contact and probe_pose is not None and measured is not None:
                            measured=dict(measured,stability_coordinates=[np.mean(measured['depth_mm']),
                                                                          np.mean(measured['height_mm']),0.])
                        return measured
                    try:
                        required=2 if probe_pose is not None else jaw_frames
                        options={}
                        if allow_contact and required==1:
                            required=2
                            options['accept_single']=lambda sample:not sample.get('contact_only')
                        f,probe_frame,o=self.stable(paired_probe,tolerances,timeout=3.5 if repeat_probe else 5.,
                                                   diagnostics=stats,required_frames=required,**options)
                        if o.get('contact_only'):
                            self.emit('warehouse_small_span_contact_attempt',frames=2,
                                      image=self.capture('small-span-probe',f),**o)
                            o=open_sample
                            contact_from_open=True
                            plan['warehouse_balance_proof']=True
                            plan['warehouse_small_span_probe']=True
                        break
                    except Stop as e:
                        if e.code!='VISION_UNSTABLE':raise
                        q=self.guard(force=True)
                        detail=report_window('probe',attempt+1,stats,axes)
                        self.emit('warehouse_paired_probe_unstable',attempt=attempt+1,pose=q,
                                  open_pose=open_pose if open_sample is not None else None,
                                  pose_rejections=drifted,probe_tick=actual_probe,
                                  vision_rejections={k:v-previous_visibility[k] for k,v in visibility.items()})
                        if probe_pose is not None:
                            raise Stop('JAW_3D_PROBE','추가 보정 후 같은 큐브의 양쪽 접촉점을 두 폭에서 확인하지 못했습니다.',
                                       details=detail) from e
                        if (near_probe_min is None and adaptive and use_floor and open_sample is not None and drifted==0
                                and not open_sample.get('ruler_height_control')
                                and visibility['jaw_unknown']-previous_visibility['jaw_unknown']>=3
                                and visibility['cube_changed']==previous_visibility['cube_changed']
                                and visibility['camera_changed']==previous_visibility['camera_changed']):
                            checked=self.verify_open_faces_when_probe_occluded(
                                reference,open_sample,open_pose,actual_probe)
                            if checked is not None:
                                # Do not call this a verified grip. The normal
                                # width/load check and visual proof lift still
                                # have to succeed before transporting the cube.
                                self.emit('warehouse_occluded_probe_contact_attempt',
                                          open_depth_mm=open_sample['depth_mm'],
                                          open_height_mm=open_sample['height_mm'],
                                          probe_tick=actual_probe,image=self.capture('occluded-probe-floor',checked))
                                contact_from_open=True
                                break
                        if (near_probe_min is not None or not repeat_probe or open_sample is None or not 449<=q[3]<=466 or
                                max(abs(q[k]-q0[k]) for k in (0,4))>2 or
                                np.linalg.norm(np.asarray(tip(self.model,q[1:3]))-
                                               tip(self.model,q0[1:3]))>1.5):
                            raise Stop('JAW_3D_PROBE','집게 폭을 바꾸기 전후 영상에서 같은 접촉 위치를 확인하지 못했습니다.',
                                       details=detail) from e
                        repeat_probe=False
                        # Reopen at the same stationary arm pose and require a
                        # fresh pair, rather than reusing a marginal frame.
                        open_pose=self.settle_open_probe(q)
                        _,a,open_sample=self.stable(inspect,(1.45,1.45),timeout=2.8,required_frames=jaw_frames)
                        if (open_sample['open_clearance_mm']<OPEN_SIDE_CLEARANCE_MM or
                                max(map(abs,open_sample['depth_mm']+open_sample['height_mm']))>7.):
                            raise Stop('JAW_3D_PROBE','새 영상에서 양쪽 집게의 재확인 여유가 부족합니다.') from e
                        open_pose=self.q()
                        probe_ref=remember_open_tips(a,open_sample,open_sample['jaw_tick'])
                        # With both ends identified again, use a second calibrated
                        # aperture if the measured clearance permits the extra travel.
                        narrower=max(449,squeeze-5)
                        if open_sample['open_clearance_mm']-(open_pose[3]-narrower)*vis.WAREHOUSE_JAW_MM_PER_TICK/2>=1.2:
                            squeeze=narrower
                        self.emit('warehouse_paired_probe_retry',attempt=attempt+1,open_pose=open_pose,goal=squeeze)
                if contact_from_open:
                    break
                probe_limits=dict(depth_limit_mm=MAX_PROBE_TIP_DEPTH_MM,yaw_limit_deg=MAX_PROBE_YAW_DEG,
                                  height_limit_mm=PROBE_HEIGHT_LIMIT_MM,
                                  depth_excess_mm=[max(0.,abs(v)-MAX_PROBE_TIP_DEPTH_MM) for v in o['depth_mm']],
                                  yaw_excess_deg=max(0.,abs(o['yaw_deg'])-MAX_PROBE_YAW_DEG))
                self.emit('warehouse_metric_midface_probe',attempt=attempt+1,observation=o,**probe_limits,
                          image=self.capture('warehouse-midface-probe{}'.format('-retry' if attempt else ''),f))
                q=self.guard(force=True)
                linkage=o.get('jaw_linkage',{})
                if linkage.get('predicted_sides'):
                    self.emit('warehouse_linkage_probe_estimated',pose=q,attempt=attempt+1,**linkage)
                if max(abs(q[k]-q0[k]) for k in (0,1,2,4))>3:
                    raise Stop('JAW_3D_PROBE','집게 폭을 확인하는 중 팔이나 카메라 위치가 바뀌었습니다.')
                near_paired=(near_pair_allowed and self.held is None and
                             confirmed_near_side_probe(open_sample,o,lateral_mm=NEAR_PAIRED_LATERAL_MM))
                probe_lateral_limit=(NEAR_PAIRED_LATERAL_MM if near_pair_allowed and
                                     (near_probe_min is not None or near_paired) else grip_lateral_limit)
                if abs(o['lateral_mm'])>probe_lateral_limit:
                    details=dict(pose=q,lateral_mm=o['lateral_mm'],limit_mm=probe_lateral_limit,
                                 clearance_mm=o['open_clearance_mm'])
                    self.emit('warehouse_grip_lateral_over_limit',**details)
                    lateral=floor_lateral_trim_for_lift(o,open_sample) if use_floor and self.held is None else None
                    if lateral is not None:
                        raise JawLateralTrim(lateral)
                    raise Stop('JAW_CENTER_NOT_VERIFIED','좌우 오차가 허용 범위를 넘어 집게를 닫지 않았습니다.',details=details)
                if probe_pose is not None:
                    if elbow_probe:
                        self.confirm_elbow_probe(reference,probe_frame,q)
                        plan['warehouse_elbow_probe']=True
                        plan['warehouse_balance_proof']=True
                    self.emit('warehouse_offset_paired_contact',pose=q,depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],lateral_mm=o['lateral_mm'],clearance_mm=o['open_clearance_mm'])
                    break
                if open_sample is not None and open_sample.get('ruler_height_control'):
                    if not o.get('ruler_height_control'):
                        raise Stop('JAW_3D_PROBE','보정 높이에서 집게 폭을 바꾸기 전후의 같은 접촉점을 확인하지 못했습니다.',
                                   details=dict(open_pose=open_pose,pose=q,paired_aperture=o.get('paired_aperture',False)))
                    if ruler_grip_probe_ready(open_sample) and confirmed_center_band(open_sample,o):
                        plan['warehouse_balance_proof']=True
                        self.emit('warehouse_ruler_height_contact_attempt',pose=q,depth_mm=o['depth_mm'],
                                  height=o['ruler_height_control'],clearance_mm=round(o['open_clearance_mm'],2))
                        break
                if near_probe_min is not None or near_paired and abs(o['lateral_mm'])>1.9:
                    if not (near_paired or confirmed_near_side_probe(open_sample,o,lateral_mm=probe_lateral_limit)):
                        self.emit('warehouse_near_center_probe_disagreed',pose=q,
                                  lateral_delta_mm=round(abs(o['lateral_mm']-open_sample['lateral_mm']),3),
                                  depth_delta_mm=np.abs(np.subtract(o['depth_mm'],open_sample['depth_mm'])).tolist(),
                                  height_delta_mm=np.abs(np.subtract(o['height_mm'],open_sample['height_mm'])).tolist())
                        raise Stop('JAW_CENTER_NOT_VERIFIED','두 집게 폭의 영상에서 양쪽 접촉 위치가 일치하지 않았습니다.')
                    plan['warehouse_balance_proof']=True
                    self.emit('warehouse_near_center_contact_attempt',pose=q,depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],lateral_mm=round(o['lateral_mm'],2),
                              clearance_mm=round(o['open_clearance_mm'],2))
                    break
                trimmed_center=(adaptive and attempt>0 and previous_error is not None and
                                confirmed_middle_after_trim(open_sample,o))
                nominal=centered_for_lift(o,depth_limit_mm=PROBE_AIM_DEPTH_MM,height_limit_mm=PROBE_AIM_HEIGHT_MM)
                if nominal or trimmed_center or (retreat_attempted and confirmed_after_retreat(open_sample,o)):
                    if not nominal:
                        plan['warehouse_balance_proof']=True
                    if best_effort:
                        plan['warehouse_reach_limited_grip']=True
                    self.emit('warehouse_center_grip_verified',depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],lateral_mm=round(o['lateral_mm'],2),
                              verified_after_trim=trimmed_center)
                    break
                if (in_place_midface_probe and attempt==0 and self.held is None
                        and confirmed_center_band(open_sample,o)):
                    # Both apertures put both tips close enough to the face
                    # centers. Require a balanced proof lift rather than an
                    # optional arm correction to an ideal pose.
                    plan['warehouse_balance_proof']=True
                    self.emit('warehouse_in_place_midface_contact_verified',pose=q,depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],clearance_mm=round(o['open_clearance_mm'],2))
                    break
                if (allow_reachable_grip and attempt>0 and previous_error is not None and self.held is None
                        and confirmed_center_band(open_sample,o)):
                    plan['warehouse_balance_proof']=True
                    self.emit('warehouse_center_band_contact_attempt',pose=q,depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],face_error_mm=np.hypot(o['depth_mm'],o['height_mm']).tolist(),
                              clearance_mm=round(o['open_clearance_mm'],2))
                    break
                if (near_trim_reprobe and abs(q[3]-actual_probe)<=3
                        and confirmed_near_trim_contact(open_sample,o,lateral_mm=grip_lateral_limit)):
                    px,pz=tip(self.model,q[1:3])
                    if trim_radial[0]<=px<=trim_radial[1] and low+.6<=pz<=high:
                        plan['warehouse_balance_proof']=True
                        self.emit('warehouse_near_trim_rechecked_contact_attempt',pose=q,
                                  depth_mm=o['depth_mm'],height_mm=o['height_mm'],
                                  lateral_mm=o['lateral_mm'],clearance_mm=o['open_clearance_mm'])
                        break
                near_trim_reprobe=False
                contact_possible=allow_reachable_grip and reachable_side_grip(open_sample,o)
                # When both open tips are similarly high but still on the
                # side faces, do not make a far grip depend on a small coupled
                # descent. Keep asymmetric or lateral corrections in use.
                common_high=contact_possible and max(open_sample['height_mm'])<=-2.5
                if contact_possible and (best_effort or plan.get('far') and common_high):
                    plan['warehouse_reach_limited_grip']=True
                    plan['warehouse_balance_proof']=True
                    self.emit('warehouse_reach_limited_grip_verified',pose=q,
                              reason=limited_approach.code if limited_approach is not None else 'PAIRED_FACES_REACHABLE',
                              depth_mm=o['depth_mm'],height_mm=o['height_mm'],
                              lateral_mm=round(o['lateral_mm'],2),clearance_mm=round(o['open_clearance_mm'],2))
                    break
                paired_offset=(relative_rechecked and applied_offset is not None and open_sample is not None
                               and all(within_offset_grip_limits(v) for v in (open_sample,o)))
                if (allow_reachable_grip and (best_effort or paired_offset) and self.held is None
                        and confirmed_extended_grip_attempt(open_sample,o)):
                    if best_effort:
                        plan['warehouse_reach_limited_grip']=True
                    plan['warehouse_balance_proof']=True
                    self.emit('warehouse_extended_grip_attempt',pose=q,depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],face_error_mm=np.hypot(o['depth_mm'],o['height_mm']).tolist(),
                              open_clearance_mm=open_sample['open_clearance_mm'],
                              clearance_mm=round(o['open_clearance_mm'],2),paired_offset=paired_offset)
                    break
                marginal=(o['open_clearance_mm']<1.05 or abs(o['lateral_mm'])>1.5)
                if (adaptive and use_floor and marginal and side_limits and self.held is None and
                        confirmed_side_grip_attempt(open_sample,o,**side_limits)):
                    # This admits a guarded close, not a successful pickup.
                    # finish_pick still has to measure jaw contact and lift.
                    if best_effort:
                        plan['warehouse_reach_limited_grip']=True
                    plan['warehouse_balance_proof']=True
                    self.emit('warehouse_side_grip_attempt_allowed',pose=q,depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],lateral_mm=round(o['lateral_mm'],2),
                              clearance_mm=round(o['open_clearance_mm'],2))
                    break
                if adaptive and use_floor and self.held is None and confirmed_paired_probe_close(open_sample,o):
                    plan['warehouse_balance_proof']=True
                    self.emit('warehouse_paired_probe_close_allowed',pose=q,depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],lateral_mm=round(o['lateral_mm'],2),
                              yaw_deg=o['yaw_deg'],**probe_limits)
                    break
                # Only the paired check above can accept larger depth errors.
                # A single reading must not override conflicting measurements.
                if (central_in_both_views(open_sample,o) or
                        plan.get('far') and far_midface_contact(open_sample,o) or
                        not best_effort and adaptive and use_floor and self.held is None
                        and centered_for_lift(o,depth_limit_mm=GRIP_POSITION_LIMIT_MM)):
                    plan['warehouse_balance_proof']=True
                    if best_effort:
                        plan['warehouse_reach_limited_grip']=True
                    self.emit('warehouse_grip_recheck_accepted',pose=q,depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],yaw_deg=o['yaw_deg'],**probe_limits)
                    break
                if best_effort:
                    raise Stop('JAW_REACH_LIMITED','현재 자세에서 집게가 큐브 양쪽 면에 닿을 위치인지 확인하지 못했습니다.')
                # Correct only a visible, improving miss. A second trim is
                # allowed for servo under-travel, never on unchanged feedback.
                error=max(probe_position_error_ratio(o,depth_limit_mm=PROBE_AIM_DEPTH_MM,
                                                       height_limit_mm=PROBE_AIM_HEIGHT_MM),abs(o['lateral_mm'])/1.5)
                can_trim=(use_floor and self.held is None and
                          (attempt==0 or adaptive and attempt==1 and error<=previous_error-.15))
                if (plan.get('far') and adaptive and use_floor and self.held is None and attempt==1
                        and o.get('paired_aperture') and abs(dx)>=1. and abs(o['cx'])<.65
                        and max(map(abs,o['depth_mm']))<=3. and np.ptp(o['height_mm'])<=1.8):
                    # Depth is now centered. Elbow backlash can leave a common
                    # height error even though the previous depth trim succeeded.
                    can_trim=True
                trim=floor_contact_trim_for_lift(o) if can_trim else None
                if trim is None:
                    lateral=floor_lateral_trim_for_lift(o,open_sample) if use_floor and self.held is None else None
                    if lateral is not None:
                        raise JawLateralTrim(lateral)
                    if use_floor:
                        raise Stop('JAW_CENTER_NOT_VERIFIED','양쪽 옆면의 중앙과 높이를 맞추지 못해 들지 않았습니다.',
                                   details=dict(open_clearance_mm=open_sample.get('open_clearance_mm') if open_sample else None,
                                                open_min_mm=OPEN_SIDE_CLEARANCE_MM,trim_clearance_mm=o['open_clearance_mm'],
                                                trim_min_mm=CONTACT_TRIM_CLEARANCE_MM,depth_mm=o['depth_mm'],
                                                height_mm=o['height_mm'],lateral_mm=o['lateral_mm'],yaw_deg=o['yaw_deg'],
                                                **probe_limits))
                    raise Stop('JAW_3D_PROBE','좁힌 뒤 한쪽이라도 옆면 중앙에서 벗어나 집게를 닫지 않았습니다.')
                dx,dz=trim
                probe_x,probe_z=tip(self.model,q[1:3])
                tx,tz=probe_x+dx,probe_z+dz
                outside=not (trim_radial[0]<=tx<=trim_radial[1] and low+.6<=tz<=high)
                if (outside and near_trim_allowed and trim_radial[0]<=probe_x<=trim_radial[1]
                        and low+.6<=probe_z<=high and abs(q[3]-actual_probe)<=3
                        and confirmed_near_trim_contact(open_sample,o,lateral_mm=grip_lateral_limit)):
                    # The optional correction would leave the checked arm
                    # corridor. Keep the measured probe pose and require
                    # the normal contact checks and a balanced visual lift.
                    plan['warehouse_balance_proof']=True
                    self.emit('warehouse_near_trim_boundary_contact_attempt',pose=q,
                              requested_mm=[tx,tz],actual_mm=[probe_x,probe_z],
                              radial=trim_radial,vertical=(low+.6,high),depth_mm=o['depth_mm'],
                              height_mm=o['height_mm'],lateral_mm=o['lateral_mm'],
                              clearance_mm=o['open_clearance_mm'])
                    break
                if outside:
                    requested=(tx,tz)
                    bounded=(float(np.clip(tx,*trim_radial)),float(np.clip(tz,low+.6,high)))
                    if (not near_trim_allowed or not all(map(math.isfinite,requested))
                            or math.hypot(tx-bounded[0],tz-bounded[1])>1.25
                            or math.hypot(probe_x-bounded[0],probe_z-bounded[1])<.65):
                        raise Stop('JAW_3D_PROBE','중앙을 다시 맞출 목표가 확인된 팔 범위를 벗어났습니다.',
                                   details=dict(pose=q,requested_mm=requested,actual_mm=(probe_x,probe_z),
                                                radial=trim_radial,vertical=(low+.6,high)))
                    tx,tz=bounded
                    self.emit('warehouse_near_trim_target_bounded',pose=q,requested_mm=requested,
                              bounded_mm=bounded,radial=trim_radial,vertical=(low+.6,high))
                still=self.settle_open_probe(q)
                def opened_probe(a):
                    q=self.q()
                    if (max(abs(q[k]-still[k]) for k in (0,3,4))>2 or
                            np.linalg.norm(np.asarray(tip(self.model,q[1:3]))-
                                           tip(self.model,still[1:3]))>.9):
                        return None
                    return inspect(a)
                _,_,opened=self.stable(opened_probe,(1.85,1.85),timeout=2.8)
                q=self.guard(force=True)
                x,z=tip(self.model,q[1:3])
                sweep=abs((tx-x)*np.sin(np.deg2rad(opened['yaw_deg'])))
                if (opened['open_clearance_mm']<OPEN_SIDE_CLEARANCE_MM or
                        opened['open_clearance_mm']-sweep<CONTACT_TRIM_CLEARANCE_MM or not opened.get('floor_relative') or
                        not 465<=q[3]<=481 or max(abs(q[k]-still[k]) for k in (0,3,4))>2 or
                        np.linalg.norm(np.asarray((x,z))-tip(self.model,still[1:3]))>.9):
                    raise Stop('JAW_3D_PROBE','집게를 다시 연 뒤 작은 보정에 필요한 여유를 확인하지 못했습니다.')
                check_reopened_probe_error(opened)
                self.emit('warehouse_probe_trim',attempt=attempt+1,offset_mm=round(tx-x,2),height_mm=round(tz-z,2),
                          target_radial_mm=round(tx,2))
                goal=solve(self.model,tx,tz,q[1:3])
                if near_trim_allowed:
                    goal=closest_open_arm_goal(self.model,q[1:3],goal,(tx,tz),trim_radial,(low+.6,high),
                                               getattr(self,'bounds',{}))
                    if goal is None:
                        raise Stop('ARM_PATH','집게를 다시 맞출 때 팔 범위에 들어오는 관절 목표를 찾지 못했습니다.',
                                   details=dict(pose=q,requested_mm=(tx,tz),radial=trim_radial,vertical=(low+.6,high)))
                try:
                    self.arm(goal,trim_radial,(low,high+5.),
                             seat_precision=True,contact_precision=True,warehouse_midface_trim=adaptive and use_floor,
                             visual_replan=relative_rechecked)
                except Stop as e:
                    if e.code!='ARM_STALLED':
                        raise
                    actual=self.guard(force=True)
                    nx,nz=tip(self.model,actual[1:3])
                    if (near_trim_allowed and attempt<2 and trim_radial[0]<=nx<=trim_radial[1] and low+.6<=nz<=high
                            and max(abs(nx-tx),abs(nz-tz))<=GRIP_POSITION_LIMIT_MM
                            and max(abs(actual[j]-q[j]) for j in (0,3,4))<=2
                            and 465<=actual[3]<=481 and confirmed_near_trim_contact(open_sample,o,lateral_mm=grip_lateral_limit)):
                        self.emit('warehouse_near_trim_stationary_reprobe',pose=actual,
                                  target_mm=[tx,tz],actual_mm=[nx,nz])
                        gref=None
                        previous_error=error
                        near_trim_reprobe=True
                        continue
                    check_center=(adaptive and attempt<2 and dx>=-.6 and
                                  open_sample is not None and o.get('paired_aperture'))
                    if check_center or abs(nx-tx)>.65 or abs(nz-tz)>1.:
                        if not (adaptive and attempt<2 and opened['open_clearance_mm']>=1.35
                                and max(abs(nx-tx),abs(nz-tz))<=GRIP_POSITION_LIMIT_MM and
                                trim_radial[0]<=nx<=trim_radial[1] and low+.6<=nz<=high
                                and (dx<-.6 or check_center)):
                            raise
                        self.emit('warehouse_probe_trim_remeasure',target_mm=[tx,tz],actual_mm=[nx,nz])
                        if check_center:
                            gref=None
                            checked_open=self.recheck_trim_center(inspect,(tx,tz),trim_radial,(low+.6,high),q)
                retreat_attempted=retreat_attempted or dx<-.6
                gref=None
                previous_error=error
        except Stop:
            self.open_jaw()
            raise
        plan['contact_quality']=contact_quality(o)
        if o.get('ruler_height_control'):
            # The calibrated geometry authorizes a close, not a successful
            # pickup. Keep the short, balanced proof before transport.
            plan['warehouse_ruler_height_used']=True
            plan['warehouse_balance_proof']=True
        if o.get('jaw_linkage',{}).get('predicted_sides'):
            plan['warehouse_jaw_linkage_used']=True
            plan['warehouse_balance_proof']=True
        return tip(self.model,self.q()[1:3])

    def warehouse_pick_hover(self,pre,down,radial,vertical,down_radial,reference):
        """Resume the empty approach from a measured, verified near-hover pose."""
        start=self.guard(force=True)
        try:
            self.arm(pre,radial,vertical)
            return
        except Stop as error:
            if error.code not in ('ARM_STALLED','ARM_DEADLINE'):
                raise
            self.recheck_warehouse_pick_hover(start,pre,down,down_radial,reference,error)

    def recheck_warehouse_pick_hover(self,start,pre,down,down_radial,reference,error):
        q=self.guard(force=True)
        x,z=tip(self.model,q[1:3])
        px,pz=tip(self.model,pre)
        _,dz=tip(self.model,down)
        joint_error=max(abs(q[j]-pre[j-1]) for j in (1,2))
        height_difference=z-pz
        ordinary=(joint_error<=(10 if 174.<=px<=197. else 8) and abs(x-px)<=4.2
                  and -3.5<=height_difference<=2.2)
        # This is a stop above the cube with an empty gripper, not a grip
        # endpoint. If depth is already aligned, recheck the next descent
        # from that higher measured pose instead of insisting on both ticks.
        high_near_hover=(px<174. and joint_error<=12 and abs(x-px)<=2.5
                         and 0.<=height_difference<=4.)
        if not (self.region=='warehouse' and self.held is None and
                925<=q[0]<=984 and 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK and 611<=q[4]<=646 and
                abs(q[4]-reference.tilt)<=2 and max(abs(q[j]-start[j]) for j in (0,3,4))<=3 and
                (ordinary or high_near_hover) and down_radial[0]<=x<=down_radial[1] and
                51.<=z<=65. and z-dz>=12.):
            raise error
        for axes in arm_tick_path(q[1:3],down):
            try:
                rx,rz=tip(self.model,axes)
            except ValueError:
                raise error
            if not (down_radial[0]<=rx<=down_radial[1] and min(z,dz)-.5<=rz<=z+1.):
                raise error

        def same_cube(a):
            actual=self.q()
            if max(abs(v-g) for v,g in zip(actual,q))>2:
                return None
            match=reference.floor_match(a) or reference.floor_reacquire(a)
            if match is None:
                return None
            box,edge=match
            return dict(cx=box['cx'],bottom=box['bottom'],
                        stability_coordinates=[*edge[0],math.degrees(edge[1])])

        # The arm controller has already held both joints at their actual
        # positions. Require three fresh frames of the same floor cube.
        # The next descent still starts from live encoders and checks its path.
        self.measured_view('pick.hover_pose',same_cube,(.9,.9,1.6),timeout=2.8)
        self.emit('warehouse_hover_reverified',pose=q,goal=pre,
                  remaining_radial_mm=round(px-x,2),height_difference_mm=round(height_difference,2),
                  remaining_ticks=[g-v for v,g in zip(q[1:3],pre)],reason=error.code,
                  handoff='nominal' if ordinary else 'high_near_hover')

    def _centered_near_measure(self,radial,before,after,*,measured_lateral=None):
        from warehouse_midface import NEAR_PAIRED_LATERAL_MM, WAREHOUSE_PROBE_CENTER_X_MM, pick_reference_measurement
        old,old_yaw=before
        new,new_yaw=after
        yaw=float(np.degrees(new_yaw))
        shift=float(new[1]-old[1])
        axis=(self.warehouse_pick_axis(self.q()) if getattr(self,'use_warehouse_pick_pan',False)
              else WAREHOUSE_PROBE_CENTER_X_MM)
        lateral=float(new[0]+15.*np.sin(new_yaw)-axis)
        lateral_limit=self.p.get('warehouse_side_grip_attempt',{}).get('lateral_mm',NEAR_PAIRED_LATERAL_MM)
        measures=dict(lateral_mm=pick_reference_measurement(lateral if measured_lateral is None else measured_lateral,0.,lateral_limit),
                      yaw_deg=pick_reference_measurement(yaw,0.,vis.WAREHOUSE_CUBE_YAW_MAX_DEG),depth_mm=pick_reference_measurement(shift,0.,4.5),
                      yaw_change_deg=pick_reference_measurement(yaw,np.degrees(old_yaw),4.))
        exceeded={axis:measure for axis,measure in measures.items() if measure['excess']>0.}
        if exceeded:
            raise Stop('NEAR_GEOMETRY','차체를 맞춘 뒤 같은 큐브의 밑변과 양쪽 면 위치를 확인하지 못했습니다.',
                       details=dict(stop_condition='near_cube_geometry_outside_limit',exceeded=exceeded))
        (y0,x0),(y1,x1)=self.p['pickup_bands'][-2:]
        camera=self.cfg['camera']
        d0=vis.warehouse_point((331.,y0),camera)[1]
        d1=vis.warehouse_point((331.,y1),camera)[1]
        updated=float(radial-(x0-x1)*shift/(d1-d0))
        lo,hi=self.p['warehouse_near_min_radial_mm'],self.p['pick_radial_range_mm'][1]
        if not lo<=updated<=hi:
            raise Stop('OUT_OF_REACH_NEAR','차체 정렬 뒤 다시 잰 큐브 위치가 근거리 집기 범위를 벗어났습니다.',
                       details=dict(actual_radial_mm=updated,limit_radial_mm=[lo,hi],excess_mm=max(lo-updated,updated-hi)))
        return updated,yaw,abs(shift)

    def _plan_from_pick_view(self,source,target,**options):
        try:
            return Live.plan_pick(self,source,target,**options)
        except Stop as error:
            if (source!='warehouse' or error.code!='CUBE_FACE_UNALIGNED' or
                    getattr(error,'details',{}).get('yaw_deg','unknown') is not None or
                    not self.p.get('warehouse_use_metric_midface') or not hasattr(self,'read_pick_from_new_tilt')):
                raise
        # A missing top edge is not evidence that the cube has turned. Keep
        # the just-aligned box, not the one observed before the wheels moved.
        box=target['box']
        self.emit('warehouse_yaw_recheck_started',target_px=[box['cx'],box['bottom']],
                  reason='yaw_unavailable',tilt_tick=self.q()[4])
        measured,ref=self.read_pick_from_new_tilt(target,allow_turn=False,recheck_yaw=True)
        updated=dict(target,**measured)
        updated['metric_view_reference']=ref
        if 'near_tilt' not in box:
            updated.setdefault('metric_range_box',box)
            updated.setdefault('metric_range_tilt',measured['scan_origin_tilt'])
        # Recompute the reach once. Never recycle a near measurement from the old pitch.
        options.pop('near_measure',None)
        plan=Live.plan_pick(self,source,updated,**options)
        target.update(updated)
        plan.update(target=target,metric_midface_reference=ref)
        self.emit('warehouse_yaw_rechecked',tilt_tick=ref.tilt,yaw_deg=ref.fit['yaw_deg'],
                  floor_yaw_deg=float(np.degrees(ref.floor_edge[1])),radial_mm=plan['x'])
        return plan

    def _warehouse_grip_plan_from_floor_match(self,plan,ref,f,frame,match,tilt,*,before=None):
        target=plan['target']
        old,old_edge=(ref.box,ref.floor_edge) if before is None else before
        box,edge=match
        box=dict(box)
        if 'near_tilt' in target['box']:
            box['near_tilt']=tilt
        renewed=ref.with_floor_match(box,edge)
        updated=dict(target,box=box,frame=f,pic=frame,metric_view_reference=renewed)
        if 'metric_range_box' in target:
            # Translate the range measurement in its calibrated camera view.
            base=target['metric_range_box']
            previous_tilt=target.get('metric_range_tilt',tilt)
            old_px,new_px=vis.projected_tilt_pixels(np.float64([[old['cx'],old['bottom']],
                                      [box['cx'],box['bottom']]]),self.cfg['camera'],tilt,previous_tilt)
            updated['metric_range_box']=dict(base,cx=base['cx']+new_px[0]-old_px[0],
                                              bottom=base['bottom']+new_px[1]-old_px[1])
        near_measure=(self._centered_near_measure(plan['x'],old_edge,edge)
                      if 'near_tilt' in box and not plan.get('angled_grip') else None)
        # A new pitch measurement can replace the floor-only match.
        options={} if near_measure is None else dict(near_measure=near_measure)
        revised=self._plan_from_pick_view('warehouse',updated,**options)
        revised.setdefault('metric_midface_reference',renewed)
        if near_measure is not None:
            self.emit('warehouse_near_axis_reacquired',target_px=[box['cx'],box['bottom']],
                      radial_mm=round(near_measure[0],2),depth_shift_mm=round(near_measure[2],2))
        return revised

    def recheck_warehouse_pick_reference(self,plan,reference):
        from warehouse_midface import pick_reference_measurement
        rejected=[]
        pending=None
        last_frame=None
        floor=getattr(reference,'floor_edge',None) is not None
        for attempt in range(1,4):
            try:
                f,live=self.fresh()
            except Stop as error:
                if error.code!='STALE_CAMERA':
                    raise
                rejected.append(dict(attempt=attempt,reason='fresh_frame_unavailable',camera=getattr(error,'details',{})))
                pending=None
                continue
            last_frame=f
            q=self.q()
            check=dict(attempt=attempt,frame_id=f.get('frame_id') if f is not None else None,pose=q)
            tilt=pick_reference_measurement(q[4],reference.tilt,2)
            if tilt['excess']>0:
                rejected.append(dict(check,reason='camera_tilt_outside_reference',tilt_ticks=tilt))
                pending=None
                continue
            strict={}
            if reference.unchanged(live,diagnostics=strict):
                if rejected:
                    self.emit('warehouse_pick_reference_rechecked',**check,mode='same_position',prior_failures=rejected)
                return f,reference
            check.update(reason=strict.get('reason','same_cube_not_confirmed'),strict=strict)
            if floor and attempt>1:
                reread={}
                match=reference.floor_reacquire(live,diagnostics=reread)
                if match is None:
                    pending=None
                    check['reacquire']=reread
                else:
                    edge=match[1]
                    if pending is not None:
                        position=float(np.linalg.norm(edge[0]-pending[0]))
                        yaw=float(np.degrees(edge[1]-pending[1]))
                        repeat=dict(position_mm=pick_reference_measurement(position,0.,.9),
                                    yaw_deg=pick_reference_measurement(yaw,0.,1.6))
                        if all(m['excess']==0 for m in repeat.values()):
                            revised=self._warehouse_grip_plan_from_floor_match(plan,reference,f,live,match,q[4])
                            self.emit('warehouse_pick_reference_rechecked',**check,mode='replanned_floor',
                                      prior_radial_mm=plan['x'],radial_mm=revised['x'],
                                      measured_xy_mm=edge[0].tolist(),measured_yaw_deg=float(np.degrees(edge[1])),
                                      prior_failures=rejected)
                            plan.update(revised)
                            return revised['target'].get('frame',f),revised['metric_midface_reference']
                        check['reacquire']=dict(reason='fresh_cube_positions_disagree',**repeat)
                    else:
                        check['reacquire']=dict(reason='awaiting_second_floor_measurement',
                                                actual_measurements=1,required_measurements=2)
                    pending=edge
            rejected.append(check)
        last=rejected[-1]
        condition=last.get('reacquire',last)['reason']
        readings=last.get('reacquire') or last.get('strict') or last.get('tilt_ticks') or last.get('camera') or {}
        detail=dict(stop_condition=condition,measurements=readings,attempts=len(rejected),reference_box=reference.box,
                    reference_tilt_tick=reference.tilt,last_failure=last,frame_failures=rejected)
        if last_frame is not None:
            detail['evidence_frame_id']=last_frame.get('frame_id')
            detail['image']=self.capture('warehouse-pick-reference-rejected',last_frame)
        self.emit('warehouse_pick_reference_unresolved',**detail)
        raise Stop('JAW_CUBE_MOVED','새 영상에서 같은 큐브의 위치를 다시 확인하지 못했습니다.',details=detail)

    def check_angled_entry(self,reference):
        from warehouse_midface import angled_jaw_room
        q=self.guard(force=True)
        _,frame=self.fresh()
        diagnostic={}
        match=reference.floor_match(frame,diagnostics=diagnostic)
        if (match is None and self.at_warehouse_pick_pan(q[0]) and abs(q[4]-reference.tilt)<=2
                and self.held is None and self.empty_ready_at_height(q)):
            def remeasure(pic):
                if max(abs(a-b) for a,b in zip(self.q(),q))>2:
                    return None
                current=self.pick_floor_match(reference,pic,{})
                if current is not None:
                    box,edge=current
                    return dict(box=box,match=current,stability_coordinates=[*edge[0],math.degrees(edge[1])])
            try:
                _,frame,sample=self.measured_view('pick.angled_entry',remeasure,(.9,.9,1.6),
                                                   timeout=1.8,required_frames=2)
                match=sample['match']
                q=self.guard(force=True)
            except Stop as error:
                if error.code!='VISION_UNSTABLE':
                    raise
                diagnostic['recheck']=error.details
        if (match is None or not self.at_warehouse_pick_pan(q[0]) or abs(q[4]-reference.tilt)>2
                or self.held is not None or not self.empty_ready_at_height(q)):
            raise Stop('JAW_CUBE_MOVED','집게를 벌린 뒤 같은 큐브와 집기 자세를 확인하지 못했습니다.',
                       details=dict(phase='angled_entry',pose=q,vision=diagnostic,
                                    target_pan=self.p['warehouse_pick_pan'],target_tilt=reference.tilt))
        box,(front,bearing)=match
        offset=float(front[0]+15.*math.sin(bearing)-self.warehouse_pick_axis(q))
        top=(reference.fit['yaw_deg'] if reference.fit.get('green_outline')
             else vis.warehouse_yaw(frame,box,self.cfg['camera'],q[4]))
        room=None if top is None else angled_jaw_room(top,math.degrees(bearing),q[3],offset,
                    minimum_mm=self.p['warehouse_side_grip_attempt']['clearance_mm'])
        detail=dict(pose=q,top_deg=top,floor_deg=math.degrees(bearing),offset_mm=offset,
                    original_top_deg=reference.fit['yaw_deg'],agreement_limit_deg=4.,room=room)
        if reference.fit.get('green_outline'):
            detail.update(direction_source='green_outline',top_deg=None,original_top_deg=None,
                          reference_yaw_deg=reference.fit['yaw_deg'])
        # The projected diagonal is an estimate. Record the difference in
        # this frame without rejecting a previously verified approach.
        if room is not None:
            detail.update(cube_edge_mm=self.cfg['cube']['edge_mm'],
                          projected_shortfall_mm=max(0.,room['cube_span_mm']-room['gap_mm']))
        self.emit('warehouse_angled_entry',**detail)
        if room is None or abs(top-reference.fit['yaw_deg'])>4.:
            raise Stop('JAW_CUBE_MOVED','집기 직전 윗면과 밑변으로 같은 큐브 방향을 확인하지 못했습니다.',details=detail)
        return reference.with_floor_match(box,match[1])

    def calibrate_pick_approach(self,plan,reference):
        """Use the latest floor view after wheel alignment to plan the open approach."""
        if (not getattr(self,'use_warehouse_pick_pan',False) or self.held is not None
                or getattr(reference,'floor_edge',None) is None or plan.get('resume_far')):
            return
        pose=self.guard(force=True)
        frame=warehouse_pick_frame(self.p,pose)
        if (not frame or abs(pose[4]-reference.tilt)>2 or not self.empty_ready_at_height(pose)
                or not self.p.get('warehouse_use_metric_midface')):
            return
        front,yaw=reference.floor_edge
        half=self.cfg['cube']['edge_mm']/2.
        point=(front[0]+half*math.sin(yaw),front[1]-half*math.cos(yaw),86.81-half)
        lateral,radius,height=floor_center_in_arm(frame,point)
        old_x=plan['x']
        near='near_tilt' in plan['target']['box']
        lo=self.p['warehouse_near_min_radial_mm'] if near else 140.
        hi=199. if plan.get('far') else 176.
        # Preserve the independently checked hover corridor. A contradictory
        # floor fix is not authority to extend past its outer edge.
        if (not np.all(np.isfinite([lateral,radius,height])) or abs(radius-old_x)>8.
                or abs(lateral)>self.p['warehouse_open_approach_lateral_max_mm']):
            self.emit('warehouse_pick_frame_disagreement',pose=pose,nominal_mm=old_x,
                      radius_mm=radius,limit_mm=8.,lateral_mm=lateral)
            return
        x=max(lo,min(hi,old_x+float(np.clip(radius-old_x,-3.,3.))))
        # Stop above contact first. Never stack the old pixel-derived pad
        # offsets on the measured cube-to-encoder calibration.
        position=self.p.get('warehouse_cube_position_pick',{})
        use_position=position.get('enabled') and position['pan_tick']==frame['pan_tick']
        base_z=max(plan.get('warehouse_nominal_z',plan['z']),height)
        z=base_z+(position['pick_height_offset_mm'] if use_position else 0.)
        try:
            goals=[solve(self.model,x,h,pose[1:3]) for h in (base_z+20.,z,z+11.)]
            for goal in goals:
                gx,gz=tip(self.model,goal)
                if (abs(gx-x)>1. or not 31.<=gz<=110. or
                        any(not self.bounds[j][0]<=v<=self.bounds[j][1] for j,v in zip((2,3),goal))):
                    raise ValueError('joint or workspace bound')
        except ValueError:
            self.emit('warehouse_pick_frame_unreachable',pose=pose,target_mm=[x,z])
            return
        if use_position:
            contact=self.biased_cube_contact(plan,self.cube_position_target(x,base_z))
            plan['cube_position_pick']=dict(pose=tuple(pose),radius_mm=radius,target_mm=contact)
        else:
            contact=pick_pan_target(self.p,(radius,height))
        self.emit('warehouse_pick_frame_approach',pose=pose,nominal_mm=[old_x,plan['z']],
                  measured_mm=[lateral,radius,height],approach_mm=[x,z],goals=goals,
                  contact_target_mm=contact,pan_tick=frame['pan_tick'])
        plan.setdefault('warehouse_nominal_z',plan['z'])
        plan.update(x=x,z=z,poses=goals)

    def pick_floor_view(self,plan,phase):
        """Keep the original silhouette fast path, then use the calibrated edge."""
        target=plan['target']
        if plan['source']!='warehouse':
            return self.stable(lambda a:self.same_floor(a,target))
        ref=plan.get('metric_midface_reference') if plan.get('cube_position_pick') else None
        def observe(frame):
            box=self.same_floor(frame,target)
            if box is not None or ref is None:
                return box
            # The gripper can split the visible mask. Only a unique match
            # against the original calibrated floor edge may replace it.
            match=self.pick_floor_match(ref,frame,{})
            return match[0] if match is not None else None
        return self.measured_view('pick_px.'+phase,observe)

    def pick_floor_match(self,reference,frame,diagnostic):
        match=reference.floor_match(frame,diagnostics=diagnostic)
        if match is not None or diagnostic.get('reason')=='cube_candidates_ambiguous':
            return match
        reacquire=getattr(reference,'floor_reacquire',None)
        if reacquire is not None:
            retry={}
            match=reacquire(frame,diagnostics=retry)
            if match is None:
                diagnostic['reacquire']=retry
        return match

    def pick(self,plan):
        src=plan['source']
        plan.pop('cube_position_pick',None)
        if src=='warehouse' and self.p.get('warehouse_use_metric_midface',False):
            reference=plan.get('metric_midface_reference')
            if reference is None:
                reference=self.metric_grip_reference(plan['target'])
            else:
                f,reference=self.recheck_warehouse_pick_reference(plan,reference)
                edge=getattr(reference,'floor_edge',None)
                self.emit('warehouse_pick_anchor',box=reference.box,pose=self.q(),
                          floor_yaw_deg=None if edge is None else round(math.degrees(edge[1]),2),
                          image=self.capture('warehouse-pick-anchor',f))
            plan['metric_midface_reference']=reference
            self.calibrate_pick_approach(plan,reference)
            # Near views have their own range calibration. Never project
            # them through the 617..635 tilt model or extrapolate its offsets.
            if ('cube_position_pick' not in plan and 'near_tilt' in plan['target']['box']
                    and getattr(reference,'floor_edge',None) is not None
                    and self.p.get('warehouse_cube_position_pick',{}).get('enabled')
                    and getattr(self,'use_warehouse_pick_pan',False) and not plan.get('resume_far')):
                q=self.guard(force=True)
                if (self.at_warehouse_pick_pan(q[0]) and self.empty_ready_at_height(q)
                        and abs(q[4]-reference.tilt)<=2 and 636<=reference.tilt<=646):
                    base_z=plan.setdefault('warehouse_nominal_z',plan['z'])
                    contact=self.biased_cube_contact(plan,(plan['x'],base_z))
                    z=base_z+self.p['warehouse_cube_position_pick']['pick_height_offset_mm']
                    plan.update(z=z,poses=[plan['poses'][0],solve(self.model,plan['x'],z,q[1:3]),
                                           solve(self.model,plan['x'],z+11.,q[1:3])])
                    plan['cube_position_pick']=dict(pose=tuple(q),radius_mm=plan['x'],target_mm=contact)
            # Outside the camera calibration, keep the already aligned reach.
            # The contact curve uses arm coordinates, not a projected tip pair.
            if ('cube_position_pick' not in plan and not plan.get('resume_far')
                    and self.p.get('warehouse_cube_position_pick',{}).get('enabled')
                    and getattr(reference,'floor_edge',None) is not None):
                q=self.guard(force=True)
                if (self.at_warehouse_pick_pan(q[0]) and abs(q[4]-reference.tilt)<=2
                        and warehouse_pick_frame(self.p,q) is None):
                    radius=plan['x']
                    base_z=plan.get('warehouse_nominal_z',plan['z'])
                    base=((radius,base_z) if 'near_tilt' in plan['target']['box']
                          else self.cube_position_target(radius,base_z))
                    contact=self.biased_cube_contact(plan,base)
                    plan['cube_position_pick']=dict(pose=tuple(q),radius_mm=radius,target_mm=contact)
                    self.emit('warehouse_aligned_reach_used',pose=q,radius_mm=radius,
                              contact_target_mm=contact,reference_tilt=reference.tilt)
        tar,x,z=plan['target'],plan['x'],plan['z']
        if src=='warehouse' and plan.get('warehouse_wide_approach'):
            plan['warehouse_measured_open_tick']=self.open_warehouse_pick_wide()
            if plan.get('angled_grip'):
                plan['metric_midface_reference']=self.check_angled_entry(plan['metric_midface_reference'])
        else:
            self.open_jaw()
        box=tar['box']
        far=plan.get('far',False)
        near_floor=126. if 'near_tilt' in box else 0.
        tilt=box.get('near_tilt')
        baseline=self.near_floor_edge(tar['pic'],box,tilt) if tilt is not None else None
        if tilt is not None and baseline is None:
            raise Stop('NEAR_LOWER_EDGE','들기 전 큐브의 바닥 모서리를 기준으로 확인하지 못했습니다.')
        radial=(109.,max(167.,x+5.))
        vertical=(max(31.,z-2.7),WAREHOUSE_APPROACH_CEILING_MM if src=='warehouse' else 132.)
        pre,down,_=plan['poses']
        if plan.get('resume_far'):
            contact_z=plan.get('far_contact_z',38.)
            target_q=solve(self.model,x,contact_z,self.q()[1:3])
            ax,az=tip(self.model,self.q()[1:3])
            if not (abs(ax-x)<=2.4 and contact_z-3.<=az<=contact_z+2.8):
                self.arm(target_q,(176.,201.),(32.8,62.),seat_precision=True)
            else:
                self.emit('far_open_pose_within_mm',radial_mm=ax,height_mm=az)
        else:
            if tip(self.model,self.q()[1:3])[1]>90.:
                self.arm_at(min(x,150.),84.,radial,vertical,warehouse_approach_waypoint=src=='warehouse')
            if far:
                hover=solve(self.model,min(x,189.),72.,self.q()[1:3])
                self.arm(hover,(128.,max(198.,x+5.)),(57.,93.),empty_recovery=True,
                         warehouse_approach_waypoint=src=='warehouse')
            down_radial=(max(near_floor,x-12. if far else x-8.),x+6.)
            ref=plan.get('metric_midface_reference')
            floor_entry=(src=='warehouse' and not far and getattr(ref,'floor_edge',None) is not None)
            if floor_entry or (far and getattr(ref,'floor_edge',None) is not None):
                self.warehouse_pick_hover(pre,down,radial,vertical,down_radial,ref)
            else:
                self.arm(pre,radial,vertical,seat_precision=far)
            self.pick_floor_view(plan,'hover')
            # The far metric route can rebuild the floor/jaw observation from
            # the final view even when the raised view had no visible edge.
            # A bounded open-jaw handoff never bypasses the following vision checks.
            far_visual_entry=(far and src=='warehouse' and ref is not None and
                              getattr(self,'adaptive_warehouse_jaws',False) and
                              self.p.get('warehouse_use_metric_midface',False))
            try:
                self.arm(down,down_radial,vertical,seat_precision=far,warehouse_pick_descent=src=='warehouse' and not far,
                         floor_pick_entry=(floor_entry or far and getattr(ref,'floor_edge',None) is not None or far_visual_entry))
            except Stop as failure:
                # A short final approach can still hand off to the measured
                # cube plan. Never recover a transport or tracking fault here.
                if not plan.get('cube_position_pick') or failure.code not in ('ARM_STALLED','ARM_DEADLINE'):
                    raise
                self.freeze((2,3))
                self.emit('warehouse_approach_recheck',reason=failure.code,target_ticks=down)
        f,ground_frame,before=self.pick_floor_view(plan,'before_close')
        if (src=='warehouse' and tilt is None and getattr(self,'adaptive_warehouse_jaws',False)):
            pose=self.q()
            edge=self.near_floor_edge(ground_frame,before,pose[4])
            if edge is not None:
                baseline=dict(edge=edge,pan=pose[0],tilt=pose[4])
        if far and (abs(before['cx']-box['cx'])>4. or abs(before['bottom']-box['bottom'])>4.):
            if not plan.get('cube_position_pick'):
                raise Stop('FAR_CUBE_MOVED','창고 안쪽에서 집게를 닫기 전에 큐브 위치가 변했습니다.')
            # close_from_cube_position must verify the floor again before
            # trimming. Do not reject a changing silhouette a second time.
            self.emit('warehouse_far_floor_recheck',delta_px=[before['cx']-box['cx'],before['bottom']-box['bottom']])
        if far:
            self.emit('far_open_approach',pose=self.q(),image=self.capture('far-open',f))
        return self.finish_pick(plan,before,baseline)

    def cube_position_target(self,approach,height):
        """Absolute arm coordinates, not an increment from the last command.

        Rows are medians of the checked approach, actual reach minus approach
        and arm height at closing for verified lifts (bins split at 141, 147,
        153 mm). Height is in the arm model's frame, not ground clearance.
        """
        cfg=self.p['warehouse_cube_position_pick']
        lo,hi=cfg['approach_range_mm']
        if not lo<=approach<=hi:
            return approach,height
        distances,advance,heights=np.asarray(cfg['approach_forward_height_mm'],float).T
        return (approach+float(np.interp(approach,distances,advance)),
                float(np.interp(approach,distances,heights)))

    def biased_cube_contact(self,plan,base):
        """Apply the pad adjustment once, independently of the measured lift medians."""
        cfg=self.p['warehouse_cube_position_pick']
        bias=cfg['contact_bias_mm']
        outer=197.5 if plan.get('far') else 186.
        # Keep 1 mm above the ordinary open-arm floor when rounding to ticks.
        # Shift the calibrated endpoint after clipping, including targets at the old floor.
        return (min(outer,base[0]+bias['forward']),
                max(32.,base[1]-bias['down'])+cfg['pick_height_offset_mm'])

    def cube_position_observation(self,plan,reference,phase):
        """Recheck the same floor edge and the physical opening, without tip pixels."""
        from warehouse_midface import angled_jaw_room
        cfg=self.p['warehouse_cube_position_pick']
        anchor=plan['cube_position_pick']['pose']
        front,bearing=reference.floor_edge
        diagnostic={}
        def read(pic):
            diagnostic.clear()
            match=self.pick_floor_match(reference,pic,diagnostic)
            if match is None:
                return None
            _,(xy,yaw)=match
            pose=self.q()
            return dict(xy=xy,yaw=yaw,stability_coordinates=[*xy,math.degrees(yaw),*pose[1:3]])
        try:
            f,_,observed=self.measured_view('pick.contact',read,(.85,.85,1.25,2,2),timeout=2.5,required_frames=2,
                                     axes=('floor_x_mm','floor_y_mm','floor_yaw_deg','shoulder','elbow'))
        except Stop as failure:
            if failure.code!='VISION_UNSTABLE':
                raise
            raise Stop('JAW_CUBE_MOVED','집기 전 같은 큐브의 밑변 위치와 방향을 다시 확인하지 못했습니다.',
                       details=dict(phase=phase,vision=diagnostic,window=getattr(failure,'details',{}))) from failure
        q=tuple(self.guard(force=True))
        xy,yaw=observed['xy'],observed['yaw']
        half=self.cfg['cube']['edge_mm']/2.
        def center(pt,a):
            return np.asarray(pt)+half*np.array([math.sin(a),-math.cos(a)])
        current=center(xy,yaw)
        delta=current-center(front,bearing)
        shift=float(np.linalg.norm(delta))
        yaw_deg=math.degrees(yaw)
        yaw_delta=abs(math.degrees(yaw-bearing))
        lateral=float(current[0]-self.warehouse_pick_axis(anchor))
        side=self.p['warehouse_side_grip_attempt']
        room=angled_jaw_room(reference.fit['yaw_deg'] if plan.get('angled_grip') else yaw_deg,
                              yaw_deg,q[3],lateral,minimum_mm=side['clearance_mm'])
        pan_limit=self.p['warehouse_pick_frame']['pan_tolerance']
        checks=dict(pan_ticks=(abs(q[0]-cfg['pan_tick']),pan_limit),
                    pan_drift_ticks=(abs(q[0]-anchor[0]),pan_limit),tilt_ticks=(abs(q[4]-reference.tilt),2))
        # The new floor edge has already been matched in two stable frames.
        # Changes from the approach image guide the live trim, not a veto.
        changes=dict(cube_shift_mm=(shift,cfg['max_cube_shift_mm']),
                     yaw_change_deg=(yaw_delta,cfg['max_yaw_change_deg']))
        advisory={key:dict(actual=value,threshold=limit) for key,(value,limit) in changes.items()
                  if math.isfinite(value) and value>limit}
        # The pad margins are inferred from the image. Once the jaws are down
        # use the measured opening and actual contact, never the estimated fits flag.
        failed={key:dict(actual=value,maximum=limit) for key,(value,limit) in checks.items()
                if not math.isfinite(value) or value>limit}
        labels=dict(pan_ticks='회전축 목표 오차(눈금)',pan_drift_ticks='접근 중 회전축 변화(눈금)',
                    tilt_ticks='카메라 기울기 오차(눈금)')
        reasons=['%s %.3f, 상한 %.3f' % (labels[key],checks[key][0],checks[key][1])
                 for key in checks if key in failed]
        if not (math.isfinite(shift) and math.isfinite(yaw_delta)):
            failed['cube_measurement']='non_finite'
            reasons.append('큐브 위치 또는 방향 측정값이 유효하지 않습니다.')
        if not 465<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK:
            failed['opening']=dict(jaw_tick=q[3],range_ticks=[465,vis.WAREHOUSE_MAX_OPEN_TICK])
            reasons.append('집게 열림 %s눈금, 허용 465~%s눈금' % (q[3],vis.WAREHOUSE_MAX_OPEN_TICK))
        elif room is None:
            top=reference.fit['yaw_deg'] if plan.get('angled_grip') else yaw_deg
            failed['orientation']=dict(top_deg=top,floor_deg=yaw_deg,max_delta_deg=4.,max_abs_deg=43.)
            reasons.append('윗면 %.2f도, 밑변 %.2f도, 방향 차이 상한 4도, 각도 절댓값 상한 43도' % (top,yaw_deg))
        detail=dict(phase=phase,frame_id=f.get('frame_id'),pose=q,center_mm=current.tolist(),
                    cube_shift_mm=shift,yaw_deg=yaw_deg,yaw_change_deg=yaw_delta,
                    position_change_advisories=advisory,lateral_mm=lateral,room=room,failed_checks=failed,
                    anchor_pan_tick=anchor[0],target_pan_tick=cfg['pan_tick'],side_clearance_advisory=True)
        self.emit('warehouse_cube_position_checked',**detail)
        if failed:
            raise Stop('JAW_3D_ALIGNMENT','집기 전 확인 실패 — '+', '.join(reasons),
                       details=detail)
        # A cube shifted towards the camera needs less reach. Check the
        # remaining error against that cube, without accumulating corrections.
        return q,float(delta[1])

    def cube_position_drop_pair(self,q,goal,target,radial,vertical):
        """Lower the shoulder and extend the elbow together over a short, checked sweep."""
        s,e=q[1:3]
        x0,z0=tip(self.model,(s,e))
        if (not self.at_warehouse_pick_pan(q[0]) or not 466<=q[3]<=vis.WAREHOUSE_MAX_OPEN_TICK
                or z0-target[1]<=GRIP_TRIM_AIM_MM or abs(x0-target[0])>OPEN_TRIM_LIMITS_MM[0]
                or not all(WAREHOUSE_DESCENT_MIN_TICKS<=g-v for g,v in zip(goal,(s,e)))):
            return None
        # Bound each sweep, not the total distance to the cube. Replan the
        # remaining drop from the next measured pose.
        goal=(min(goal[0],s+12),min(goal[1],e+12))
        def clear(pair):
            if not all(self.bounds[j][0]<=v<=self.bounds[j][1] for j,v in zip((2,3),pair)):
                return False
            try:
                x,z=tip(self.model,pair)
            except ValueError:
                return False
            return radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1]
        # Either servo can finish first. A reachable diagonal alone is insufficient.
        candidates=[]
        for u in range(s+WAREHOUSE_DESCENT_MIN_TICKS,goal[0]+1):
            for v in range(e+WAREHOUSE_DESCENT_MIN_TICKS,goal[1]+1):
                if not clear((u,v)):
                    continue
                x,z=tip(self.model,(u,v))
                if (x<x0-.6 or abs(x-target[0])>OPEN_TRIM_LIMITS_MM[0]
                        or z<target[1]-.3 or z0-z<1.):
                    continue
                candidates.append((math.hypot(x-target[0],z-target[1]),(u,v)))
        for _,pair in sorted(candidates):
            if all(clear((a,b)) for a in range(s,pair[0]+1) for b in range(e,pair[1]+1)):
                return pair,clear
        return None

    def close_from_cube_position(self,plan,reference):
        """Settle open jaws on the cube target. The caller owns closure and lift proof."""
        if (self.held is not None or self.region!='warehouse' or plan['source']!='warehouse'
                or not self.p.get('warehouse_cube_position_pick',{}).get('enabled')):
            raise Stop('ARM_PATH','창고에서 열린 집게로 접근하는 단계가 아닙니다.')
        goal_mm=plan['cube_position_pick']['target_mm']
        near='near_tilt' in plan['target']['box']
        radial=(self.p['warehouse_near_min_radial_mm'] if near else max(133.,plan['x']-12.),
                min(197.5 if plan.get('far') else 186.,plan['x']+13.))
        vertical=(29. if near else 31.,62.)
        def actual(pose):
            point=self.measured_tip(pose[1:3])
            if not self.can_grasp(pose,radial,vertical):
                raise Stop('ARM_PATH','실제 집게 위치가 창고 접근 경로를 벗어났습니다.',
                           details=dict(pose=pose,actual_mm=point,radial_mm=radial,vertical_mm=vertical))
            return point
        q,shift_y=self.cube_position_observation(plan,reference,'before_contact_trim')
        stalled=None
        # Replan while the measured residual shrinks. Never accumulate the
        # contact bias, or keep pressing against a stalled arm.
        previous_goal=None
        attempt=0
        best_error=None
        while True:
            start=actual(q)
            target=(goal_mm[0]-shift_y,goal_mm[1])
            error=math.hypot(target[0]-start[0],target[1]-start[1])
            if best_error is not None and best_error-error<.65:
                break
            best_error=error
            attempt+=1
            if attempt>1:
                target=(max(start[0],target[0]),min(start[1],target[1]))
            remaining=(target[0]-start[0],start[1]-target[1])
            if not np.any(np.abs(remaining)>OPEN_TRIM_LIMITS_MM):
                break
            try:
                rounded=solve(self.model,*target,q[1:3])
                goal=closest_open_arm_goal(self.model,q[1:3],rounded,target,radial,vertical,
                                           self.bounds,refine=True,improve=True,exclude=(previous_goal,))
            except ValueError:
                goal=None
            if goal is None or max(abs(a-b) for a,b in zip(q[1:3],goal))<WAREHOUSE_DESCENT_MIN_TICKS:
                break
            paired=self.cube_position_drop_pair(q,goal,target,radial,vertical)
            options={}
            if paired is not None:
                goal,clear=paired
                options=dict(pad_trim=clear,finish_at_feedback=lambda p:
                             p[1]>=goal[0]-1 and p[2]>=goal[1]-1)
                self.emit('warehouse_cube_paired_drop',pose=q,target_ticks=goal,
                          planned_mm=tip(self.model,goal),target_mm=target,attempt=attempt)
            previous_goal=goal
            self.emit('warehouse_cube_position_trim',pose=q,target_ticks=goal,target_mm=target,
                      actual_mm=start,radial_mm=radial,vertical_mm=vertical,attempt=attempt,
                      remaining_forward_down_mm=remaining)
            try:
                self.arm(goal,radial,vertical,seat_precision=True,contact_precision=True,
                         warehouse_midface_trim=True,visual_replan=True,**options)
            except Stop as failure:
                condition=getattr(failure,'details',{}).get('stop_condition')
                path_blocked=(failure.code=='ARM_PATH' and condition in
                              ('pad_trim_sweep','arm_path_precheck'))
                if failure.code not in ('ARM_STALLED','ARM_DEADLINE') and not path_blocked:
                    raise
                stalled=failure.code
                self.freeze((2,3))
            q,shift_y=self.cube_position_observation(plan,reference,'before_close')
            if stalled:
                self.emit('warehouse_contact_trim_skipped',reason=stalled,condition=condition,
                          pose=q,actual_mm=actual(q),target_mm=target,attempt=attempt)
                break
            # A new image alone must not count as arm travel.
            if np.linalg.norm(remaining)-np.linalg.norm(np.subtract(actual(q),target))<.65:
                break
        point=actual(q)
        live_goal=(goal_mm[0]-shift_y,goal_mm[1])
        errors=np.abs(np.subtract(point,live_goal))
        detail=dict(pose=q,target_mm=goal_mm,actual_mm=point,error_mm=errors.tolist(),
                    live_target_mm=live_goal,bias_mm=self.p['warehouse_cube_position_pick']['contact_bias_mm'],
                    pick_height_offset_mm=self.p['warehouse_cube_position_pick']['pick_height_offset_mm'],
                    remaining_forward_down_mm=(live_goal[0]-point[0],point[1]-live_goal[1]),
                    trim_aim_mm=OPEN_TRIM_LIMITS_MM,stalled=stalled,reference_radius_mm=plan['cube_position_pick']['radius_mm'])
        # Depth/height guide the descent only. With the same cube, adequate
        # opening and a checked pose, let the jaws measure actual contact.
        detail['close_with_residual']=bool(np.any(errors>OPEN_TRIM_LIMITS_MM))
        self.emit('warehouse_cube_position_ready',**detail)
        plan['warehouse_width_contact']=True
        # No pad image was required. Keep the gentle descent for unknown contact quality.
        plan['contact_quality']=None
        return point

    def finish_pick(self,plan,before,baseline=None):
        src,tar,x,z=plan['source'],plan['target'],plan['x'],plan['z']
        box=tar['box']
        far=plan.get('far',False)
        tilt=box.get('near_tilt')
        near_floor=126. if tilt is not None else 0.
        vertical=(max(31.,z-2.7),132.)
        up=plan['poses'][2]
        if src=='warehouse':
            if plan.get('cube_position_pick'):
                x,z=self.close_from_cube_position(plan,plan['metric_midface_reference'])
            else:
                # pick() has already verified the same cube after descent.
                # Without a floor anchor, close here instead of probing or
                # advancing from an uncalibrated image of the jaws.
                pose=tuple(self.guard(force=True))
                x,z=tip(self.model,pose[1:3])
                near=tilt is not None
                radial=(max(126. if near else 109.,plan['x']-(12. if far else 8.)),
                        min(201. if far else 186.,plan['x']+6.))
                vertical=(29. if near else 31.,62.)
                if not self.can_grasp(pose,radial,vertical):
                    raise Stop('ARM_PATH','현재 집기 자세가 창고 접근 범위를 벗어났습니다.',
                               details=dict(pose=pose,actual_mm=[x,z],radial_mm=radial,vertical_mm=vertical,
                                            region=str(self.region),holding=self.held is not None))
                self.emit('warehouse_close_at_measured_pose',pose=pose,actual_mm=[x,z],
                          cube_px=[before.get('cx'),before.get('bottom')])
                plan['warehouse_width_contact']=True
                plan['contact_quality']=None
            min_z=27.2 if plan.get('floor_backed_middle') else (28.5 if tilt is not None else 31.)
            vertical=(max(min_z,z-3.2),132.)
            up=solve(self.model,x,z+11.,self.q()[1:3])
        width_contact=src=='warehouse' and plan.get('warehouse_width_contact',False)
        width_samples=deque(maxlen=WIDTH_CONTACT_SAMPLES)
        minimum_tick,maximum_tick=CUBE_CONTACT_TICKS
        recent=deque(maxlen=6)
        counts=dict(width_below=0,width_above=0,valid=0)
        streak=0
        best_streak=0
        total=0
        def contact(t,load):
            nonlocal streak,best_streak,total
            failures=[]
            for failed,key in ((t<minimum_tick,'width_below'),(t>maximum_tick,'width_above')):
                if failed:
                    failures.append(key)
                    counts[key]+=1
            total+=1
            if failures:
                width_samples.clear()
            else:
                width_samples.append(t)
            recent.append(dict(tick=t,load=load,failed_checks=failures))
            streak=0 if failures else streak+1
            best_streak=max(best_streak,streak)
            if not failures:
                counts['valid']+=1
            if width_contact:
                return len(width_samples)==WIDTH_CONTACT_SAMPLES and max(width_samples)-min(width_samples)<=1
            return not failures
        # The width criterion already checks its own consecutive samples.
        options={'confirm_samples':1} if width_contact else {}
        tick=self.jaw(392,contact,closing=True,**options)
        if tick is None:
            last=recent[-1] if recent else {}
            detail=dict(stop_condition='jaw_contact_samples_not_confirmed',goal=392,tick=last.get('tick'),
                        load=last.get('load'),last_failed_checks=last.get('failed_checks'),samples_read=total,
                        jaw_tick_limits=CUBE_CONTACT_TICKS,contact_criterion='stable_width',
                        width_samples=list(width_samples),
                        required_consecutive=WIDTH_CONTACT_SAMPLES,
                        longest_consecutive=best_streak,
                        timeout_s=JAW_CONTACT_TIMEOUT_S+FEEDBACK_GRACE_S,counts=counts,recent_samples=list(recent))
            self.emit('jaw_no_contact',**detail)
            raise NoLift('NO_CONTACT','30mm 큐브에 해당하는 집게 폭이 안정적으로 유지되지 않았습니다.',
                         details=detail)
        if src=='warehouse':
            self.emit('warehouse_width_contact_confirmed',jaw_tick=tick,jaw_tick_limits=CUBE_CONTACT_TICKS,
                      width_samples=list(width_samples),loads=[v['load'] for v in list(recent)[-WIDTH_CONTACT_SAMPLES:]])
        self.held={'tick':tick,'source':src,'contact':[x,z],'near_pick':tilt is not None,'far_pick':far,
                   'close_pose':self.q(),'close_confirmed':True}
        if src=='warehouse':
            quality=plan.get('contact_quality')
            self.held['contact_quality']=quality
            self.emit('warehouse_pick_contact_quality',quality=quality,preferred_mm=MIDFACE_PREFERENCE_MM,
                      gentle_seat=quality is None or quality['off_center'])
        if self.cancel.wait(PICK_GRIP_SETTLE_SECONDS):
            raise InterruptedError('집게가 안정되는 동안 정지 요청이 들어왔습니다.')
        self.emit('pick_grip_settled',pose=self.q(),settle_seconds=PICK_GRIP_SETTLE_SECONDS)
        outcome=None if plan.get('warehouse_small_span_probe') else self.prepare_warehouse_transport(plan)
        if outcome is not None:
            return outcome
        if far and plan.get('metric_midface_reference') is not None:
            # Closing can settle the cube on the floor. Measure its actual
            # bottom and the loaded arm pose at this instant for the lift.
            f,a,before=self.measured_view('pick_px.far_contact',lambda frame:self.same_floor(frame,tar),(2.5,2.5))
            actual=self.contact_hold(before)
            x,z=tip(self.model,actual[1:3])
            self.held['contact']=[x,z]
            edge=self.near_floor_edge(a,before,actual[4])
            baseline=dict(edge=edge,pan=actual[0],tilt=actual[4]) if edge is not None else None
            up=solve(self.model,x,min(z+15.,55.),actual[1:3])
            self.emit('far_grip_contact',pose=actual,contact_mm=[x,z],bottom_px=before['bottom'],
                      image=self.capture('far-contact',f))
        proof=self.proof_lift(plan,up,before,baseline,(max(near_floor,x-(5.5 if plan.get('far_retry') else 9.)),x+7.),vertical)
        if proof is not self.held or not self.held.get('lift_proven'):
            proof=self.verify_proof_lift(src,before,baseline,tilt)
        if (plan.get('warehouse_balance_proof') or plan.get('warehouse_reach_limited_grip')) and not proof.get('lift_balance_verified'):
            self.verify_warehouse_grip_balance(before)
        return proof

    def prepare_warehouse_transport(self,plan):
        # The single-cube transfer can keep lifting instead of running the
        # standalone short-rise test. Other workflows keep their own proof.
        return None

    def verify_warehouse_grip_balance(self,before,*,hold_check=None):
        """Only hand a relaxed grasp to transport after a stable short lift."""
        anchor=self.guard(force=True)
        hold_check=hold_check or self.check_hold
        hold_check()
        rejections={}
        def read(frame):
            q=hold_check()
            if not transport_pose_matches(anchor,q,rejections):
                return None
            boxes=[]
            rejected=[]
            for b in vis.red_boxes(frame):
                center_delta=b['cx']-before['cx']
                ratio=b['width']/before['width']
                rise=before['bottom']-b['bottom']
                failed={}
                if b['clipped']:
                    failed['cube_clipped']=True
                if abs(center_delta)>24.:
                    failed['center_offset']=dict(actual_px=center_delta,limit_px=24.)
                if not .69<=ratio<=1.32:
                    failed['width_ratio']=dict(actual=ratio,limits=(.69,1.32))
                if not 8.<=rise<=78.:
                    failed['bottom_rise']=dict(actual_px=rise,limits_px=(8.,78.))
                if failed:
                    if len(rejected)<8:
                        rejected.append(dict(cube_px=(b['cx'],b['bottom']),failed_checks=failed))
                else:
                    boxes.append(b)
            if len(boxes)!=1:
                return record_measurement_rejection(rejections,'cargo_lift_candidate_count',
                                                    matched_count=len(boxes),required=1,rejected_candidates=rejected)
            edge=measured_transport_edge(frame,rejections,box=boxes[0])
            if edge is not None:
                return dict(edge,stability_coordinates=[edge['cx'],edge['bottom'],edge['tilt']])
            return None
        try:
            f,_,edge=self.stable(read,(3.,3.,2.),timeout=3.,axes=TRANSPORT_VIEW_AXES)
        except Stop as error:
            if error.code!='VISION_UNSTABLE':
                raise
            raise self.cargo_vision_stop('warehouse_grip_balance',error,rejections) from error
        self.held['transport_grip_view']=dict(edge=edge,pose=anchor)
        self.emit('warehouse_grip_balance_verified',pose=anchor,tilt_deg=round(edge['tilt'],2),
                  image=self.capture('balanced-proof-lift',f))

    def proof_lift(self,plan,up,before,baseline,radial,vertical):
        self.arm(up,radial,vertical,gripped=True,
                 far_proof=plan.get('far',False),seat_precision=plan.get('far_retry',False))

    def contact_hold(self,before):
        return self.check_hold()

    def verify_proof_lift(self,src,before,baseline=None,tilt=None,*,fixed_view=None,hold_check=None,require_metric=False):
        heights=[]
        metric=[]
        frames=[]
        spatial=[]
        wide_proof=False
        for _ in range(3):
            q=hold_check() if hold_check is not None else self.contact_hold(before)
            f,a=self.fresh()
            if fixed_view is not None and (abs(q[0]-fixed_view[0])>1 or abs(q[4]-fixed_view[1])>1):
                raise Stop('LIFT_UNCERTAIN','접촉 때와 카메라 방향이 달라 큐브의 상승량을 비교할 수 없습니다.')
            if tilt is not None:
                found=self.near_lift_measure(a,before,baseline,tilt)
                if found is None:
                    raise Stop('LIFT_UNCERTAIN','가까운 큐브의 들린 높이를 확인하지 못했습니다.')
                heights.append(found['rise_px']);metric.append(found['rise_mm'])
                frames.append(f)
                continue
            lateral=24 if src=='warehouse' and getattr(self,'adaptive_warehouse_jaws',False) else 18
            max_rise_px=65. if src=='warehouse' and self.held.get('firm_proof_target') and isinstance(baseline,dict) else 47.
            choices=[v for v in vis.red_boxes(a) if abs(v['cx']-before['cx'])<=lateral
                     and .69<=v['width']/before['width']<=1.32 and
                     before['bottom']-max_rise_px<=v['bottom']<=before['bottom']+7]
            if src!='warehouse':
                # At shelf pickup the lower support can merge with the target.
                # Verify the held upper component independently in that case.
                v=vis.cargo(a,False)
                choices=[v] if v and v['bottom']<=before['bottom']-8 else []
            if len(choices)!=1:
                raise Stop('LIFT_UNCERTAIN','들기 후 큐브 위치가 불확실해서 자동 재시도하지 않습니다.')
            heights.append(before['bottom']-choices[0]['bottom'])
            wide_proof=wide_proof or heights[-1]>47.
            if isinstance(baseline,dict) and abs(q[0]-baseline['pan'])<=2 and abs(q[4]-baseline['tilt'])<=1:
                edge=self.near_floor_edge(a,choices[0],q[4])
                if edge is not None and max(edge[4],baseline['edge'][4])<=2.8:
                    rise=edge[3]-baseline['edge'][3]
                    arm_rise=tip(self.model,q[1:3])[1]-self.held['contact'][1]
                    if 7.<=rise<=18. and abs(arm_rise-rise)<=(3.5 if require_metric else 3.):
                        spatial.append(rise)
            frames.append(f)
        metric_proof=len(spatial)==3 and np.ptp(spatial)<=2.
        if self.held.get('far_pick'):
            self.emit('far_lift_measurement',pose=q,rise_px=heights,floor_rise_mm=spatial,
                      image=self.capture('far-after-lift',frames[-1]))
        if fixed_view is not None and np.ptp(heights)>4.:
            raise Stop('LIFT_UNCERTAIN','연속 영상에서 큐브가 들린 위치를 안정적으로 유지하지 못했습니다.')
        if (require_metric or wide_proof) and not (metric_proof or len(metric)==3 and min(metric)>=7. and max(metric)<=18.
                                   and np.ptp(metric)<=2. and
                                   abs(tip(self.model,q[1:3])[1]-self.held['contact'][1]-np.median(metric))<=3.):
            raise Stop('LIFT_UNCERTAIN','낮은 집게 출력에서 영상과 관절값이 같은 상승량을 보여주지 못했습니다.')
        if min(heights)<9. and not metric_proof:
            if metric and max(metric)>=4.:
                raise Stop('LIFT_UNCERTAIN','큐브가 바닥에 남았는지 확인하지 못했습니다.')
            raise NoLift('NO_VISUAL_LIFT','짧은 상승에서 큐브가 바닥과 떨어지지 않았습니다.')
        if metric and (min(metric)<7. or max(metric)>23.):
            raise Stop('LIFT_UNCERTAIN','근거리 큐브의 실제 상승량이 영상과 일치하지 않습니다.')
        proof=self.capture('pick-{}'.format(self.sequence),frames[-1])
        self.held['lift_proven']=True
        lifted_box=found if tilt is not None else choices[0]
        if isinstance(a,np.ndarray) and a.ndim==3 and all(k in lifted_box for k in ('x','y','width','height')):
            edge=vis.transport_cube_edge(a,lifted_box)
            if edge is not None:
                self.held['transport_grip_view']=dict(edge=edge,pose=q)
        self.emit('lift_verified',source=src,rise_px=round(float(np.median(heights)),1),
                  rise_mm=round(float(np.median(spatial or metric)),1) if metric_proof or metric else None,image=proof)
        return self.held

    def pick_far_after_stop(self,checkpoint):
        def observe(a):
            b=[v for v in vis.red_boxes(a) if not v['clipped'] and vis.warehouse_pick_centered(v['cx']) and
               abs(v['bottom']-checkpoint['bottom'])<=4 and 74<=v['width']<=103]
            return b[0] if len(b)==1 else None
        f,a,box=self.stable(observe,timeout=5.)
        x=checkpoint['radial'];q=self.q()
        yaw=vis.warehouse_yaw(a,box,self.cfg['camera'],q[4])
        if yaw is None or abs(yaw)>vis.WAREHOUSE_CUBE_YAW_MAX_DEG:
            raise Stop('CUBE_FACE_UNALIGNED','창고 안쪽 큐브 양옆을 잡을 방향이 아닙니다.')
        poses=[solve(self.model,x,h,q[1:3]) for h in (55.5,38.,48.5)]
        self.emit('far_approach_resumed',radial_mm=x,pose=q)
        return self.pick(dict(source='warehouse',target=dict(box=box,frame=f,pic=a),x=x,z=38.,
                              poses=poses,far=True,resume_far=True,midface_yaw=yaw))

    def retry_far_after_stop(self,checkpoint):
        original=cv2.imread(str(checkpoint['photo']))
        before=vis.cargo(original,False) if original is not None else None
        if before is None:raise Stop('RESUME_LOG','첫 집기 직전 큐브 사진이 없습니다.')
        q=self.check_hold();tilt=q[4]
        floor=self.near_floor_edge(original,before,tilt)
        if floor is None:raise Stop('FAR_FLOOR','첫 집기 전 바닥 기준선을 읽지 못했습니다.')
        def supported(a):
            self.check_hold()
            b=vis.cargo(a,False)
            if b is None or not (abs(b['cx']-before['cx'])<=13 and abs(b['bottom']-before['bottom'])<=10):
                return None
            edge=self.near_floor_edge(a,b,tilt)
            if edge is None or abs(edge[3]-floor[3])>5.5:return None
            return b
        _,_,at=self.stable(supported,timeout=6.)
        self.open_jaw()
        f,a,b=self.stable(lambda a:self.same_floor(a,dict(box=at)),timeout=6.)
        x=far_pick_reach(self.p,b,self.cfg['camera'],tilt)+1.2
        if not 181.<=x<=196.:
            raise Stop('OUT_OF_REACH','확인된 창고 안쪽 재시도 경로 밖입니다.')
        yaw=vis.warehouse_yaw(a,b,self.cfg['camera'],tilt)
        if yaw is None or abs(yaw)>vis.WAREHOUSE_CUBE_YAW_MAX_DEG:
            raise Stop('CUBE_FACE_UNALIGNED','재시도 위치에서 양옆 평면을 확인하지 못했습니다.')
        self.emit('far_retry_started',radial_mm=x,previous_depth=checkpoint['radial'])
        poses=[solve(self.model,x,h,self.q()[1:3]) for h in (55.5,35.5,55.5)]
        return self.pick(dict(source='warehouse',target=dict(box=b,frame=f,pic=a),x=x,z=35.5,
                              poses=poses,far=True,resume_far=True,far_retry=True,far_contact_z=35.5,midface_yaw=yaw))

    def resume_far_lifted(self,q,checkpoint):
        x,z=tip(self.model,q[1:3]);ax=checkpoint['radial']
        if not (960<=q[0]<=975 and 612<=q[4]<=626 and 180.<=x<=198. and 47.<=z<=63. and
                abs(x-ax)<=5. and 396<=q[3]<=409 and self.bus.read2(4,42)==392 and
                max(abs(a-b) for a,b in zip(q[1:3],checkpoint['pose']))<=6):
            raise Stop('RESUME_POSE','멀리 있는 큐브가 들린 자세와 맞지 않습니다.')
        self.held=dict(tick=q[3],source='warehouse',far_pick=True,contact=[ax,35.5])
        self.guard(force=True)
        reference=cv2.imread(str(checkpoint['photo']));before=vis.cargo(reference,False) if reference is not None else None
        if before is None:raise Stop('RESUME_LOG','재시도 직전 큐브 사진이 없습니다.')
        def observe(a):
            self.check_hold()
            b=vis.cargo(a,False)
            if (b is not None and not b['clipped'] and abs(b['cx']-before['cx'])<=15. and
                    16<=before['bottom']-b['bottom']<=49 and .77<=b['width']/before['width']<=1.25):
                return b
        f,_,b=self.stable(observe,timeout=6.)
        self.emit('lift_verified',source='warehouse',rise_px=before['bottom']-b['bottom'],
                  image=self.capture('far-lift-resumed',f))

    def resume_far_retracted(self,q,checkpoint):
        x,z=tip(self.model,q[1:3]);ax=checkpoint['radial']
        if not (960<=q[0]<=975 and 612<=q[4]<=626 and 142.<=x<=167. and 62.<=z<=79. and
                396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','큐브를 당겨 올리다 멈춘 창고 자세와 일치하지 않습니다.')
        self.guard(force=True)
        self.held=dict(tick=q[3],source='warehouse',far_pick=True,contact=[ax,35.5])
        reference=cv2.imread(str(checkpoint['photo']));before=vis.cargo(reference,False) if reference is not None else None
        if before is None:raise Stop('RESUME_LOG','들어 올린 마지막 큐브의 사진이 없습니다.')
        def observe(a):
            self.check_hold()
            b=vis.cargo(a,False)
            if (b is not None and not b['clipped'] and abs(b['cx']-before['cx'])<=29. and
                    1.08<=b['width']/before['width']<=1.68):return b
        f,_,_=self.stable(observe,timeout=5.)
        self.emit('far_retracted_verified',pose=q,image=self.capture('far-retracted',f))

    def resume_third_bay(self,q,checkpoint):
        saved=self.p['single_cube_recipes']['1:2']['approved_reference']
        if not (abs(q[0]-saved['camera_pan_tick'])<=6 and abs(q[4]-self.p['marker_tilt'])<=6 and
                at_travel_height(*q[1:3]) and 396<=q[3]<=409 and self.bus.read2(4,42)==392):
            raise Stop('RESUME_POSE','3층 큐브를 든 채 1번 적재 구역 앞에 있는 자세가 아닙니다.')
        self.region=Slot(1,3)
        self.held=dict(tick=q[3],source='warehouse',far_pick=True,contact=[checkpoint['radial'],35.5])
        self.guard(force=True)
        def paired(a):
            self.check_hold()
            if vis.cargo(a,True) is None:return None
            marks,lanes=vis.slot_lanes(a)
            lane=marks.get(1)
            # An already stacked red column below the left guide also
            # recognizes the bay if the held cube covers the square.
            support=[b for b in vis.red_boxes(a) if 179<=b['y']<=261 and 284<=b['cx']<=374 and b['height']>=92]
            if lane is not None and not 276<=lane['x']<=384:return None
            return support[0] if len(support)==1 else None
        f,_,_=self.stable(paired,timeout=6.)
        self.emit('stack3_bay_resumed',image=self.capture('stack3-bay-resumed',f))
        self.axis(5,self.p['floor_tilt'],True)

    def leave_failed_pick(self,plan):
        # Do not release/retry unless the same cube has been seen back on its
        # original support. A lost/slipped cube with unknown position stops.
        self.stable(lambda a:self.same_floor(a,plan['target']),(4.,4.))
        self.open_jaw()
        if plan.get('far'):
            self.to_high(startup=True)
        else:
            self.to_high()

    def raise_for_transport(self,hold):
        if self.single_cube_recipe is not None:
            q=self.q()
            x,z=tip(self.model,q[1:3])
            if hold.get('far_pick') and x>179. and z<83.:
                self.check_hold()
                high=solve(self.model,174.,85.,q[1:3])
                self.arm(high,(158.,205.),(max(38.,min(52.,z-4.)),107.),True,
                         warehouse_raise=True,before_travel_height=True)
            elif 925<=q[0]<=975 and 143.<=x<=186. and 41.<=z<80.:
                self.check_hold()
                high=solve(self.model,min(157.,max(143.,x-1.)),87.,q[1:3])
                self.arm(high,(124. if x<155. else 141.,190.),(max(38.,min(58.,z-5.)),104.),
                         True,warehouse_raise=True,before_travel_height=True)
        self.to_high(hold)
        self.axis(5,self.p['marker_tilt'],True)
        self.confirm_transport_height(hold)
        hold.pop('transport_edge',None)
        if self.single_cube_recipe is not None:
            self.emit('transport_height_verified',pose=self.q())

    def confirm_transport_height(self,hold):
        self.ensure_visible(True)

    def placement_observation(self,slot,a,level):
        if not self.confirm_pad(slot,a,allow_unknown=self.single_cube_recipe is not None):
            return None
        b=vis.cargo(a,False)
        if b is None:
            return None
        if level==2:
            b=self.upper_box(a,slot)
            if b is None:
                return None
        try:
            o=self.last_pad.front(a,b)
        except ValueError:
            return None
        return dict(o,cx=o['x'],box=b)

    def upper_box(self,a,slot):
        # When red silhouettes meet, use the next lower support as a static
        # background mask. A merged red body alone is not proof of seating.
        if not hasattr(self,'layer_base'):
            return None
        base=self.layer_base
        h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
        red=((h<11)|(h>=171))&(s>105)&(v>57)
        hb,sb,vb=cv2.split(cv2.cvtColor(base,cv2.COLOR_BGR2HSV))
        clear=~(((hb<11)|(hb>=171))&(sb>99)&(vb>53))
        delta=np.linalg.norm(a.astype(np.float32)-base.astype(np.float32),axis=2)
        keep=red & (clear | (delta>18.))
        support=self.layer_support
        keep[int(support['bottom']-30):]=False
        crop=np.zeros_like(a)
        crop[keep]=a[keep]
        rows=[b for b in vis.red_boxes(crop) if abs(b['cx']-support['cx'])<21]
        return min(rows,key=lambda b:b['y']) if len(rows)==1 else None

    def place(self,dest,hold):
        if dest=='warehouse':
            return self.place_return(hold)
        if self.single_cube_recipe is not None:
            if self.single_cube_recipe.get('mode')=='stack_third':
                from stack_zone1_third import place_third
                return place_third(self,dest,self.single_cube_recipe)
            if self.single_cube_recipe.get('mode')=='stack':
                from stack_zone1 import place_stack
                return place_stack(self,dest,self.single_cube_recipe)
            return self.place_taught_cube(dest,hold,self.single_cube_recipe)
        p=self.profile(dest)
        self.check_hold()
        _,base=self.fresh()
        resuming_floor=self.resume_hover_pending and dest==Slot(1,1)
        if resuming_floor:
            # The known held cube can overlap the slot in this late view.
            # Confirm plate continuity, then use its pre-descent empty image.
            self.confirm_pad(dest,base)
        support=self.slot_box(self.pad_reference if resuming_floor else base,dest,
                              allow_absent=True,level_check=False)
        if dest.level==1 and support is not None:
            raise Stop('BAY_OCCUPIED','적재하려는 바닥이 비어 있지 않습니다.')
        if dest.level==2:
            if support is None:
                raise Stop('NO_SUPPORT','2층을 받칠 첫 큐브가 보이지 않습니다.')
            self.layer_base=base.copy()
            self.layer_support=support
        target=tuple(p['floor'] if dest.level==1 else p['upper'])
        x,z=tip(self.model,target)
        now=self.q()
        rx,rz=tip(self.model,now[1:3])
        at_resume_hover=(resuming_floor and x-7.<=rx<=x+9. and max(35.7,z-6.2)<=rz<=z+22.)
        self.resume_hover_pending=False
        if not at_resume_hover:
            if self.travel_ready(now,self.held is not None):
                # At floor tilt the high-held cube is above the image. Observe
                # it at marker tilt during the first descent, then return to
                # the measured floor tilt before approaching the seat.
                self.axis(5,self.p['marker_tilt'],True)
                self.ensure_visible(True)
            self.arm_at(min(x,150.),84.,(106.,172.),(75.,132.),True)
            self.axis(5,self.p['floor_tilt'],True)
            _,floor_frame=self.fresh()
            self.confirm_pad(dest,floor_frame)
            self.arm_at(x-1.,z+18.,(128.,x+5.),(z+12.,91.),True)
        if dest==ZONE2_FLOOR:
            return self.finish_zone2_floor()
        contact=lambda a:self.placement_observation(dest,a,dest.level)
        goal_height=30.*(dest.level-1)
        goal_x=p['standing'][0]+self.pad_shift[0] if dest.level==1 else support['cx']
        wanted_front=p['front_depth_mm']
        if dest.level==2:
            measured=self.last_pad.front(base,support)
            wanted_front=measured['xy'][1]
        settled=None
        inset_used=False
        for k in range(8):
            f,a,v=self.stable(contact,(3.8,4.))
            depth=v['xy'][1]-wanted_front
            gap=v['height']-p['pad_zero_mm']-goal_height
            row_limit=p['lip_y']+self.pad_shift[1]-5.
            if abs(v['cx']-goal_x)>11. or depth<-9. or depth>12.:
                raise Stop('PLACE_ALIGNMENT','집게와 놓을 위치의 중심이 맞지 않습니다.')
            rx,rz=tip(self.model,self.q()[1:3])
            if (dest==Slot(1,1) and not inset_used and 5.2<=gap<8. and 4.7<depth<=9.
                    and rz>=37.5 and rx<x+3.):
                nx=x+5.8
                nz=max(40.,rz+.75)
                self.emit('seat_inset_above_lip',dest=dest,forward_mm=round(nx-rx,1),
                          gap_mm=round(gap,1))
                self.arm_seat_at(nx,nz,(x-8.,x+9.),(max(35.4,rz-2.),z+12.))
                inset_used=True
                continue
            if (dest==Slot(1,1) and not inset_used and 8.<=gap<=15. and -2.<=depth<=9.
                    and z+1.5<=rz<=z+8. and rx<x+3.):
                # From the verified raised pose, move inward while retaining
                # clearance. Combining the axes avoids a tiny isolated elbow
                # command that does not overcome servo friction.
                nx=x+6.1
                nz=max(z-2.7,rz-6.0)
                self.emit('seat_inset_approach',dest=dest,forward_mm=round(nx-rx,1),
                          remaining_z_mm=round(nz,1))
                self.arm_seat_at(nx,nz,(x-8.,x+9.),(z-4.,z+12.))
                inset_used=True
                continue
            if (dest==Slot(1,1) and -1.0<=gap<=4.2 and
                    (4.7<depth<=9. or (v['bottom']>row_limit and 1.5<depth<=9.))):
                if inset_used:
                    raise Stop('FRONT_LIP','한 번 안쪽으로 보정한 뒤에도 앞 턱을 넘겼는지 확인되지 않았습니다.')
                rx,rz=tip(self.model,self.q()[1:3])
                nx=min(x+6.5,max(x+5.2,rx+float(np.clip(depth*.65,2.4,6.7))))
                if not x-5.<=rx<nx<=x+7.:
                    raise Stop('PLACE_CORRIDOR','안쪽 보정에 필요한 거리 여유를 확인하지 못했습니다.')
                clearance=max(z+4.5,rz+9.5)
                allowed=(x-8.,x+8.)
                height=(35.4,z+12.)
                self.emit('seat_inset',dest=dest,forward_mm=round(nx-rx,1),
                          rise_mm=round(clearance-rz,1))
                initial=solve(self.model,rx,clearance,self.q()[1:3])
                self.arm(initial,(x-8.,min(160.,x+12.)),height,True,seat_raise=True)
                _,a2,v2=self.stable(contact,(3.8,4.))
                if v2['height']-p['pad_zero_mm']<4.3:
                    raise Stop('FRONT_LIP','안쪽으로 옮기기 전에 큐브와 턱의 여유를 확인하지 못했습니다.')
                self.arm_seat_at(nx,max(z-2.7,clearance-7.),(x-8.,x+9.),(z-4.,z+12.))
                inset_used=True
                continue
            if -1.8<=gap<=4.2 and abs(depth)<=4.7:
                if dest.level==1 and v['bottom']>row_limit:
                    raise Stop('FRONT_LIP','큐브 앞모서리가 앞 턱을 넘었는지 확인되지 않았습니다.')
                yaw=self.last_pad.yaw(a,v['box'])
                if yaw is None and dest.level==1:
                    yaw=self.last_pad.upright_edge_yaw(a,v['box'])
                if yaw is None or abs(yaw)>6.:
                    raise Stop('PLACE_YAW','큐브 면이 뒤벽과 평행한지 확인하지 못했습니다.')
                settled=(f,v,yaw)
                break
            if gap<-1.8 or gap>37:
                raise Stop('PLACE_HEIGHT','큐브와 받침 사이 높이가 검증된 범위를 벗어났습니다.')
            rx,rz=tip(self.model,self.q()[1:3])
            nx,nz,window=placement_step(dest,(x,z),(rx,rz),depth,gap)
            self.emit('seat_approach',dest=dest,gap_mm=round(gap,1),
                      front_delta_mm=round(depth,1),target_z_mm=round(nz,1))
            if dest==Slot(1,1) and gap<=9.:
                self.arm_seat_at(nx,nz,(x-10.,x+8.),window)
            else:
                self.arm_at(nx,nz,(x-10.,x+8.),window,True)
        if settled is None:
            raise Stop('PLACE_NOT_SEATED','제한된 하강 안에서 놓을 위치를 확인하지 못했습니다.')
        f,before,yaw=settled
        self.emit('seat_verified',dest=dest,depth_mm=round(before['xy'][1],1),
                  yaw_deg=round(yaw,1),gap_mm=round(before['height']-p['pad_zero_mm']-goal_height,1))
        actual=tip(self.model,self.q()[1:3])
        # After release, verify the stationary polygon and the layer count
        # independently of the held-cube measurement.
        after=self.release_and_clear(dest,goal_x,p,support)
        self.placements[(dest.zone,dest.level)]={'contact':actual,**after}
        return after

    def finish_zone2_floor(self):
        dest=ZONE2_FLOOR
        p=self.profile(dest)
        target=tip(self.model,p['floor'])
        goal_x=p['standing'][0]+self.pad_shift[0]
        wanted_front=zone2_floor_depth(p)
        for _ in range(12):
            observations=[]
            def measure(a):
                o=self.placement_observation(dest,a,1)
                if o is None:
                    observations.clear()
                    return None
                pose=self.last_pad.front_face_pose(a,o['box'])
                observations[:]=observations[-4:]+[(o,pose)]
                return o if len(observations)==5 else None
            f,_,v=self.stable(measure,(3.8,4.))
            depth=float(np.median([o['xy'][1] for o,_ in observations]))-wanted_front
            gap=float(np.median([o['height'] for o,_ in observations]))-p['pad_zero_mm']
            fits=[pose for _,pose in observations if zone2_level_face(pose)]
            pose=None
            if len(fits)>=3:
                pose=dict(yaw_deg=float(np.median([r['yaw_deg'] for r in fits])),
                          tilt_deg=max(r['tilt_deg'] for r in fits),
                          rear_clearance_mm=float(np.median([r['rear_clearance_mm'] for r in fits])))
            rx,rz=tip(self.model,self.q()[1:3])
            if abs(v['cx']-goal_x)>11. or not -9.<=depth<=12.:
                raise Stop('PLACE_ALIGNMENT','집게와 놓을 위치의 중심이 맞지 않습니다.')
            if not -1.8<=gap<=37.:
                raise Stop('PLACE_HEIGHT','2번 바닥까지 남은 높이가 검증 범위를 벗어났습니다.')
            if gap<=2.5 and abs(depth)<=ZONE2_DEPTH_TOL:
                if v['bottom']>p['lip_y']+self.pad_shift[1]-5.:
                    raise Stop('FRONT_LIP','큐브가 2번 앞 턱을 넘었는지 확인하지 못했습니다.')
                if pose is None:
                    raise Stop('ZONE2_LEVEL','큐브가 반듯한지 확인되지 않아 집게를 열지 않았습니다.')
                if len(fits)<4 or sum(r['rear_clearance_mm']>=ZONE2_WALL_MIN for r in fits)<4:
                    raise Stop('ZONE2_WALL','2번 뒤벽과의 여유가 여러 영상에서 확인되지 않아 멈췄습니다.')
                self.emit('seat_verified',dest=dest,depth_mm=round(wanted_front+depth,1),
                          yaw_deg=round(pose['yaw_deg'],1),gap_mm=round(gap,1),
                          rear_clearance_mm=round(pose['rear_clearance_mm'],1),
                          image=self.capture('zone2-before-open',f))
                after=self.release_and_clear(dest,goal_x,p,None)
                self.placements[(dest.zone,dest.level)]={'contact':(rx,rz),**after}
                return after
            nx,nz,window=zone2_floor_step(target,(rx,rz),depth,gap,pose)
            self.emit('seat_approach',dest=dest,gap_mm=round(gap,1),front_delta_mm=round(depth,1),
                      face=pose,goal_mm=[round(nx,1),round(nz,1)])
            reach=(target[0]-10.5,target[0]+7.)
            if nx<rx and nz>rz:
                start=self.q()[1:3]
                self.arm(solve(self.model,nx,nz,start),(reach[0],rx+.6),
                         (max(35.4,rz-2.4),window[1]),True,seat_raise=True,seat_precision=True)
            elif gap<=9. or nx!=rx:
                self.arm_seat_at(nx,nz,reach,window)
            else:
                self.arm_at(nx,nz,reach,window,True)
            after=tip(self.model,self.q()[1:3])
            if math.hypot(after[0]-rx,after[1]-rz)<.65:
                raise Stop('ZONE2_NO_PROGRESS','작은 보정 뒤 팔이 실제로 움직이지 않아 멈췄습니다.')
        raise Stop('PLACE_NOT_SEATED','제한된 하강 안에서 놓을 위치를 확인하지 못했습니다.')

    def place_taught_cube(self,slot,hold,recipe):
        """Follow one measured route. Vision confirms the pad and the release."""
        p=self.profile(slot)
        self.check_hold()
        _,empty=self.fresh()
        self.confirm_pad(slot,empty)
        resume=self.resume_hover_pending
        self.resume_hover_pending=False
        if self.slot_box(self.pad_reference if resume else empty,slot,allow_absent=True,
                         level_check=False) is not None:
            raise Stop('BAY_OCCUPIED','1번 바닥이 비어 있지 않습니다.')
        x=float(recipe['radial_mm'])
        high,pre=recipe['hover_z_mm']
        lane=(x-10.,x+4.)
        if not resume:
            self.axis(5,self.p['marker_tilt'],True)
            self.ensure_visible(True)
            self.arm_at(x,high,(106.,173.),(76.,132.),True)
            self.axis(5,self.p['floor_tilt'],True)
            _,a=self.fresh()
            self.confirm_pad(slot,a)
            self.arm_at(x,pre,lane,(53.,93.),True)
        goal_x=p['standing'][0]+self.pad_shift[0]
        lip=p['lip_y']+self.pad_shift[1]
        seat=None
        heights=recipe['landing_z_mm']
        if resume:
            _,z0=tip(self.model,self.q()[1:3])
            heights=[None]+[z for z in heights if z<z0-.8]
        for z in heights:
            if z is not None:
                self.arm_at(x,z,lane,(36.,65.),True)
            f,a,v=self.stable(lambda img:self.placement_observation(slot,img,slot.level))
            gap=v['height']-p['pad_zero_mm']
            depth=v['xy'][1]-p['front_depth_mm']
            self.emit('fixed_landing_check',slot=slot,z_mm=z,gap_mm=round(gap,1),
                      front_delta_mm=round(depth,1))
            if abs(v['cx']-goal_x)>10. or not -9.<=depth<=8. or gap< -2.:
                raise Stop('PLACE_ALIGNMENT','큐브가 저장한 1번 바닥 경로와 맞지 않습니다.')
            if gap>2.4:
                continue
            if abs(depth)>6. or v['bottom']>lip-5.:
                raise Stop('FRONT_LIP','큐브가 앞 턱을 넘겨 충분히 안쪽에 있지 않습니다.')
            yaw=self.last_pad.yaw(a,v['box'])
            if yaw is None:
                yaw=self.last_pad.upright_edge_yaw(a,v['box'])
            if yaw is None or abs(yaw)>6.:
                raise Stop('PLACE_YAW','집게를 열기 전에 큐브 방향이 평행한지 확인하지 못했습니다.')
            seat=(yaw,gap)
            break
        if seat is None:
            raise Stop('PLACE_NOT_SEATED','저장한 경로 끝에서 바닥 접촉 높이를 확인하지 못했습니다.')
        self.emit('seat_verified',dest=slot,yaw_deg=round(seat[0],1),gap_mm=round(seat[1],1))
        q=self.q()
        result=self.release_and_clear(slot,goal_x,p,None)
        self.placements[(slot.zone,slot.level)]={'contact':tip(self.model,q[1:3]),**result}
        return result

    def finish_taught_release(self,slot):
        p=self.profile(slot)
        goal_x=p['standing'][0]+self.pad_shift[0]
        def dropped(a):
            v=self.placement_observation(slot,a,1)
            return v if (v is not None and -5.<=v['height']-p['pad_zero_mm']<=2.4 and
                         abs(v['cx']-goal_x)<=9. and
                         v['bottom']<=p['lip_y']+self.pad_shift[1]-3.) else None
        _,_,before=self.stable(dropped,timeout=8.)
        self.emit('resting_before_clearance',slot=slot)
        self.resume_release_pending=False
        return self.release_and_clear(slot,goal_x,p,None,released_box=before['box'])

    def release_and_clear(self,slot,x,p,support,released_box=None):
        candidate=released_box
        already_open=released_box is not None
        stages=((434,424),(478,466)) if already_open else ((411,405),(434,424),(478,466))
        for goal,threshold in stages:
            skip=already_open and self.q()[3]>=threshold
            if not skip and self.jaw(goal,lambda tick,load:tick>=threshold) is None:
                raise Stop('RELEASE_JAW','놓기 중 집게 폭을 확인하지 못했습니다.')
            self.held=None
            def measure(a):
                if not self.confirm_pad(slot,a,allow_unknown=self.single_cube_recipe is not None):
                    return None
                b=self.slot_box(a,slot,allow_absent=True)
                if b is None or abs(b['cx']-x)>(9. if already_open else 8.) or b['bottom']>p['lip_y']+self.pad_shift[1]-3.:
                    return None
                if slot.level==2 and abs(b['bottom']-support['bottom'])>4.:
                    return None
                return b
            f,_,b=self.stable(measure,timeout=8. if self.single_cube_recipe is not None else 3.7)
            if candidate is not None and max(abs(b[k]-candidate[k]) for k in ('cx','bottom'))>4.:
                raise Stop('SLID_ON_RELEASE','집게를 여는 동안 큐브가 밀렸습니다.')
            candidate=b
        if self.single_cube_recipe is not None and slot==Slot(1,1):
            q=self.guard(force=True)
            x0,z0=tip(self.model,q[1:3])
            if not (q[3]>=466 and abs(q[0]-p['pan'])<=5 and
                    abs(q[4]-self.p['floor_tilt'])<=5 and 137.<=x0<=163. and 36.<=z0<=91.):
                raise Stop('ARM_PATH','빈 집게가 1번 적재 후 상승 경로에 있지 않습니다.')
            self.emit('released_verified',slot=slot,center_px=[candidate['cx'],candidate['bottom']])
            if z0<84.:
                self.arm(solve(self.model,min(x0,155.),86.,q[1:3]),(128.,169.),
                         (max(35.5,z0-2.),104.),empty_recovery=True)
            self.to_high(startup=True)
        else:
            self.to_high()
        f,a,after=self.stable(measure,timeout=8. if self.single_cube_recipe is not None else 3.7)
        if max(abs(after[k]-candidate[k]) for k in ('cx','bottom'))>4.:
            raise Stop('SLID_ON_WITHDRAW','팔을 뗄 때 큐브 위치가 바뀌었습니다.')
        evidence=self.capture('zone{}-layer{}'.format(slot.zone,slot.level),f)
        yaw=self.last_pad.yaw(a,after) if slot.level==1 else None
        if yaw is None and slot.level==1:
            yaw=self.last_pad.upright_edge_yaw(a,after)
        if slot.level==1 and (yaw is None or abs(yaw)>6.):
            self.emit('released_unverified',dest=slot,image=evidence)
            raise Stop('FINAL_YAW','놓은 후 큐브가 벽과 평행한지는 확인되지 않았습니다.')
        return dict(image=evidence,center_px=[round(after['cx'],1),after['bottom']],
                    wall_yaw_deg=None if yaw is None else round(yaw,1))

    def place_return(self,hold):
        # A return landing location is chosen from a visibly empty 30 mm
        # footprint, rather than reusing the original three pickup locations.
        from warehouse_return_vision import fit_cube_bottom
        self.check_hold()
        camera=self.cfg['camera']
        previous=None
        sign=None
        yy=None
        for _ in range(8):
            def read(a):
                g=vis.warehouse(a,self.wref)
                return None if g is None or not g[2] else dict(cx=float(np.mean(g[0][:,0])),
                                      bottom=float(np.mean(g[0][:,1])),geom=g)
            _,a,v=self.stable(read,(4.,4.))
            (l,r),side,_=v['geom']
            if previous is not None and not 1.4<=(v['cx']-previous)*sign<=52.:
                raise Stop('RETURN_TRACKING','빈 공간을 찾는 중 창고 테두리가 예상대로 움직이지 않았습니다.')
            stationary=[b for b in vis.warehouse_objects(a,v['geom']) if b['y']>105]
            measured=[vis.warehouse_point((b['cx'],b['bottom']),camera) for b in stationary]
            for pixel in (299,273,249):
                edges=np.array([l[0],r[0]])+(pixel-np.array([l[1],r[1]]))*side[:,0]/side[:,1]
                point=vis.warehouse_point((331,pixel),camera)
                if (edges[0]+72<331<edges[1]-72 and pixel>max(l[1],r[1])+95 and
                        all(np.linalg.norm(point-ob)>45. for ob in measured)):
                    yy=pixel
                    break
            if yy is not None:
                break
            # Move only with the tape measured and with proven carry height.
            # A full or partly occluded return area is not an invitation to
            # search past the station bounds.
            if sign is None:
                sign=1 if v['cx']<337. else -1
            if not 210.<=v['cx']<=441.:
                break
            previous=v['cx']
            self.pulse(sign,21.,False,holding=True)
        if yy is None:
            raise Stop('RETURN_FLOOR_OCCUPIED','창고에서 기존 큐브와 45mm 이상 떨어진 빈 위치를 확인하지 못했습니다.')
        x=pick_reach(self.p,dict(clipped=False,bottom=yy))
        self.arm_at(min(x,150.),83.,(106.,max(170.,x+7.)),(73.,132.),True)
        self.arm_at(x,50.,(x-14.,x+8.),(43.,87.),True)
        for _ in range(7):
            f,a=self.fresh()
            rows=fit_cube_bottom(a,self.cfg['camera'],331,self.q()[4])
            rows=[q for q in rows if abs(q[0]-331)<=12 and q[5]<=3.5]
            if len(rows)!=1:
                raise Stop('RETURN_CUBE_UNKNOWN','창고 바로 위 큐브 밑면을 확인하지 못했습니다.')
            obs=rows[0]
            dz=obs[4]-6.43
            if -1.1<=dz<=3.3 and abs(obs[1]-yy)<=13.:
                break
            if not 0<dz<31.:
                raise Stop('RETURN_HEIGHT','창고 내려놓기 높이가 확인 범위를 벗어났습니다.')
            rx,rz=tip(self.model,self.q()[1:3])
            self.arm_at(rx,rz-min(6.,max(1.,dz-2.)),(x-7.,x+8.),(31.,55.),True)
        else:
            raise Stop('RETURN_NOT_SEATED','창고 바닥 위치까지 확인하지 못했습니다.')
        self.open_jaw()
        self.to_high()
        def observe(a):
            rows=[b for b in self.warehouse_sample(a,full=True)
                  if abs(b['cx']-331)<=16 and abs(b['bottom']-yy)<=16]
            return rows[0] if len(rows)==1 else None
        f,_,b=self.stable(observe)
        self.returns+=1
        return dict(image=self.capture('returned-{}'.format(self.returns),f),
                    center_px=[b['cx'],b['bottom']])
