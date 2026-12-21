"""Tilt clearance for the empty arm during warehouse preparation."""
from camera_motion import NEUTRAL_TILT, TOLERANCE as CAMERA_TOLERANCE
from loading_mission import Stop


def clear_startup_camera(robot,end,radial,vertical,path_mm):
    """Resolve a camera-clipped empty travel goal before latching the fixed axes."""
    q=robot.q()
    if q[4]>=NEUTRAL_TILT or robot.empty_ready_at_height(q):
        return
    from arm_limits import clip_arm_goal

    def blocked(p):
        # The other axis may arrive first. Check both orders with the
        # installed driver, including the final shoulder/elbow corner.
        for axis,other in ((2,3),(3,2)):
            for adjacent in (p[other-1],end[other-2]):
                goal=end[axis-2]
                result=clip_arm_goal(axis,p[axis-1],goal,adjacent,p[4])
                if result[0]!=goal and result[1]=='camera':
                    return dict(axis=axis,goal=goal,allowed=result[0],adjacent=adjacent)
        return None

    conflict=blocked(q)
    if not conflict:
        return
    # An invalid route must still fail the usual precheck without motion.
    try:
        for x,z in path_mm(q[1:3],end):
            if not (radial[0]<=x<=radial[1] and vertical[0]<=z<=vertical[1]):
                return
    except ValueError:
        return
    target=NEUTRAL_TILT+2*CAMERA_TOLERANCE
    robot.emit('startup_camera_clearance_requested',pose=q,target=end,conflict=conflict,
              tilt_goal=target,tilt_min=NEUTRAL_TILT)
    robot.axis(5,target)
    actual=robot.guard(force=True)
    drift=max(abs(a-b) for a,b in zip(actual[:4],q[:4]))
    if drift>3:
        raise Stop('ARM_TRACKING','카메라 간섭 해소 중 고정 축이 {}눈금 변했습니다. 상한 3눈금.'.format(drift),
                   details=dict(stop_condition='startup_clearance_pose_drift',pose=actual,start=q,
                                drift_ticks=drift,limit_ticks=3))
    remaining=blocked(actual)
    if actual[4]<NEUTRAL_TILT or remaining:
        raise Stop('WAREHOUSE_CAMERA_STALLED',
                   '준비 자세의 카메라 간섭이 남았습니다. 기울기 {}눈금, 하한 {}눈금, 목표 {}눈금.'.format(
                       actual[4],NEUTRAL_TILT,target),
                   details=dict(stop_condition='startup_camera_clearance',pose=actual,target=end,
                                tilt_goal=target,tilt_min=NEUTRAL_TILT,conflict=remaining))
    robot.emit('startup_camera_clearance_verified',pose=actual,target=end,tilt_min=NEUTRAL_TILT)
