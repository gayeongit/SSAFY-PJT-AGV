"""Bounded visual range correction; durations are not odometry measurements."""
import math


DEFAULTS = dict(enabled=True, speed=.22, yaw_speed=.30, yaw_pulse_s=.16, move_pulse_s=.12,
                yaw_pulse_max_s=.5, move_pulse_max_s=.45,
                max_steps=30, max_yaw_s=3.2, max_move_s=4.0,
                align_deg=10, target_min_mm=145, target_max_mm=200,
                detect_max_mm=350)


def next_motion(reach, bearing, settings):
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (reach,bearing)):
        raise RuntimeError("거리 또는 물체 방향을 확인하지 못했습니다")
    if not 80 <= reach <= settings['detect_max_mm']:
        raise RuntimeError("차체 거리 보정 범위 밖입니다")
    speed=settings['speed']
    forward=reach*math.cos(math.radians(bearing))
    lateral=abs(reach*math.sin(math.radians(bearing)))
    facing=1 if forward>=0 else -1
    if reach>settings['target_max_mm']:
        goal=settings['target_max_mm']
        if lateral>=goal or abs(forward)<5:
            raise RuntimeError("물체가 옆에 있어 전후진만으로 팔 도달 범위에 들어갈 수 없습니다")
        # Distance to travel along the vehicle axis; no chassis yaw command.
        error=abs(forward)-math.sqrt(max(0,goal*goal-lateral*lateral))
        sign=facing
    elif reach<settings['target_min_mm']:
        goal=settings['target_min_mm']
        error=math.sqrt(max(0,goal*goal-lateral*lateral))-abs(forward)
        sign=-facing
    else:
        return None
    rate=settings.get('move_mm_per_s')
    if rate:
        # 11/16: one computed move from the measured speed; re-measuring corrects slip
        duration=max(settings['move_pulse_s'],min(error/float(rate),settings['max_move_s']))
    else:
        ratio=min(1.,error/60.)
        duration=settings['move_pulse_s']+(settings['move_pulse_max_s']-settings['move_pulse_s'])*ratio
    return 'move',sign*speed,sign*speed,duration


def return_commands(history):
    return [(-left,-right,duration) for left,right,duration in reversed(history)]


def eligible_cube(candidate, scan):
    """Never recover shape/ROI failures during aiming; only range may be retried."""
    if candidate.get('ok') and not candidate.get('why'):
        return True
    if candidate.get('why')!='far' or candidate.get('dist') is None:
        return False
    reach=scan['cam_fwd_mm']+candidate['dist']+scan['cube_mm']/2.
    expected=scan['cube_px_150']*150./max(reach,1)
    return bool(80<=reach<=DEFAULTS['detect_max_mm'] and
                .5*expected<=candidate['w']<=2*expected)


def same_road_pose(reference,current):
    """Require matched floor features, not just a visually similar straight line."""
    import cv2
    import numpy as np
    h,w=reference.shape[:2]
    mask=np.zeros((h,w),np.uint8)
    mask[int(h*.4):int(h*.88),:]=255
    orb=cv2.ORB_create(nfeatures=1000,edgeThreshold=10,fastThreshold=10)
    a,da=orb.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),mask)
    b,db=orb.detectAndCompute(cv2.cvtColor(current,cv2.COLOR_BGR2GRAY),mask)
    if da is None or db is None or len(da)<12 or len(db)<12:
        return False,dict(reason='바닥 특징점 부족')
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
    good=[p[0] for p in pairs if len(p)==2 and p[0].distance<.7*p[1].distance]
    if len(good)<12:
        return False,dict(reason='복귀 영상 대응점 부족',matches=len(good))
    src=np.float32([a[m.queryIdx].pt for m in good])
    dst=np.float32([b[m.trainIdx].pt for m in good])
    matrix,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2)
    if matrix is None or inliers is None:
        return False,dict(reason='복귀 위치 계산 실패')
    count=int(inliers.sum())
    spread=np.ptp(src[inliers.ravel().astype(bool)],axis=0)
    angle=math.degrees(math.atan2(matrix[1,0],matrix[0,0]))
    scale=math.hypot(matrix[0,0],matrix[1,0])
    shift=float(np.linalg.norm(matrix[:,2]))
    ok=(count>=12 and count>=len(good)*.65 and spread[0]>=w*.25 and
        spread[1]>=h*.15 and abs(angle)<=4 and .97<=scale<=1.03 and shift<=8)
    return bool(ok),dict(matches=len(good),inliers=count,angle=round(angle,2),
                         scale=round(scale,3),shift_px=round(shift,2))


def scan_order(heading, scan):
    """11/17: one-way loop -> cubes sit on the loop's outer side. Look there first
    (clockwise: left, counterclockwise: right); other sides only if nothing found."""
    first=(scan.get("first_side") or {}).get(heading) or ("left_deg" if heading=="clockwise" else "right_deg")
    return [first]+[s for s in ("center_deg","left_deg","right_deg") if s!=first]
