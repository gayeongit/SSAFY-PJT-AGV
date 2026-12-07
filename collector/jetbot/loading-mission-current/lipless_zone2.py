"""Geometry for zone 2 after the floor lip was removed."""
import cv2
import numpy as np

from loading_vision import Pad, red_boxes, register, top_face


# Eight intersections of the three 30 mm openings drawn on the rear wall.
# The bottom two points are the wall/floor contact, not a raised lip.
WALL_PIXELS = [[289.5,10.2],[379.3,11.8],[290.3,94.9],[373.8,97.1],
               [290.7,171.3],[368.2,174.3],[291.2,235.8],[361.8,239.2]]
WALL_BANKS = (((34,78,50,40),(55,155,50,40),(48,188,50,40),
               (84,77,86,62),(102,149,84,70)),
              ((574,123,49,49),(566,192,46,48),(518,59,44,39),(548,252,52,52)))


def project_floor(camera, wall_pixels=WALL_PIXELS):
    """Fit the wall plane, then project a 30 mm floor square at its base."""
    k=np.asarray(camera['intrinsics'],float)
    d=np.asarray(camera['distortion'],float)
    uv=np.asarray(wall_pixels,float)
    world=np.float64([[x,0,-z] for z in (90,60,30,0) for x in (-15,15)])
    ok,r,t=cv2.solvePnP(world,uv,k,d,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or t.ravel()[2]<=50.:
        raise ValueError('2번 구역의 뒷벽 위치를 확인하지 못했습니다.')

    def project(points):
        return cv2.projectPoints(np.asarray(points,float),r,t,k,d)[0].reshape(-1,2)

    rms=float(np.sqrt(np.mean(np.sum((project(world)-uv)**2,axis=1))))
    if rms>2.5:
        raise ValueError('2번 벽 기준점들이 한 평면에 맞지 않습니다.')
    return project([[-15,0,0],[15,0,0],[15,30,0],[-15,30,0]]),rms


def wall_shift(reference, current, radius=15, agreement=3.):
    """Compare both sides of the wall, outside the fingers and red cube."""
    # The board's right edge is outside the gripper shadow but near the frame
    # edge, so its search uses a smaller window after marker alignment.
    deltas=[register(reference,current,group,min(radius,15) if i else radius)
            for i,group in enumerate(WALL_BANKS)]
    if any(d is None for d in deltas) or np.max(np.abs(deltas[0]-deltas[1]))>agreement:
        return None
    return np.mean(deltas,axis=0)


def patch_motion(before, after, box):
    """Measure texture movement without using the gripper or red outline."""
    old=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY)
    new=cv2.cvtColor(after,cv2.COLOR_BGR2GRAY)
    x0,y0,x1,y1=map(int,box)
    mask=np.zeros_like(old)
    mask[y0:y1,x0:x1]=255
    pts=cv2.goodFeaturesToTrack(old,80,.02,4,mask=mask)
    if pts is None or len(pts)<12:
        return None
    args=dict(winSize=(21,21),maxLevel=1)
    nxt,forward,err=cv2.calcOpticalFlowPyrLK(old,new,pts,None,**args)
    if nxt is None:
        return None
    back,reverse,_=cv2.calcOpticalFlowPyrLK(new,old,nxt,None,**args)
    if back is None:
        return None
    good=(forward.ravel()!=0)&(reverse.ravel()!=0)&(err.ravel()<24.)&(
         np.linalg.norm((back-pts)[:,0],axis=1)<1.05)
    if int(np.sum(good))<12:
        return None
    d=(nxt-pts)[good,0]
    med=np.median(d,axis=0)
    if np.median(np.linalg.norm(d-med,axis=1))>1.6:
        return None
    return med


def support_texture_shift(before, after, lower):
    """Return 1st-layer motion relative to the stationary wall."""
    w=max(25,int(lower['width']*.32))
    x=int(lower['cx']); b=int(lower['bottom'])
    cube=patch_motion(before,after,(x-w,b-37,x+w,b-8))
    side=wall_shift(before,after,radius=12,agreement=5.)
    if cube is None or side is None:
        return None
    return cube-side


class ThirdSupport:
    """Check the actual two-layer support against the corrected placement target."""

    def __init__(self, camera, reference, recipe):
        from stack_zone1 import layer_cube_profile
        self.reference = reference
        self.recipe = recipe
        corners, _ = project_floor(camera, recipe['wall_landmarks_px'])
        self.pad = Pad(camera, corners)
        registration = np.asarray(recipe['image_registration_px'], float)
        marks = np.asarray(recipe['layer2_landmarks_px'], float)
        self.observed = layer_cube_profile(marks - registration, self.pad)
        if self.observed is None or self.observed['tilt_deg'] > 6.:
            raise ValueError('2층의 윗면 기준을 확인하지 못했습니다.')
        observed = np.asarray(recipe['as_placed_center_pad_xy_mm'], float)
        target = np.asarray(recipe['target_center_pad_xy_mm'], float)
        change = target - observed
        if not np.allclose(change, [0., -2.], atol=.05):
            raise ValueError('2층 기준은 실측 위치에서 뒷벽 쪽으로 2mm여야 합니다.')
        self.adjustment = change
        box = np.asarray(recipe['layer1_landmarks_px'], float) + registration
        x0, x1 = np.min(box[[2, 3], 0]), np.max(box[[2, 3], 0])
        y = float(np.mean(box[[2, 3], 1]))
        self.rois = ((x0 + 20., y - 42., x1 - 20., y - 9.),
                     (max(marks[0, 0], marks[3, 0]) + 15., max(marks[:2, 1]) + 16.,
                      min(marks[1, 0], marks[2, 0]) - 15., min(marks[2:4, 1]) - 12.))

    def measure(self, frame, radius=19, maximum=3.0):
        """Return independent in-image motion for each supporting layer."""
        shift = wall_shift(self.reference, frame, radius, 5.)
        if shift is None or max(abs(shift)) > 14.:
            return None
        motion = [patch_motion(self.reference, frame, roi) for roi in self.rois]
        if any(v is None for v in motion):
            return None
        motion = [v - shift for v in motion]
        if any(np.max(np.abs(v)) > maximum for v in motion):
            return None
        return dict(cx=float(shift[0]), bottom=float(shift[1]), wall=shift.tolist(),
                    layers=[v.tolist() for v in motion])


class StackSight:
    """Keep second-layer observations separate from the approved support."""

    def __init__(self, camera, empty, approved, before, landmarks):
        from stack_zone1 import Sight, layer_cube_profile
        basis,_=project_floor(camera)
        photographed=wall_shift(empty,before,radius=24,agreement=6.)
        alignment=wall_shift(approved,before,radius=16,agreement=5.)
        if photographed is None or alignment is None or max(abs(alignment))>13.:
            raise ValueError('2번의 벽 양옆이 승인한 1층 사진과 맞지 않습니다.')
        self.pad=Pad(camera,basis+photographed)
        self.before=before
        expected=np.asarray(landmarks,float)+alignment
        expected_x=float(np.mean(expected[[2,3],0]))
        expected_y=float(np.mean(expected[[2,3],1]))
        candidates=[b for b in red_boxes(before) if not b['clipped'] and
                    abs(b['cx']-expected_x)<=7. and abs(b['bottom']-expected_y)<=5. and
                    92<=b['width']<=123 and 105<=b['height']<=140]
        if len(candidates)!=1:
            raise ValueError('승인한 위치의 1층 큐브를 하나로 확인하지 못했습니다.')
        self.lower=candidates[0]
        moving=support_texture_shift(approved,before,dict(self.lower,
                     cx=self.lower['cx']-alignment[0],bottom=self.lower['bottom']-alignment[1]))
        if moving is None or max(abs(moving))>3.4:
            raise ValueError('1층 큐브가 승인한 기준에서 이동하지 않았는지 확인하지 못했습니다.')
        fit=layer_cube_profile(expected,self.pad)
        if fit is None or fit['tilt_deg']>8. or fit['px_error']>2.2:
            raise ValueError('1층의 윗면과 방향을 확인하지 못했습니다.')
        self.support=fit
        self.eye=Sight(self.pad,before,self.lower)
        self.front_xy=np.mean(fit['top'][:2,:2],axis=0)
        self.rear_clearance=15.+float(np.min(fit['top'][:,1]))

    @classmethod
    def from_resurvey(cls, surveyed, camera, frame, wall_landmarks, cube_landmarks):
        """Rebuild the local view after a small change of camera perspective."""
        from stack_zone1 import Sight, layer_cube_profile
        pads,error=project_floor(camera,wall_landmarks)
        pad=Pad(camera,pads)
        coords=np.asarray(cube_landmarks,float)
        fit=layer_cube_profile(coords,pad)
        if fit is None or fit['px_error']>2.1 or fit['tilt_deg']>8.:
            raise ValueError('현재 사진에서 1층의 윗면을 다시 확인하지 못했습니다.')
        front=np.mean(fit['top'][:2,:2],axis=0)
        if (np.max(np.abs(front-surveyed.front_xy))>3.5 or
                abs(fit['yaw_deg']-surveyed.support['yaw_deg'])>5.):
            raise ValueError('현재 1층의 중심이나 방향이 저장 기준에서 달라졌습니다.')
        x,y=np.mean(coords[[2,3]],axis=0)
        candidates=[b for b in red_boxes(frame) if abs(b['cx']-x)<=8. and
                    abs(b['bottom']-y)<=4. and 91<=b['width']<=133 and 105<=b['height']<=142]
        if len(candidates)!=1:
            raise ValueError('다시 보정한 화면에서 기준 큐브 한 개를 찾지 못했습니다.')
        self=cls.__new__(cls)
        self.pad,self.before,self.lower=pad,frame,candidates[0]
        self.support,self.front_xy=fit,front
        self.eye=Sight(pad,frame,self.lower)
        self.rear_clearance=15.+float(np.min(fit['top'][:,1]))
        return self

    def steady(self, frame):
        d=support_texture_shift(self.before,frame,self.lower)
        return None if d is None or not self.eye.lower_unchanged(frame) else d

    def upper(self, frame, expected=None, center=None):
        shift=wall_shift(self.before,frame,radius=12,agreement=5.)
        if shift is None or max(abs(shift))>3.5:
            return None
        dx,dy=shift
        adjusted=cv2.warpAffine(frame,np.float32([[1,0,-dx],[0,1,-dy]]),(640,360))
        v=self.eye.edge(adjusted,expected,center)
        if v is None:
            return None
        # The measured lower cube sets the wall clearance limit. An upper
        # cube offset toward the wall must still leave a margin for its yaw.
        return dict(v,wall_shift=shift.tolist(),rear_margin_mm=self.rear_clearance+v['dy'])


def cube_pose(camera, corners, frame, expected_x, minimum_bottom=200):
    """Measure the base and wall clearance in a frame where the cube is visible."""
    candidates=[b for b in red_boxes(frame) if not b['clipped'] and
                abs(b['cx']-expected_x)<=34. and minimum_bottom<=b['bottom']<=348 and
                65<=b['width']<=155 and 65<=b['height']<=157]
    if len(candidates)!=1:
        return None
    box=candidates[0]
    pad=Pad(camera,corners)
    try:
        front=pad.front(frame,box,bottom_min=minimum_bottom)
    except ValueError:
        return None
    # Pad coordinates are centered 15 mm in front of the wall.
    # An upright square gives a length/height check from both visible edges.
    contour=top_face(frame,box)
    pose=pad.front_face_pose(frame,box)
    if contour is not None:
        from stack_zone1 import layer_cube_profile
        xy=np.asarray(contour['top_corners_px'],float)
        flat=np.asarray([pad.point(e,front['height']+30.) for e in xy])
        ii=np.argsort(flat[:,1]); far=ii[:2][np.argsort(xy[ii[:2],0])]
        near=ii[2:][np.argsort(xy[ii[2:],0])]
        row=front['bottom']; dx=front['width']/2.; m=front['slope']; x=front['x']
        uv=[*xy[near],[x+dx,row+m*dx],[x-dx,row-m*dx],*xy[far]]
        fit=layer_cube_profile(uv,pad)
        if fit is not None and fit['px_error']<=2.2:
            both=np.r_[fit['top'],fit['bottom']]
            pose=dict(yaw_deg=fit['yaw_deg'],tilt_deg=fit['tilt_deg'],
                      rear_clearance_mm=float(np.min(both[:,1])))
            front=dict(front,height=float(-np.max(fit['bottom'][:,2])),
                       highest_corner_mm=float(-np.min(fit['bottom'][:,2])))
    return dict(cx=front['x'],bottom=front['bottom'],box=box,xy=front['xy'],
                gap_mm=front['height'],roof_window_mm=front.get('highest_corner_mm'),
                yaw_deg=None if pose is None else pose['yaw_deg'],
                tilt_deg=None if pose is None else pose['tilt_deg'],
                rear_clearance_mm=None if pose is None else pose['rear_clearance_mm']+15.)
