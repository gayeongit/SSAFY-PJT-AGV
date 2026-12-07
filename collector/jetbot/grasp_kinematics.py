"""Planar JETANK 2R IK, constrained candidate search and shared quintic timing.

Coordinate convention: base X forward, Y left, Z up; joint angles are the
existing SCS encoder convention. Geometry/calibration status travels with plans.
"""
import math
import numpy as np


def vector_linspace(start, end, count):
    # NumPy 1.13 on the Jetson host only accepts scalar np.linspace endpoints.
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    weights = np.linspace(0., 1., count).reshape((-1,) + (1,) * start.ndim)
    return start + weights * (end - start)


def finite_vector(value, length, name):
    a=np.asarray(value,dtype=float)
    if a.shape!=(length,) or not np.all(np.isfinite(a)):
        raise ValueError(name+' must contain '+str(length)+' finite numbers')
    return a


class ArmModel:
    def __init__(self, config):
        self.config=config
        g=config['geometry']
        self.l1=float(g['upper_arm_mm']);self.l2=float(g['effective_forearm_mm'])
        self.offset=math.radians(float(g.get('tool_pitch_offset_deg',0.)))
        self.base=finite_vector(g['shoulder_xyz_mm'],3,'shoulder_xyz_mm')
        # The arm swivel stays at the same measured pose as the camera during
        # a grasp. Positive yaw points to the chassis's left; pan encoder
        # angles can use the opposite sign.
        yaw = g.get('arm_yaw_deg', 0.)
        if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not -180. <= yaw <= 180.:
            raise ValueError('arm_yaw_deg must be a finite angle between -180 and 180')
        self.yaw_cos = math.cos(math.radians(yaw))
        self.yaw_sin = math.sin(math.radians(yaw))
        self.limits=np.array(g['joint_limits_deg'],dtype=float)
        if self.l1<=0 or self.l2<=0 or self.limits.shape!=(2,2):
            raise ValueError('Invalid arm geometry')

    def points(self,q):
        a,b=np.deg2rad(finite_vector(q,2,'q_deg'))
        upper_reach = self.l1 * math.sin(a)
        elbow = self.base + [upper_reach * self.yaw_cos, upper_reach * self.yaw_sin, self.l1 * math.cos(a)]
        beta=b-a+self.offset
        lower_reach = self.l2 * math.cos(beta)
        tip = elbow + [lower_reach * self.yaw_cos, lower_reach * self.yaw_sin, self.l2 * math.sin(beta)]
        return self.base.copy(),elbow,tip

    def arm_coordinates(self, target):
        """Chassis XYZ to radial, cross-arm and vertical distances from the shoulder."""
        x, y, z = finite_vector(target, 3, 'target_xyz_mm') - self.base
        return x*self.yaw_cos + y*self.yaw_sin, -x*self.yaw_sin + y*self.yaw_cos, z

    def inverse(self,target):
        x, lateral, z = self.arm_coordinates(target)
        if abs(lateral)>float(self.config['limits']['lateral_tolerance_mm']) + 1e-9:
            raise ValueError('BASE_ALIGNMENT_REQUIRED: target is outside the arm plane')
        cosine=(x*x+z*z-self.l1**2-self.l2**2)/(2*self.l1*self.l2)
        if not -1 < cosine < 1:
            raise ValueError('UNREACHABLE_OR_SINGULAR')
        solutions=[]
        for sign in (-1,1):
            relative=sign*math.acos(cosine)
            alpha=math.atan2(z,x)-math.atan2(self.l2*math.sin(relative),self.l1+self.l2*math.cos(relative))
            q=np.array([90-math.degrees(alpha),90+math.degrees(relative)-math.degrees(self.offset)])
            q[0]=(q[0]+180)%360-180
            if np.all(q>=self.limits[:,0]) and np.all(q<=self.limits[:,1]):
                solutions.append(q)
        if not solutions:
            raise ValueError('JOINT_LIMITS')
        return solutions

    def check_pose(self,q):
        q=finite_vector(q,2,'q_deg')
        if np.any(q<self.limits[:,0]) or np.any(q>self.limits[:,1]):
            raise ValueError('JOINT_LIMITS')
        cfg=self.config;limits=cfg['limits']
        # sin(relative angle) measures distance from folded/straight singularity.
        if abs(math.sin(math.radians(q[1]-90)+self.offset))<limits['min_singularity_sine']:
            raise ValueError('NEAR_SINGULARITY')
        p0,p1,p2=self.points(q)
        radius=limits['link_clearance_radius_mm']
        samples=np.vstack([vector_linspace(p0,p1,13)[2:],vector_linspace(p1,p2,21)])
        if np.any(samples[:,2] < cfg['geometry']['floor_z_mm']+radius):
            raise ValueError('FLOOR_CLEARANCE')
        for box in cfg['geometry'].get('obstacle_boxes_mm',[]):
            lo=np.asarray(box[:3])-radius;hi=np.asarray(box[3:])+radius
            if np.any(np.all((samples>=lo)&(samples<=hi),axis=1)):
                raise ValueError('MODEL_OBSTACLE_CLEARANCE')
        return p2

    def cartesian_segment(self,start,end,q_previous):
        distance=float(np.linalg.norm(np.asarray(end)-start))
        points=vector_linspace(start,end,max(3,int(math.ceil(distance/2.))+1))
        angles=[];previous=np.asarray(q_previous,dtype=float)
        for point in points:
            solutions=self.inverse(point)
            q=min(solutions,key=lambda v:float(np.linalg.norm(v-previous)))
            self.check_pose(q)
            if np.max(np.abs(q-previous))>10:
                raise ValueError('IK_BRANCH_DISCONTINUITY')
            angles.append(q);previous=q
        q_array=np.asarray(angles)
        # Fit all waypoint samples to a shared quintic progress. Increase T
        # until discrete joint velocity/acceleration limits are satisfied.
        joint_travel=float(np.max(np.sum(np.abs(np.diff(q_array,axis=0)),axis=0)))
        duration=max(.8,distance/15.,1.875*joint_travel/self.config['limits']['joint_speed_deg_s'],
                     math.sqrt((10/math.sqrt(3))*joint_travel/self.config['limits']['joint_acceleration_deg_s2']))
        while duration<40:
            t=np.linspace(0,duration,max(21,int(duration/.1)+1))
            u=t/duration;s=10*u**3-15*u**4+6*u**5
            timed=[];previous=np.asarray(q_previous)
            for progress in s:
                point=np.asarray(start)+(np.asarray(end)-start)*progress
                q=min(self.inverse(point),key=lambda v:np.linalg.norm(v-previous))
                self.check_pose(q);timed.append(q);previous=q
            timed=np.asarray(timed)
            velocity=np.gradient(timed,t,axis=0);acceleration=np.gradient(velocity,t,axis=0)
            if np.max(np.abs(velocity))<=self.config['limits']['joint_speed_deg_s'] and np.max(np.abs(acceleration))<=self.config['limits']['joint_acceleration_deg_s2']:
                return {'duration_s':round(duration,3),'samples':[{'t':round(float(ti),5),'q_deg':qi.tolist()} for ti,qi in zip(t,timed)]}
            duration*=1.25
        raise ValueError('TRAJECTORY_RATE_LIMIT')

    def lift_from_pose(self, q, height_mm, max_pitch_change_deg=None):
        """Plan a vertical lift of the gripper from measured shoulder and elbow angles."""
        if (isinstance(height_mm, bool) or not isinstance(height_mm, (int, float))
                or height_mm <= 0 or (isinstance(height_mm, float) and not math.isfinite(height_mm))):
            raise ValueError('lift_height_mm must be a finite positive number')
        if height_mm > 2 * (self.l1 + self.l2):
            raise ValueError('Requested lift exceeds the diameter of the arm workspace')
        if (max_pitch_change_deg is not None
                and (type(max_pitch_change_deg) not in (int, float)
                     or not math.isfinite(max_pitch_change_deg)
                     or not 0 < max_pitch_change_deg <= 30.)):
            raise ValueError('max_pitch_change_deg must be in (0, 30]')

        start = self.check_pose(q)
        end = start + [0., 0., height_mm]
        segment = self.cartesian_segment(start, end, q)
        initial_pitch = q[1]-q[0]
        pitch_change = max(abs(s['q_deg'][1]-s['q_deg'][0]-initial_pitch)
                           for s in segment['samples'])
        if max_pitch_change_deg is not None and pitch_change > max_pitch_change_deg:
            raise ValueError('LIFT_TOOL_PITCH_LIMIT ({:.1f}° calculated, {:.1f}° allowed)'.format(
                pitch_change, max_pitch_change_deg))
        return {'start_xyz_mm': start.tolist(), 'lift_xyz_mm': end.tolist(),
                'lift_height_mm': float(height_mm), 'max_tool_pitch_change_deg': round(pitch_change, 2),
                'segments': {'lift': segment}}

    def optimize(self,current_q,target,width_mm,lift_z_mm=None):
        target=finite_vector(target,3,'target_xyz_mm')
        width=float(width_mm)
        if not math.isfinite(width) or width<=0:
            raise ValueError('Invalid object width')
        opening=self.config['gripper']['max_opening_mm']
        margin=self.config['limits']['jaw_margin_mm']
        if opening is None:
            raise ValueError('GRIPPER_APERTURE_CALIBRATION_REQUIRED')
        if width+2*margin>opening:
            raise ValueError('OBJECT_TOO_WIDE_FOR_GRIPPER')
        start=self.check_pose(current_q)
        if lift_z_mm is not None and (not math.isfinite(lift_z_mm) or lift_z_mm <= target[2]):
            raise ValueError('INVALID_SAVED_LIFT_HEIGHT')
        candidates=[];rejected=[]
        # Bounded search over approach clearance; both IK branches are considered.
        for back in (15.,25.,35.):
            pre = target + [-back*self.yaw_cos, -back*self.yaw_sin, 15.]
            lifted=target+np.array([0.,0.,20. if lift_z_mm is None else lift_z_mm-target[2]])
            try:
                approach=self.cartesian_segment(start,pre,current_q)
                q1=approach['samples'][-1]['q_deg']
                descend=self.cartesian_segment(pre,target,q1)
                q2=descend['samples'][-1]['q_deg']
                lift=self.cartesian_segment(target,lifted,q2)
                qs=np.array([s['q_deg'] for seg in [approach,descend,lift] for s in seg['samples']])
                travel=float(np.sum(np.linalg.norm(np.diff(qs,axis=0),axis=1)))
                conditioning=float(np.min(np.abs(np.sin(np.deg2rad(qs[:,1]-90)+self.offset))))
                score=travel+10./max(conditioning,.001)
                candidates.append({'score':round(score,3),
                    'planned_approach_s':round(approach['duration_s']+descend['duration_s'],3),
                    'pregrasp_xyz_mm':pre.tolist(),
                    'target_xyz_mm':target.tolist(),'lift_xyz_mm':lifted.tolist(),
                    'opening_mm':width+2*margin,'segments':{'approach':approach,'descend':descend,'lift':lift},
                    'minimum_singularity_sine':round(conditioning,4)})
            except ValueError as exc:rejected.append(str(exc))
        if not candidates:
            raise ValueError('NO_FEASIBLE_PATH: '+', '.join(sorted(set(rejected))))
        # Only compete on time after all hard geometry and rate checks pass.
        chosen=min(candidates,key=lambda p:(p['planned_approach_s'],p['score']))
        chosen['evaluated_candidates']=len(candidates)+len(rejected)
        chosen['objective']='shortest feasible approach time; ties prefer joint travel and conditioning'
        return chosen


def ray_to_height(pixel, camera, z_mm):
    import cv2
    k=np.asarray(camera['intrinsics'],dtype=float)
    transform=np.asarray(camera['base_from_camera'],dtype=float)
    if k.shape!=(3,3) or transform.shape!=(4,4) or not np.all(np.isfinite(k)) or not np.all(np.isfinite(transform)):
        raise ValueError('CAMERA_CALIBRATION_REQUIRED')
    if k[0,0]<=0 or k[1,1]<=0 or not np.allclose(transform[3],[0,0,0,1]):
        raise ValueError('INVALID_CAMERA_CALIBRATION')
    rotation=transform[:3,:3]
    if not np.allclose(rotation.T.dot(rotation),np.eye(3),atol=1e-4) or abs(np.linalg.det(rotation)-1)>1e-4:
        raise ValueError('INVALID_CAMERA_ROTATION')
    p=cv2.undistortPoints(np.asarray(pixel,dtype=float).reshape(1,1,2),k,np.asarray(camera.get('distortion',[0,0,0,0,0]),dtype=float))[0,0]
    ray=rotation.dot(np.array([p[0],p[1],1.]))
    origin=transform[:3,3]
    if abs(ray[2])<1e-8:raise ValueError('RAY_PARALLEL_TO_TARGET_PLANE')
    distance=(float(z_mm)-origin[2])/ray[2]
    if distance<=0:raise ValueError('TARGET_BEHIND_CAMERA')
    return origin+ray*distance
