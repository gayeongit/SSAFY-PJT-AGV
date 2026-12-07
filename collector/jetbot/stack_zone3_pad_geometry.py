"""Project the measured empty zone-3 floor outline without moving the robot."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


# Corners checked in the tilted, stopped left view, pan 66 and tilt 583.
ZONE3_CORNERS = ((292.,286.),(367.,284.),(383.,333.),(297.,338.))


def calibrate_pad(width, depth, K, D, corners=ZONE3_CORNERS):
    if (not all(math.isfinite(v) and 15<=v<=100 for v in (width,depth))):
        raise ValueError('Give the measured inside dimensions of the floor guide in mm')
    ground=np.array([[-width/2.,-depth/2.,0.],[width/2.,-depth/2.,0.],
                     [width/2.,depth/2.,0.],[-width/2.,depth/2.,0.]],np.float64)
    corners=np.array(corners,dtype=np.float64)
    try:
        success, rv, tv, _=cv2.solvePnPGeneric(ground,corners,K,D,flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        # The installed OpenCV 4.1 build requires a reprojection-error
        # output even when the generic Python binding does not supply it.
        success, r, t=cv2.solvePnP(ground,corners,K,D,flags=cv2.SOLVEPNP_ITERATIVE)
        rv,tv=[r],[t]
    if not success:
        raise ValueError('The four guide corners do not provide a ground pose')
    candidates=[]
    for r,t in zip(rv,tv):
        rotation=cv2.Rodrigues(r)[0]
        location=(-rotation.T@t).ravel()
        projected=cv2.projectPoints(ground,r,t,K,D)[0].reshape(-1,2)
        rms=float(np.sqrt(np.mean(np.sum((projected-corners)**2,axis=1))))
        if location[1]>0 and -140<location[2]<-50:
            candidates.append((rms,rotation,t.ravel(),location))
    if not candidates:
        raise ValueError('The estimated floor pose does not match the camera position')
    rms,R,T,C=min(candidates,key=lambda v:v[0])
    if rms>3.:
        raise ValueError('The observed guide is not consistent with the measured rectangle')
    return dict(width_mm=width,depth_mm=depth,projected_guide_rms_px=rms,
                pad_to_camera_rotation=R.tolist(),pad_to_camera_center_mm=T.tolist(),
                camera_in_pad_mm=C.tolist(),cube_mm=30.,
                lateral_clearance_each_side_mm=(width-30.)/2.,
                depth_clearance_each_side_mm=(depth-30.)/2.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width_mm',type=float)
    p.add_argument('depth_mm',type=float)
    a=p.parse_args()
    c=json.loads(Path(__file__).with_name('grasp_calibration.json').read_text())['camera']
    print(json.dumps(calibrate_pad(a.width_mm,a.depth_mm,np.array(c['intrinsics']),
                                  np.array(c['distortion'])),indent=2))


if __name__=='__main__':
    main()
