"""Lightweight proposals for the observed beige hat; not a general hat classifier."""
import cv2
import numpy as np


def detect_hat(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([10, 35, 75]), np.array([38, 190, 255]))
    mask[:int(frame.shape[0]*.20)] = 0
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    found = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if area < 700 or w < 35 or h < 35 or not .65 < w/float(h) < 2.6:
            continue
        component = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(component, [c], -1, 255, -1)
        # Body cross-section in the upper crown, avoiding the wider brim below.
        row_y = y+int(.38*h)
        crown_rows=[]
        for row in component[y+int(.10*h):y+int(.22*h),x:x+w]:
            cols=np.where(row>0)[0]
            if len(cols)>=20:crown_rows.append([float(cols[0]+cols[-1])/2.,float(cols[-1]-cols[0]+1)])
        if len(crown_rows)<3:
            continue
        # Estimate from the upper crown, where the brim does not overlap it.
        # This is a body proposal; the operator confirms it in select_target.
        center=x+float(np.median(np.asarray(crown_rows)[:,0]))
        body_width=min(w,float(np.percentile(np.asarray(crown_rows)[:,1],80))*1.12)
        left=max(x,int(round(center-body_width/2.)))
        right=min(x+w-1,int(round(center+body_width/2.)))
        body = [left, y, right-left+1, max(1, int(.68*h))]
        solidity = area/max(1.,cv2.contourArea(cv2.convexHull(c)))
        found.append({'label':'hat', 'display_name':'베이지색 모자 후보',
                      'bbox_px':[x,y,w,h], 'body_bbox_px':body,
                      'body_center_px':[(left+right)/2.,float(row_y)],
                      'body_width_px':right-left+1, 'area_px':round(area),
                      'proposal_score':round(float(solidity),3),
                      'method':'beige_color_and_silhouette_v1',
                      'semantic_verified':False,
                      'warning':'색상/형상 기반 후보입니다. 선택 전에 화면에서 모자 몸통인지 확인하세요.'})
    return sorted(found,key=lambda x:x['area_px'],reverse=True)[:6]


def fingerprint(frame, bbox):
    x,y,w,h = map(int,bbox)
    crop = frame[max(0,y):min(frame.shape[0],y+h),max(0,x):min(frame.shape[1],x+w)]
    if crop.size == 0:
        raise ValueError('Empty target crop')
    return cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV),(16,16)).astype(np.float32)/255.


def iou(a,b):
    x=max(a[0],b[0]);y=max(a[1],b[1])
    w=max(0,min(a[0]+a[2],b[0]+b[2])-x)
    h=max(0,min(a[1]+a[3],b[1]+b[3])-y)
    return w*h/max(1.,a[2]*a[3]+b[2]*b[3]-w*h)


def locate_selected(frame, selection):
    candidates=detect_hat(frame)
    matches=[]
    for item in candidates:
        overlap=iou(item['bbox_px'],selection['bbox_px'])
        difference=float(np.mean(np.abs(fingerprint(frame,item['bbox_px'])-selection['fingerprint'])))
        if overlap >= .65 and difference < .10:
            matches.append(item)
    if len(matches)!=1:
        raise ValueError('Selected target moved, disappeared or became ambiguous; select it again.')
    return matches[0]
