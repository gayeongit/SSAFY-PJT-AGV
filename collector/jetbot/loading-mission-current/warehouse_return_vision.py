"""Read-only vision checks used in the warehouse return trial.

Pass images from the surveyed warehouse setup only. This does not command a
motor and does not certify actual floor contact from one frame.
"""
import cv2
import numpy as np

from carry_return import WAREHOUSE_RAYS

R = np.asarray(WAREHOUSE_RAYS)
REFERENCE_CAMERA_HEIGHT_MM = 86.81
REFERENCE_BOTTOM_OFFSET_MM = 6.43

def tape_view(a):
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    sat=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)[:,:,1]
    dark=((gray<=122)&(sat<95)).astype(np.uint8)
    def runs(xs,minw):
        return [(int(k[0]),int(k[-1])) for k in np.split(xs,np.flatnonzero(np.diff(xs)>3)+1) if len(k)>=minw and int(k[-1]-k[0]+1)<=len(k)*1.14]
    rows={}
    for y in (160,194,214,235,257,280,303):
        cols=np.flatnonzero(np.mean(dark[y-2:y+3],axis=0)>=.60)
        rows[y]=[(u,v) for u,v in runs(cols,15) if 18<=v-u<=90 and u>=12 and v<=633]
    edges=[]
    for u,v in rows[235]:
        c=(u+v)/2.
        if not 58<=c<=393:continue
        lane={}
        for y in (194,214,235,257,280,303):
            mids=[p for p in rows[y] if abs((p[0]+p[1])/2.-c)<45]
            if len(mids)!=1:continue
            lane[y]=mids[0]
        if len(lane)<5 or 214 not in lane or 257 not in lane:continue
        ys=np.array(list(lane)); cs=np.array([sum(p)/2. for p in lane.values()])
        p=np.polyfit(ys,cs,1)
        if abs(p[0])>.72 or np.max(np.abs(cs-np.polyval(p,ys)))>4:continue
        join=float(np.polyval(p,151))
        u0=int(max(0,join+25)); v0=min(625,u0+125)
        if v0-u0<105:continue
        region=dark[135:171,u0:v0]
        coupled=np.flatnonzero(np.sum(region,axis=0)>=7)
        if len(coupled)<97:continue
        edges.append((float(np.polyval(p,260)),lane,join))
    if len(edges)!=1:return None
    x0,ls,join=edges[0]; clear=True
    for y in (214,235,257,280,303):
        if (y not in ls and y<=280) or (y in ls and ls[y][1]>262):clear=False
        if not any(u>=402 and v-u>=17 for u,v in rows[y] if u>ls.get(y,(0,262))[1]+87):
            if y<=235:clear=False
    region=a[202:308,265:400]
    h,s,v=cv2.split(cv2.cvtColor(region,cv2.COLOR_BGR2HSV))
    if np.mean(((h<12)|(h>169))&(s>108)&(v>55))>.012:clear=False
    if np.mean(dark[205:308,266:398])>.07:clear=False
    return dict(left=x0,upper_join=join,clear=bool(clear),rows=rows)

def partially_covered_tape(a):
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    sat=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)[:,:,1]
    dark=(gray<=124)&(sat<92)
    def runs(xs,minw):
        return [(int(k[0]),int(k[-1])) for k in np.split(xs,np.flatnonzero(np.diff(xs)>3)+1) if len(k)>=minw]
    left=[];right=[];ys=(235,257,280,303)
    for y in ys:
        sl=np.mean(dark[y-2:y+3],axis=0)>=.60
        l=[p for p in runs(np.flatnonzero(sl[:240]),16) if p[0]>=12 and 19<=p[1]-p[0]<=70]
        r=[p for p in runs(np.flatnonzero(sl[410:]) + 410,17) if 19<=p[1]-p[0]<=80]
        if not(l and len(r)==1):return None
        left.append(l[0]);right.append(r[0])
    l=np.array([sum(v)/2 for v in left]);rr=np.array([sum(v)/2 for v in right])
    ls=np.polyfit(ys,l,1);rs=np.polyfit(ys,rr,1)
    if not(-.95<=ls[0]<=.42 and .20<=rs[0]<=1.25 and
           np.max(np.abs(l-np.polyval(ls,ys)))<=4.5 and np.max(np.abs(rr-np.polyval(rs,ys)))<=4.5 and
           max(t[1] for t in left)<=247 and min(t[0] for t in right)>=415):return None
    if np.count_nonzero(np.sum(dark[133:172,262:398],axis=0)>=7)<117:return None
    rr=a[202:308,265:400]
    h,s,v=cv2.split(cv2.cvtColor(rr,cv2.COLOR_BGR2HSV))
    clear=(float(np.mean(((h<12)|(h>169))&(s>108)&(v>55)))<=.012 and
           float(np.mean(dark[205:308,266:398]))<=.065)
    return dict(left=float(np.polyval(ls,260.)),clear=bool(clear),occluded_left=True)

def fit_cube_bottom(img, camera, expected_x, tilt, minbottom=160, *, min_valid_columns=55):
 K=np.asarray(camera['intrinsics']);D=np.asarray(camera['distortion'])
 xlo=max(0,round(expected_x-95));xhi=min(640,round(expected_x+95))
 h,s,v=cv2.split(cv2.cvtColor(img[:,xlo:xhi],cv2.COLOR_BGR2HSV))
 mask=(((h<10)|(h>=172))&(s>=98)&(v>=56)).astype(np.uint8)
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
 vals=[]
 for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]:
  x,y,w,h=cv2.boundingRect(c)
  if not (55<w<170 and h>55 and minbottom<=y+h<352 and abs(xlo+x+w/2-expected_x)<34): continue
  region=mask[y+h-22:y+h-9,x:x+w]
  good=np.flatnonzero(region.mean(axis=0)>.6)
  if len(good)<min_valid_columns: continue
  a,b=int(good[0]+x),int(good[-1]+x)
  xx=np.arange(a+int((b-a)*.2),b-int((b-a)*.2))
  xy=[(t,np.flatnonzero(mask[y+h-17:y+h+4,t])[-1]+y+h-17) for t in xx if mask[y+h-17:y+h+4,t].any()]
  if len(xy)<len(xx)*.85:continue
  xx,yy=np.array(xy).T
  slope,k=np.polyfit(xx,yy,1)
  line=np.array([[xlo+a-.5,slope*a+k+.5],[xlo+b+.5,slope*b+k+.5]])
  a2=cv2.undistortPoints(line.reshape(-1,1,2),K,D).reshape(-1,2)
  a0=(tilt-618)*np.pi/850.
  turn=np.array([[1,0,0],[0,np.cos(a0),-np.sin(a0)],[0,np.sin(a0),np.cos(a0)]])
  rays=np.c_[a2,np.ones(2)]@(turn@R)
  scale,_,_,_=np.linalg.lstsq(np.column_stack((-rays[0],rays[1])),[30,0,0],rcond=-1.)
  err=np.linalg.norm(rays[1]*scale[1]-rays[0]*scale[0]-[30,0,0])
  xyz=(rays[:,:2]/rays[:,2,None]); down=30./np.linalg.norm(xyz[1]-xyz[0]); dz=REFERENCE_CAMERA_HEIGHT_MM-down
  vals.append((round(float(line[:,0].mean()),1),round(float(line[:,1].mean()),1),round(float(line[1,0]-line[0,0]),1),float(dz),float(err),float(slope)))
 return vals
