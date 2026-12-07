"""Bounded vision-guided chassis alignment for the surveyed red-cube trial."""
import json,time,signal,threading
from grab import _read_status
from grasp_hardware import read_pose
from look_hardware import chassis_ownership
from line_follow import load_robot
from shoulder_peak import check_station_idle
out=dict(pulses=[]);cancel=threading.Event()
for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,lambda *_:cancel.set())
base='http://127.0.0.1:8080'
def read(ep):return _read_status(base,'/api/'+ep)
def run():
 with chassis_ownership():
  check_station_idle()
  w=read('look-around/status')
  if w.get('busy'):raise RuntimeError('Another station job is active')
  s=read_pose()['positions'];out['pose']=s
  if not (917<=s['1']<=925 and 779<=s['2']<=799 and 548<=s['3']<=559 and 468<=s['4']<=479 and 617<=s['5']<=626):
   raise RuntimeError('Empty arm not at checked up pose')
  stop_gen=read('drive/status')['stop_generation'];last=-1
  def take(previous=None):
   nonlocal last
   got=[]
   for _ in range(13):
    if cancel.is_set() or read('drive/status')['stop_generation']!=stop_gen:raise InterruptedError('Stopped')
    if abs(read_pose()['positions']['1']-s['1'])>3:raise RuntimeError('Camera changed')
    f=read('frame')
    if f['camera']['ok'] and 0<=f['age_ms']<=450 and f['frame_id']>last:
     last=f['frame_id']
     all_red=[a for a in f['detections'] if a['color']=='red' and not a['clipped'] and 7000<=a['area']<=23000]
     all_red=sorted(all_red,key=lambda a:a['y']+a['height'],reverse=True)
     if not all_red:raise RuntimeError('Closest red cube is not visible')
     a=all_red[0];b=a['y']+a['height']
     if not (237<=b<=348 and 85<=a['width']<=175 and 95<=a['height']<=185):
      raise RuntimeError('The near cube is outside the reviewed focus range')
     if len(all_red)>1 and b-(all_red[1]['y']+all_red[1]['height'])<9:
      raise RuntimeError('Closest red cube is ambiguous')
     c=dict(x=a['cx'],bottom=b,w=a['width'],h=a['height'])
     if previous and (abs(c['x']-previous['x'])>54 or abs(b-previous['bottom'])>11 or not .78<c['w']/previous['w']<1.24):
      raise RuntimeError('The new observation is not the same near cube')
     got.append((f,c))
     if len(got)>=3 and max(x[1]['x'] for x in got[-3:])-min(x[1]['x'] for x in got[-3:])<=4:
      return got[-1]
    cancel.wait(.075)
   raise RuntimeError('A stationary reading of the near cube was not confirmed')
  f,c=take();out['before']=f;out['start']=c
  if not 198<=c['x']<=382:raise RuntimeError('Nearest candidate changed before the test')
  r=load_robot()
  try:
   r.stop()
   for i in range(9):
    if cancel.is_set():raise InterruptedError('Stopped')
    q=read_pose()['positions']
    if any(abs(q[k]-s[k])>2 for k in s):raise RuntimeError('Joint position changed before driving')
    diff=c['x']-337.
    if abs(diff)<=9:
     out.update(outcome='nearest_grip_line_aligned',last=f,final=c);return
    direction=-1 if diff>0 else 1
    sec=.34 if abs(diff)>54 else .29 if abs(diff)>26 else .24
    start=time.monotonic()
    try:
     r.set_motors(direction*.22,direction*.22)
     wait=start+sec-time.monotonic()
     if wait<=0:raise RuntimeError('Wheel start was delayed')
     cancel.wait(wait)
    finally:r.stop()
    elapsed=time.monotonic()-start
    cancel.wait(.29)
    nf,n=take(c)
    out['pulses'].append(dict(before=c,after=n,seconds=sec,elapsed=elapsed))
    out['last']=nf;out['final']=n
    progress=abs(diff)-abs(n['x']-337.)
    if elapsed>sec+.10 or (n['x']-c['x'])*direction < -3 or progress< -5 or progress>52:
     raise RuntimeError('Wheel movement did not make a bounded correction')
    if len(out['pulses'])>=3 and all(abs(p['before']['x']-p['after']['x'])<1.6 for p in out['pulses'][-3:]):
     raise RuntimeError('No progress after three short corrections')
    c,f=n,nf
   raise RuntimeError('Correction step limit')
  finally:r.stop()
if __name__ == '__main__':
 try:run()
 except Exception as e:out['error']=str(e)
 print(json.dumps(out,ensure_ascii=False),flush=True)
 if out.get('outcome')!='nearest_grip_line_aligned':raise SystemExit(1)
