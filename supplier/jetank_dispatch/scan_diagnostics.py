"""Read-only detector evidence. Logging failures never change a pick decision."""
import copy
import functools
import hashlib
import json
import marshal
import os
from pathlib import Path
import sys
import time
import uuid


def nonfatal(method):
    @functools.wraps(method)
    def wrapped(self,*args,**kwargs):
        if self.failed:
            return
        try:
            return method(self,*args,**kwargs)
        except Exception as error:
            self.failed=True
            try:
                self.log("탐색 진단 저장 실패: "+str(error))
            except Exception:
                pass
    return wrapped


class ScanDiagnostics:
    def __init__(self,folder,namespace,station,colors,heading,order,log):
        self.path=Path(folder)/"diagnostics"/uuid.uuid4().hex[:12]
        self.ns=namespace
        self.station=station
        self.colors=list(colors)
        self.log=log
        self.failed=False
        self._begin(heading,list(order))

    def _json(self,value):
        return json.dumps(value,ensure_ascii=False,allow_nan=False,
                          default=lambda obj:obj.item() if hasattr(obj,'item') else repr(obj))

    def _append(self,event,**values):
        record=dict(event=event,time=time.time(),monotonic=time.monotonic(),**values)
        with open(str(self.path/'events.jsonl'),'a',encoding='utf-8') as stream:
            stream.write(self._json(record)+'\n')

    @nonfatal
    def _begin(self,heading,order):
        self.path.mkdir(parents=True,exist_ok=False)
        functions={}
        for name in ('find_cubes','color_mask','cube_roi','_vote','_pick_track','aim_at','_reaim'):
            function=self.ns.get(name)
            if hasattr(function,'__code__'):
                functions[name]=hashlib.sha256(marshal.dumps(function.__code__)).hexdigest()
        settings=dict(station=self.station,requested_colors=self.colors,heading=heading,
                      scan_order=order,pid=os.getpid(),python=sys.version,
                      opencv=self.ns['cv2'].__version__,
                      CFG=copy.deepcopy(self.ns.get('CFG',{})),
                      SCAN=copy.deepcopy(self.ns['SCAN']),PICK=copy.deepcopy(self.ns['PICK']),
                      OBJECT_COLORS=copy.deepcopy(self.ns['OBJECT_COLORS']),
                      loaded_function_hashes=functions)
        source_root=next((parent for parent in self.path.parents if
                          (parent/'vendor/pick_core.py').is_file() and (parent/'hardware.py').is_file()),None)
        source_hashes={}
        for name in ('hardware.py','source_settings.py','pick_approach.py','vendor/pick_core.py'):
            if source_root is None:
                break
            source=source_root/name
            if source.is_file():
                content=source.read_bytes()
                target=self.path/('source_'+name.replace('/','_'))
                target.write_bytes(content)
                source_hashes[name]=hashlib.sha256(content).hexdigest()
        settings['disk_source_hashes']=source_hashes
        (self.path/'runtime_settings.json').write_text(self._json(settings),encoding='utf-8')
        self._append('begin',station=self.station,requested_colors=self.colors)
        self.log("탐색 진단 저장: "+str(self.path))

    @nonfatal
    def event(self,event,**values):
        self._append(event,**values)

    @nonfatal
    def frame(self,side,index,frame,before,after,pan,tilt):
        cv,np=self.ns['cv2'],self.ns['np']
        stem='{}_{:02d}'.format(side,index)
        raw=stem+'.png'
        if not cv.imwrite(str(self.path/raw),frame):
            raise RuntimeError('원본 PNG 저장 실패')
        hsv=cv.cvtColor(frame,cv.COLOR_BGR2HSV)
        y0,y1=self.ns['cube_roi'](frame.shape[0])
        mask_stats={}
        for color in self.ns['OBJECT_COLORS']:
            mask=self.ns['color_mask'](hsv,color).copy()
            full=int(cv.countNonZero(mask))
            mask[:y0]=0;mask[y1:]=0
            roi=int(cv.countNonZero(mask))
            mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
            mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
            name=stem+'_'+color+'_mask.png'
            if not cv.imwrite(str(self.path/name),mask):
                raise RuntimeError('색 마스크 저장 실패')
            count,labels,stats,cents=cv.connectedComponentsWithStats(mask)
            components=[]
            below_min_area=0
            for label in range(1,count):
                x,y,w,h,area=[int(v) for v in stats[label]]
                if area<self.ns['SCAN']['min_area']:
                    below_min_area+=1
                    continue
                solid=self.ns['_solidity'](labels,label,x,y,w,h,area) if '_solidity' in self.ns else None
                components.append(dict(x=x,y=y,w=w,h=h,area=area,cx=float(cents[label][0]),
                                       cy=float(cents[label][1]),aspect_raw=h/float(w),
                                       fill_raw=area/float(w*h),solidity_raw=solid))
            mask_stats[color]=dict(full_pixels=full,roi_pixels=roi,
                                   processed_pixels=int(cv.countNonZero(mask)),file=name,
                                   components=components,below_min_area_count=below_min_area)
        overlay=frame.copy()
        for candidate in after:
            x,y,w,h=[int(candidate[key]) for key in ('x','y','w','h')]
            color=(0,210,0) if candidate['ok'] else (0,0,255)
            cv.rectangle(overlay,(x,y),(x+w-1,y+h-1),color,1)
            label='{} {} S:{} F:{}'.format(candidate['color'],candidate.get('why') or 'PASS',
                                          candidate.get('solid'),candidate.get('fill'))
            cv.putText(overlay,label,(max(0,x),max(12,y-3)),cv.FONT_HERSHEY_SIMPLEX,.32,color,1,cv.LINE_AA)
        debug=stem+'_debug.png'
        if not cv.imwrite(str(self.path/debug),overlay):
            raise RuntimeError('후보 미리보기 저장 실패')
        self._append('frame',side=side,index=index,pan=pan,tilt=tilt,raw_png=raw,
                     sha256=hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest(),
                     shape=list(frame.shape),dtype=str(frame.dtype),roi=[y0,y1],
                     raw_candidates=before,final_candidates=after,masks=mask_stats,debug_png=debug)

    @nonfatal
    def vote(self,side,frames,voted,selected):
        details={}
        for color in self.colors:
            counts=[sum(c['color']==color for c in candidates) for candidates in frames]
            passed=[sum(c['color']==color and c['ok'] for c in candidates) for candidates in frames]
            rejected={}
            for candidates in frames:
                for candidate in candidates:
                    if candidate['color']==color and not candidate['ok']:
                        reason=candidate.get('why') or 'unknown'
                        rejected[reason]=rejected.get(reason,0)+1
            details[color]=dict(candidate_counts=counts,passed_counts=passed,rejected=rejected)
        self._append('vote',side=side,frames=frames,voted=voted,selected=selected,details=details)
        self.log("탐색 진단 {} {}: {} · 확정 {}".format(self.station,side,self._json(details),
                 ','.join(c['color'] for c in selected) or '없음'))
