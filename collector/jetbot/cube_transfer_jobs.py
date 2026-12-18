"""Dashboard job admission and progress; all robot motion lives in the child."""
import json
import signal
import subprocess
import sys
import threading
import uuid
from pathlib import Path


STAGES = {
    'preparing_travel': '창고를 볼 준비 중',
    'warehouse_view_ready': '팔을 든 상태로 창고 주시 완료',
    'view_ready': '창고 또는 적재 구역 정렬 완료',
    'color_found': '선택한 색을 찾았습니다',
    'target_selected': '집을 큐브를 정했습니다',
    'pick_start': '큐브를 집는 중',
    'lift_verified': '큐브를 들어 올렸습니다',
    'transport_height_verified': '적재 구역으로 이동 중',
    'seat_verified': '요청한 층에 내려놓는 중',
    'placement_verified': '큐브를 놓았습니다',
}


class CubeTransferJobs:
    def __init__(self, app, launcher=subprocess.Popen):
        self.app = Path(app)
        self.launcher = launcher
        self.lock = threading.Lock()
        self.process = None
        self.thread = None
        self.state = dict(status='idle', busy=False)

    def status(self):
        with self.lock:
            return dict(self.state)

    def start(self, payload):
        if set(payload) != {'color','zone','layer'}:
            raise ValueError('색·적재 구역·층만 지정해 주세요.')
        color, zone, layer = (payload[k] for k in ('color','zone','layer'))
        if not isinstance(color,str) or color.strip().lower() not in (
                'r','g','b','red','green','blue','빨강','초록','파랑'):
            raise ValueError('색은 R·G·B 중에서 선택하세요.')
        if type(zone) is not int or type(layer) is not int or zone not in (1,2,3) or layer not in (1,2,3):
            raise ValueError('구역과 층은 1~3 중에서 선택하세요.')
        return self._start([color,str(zone),str(layer)],'transfer',
                           dict(color=color,zone=zone,layer=layer))

    def start_warehouse(self,payload):
        if payload != {}:
            raise ValueError('창고 주시에는 인수가 필요하지 않습니다.')
        return self._start(['--warehouse-view'],'warehouse-view',dict(operation='warehouse_view'))

    def start_loading_approach(self,payload):
        if 'zone' not in payload or set(payload)-{'zone','layer','color'}:
            raise ValueError('적재 구역과 필요하면 층·큐브 색을 지정해 주세요.')
        zone,layer,color=payload['zone'],payload.get('layer',1),payload.get('color','red')
        if type(zone) is not int or type(layer) is not int or zone not in (1,2,3) or layer not in (1,2,3):
            raise ValueError('구역과 층은 1~3 중에서 선택하세요.')
        if not isinstance(color,str) or color.strip().lower() not in (
                'r','g','b','red','green','blue','빨강','초록','파랑'):
            raise ValueError('색은 R·G·B 중에서 선택하세요.')
        return self._start(['--loading-approach',color,str(zone),str(layer)],'loading-approach',
                           dict(operation='loading_approach',zone=zone,layer=layer,color=color))

    def _start(self,args,prefix,fields):
        with self.lock:
            if self.state['busy']:
                raise RuntimeError('다른 젯봇 작업이 진행 중입니다.')
            release=self.app/'loading-mission-current'/'cube_transfer.py'
            if not release.is_file():
                raise RuntimeError('자동 적재 코드가 설치되어 있지 않습니다.')
            job_id=uuid.uuid4().hex[:12]
            run_log=self.app/'loading-test-runs'/(prefix+'-'+job_id+'.jsonl')
            process=self.launcher(
                [sys.executable,'-u',str(release.resolve()),*args,'--log',str(run_log)],
                cwd=str(self.app),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                stderr=None,universal_newlines=True)
            self.process=process
            stage=('들고 있는 큐브와 운반 자세 확인 중' if fields.get('operation')=='loading_approach'
                   else '창고 주시를 시작합니다')
            self.state=dict(status='running',busy=True,job_id=job_id,stage=stage,**fields)
            self.thread = threading.Thread(target=self._collect,args=(process,))
            self.thread.start()
            return dict(self.state)

    def _collect(self, process):
        result = None
        try:
            with process.stdout:
                for line in process.stdout:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event,dict):
                        continue
                    if 'progress' in event:
                        update=event['progress']
                        stage=STAGES.get(update.get('event'))
                        if update.get('event')=='view_ready':
                            stage=('창고에서 선택한 색을 찾는 중' if update.get('location')=='warehouse'
                                   else '적재 구역 정렬 완료')
                        if update.get('event')=='mission_stage':
                            stage={'align_loading_zone':'적재 구역으로 이동 중',
                                   'approach_loading_target':'집게를 닫은 채 놓기 직전까지 하강 중'}.get(update.get('stage'))
                        if stage:
                            with self.lock:
                                if self.state['status'] == 'running':
                                    self.state['stage'] = stage
                    if isinstance(event.get('result'),dict):
                        result=event['result']
        finally:
            process.wait()
            with self.lock:
                if result is None:
                    if self.state['status']=='stopping':
                        result=dict(status='cancelled',reason='큐브 옮기기를 멈췄습니다.')
                    else:
                        result=dict(status='stopped',reason='젯봇 작업이 결과를 남기기 전에 종료됐습니다.')
                self.state.update(result,busy=False)
                self.process=None

    def stop(self, payload=None):
        with self.lock:
            if self.process is not None:
                if (payload or {}).get('job_id', self.state['job_id']) != self.state['job_id']:
                    raise RuntimeError('이전 작업의 정지 요청입니다.')
                self.state.update(status='stopping',stage='큐브 옮기기를 멈추는 중')
                self.process.send_signal(signal.SIGTERM)
            return dict(self.state)

    def shutdown(self):
        self.stop()
        if self.thread is not None:
            self.thread.join(timeout=6.)
