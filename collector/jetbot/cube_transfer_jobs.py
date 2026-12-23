"""Dashboard job admission and progress; all robot motion lives in the child."""
import json
import os
import signal
import subprocess
import sys
import threading
import uuid
from pathlib import Path


from collector_bridge_api import BridgeState, ListenActivity, valid_cube, valid_job


STAGES = {
    'preparing_travel': '창고를 볼 준비 중',
    'warehouse_view_ready': '팔을 든 상태로 창고 주시 완료',
    'view_ready': '창고 또는 적재 구역 정렬 완료',
    'color_found': '선택한 색을 찾았습니다',
    'target_selected': '집을 큐브를 정했습니다',
    'pick_start': '큐브를 집는 중',
    'warehouse_shoulder_lead_verified': '큐브 집기 성공 확인',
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
        self.bridge = BridgeState(self.app)
        self.activity = ListenActivity()
        self.stationary = lambda: False
        if self.bridge.state['busy']:
            self.state=dict(self.bridge.state,external=True)

    def bridge_status(self):
        with self.lock:
            return self.bridge.public()

    def record_external(self, ip, method, path, status, reply, cube):
        with self.lock:
            self.activity.record(ip,method,path,status,reply,cube)
            self.activity.update_job(self.bridge.state)

    def dashboard_status(self, include_activity=False):
        with self.lock:
            current=self.bridge.state if self.bridge.state['busy'] else self.state
            result=dict(current,listen=self.bridge.listen,review=bool(current.get('review')))
            if include_activity:
                self.activity.update_job(self.bridge.state)
                result['activity']=self.activity.snapshot()
            return result

    def set_listen(self,enabled):
        with self.lock:
            if self.state['busy'] or self.bridge.state['busy']:
                raise RuntimeError('작업 종료와 인계 구역 확인 후 모드를 바꿀 수 있습니다.')
            self.bridge.listen=enabled

    def local_blocked(self):
        with self.lock:
            return self.bridge.listen or self.bridge.state['busy']

    def confirm_exit(self,payload):
        with self.lock:
            b=self.bridge
            if (self.process is not None or not b.state.get('review')
                    or b.state['job_id']!=payload.get('job_id') or not self.stationary()):
                raise RuntimeError('정지 상태와 퇴장 확인 대상 작업을 확인하세요.')
            b.complete(b.state['outcome'],b.state['outcome_reason'])
            self.activity.update_job(b.state)
            self.state=dict(self.state,**b.public())
            self.state.pop('review',None)

    def start_external(self,payload):
        if not valid_cube(payload):
            raise ValueError('color는 red, blue, green 중 하나, zone과 layer는 1~3 정수여야 합니다.')
        return self._start([payload['color'],str(payload['zone']),str(payload['layer'])],
                           'transfer',payload,external=True)

    def stop_external(self,payload):
        if not valid_job(payload):
            raise ValueError('job_id 문자열이 필요합니다.')
        with self.lock:
            state=self.bridge.state
            if not state['busy'] or state['job_id']!=payload['job_id']:
                raise RuntimeError('진행 중인 외부 작업 ID와 다릅니다.')
            self._stop_locked()
            return self.bridge.public()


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

    def resume_lift(self,payload):
        if not valid_job(payload):
            raise ValueError('재개할 작업을 지정하세요.')
        return self._start([], 'transfer', {}, external=True, resume_job=payload['job_id'])

    def _start(self,args,prefix,fields,external=False,resume_job=None):
        with self.lock:
            previous=self.bridge.state
            resume_bay=False
            if resume_job is not None:
                resume_bay=(previous.get('event')=='lift_verified' and previous.get('at_target')
                            and not any(previous.get(k) for k in ('seated','released','withdrawn','stopping')))
                early_lift=(previous.get('initial_lift_only') and previous.get('event')=='lift_verified'
                            and not previous.get('at_target'))
                if not (external and self.process is None and previous.get('review')
                        and previous['busy'] and previous.get('outcome')=='stopped'
                        and previous.get('job_id')==resume_job and (previous.get('event') is None or early_lift or resume_bay)
                        and not previous.get('lift_resume_log') and self.state.get('job_id')==resume_job
                        and len(resume_job)==12 and all(c in '0123456789abcdef' for c in resume_job)):
                    raise RuntimeError('재개 가능한 창고 상승 작업이 아닙니다.')
                if resume_bay:
                    prior=self.app/'loading-test-runs'/('transfer-'+resume_job+'.jsonl')
                    if not prior.is_file() or not self.stationary():
                        raise RuntimeError('멈춘 적재 기록과 차체 정지를 확인하세요.')
                    rows=[json.loads(line) for line in prior.read_text().splitlines()]
                    if (not rows or rows[-1].get('code')!='ARM_STALLED'
                            or not any(r.get('event')=='arm_descent_stalled' for r in rows)):
                        raise RuntimeError('하강 정체로 멈춘 작업이 아닙니다.')
                fields={k:previous.get(k) for k in ('color','zone','layer')}
                if not valid_cube(fields):
                    raise ValueError('기존 적재 요청을 확인할 수 없습니다.')
                args=[fields['color'],str(fields['zone']),str(fields['layer']),'--resume-warehouse-job',resume_job]
            elif self.bridge.listen!=external:
                raise RuntimeError('현재 Listen 설정에서 허용되지 않는 요청입니다.')
            elif self.state['busy'] or self.bridge.state['busy']:
                raise RuntimeError('다른 젯봇 작업이 진행 중입니다.')
            release=self.app/'loading-mission-current'/'cube_transfer.py'
            if not release.is_file():
                raise RuntimeError('자동 적재 코드가 설치되어 있지 않습니다.')
            log_id=uuid.uuid4().hex[:12]
            job_id=resume_job or log_id
            run_log=self.app/'loading-test-runs'/(prefix+'-'+log_id+'.jsonl')
            argv=[sys.executable,'-u',str(release.resolve()),*args,'--log',str(run_log)]
            if resume_job:
                state=dict(fields,job_id=job_id,status='running',busy=True,event=previous.get('event'),
                           stage='창고에서 집은 큐브 상승 재개',reason=None,lift_resume_log=log_id)
                if resume_bay:
                    state.update(stage='적재판 위치 확인 후 하강 재개',at_target=True,empty_high=False)
                if early_lift:
                    state['initial_lift_only']=True
                self.bridge.save(state)
            elif external:
                self.bridge.begin(job_id,fields)
            try:
                process=self.launcher(
                    argv,cwd=str(self.app),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                    env={k:v for k,v in os.environ.items() if k!='CUBE_CONTROL_TOKEN'},
                    stderr=None,universal_newlines=True)
            except Exception:
                if external:
                    if previous['job_id']:
                        self.bridge.save(previous)
                    else:
                        self.bridge.path.unlink()
                        self.bridge.state=previous
                raise
            self.process=process
            stage=('들고 있는 큐브와 운반 자세 확인 중' if fields.get('operation')=='loading_approach'
                   else '창고 주시를 시작합니다')
            if resume_job:
                self.bridge.listen=True
                stage=self.bridge.state['stage']
            self.state=dict(status='running',busy=True,job_id=job_id,stage=stage,**fields)
            if external:
                self.state.update(external=True)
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
                    if isinstance(event.get('progress'),dict):
                        update=event['progress']
                        stage=STAGES.get(update.get('event'))
                        if update.get('event')=='view_ready':
                            stage=('창고에서 선택한 색을 찾는 중' if update.get('location')=='warehouse'
                                   else '적재 구역 정렬 완료')
                        if update.get('event')=='mission_stage':
                            stage={'align_loading_zone':'적재 구역으로 이동 중',
                                   'approach_loading_target':'집게를 닫은 채 놓기 직전까지 하강 중'}.get(update.get('stage'))
                        with self.lock:
                            if stage and self.state['status']=='running':
                                self.state['stage']=stage
                            if self.state.get('external'):
                                self.bridge.progress(update,stage)
                    if isinstance(event.get('result'),dict):
                        result=event['result']
        finally:
            rc=process.wait()
            with self.lock:
                if result is None:
                    if self.state['status']=='stopping':
                        result=dict(status='cancelled',reason='큐브 옮기기를 멈췄습니다.')
                    else:
                        result=dict(status='stopped',reason='젯봇 작업이 결과를 남기기 전에 종료됐습니다.')
                self.process=None
                if self.state.get('external'):
                    if rc and result.get('status')=='placed':
                        result=dict(status='stopped',reason='실행 프로세스가 비정상 종료됐습니다.')
                    try:
                        stopped=self.stationary()
                    except Exception:
                        stopped=False
                    self.bridge.finish(result,stopped)
                    self.activity.update_job(self.bridge.state)
                    self.state.update(self.bridge.public())
                else:
                    self.state.update(result,busy=False)

    def stop(self, payload=None):
        with self.lock:
            if self.process is not None:
                if (payload or {}).get('job_id', self.state['job_id']) != self.state['job_id']:
                    raise RuntimeError('이전 작업의 정지 요청입니다.')
                self._stop_locked()
            return dict(self.state)

    def _stop_locked(self):
        if self.process is None or self.state['status']=='stopping':
            return
        stage='큐브 옮기기를 멈추는 중'
        self.state.update(status='stopping',stage=stage)
        if self.state.get('external'):
            self.bridge.state.update(stopping=True,stage=stage)
        self.process.send_signal(signal.SIGTERM)

    def shutdown(self):
        self.stop()
        if self.thread is not None:
            self.thread.join(timeout=6.)
