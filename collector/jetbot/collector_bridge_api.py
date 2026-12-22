"""State for the collector bridge. The dashboard job lock serializes all writes."""
import json
import os
from pathlib import Path
import tempfile


def valid_cube(body):
    return (isinstance(body,dict) and set(body)=={'color','zone','layer'}
            and body['color'] in ('red','blue','green')
            and all(type(body[k]) is int and 1<=body[k]<=3 for k in ('zone','layer')))


def valid_job(body):
    return (isinstance(body,dict) and set(body)=={'job_id'}
            and isinstance(body['job_id'],str) and bool(body['job_id'].strip()))


def environment():
    # Optional, private environment file for the JetBot's standalone launcher.
    path=Path.home()/'.config/jetbot/bridge.env'
    if path.is_file():
        if path.stat().st_mode & 0o077 or path.stat().st_uid!=os.getuid():
            raise RuntimeError('bridge.env 소유자와 접근 권한(600)을 확인하세요.')
        for line in path.read_text(encoding='utf-8').splitlines():
            key,sep,value=line.partition('=')
            if sep and key in ('CUBE_CONTROL_TOKEN','CUBE_DASHBOARD_IPS'):
                os.environ.setdefault(key,value)
    return os.environ.get('CUBE_CONTROL_TOKEN',''),set(
        ip.strip() for ip in os.environ.get('CUBE_DASHBOARD_IPS','').split(',') if ip.strip())


class BridgeState:
    def __init__(self, app):
        self.path=Path(app)/'loading-test-runs'/'bridge-state.json'
        self.listen=False
        self.state=dict(job_id=None,status='idle',busy=False,event=None,stage='대기',reason=None)
        if self.path.exists():
            saved=json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(saved.get('busy'),bool) or not saved.get('job_id'):
                raise ValueError('브리지 작업 기록을 확인하세요.')
            self.state=saved
            if saved['busy'] and not saved.get('review'):
                self.review('stopped','관제 서버가 재시작되어 이전 동작 결과를 확인할 수 없습니다.')

    def save(self, state):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile('w',dir=str(self.path.parent),encoding='utf-8',delete=False) as f:
            json.dump(state,f,ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name,str(self.path))
        self.state=state

    def public(self):
        return {k:self.state[k] for k in ('job_id','status','busy','event','stage','reason')}

    def begin(self,job_id,fields):
        self.save(dict(fields,job_id=job_id,status='running',busy=True,event=None,
                       stage='창고 주시를 시작합니다',reason=None))

    def progress(self,row,stage):
        name=row.get('event')
        target=dict(zone=self.state['zone'],layer=self.state['layer'])
        if name=='view_ready' and row.get('location')=='warehouse':
            self.state['empty_high']=True
        elif name in ('pick_start','target_selected') or (name=='mission_stage' and row.get('stage')=='grasp_cube'):
            self.state['empty_high']=False
        elif name=='view_ready' and row.get('location')==target and self.state['event']=='lift_verified':
            self.state['at_target']=True
        elif name=='seat_verified' and self.state.get('at_target'):
            self.state['seated']=True
        elif name=='cube_released' and self.state.get('seated'):
            self.state['released']=True
        elif name=='post_placement_lift_verified' and self.state.get('released'):
            self.state['withdrawn']=True
        elif name=='lift_verified' and row.get('source')=='warehouse':
            self.state['empty_high']=False
            self.save(dict(self.state,event='lift_verified'))
        if stage and not self.state.get('stopping'):
            self.state['stage']=stage

    def review(self,status,reason):
        self.save(dict(self.state,review=True,outcome=status,outcome_reason=reason,
                       stage='작업 상태 확인 필요',
                       reason=(reason+' ' if reason else '')+'팔 복귀 또는 정지 미확인. 자동 진행을 차단했습니다. 연결된 장비를 멈추고 작업 공간을 확인하세요.'))

    def finish(self,result,stopped):
        status=result.get('status')
        reason=result.get('reason') or result.get('code')
        evidence=result.get('evidence') or {}
        check=evidence.get('placement_check') or {}
        # Single JetBot cell: use measured arm withdrawal, never elapsed time.
        clear=(self.state.get('withdrawn') and evidence.get('parked') is True
               and evidence.get('warehouse_ready') is True)
        if status=='placed':
            if not clear:
                status,reason='stopped','집기·안착·집게 열림·빈 팔 복귀 순서를 확인하지 못했습니다.'
            elif check.get('verified') and (not check.get('upright') or not check.get('unmoved')):
                status,reason='stopped','집게 회수 후 영상에서 큐브가 기울거나 움직였습니다.'
        elif status not in ('not_found','stopped','cancelled'):
            status='stopped'
        if status!='placed' and not reason:
            reason={'cancelled':'정지 요청으로 취소됐습니다.','not_found':'요청한 색을 찾지 못했습니다.'}.get(status,'작업이 중단됐습니다.')
        if not stopped:
            self.review(status,'정지 미확인. '+(reason or ''))
        elif (clear or evidence.get('handoff_exit_verified') is True or
              (self.state.get('empty_high') and self.state['event'] is None)):
            self.complete(status,reason)
        else:
            self.review(status,reason)

    def complete(self,status,reason):
        self.save(dict(job_id=self.state['job_id'],busy=False,status=status,
                       stage={'placed':'적재 후 빈 팔 복귀 완료','not_found':'큐브 없음',
                              'cancelled':'취소 완료','stopped':'정지 완료'}[status],
                       reason=reason,event='placement_verified' if status=='placed' else self.state['event']))
