"""Real supplier bridge. Motion starts only after an operator starts a central job.

Uses the existing JetBot vision, grasp and road controller; no simulated successes.
Local commits create durable events before any arm/road recovery can fail.
"""
import argparse
import hashlib
import json
import time
import uuid
from pathlib import Path
from dispatch.client import APIError,Client,single_instance

COLORS=('red','blue','green')


class SupplierBridge:
    def __init__(self,central,jetbot,state_path,destination):
        self.central,self.jet,self.path,self.destination=central,jetbot,Path(state_path),destination
        self.state=self.load() if self.path.exists() else dict(session=None,seq=0,cycle=None)
        self.seen=dict(station=None,phase=None,station_at=time.monotonic(),phase_at=time.monotonic())

    def position(self,local):
        # 12/08: where the JetBot is, for the LCD map only. Ages (not clock times) so the server stamps them itself.
        now=time.monotonic()
        for k in ('station','phase'):
            v=local.get('current_station' if k=='station' else 'phase')
            if v!=self.seen[k]:self.seen[k]=v;self.seen[k+'_at']=now
        # 12/09: per-station stock as registered on the JetBot screen, for the LCD detail map and NEXT guess.
        stations={k:dict(role=v.get('role'),inventory={c:(v.get('inventory') or {}).get(c,0) for c in COLORS},
                         needs_check=bool(v.get('needs_check')))
                  for k,v in (local.get('stations') or {}).items() if isinstance(v,dict)}
        return dict(station=self.seen['station'],phase=self.seen['phase'],
                    heading=(local.get('settings') or {}).get('physical_heading'),
                    station_age=round(now-self.seen['station_at'],2),phase_age=round(now-self.seen['phase_at'],2),
                    stations=stations)

    def forward_records(self,local):
        # 12/11: operation records (run start/end, pick attempts, lap failures) -> central.
        # Separate from the pick/drop outbox, so a record problem never holds back stock sync or dispatch.
        done=[]
        for rec in (local.get('record_events') or [])[:20]:
            body={k:rec.get(k) for k in ('event_id','kind','run_id','job_id','ts','data')}
            try:
                self.central.call('/robots/me/records',body)
            except APIError as exc:
                if exc.status>=500 or exc.status in (401,403):break   # central not ready: keep it, try next tick
                print('기록 전송 제외: '+str(exc),flush=True)         # malformed record: drop it, never retry forever
            done.append(rec['event_id'])
        if done:self.jet.call('/record-ack',dict(event_ids=done))

    def forward_photos(self,local):
        # 12/11: failure photos, after their records. A few per tick so the dispatch loop stays quick.
        done=[]
        for p in (local.get('photo_events') or [])[:3]:
            try:
                data=self.jet.fetch('/record-photo?id=%d'%p['id'])
            except APIError as exc:
                if exc.status==404:done.append(p['id']);print('사진 없음(젯봇에서 지워짐): '+p['event_id'],flush=True);continue
                break
            except OSError:
                break
            if hashlib.sha256(data).hexdigest()!=p.get('sha256'):break          # damaged on the way: fetch again next tick
            try:
                self.central.upload('/robots/me/photos',data,dict(event_id=p['event_id'],name=p['name'],sha256=p['sha256']),
                                    'image/png' if p['name'].endswith('.png') else 'image/jpeg')
            except APIError as exc:
                if exc.status>=500 or exc.status in (401,403):break                # central not ready: keep it
                if exc.body.get('error')=='record_missing':continue               # its record is not in yet: next tick
                print('사진 전송 제외: '+str(exc),flush=True)                       # malformed: drop, never retry forever
            except OSError:
                break
            done.append(p['id'])
        if done:self.jet.call('/photo-ack',dict(ids=done))

    def load(self):
        text=self.path.read_text(encoding='utf-8')
        try:return json.loads(text)
        except ValueError:
            # 12/23: two bridges wrote this file at once and left a tail behind the real state. Keep the state.
            state=json.JSONDecoder().raw_decode(text)[0]
            self.path.with_suffix('.broken.json').write_text(text,encoding='utf-8')
            print('상태 파일 복구: '+str(self.path),flush=True)
            return state

    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps(self.state),encoding='utf-8');tmp.replace(self.path)

    def connect(self):
        if not self.state['session']:
            self.state['session']=self.central.call('/robots/me/session',{})['session'];self.save()
        snap=self.central.call('/state')
        if snap['destination']!=self.destination:
            self.central.call('/supplier/config',dict(destination=self.destination),'PUT')

    def stop_owned(self,local):
        cycle=self.state['cycle']
        if cycle and local.get('busy') and ((local.get('mission') or {}).get('external') or {}).get('cycle_id')==cycle['id']:
            self.jet.call('/stop',{})

    def tick(self):
        local=self.jet.call('/state')
        try:
            snap=self.central.call('/state')
        except (OSError,APIError):
            self.stop_owned(local)
            raise
        self.jet.call('/dispatch-status',dict(jobs=[{k:j[k] for k in ('id','status','layout','placed','supplied','reason')} for j in [j for j in snap['jobs'] if not j.get('deleted')][:10]]))
        destination=local.get('dispatch_destination')
        if destination and destination!=self.destination and not self.state['cycle']:
            self.central.call('/supplier/config',dict(destination=destination),'PUT')
            self.destination=destination
        self.state['seq']+=1;self.save()
        cycle=self.state['cycle']
        mission=local.get('mission') or {};ext=mission.get('external') or {}
        own=bool(cycle and ext.get('cycle_id')==cycle['id'])
        sources=[v for k,v in local['stations'].items() if v['role']=='pickup' and k!=self.destination]
        counts={c:sum(v['inventory'][c] for v in sources) for c in COLORS}
        stock_check=any(v.get('needs_check') and any(v['inventory'].values()) for v in sources)
        can_rearm=bool(ext and local.get('dispatch_capabilities',{}).get('continuation_ready') and
                       local.get('phase')=='completed' and local.get('location_source')=='detected')
        registered=local.get('preparation',{}).get('border_registered')
        capability=local.get('dispatch_capabilities',{}).get('durable_events')
        # The local controller deliberately marks grip state uncertain while closing,
        # opening or verifying the gripper. Its running worker owns that transition
        # and its retry policy. Do not turn the transient flag into an external stop.
        local_transition=bool(own and local.get('busy') and local.get('phase') in
                              ('preparing','searching','picking','transporting','waiting_handoff','placing','recovering_transport'))
        review_required=bool(local.get('needs_robot_review') and not local_transition)
        ready=bool(local.get('mode')=='hardware' and capability and local.get('initialized') and registered and
                   not review_required and
                   (local.get('preparation',{}).get('start_confirmed') or own or can_rearm) and
                   (not local.get('busy') or own))
        if own and local.get('phase') in ('error','stopped') and not local.get('carrying') and not local.get('preparation',{}).get('start_confirmed'):
            ready=False;reasons_pending='공급 실패 후 출발 위치·준비 재확인 필요'
        else:reasons_pending=''
        reasons=[]
        if reasons_pending:reasons.append(reasons_pending)
        if not local.get('initialized'):reasons.append('공급 UI에서 자세 초기화 필요')
        if not registered:reasons.append('테두리 등록 필요')
        if not local.get('preparation',{}).get('start_confirmed') and not own and not can_rearm:reasons.append('공급 UI에서 실제 출발 칸 적용 필요')
        if local.get('busy') and not own:reasons.append('공급 UI의 독립 작업 실행 중')
        if not capability:reasons.append('실물 연동 확장 미설치')
        if review_required:reasons.append('실제 물건 상태 확인 필요')
        # 12/01: say why the JetBot stopped (e.g. lap without a pick) so the central pause shows the real cause.
        if local.get('phase') in ('error','stopped') and local.get('alert'):reasons.insert(0,'젯봇: '+str(local['alert'])[:200])
        self.central.call('/robots/me/status',dict(session=self.state['session'],seq=self.state['seq'],
                          ready=ready,mode='hardware',reason=' · '.join(reasons) or '실제 JetBot 연결',
                          position=self.position(local)),'PUT')
        self.forward_records(local)
        self.forward_photos(local)
        # Sync authoritative hardware inventory every tick, but never before its
        # durable physical pick/drop outbox has reached the central ledger.
        if not local.get('dispatch_events'):
            self.central.call('/supplier/stock',dict(session=self.state['session'],seq=self.state['seq'],counts=counts,
                              needs_check=stock_check,events_drained=True),'PUT')
        if not local.get('busy') and not local.get('dispatch_events'):
            empty=bool(local.get('initialized') and not local.get('carrying') and not local.get('needs_robot_review'))
            for deleted in [j for j in snap['jobs'] if j.get('deleted')==1]:
                self.jet.call('/dispatch-delete',dict(job_id=deleted['id']))
                if cycle and cycle['job_id']==deleted['id']:
                    self.state['cycle']=None;self.save();cycle=None;own=False
                self.central.call('/supplier/delete-ack',dict(job_id=deleted['id'],session=self.state['session'],
                    empty_confirmed=empty))
                if not empty:
                    # 12/10: ended while holding a block. Remember it and confirm again once the JetBot is
                    # empty ('물건 내려놓음 · 운반 상태 정리'), so the old carry record stops blocking new jobs.
                    self.state.setdefault('carry_left',[]);self.state['carry_left'].append(deleted['id']);self.save()
            if empty and self.state.get('carry_left'):
                for job_id in list(self.state['carry_left']):
                    try:
                        self.central.call('/supplier/delete-ack',dict(job_id=job_id,session=self.state['session'],empty_confirmed=True))
                    except APIError as exc:
                        print('운반 기록 정리 실패: '+str(exc),flush=True)
                    self.state['carry_left'].remove(job_id)
                self.save()
            local_mission=local.get('mission') or {}
            if cycle and any(j['id']==cycle['job_id'] and j['status']=='ended' for j in snap['jobs']) and not local.get('carrying'):
                self.jet.call('/dispatch-delete',dict(job_id=cycle['job_id']))
                if cycle.get('token') and snap['zone']['owner']=='supplier' and snap['zone']['state']=='granted':
                    self.central.call('/robots/me/zone/cancel',dict(token=cycle['token']))
                self.state['cycle']=None;self.save();return
        if cycle:
            job=next((j for j in snap['jobs'] if j['id']==cycle['job_id']),None)
            if not own and job and job['status']=='running' and ready and not local.get('busy'):
                self.jet.call('/dispatch-start',cycle['body'])
                return
            if own and local.get('busy'):
                hard=(not job or job.get('deleted') or job['status'] not in ('running','paused') or
                      (job['status']!='running' and str(job.get('reason','')).startswith('운영자')))
                if hard:
                    self.stop_owned(local)
                else:
                    # 12/01: requirement "finish the current action, then stop at the next decision point".
                    # The cycle holds one block; it is completed and no new cycle starts while paused.
                    self.jet.call('/dispatch-heartbeat',dict(cycle_id=cycle['id']))
                    if job and job['status']=='paused' and cycle.get('fault_sent') and ready:
                        # 12/08: the JetBot stopped by its own failure and the operator handled it on the
                        # JetBot screen ('멈춘 작업 이어서 시작' / 운반 재개). Resume central too.
                        try:
                            self.central.call('/robots/me/resume',dict(job_id=job['id']))
                            cycle['fault_sent']=False;self.save()
                        except APIError as exc:
                            print('중앙 자동 재개 대기: '+str(exc),flush=True)
                    if local.get('phase')=='waiting_handoff' and job and job['status']=='running':
                        # 12/08: the handoff square is checked only now, with the block in hand at the drop station.
                        if not cycle.get('token'):
                            try:
                                zone=self.central.call('/robots/me/zone/acquire',dict(job_id=job['id']))
                            except APIError as exc:
                                if cycle.get('wait')!=str(exc):
                                    cycle['wait']=str(exc);self.save();print('인계 칸 대기: '+str(exc),flush=True)
                                zone=None
                            if zone:
                                cycle['token']=zone['token'];cycle.pop('wait',None);self.save()
                        if cycle.get('token'):
                            self.jet.call('/dispatch-drop-permit',dict(cycle_id=cycle['id']))
            # Only physically confirmed, unacknowledged local records are forwarded.
            for event in local.get('dispatch_events',[]):
                if event['cycle_id']!=cycle['id']:continue
                payload=dict(event_id=event['event_id'],session=self.state['session'],kind=event['kind'],
                             cycle_id=cycle['id'],job_id=event['job_id'],slot=event['slot'],attempt=event['attempt'])
                if event['kind']=='drop':payload['zone_token']=cycle['token']
                self.central.call('/robots/me/events',payload)
                if event['kind']=='drop':cycle['delivered']=True;self.save()
                self.jet.call('/dispatch-ack',dict(event_ids=[event['event_id']]))
            if own and not local.get('busy'):
                if cycle.get('delivered') and local['phase']=='completed':
                    # A time gate for the simulated collector, not a claim that the chassis left.
                    if cycle.get('token') and snap['zone']['owner']=='supplier':
                        coll=next((r for r in snap.get('robots',[]) if r.get('id')=='collector'),{})
                        if coll.get('mode')=='simulation':
                            self.central.call('/robots/me/zone/simulation-handoff',dict(token=cycle['token'],arm_clear_confirmed=True))
                        else:
                            # 12/07: real collector. JetBot only reaches into the square with its arm and the
                            # local phase 'completed' means the arm is back, so the square is clear for the collector.
                            self.central.call('/robots/me/zone/exit',dict(token=cycle['token'],exit_confirmed=True))
                    self.state['cycle']=None;self.save()
                elif local['phase'] in ('error','stopped','carrying_recovery'):
                    if job and job['status']=='paused':
                        cycle['fault_sent']=True;self.save()
                    if job and job['status']=='running' and cycle.get('fault_sent'):
                        if local.get('carrying'):
                            self.jet.call('/resume-transport',{})
                            cycle['fault_sent']=False;self.save()
                        elif ready:
                            if cycle.get('token') and snap['zone']['owner']=='supplier' and snap['zone']['state']=='granted':
                                self.central.call('/robots/me/zone/cancel',dict(token=cycle['token']))
                            self.state['cycle']=None;self.save()
                    elif job and job['status']=='running':
                        self.central.call('/robots/me/fault',dict(job_id=job['id'],reason=local.get('alert') or '공급 작업 중단'))
                        cycle['fault_sent']=True;self.save()
            return
        # Real supplier owns the stock snapshot. Failed/missing events cannot silently
        # overwrite the central running ledger: the server rejects mismatching totals.
        command=self.central.call('/robots/me/commands')
        if not ready or not command['job'] or not command['candidates']:return
        job=command['job']
        candidates=[u for u in command['candidates'] if u['state']=='demand']
        if not candidates:return
        # 12/08: a JetBot with the drop gate waits for the handoff square at the drop station, so the
        # square is acquired only there. An older JetBot drops at once: keep the old early grant.
        gate=local.get('dispatch_capabilities',{}).get('drop_gate')
        token=None if gate else self.central.call('/robots/me/zone/acquire',dict(job_id=job['id']))['token']
        cid=uuid.uuid4().hex
        accepted=self.central.call('/robots/me/supply-cycle',dict(cycle_id=cid,job_id=job['id'],
                    session=self.state['session'],zone_token=token))
        items=[dict(color=c,quantity=sum(u['color']==c for u in accepted['units'])) for c in COLORS if any(u['color']==c for u in accepted['units'])]
        body=dict(destination=self.destination,direction=local['settings']['physical_heading'],items=items,
                  external=dict(cycle_id=cid,job_id=job['id'],units=accepted['units']))
        self.state['cycle']=dict(id=cid,job_id=job['id'],token=token,body=body,delivered=False)
        self.save()  # Persist exact request before sending; a lost start ACK must not repeat motion.
        self.jet.call('/dispatch-start',body)


class JetBotClient(Client):
    def call(self,path,body=None,method=None):
        # Reuse stdlib API client while the existing JetBot routes have no v1 prefix.
        import urllib.request,urllib.error
        headers={'Authorization':'Bearer '+self.key}
        if body is not None:headers['Content-Type']='application/json'
        r=urllib.request.Request(self.url+'/api'+path,data=None if body is None else json.dumps(body).encode('utf-8'),headers=headers,method=method or ('GET' if body is None else 'POST'))
        try:
            with urllib.request.urlopen(r,timeout=self.timeout) as res:return json.load(res)
        except urllib.error.HTTPError as exc:
            data=json.load(exc);raise APIError(exc.code,dict(message=data.get('error') or data.get('message') or str(exc.code)))

    def fetch(self,path):
        # 12/11: raw bytes (failure photo)
        import urllib.request,urllib.error
        r=urllib.request.Request(self.url+'/api'+path,headers={'Authorization':'Bearer '+self.key})
        try:
            with urllib.request.urlopen(r,timeout=max(self.timeout,15)) as res:return res.read()
        except urllib.error.HTTPError as exc:
            try:data=json.load(exc)
            except ValueError:data={}
            raise APIError(exc.code,dict(message=data.get('error') or str(exc.code)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jetbot-url',default='http://70.12.230.131:8890')
    p.add_argument('--central-url',default='http://127.0.0.1:8900')
    p.add_argument('--data-dir',required=True)
    p.add_argument('--destination',required=True)
    p.add_argument('--jetbot-key-file',required=True)
    args=p.parse_args();data=Path(args.data_dir)
    lock=single_instance(data/'real-supplier.lock')   # kept open until exit
    keys=json.loads((data/'credentials.json').read_text())
    bridge=SupplierBridge(Client(args.central_url,keys['supplier']),JetBotClient(args.jetbot_url,Path(args.jetbot_key_file).read_text().strip()),data/'real-supplier.json',args.destination)
    bridge.connect()
    print('Real supplier bridge connected; waiting for central operator start.',flush=True)
    try:
        while True:
            try:bridge.tick()
            except (OSError,ValueError,KeyError,APIError) as exc:print('동기화/동작 대기: '+str(exc),flush=True)
            time.sleep(1)
    except KeyboardInterrupt:pass


if __name__=='__main__':main()
