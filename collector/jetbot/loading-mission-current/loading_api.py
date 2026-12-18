"""The single-cube API. Bound to the JetBot loopback interface."""
import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

from control_diagnostics import control_stop_fields, observe_control_failures
from loading_mission import Slot,Stop,deliver,transfer

HERE=Path(__file__).resolve().parent
PROFILE=HERE/'loading_profile.json'


def request_recipe(profile,color,zone,layer):
    if not isinstance(color,str) or type(zone) is not int or type(layer) is not int:
        raise ValueError('color는 문자열, zone과 layer는 정수여야 합니다.')
    color={'빨강':'red','파랑':'blue','초록':'green'}.get(color.strip().lower(),color.strip().lower())
    if color not in ('red','blue','green') or zone not in (1,2,3) or layer not in (1,2,3):
        raise ValueError('color는 red, blue, green 중 하나이고 zone과 layer는 1~3이어야 합니다.')
    data=json.loads(profile.read_text(encoding='utf-8'))
    recipe=data.get('single_cube_recipes',{}).get('{}:{}'.format(zone,layer))
    if color!='red' or not recipe or color not in recipe['colors']:
        raise Stop('RECIPE_NOT_ENABLED','아직 이 색상과 적재 위치·층 조합의 동작을 보정하지 않았습니다.')
    return color,Slot(zone,layer),recipe


def single_lift_checkpoint(path,slot):
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    lifts=[v for v in rows if v.get('event')=='lift_verified' and v.get('source')=='warehouse']
    reach=[v for v in rows if v.get('event')=='reach_verified']
    if (not rows or rows[0].get('dest')!={'zone':slot.zone,'layer':slot.level} or
            rows[0].get('color')!='red' or rows[-1].get('code')!='ARM_STALLED' or
            len(lifts)!=1 or not reach or lifts[0].get('rise_px',0)<9 or
            any(v.get('event') in ('view_ready','placed','pad_aligned') and v.get('location')!='warehouse'
                for v in rows)):
        raise Stop('RESUME_LOG','창고에서 큐브 하나를 들어 올린 직후의 기록이 아닙니다.')
    photo=path.parent/Path(lifts[0]['image']).name
    if not photo.is_file():
        raise Stop('RESUME_LOG','들기 확인 영상이 없습니다.')
    return dict(single_lift=True,photo=photo,radial=float(reach[-1]['radial_mm']))


def single_bay_checkpoint(path,slot,checkpoint):
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    heights=[v for v in rows if v.get('event')=='transport_height_verified']
    if (not rows or rows[0].get('dest')!={'zone':slot.zone,'layer':slot.level} or
            rows[0].get('color')!='red' or len(heights)!=1 or
            any(v.get('event') in ('placed','seat_verified','released_unverified') for v in rows)):
        raise Stop('RESUME_LOG','큐브를 든 채 1번 앞에서 중단한 기록이 아닙니다.')
    pads=[v for v in rows if v.get('event')=='pad_aligned']
    if rows[-1].get('code')=='BAY_NOT_VISIBLE' and not pads and any(
            v.get('event')=='single_lift_resumed' for v in rows):
        return dict(bay='marker',radial=checkpoint['radial'])
    if rows[-1].get('code')=='WALL_SHIFT' and len(pads)==1 and any(
            v.get('event')=='fixed_landing_check' for v in rows):
        picture=path.parent/Path(pads[0]['image']).name
        if picture.is_file():
            return dict(bay='hover',radial=checkpoint['radial'],pad_photo=picture,pad_shift=pads[0]['shift_px'])
    raise Stop('RESUME_LOG','집게를 열기 전 멈춘 자세를 확인하지 못했습니다.')


def single_release_checkpoint(path,slot,checkpoint):
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    seat=[v for v in rows if v.get('event')=='seat_verified']
    if (checkpoint.get('bay')!='hover' or not rows or
            rows[0].get('dest')!={'zone':slot.zone,'layer':slot.level} or
            rows[0].get('color')!='red' or rows[-1].get('code')!='WALL_SHIFT' or
            not any(v.get('event')=='near_hover_resumed' for v in rows) or len(seat)!=1 or
            not -2.<=seat[0]['gap_mm']<=2.4 or abs(seat[0]['yaw_deg'])>6. or
            any(v.get('event') in ('placed','released_unverified') for v in rows)):
        raise Stop('RESUME_LOG','첫 집게 열기에서 중단된 기록을 확인하지 못했습니다.')
    return dict(checkpoint,partial_release=True,release_only=True)


def stack_short_checkpoint(path,slot):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    reaches=[v for v in rows if v.get('event')=='reach_verified']
    stalls=[v for v in rows if v.get('event')=='arm_stall']
    if (slot!=Slot(1,2) or not rows or rows[0].get('dest')!={'zone':1,'layer':2} or
            rows[0].get('color')!='red' or rows[-1].get('code')!='ARM_STALLED' or
            len(reaches)!=1 or len(stalls)!=1 or not 143.<=reaches[0]['radial_mm']<=155. or
            max(abs(a-b) for a,b in zip(stalls[0]['start'],reaches[0]['arm_ticks']))>5 or
            not all(v>=8 for v in (a-b for a,b in zip(stalls[0]['start'],stalls[0]['target']))) or
            any(v.get('event') in ('placed','lift_verified','transport_height_verified') for v in rows)):
        raise Stop('RESUME_LOG','2층 큐브를 창고에서 처음 들어 올리다가 멈춘 기록이 아닙니다.')
    return dict(stack_short=True,radial=reaches[0]['radial_mm'],pose=stalls[0]['actual'])


def legacy_place_cube(color,zone,layer,profile=PROFILE,log=None,bot_factory=None,resume_log=None,bay_log=None,
               release_log=None,stack_short_log=None,stack_raise_log=None,stack_bay_log=None,
               stack_hover_log=None,stack_recent_log=None,stack_release_log=None,far_approach_log=None,
               far_retry_log=None,far_lifted_log=None,far_retracted_log=None,third_bay_log=None):
    """Look at the warehouse, pick one cube, and place it in the requested slot."""
    color,slot,recipe=request_recipe(profile,color,zone,layer)
    if bot_factory is None:
        from loading_motion import Live
        bot_factory=Live
    if log is None:
        log=HERE/'runs'/('single-{}.jsonl'.format(uuid.uuid4().hex[:12]))
    log.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    def public(v):
        if isinstance(v,Slot):
            return {'zone':v.zone,'layer':v.level}
        if isinstance(v,dict):
            return {k:public(q) for k,q in v.items()}
        if isinstance(v,(list,tuple)):
            return [public(q) for q in v]
        return v
    with log.open('x',encoding='utf-8',buffering=1) as stream, observe_control_failures(lambda *a,**kw:emit(*a,**kw)):
        def emit(event,**data):
            row=public(dict(event=event,seconds=round(time.monotonic()-start,3),**data))
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        emit('started',color=color,dest=slot)
        try:
            checkpoint=single_lift_checkpoint(resume_log,slot) if resume_log is not None else None
            if far_approach_log is not None:
                rows=[json.loads(line) for line in far_approach_log.read_text().splitlines()]
                reaches=[r for r in rows if r.get('event')=='far_range_verified']
                if (checkpoint is not None or slot!=Slot(1,3) or not rows or
                        rows[0].get('dest')!={'zone':1,'layer':3} or rows[-1].get('code')!='ARM_TRACKING' or
                        len(reaches)!=1 or any(r.get('event') in ('far_open_approach','lift_verified','placed')
                                              for r in rows)):
                    raise Stop('RESUME_LOG','집기 전에 정지한 창고 안쪽의 기록이 아닙니다.')
                checkpoint=dict(far_approach=True,radial=float(reaches[0]['radial_mm']),bottom=reaches[0]['bottom_px'])
            if far_retry_log is not None:
                rows=[json.loads(line) for line in far_retry_log.read_text().splitlines()]
                frames=[r for r in rows if r.get('event')=='far_open_approach']
                if (not (checkpoint and checkpoint.get('far_approach')) or not rows or len(frames)!=1 or
                        rows[0].get('dest')!={'zone':1,'layer':3} or rows[-1].get('code')!='NO_VISUAL_LIFT' or
                        any(r.get('event') in ('far_retry_started','lift_verified','placed') for r in rows)):
                    raise Stop('RESUME_LOG','창고 안쪽 첫 집기의 미확인 기록이 아닙니다.')
                photo=far_retry_log.parent/Path(frames[0]['image']).name
                if not photo.is_file():raise Stop('RESUME_LOG','첫 집기 자세를 확인한 사진이 없습니다.')
                checkpoint=dict(far_retry=True,radial=checkpoint['radial'],photo=photo)
            if far_lifted_log is not None:
                rows=[json.loads(line) for line in far_lifted_log.read_text().splitlines()]
                h=[r for r in rows if r.get('event')=='far_open_approach']
                retry=[r for r in rows if r.get('event')=='far_retry_started']
                stopped=[r for r in rows if r.get('event')=='arm_stall']
                if (not (checkpoint and checkpoint.get('far_retry')) or not rows or
                        rows[0].get('dest')!={'zone':1,'layer':3} or len(h)!=1 or len(retry)!=1 or
                        len(stopped)!=1 or rows[-1].get('code')!='ARM_STALLED' or
                        any(r.get('event') in ('placed','lift_verified') for r in rows)):
                    raise Stop('RESUME_LOG','마지막 큐브 재시도에서 상승 중에 정지한 기록이 아닙니다.')
                photo=far_lifted_log.parent/Path(h[0]['image']).name
                if not photo.is_file():raise Stop('RESUME_LOG','재시도 집기 기준 사진이 없습니다.')
                checkpoint=dict(far_lifted=True,radial=retry[0]['radial_mm'],photo=photo,pose=stopped[0]['actual'])
            if far_retracted_log is not None:
                rows=[json.loads(line) for line in far_retracted_log.read_text().splitlines()]
                accepted=[r for r in rows if r.get('event')=='lift_verified' and r.get('rise_px',0)>=16]
                if (not (checkpoint and checkpoint.get('far_lifted')) or not rows or len(accepted)!=1 or
                        rows[0].get('dest')!={'zone':1,'layer':3} or rows[-1].get('code')!='ARM_TRACKING' or
                        any(r.get('event') in ('transport_height_verified','placed') for r in rows)):
                    raise Stop('RESUME_LOG','마지막 큐브를 든 채 운반 자세 전에서 정지한 기록이 아닙니다.')
                photo=far_retracted_log.parent/Path(accepted[0]['image']).name
                if not photo.is_file():raise Stop('RESUME_LOG','마지막 큐브 상승 증거가 없습니다.')
                checkpoint=dict(far_retracted=True,radial=checkpoint['radial'],photo=photo)
            if third_bay_log is not None:
                rows=[json.loads(line) for line in third_bay_log.read_text().splitlines()]
                if (not (checkpoint and checkpoint.get('far_retracted')) or not rows or
                        rows[0].get('dest')!={'zone':1,'layer':3} or
                        rows[-1].get('code') not in ('VISION_UNSTABLE','BAY_NOT_VISIBLE') or
                        not any(r.get('event')=='transport_height_verified' for r in rows) or
                        any(r.get('event') in ('stack3_seated','placed') for r in rows)):
                    raise Stop('RESUME_LOG','3층 큐브를 들고 운반 후 멈춘 기록이 아닙니다.')
                checkpoint=dict(third_bay=True,radial=checkpoint['radial'])
            if stack_short_log is not None:
                if checkpoint is not None:
                    raise Stop('RESUME_LOG','재개 지점은 하나만 사용할 수 있습니다.')
                checkpoint=stack_short_checkpoint(stack_short_log,slot)
            if stack_raise_log is not None:
                if checkpoint is None or not checkpoint.get('stack_short'):
                    raise Stop('RESUME_LOG','창고 집기 기록이 필요합니다.')
                rows=[json.loads(line) for line in stack_raise_log.read_text().splitlines()]
                if (not rows or rows[0].get('dest')!={'zone':1,'layer':2} or
                        rows[-1].get('code')!='CUBE_NOT_VISIBLE' or not any(
                            r.get('event')=='stack_lift_resumed' and r.get('rise_px',0)>=15 for r in rows) or
                        any(r.get('event') in ('transport_height_verified','pad_aligned','placed') for r in rows)):
                    raise Stop('RESUME_LOG','2층 큐브의 운반 전 상승 기록이 아닙니다.')
                checkpoint=dict(stack_raise=True,radial=checkpoint['radial'])
            if stack_bay_log is not None:
                rows=[json.loads(line) for line in stack_bay_log.read_text().splitlines()]
                if (not (checkpoint and checkpoint.get('stack_raise')) or not rows or
                        rows[0].get('dest')!={'zone':1,'layer':2} or
                        rows[-1].get('code') not in ('VISION_UNSTABLE','PAD_ALIGNMENT') or
                        not any(r.get('event')=='transport_height_verified' for r in rows) or
                        not any(r.get('event')=='pad_adjust' for r in rows) or
                        any(r.get('event') in ('stack_seated','placed') for r in rows)):
                    raise Stop('RESUME_LOG','높은 자리에서 1번 적재판을 확인하다 멈춘 기록이 아닙니다.')
                checkpoint=dict(stack_bay=True,radial=checkpoint['radial'])
            if stack_hover_log is not None:
                rows=[json.loads(line) for line in stack_hover_log.read_text().splitlines()]
                pads=[r for r in rows if r.get('event')=='stack_saved_pad_matched']
                if (not (checkpoint and checkpoint.get('stack_bay')) or not rows or
                        rows[0].get('dest')!={'zone':1,'layer':2} or len(pads)!=1 or
                        not any(r.get('event')=='stack_support_verified' for r in rows) or
                        rows[-1].get('code') not in ('VISION_UNSTABLE','STACK_ALIGNMENT','STACK_WINDOW') or
                        any(r.get('event') in ('stack_seated','placed') for r in rows)):
                    raise Stop('RESUME_LOG','놓기 전 2층 받침을 확인한 기록이 아닙니다.')
                photo=stack_hover_log.parent/Path(pads[0]['image']).name
                if not photo.is_file():raise Stop('RESUME_LOG','2층 하강 전 기준 사진이 없습니다.')
                checkpoint=dict(stack_hover=True,radial=checkpoint['radial'],photo=photo)
            if stack_recent_log is not None:
                rows=[json.loads(line) for line in stack_recent_log.read_text().splitlines()]
                stops=[r for r in rows if r.get('event')=='stack_hover']
                if (not (checkpoint and checkpoint.get('stack_hover')) or not rows or not stops or
                        rows[0].get('dest')!={'zone':1,'layer':2} or
                        rows[-1].get('code') not in ('VISION_UNSTABLE','ARM_STALLED','STACK_WINDOW') or
                        any(r.get('event') in ('stack_seated','placed') for r in rows)):
                    raise Stop('RESUME_LOG','2층 하강 중에 관찰한 마지막 기준이 아닙니다.')
                checkpoint['recent']=stops[-1]
            if stack_release_log is not None:
                rows=[json.loads(line) for line in stack_release_log.read_text().splitlines()]
                h=[r for r in rows if r.get('event')=='stack_hover']
                seats=[r for r in rows if r.get('event')=='stack_seated']
                if (not (checkpoint and checkpoint.get('stack_hover')) or not rows or not h or len(seats)!=1 or
                        rows[0].get('dest')!={'zone':1,'layer':2} or rows[-1].get('code')!='VISION_UNSTABLE' or
                        not -1.8<=seats[0]['gap_mm']<=2.2 or abs(seats[0]['lateral_mm'])>3.7 or
                        abs(seats[0]['depth_mm'])>4.3 or any(r.get('event')=='placed' for r in rows)):
                    raise Stop('RESUME_LOG','2층 안착을 확인한 뒤 집게를 열다 멈춘 기록이 아닙니다.')
                picture=stack_release_log.parent/Path(h[-1]['image']).name
                if not picture.is_file():raise Stop('RESUME_LOG','2층 안착 사진이 없습니다.')
                checkpoint.update(stack_release=True,seat_photo=picture)
            if bay_log is not None:
                if checkpoint is None:
                    raise Stop('RESUME_LOG','창고 집기 기록이 필요합니다.')
                checkpoint=single_bay_checkpoint(bay_log,slot,checkpoint)
            if release_log is not None:
                if checkpoint is None:
                    raise Stop('RESUME_LOG','창고 집기와 적재 위치 기록이 필요합니다.')
                checkpoint=single_release_checkpoint(release_log,slot,checkpoint)
            opts=dict(resume=checkpoint) if checkpoint is not None else {}
            adapter=bot_factory(profile,threading.Event(),emit,log.with_suffix(''),**opts)
            adapter.single_cube_recipe=recipe
            with adapter as bot:
                if checkpoint is None:
                    evidence=transfer(bot,'warehouse',slot,emit)
                elif checkpoint.get('far_approach'):
                    hold=bot.pick_far_after_stop(checkpoint)
                    evidence=deliver(bot,'warehouse',slot,hold,emit)
                elif checkpoint.get('far_retry'):
                    hold=bot.retry_far_after_stop(checkpoint)
                    evidence=deliver(bot,'warehouse',slot,hold,emit)
                elif getattr(bot,'resume_release_pending',False):
                    evidence=bot.finish_taught_release(slot)
                    emit('placed',source='warehouse',dest=slot,evidence=evidence)
                elif getattr(bot,'resume_hover_pending',False):
                    evidence=bot.place(slot,bot.held)
                    emit('placed',source='warehouse',dest=slot,evidence=evidence)
                elif checkpoint.get('stack_bay') or checkpoint.get('stack_hover') or checkpoint.get('third_bay'):
                    evidence=bot.place(slot,bot.held)
                    emit('placed',source='warehouse',dest=slot,evidence=evidence)
                else:
                    evidence=deliver(bot,'warehouse',slot,bot.held,emit)
            emit('finished',dest=slot,evidence=evidence)
            return dict(status='placed',color=color,zone=zone,layer=layer,log=log.name,evidence=evidence)
        except (Stop,OSError,RuntimeError,ValueError,InterruptedError) as e:
            code=getattr(e,'code','STOPPED')
            error_fields=control_stop_fields(e)
            emit('stopped',code=code,**error_fields)
            return dict(status='stopped',code=code,log=log.name,**error_fields)


def place_cube(color, zone, layer, **options):
    """Public Python entry point for any taught red, green or blue destination."""
    from cube_transfer import execute
    return execute(color, zone, layer, **options)


def warehouse_view(**options):
    """Open the jaws, raise the arm and verify the warehouse view without picking."""
    from cube_transfer import execute
    return execute(None,None,None,warehouse_view_only=True,**options)


def loading_zone_approach(zone, layer=1, color='red', **options):
    """Position an already-held cube above a taught slot without releasing it."""
    from cube_transfer import execute
    return execute(color,zone,layer,loading_approach_only=True,**options)


def place_held_cube(color, zone, layer, **options):
    """Align and place a verified held cube from the raised loading-side view."""
    from cube_transfer import execute
    return execute(color,zone,layer,held_placement_only=True,**options)


def handler(run):
    admission=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,row):
            body=json.dumps(row,ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path=='/health':
                self.reply(200,{'status':'ready'})
            else:
                self.reply(404,{'status':'not_found'})

        def do_POST(self):
            if self.path!='/api/place-cube':
                self.reply(404,{'status':'not_found'})
                return
            if self.headers.get('Origin') or self.headers.get_content_type()!='application/json':
                self.reply(403,{'status':'forbidden'})
                return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=1024:
                    raise ValueError('요청 크기가 올바르지 않습니다.')
                self.connection.settimeout(3)
                data=json.loads(self.rfile.read(size).decode('utf-8'))
                if not isinstance(data,dict) or set(data)!= {'color','zone','layer'}:
                    raise ValueError('color, zone, layer만 지정해 주세요.')
            except (ValueError,UnicodeError,OSError) as e:
                self.reply(400,{'status':'invalid','reason':str(e)})
                return
            if not admission.acquire(blocking=False):
                self.reply(409,{'status':'busy'})
                return
            try:
                result=run(**data)
                status={'placed':200,'not_found':404}.get(result['status'],409)
            except ValueError as e:
                status,result=400,dict(status='invalid',reason=str(e))
            except Stop as e:
                status,result=409,dict(status='stopped',code=e.code,**control_stop_fields(e))
            finally:
                admission.release()
            self.reply(status,result)

        def log_message(self,*args):
            pass
    return Handler


class LocalServer(ThreadingMixIn,HTTPServer):
    allow_reuse_address=True
    daemon_threads=False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8081)
    parser.add_argument('--continue-lift',type=Path)
    parser.add_argument('--bay-checkpoint',type=Path)
    parser.add_argument('--release-checkpoint',type=Path)
    parser.add_argument('--continue-layer2-grip',type=Path)
    parser.add_argument('--continue-layer3-far',type=Path)
    parser.add_argument('--layer3-far-retry',type=Path)
    parser.add_argument('--layer3-far-lifted',type=Path)
    parser.add_argument('--layer3-far-retracted',type=Path)
    parser.add_argument('--layer3-bay-checkpoint',type=Path)
    parser.add_argument('--layer2-raise-checkpoint',type=Path)
    parser.add_argument('--layer2-bay-checkpoint',type=Path)
    parser.add_argument('--layer2-hover-checkpoint',type=Path)
    parser.add_argument('--layer2-recent-hover',type=Path)
    parser.add_argument('--layer2-release-checkpoint',type=Path)
    args=parser.parse_args()
    if args.continue_layer3_far is not None:
        result=legacy_place_cube('red',1,3,far_approach_log=args.continue_layer3_far,far_retry_log=args.layer3_far_retry,
                          far_lifted_log=args.layer3_far_lifted,far_retracted_log=args.layer3_far_retracted,
                          third_bay_log=args.layer3_bay_checkpoint)
        print(json.dumps(result,ensure_ascii=False))
        return 0 if result['status']=='placed' else 2
    if args.continue_layer2_grip is not None:
        result=legacy_place_cube('red',1,2,stack_short_log=args.continue_layer2_grip,
                          stack_raise_log=args.layer2_raise_checkpoint,stack_bay_log=args.layer2_bay_checkpoint,
                          stack_hover_log=args.layer2_hover_checkpoint,stack_recent_log=args.layer2_recent_hover,
                          stack_release_log=args.layer2_release_checkpoint)
        print(json.dumps(result,ensure_ascii=False))
        return 0 if result['status']=='placed' else 2
    if args.continue_lift is not None:
        result=legacy_place_cube('red',1,1,resume_log=args.continue_lift,bay_log=args.bay_checkpoint,
                          release_log=args.release_checkpoint)
        print(json.dumps(result,ensure_ascii=False))
        return 0 if result['status']=='placed' else 2
    with LocalServer(('127.0.0.1',args.port),handler(place_cube)) as server:
        server.serve_forever()


if __name__=='__main__':
    raise SystemExit(main())
