"""Standalone on-robot loading job. No operator, agent, or server callback in its loop."""
import argparse
import json
import signal
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

if __name__ == '__main__':
    sys.modules['loading_mission'] = sys.modules[__name__]

HERE = Path(__file__).resolve().parent
if (HERE.parent / 'look-around' / 'app').is_dir():
    sys.path.insert(0, str(HERE.parent / 'look-around' / 'app'))
    sys.path.insert(0, str(HERE.parent / 'loading-test'))
else:
    sys.path.insert(0, str(HERE.parent))
if (HERE/'control_diagnostics.py').is_file():
    sys.path.insert(0,str(HERE))

from control_diagnostics import control_stop_fields, observe_control_failures


class Stop(RuntimeError):
    def __init__(self, code, message, *, details=None):
        self.code=code
        if details is not None:
            self.details=details
        super().__init__(message)


class NoLift(Stop):
    """A verified failure to lift. Recovery must independently see it on the floor."""


class PickTargetLost(Stop):
    """A stationary frame no longer identifies the candidate after alignment."""
    def __init__(self, box, direction):
        super().__init__('PICK_TARGET_LOST','차체 정렬 중 같은 큐브의 위치를 다시 확인하지 못했습니다.')
        self.box=dict(box)
        self.direction=direction


class JawLateralTrim(Stop):
    """An open, supported cube needs its measured sideways error corrected."""
    def __init__(self,mm,*,near_base_realign=False):
        super().__init__('JAW_CENTER_NOT_VERIFIED','집게와 큐브의 좌우 중심이 아직 맞지 않습니다.')
        self.mm=float(mm)
        self.near_base_realign=near_base_realign


class Slot(NamedTuple):
    zone: int
    level: int


# Deposit order is physical, not the order in which counts are reported.
SCENARIO_2 = (Slot(1, 1), Slot(2, 1), Slot(1, 2))


def transfer(robot, source, dest, emit, selected=None):
    hold = pick_from_source(robot,source,dest,emit,selected)
    return deliver(robot,source,dest,hold,emit)


def pick_from_source(robot, source, dest, emit, selected=None):
    if source=='warehouse' and hasattr(robot,'pick_from_warehouse'):
        if selected is None and hasattr(robot,'detect_warehouse_cube'):
            emit('mission_stage',stage='warehouse_align')
            face=getattr(robot,'face_warehouse',None)
            if face is None:
                robot.view('warehouse')
            else:
                face()
            emit('mission_stage',stage='recognize_cube')
            first=robot.detect_warehouse_cube()
            emit('mission_stage',stage='grasp_cube')
            return robot.pick_from_warehouse(dest,emit,first=first)
        return robot.pick_from_warehouse(dest,emit,selected)
    # Preflight happens before the first closing command, including on retry.
    if selected is None:
        robot.view(source)
        target = robot.find(source)
    else:
        target = selected
    emit('target_selected', source=source, dest=dest)
    plan = robot.plan_pick(source, target)
    for attempt in (1, 2):
        emit('pick_start', source=source, dest=dest, attempt=attempt)
        try:
            hold = robot.pick(plan)
        except NoLift as err:
            emit('lift_failed', source=source, dest=dest, attempt=attempt, reason=str(err))
            # This also opens a supported cube on the final failure. It must
            # never open a cube whose support cannot be confirmed.
            robot.leave_failed_pick(plan)
            if source=='warehouse':
                raise
            if attempt == 2:
                raise Stop('PICK_RETRY_EXHAUSTED', str(err)) from err
            target = robot.find(source, same=target)
            plan = robot.plan_pick(source, target, retry=True)
        else:
            break
    return hold


def deliver(robot,source,dest,hold,emit):
    # A transport failure is not a grasp retry. A dropped object could be anywhere.
    emit('mission_stage',stage='lift_to_transport')
    robot.raise_for_transport(hold)
    emit('mission_stage',stage='align_loading_zone',dest=dest)
    robot.view(dest, hold=hold)
    emit('mission_stage',stage='stack_cube',dest=dest)
    record = robot.place(dest, hold)
    emit('placed', source=source, dest=dest, evidence=record)
    return record


def scenario_two(robot, emit, restore=True, resumed=False):
    # Start on the source side. Destination occupancy/support is checked
    # immediately before lowering the held cube, from its actual drop pose.
    placed = []
    first = None
    if resumed:
        if getattr(robot,'resume_hover_pending',False):
            record=robot.place(SCENARIO_2[0],robot.held)
            emit('placed',source='warehouse',dest=SCENARIO_2[0],evidence=record)
        else:
            deliver(robot,'warehouse',SCENARIO_2[0],robot.held,emit)
        placed.append(SCENARIO_2[0])
    else:
        robot.view('warehouse')
        first = robot.find('warehouse', count=3)
    for slot in SCENARIO_2[len(placed):]:
        transfer(robot, 'warehouse', slot, emit, selected=first)
        placed.append(slot)
        first = None
    emit('scenario_placed', counts={'1': 2, '2': 1, '3': 0})
    if restore:
        for slot in reversed(placed):
            transfer(robot, slot, 'warehouse', emit)
            emit('returned', source=slot)
    return dict(outcome='complete', placed=placed, returned=len(placed) if restore else 0)


def near_checkpoint(path):
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if (not rows or rows[-1].get('code')!='LIFT_UNCERTAIN' or
            any(r.get('event') in ('placed','returned','lift_verified','released_unverified') for r in rows)):
        raise Stop('RESUME_LOG','가까운 첫 큐브의 짧은 상승 직후 중단한 기록만 이어갈 수 있습니다.')
    def unique(event):
        found=[r for r in rows if r.get('event')==event]
        if len(found)!=1:
            raise Stop('RESUME_LOG','기록에서 가까운 첫 큐브를 하나로 확인하지 못했습니다.')
        return found[0]
    near=unique('near_bottom_visible')
    started=unique('pick_start')
    reach=unique('reach_verified')
    if (unique('started').get('scenario')!=2 or started.get('source')!='warehouse' or
            started.get('dest')!={'zone':1,'layer':1} or started.get('attempt')!=1 or
            reach.get('retry') is not False or not 133.<=reach.get('radial_mm',0)<=143. or
            not 631<=near.get('tilt_tick',0)<=647):
        raise Stop('RESUME_LOG','기록이 시나리오 2의 첫 근거리 집기 상태와 맞지 않습니다.')
    photo=path.parent/Path(near['image']).name
    if not photo.is_file():
        raise Stop('RESUME_LOG','처음 집기 전 영상 파일이 없어 이어갈 수 없습니다.')
    return dict(photo=photo,radial=reach['radial_mm'],tilt=near['tilt_tick'])


def bay_checkpoint(path):
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if not rows:
        raise Stop('RESUME_LOG','이전 적재장 접근 기록이 비어 있습니다.')
    stage=rows[-1].get('code')
    proof='near_lift_resumed' if stage=='BAY_NOT_VISIBLE' else 'near_bay_resumed'
    pads=[r for r in rows if r.get('event')=='pad_aligned']
    if (stage not in ('BAY_NOT_VISIBLE','VISION_UNSTABLE','PAD_ALIGNMENT','CUBE_NOT_VISIBLE','WALL_SHIFT') or
            sum(r.get('event')==proof for r in rows)!=1 or
            len(pads)!=(1 if stage in ('CUBE_NOT_VISIBLE','WALL_SHIFT') else 0) or
            any(r.get('event') in ('placed','returned','seat_verified') for r in rows)):
        raise Stop('RESUME_LOG','1번 적재장에 접근하는 동안 멈춘 첫 큐브 기록만 이어갈 수 있습니다.')
    if stage=='WALL_SHIFT':
        pad=pads[0]
        photo=path.parent/Path(pad['image']).name
        shift=pad.get('shift_px',[])
        if (pad.get('slot')!={'zone':1,'layer':1} or not photo.is_file() or
                len(shift)!=2 or not all(type(v) in (float,int) and abs(v)<=14 for v in shift)):
            raise Stop('RESUME_LOG','1번 적재판의 정렬 프레임과 위치가 기록과 맞지 않습니다.')
        return dict(bay='hover',pad_photo=photo,pad_shift=shift)
    return dict(bay='marker' if stage=='BAY_NOT_VISIBLE' else 'floor')


def release_checkpoint(path):
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    ready=[r for r in rows if r.get('event')=='seat_verified']
    if (not rows or rows[-1].get('code')!='VISION_UNSTABLE' or len(ready)!=1 or
            ready[0].get('dest')!={'zone':1,'layer':1} or
            any(r.get('event') in ('placed','returned','released_unverified') for r in rows)):
        raise Stop('RESUME_LOG','1번 바닥에서 처음 집게를 연 직후 멈춘 기록이 아닙니다.')
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--scenario', choices=('2',), default='2')
    parser.add_argument('--zone', type=int, choices=(1, 2))
    parser.add_argument('--layer', type=int, choices=(1, 2), default=1)
    parser.add_argument('--keep-loaded', action='store_true',
                        help='For a scenario diagnostic, leave successfully loaded cubes in the bays.')
    parser.add_argument('--resume-near-lift',type=Path,
                        help='Resume only a verified held first cube from a short-lift stop log.')
    parser.add_argument('--resume-near-bay',type=Path,
                        help='Verify a held first cube stopped while approaching zone 1.')
    parser.add_argument('--resume-near-release',type=Path,
                        help='Recheck a partially released first cube and correct its inset once.')
    parser.add_argument('--profile', type=Path, default=HERE / 'loading_profile.json')
    parser.add_argument('--log', type=Path, default=HERE / 'runs' /
                        ('scenario2-{}.jsonl'.format(time.time_ns() if hasattr(time, 'time_ns') else int(time.time()*1000))))
    args = parser.parse_args(argv)
    if args.zone == 2 and args.layer != 1:
        parser.error('Only the first layer in zone 2 has a verified profile')
    if args.resume_near_lift and (not args.execute or args.zone):
        parser.error('--resume-near-lift requires --execute --scenario 2')
    if args.resume_near_bay and not args.resume_near_lift:
        parser.error('--resume-near-bay also requires the original --resume-near-lift log')
    if args.resume_near_release and not args.resume_near_bay:
        parser.error('--resume-near-release also requires the original --resume-near-bay log')
    if not args.execute:
        from loading_motion import preflight
        print(json.dumps(preflight(args.profile), ensure_ascii=False))
        return 0
    cancel = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: cancel.set())
    args.log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    def serial(value):
        if isinstance(value, Slot):
            return {'zone': value.zone, 'layer': value.level}
        raise TypeError(type(value).__name__)
    def public(data):
        if isinstance(data, Slot):
            return serial(data)
        if isinstance(data, dict):
            return {k:public(v) for k,v in data.items()}
        if isinstance(data, (list,tuple)):
            return [public(v) for v in data]
        return data
    with args.log.open('x',encoding='utf-8',buffering=1) as log, observe_control_failures(lambda *a,**kw:emit(*a,**kw)):
        def emit(event, **data):
            row = {'event': event, 'seconds': round(time.monotonic()-start, 3), **data}
            line = json.dumps(public(row), ensure_ascii=False)
            log.write(line+'\n')
            print(line, flush=True)
        try:
            from loading_motion import Live
            resume=near_checkpoint(args.resume_near_lift) if args.resume_near_lift else None
            if args.resume_near_bay:
                resume.update(bay_checkpoint(args.resume_near_bay))
            if args.resume_near_release:
                if resume['bay']!='hover':
                    raise Stop('RESUME_LOG','첫 하강의 적재판 정렬 기록도 필요합니다.')
                resume['partial_release']=release_checkpoint(args.resume_near_release)
            with Live(args.profile, cancel, emit, args.log.with_suffix(''),resume=resume) as bot:
                emit('started', scenario=None if args.zone else 2)
                if args.zone:
                    slot = Slot(args.zone, args.layer)
                    bot.check_destination(slot)
                    transfer(bot, 'warehouse', slot, emit)
                    result = dict(outcome='complete', placed=[slot], returned=0)
                else:
                    result = scenario_two(bot,emit,restore=not args.keep_loaded,resumed=resume is not None)
            emit('finished', **result)
            return 0
        except (Stop, OSError, RuntimeError, ValueError, InterruptedError) as err:
            emit('stopped',code=getattr(err,'code','STOPPED'),**control_stop_fields(err))
            return 2


if __name__ == '__main__':
    sys.exit(main())
