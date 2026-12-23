"""Side-effect-free observations of checks already evaluated by a control guard."""
from contextlib import contextmanager
import os
import math
import sys
import threading
import traceback


_observer = threading.local()


@contextmanager
def observe_control_failures(emit):
    previous = getattr(_observer, 'emit', None)
    _observer.emit = emit
    try:
        yield
    finally:
        _observer.emit = previous


@contextmanager
def collect_control_rejections():
    """Keep one frame's rejected predicates without emitting a log per frame."""
    previous=getattr(_observer,'rejections',None)
    records={}
    _observer.rejections=records
    try:
        yield records
    finally:
        _observer.rejections=previous


def record_floor_tag_rejection(reason,measurement):
    """Let stable() count rejects and retain the last reading per cause."""
    records=getattr(_observer,'rejections',None)
    if records is None:
        return False
    records[reason]=dict(floor_tags=measurement)
    return True


def _floor_tag_summary(reason,record):
    data=record['floor_tags']
    label={'floor_tag_displacement':'마커 이동량','floor_tag_pair_disagreement':'두 마커 이동량 차이',
           'guides_and_tags_disagree':'유도선과 마커 이동량 차이','guide_displacement':'유도선 이동량'}[reason]
    if reason=='guide_displacement':
        shifts='좌우 {dx_px:+g}px 상하 {dy_px:+g}px'.format(**data)
    else:
        shifts=', '.join('{id}번 Δx {dx_px:+g}px Δy {dy_px:+g}px'.format(**item) for item in data['markers'])
    violations=['{} {:g}px > 상한 {:g}px ({:g}px 초과)'.format(axis,value,limit,excess)
                for axis,value,limit,excess in zip(('좌우','상하'),data['actual_abs_xy_px'],
                                                   data['limit_xy_px'],data['excess_xy_px']) if excess>0]
    return '{} 탈락 {}회, 마지막 측정 {} | {}'.format(label,record['count'],shifts,', '.join(violations))


def _value(value):
    kind = type(value)
    if kind in (int, bool, type(None)):
        return value
    if kind is float:
        return value if math.isfinite(value) else str(value)
    if kind.__module__=='numpy' and kind.__name__ in ('float16','float32','float64','int16','int32','int64','uint16','uint32','uint64'):
        return _value(int(value) if 'int' in kind.__name__ else float(value))
    if kind.__module__=='numpy' and kind.__name__=='bool_':
        return bool(value)
    if kind in (tuple, list) and len(value)<=10 and all(type(v) in (int,float,bool,type(None)) for v in value):
        return [_value(v) for v in value]
    # Do not retain images, device objects, request bodies, or arbitrary strings.
    return '<{}>'.format(kind.__name__)


_TELEMETRY_LOCALS = (
    'actual', 'actual_load', 'raw_load', 'load', 'expected', 'expected_tick', 'width_delta', 'goal', 'target',
    'pose', 'q', 'q0', 'start', 'end', 'radial', 'vertical', 'remaining', 'error_px', 'signed', 'accepted',
    'limit', 'lo', 'hi', 'minimum', 'maximum', 'tolerance', 'max_step_px', 'timeout', 'required_frames',
    'last_frame_id', 'step', 'attempt', 'tries', 'count', 'stalls', 'stalled', 'hits')


def _measurement(value):
    value = _value(value)
    if type(value) in (bool, int, float, list):
        return value
    return None


def _numeric_locals(values):
    return {key:value for key in _TELEMETRY_LOCALS if key in values
            for value in (_measurement(values[key]),) if value is not None}


def _numeric_fields(data, prefix='', depth=0):
    """Flatten bounded structured details, never images, strings or full guards."""
    if type(data) is not dict or depth>=4:
        return
    for key,raw in data.items():
        if not isinstance(key,str) or not key.isidentifier() or key.startswith('_') or key in (
                'control_failures','rejected_guards','stop_diagnostic','diagnostic_summary'):
            continue
        name=prefix+key
        if type(raw) is dict:
            yield from _numeric_fields(raw,name+'.',depth+1)
        else:
            value=_measurement(raw)
            if value is not None:
                yield name,value


def _show(value):
    if type(value) is list:
        return '['+', '.join(_show(v) for v in value)+']'
    if type(value) is float:
        return format(value,'.7g')
    if type(value) is bool:
        return '참' if value else '거짓'
    return str(value)


def _comparison_summary(check):
    operands=check.get('operands',())
    values=[part['value'] for part in operands]
    ops=check.get('operators',())
    if len(values)==3 and all(type(v) in (int,float) for v in values):
        if ops in (('<','<'),('<','<='),('<=','<'),('<=','<=')):
            return '{}={}, 하한 {} ({}), 상한 {} ({})'.format(
                operands[1]['expression'],_show(values[1]),_show(values[0]),ops[0],_show(values[2]),ops[1])
    readings=[]
    for part in operands:
        value=part['value']
        if type(value) in (bool,int,float,list) and part['expression']!=str(value):
            readings.append('{}={}'.format(part['expression'],_show(value)))
    text=check['expression']
    if readings:
        text+=' ['+', '.join(readings[:4])+']'
    if ops and len(operands)<len(ops)+1:
        text+=' (뒤 조건은 평가되지 않음)'
    return text


def stop_diagnostic(details, guards, readings, origin):
    """Compact rendering with structured evidence available to API clients."""
    details=details or {}
    condition=details.get('stop_condition') or details.get('observation')
    if not isinstance(condition,str) or not condition.isidentifier():
        condition=None
    # The innermost guard decides the stop. If it is a named boolean, use
    # the comparisons executed when that name was calculated, not a re-read.
    guard=guards[-1] if guards else None
    checks=[]
    if guard and guard.get('decision') is not None:
        decision=guard['decision']
        predicates=[decision]
        bindings=guard.get('bindings',{})
        bound=bindings.get(decision['expression'])
        if bound:
            predicates.extend(bound['checks'][-2:])
        for check in predicates:
            checks.append(dict(expression=check['expression'],result=check['result'],
                               operands=check.get('operands',[]),operators=check.get('operators',())))
    values={}
    for name,value in _numeric_fields(details):
        values[name]=value
        if len(values)>=24:
            break
    vision=details.get('vision_window')
    if type(vision) is dict:
        # Prefer the two readings that explain a streak failure, plus any
        # per-axis spread beyond its numeric tolerance.
        scores=(('longest_valid_streak',vision.get('longest_valid_streak')),
                ('required_frames',vision.get('required_frames')),
                ('missing_frames',vision.get('missing_frames')),('timeout_s',vision.get('timeout_s')))
        values.update((key,val) for key,val in scores if type(val) in (int,float))
        condition=condition or vision.get('reason')
    rejections=vision.get('rejected_guards',{}) if type(vision) is dict else {}
    repeated=None
    if rejections:
        branch,record=max(rejections.items(),key=lambda item:item[1].get('count',0))
        decision=record.get('guard',{}).get('decision')
        if decision is not None:
            repeated=dict(branch=branch,count=record.get('count',0),decision=decision)
    scored=[name for name in values if any(t in name for t in (
        'actual','limit','allowed','measured','maximum','minimum','delta','expected','target','spread','streak','required'))]
    names=list(dict.fromkeys(scored+list(values)))
    summary=[]
    if condition:
        summary.append(condition)
    if type(vision) is dict and 'longest_valid_streak' in values and 'required_frames' in values:
        summary.append('연속 유효 영상 {}장 / 필요 {}장'.format(values['longest_valid_streak'],values['required_frames']))
    marker_failures=[(name,r) for name,r in rejections.items() if 'floor_tags' in r]
    if marker_failures:
        summary.append(_floor_tag_summary(*max(marker_failures,key=lambda item:item[1]['count'])))
    if repeated is not None:
        summary.append('가장 잦은 영상 탈락 {}회, {}'.format(repeated['count'],_comparison_summary(repeated['decision'])))
    if checks:
        summary.extend('{} → {}'.format(_comparison_summary(check),_show(check['result'])) for check in checks)
    facts=values or readings
    fact_names=names[:6] if values else list(readings)[:5]
    if fact_names:
        summary.append(', '.join('{}={}'.format(name,_show(facts[name])) for name in fact_names))
    if not summary:
        summary.append('실패 위치에 기록된 실측값이나 수치 기준 없음')
    return dict(origin=origin,condition=condition,summary=' | '.join(summary),checks=checks,
                measurements=values,local_readings=readings,most_frequent_vision_rejection=repeated)


class ControlChecks:
    def __init__(self):
        self.active = {}

    def begin(self, branch, condition):
        self.active[branch] = dict(branch=branch, condition=condition, checks=[], pending=[])
        return True

    def value(self, branch, expression, value):
        self.active[branch]['pending'].append(dict(expression=expression, value=_value(value)))
        return value

    def _save_check(self,branch,expression,result,operators):
        trace = self.active[branch]
        check=dict(expression=expression,result=result,operands=trace['pending'])
        if operators:
            check['operators']=operators
        trace['checks'].append(check)
        trace['pending'] = []

    def test(self, branch, expression, result, operators=()):
        result = bool(result)
        self._save_check(branch,expression,result,operators)
        return result

    def record(self,branch,expression,result,operators=()):
        # Named boolean assignments can return non-booleans. In particular,
        # never ask a custom object or NumPy array for its truth value here.
        self._save_check(branch,expression,_value(result),operators)
        return result

    def snapshot(self,branch,outcome):
        # Older instrumented guards can refer to a pre-edit source line.
        # A missing diagnostic must not turn a rejected frame into a job failure.
        if branch not in self.active:
            return dict(branch=branch,condition='diagnostic_branch_missing',checks=[],
                        condition_result=outcome,decision=None,missing_trace=True)
        trace = dict(self.active[branch])
        trace.pop('pending', None)
        trace['condition_result'] = outcome
        trace['decision'] = trace['checks'][-1] if trace['checks'] else None
        names={name for c in trace['checks'] for name in
               [c['expression']]+[part['expression'] for part in c['operands']]}
        bound={name:{'condition':self.active['@'+name]['condition'], 'checks':self.active['@'+name]['checks']}
               for name in sorted(names) if '@'+name in self.active}
        if bound:
            trace['bindings']=bound
        return trace

    def reject(self,path,result):
        records=getattr(_observer,'rejections',None)
        if records is not None and (result is None or result is False):
            branch,outcome=path[-1]
            if branch in records or len(records)<18:
                records[branch]=dict(guard=self.snapshot(branch,outcome),
                                     enclosing=[self.snapshot(b,v) for b,v in path[:-1]])
        return result

    def raise_with(self, branch, outcome, error, *, parents=()):
        trace=self.snapshot(branch,outcome)
        enclosing=[self.snapshot(b,v) for b,v in parents]
        history = list(getattr(error, 'control_checks', ()))
        error.control_checks = history + enclosing + [trace]
        return self._report(branch,error,sys._getframe(1).f_locals,trace,enclosing)

    def raise_at(self, branch, error):
        return self._report(branch,error,sys._getframe(1).f_locals,None,[])

    @staticmethod
    def _report(branch,error,values,trace,enclosing):
        emit = getattr(_observer, 'emit', None)
        # A diagnostic write must never prevent the original stop.
        try:
            readings=_numeric_locals(values)
            details=getattr(error,'details',None)
            error.control_readings=readings
            if emit is not None:
                diagnostic=stop_diagnostic(details,[trace] if trace else [],readings,branch)
                emit('control_condition_failed',code=getattr(error,'code',type(error).__name__),
                     reason=str(error),branch=branch,guard=trace,enclosing=enclosing,diagnostic=diagnostic,
                     diagnostic_summary=diagnostic['summary'])
        except Exception:
            pass
        return error


def control_error_details(error):
    """Report the actual evaluated guard, and keep the original cause across retries."""
    details = dict(getattr(error, 'details', None) or {})
    causes = []
    seen = set()
    current = error
    while current is not None and id(current) not in seen and len(causes) < 5:
        seen.add(id(current))
        exc_tb=current.__traceback__
        frames = traceback.extract_tb(exc_tb)
        if frames:
            at = frames[-1]
            origin = dict(module=os.path.basename(at.filename), function=at.name, line=at.lineno)
        else:
            origin = None
        cause=dict(code=getattr(current, 'code', type(current).__name__), message=str(current),
                   origin=origin, guards=getattr(current, 'control_checks', []))
        recorded=getattr(current,'details',None)
        readings=getattr(current,'control_readings',None)
        if readings is None and exc_tb is not None:
            while exc_tb.tb_next is not None:
                exc_tb=exc_tb.tb_next
            readings=_numeric_locals(exc_tb.tb_frame.f_locals)
        cause['diagnostic']=stop_diagnostic(recorded,cause['guards'],readings or {},origin)
        if recorded and current is not error:
            cause['details']=recorded
        causes.append(cause)
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    details['control_failures'] = causes
    if causes:
        details['stop_diagnostic']=causes[0]['diagnostic']
    return details


def control_stop_fields(error):
    """Same readable result in the JSONL log and in the API response."""
    details=control_error_details(error)
    diagnostic=details['stop_diagnostic']
    return dict(reason=str(error),diagnostic_summary=diagnostic['summary'],details=details)
