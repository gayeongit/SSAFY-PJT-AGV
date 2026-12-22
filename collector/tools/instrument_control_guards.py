"""Add diagnostic probes to stop guards and rejected measurements at build time.

The generated code runs on Python 3.6. Preserve predicate order, short circuiting,
and the number of device reads. No socket, motor, or vision calls are added.
"""
import ast
from pathlib import Path


EXCEPTION_NAMES = {'Stop', 'NoLift', 'RuntimeError', 'CameraMoveTimeout', 'ValueError', 'InterruptedError',
                   'RaisedFaceCorrection', 'ContactFluctuation', 'ProofGripDip', 'WarehouseTiltMiss',
                   'WarehouseResampleBlocked', 'GraspError', 'JawLateralTrim', 'PickTargetLost'}
PROBE = '_jetbot_control_checks'


def instrument_control_guards(source, filename):
    tree = ast.parse(source, filename=filename)
    raw = source.encode('utf-8')
    starts = [0]
    for line in raw.splitlines(keepends=True):
        starts.append(starts[-1]+len(line))
    edits = []
    count = 0

    def start(node):
        return starts[node.lineno-1]+node.col_offset

    def end(node):
        return starts[node.end_lineno-1]+node.end_col_offset

    def render(node):
        return ast.unparse(node)

    def labelled(node):
        label=render(node)
        return label if len(label)<=160 else label[:157]+'...'

    def operand(node,slot):
        return f"{PROBE}.value({slot!r}, {labelled(node)!r}, ({render(node)}))"

    def predicate(node,slot,*,binding=False):
        if isinstance(node,ast.BoolOp):
            join=' and ' if isinstance(node.op,ast.And) else ' or '
            return '('+join.join(predicate(v,slot,binding=binding) for v in node.values)+')'
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Not):
            return '(not '+predicate(node.operand,slot,binding=binding)+')'
        ops=()
        if isinstance(node,ast.Compare):
            operators={ast.Eq:'==',ast.NotEq:'!=',ast.Lt:'<',ast.LtE:'<=',ast.Gt:'>',ast.GtE:'>=',
                       ast.Is:'is',ast.IsNot:'is not',ast.In:'in',ast.NotIn:'not in'}
            expression=operand(node.left,slot)
            ops=tuple(operators[type(op)] for op in node.ops)
            for op,other in zip(ops,node.comparators):
                expression+=' '+op+' '+operand(other,slot)
        else:
            expression=operand(node,slot)
        if binding:
            return f"{PROBE}.record({slot!r}, {labelled(node)!r}, ({expression}), {ops!r})"
        suffix=f', {ops!r}' if ops else ''
        return f"{PROBE}.test({slot!r}, {labelled(node)!r}, ({expression}){suffix})"

    def supported_raise(item):
        if not isinstance(item,ast.Raise) or not isinstance(item.exc,ast.Call):
            return False
        f=item.exc.func
        name=f.id if isinstance(f,ast.Name) else f.attr if isinstance(f,ast.Attribute) else None
        return name in EXCEPTION_NAMES

    measured=set()

    def local_assignments(function):
        def walk(node):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda)):
                return
            yield node
            for child in ast.iter_child_nodes(node):
                yield from walk(child)
        assigned={}
        stores={}
        for stmt in function.body:
            for node in walk(stmt):
                if isinstance(node,ast.Name) and isinstance(node.ctx,(ast.Store,ast.Del)):
                    stores[node.id]=stores.get(node.id,0)+1
                if (isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
                        and isinstance(node.value,(ast.Compare,ast.BoolOp,ast.UnaryOp))):
                    assigned[node.targets[0].id]=node.value
        return {name:value for name,value in assigned.items() if stores[name]==1}

    def binding_edits(function,conditions):
        names={n.id for test in conditions for n in ast.walk(test) if isinstance(n,ast.Name)}
        for name,value in local_assignments(function).items():
            if name not in names:
                continue
            slot='@'+name
            # This expression must return the original Python value, not its
            # truth value (e.g. None from `ready and result`).
            formula=predicate(value,slot,binding=True)
            code=f"({PROBE}.begin({slot!r}, {labelled(value)!r}) and ({formula}))"
            lines=value.end_lineno-value.lineno
            if lines:
                code='('+code+'\n'*lines+')'
            edits.append((start(value),end(value),code.encode()))

    function_conditions={}

    def branch_slot(node,function):
        if node not in measured:
            measured.add(node)
            function_conditions.setdefault(function,[]).append(node.test)
            slot='{}:{}:{}'.format(Path(filename).name,function.name,node.lineno)
            text=f"{PROBE}.begin({slot!r}, {labelled(node.test)!r}) and ({predicate(node.test,slot)})"
            lines=node.test.end_lineno-node.test.lineno
            if lines:
                text='('+text+'\n'*lines+')'
            edits.append((start(node.test),end(node.test),text.encode()))
        return '{}:{}:{}'.format(Path(filename).name,function.name,node.lineno)

    def visit(node, function=None, parents=()):
        nonlocal count
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            before=count
            for item in node.body:
                visit(item,node)
            if count>before and node.body[0].lineno!=node.lineno:
                binding_edits(node,function_conditions.get(node,()))
                first=node.body[0]
                if isinstance(first,ast.Expr) and isinstance(first.value,ast.Constant) and isinstance(first.value.value,str):
                    first=node.body[1]
                at=start(first)
                indent=raw[starts[first.lineno-1]:at]
                edits.append((at,at,(PROBE+' = _JetBotControlChecks()\n').encode()+indent))
            return
        if function is not None and function.body[0].lineno!=function.lineno:
            if isinstance(node,ast.If):
                for outcome,statements in ((True,node.body),(False,node.orelse)):
                    for item in statements:
                        visit(item,function,parents+((node,outcome),))
                return
            rejected_literal=(isinstance(node,ast.Return) and isinstance(node.value,ast.Constant) and
                              (node.value.value is None or node.value.value is False))
            rejected_call=(isinstance(node,ast.Return) and isinstance(node.value,ast.Call) and
                           isinstance(node.value.func,ast.Name) and node.value.func.id=='reject')
            rejected=rejected_literal or rejected_call
            raised=supported_raise(node)
            if raised and not parents:
                where=node.exc
                site='{}:{}:{}'.format(Path(filename).name,function.name,node.lineno)
                edits.append((start(where),start(where),f"{PROBE}.raise_at({site!r}, ".encode()))
                edits.append((end(where),end(where),b')'))
                count+=1
            if parents and (raised or rejected):
                path=tuple((branch_slot(guard,function),outcome) for guard,outcome in parents)
                if raised:
                    where=node.exc
                    slot,outcome=path[-1]
                    edits.append((start(where),start(where),
                                  f"{PROBE}.raise_with({slot!r}, {outcome}, ".encode()))
                    edits.append((end(where),end(where),f", parents={path[:-1]!r})".encode()))
                else:
                    where=node.value
                    edits.append((start(where),start(where),f"{PROBE}.reject({path!r}, ".encode()))
                    edits.append((end(where),end(where),b')'))
                count+=1
        for child in ast.iter_child_nodes(node):
            visit(child,function,parents)

    visit(tree)
    if not edits:
        return source,0
    # Insert after the module docstring and all future imports.
    entries=tree.body
    after=0
    if isinstance(entries[0],ast.Expr) and isinstance(entries[0].value,ast.Constant) and isinstance(entries[0].value.value,str):
        after=1
    while after<len(entries) and isinstance(entries[after],ast.ImportFrom) and entries[after].module=='__future__':
        after+=1
    pos=starts[entries[after].lineno-1]
    edits.append((pos,pos,b'from control_diagnostics import ControlChecks as _JetBotControlChecks\n'))
    for a,b,payload in sorted(edits,key=lambda e:(e[0],e[1]),reverse=True):
        raw=raw[:a]+payload+raw[b:]
    generated=raw.decode('utf-8')
    # Parse here, including Python 3.6 grammar used on the robot.
    ast.parse(generated,filename=filename,feature_version=(3,6))
    return generated,count
