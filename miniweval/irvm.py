"""Reference executor for the IR, with the instruction counter of the cost model.

Cost model: every executed instruction and every executed terminator costs 1;
constants and the context intrinsics cost 0; passing block arguments is free.
The faster way to run IR is pybackend.compile_function(count=True), which
produces the same counts; this module is the simple reference used in tests.
"""

from .ir import PURE_OPS, CONTEXT_OPS, fold


class ExecError(Exception):
    pass


class StepLimit(ExecError):
    pass


def execute(fn, args, step_limit=50000000):
    """Run fn on args (ints, or lists for memory parameters).

    Returns (result, printed output list, executed instruction count)."""
    if len(args) != len(fn.params):
        raise ExecError('%s expects %d arguments, got %d' % (fn.name, len(fn.params), len(args)))
    env = {}
    out = []
    vregs = {}
    count = 0
    block = fn.entry
    vals = list(args)
    while True:
        for p, v in zip(block.params, vals):
            env[p] = v
        for i in block.insts:
            op = i.op
            if op == 'const':
                env[i] = i.k
                continue
            if op in CONTEXT_OPS:
                continue
            count += 1
            if op in PURE_OPS:
                r = fold(op, [env[a] for a in i.args])
                if r is None:
                    raise ExecError('division by zero')
                env[i] = r
            elif op == 'load':
                m, n = env[i.args[0]], env[i.args[1]]
                if not 0 <= n < len(m):
                    raise ExecError('load out of bounds: index %d' % n)
                env[i] = m[n]
            elif op == 'store':
                m, n = env[i.args[0]], env[i.args[1]]
                if not 0 <= n < len(m):
                    raise ExecError('store out of bounds: index %d' % n)
                m[n] = env[i.args[2]]
            elif op == 'print':
                out.append(env[i.args[0]])
            elif op == 'read_reg':
                env[i] = vregs.get(env[i.args[0]], 0)
            elif op == 'write_reg':
                vregs[env[i.args[0]]] = env[i.args[1]]
            else:
                raise ExecError('cannot execute %r' % op)
        count += 1
        if count > step_limit:
            raise StepLimit('step limit of %d instructions exceeded' % step_limit)
        t = block.term
        if t.kind == 'ret':
            return env[t.cond], out, count
        if t.kind == 'br':
            e = t.edges[0]
        else:
            e = t.select(env[t.cond])
        vals = [env[a] for a in e.args]
        block = e.target
