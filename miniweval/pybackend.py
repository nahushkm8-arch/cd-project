"""Back end: IR to Python source.

The generated function is a block-dispatch loop: a variable `_b` holds the
current block and a branch assigns the target's parameters with one tuple
assignment and sets `_b`.  This handles any control-flow graph, including
irreducible ones.  Constants are printed inline.

With count=True the function takes an extra list `_n` and adds the cost of
each executed block to _n[0], which gives exactly the counts of irvm.py.
"""

from .ir import CONTEXT_OPS, is_const


class StepLimit(Exception):
    pass


_BIN = {
    'add': '(%s + %s)', 'sub': '(%s - %s)', 'mul': '(%s * %s)',
    'div': '(%s // %s)', 'mod': '(%s %% %s)',
    'lt': 'int(%s < %s)', 'le': 'int(%s <= %s)', 'gt': 'int(%s > %s)',
    'ge': 'int(%s >= %s)', 'eq': 'int(%s == %s)', 'ne': 'int(%s != %s)',
    'and': 'int(%s != 0 and %s != 0)', 'or': 'int(%s != 0 or %s != 0)',
}


def _r(v):
    if is_const(v):
        return str(v.k) if v.k >= 0 else '(%d)' % v.k
    return 'v%d' % v.id


def _inst(i):
    op = i.op
    a = [_r(x) for x in i.args]
    if op == 'const' or op in CONTEXT_OPS:
        return None
    if op in _BIN:
        return '%s = %s' % (_r(i), _BIN[op] % (a[0], a[1]))
    if op == 'neg':
        return '%s = (-%s)' % (_r(i), a[0])
    if op == 'not':
        return '%s = int(%s == 0)' % (_r(i), a[0])
    if op == 'load':
        return '%s = %s[%s]' % (_r(i), a[0], a[1])
    if op == 'store':
        return '%s[%s] = %s' % (a[0], a[1], a[2])
    if op == 'print':
        return '_out.append(%s)' % a[0]
    if op == 'read_reg':
        return '%s = _vr.get(%s, 0)' % (_r(i), a[0])
    if op == 'write_reg':
        return '_vr[%s] = %s' % (a[0], a[1])
    raise ValueError('no Python translation for %r' % op)


def to_python(fn, name=None, count=False, limit=None, dispatch='auto'):
    """Python source of a function equivalent to fn.

    dispatch: 'linear' (an if/elif chain, easiest to read), 'tree' (binary
    search on the block number, faster for large functions) or 'auto'."""
    name = name or fn.name
    blocks = list(fn.blocks)
    index = dict((b, n) for n, b in enumerate(blocks))
    if dispatch == 'auto':
        dispatch = 'linear' if len(blocks) <= 8 else 'tree'

    def edge(e):
        out = []
        t = e.target
        if t.params:
            out.append('%s = %s' % (', '.join(_r(p) for p in t.params),
                                    ', '.join(_r(a) for a in e.args)))
        out.append('_b = %d' % index[t])
        return out

    def body(b):
        out = []
        if count:
            out.append('_n[0] += %d' % b.cost())
            if limit is not None:
                out.append('if _n[0] > %d: raise StepLimit()' % limit)
        for i in b.insts:
            s = _inst(i)
            if s:
                out.append(s)
        t = b.term
        if t.kind == 'ret':
            out.append('return %s' % _r(t.cond))
        elif t.kind == 'br':
            out += edge(t.edges[0])
        elif t.kind == 'br_if':
            out.append('if %s != 0:' % _r(t.cond))
            out += ['    ' + s for s in edge(t.edges[0])]
            out.append('else:')
            out += ['    ' + s for s in edge(t.edges[1])]
        else:
            c = _r(t.cond)
            for n, (k, e) in enumerate(zip(t.cases, t.edges)):
                out.append('%s %s == %d:' % ('if' if n == 0 else 'elif', c, k))
                out += ['    ' + s for s in edge(e)]
            if t.cases:
                out.append('else:')
                out += ['    ' + s for s in edge(t.edges[-1])]
            else:
                out += edge(t.edges[-1])
        return out

    bodies = [body(b) for b in blocks]
    params = [_r(p) for p in fn.entry.params] + ['_out'] + (['_n'] if count else [])
    lines = ['def %s(%s):' % (name, ', '.join(params))]
    uses_vr = any(i.op in ('read_reg', 'write_reg') for b in blocks for i in b.insts)
    if uses_vr:
        lines.append('    _vr = {}')
    if len(blocks) == 1:
        lines += ['    ' + s for s in bodies[0]]
        return '\n'.join(lines) + '\n'
    lines.append('    _b = 0')
    lines.append('    while True:')

    if dispatch == 'linear':
        for n, bl in enumerate(bodies):
            lines.append('        %s _b == %d:' % ('if' if n == 0 else 'elif', n))
            lines += ['            ' + s for s in bl]
    else:
        def tree(lo, hi, ind):
            pad = '    ' * ind
            if hi - lo == 1:
                lines.extend(pad + s for s in bodies[lo])
                return
            mid = (lo + hi) // 2
            lines.append(pad + 'if _b < %d:' % mid)
            tree(lo, mid, ind + 1)
            lines.append(pad + 'else:')
            tree(mid, hi, ind + 1)
        tree(0, len(bodies), 2)
    return '\n'.join(lines) + '\n'


def compile_function(fn, count=False, limit=None):
    """Compile fn to a Python callable.

    The callable takes fn's parameters followed by `_out` (a list that receives
    printed values) and, with count=True, `_n` (a one-element list)."""
    src = to_python(fn, '_compiled', count=count, limit=limit, dispatch='tree')
    ns = {'StepLimit': StepLimit}
    exec(compile(src, '<miniweval:%s>' % fn.name, 'exec'), ns)
    f = ns['_compiled']
    f.source = src
    return f
