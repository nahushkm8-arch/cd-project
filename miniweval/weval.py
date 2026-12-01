"""The partial evaluator: context-sensitive specialisation of an SSA function.

This re-implements the transform of Fallin and Bernstein, "Partial Evaluation,
Whole-Program Compilation" (PLDI 2025), from the description in the paper.

Input:  a function in block-local SSA (as produced by lower.py) and one
        specialisation argument per parameter:
            Rt()            run-time scalar
            Const(k)        constant scalar
            RtMem()         run-time memory
            ConstMem(data)  memory whose contents are promised to be constant
                            (the bytecode)
Output: a residual function with the same parameter list.

Abstract values form a two-level lattice:  Const(k) | Mem(j) | RT,
where Mem(j) is a pointer to the j-th memory argument.  The meet of two
different facts is RT.

The unit of work is the pair (context, block).  A context is a tuple of
specialisation-time values chosen by the interpreter through the intrinsics
update_context(v) / push_context(v) / pop_context(); for a bytecode interpreter
it is the program counter.  If v is not a constant the context becomes the
generic context '?'.  Contexts are only hints: they never change the meaning of
the program, only how much is specialised.

Pass 1 (analysis) computes the fixpoint of abstract states over (context,
block) pairs with a worklist.  Pass 2 (emission) walks the pairs reachable under
the final states and emits one residual block per pair: instructions whose
result is RT are copied, constants are materialised where needed, loads from
constant memory with a constant index and branches on constants are folded.

Virtualised registers: read_reg(i) / write_reg(i, v) with a constant index are
tracked in the abstract state (index -> abstract value) and emit nothing.  At a
merge a register whose incoming values differ becomes a parameter of the
residual block.  Registers that were never written read as 0.
"""

import time
from collections import deque

from .ir import Function, Edge, Term, Inst, PURE_OPS, fold


class SpecError(Exception):
    pass


# -- specialisation arguments ---------------------------------------------------

class Rt(object):
    kind = 'rt'

    def __repr__(self):
        return 'Rt()'


class Const(object):
    kind = 'const'

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return 'Const(%r)' % self.value


class RtMem(object):
    kind = 'rtmem'

    def __repr__(self):
        return 'RtMem()'


class ConstMem(object):
    kind = 'constmem'

    def __init__(self, data):
        self.data = tuple(data)

    def __repr__(self):
        return 'ConstMem(<%d words>)' % len(self.data)


# -- abstract values ------------------------------------------------------------

RT = ('rt',)
ZERO = ('c', 0)


def C(k):
    return ('c', k)


def is_c(a):
    return a[0] == 'c'


def meet(a, b):
    return a if a == b else RT


def meet_state(s1, s2):
    p1, r1 = s1
    p2, r2 = s2
    params = tuple(a if a == b else RT for a, b in zip(p1, p2))
    if r1 == r2:
        return (params, r1)
    d1, d2 = dict(r1), dict(r2)
    regs = []
    for k in sorted(set(d1) | set(d2)):
        m = meet(d1.get(k, ZERO), d2.get(k, ZERO))
        if m != ZERO:
            regs.append((k, m))
    return (params, tuple(regs))


def _norm_regs(regs):
    return tuple(sorted((k, a) for k, a in regs.items() if a != ZERO))


def format_context(ctx):
    if ctx == ():
        return 'root'
    return '/'.join(str(c) for c in ctx)


def format_abs(a):
    if a[0] == 'c':
        return str(a[1])
    if a[0] == 'm':
        return 'mem%d' % a[1]
    return 'RT'


class Stats(object):
    def __init__(self):
        self.contexts = 0
        self.blocks = 0
        self.loads_folded = 0
        self.branches_folded = 0
        self.reg_accesses = 0
        self.raw_size = 0
        self.raw_insts = 0
        self.raw_blocks = 0
        self.analysis_iterations = 0
        self.time_ms = 0.0

    def as_dict(self):
        return dict(self.__dict__)


class _Emitter(object):
    """Emission state for one residual block."""

    def __init__(self, spec, block):
        self.spec = spec
        self.block = block
        self.res = {}          # original value -> residual value (for RT values)
        self.rregs = {}        # register index -> residual value (for RT registers)
        self.consts = {}

    def const(self, k):
        c = self.consts.get(k)
        if c is None:
            c = self.spec.res_fn.emit(self.block, 'const', [], k)
            self.consts[k] = c
        return c

    def of_abs(self, a, resval):
        if a[0] == 'c':
            return self.const(a[1])
        if a[0] == 'm':
            return self.spec.fparams[a[1]]
        if resval is None:
            raise SpecError('internal error: run-time value without a residual value')
        return resval

    def val(self, v, abs_of):
        return self.of_abs(abs_of[v], self.res.get(v))

    def copy(self, inst, args):
        return self.spec.res_fn.emit(self.block, inst.op, args, inst.k, inst.name)


class Specializer(object):
    def __init__(self, fn, args, budget=20000, name='compiled'):
        if len(args) != len(fn.params):
            raise SpecError('%s has %d parameters but %d specialisation arguments were given'
                            % (fn.name, len(fn.params), len(args)))
        for b, e in fn.edges():
            if e.target is fn.entry:
                raise SpecError('the entry block must not be a branch target')
        self.fn = fn
        self.args = args
        self.budget = budget
        self.name = name
        self.mems = {}
        entry_abs = []
        for j, a in enumerate(args):
            if a.kind == 'rt':
                entry_abs.append(RT)
            elif a.kind == 'const':
                entry_abs.append(C(a.value))
            elif a.kind in ('rtmem', 'constmem'):
                entry_abs.append(('m', j))
                self.mems[j] = a.data if a.kind == 'constmem' else None
            else:
                raise SpecError('bad specialisation argument %r' % (a,))
        self.root = ((), fn.entry)
        self.entry_state = (tuple(entry_abs), ())
        self.states = {}
        self.stats = Stats()

    # -- the transfer function, shared by both passes ---------------------------
    def transfer(self, key, em=None):
        """Abstractly execute block B in context ctx from its entry state.

        Returns a list of (successor key, outgoing state, edge, abs_of, regs, em)
        tuples.  If an emitter is given, also emits the residual block."""
        ctx, B = key
        pabs, regs_t = self.states[key]
        abs_of = {}
        regs = dict(regs_t)
        for p, a in zip(B.params, pabs):
            abs_of[p] = a
        if em is not None:
            rparams = iter(em.block.params)
            if key == self.root:
                for p, fp in zip(B.params, self.fparams):
                    em.res[p] = fp
            else:
                for p, a in zip(B.params, pabs):
                    if a == RT:
                        em.res[p] = next(rparams)
                for k, a in regs_t:
                    if a == RT:
                        em.rregs[k] = next(rparams)
        stats = self.stats
        mems = self.mems

        for I in B.insts:
            op = I.op
            if op == 'const':
                abs_of[I] = ('c', I.k)
                continue
            if op in PURE_OPS:
                avs = [abs_of[x] for x in I.args]
                a = RT
                if all(v[0] == 'c' for v in avs):
                    r = fold(op, [v[1] for v in avs])
                    if r is not None:
                        a = ('c', r)
                abs_of[I] = a
                if a == RT and em is not None:
                    em.res[I] = em.copy(I, [em.val(x, abs_of) for x in I.args])
            elif op == 'load':
                m, n = abs_of[I.args[0]], abs_of[I.args[1]]
                a = RT
                if m[0] == 'm' and mems.get(m[1]) is not None and n[0] == 'c':
                    data = mems[m[1]]
                    if 0 <= n[1] < len(data):
                        a = ('c', data[n[1]])
                abs_of[I] = a
                if em is not None:
                    if a == RT:
                        em.res[I] = em.copy(I, [em.val(x, abs_of) for x in I.args])
                    else:
                        stats.loads_folded += 1
            elif op in ('store', 'print'):
                abs_of[I] = RT
                if em is not None:
                    em.copy(I, [em.val(x, abs_of) for x in I.args])
            elif op == 'update_context' or op == 'push_context':
                v = abs_of[I.args[0]]
                c = v[1] if v[0] == 'c' else '?'
                if op == 'update_context' and ctx:
                    ctx = ctx[:-1] + (c,)
                else:
                    ctx = ctx + (c,)
            elif op == 'pop_context':
                ctx = ctx[:-1]
            elif op == 'read_reg':
                n = abs_of[I.args[0]]
                if n[0] != 'c':
                    raise SpecError('read_reg with a register index that is not a '
                                    'specialisation-time constant (in %s, context %s); '
                                    'virtualised registers need context specialisation'
                                    % (B.label(), format_context(ctx)))
                a = regs.get(n[1], ZERO)
                abs_of[I] = a
                if em is not None:
                    stats.reg_accesses += 1
                    if a == RT:
                        em.res[I] = em.rregs[n[1]]
            elif op == 'write_reg':
                n, v = abs_of[I.args[0]], abs_of[I.args[1]]
                if n[0] != 'c':
                    raise SpecError('write_reg with a register index that is not a '
                                    'specialisation-time constant (in %s, context %s)'
                                    % (B.label(), format_context(ctx)))
                regs[n[1]] = v
                if em is not None:
                    stats.reg_accesses += 1
                    if v == RT:
                        em.rregs[n[1]] = em.res[I.args[1]]
                    else:
                        em.rregs.pop(n[1], None)
            else:
                raise SpecError('cannot specialise instruction %r' % op)

        t = B.term
        if t.kind == 'ret':
            if em is not None:
                em.block.term = Term.ret(em.val(t.cond, abs_of))
            return []
        if t.kind == 'br':
            edges = t.edges
            folded = False
        else:
            c = abs_of[t.cond]
            if c[0] == 'c':
                edges = [t.select(c[1])]
                folded = True
            else:
                edges = t.edges
                folded = False
        rnorm = _norm_regs(regs)
        out = []
        for e in edges:
            st = (tuple(abs_of[a] for a in e.args), rnorm)
            out.append(((ctx, e.target), st, e))
        if em is not None:
            if folded:
                stats.branches_folded += 1
            redges = [self.residual_edge(k2, e, abs_of, regs, em) for k2, _, e in out]
            if t.kind == 'br' or folded:
                em.block.term = Term.br(redges[0])
            elif t.kind == 'br_if':
                em.block.term = Term.br_if(em.val(t.cond, abs_of), redges[0], redges[1])
            else:
                em.block.term = Term.switch(em.val(t.cond, abs_of), t.cases,
                                            redges[:-1], redges[-1])
        return out

    # -- pass 1: analysis --------------------------------------------------------
    def analyse(self):
        states = self.states
        states[self.root] = self.entry_state
        work = deque([self.root])
        queued = set([self.root])
        iters = 0
        while work:
            key = work.popleft()
            queued.discard(key)
            iters += 1
            for k2, st, _ in self.transfer(key):
                old = states.get(k2)
                if old is None:
                    states[k2] = st
                    if len(states) > self.budget:
                        raise SpecError('more than %d specialised blocks: the context '
                                        'is probably unbounded' % self.budget)
                elif old != st:
                    new = meet_state(old, st)
                    if new == old:
                        continue
                    states[k2] = new
                else:
                    continue
                if k2 not in queued:
                    queued.add(k2)
                    work.append(k2)
        self.stats.analysis_iterations = iters

    # -- pass 2: emission ----------------------------------------------------------
    def make_block(self, key):
        ctx, B = key
        pabs, regs = self.states[key]
        name = '%s @ %s' % (B.name or B.label(), format_context(ctx))
        rb = self.res_fn.new_block(name)
        for p, a in zip(B.params, pabs):
            if a == RT:
                self.res_fn.add_param(rb, p.name)
        for k, a in regs:
            if a == RT:
                self.res_fn.add_param(rb, 'reg%d_' % k)
        self.blockmap[key] = rb
        self.order.append(key)
        return rb

    def residual_edge(self, key2, e, abs_of, regs, em):
        rb = self.blockmap.get(key2)
        if rb is None:
            rb = self.make_block(key2)
        pabs2, regs2 = self.states[key2]
        args = []
        for a2, v in zip(pabs2, e.args):
            if a2 == RT:
                args.append(em.of_abs(abs_of[v], em.res.get(v)))
        for k, a2 in regs2:
            if a2 == RT:
                args.append(em.of_abs(regs.get(k, ZERO), em.rregs.get(k)))
        return Edge(rb, args)

    def emit(self):
        self.res_fn = res = Function(self.name)
        entry = res.new_block('%s @ root' % (self.fn.entry.name or 'entry'))
        self.fparams = [res.add_param(entry, p.name) for p in self.fn.entry.params]
        self.blockmap = {self.root: entry}
        self.order = [self.root]
        n = 0
        while n < len(self.order):
            key = self.order[n]
            n += 1
            self.transfer(key, _Emitter(self, self.blockmap[key]))
        self.stats.blocks = len(self.order)
        self.stats.contexts = len(set(ctx for ctx, _ in self.order))
        self.stats.raw_size = res.static_size()
        self.stats.raw_insts = res.num_insts()
        self.stats.raw_blocks = len(res.blocks)
        return res

    def run(self):
        t0 = time.perf_counter()
        self.analyse()
        res = self.emit()
        self.stats.time_ms = (time.perf_counter() - t0) * 1000.0
        return res


def specialize(fn, args, budget=20000, name='compiled'):
    """Specialise fn on args.  Returns (residual function, Stats)."""
    s = Specializer(fn, args, budget, name)
    res = s.run()
    return res, s.stats
