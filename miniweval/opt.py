"""Clean-up passes.

Standard passes from a compiler course, applied to a fixpoint:
  * removal of unreachable blocks
  * constant folding and branch folding
  * removal of redundant block parameters (the trivial-phi rule)
  * dead-code elimination for instructions and block parameters (mark/sweep)
  * jump threading through empty blocks and merging of straight-line blocks
  * a peephole that turns `br_if (x == 0), A, B` into `br_if x, B, A`

The passes accept any valid SSA (not only block-local SSA).  The same passes
clean the interpreter, the residual code and the directly compiled code, so the
instruction counts of the configurations are comparable.
"""

from .ir import Inst, Term, PURE_OPS, EFFECT_OPS, fold, is_const


def _has_effect(i):
    if i.op in EFFECT_OPS:
        return True
    if i.op in ('div', 'mod'):
        d = i.args[1]
        return not (is_const(d) and d.k != 0)   # may trap
    return False


def remove_unreachable(fn):
    seen = fn.reachable()
    if len(seen) == len(fn.blocks):
        return False
    fn.blocks = [b for b in fn.blocks if b in seen]
    return True


def _same_edge(a, b):
    return a.target is b.target and len(a.args) == len(b.args) and \
        all(x is y for x, y in zip(a.args, b.args))


def fold_constants(fn):
    changed = False
    for b in fn.blocks:
        for i in b.insts:
            if i.op in PURE_OPS and all(is_const(a) for a in i.args):
                r = fold(i.op, [a.k for a in i.args])
                if r is not None:
                    i.op, i.k, i.args, i.name = 'const', r, [], 'c'
                    changed = True
        t = b.term
        if t.kind in ('br_if', 'switch'):
            if is_const(t.cond):
                b.term = Term.br(t.select(t.cond.k))
                changed = True
            elif all(_same_edge(t.edges[0], e) for e in t.edges[1:]):
                b.term = Term.br(t.edges[0])
                changed = True
    return changed


def remove_trivial_params(fn):
    """A parameter whose incoming arguments are all the same value v (ignoring
    the parameter itself) is replaced by v."""
    changed_any = False
    while True:
        preds = fn.preds()
        subst = {}

        def res(v):
            while v in subst:
                v = subst[v]
            return v

        changed = False
        for b in fn.blocks:
            if b is fn.entry or not preds[b] or not b.params:
                continue
            keep, drop = [], set()
            for n, p in enumerate(b.params):
                vals = set()
                for _, e in preds[b]:
                    v = res(e.args[n])
                    if v is not p:
                        vals.add(v)
                if len(vals) == 1:
                    subst[p] = vals.pop()
                    drop.add(n)
                else:
                    keep.append(p)
            if drop:
                b.params = keep
                for _, e in preds[b]:
                    e.args = [a for n, a in enumerate(e.args) if n not in drop]
                changed = True
        if not changed:
            return changed_any
        fn.rewrite(subst)
        changed_any = True


def dce(fn):
    """Mark/sweep dead-code elimination over instructions and block parameters."""
    preds = fn.preds()
    live = set()
    work = []

    def mark(v):
        if v not in live:
            live.add(v)
            work.append(v)

    for b in fn.blocks:
        for i in b.insts:
            if _has_effect(i):
                mark(i)
        if b.term.cond is not None:
            mark(b.term.cond)
    pindex = {}
    for b in fn.blocks:
        for n, p in enumerate(b.params):
            pindex[p] = n
    while work:
        v = work.pop()
        if isinstance(v, Inst):
            for a in v.args:
                mark(a)
        else:
            b = v.block
            if b is fn.entry or b not in preds:
                continue
            n = pindex[v]
            for _, e in preds[b]:
                mark(e.args[n])
    changed = False
    for b in fn.blocks:
        new = [i for i in b.insts if i in live or _has_effect(i)]
        if len(new) != len(b.insts):
            b.insts = new
            changed = True
        if b is fn.entry:
            continue
        dead = set(n for n, p in enumerate(b.params) if p not in live)
        if dead:
            b.params = [p for n, p in enumerate(b.params) if n not in dead]
            for _, e in preds[b]:
                e.args = [a for n, a in enumerate(e.args) if n not in dead]
            changed = True
    return changed


def thread_jumps(fn):
    """Branches to an empty block without parameters that only jumps on are
    redirected to its target.  Values passed by the empty block dominate it, so
    they are available at the end of each of its predecessors."""
    changed = False
    for b in fn.blocks:
        for e in b.term.edges:
            seen = set()
            while True:
                t = e.target
                if t is fn.entry or t.params or t.insts or t.term.kind != 'br' or t in seen:
                    break
                nxt = t.term.edges[0]
                if nxt.target is t:
                    break
                seen.add(t)
                e.target = nxt.target
                e.args = list(nxt.args)
                changed = True
    return changed


def merge_blocks(fn):
    """Merge B into A when A ends with `br B(...)` and A is B's only predecessor."""
    preds = fn.preds()
    npred = dict((b, len(ps)) for b, ps in preds.items())
    removed = set()
    subst = {}
    for a in fn.blocks:
        if a in removed:
            continue
        while a.term.kind == 'br':
            e = a.term.edges[0]
            b = e.target
            if b is a or b is fn.entry or npred[b] != 1 or b in removed:
                break
            for p, v in zip(b.params, e.args):
                subst[p] = v
            for i in b.insts:
                i.block = a
            a.insts.extend(b.insts)
            a.term = b.term
            removed.add(b)
    if not removed:
        return False
    fn.blocks = [b for b in fn.blocks if b not in removed]
    fn.rewrite(subst)
    return True


def peephole(fn):
    """br_if on (x == 0) or !x  ->  br_if on x with swapped targets;
    br_if on (x != 0)           ->  br_if on x."""
    changed = False
    for b in fn.blocks:
        t = b.term
        if t.kind != 'br_if':
            continue
        while isinstance(t.cond, Inst):
            c = t.cond
            if c.op in ('eq', 'ne') and (is_const(c.args[1], 0) or is_const(c.args[0], 0)):
                x = c.args[0] if is_const(c.args[1], 0) else c.args[1]
                t.cond = x
                if c.op == 'eq':
                    t.edges.reverse()
            elif c.op == 'not':
                t.cond = c.args[0]
                t.edges.reverse()
            else:
                break
            changed = True
    return changed


def sort_blocks(fn):
    """Order blocks in reverse post-order (entry first) for readable output."""
    order = fn.rpo()
    if order != fn.blocks:
        fn.blocks = order


PASSES = [remove_unreachable, fold_constants, remove_trivial_params, dce,
          thread_jumps, merge_blocks, peephole]


def optimize(fn, max_rounds=100):
    """Run all clean-up passes to a fixpoint.  Mutates and returns fn."""
    for _ in range(max_rounds):
        changed = False
        for p in PASSES:
            if p(fn):
                changed = True
        if not changed:
            break
    remove_unreachable(fn)
    sort_blocks(fn)
    return fn
