"""SSA intermediate representation with block parameters instead of phi nodes.

A Function is a list of Blocks; the first one is the entry block and its
parameters are the function parameters.  A Block has parameters, a list of
Insts and one terminator (Term).  A branch passes one argument per parameter of
its target (an Edge).  Every Inst and Param is a Value.

Instructions:
    const k                      integer constant (cost 0)
    add sub mul div mod          integer arithmetic
    lt le gt ge eq ne and or     comparisons / strict logical ops (0 or 1)
    neg not                      unary
    load m, i                    m[i]   (m is a memory argument)
    store m, i, v                m[i] = v
    print v                      append v to the output
    read_reg i / write_reg i, v  virtualised registers (weval intrinsics)
    update_context v, push_context v, pop_context    context intrinsics (cost 0)
Terminators:  br, br_if, switch, ret.
"""

BINOPS = {'add': '+', 'sub': '-', 'mul': '*', 'div': '/', 'mod': '%',
          'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=', 'eq': '==', 'ne': '!=',
          'and': '&&', 'or': '||'}
UNOPS = {'neg': '-', 'not': '!'}
BINOP_OF_SYMBOL = dict((s, o) for o, s in BINOPS.items())
UNOP_OF_SYMBOL = dict((s, o) for o, s in UNOPS.items())

PURE_OPS = frozenset(BINOPS) | frozenset(UNOPS)
CONTEXT_OPS = frozenset(['update_context', 'push_context', 'pop_context'])
NO_RESULT_OPS = frozenset(['store', 'print', 'write_reg']) | CONTEXT_OPS
EFFECT_OPS = NO_RESULT_OPS
ZERO_COST_OPS = frozenset(['const']) | CONTEXT_OPS
ALL_OPS = PURE_OPS | NO_RESULT_OPS | frozenset(['const', 'load', 'read_reg'])


class IRError(Exception):
    pass


def fold(op, vals):
    """Evaluate a pure operation on integers.  Returns None if it would trap."""
    if op == 'add':
        return vals[0] + vals[1]
    if op == 'sub':
        return vals[0] - vals[1]
    if op == 'mul':
        return vals[0] * vals[1]
    if op == 'div':
        return None if vals[1] == 0 else vals[0] // vals[1]
    if op == 'mod':
        return None if vals[1] == 0 else vals[0] % vals[1]
    if op == 'lt':
        return int(vals[0] < vals[1])
    if op == 'le':
        return int(vals[0] <= vals[1])
    if op == 'gt':
        return int(vals[0] > vals[1])
    if op == 'ge':
        return int(vals[0] >= vals[1])
    if op == 'eq':
        return int(vals[0] == vals[1])
    if op == 'ne':
        return int(vals[0] != vals[1])
    if op == 'and':
        return int(vals[0] != 0 and vals[1] != 0)
    if op == 'or':
        return int(vals[0] != 0 or vals[1] != 0)
    if op == 'neg':
        return -vals[0]
    if op == 'not':
        return int(vals[0] == 0)
    raise IRError('cannot fold %r' % op)


class Value(object):
    __slots__ = ('id', 'name')

    def __init__(self, vid, name):
        self.id = vid
        self.name = name

    def ref(self):
        return '%' + self.name + str(self.id)

    def __repr__(self):
        return self.ref()


class Param(Value):
    __slots__ = ('block',)

    def __init__(self, vid, name, block):
        Value.__init__(self, vid, name)
        self.block = block


class Inst(Value):
    __slots__ = ('op', 'args', 'k', 'block')

    def __init__(self, vid, name, op, args, k=None):
        Value.__init__(self, vid, name)
        self.op = op
        self.args = list(args)
        self.k = k
        self.block = None

    @property
    def has_result(self):
        return self.op not in NO_RESULT_OPS

    @property
    def cost(self):
        return 0 if self.op in ZERO_COST_OPS else 1


def is_const(v, k=None):
    return isinstance(v, Inst) and v.op == 'const' and (k is None or v.k == k)


class Edge(object):
    __slots__ = ('target', 'args')

    def __init__(self, target, args=()):
        self.target = target
        self.args = list(args)


class Term(object):
    """A block terminator.

    br:      edges = [e]
    br_if:   cond, edges = [then, else]            (then if cond != 0)
    switch:  cond, cases = [k0, k1, ...], edges = [e0, e1, ..., default]
    ret:     cond is the returned value, no edges
    """
    __slots__ = ('kind', 'cond', 'edges', 'cases')

    def __init__(self, kind, cond=None, edges=(), cases=()):
        self.kind = kind
        self.cond = cond
        self.edges = list(edges)
        self.cases = list(cases)

    @staticmethod
    def br(edge):
        return Term('br', None, [edge])

    @staticmethod
    def br_if(cond, then_edge, else_edge):
        return Term('br_if', cond, [then_edge, else_edge])

    @staticmethod
    def switch(cond, cases, case_edges, default_edge):
        return Term('switch', cond, list(case_edges) + [default_edge], cases)

    @staticmethod
    def ret(value):
        return Term('ret', value)

    def select(self, k):
        """The edge taken when the selector is the constant k."""
        if self.kind == 'br':
            return self.edges[0]
        if self.kind == 'br_if':
            return self.edges[0] if k != 0 else self.edges[1]
        if self.kind == 'switch':
            for c, e in zip(self.cases, self.edges):
                if c == k:
                    return e
            return self.edges[-1]
        raise IRError('select on %s' % self.kind)


class Block(object):
    __slots__ = ('id', 'name', 'params', 'insts', 'term')

    def __init__(self, bid, name=''):
        self.id = bid
        self.name = name
        self.params = []
        self.insts = []
        self.term = None

    def label(self):
        return 'b%d' % self.id

    def cost(self):
        """Dynamic cost of executing this block once (instructions + terminator)."""
        return sum(1 for i in self.insts if i.op not in ZERO_COST_OPS) + 1

    def __repr__(self):
        return self.label()


class Function(object):
    def __init__(self, name):
        self.name = name
        self.blocks = []
        self.entry = None
        self._nv = 0
        self._nb = 0

    @property
    def params(self):
        return self.entry.params

    def new_block(self, name=''):
        b = Block(self._nb, name)
        self._nb += 1
        self.blocks.append(b)
        if self.entry is None:
            self.entry = b
        return b

    def add_param(self, block, name):
        p = Param(self._nv, name, block)
        self._nv += 1
        block.params.append(p)
        return p

    def make_inst(self, op, args=(), k=None, name=None):
        if name is None:
            name = 'c' if op == 'const' else 't'
        i = Inst(self._nv, name, op, args, k)
        self._nv += 1
        return i

    def emit(self, block, op, args=(), k=None, name=None):
        i = self.make_inst(op, args, k, name)
        i.block = block
        block.insts.append(i)
        return i

    # -- queries ---------------------------------------------------------
    def edges(self):
        for b in self.blocks:
            if b.term is not None:
                for e in b.term.edges:
                    yield b, e

    def preds(self):
        d = dict((b, []) for b in self.blocks)
        for b, e in self.edges():
            if e.target in d:
                d[e.target].append((b, e))
        return d

    def reachable(self):
        seen = set([self.entry])
        stack = [self.entry]
        while stack:
            b = stack.pop()
            for e in b.term.edges:
                if e.target not in seen:
                    seen.add(e.target)
                    stack.append(e.target)
        return seen

    def rpo(self):
        """Reachable blocks in reverse post-order."""
        seen = set([self.entry])
        post = []
        stack = [(self.entry, iter([e.target for e in self.entry.term.edges]))]
        while stack:
            b, it = stack[-1]
            nxt = None
            for t in it:
                if t not in seen:
                    nxt = t
                    break
            if nxt is None:
                post.append(b)
                stack.pop()
            else:
                seen.add(nxt)
                stack.append((nxt, iter([e.target for e in nxt.term.edges])))
        post.reverse()
        return post

    def back_edges(self):
        """Set of (src, edge index) pairs that close a cycle in a DFS from entry."""
        on_stack, done, back = set(), set(), set()
        stack = [(self.entry, 0)]
        on_stack.add(self.entry)
        while stack:
            b, k = stack.pop()
            if k < len(b.term.edges):
                stack.append((b, k + 1))
                t = b.term.edges[k].target
                if t in on_stack:
                    back.add((b, k))
                elif t not in done:
                    on_stack.add(t)
                    stack.append((t, 0))
            else:
                on_stack.discard(b)
                done.add(b)
        return back

    def static_size(self):
        """Number of instructions with a cost plus terminators (constants are free)."""
        return sum(b.cost() for b in self.blocks)

    def num_insts(self):
        return sum(len(b.insts) for b in self.blocks)

    # -- mutation ----------------------------------------------------------
    def rewrite(self, subst):
        """Replace every use of v by subst[v] (following chains)."""
        if not subst:
            return

        def res(v):
            while v in subst:
                v = subst[v]
            return v

        for b in self.blocks:
            for i in b.insts:
                i.args = [res(a) for a in i.args]
            t = b.term
            if t is None:
                continue
            if t.cond is not None:
                t.cond = res(t.cond)
            for e in t.edges:
                e.args = [res(a) for a in e.args]

    def __str__(self):
        return format_function(self)


# ---------------------------------------------------------------------------
# Printing

def format_inst(i):
    if i.op == 'const':
        return '%s = const %d' % (i.ref(), i.k)
    args = ', '.join(a.ref() for a in i.args)
    if i.has_result:
        return '%s = %s %s' % (i.ref(), i.op, args)
    return '%s %s' % (i.op, args) if args else i.op


def format_edge(e):
    return '%s(%s)' % (e.target.label(), ', '.join(a.ref() for a in e.args))


def format_term(t):
    if t is None:
        return '<no terminator>'
    if t.kind == 'br':
        return 'br ' + format_edge(t.edges[0])
    if t.kind == 'br_if':
        return 'br_if %s, %s, %s' % (t.cond.ref(), format_edge(t.edges[0]), format_edge(t.edges[1]))
    if t.kind == 'switch':
        cases = ', '.join('%d: %s' % (k, format_edge(e)) for k, e in zip(t.cases, t.edges))
        return 'switch %s, [%s], default %s' % (t.cond.ref(), cases, format_edge(t.edges[-1]))
    if t.kind == 'ret':
        return 'ret ' + t.cond.ref()
    return '<bad terminator %s>' % t.kind


def format_block_header(b):
    return '%s(%s):' % (b.label(), ', '.join(p.ref() for p in b.params))


def format_function(fn, comments=False):
    lines = ['func %s(%s) {' % (fn.name, ', '.join(p.ref() for p in fn.params))]
    for b in fn.blocks:
        head = format_block_header(b)
        if comments and b.name:
            head += '    ; ' + b.name
        lines.append(head)
        for i in b.insts:
            lines.append('    ' + format_inst(i))
        lines.append('    ' + format_term(b.term))
    lines.append('}')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Verification

def dominator_tree(fn):
    """Immediate dominators of reachable blocks (Cooper, Harvey and Kennedy)."""
    order = fn.rpo()
    index = dict((b, n) for n, b in enumerate(order))
    preds = fn.preds()
    idom = {fn.entry: fn.entry}

    def intersect(a, b):
        while a is not b:
            while index[a] > index[b]:
                a = idom[a]
            while index[b] > index[a]:
                b = idom[b]
        return a

    changed = True
    while changed:
        changed = False
        for b in order[1:]:
            ps = [p for p, _ in preds[b] if p in idom]
            if not ps:
                continue
            new = ps[0]
            for p in ps[1:]:
                new = intersect(p, new)
            if idom.get(b) is not new:
                idom[b] = new
                changed = True
    return idom


def verify(fn, block_local=False):
    """Check structural well-formedness and SSA dominance.  Raises IRError.

    With block_local=True every operand must be defined in the block that
    uses it (the form produced by the front end and expected by weval)."""
    errors = []
    blocks = set(fn.blocks)
    if fn.entry not in blocks or fn.blocks[0] is not fn.entry:
        errors.append('entry block must be the first block')
    defs = {}
    for b in fn.blocks:
        if b.term is None:
            errors.append('%s has no terminator' % b.label())
        for n, p in enumerate(b.params):
            if p in defs:
                errors.append('%s defined twice' % p.ref())
            if p.block is not b:
                errors.append('%s has the wrong owner block' % p.ref())
            defs[p] = (b, -1)
        for n, i in enumerate(b.insts):
            if i in defs:
                errors.append('%s defined twice' % i.ref())
            if i.op not in ALL_OPS:
                errors.append('unknown op %r' % i.op)
            defs[i] = (b, n)
    if errors:
        raise IRError('\n'.join(errors))
    for b, e in fn.edges():
        if e.target not in blocks:
            errors.append('%s branches to a missing block' % b.label())
        elif len(e.args) != len(e.target.params):
            errors.append('%s passes %d arguments to %s, which has %d parameters'
                          % (b.label(), len(e.args), e.target.label(), len(e.target.params)))
        if e.target is fn.entry:
            errors.append('%s branches to the entry block' % b.label())
    if errors:
        raise IRError('\n'.join(errors))

    idom = dominator_tree(fn)

    def dominates(a, b):
        while True:
            if a is b:
                return True
            nb = idom.get(b)
            if nb is None or nb is b:
                return False
            b = nb

    def check(v, b, pos, what):
        if v not in defs:
            errors.append('%s: %s uses undefined %s' % (b.label(), what, v.ref()))
            return
        db, dpos = defs[v]
        if db is b:
            if dpos >= pos:
                errors.append('%s: %s uses %s before its definition' % (b.label(), what, v.ref()))
        elif block_local:
            errors.append('%s: %s uses %s from %s (not block-local)'
                          % (b.label(), what, v.ref(), db.label()))
        elif b in idom and not dominates(db, b):
            errors.append('%s: %s uses %s, whose definition does not dominate it'
                          % (b.label(), what, v.ref()))

    for b in fn.blocks:
        for n, i in enumerate(b.insts):
            for a in i.args:
                check(a, b, n, i.ref())
        t = b.term
        end = len(b.insts)
        if t.kind in ('br_if', 'switch', 'ret'):
            if t.cond is None:
                errors.append('%s: %s without operand' % (b.label(), t.kind))
            else:
                check(t.cond, b, end, t.kind)
        for e in t.edges:
            for a in e.args:
                check(a, b, end, 'branch')
    if errors:
        raise IRError('\n'.join(errors[:20]))
    return True


# ---------------------------------------------------------------------------
# Export for drawing

def _block_lines(b, max_insts=None):
    lines = [format_block_header(b)]
    body = [format_inst(i) for i in b.insts]
    if max_insts is not None and len(body) > max_insts:
        body = body[:max_insts] + ['... %d more' % (len(body) - max_insts)]
    lines += ['  ' + s for s in body]
    lines.append('  ' + format_term(b.term))
    return lines


def to_dot(fn, max_insts=None):
    """Graphviz source for the control-flow graph; back edges are blue."""
    back = fn.back_edges()
    out = ['digraph "%s" {' % fn.name,
           '  node [shape=box, fontname="Courier", fontsize=10];']
    for b in fn.blocks:
        text = '\\l'.join(s.replace('\\', '\\\\').replace('"', '\\"')
                          for s in _block_lines(b, max_insts)) + '\\l'
        out.append('  %s [label="%s"];' % (b.label(), text))
    for b in fn.blocks:
        for k, e in enumerate(b.term.edges):
            attrs = []
            if b.term.kind == 'br_if':
                attrs.append('label="%s"' % ('T' if k == 0 else 'F'))
            if (b, k) in back:
                attrs.append('color=blue')
            out.append('  %s -> %s%s;' % (b.label(), e.target.label(),
                                         ' [%s]' % ', '.join(attrs) if attrs else ''))
    out.append('}')
    return '\n'.join(out)


def to_json(fn, max_insts=None):
    """A JSON-serialisable description of the CFG (used by the web viewer)."""
    back = fn.back_edges()
    blocks = []
    for b in fn.blocks:
        blocks.append({'id': b.label(), 'name': b.name, 'lines': _block_lines(b, max_insts)})
    edges = []
    for b in fn.blocks:
        for k, e in enumerate(b.term.edges):
            label = ''
            if b.term.kind == 'br_if':
                label = 'T' if k == 0 else 'F'
            elif b.term.kind == 'switch':
                label = 'default' if k == len(b.term.edges) - 1 else str(b.term.cases[k])
            edges.append({'from': b.label(), 'to': e.target.label(),
                          'back': (b, k) in back, 'label': label})
    return {'name': fn.name, 'blocks': blocks, 'edges': edges,
            'size': fn.static_size(), 'nblocks': len(fn.blocks)}
