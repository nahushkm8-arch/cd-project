"""Lowering of a MinC syntax tree to SSA IR.

The output is *block-local* SSA: every block except the entry has one
parameter per variable of the function, and every branch passes the current
value of every variable.  A value is therefore only ever used in the block that
defines it.  This is the form the partial evaluator (weval.py) consumes; the
clean-up passes in opt.py remove the redundant parameters afterwards (the
"trivial phi" rule), which turns it into ordinary minimal-ish SSA.

Options
    virtual_regs  True:  read_reg/write_reg stay intrinsics (weval+regs mode)
                  False: they are lowered to load/store on the variable `regs`
                         (the polyfill; plain interpreter and weval modes)
    contexts      False drops update_context/push_context/pop_context calls
"""

from .ir import Function, Edge, Term, BINOP_OF_SYMBOL
from .minc import MinCError

INTRINSICS = {'print': 1, 'update_context': 1, 'push_context': 1, 'pop_context': 0,
              'read_reg': 1, 'write_reg': 2}
CONTEXT_INTRINSICS = ('update_context', 'push_context', 'pop_context')


def collect_vars(func):
    """Function parameters followed by every `var` name, in order of appearance."""
    names = list(func.params)
    seen = set(names)

    def walk(stmts):
        for s in stmts:
            k = s.kind
            if k == 'var':
                if s.name in seen:
                    raise MinCError('variable %r declared twice' % s.name, s.line)
                seen.add(s.name)
                names.append(s.name)
            elif k == 'if':
                walk(s.then)
                if s.els:
                    walk(s.els)
            elif k == 'while':
                walk(s.body)
            elif k == 'switch':
                for _, body in s.cases:
                    walk(body)
                if s.default:
                    walk(s.default)
            elif k == 'block':
                walk(s.body)

    walk(func.body)
    return names


class Lowerer(object):
    def __init__(self, func, virtual_regs=True, contexts=True):
        self.func = func
        self.virtual_regs = virtual_regs
        self.contexts = contexts
        self.vars = collect_vars(func)
        self.fn = Function(func.name)
        self.cur = None
        self.env = {}
        self.loops = []          # stack of (break target, continue target or None)

    # -- block helpers -----------------------------------------------------
    def new_block(self, name):
        b = self.fn.new_block(name)
        for v in self.vars:
            self.fn.add_param(b, v)
        return b

    def start(self, b):
        self.cur = b
        self.env = dict(zip(self.vars, b.params))

    def edge(self, target):
        return Edge(target, [self.env[v] for v in self.vars])

    def jump(self, target):
        self.cur.term = Term.br(self.edge(target))

    def emit(self, op, args=(), k=None, name=None):
        return self.fn.emit(self.cur, op, args, k, name)

    def const(self, k):
        return self.emit('const', [], k)

    # -- driver ------------------------------------------------------------
    def lower(self):
        entry = self.fn.new_block('entry')
        self.cur = entry
        self.env = {}
        for name in self.func.params:
            self.env[name] = self.fn.add_param(entry, name)
        for name in self.vars:
            if name not in self.env:
                self.env[name] = self.const(0)
        self.stmts(self.func.body)
        if self.cur.term is None:
            self.cur.term = Term.ret(self.const(0))
        return self.fn

    def stmts(self, body):
        for s in body:
            self.stmt(s)

    def stmt(self, s):
        if self.cur.term is not None:
            # Code after return/break/continue: lower it into a block without
            # predecessors; the clean-up passes delete it.
            self.start(self.new_block('dead'))
        k = s.kind
        if k == 'var':
            self.env[s.name] = self.expr(s.init) if s.init is not None else self.const(0)
        elif k == 'assign':
            self.check_var(s.name, s.line)
            self.env[s.name] = self.expr(s.expr)
        elif k == 'store':
            self.check_var(s.name, s.line)
            mem = self.env[s.name]
            idx = self.expr(s.index)
            val = self.expr(s.expr)
            self.emit('store', [mem, idx, val])
        elif k == 'if':
            self.lower_if(s)
        elif k == 'while':
            self.lower_while(s)
        elif k == 'switch':
            self.lower_switch(s)
        elif k == 'break':
            if not self.loops:
                raise MinCError('break outside a loop or switch', s.line)
            self.jump(self.loops[-1][0])
        elif k == 'continue':
            targets = [c for _, c in self.loops if c is not None]
            if not targets:
                raise MinCError('continue outside a loop', s.line)
            self.jump(targets[-1])
        elif k == 'return':
            v = self.expr(s.expr) if s.expr is not None else self.const(0)
            self.cur.term = Term.ret(v)
        elif k == 'expr':
            self.expr(s.expr)
        elif k == 'block':
            self.stmts(s.body)
        else:
            raise MinCError('cannot lower statement %r' % k, s.line)

    def check_var(self, name, line):
        if name not in self.env:
            raise MinCError('undeclared variable %r' % name, line)

    def lower_if(self, s):
        c = self.expr(s.cond)
        then_b = self.new_block('then')
        else_b = self.new_block('else') if s.els is not None else None
        join = self.new_block('endif')
        self.cur.term = Term.br_if(c, self.edge(then_b), self.edge(else_b or join))
        self.start(then_b)
        self.stmts(s.then)
        if self.cur.term is None:
            self.jump(join)
        if else_b is not None:
            self.start(else_b)
            self.stmts(s.els)
            if self.cur.term is None:
                self.jump(join)
        self.start(join)

    def lower_while(self, s):
        head = self.new_block('while_head')
        self.jump(head)
        self.start(head)
        c = self.expr(s.cond)
        body = self.new_block('while_body')
        exit_b = self.new_block('while_end')
        self.cur.term = Term.br_if(c, self.edge(body), self.edge(exit_b))
        self.start(body)
        self.loops.append((exit_b, head))
        self.stmts(s.body)
        self.loops.pop()
        if self.cur.term is None:
            self.jump(head)
        self.start(exit_b)

    def lower_switch(self, s):
        v = self.expr(s.expr)
        join = self.new_block('switch_end')
        case_blocks = [(k, self.new_block('case %d' % k)) for k, _ in s.cases]
        default_b = self.new_block('default') if s.default is not None else join
        self.cur.term = Term.switch(v, [k for k, _ in case_blocks],
                                    [self.edge(b) for _, b in case_blocks],
                                    self.edge(default_b))
        bodies = [(b, body) for (_, b), (_, body) in zip(case_blocks, s.cases)]
        if s.default is not None:
            bodies.append((default_b, s.default))
        for b, body in bodies:
            self.start(b)
            self.loops.append((join, None))
            self.stmts(body)
            self.loops.pop()
            if self.cur.term is None:
                self.jump(join)
        self.start(join)

    # -- expressions -------------------------------------------------------
    def expr(self, e):
        k = e.kind
        if k == 'num':
            return self.const(e.value)
        if k == 'name':
            if e.name not in self.env:
                raise MinCError('undeclared variable %r' % e.name, e.line)
            return self.env[e.name]
        if k == 'bin':
            a = self.expr(e.a)
            b = self.expr(e.b)
            return self.emit(BINOP_OF_SYMBOL[e.op], [a, b])
        if k == 'un':
            a = self.expr(e.a)
            return self.emit('neg' if e.op == '-' else 'not', [a])
        if k == 'index':
            self.check_var(e.name, e.line)
            mem = self.env[e.name]
            return self.emit('load', [mem, self.expr(e.index)])
        if k == 'call':
            return self.call(e)
        raise MinCError('cannot lower expression %r' % k, e.line)

    def call(self, e):
        name = e.name
        if name not in INTRINSICS:
            raise MinCError('unknown function %r (MinC has no user-defined calls)' % name, e.line)
        if len(e.args) != INTRINSICS[name]:
            raise MinCError('%s takes %d argument(s)' % (name, INTRINSICS[name]), e.line)
        if name in CONTEXT_INTRINSICS:
            if self.contexts:
                self.emit(name, [self.expr(a) for a in e.args])
            return self.const(0)
        args = [self.expr(a) for a in e.args]
        if name == 'print':
            self.emit('print', args)
            return self.const(0)
        if name == 'read_reg':
            if self.virtual_regs:
                return self.emit('read_reg', args, name='r')
            return self.emit('load', [self.regs_mem(e), args[0]])
        if name == 'write_reg':
            if self.virtual_regs:
                self.emit('write_reg', args)
            else:
                self.emit('store', [self.regs_mem(e), args[0], args[1]])
            return self.const(0)
        raise MinCError('unknown intrinsic %r' % name, e.line)

    def regs_mem(self, e):
        if 'regs' not in self.env:
            raise MinCError('read_reg/write_reg without virtual registers need a '
                            'variable named "regs"', e.line)
        return self.env['regs']


def lower(prog, name=None, virtual_regs=True, contexts=True):
    """Lower one function of a parsed Program to block-local SSA IR."""
    return Lowerer(prog.func(name), virtual_regs, contexts).lower()
