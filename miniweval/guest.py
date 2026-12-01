"""Guest programs: bytecode compilers for the two machines, a disassembler and a
reference evaluator.

Guest programs are MinC functions with at most two integer parameters, integer
variables, while/if/else, break/continue, print and return (no arrays, no
switch, no calls).  They are compiled to bytecode for:

RegVM   an accumulator machine with registers.  Instruction = (opcode, arg).
        LOADI k: acc = k        LOAD r: acc = reg[r]     STORE r: reg[r] = acc
        ADD..NE r: acc = acc OP reg[r]                   NEG, NOT: acc = OP acc
        JMP t, JZ t (jump if acc == 0), PRINT (print acc), HALT (return acc)
StackVM a stack machine.  The operand stack lives in registers STACK + sp.
        PUSH k, LOAD r (push reg[r]), STORE r (pop into reg[r]),
        ADD..NE (pop b, pop a, push a OP b), NEG, NOT, JMP t, JZ t (pop),
        PRINT (pop), HALT (pop and return)

Both machines have 20 opcodes, and the guest's parameters arrive in registers
0 and 1.  The interpreters themselves are written in MinC (interps/*.mc).
"""

from .minc import MinCError
from .lower import collect_vars
from .ir import fold, BINOP_OF_SYMBOL

REG_OPS = ['HALT', 'LOADI', 'LOAD', 'STORE', 'ADD', 'SUB', 'MUL', 'DIV', 'MOD',
           'LT', 'LE', 'GT', 'GE', 'EQ', 'NE', 'JMP', 'JZ', 'PRINT', 'NEG', 'NOT']
STACK_OPS = ['HALT', 'PUSH', 'LOAD', 'STORE', 'ADD', 'SUB', 'MUL', 'DIV', 'MOD',
             'LT', 'LE', 'GT', 'GE', 'EQ', 'NE', 'JMP', 'JZ', 'PRINT', 'NEG', 'NOT']
BIN_OPCODE = {'+': 'ADD', '-': 'SUB', '*': 'MUL', '/': 'DIV', '%': 'MOD',
              '<': 'LT', '<=': 'LE', '>': 'GT', '>=': 'GE', '==': 'EQ', '!=': 'NE'}

NREGS = 64          # registers available for guest variables (and RegVM temporaries)
STACK = 64          # first register of the StackVM operand stack
STACK_SLOTS = 64
REGS_SIZE = STACK + STACK_SLOTS     # size of the regs memory passed to the interpreters
MAX_PARAMS = 2


class Bytecode(object):
    def __init__(self, vm, code, regnames, nparams):
        self.vm = vm                  # 'reg' or 'stack'
        self.code = code              # list of ints, two words per instruction
        self.regnames = regnames      # register -> guest variable / temporary name
        self.nparams = nparams

    @property
    def ops(self):
        return REG_OPS if self.vm == 'reg' else STACK_OPS

    def __len__(self):
        return len(self.code) // 2

    def disassemble(self):
        return disassemble(self)


class _Compiler(object):
    OPS = None

    def __init__(self, prog):
        func = prog.func()
        if len(func.params) > MAX_PARAMS:
            raise MinCError('guest programs take at most %d parameters' % MAX_PARAMS, func.line)
        self.func = func
        self.vars = collect_vars(func)
        self.reg = dict((v, n) for n, v in enumerate(self.vars))
        if len(self.vars) > NREGS:
            raise MinCError('too many variables (at most %d)' % NREGS, func.line)
        self.regnames = dict((n, v) for v, n in self.reg.items())
        self.code = []
        self.loops = []
        self.opcode = dict((name, n) for n, name in enumerate(self.OPS))

    def emit(self, op, arg=0):
        self.code += [self.opcode[op], arg]
        return len(self.code) - 1         # index of the argument word, for patching

    def here(self):
        return len(self.code)

    def patch(self, at, target):
        self.code[at] = target

    def compile(self):
        self.stmts(self.func.body)
        self.zero()
        self.emit('HALT')
        return Bytecode(self.VM, self.code, self.regnames, len(self.func.params))

    def var(self, name, line):
        if name not in self.reg:
            raise MinCError('undeclared variable %r' % name, line)
        return self.reg[name]

    def stmts(self, body):
        for s in body:
            self.stmt(s)

    def stmt(self, s):
        k = s.kind
        if k == 'var':
            if s.init is None:
                self.zero()
            else:
                self.expr(s.init)
            self.emit('STORE', self.reg[s.name])
        elif k == 'assign':
            r = self.var(s.name, s.line)
            self.expr(s.expr)
            self.emit('STORE', r)
        elif k == 'expr':
            e = s.expr
            if e.kind != 'call' or e.name != 'print' or len(e.args) != 1:
                raise MinCError('the only expression statement allowed in a guest '
                                'program is print(e)', s.line)
            self.expr(e.args[0])
            self.emit('PRINT')
        elif k == 'if':
            self.expr(s.cond)
            jz = self.emit('JZ')
            self.stmts(s.then)
            if s.els is not None:
                jmp = self.emit('JMP')
                self.patch(jz, self.here())
                self.stmts(s.els)
                self.patch(jmp, self.here())
            else:
                self.patch(jz, self.here())
        elif k == 'while':
            top = self.here()
            self.expr(s.cond)
            jz = self.emit('JZ')
            self.loops.append((top, []))
            self.stmts(s.body)
            _, breaks = self.loops.pop()
            self.emit('JMP', top)
            for b in [jz] + breaks:
                self.patch(b, self.here())
        elif k == 'break':
            if not self.loops:
                raise MinCError('break outside a loop', s.line)
            self.loops[-1][1].append(self.emit('JMP'))
        elif k == 'continue':
            if not self.loops:
                raise MinCError('continue outside a loop', s.line)
            self.emit('JMP', self.loops[-1][0])
        elif k == 'return':
            if s.expr is None:
                self.zero()
            else:
                self.expr(s.expr)
            self.emit('HALT')
        elif k == 'block':
            self.stmts(s.body)
        else:
            raise MinCError('%s is not supported in guest programs' % k, s.line)

    def check_expr(self, e):
        if e.kind in ('call', 'index'):
            raise MinCError('%s is not supported in guest expressions'
                            % ('calls' if e.kind == 'call' else 'arrays'), e.line)


class RegCompiler(_Compiler):
    OPS = REG_OPS
    VM = 'reg'

    def zero(self):
        self.emit('LOADI', 0)

    def temp(self, depth, line):
        r = len(self.vars) + depth
        if r >= NREGS:
            raise MinCError('expression too deep for the register machine', line)
        self.regnames[r] = 't%d' % depth
        return r

    def expr(self, e, depth=0):
        """Leave the value of e in the accumulator; temporaries from depth on are free."""
        self.check_expr(e)
        k = e.kind
        if k == 'num':
            self.emit('LOADI', e.value)
        elif k == 'name':
            self.emit('LOAD', self.var(e.name, e.line))
        elif k == 'un':
            self.expr(e.a, depth)
            self.emit('NEG' if e.op == '-' else 'NOT')
        elif e.op in ('&&', '||'):
            # Encoded with arithmetic: (a != 0) * (b != 0), or !!((a != 0) + (b != 0))
            t = self.temp(depth, e.line)
            self.expr(e.b, depth)
            self.emit('NOT')
            self.emit('NOT')
            self.emit('STORE', t)
            self.expr(e.a, depth + 1)
            self.emit('NOT')
            self.emit('NOT')
            if e.op == '&&':
                self.emit('MUL', t)
            else:
                self.emit('ADD', t)
                self.emit('NOT')
                self.emit('NOT')
        else:
            op = BIN_OPCODE[e.op]
            if e.b.kind == 'name':
                self.expr(e.a, depth)
                self.emit(op, self.var(e.b.name, e.b.line))
            else:
                t = self.temp(depth, e.line)
                self.expr(e.b, depth)
                self.emit('STORE', t)
                self.expr(e.a, depth + 1)
                self.emit(op, t)


class StackCompiler(_Compiler):
    OPS = STACK_OPS
    VM = 'stack'
    # Change of the stack depth caused by each opcode.
    EFFECT = dict([(op, -1) for op in BIN_OPCODE.values()] +
                  [('PUSH', 1), ('LOAD', 1), ('STORE', -1), ('PRINT', -1), ('JZ', -1),
                   ('HALT', -1), ('NEG', 0), ('NOT', 0), ('JMP', 0)])

    def __init__(self, prog):
        _Compiler.__init__(self, prog)
        self.depth = 0

    def emit(self, op, arg=0):
        # Statements start and end with an empty stack, so the depth is static.
        self.depth = max(0, self.depth + self.EFFECT[op])
        if self.depth > STACK_SLOTS:
            raise MinCError('expression too deep for the stack machine')
        return _Compiler.emit(self, op, arg)

    def zero(self):
        self.emit('PUSH', 0)

    def expr(self, e):
        self.check_expr(e)
        k = e.kind
        if k == 'num':
            self.emit('PUSH', e.value)
        elif k == 'name':
            self.emit('LOAD', self.var(e.name, e.line))
        elif k == 'un':
            self.expr(e.a)
            self.emit('NEG' if e.op == '-' else 'NOT')
        elif e.op in ('&&', '||'):
            self.expr(e.a)
            self.emit('NOT')
            self.emit('NOT')
            self.expr(e.b)
            self.emit('NOT')
            self.emit('NOT')
            if e.op == '&&':
                self.emit('MUL')
            else:
                self.emit('ADD')
                self.emit('NOT')
                self.emit('NOT')
        else:
            self.expr(e.a)
            self.expr(e.b)
            self.emit(BIN_OPCODE[e.op])


def compile_guest(prog, vm):
    """Compile the guest program (parsed MinC) to bytecode for vm ('reg' or 'stack')."""
    if vm == 'reg':
        return RegCompiler(prog).compile()
    if vm == 'stack':
        return StackCompiler(prog).compile()
    raise ValueError('unknown vm %r' % vm)


def disassemble(bc):
    ops = bc.ops
    width = max(4, len(str(len(bc.code))))
    lines = []
    for pc in range(0, len(bc.code), 2):
        op, arg = bc.code[pc], bc.code[pc + 1]
        name = ops[op] if 0 <= op < len(ops) else '?%d' % op
        comment = ''
        takes_arg = True
        if name in ('JMP', 'JZ'):
            comment = '-> %d' % arg
        elif name in ('LOAD', 'STORE') or (bc.vm == 'reg' and name in BIN_OPCODE.values()):
            comment = bc.regnames.get(arg, 'r%d' % arg)
        elif name in ('LOADI', 'PUSH'):
            pass
        else:
            takes_arg = False
        text = '%*d  %-6s %s' % (width, pc, name, str(arg) if takes_arg else '')
        if comment:
            text = '%-22s ; %s' % (text, comment)
        lines.append(text.rstrip())
    return '\n'.join(lines)


# -- reference evaluator --------------------------------------------------------

class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class EvalError(Exception):
    pass


def evaluate(prog, args, step_limit=10000000):
    """Evaluate a guest program directly on its syntax tree (an oracle that
    shares no code with the compilers).  Returns (result, output)."""
    func = prog.func()
    # MinC variables are function-scoped and start at 0, as in the compilers.
    env = dict((v, 0) for v in collect_vars(func))
    for n, p in enumerate(func.params):
        env[p] = args[n] if n < len(args) else 0
    out = []
    steps = [0]

    def ev(e):
        k = e.kind
        if k == 'num':
            return e.value
        if k == 'name':
            if e.name not in env:
                raise EvalError('undeclared variable %r' % e.name)
            return env[e.name]
        if k == 'un':
            v = ev(e.a)
            return -v if e.op == '-' else int(v == 0)
        if k == 'bin':
            a, b = ev(e.a), ev(e.b)
            r = fold(BINOP_OF_SYMBOL[e.op], [a, b])
            if r is None:
                raise EvalError('division by zero')
            return r
        raise EvalError('unsupported expression %s' % k)

    def run(stmts):
        for s in stmts:
            steps[0] += 1
            if steps[0] > step_limit:
                raise EvalError('step limit exceeded')
            k = s.kind
            if k == 'var':
                env[s.name] = ev(s.init) if s.init is not None else 0
            elif k == 'assign':
                if s.name not in env:
                    raise EvalError('undeclared variable %r' % s.name)
                env[s.name] = ev(s.expr)
            elif k == 'expr':
                out.append(ev(s.expr.args[0]))
            elif k == 'if':
                if ev(s.cond) != 0:
                    run(s.then)
                elif s.els is not None:
                    run(s.els)
            elif k == 'while':
                while ev(s.cond) != 0:
                    try:
                        run(s.body)
                    except _Break:
                        break
                    except _Continue:
                        continue
            elif k == 'break':
                raise _Break()
            elif k == 'continue':
                raise _Continue()
            elif k == 'return':
                raise _Return(ev(s.expr) if s.expr is not None else 0)
            elif k == 'block':
                run(s.body)
            else:
                raise EvalError('unsupported statement %s' % k)

    try:
        run(func.body)
    except _Return as r:
        return r.value, out
    return 0, out
