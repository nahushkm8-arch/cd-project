"""MinC: a small C-like language. Lexer and recursive-descent parser.

MinC is used twice in this project: the two bytecode interpreters are written
in it (interps/*.mc), and so are the guest programs that those interpreters run
(examples/*.mc).

    program   := { 'const' NAME '=' expr ';' | func }
    func      := 'func' NAME '(' [NAME {',' NAME}] ')' block
    block     := '{' { stmt } '}'
    stmt      := 'var' NAME ['=' expr] ';'
               | NAME '=' expr ';'
               | NAME '[' expr ']' '=' expr ';'
               | 'if' '(' expr ')' block ['else' (block | if-stmt)]
               | 'while' '(' expr ')' block
               | 'switch' '(' expr ')' '{' {'case' expr ':' block} ['default' ':' block] '}'
               | 'break' ';' | 'continue' ';' | 'return' [expr] ';'
               | expr ';' | block

Expressions use precedence climbing.  From loosest to tightest:
    ||   &&   == !=   < <= > >=   + -   * / %   unary - !
Both && and || evaluate both operands (MinC expressions have no side effects
apart from intrinsic calls) and produce 0 or 1.  Switch cases do not fall
through; `break` leaves the innermost loop or switch.  Integers are unbounded
and / and % round toward minus infinity (Python semantics).
"""

import re


class MinCError(Exception):
    """A lexical, syntax or semantic error in MinC source."""

    def __init__(self, msg, line=None):
        self.msg = msg
        self.line = line
        Exception.__init__(self, msg if line is None else 'line %d: %s' % (line, msg))


KEYWORDS = {'func', 'var', 'const', 'if', 'else', 'while', 'switch', 'case',
            'default', 'break', 'continue', 'return'}

_TOKEN_RE = re.compile(r'''
    (?P<ws>[ \t\r]+)
  | (?P<nl>\n)
  | (?P<lcomment>//[^\n]*)
  | (?P<bcomment>/\*.*?\*/)
  | (?P<num>\d+)
  | (?P<id>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<op>==|!=|<=|>=|&&|\|\||[-+*/%<>=!(){}\[\];:,])
''', re.S | re.X)


class Token(object):
    __slots__ = ('kind', 'value', 'line')

    def __init__(self, kind, value, line):
        self.kind = kind      # 'num', 'id', 'kw', 'op', 'eof'
        self.value = value
        self.line = line

    def __repr__(self):
        return 'Token(%s, %r, line %d)' % (self.kind, self.value, self.line)


def tokenize(src):
    """Split MinC source into a list of tokens ending with an 'eof' token."""
    toks = []
    pos, line = 0, 1
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if not m:
            if src.startswith('/*', pos):
                raise MinCError('unterminated comment', line)
            raise MinCError('unexpected character %r' % src[pos], line)
        kind = m.lastgroup
        text = m.group(kind)
        if kind == 'num':
            toks.append(Token('num', int(text), line))
        elif kind == 'id':
            toks.append(Token('kw' if text in KEYWORDS else 'id', text, line))
        elif kind == 'op':
            toks.append(Token('op', text, line))
        line += text.count('\n')
        pos = m.end()
    toks.append(Token('eof', None, line))
    return toks


class Node(object):
    """A syntax-tree node: `kind` plus keyword fields."""

    def __init__(self, kind, line, **fields):
        self.kind = kind
        self.line = line
        self.__dict__.update(fields)

    def __repr__(self):
        fields = ', '.join('%s=%r' % (k, v) for k, v in sorted(self.__dict__.items())
                           if k not in ('kind', 'line'))
        return '%s(%s)' % (self.kind, fields)


class Program(object):
    def __init__(self, consts, funcs):
        self.consts = consts          # name -> int
        self.funcs = funcs            # list of Node('func')

    def func(self, name=None):
        """The named function; by default `main`, else the first one."""
        if not self.funcs:
            raise MinCError('program has no function')
        if name is None:
            for f in self.funcs:
                if f.name == 'main':
                    return f
            return self.funcs[0]
        for f in self.funcs:
            if f.name == name:
                return f
        raise MinCError('no function named %r' % name)


PREC = {'||': 1, '&&': 2, '==': 3, '!=': 3, '<': 4, '<=': 4, '>': 4, '>=': 4,
        '+': 5, '-': 5, '*': 6, '/': 6, '%': 6}


def eval_const(e, consts=None):
    """Evaluate a constant expression (case labels, const declarations)."""
    from .ir import fold, BINOP_OF_SYMBOL, UNOP_OF_SYMBOL
    if e.kind == 'num':
        return e.value
    if e.kind == 'name' and consts is not None and e.name in consts:
        return consts[e.name]
    if e.kind == 'un':
        r = fold(UNOP_OF_SYMBOL[e.op], [eval_const(e.a, consts)])
    elif e.kind == 'bin':
        r = fold(BINOP_OF_SYMBOL[e.op], [eval_const(e.a, consts), eval_const(e.b, consts)])
    else:
        raise MinCError('expected a constant expression', e.line)
    if r is None:
        raise MinCError('division by zero in constant expression', e.line)
    return r


class Parser(object):
    def __init__(self, src):
        self.toks = tokenize(src)
        self.i = 0
        self.consts = {}

    # -- token helpers -------------------------------------------------
    @property
    def tok(self):
        return self.toks[self.i]

    def peek(self, k=1):
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def at(self, value, kind=None):
        t = self.tok
        if t.kind in ('num', 'eof'):
            return False
        return t.value == value and (kind is None or t.kind == kind)

    def advance(self):
        t = self.tok
        self.i += 1
        return t

    def expect(self, value):
        t = self.tok
        if t.value != value or t.kind in ('num', 'id', 'eof'):
            raise MinCError('expected %r but found %s' % (value, self.describe(t)), t.line)
        return self.advance()

    def expect_id(self):
        t = self.tok
        if t.kind != 'id':
            raise MinCError('expected a name but found %s' % self.describe(t), t.line)
        return self.advance().value

    @staticmethod
    def describe(t):
        if t.kind == 'eof':
            return 'end of input'
        return repr(t.value)

    # -- top level -----------------------------------------------------
    def parse_program(self):
        funcs = []
        while self.tok.kind != 'eof':
            if self.at('const', 'kw'):
                line = self.advance().line
                name = self.expect_id()
                if name in self.consts:
                    raise MinCError('constant %r defined twice' % name, line)
                self.expect('=')
                self.consts[name] = eval_const(self.parse_expr(), self.consts)
                self.expect(';')
            elif self.at('func', 'kw'):
                funcs.append(self.parse_func())
            else:
                raise MinCError('expected "func" or "const" but found %s'
                                % self.describe(self.tok), self.tok.line)
        names = [f.name for f in funcs]
        for n in names:
            if names.count(n) > 1:
                raise MinCError('function %r defined twice' % n)
        return Program(dict(self.consts), funcs)

    def parse_func(self):
        line = self.expect('func').line
        name = self.expect_id()
        self.expect('(')
        params = []
        if not self.at(')'):
            params.append(self.expect_id())
            while self.at(','):
                self.advance()
                params.append(self.expect_id())
        self.expect(')')
        if len(set(params)) != len(params):
            raise MinCError('duplicate parameter name', line)
        body = self.parse_block()
        return Node('func', line, name=name, params=params, body=body)

    def parse_block(self):
        self.expect('{')
        stmts = []
        while not self.at('}'):
            if self.tok.kind == 'eof':
                raise MinCError('missing "}"', self.tok.line)
            stmts.append(self.parse_stmt())
        self.expect('}')
        return stmts

    # -- statements ----------------------------------------------------
    def parse_stmt(self):
        t = self.tok
        line = t.line
        if t.kind == 'kw':
            v = t.value
            if v == 'var':
                self.advance()
                name = self.expect_id()
                self.check_not_const(name, line)
                init = None
                if self.at('='):
                    self.advance()
                    init = self.parse_expr()
                self.expect(';')
                return Node('var', line, name=name, init=init)
            if v == 'if':
                return self.parse_if()
            if v == 'while':
                self.advance()
                self.expect('(')
                cond = self.parse_expr()
                self.expect(')')
                return Node('while', line, cond=cond, body=self.parse_block())
            if v == 'switch':
                return self.parse_switch()
            if v in ('break', 'continue'):
                self.advance()
                self.expect(';')
                return Node(v, line)
            if v == 'return':
                self.advance()
                e = None
                if not self.at(';'):
                    e = self.parse_expr()
                self.expect(';')
                return Node('return', line, expr=e)
            raise MinCError('unexpected %r' % v, line)
        if self.at('{'):
            return Node('block', line, body=self.parse_block())
        nxt = self.peek()
        if t.kind == 'id' and nxt.kind == 'op' and nxt.value == '=':
            name = self.advance().value
            self.check_not_const(name, line)
            self.advance()
            e = self.parse_expr()
            self.expect(';')
            return Node('assign', line, name=name, expr=e)
        if t.kind == 'id' and nxt.kind == 'op' and nxt.value == '[':
            # Either a store `a[i] = e;` or an expression statement starting with a load.
            save = self.i
            name = self.advance().value
            self.advance()
            idx = self.parse_expr()
            self.expect(']')
            if self.at('='):
                self.advance()
                e = self.parse_expr()
                self.expect(';')
                return Node('store', line, name=name, index=idx, expr=e)
            self.i = save
        e = self.parse_expr()
        self.expect(';')
        return Node('expr', line, expr=e)

    def check_not_const(self, name, line):
        if name in self.consts:
            raise MinCError('cannot assign to constant %r' % name, line)

    def parse_if(self):
        line = self.expect('if').line
        self.expect('(')
        cond = self.parse_expr()
        self.expect(')')
        then = self.parse_block()
        els = None
        if self.at('else', 'kw'):
            self.advance()
            if self.at('if', 'kw'):
                els = [self.parse_if()]
            else:
                els = self.parse_block()
        return Node('if', line, cond=cond, then=then, els=els)

    def parse_switch(self):
        line = self.expect('switch').line
        self.expect('(')
        e = self.parse_expr()
        self.expect(')')
        self.expect('{')
        cases, default, seen = [], None, set()
        while not self.at('}'):
            t = self.tok
            if self.at('case', 'kw'):
                self.advance()
                k = eval_const(self.parse_expr(), self.consts)
                if k in seen:
                    raise MinCError('duplicate case %d' % k, t.line)
                seen.add(k)
                self.expect(':')
                cases.append((k, self.parse_block()))
            elif self.at('default', 'kw'):
                if default is not None:
                    raise MinCError('duplicate default', t.line)
                self.advance()
                self.expect(':')
                default = self.parse_block()
            else:
                raise MinCError('expected "case" or "default" but found %s'
                                % self.describe(t), t.line)
        self.expect('}')
        return Node('switch', line, expr=e, cases=cases, default=default)

    # -- expressions (precedence climbing) --------------------------------
    def parse_expr(self, min_prec=1):
        lhs = self.parse_unary()
        while True:
            t = self.tok
            if t.kind != 'op' or t.value not in PREC or PREC[t.value] < min_prec:
                return lhs
            op = self.advance().value
            rhs = self.parse_expr(PREC[op] + 1)
            lhs = Node('bin', t.line, op=op, a=lhs, b=rhs)

    def parse_unary(self):
        t = self.tok
        if t.kind == 'op' and t.value in ('-', '!'):
            self.advance()
            a = self.parse_unary()
            if t.value == '-' and a.kind == 'num':
                return Node('num', t.line, value=-a.value)
            return Node('un', t.line, op=t.value, a=a)
        return self.parse_primary()

    def parse_primary(self):
        t = self.tok
        if t.kind == 'num':
            self.advance()
            return Node('num', t.line, value=t.value)
        if t.kind == 'id':
            self.advance()
            if self.at('('):
                self.advance()
                args = []
                if not self.at(')'):
                    args.append(self.parse_expr())
                    while self.at(','):
                        self.advance()
                        args.append(self.parse_expr())
                self.expect(')')
                return Node('call', t.line, name=t.value, args=args)
            if self.at('['):
                self.advance()
                idx = self.parse_expr()
                self.expect(']')
                return Node('index', t.line, name=t.value, index=idx)
            if t.value in self.consts:
                return Node('num', t.line, value=self.consts[t.value])
            return Node('name', t.line, name=t.value)
        if self.at('('):
            self.advance()
            e = self.parse_expr()
            self.expect(')')
            return e
        raise MinCError('expected an expression but found %s' % self.describe(t), t.line)


def parse(src):
    """Parse MinC source text into a Program."""
    return Parser(src).parse_program()
