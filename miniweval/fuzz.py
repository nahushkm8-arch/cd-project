"""Random guest programs for differential testing.

Each program has two parameters, four variables, nested conditionals, bounded
loops with break and continue, prints, and all operators.  Every program is run
on two inputs in all configurations; the direct compiler and the reference
evaluator on the syntax tree are the oracles.
"""

import random

from . import driver, guest, minc

BINOPS = ['+', '-', '*', '/', '%', '<', '<=', '>', '>=', '==', '!=', '&&', '||']
MOD = 1009


class Gen(object):
    def __init__(self, rng):
        self.rng = rng
        self.vars = ['x0', 'x1', 'x2', 'x3']
        self.readable = ['a', 'b'] + self.vars
        self.counters = []
        self.nloops = 0
        self.lines = []

    def expr(self, depth=0):
        r = self.rng
        if depth >= 3 or r.random() < 0.3:
            if r.random() < 0.35:
                return str(r.randint(-5, 20))
            return r.choice(self.readable + self.counters)
        k = r.random()
        if k < 0.12:
            return '-(%s)' % self.expr(depth + 1)
        if k < 0.2:
            return '!(%s)' % self.expr(depth + 1)
        op = r.choice(BINOPS)
        if op in ('/', '%'):
            # Divide by a non-zero constant so that no program traps.
            d = r.choice([1, 2, 3, 5, 7, -3])
            return '(%s %s %d)' % (self.expr(depth + 1), op, d)
        return '(%s %s %s)' % (self.expr(depth + 1), op, self.expr(depth + 1))

    def emit(self, ind, s):
        self.lines.append('    ' * ind + s)

    def block(self, ind, depth, n):
        for _ in range(n):
            self.stmt(ind, depth)

    def stmt(self, ind, depth):
        r = self.rng
        k = r.random()
        if depth < 3 and k < 0.2:
            self.emit(ind, 'if (%s) {' % self.expr())
            self.block(ind + 1, depth + 1, r.randint(1, 3))
            if r.random() < 0.5:
                self.emit(ind, '} else {')
                self.block(ind + 1, depth + 1, r.randint(1, 3))
            self.emit(ind, '}')
        elif depth < 2 and k < 0.35:
            c = 'l%d' % self.nloops
            self.nloops += 1
            self.emit(ind, 'var %s = 0;' % c)
            self.emit(ind, 'while (%s < %d) {' % (c, r.randint(1, 6)))
            self.emit(ind + 1, '%s = %s + 1;' % (c, c))
            self.counters.append(c)
            self.block(ind + 1, depth + 1, r.randint(1, 4))
            if r.random() < 0.4:
                self.emit(ind + 1, 'if (%s) { %s; }' % (self.expr(1), r.choice(['break', 'continue'])))
                self.block(ind + 1, depth + 1, 1)
            self.counters.pop()
            self.emit(ind, '}')
        elif k < 0.45:
            self.emit(ind, 'print(%s);' % self.expr())
        else:
            self.emit(ind, '%s = (%s) %% %d;' % (r.choice(self.vars), self.expr(), MOD))

    def program(self):
        self.emit(0, 'func main(a, b) {')
        for v in self.vars:
            self.emit(1, 'var %s = %s;' % (v, self.expr(2)))
        self.block(1, 0, self.rng.randint(3, 8))
        self.emit(1, 'return %s;' % self.expr())
        self.emit(0, '}')
        return '\n'.join(self.lines) + '\n'


def random_program(rng):
    return Gen(rng).program()


def run_fuzz(n=120, seed=2026, vms=driver.VMS, modes=('interp', 'weval', 'weval+regs'),
             verbose=False):
    """Differential test.  Returns a summary dict; mismatches are listed."""
    rng = random.Random(seed)
    totals = dict(((vm, m), 0) for vm in vms for m in modes)
    totals_direct = 0
    comparisons = 0
    mismatches = []
    inputs = 0
    for k in range(n):
        src = random_program(rng)
        prog = minc.parse(src)
        args_list = [[rng.randint(-10, 30), rng.randint(-10, 30)] for _ in range(2)]
        direct = driver.build(src, 'reg', 'direct')
        builds = dict(((vm, m), driver.build(src, vm, m)) for vm in vms for m in modes)
        for args in args_list:
            inputs += 1
            ref_value, ref_out = guest.evaluate(prog, args)
            d = direct.run(args)
            totals_direct += d.count
            if (d.value, d.output) != (ref_value, ref_out):
                mismatches.append({'program': k, 'args': args, 'config': 'direct vs reference',
                                   'source': src})
            for key, b in builds.items():
                r = b.run(args)
                comparisons += 1
                totals[key] += r.count
                if not r.same_behaviour(d):
                    mismatches.append({'program': k, 'args': args, 'config': '%s %s' % key,
                                       'expected': [d.value, d.output],
                                       'got': [r.value, r.output], 'source': src})
        if verbose and (k + 1) % 20 == 0:
            print('  %d/%d programs, %d mismatches' % (k + 1, n, len(mismatches)))
    return {
        'programs': n, 'inputs': inputs, 'seed': seed,
        'comparisons': comparisons, 'mismatches': mismatches,
        'totals': dict(('%s %s' % k, v) for k, v in totals.items()),
        'total_direct': totals_direct,
    }
