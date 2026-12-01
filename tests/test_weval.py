"""Specialisation: the claims of the paper, checked one by one."""

import os
import unittest

from miniweval import driver, guest, minc, lower, weval, opt
from miniweval.ir import verify

EXAMPLES = sorted(f[:-3] for f in os.listdir(driver.EXAMPLES_DIR) if f.endswith('.mc'))
ARGS = {'sum': [300], 'fib': [200], 'gcd': [30, 36], 'primes': [200],
        'collatz': [30], 'poly': [12]}


def ops_of(fn):
    return [i.op for b in fn.blocks for i in b.insts]


class WevalTests(unittest.TestCase):
    def test_all_modes_agree(self):
        for name in EXAMPLES:
            src = driver.read_example(name)
            prog = minc.parse(src)
            want = guest.evaluate(prog, ARGS[name])
            for vm, mode, r in driver.compare(src, ARGS[name]):
                self.assertEqual((r.value, r.output), want, '%s %s %s' % (name, vm, mode))

    def test_reference_executor_agrees_with_backend(self):
        src = driver.read_example('gcd')
        for vm in driver.VMS:
            for mode in driver.MODES:
                b = driver.build(src, vm, mode)
                fast, ref = b.run([12, 18]), b.run_reference([12, 18])
                self.assertEqual((fast.value, fast.output, fast.count),
                                 (ref.value, ref.output, ref.count), '%s %s' % (vm, mode))

    def test_dispatch_disappears(self):
        # No fetch, no decode, no dispatch: the residual code contains no load
        # from the bytecode and no switch.
        for name in EXAMPLES:
            for vm in driver.VMS:
                b = driver.build(driver.read_example(name), vm, 'weval')
                self.assertFalse(any(blk.term.kind == 'switch' for blk in b.fn.blocks))
                code = b.fn.params[0]
                loads = [i for blk in b.fn.blocks for i in blk.insts
                         if i.op == 'load' and i.args[0] is code]
                self.assertEqual(loads, [], '%s %s' % (name, vm))

    def test_virtual_registers_remove_memory_traffic(self):
        for name in EXAMPLES:
            for vm in driver.VMS:
                b = driver.build(driver.read_example(name), vm, 'weval+regs')
                ops = ops_of(b.fn)
                for op in ('load', 'store', 'read_reg', 'write_reg'):
                    self.assertNotIn(op, ops, '%s %s' % (name, vm))

    def test_residual_never_reads_bytecode(self):
        # "Constant memory": the residual function keeps its code parameter,
        # but called with a garbage bytecode array it still gives the result.
        src = driver.read_example('primes')
        for vm in driver.VMS:
            b = driver.build(src, vm, 'weval+regs')
            garbage = [7] * len(b.bytecode.code)
            self.assertEqual(b.run([100], code=garbage).value, 25)
            self.assertEqual(len(b.fn.params), 4)

    def test_guest_loops_become_loops(self):
        b = driver.build(driver.read_example('sum'), 'reg', 'weval+regs')
        self.assertEqual(len(b.fn.back_edges()), 1)
        self.assertLessEqual(len(b.fn.blocks), 4)
        # Two nested guest loops: two back edges.
        b = driver.build(driver.read_example('collatz'), 'stack', 'weval+regs')
        self.assertEqual(len(b.fn.back_edges()), 2)

    def test_worked_example_statistics(self):
        b = driver.build(driver.read_example('sum'), 'reg', 'weval+regs')
        s = b.stats
        self.assertEqual(len(b.bytecode), 22)
        self.assertEqual(s.contexts, 21)          # 20 reachable positions + root
        self.assertEqual(s.loads_folded, 40)      # opcode and operand per position
        self.assertEqual(s.branches_folded, 40)
        self.assertEqual(s.reg_accesses, 15)
        self.assertEqual(b.fn.static_size(), 8)
        self.assertEqual(b.run([20000]).count, b.run([20000]).count)
        direct = driver.build(driver.read_example('sum'), 'reg', 'direct')
        self.assertEqual(b.run([20000]).count, direct.run([20000]).count)

    def test_context_is_only_a_hint(self):
        for name in ('sum', 'primes', 'poly'):
            src = driver.read_example(name)
            want = driver.build(src, 'reg', 'direct').run(ARGS[name])
            interp = driver.build(src, 'reg', 'interp').run(ARGS[name])
            for vm in driver.VMS:
                for ctx in driver.CONTEXTS:
                    r = driver.build(src, vm, 'weval', context=ctx).run(ARGS[name])
                    self.assertTrue(r.same_behaviour(want), '%s %s %s' % (name, vm, ctx))
            # Without a context nothing folds: the residual code is the interpreter.
            none = driver.build(src, 'reg', 'weval', context='none').run(ARGS[name])
            self.assertLess(abs(none.count - interp.count), interp.count * 0.01)

    def test_stack_and_register_machine_meet(self):
        # Once their state is virtualised, both machines give the same code cost.
        for name in EXAMPLES:
            src = driver.read_example(name)
            reg = driver.build(src, 'reg', 'weval+regs').run(ARGS[name]).count
            stack = driver.build(src, 'stack', 'weval+regs').run(ARGS[name]).count
            self.assertEqual(reg, stack, name)

    def test_specialisation_errors(self):
        # An unbounded context is reported instead of looping forever.
        src = '''func f(n) {
            var i = 0;
            update_context(i);
            while (i < n) { i = i + 1; update_context(i); }
            return i;
        }'''
        fn = lower.lower(minc.parse(src))
        with self.assertRaises(weval.SpecError):
            weval.specialize(fn, [weval.Rt()], budget=200)
        # Virtual registers need a constant index.
        src = 'func f(n) { write_reg(n, 1); return read_reg(n); }'
        fn = lower.lower(minc.parse(src))
        with self.assertRaises(weval.SpecError):
            weval.specialize(fn, [weval.Rt()])
        # Virtualised registers without contexts cannot be specialised.
        with self.assertRaises(driver.PipelineError):
            driver.build(driver.read_example('sum'), 'reg', 'weval+regs', context='none')

    def test_constant_arguments_fold(self):
        src = 'func f(a, b) { var s = 0; while (a > 0) { s = s + b; a = a - 1; } return s; }'
        fn = lower.lower(minc.parse(src))
        update = '''func f(a, b) { var s = 0; update_context(a);
            while (a > 0) { s = s + b; a = a - 1; update_context(a); } return s; }'''
        res, _ = weval.specialize(lower.lower(minc.parse(update)), [weval.Const(3), weval.Rt()])
        opt.optimize(res)
        verify(res)
        # The loop is unrolled three times: s = b + b + b, no branch left.
        self.assertEqual(ops_of(res).count('add'), 3)
        self.assertEqual(len(res.blocks), 1)
        from miniweval import irvm
        self.assertEqual(irvm.execute(res, [3, 5])[0], 15)
        self.assertEqual(irvm.execute(fn, [3, 5])[0], 15)


if __name__ == '__main__':
    unittest.main()
