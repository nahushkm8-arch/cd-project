"""Middle end: SSA form and the clean-up passes."""

import os
import unittest

from miniweval import minc, lower, opt, irvm, driver
from miniweval.ir import verify, IRError

EXAMPLES = sorted(f for f in os.listdir(driver.EXAMPLES_DIR) if f.endswith('.mc'))
SMALL_ARGS = {'sum': [50], 'fib': [30], 'gcd': [20, 36], 'primes': [100],
              'collatz': [20], 'poly': [6]}


class MiddleEndTests(unittest.TestCase):
    def test_block_local_ssa(self):
        # The front end produces valid block-local SSA, for the interpreters
        # (both register modes) and for every example.
        for vm in driver.VMS:
            for regs in (False, True):
                fn = driver.lower_interp(vm, regs)
                self.assertTrue(verify(fn, block_local=True))
        for name in EXAMPLES:
            fn = lower.lower(minc.parse(driver.read_example(name)))
            self.assertTrue(verify(fn, block_local=True))
        # After clean-up values are used across blocks: still valid SSA, no
        # longer block-local.
        fn = opt.optimize(driver.lower_interp('reg', False))
        self.assertTrue(verify(fn))
        with self.assertRaises(IRError):
            verify(fn, block_local=True)

    def test_optimiser_preserves_results(self):
        for name in EXAMPLES:
            src = driver.read_example(name)
            args = SMALL_ARGS[name[:-3]]
            raw = lower.lower(minc.parse(src))
            before = irvm.execute(raw, args)
            fn = opt.optimize(lower.lower(minc.parse(src)))
            verify(fn)
            after = irvm.execute(fn, args)
            self.assertEqual(before[:2], after[:2], name)
            self.assertLessEqual(after[2], before[2], name)
            self.assertLessEqual(fn.static_size(), raw.static_size(), name)
            nparams = lambda f: sum(len(b.params) for b in f.blocks)
            self.assertLess(nparams(fn), nparams(raw), name)

    def test_executor_traps(self):
        fn = opt.optimize(lower.lower(minc.parse('func f(a, b) { return a / b; }')))
        self.assertEqual(irvm.execute(fn, [7, 2])[0], 3)
        with self.assertRaises(irvm.ExecError):
            irvm.execute(fn, [7, 0])
        # Division by a constant zero is not folded away at compile time.
        fn = opt.optimize(lower.lower(minc.parse('func f() { var x = 1 / 0; return 5; }')))
        with self.assertRaises(irvm.ExecError):
            irvm.execute(fn, [])
        fn = lower.lower(minc.parse('func f(m) { return m[3]; }'))
        with self.assertRaises(irvm.ExecError):
            irvm.execute(fn, [[1, 2]])
        fn = lower.lower(minc.parse('func f() { while (1) { } return 0; }'))
        with self.assertRaises(irvm.StepLimit):
            irvm.execute(fn, [], step_limit=1000)


if __name__ == '__main__':
    unittest.main()
