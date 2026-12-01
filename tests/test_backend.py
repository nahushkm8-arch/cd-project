"""Back end, guest compilers and the random-program differential test."""

import os
import unittest

from miniweval import driver, guest, minc, pybackend, fuzz
from miniweval.ir import to_dot, to_json


class BackEndTests(unittest.TestCase):
    def test_python_backend(self):
        b = driver.build(driver.read_example('sum'), 'reg', 'weval+regs')
        src = b.python_source()
        self.assertIn('while True:', src)
        self.assertNotIn('_vr', src)
        ns = {}
        exec(src, ns)
        out = []
        self.assertEqual(ns['compiled'](None, None, 10, 0, out), 55)
        self.assertEqual(out, [55])
        # Counting mode and step limit.
        f = pybackend.compile_function(b.fn, count=True, limit=100)
        with self.assertRaises(pybackend.StepLimit):
            f(None, None, 1000, 0, [], [0])
        # Graph export.
        self.assertIn('color=blue', to_dot(b.fn))
        j = to_json(b.fn)
        self.assertEqual(sum(1 for e in j['edges'] if e['back']), 1)

    def test_guest_compilers(self):
        src = driver.read_example('sum')
        reg = guest.compile_guest(minc.parse(src), 'reg')
        stack = guest.compile_guest(minc.parse(src), 'stack')
        self.assertEqual(len(reg), 22)
        self.assertIn('LE     0', reg.disassemble())
        self.assertIn('PUSH', stack.disassemble())
        # Opcode numbers in the MinC interpreters match the compilers.
        for vm, ops in (('reg', guest.REG_OPS), ('stack', guest.STACK_OPS)):
            consts = minc.parse(driver.interp_source(vm)).consts
            for n, name in enumerate(ops):
                self.assertEqual(consts[name], n, '%s %s' % (vm, name))
        with self.assertRaises(minc.MinCError):
            guest.compile_guest(minc.parse('func main(a, b, c) { return 0; }'), 'reg')
        with self.assertRaises(minc.MinCError):
            guest.compile_guest(minc.parse('func main(m) { return m[0]; }'), 'reg')

    def test_examples_run_and_agree_with_reference(self):
        for name, args in (('fib', [10]), ('primes', [30]), ('poly', [5])):
            src = driver.read_example(name)
            want = guest.evaluate(minc.parse(src), args)
            got = driver.build(src, 'stack', 'weval+regs').run(args)
            self.assertEqual((got.value, got.output), want, name)

    def test_random_programs(self):
        n = int(os.environ.get('MINIWEVAL_FUZZ', '120'))
        f = fuzz.run_fuzz(n=n, seed=2026)
        self.assertEqual(f['comparisons'], n * 2 * 6)
        self.assertEqual(f['mismatches'], [])


if __name__ == '__main__':
    unittest.main()
