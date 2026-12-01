"""Front end: lexer, parser and lowering of MinC."""

import unittest

from miniweval import minc, lower, irvm
from miniweval.ir import verify


def run(src, *args):
    fn = lower.lower(minc.parse(src))
    verify(fn, block_local=True)
    value, out, _ = irvm.execute(fn, list(args))
    return value, out


class FrontEndTests(unittest.TestCase):
    def test_tokens(self):
        toks = minc.tokenize('var x = 10; // comment\n/* block\n comment */ x <= y && !z')
        kinds = [(t.kind, t.value) for t in toks]
        self.assertEqual(kinds[:5], [('kw', 'var'), ('id', 'x'), ('op', '='), ('num', 10), ('op', ';')])
        self.assertIn(('op', '<='), kinds)
        self.assertIn(('op', '&&'), kinds)
        self.assertEqual(toks[-1].kind, 'eof')
        self.assertEqual(toks[-2].line, 3)

    def test_precedence(self):
        src = 'func main() { return %s; }'
        cases = {'1 + 2 * 3': 7, '(1 + 2) * 3': 9, '10 - 4 - 3': 3, '2 * 3 % 4': 2,
                 '1 < 2 == 1': 1, '1 + 1 == 2 && 3 > 2': 1, '0 || 0 && 1': 0,
                 '-2 * -3': 6, '!0 + 1': 2, '7 / 2': 3, '-7 / 2': -4, '-7 % 3': 2}
        for expr, want in cases.items():
            self.assertEqual(run(src % expr)[0], want, expr)

    def test_switch(self):
        src = '''
        const A = 1;  const B = A + 1;
        func main(x) {
            var r = 0;
            switch (x) {
                case A: { r = 10; }
                case B: { r = 20; break; }
                default: { r = 99; }
            }
            return r;
        }'''
        self.assertEqual([run(src, x)[0] for x in (1, 2, 7)], [10, 20, 99])

    def test_break_continue(self):
        src = '''
        func main(n) {
            var i = 0;  var s = 0;
            while (1) {
                i = i + 1;
                if (i > n) { break; }
                if (i % 2 == 0) { continue; }
                s = s + i;
            }
            print(s);
            return i;
        }'''
        self.assertEqual(run(src, 9), (10, [25]))

    def test_memory(self):
        src = '''
        func main(m, n) {
            var i = 0;
            while (i < n) { m[i] = i * i; i = i + 1; }
            return m[n - 1] + m[2];
        }'''
        mem = [0] * 8
        self.assertEqual(run(src, mem, 6)[0], 25 + 4)
        self.assertEqual(mem[:6], [0, 1, 4, 9, 16, 25])

    def test_syntax_errors(self):
        bad = {
            'func main( { }': 'expected a name',
            'func main() { var x = ; }': 'expected an expression',
            'func main() { return 1 }': "expected ';'",
            'func main() { x = 1; }': 'undeclared variable',
            'func main() { var x; var x; }': 'declared twice',
            'func main() { break; }': 'outside',
            'func main() { foo(1); }': 'unknown function',
            'func main() { return 1 $ 2; }': 'unexpected character',
            'const K = 1; func main() { K = 2; }': 'cannot assign to constant',
        }
        for src, msg in bad.items():
            with self.assertRaises(minc.MinCError) as cm:
                lower.lower(minc.parse(src))
            self.assertIn(msg, str(cm.exception), src)


if __name__ == '__main__':
    unittest.main()
