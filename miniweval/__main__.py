"""Command line interface.

    python -m miniweval compare  examples/sum.mc 100             # four modes side by side
    python -m miniweval bytecode examples/sum.mc --vm reg        # guest bytecode
    python -m miniweval ir       examples/sum.mc --mode weval+regs   # residual code
    python -m miniweval ir       --interp --vm reg               # the interpreter itself
    python -m miniweval py       examples/sum.mc                 # compiled code as Python
    python -m miniweval run      examples/gcd.mc 300 360 --mode weval
    python -m miniweval dot      examples/sum.mc > sum.dot       # Graphviz CFG
    python -m miniweval bench    --json results.json             # all result tables
    python -m miniweval fuzz     -n 120 --seed 2026              # differential test
    python -m miniweval serve                                    # web demo on :8000
"""

import argparse
import sys
import time

from . import driver, bench, fuzz, opt
from .ir import format_function, to_dot
from .minc import MinCError


def _src(path):
    return driver.read_example(path)


def cmd_compare(a):
    src = _src(a.file)
    vms = driver.VMS if a.vm == 'both' else (a.vm,)
    rows = []
    for vm in vms:
        base = None
        for mode in driver.MODES:
            b = driver.build(src, vm, mode)
            t0 = time.perf_counter()
            r = b.run(a.args)
            dt = time.perf_counter() - t0
            if mode == 'interp':
                base = r.count
            rows.append([driver.VM_NAMES[vm], mode, r.value, ' '.join(map(str, r.output)) or '-',
                         bench.fmt_int(r.count), '%.2fx' % (base / float(r.count)),
                         '%.1f' % (dt * 1000)])
    print(bench.table(['VM', 'mode', 'result', 'output', 'executed', 'vs interp', 'ms'], rows))


def cmd_bytecode(a):
    b = driver.build(_src(a.file), a.vm, 'direct')
    print('; %s bytecode, %d instructions' % (driver.VM_NAMES[a.vm], len(b.bytecode)))
    print(b.bytecode.disassemble())


def _function(a):
    if getattr(a, 'interp', False):
        fn = driver.lower_interp(a.vm, a.mode == 'weval+regs')
        return fn if a.raw else opt.optimize(fn), None
    b = driver.build(_src(a.file), a.vm, a.mode, context=a.context, clean=not a.raw)
    return b.fn, b


def cmd_ir(a):
    if not a.interp and not a.file:
        sys.exit('ir: give a guest program or --interp')
    fn, b = _function(a)
    print(format_function(fn, comments=a.raw or a.interp))
    if b is not None and b.stats is not None:
        s = b.stats
        print('\n; %d contexts, %d specialised blocks, %d loads folded, %d branches folded, '
              '%d register accesses resolved; size raw %d -> %d; %.1f ms'
              % (s.contexts, s.blocks, s.loads_folded, s.branches_folded, s.reg_accesses,
                 s.raw_size, b.fn.static_size() if not a.raw else s.raw_size, s.time_ms))


def cmd_dot(a):
    fn, _ = _function(a)
    print(to_dot(fn, max_insts=a.max_insts))


def cmd_py(a):
    b = driver.build(_src(a.file), a.vm, a.mode)
    print(b.python_source())


def cmd_run(a):
    b = driver.build(_src(a.file), a.vm, a.mode, context=a.context)
    r = b.run(a.args)
    for v in r.output:
        print(v)
    print('result: %s   executed instructions: %s' % (r.value, bench.fmt_int(r.count)))


def cmd_bench(a):
    results = bench.run_all(quick=a.quick, fuzz_n=a.fuzz)
    print()
    print(bench.report(results))
    print('\n(total %.1f s)' % results['seconds'])
    if a.json:
        bench.save(results, a.json)
        print('saved %s' % a.json)


def cmd_fuzz(a):
    f = fuzz.run_fuzz(n=a.n, seed=a.seed, verbose=True)
    print('%d programs, %d inputs, %d comparisons, %d mismatches'
          % (f['programs'], f['inputs'], f['comparisons'], len(f['mismatches'])))
    for m in f['mismatches'][:3]:
        print('\nMISMATCH in %s, args %s\n%s' % (m['config'], m['args'], m['source']))
    sys.exit(1 if f['mismatches'] else 0)


def cmd_serve(a):
    from .web.server import serve
    serve(a.host, a.port, open_browser=not a.no_browser)


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m miniweval',
                                description='Deriving a compiler from an interpreter by partial '
                                            'evaluation (the weval transform).')
    sub = p.add_subparsers(dest='cmd')

    def common(sp, file=True, mode=True, vm_both=False):
        if file:
            sp.add_argument('file', nargs='?' if not file == 'required' else None,
                            help='guest program (path or example name)')
        sp.add_argument('--vm', choices=list(driver.VMS) + (['both'] if vm_both else []),
                        default='both' if vm_both else 'reg')
        if mode:
            sp.add_argument('--mode', choices=driver.MODES, default='weval+regs')
            sp.add_argument('--context', choices=driver.CONTEXTS, default='full')

    sp = sub.add_parser('compare', help='run all four configurations side by side')
    sp.add_argument('file')
    sp.add_argument('args', nargs='*', type=int)
    sp.add_argument('--vm', choices=list(driver.VMS) + ['both'], default='both')
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser('bytecode', help='disassemble the guest bytecode')
    sp.add_argument('file')
    sp.add_argument('--vm', choices=driver.VMS, default='reg')
    sp.set_defaults(func=cmd_bytecode)

    for name, fn, hlp in (('ir', cmd_ir, 'print IR (residual code by default)'),
                          ('dot', cmd_dot, 'print the CFG as Graphviz source')):
        sp = sub.add_parser(name, help=hlp)
        common(sp)
        sp.add_argument('--raw', action='store_true', help='skip the clean-up passes')
        sp.add_argument('--interp', action='store_true', help='show the interpreter itself')
        if name == 'dot':
            sp.add_argument('--max-insts', type=int, default=None)
        sp.set_defaults(func=fn)

    sp = sub.add_parser('py', help='print the compiled code as Python')
    sp.add_argument('file')
    sp.add_argument('--vm', choices=driver.VMS, default='reg')
    sp.add_argument('--mode', choices=driver.MODES, default='weval+regs')
    sp.set_defaults(func=cmd_py)

    sp = sub.add_parser('run', help='run one configuration')
    sp.add_argument('file')
    sp.add_argument('args', nargs='*', type=int)
    common(sp, file=False)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser('bench', help='produce all result tables')
    sp.add_argument('--json', help='also save the results as JSON')
    sp.add_argument('--quick', action='store_true', help='smaller inputs')
    sp.add_argument('--fuzz', type=int, default=None, help='number of random programs')
    sp.set_defaults(func=cmd_bench)

    sp = sub.add_parser('fuzz', help='differential test on random programs')
    sp.add_argument('-n', type=int, default=120)
    sp.add_argument('--seed', type=int, default=2026)
    sp.set_defaults(func=cmd_fuzz)

    sp = sub.add_parser('serve', help='start the interactive web demo')
    sp.add_argument('--host', default='127.0.0.1')
    sp.add_argument('--port', type=int, default=8000)
    sp.add_argument('--no-browser', action='store_true')
    sp.set_defaults(func=cmd_serve)

    a = p.parse_args(argv)
    if not getattr(a, 'func', None):
        p.print_help()
        return 1
    try:
        a.func(a)
    except (MinCError, driver.PipelineError) as e:
        sys.exit('error: %s' % e)
    return 0


if __name__ == '__main__':
    sys.exit(main())
