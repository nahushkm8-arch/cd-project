"""Measurements: every table of the results section.

    Table A  dynamic instruction counts of the four configurations
    Table B  work done by the specialiser
    Table C  wall-clock time of the interpreter and the residual code
    Table D  context ablation
    Table E  differential test on random programs
"""

import json
import math
import time

from . import driver, fuzz

# (name, arguments, smaller arguments for --quick)
BENCHMARKS = [
    ('sum', [20000], [2000]),
    ('fib', [20000], [2000]),
    ('gcd', [300, 360], [60, 360]),
    ('primes', [3000], [600]),
    ('collatz', [1000], [150]),
    ('poly', [100], [30]),
]


def geomean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0


def fmt_int(n):
    return '{:,}'.format(n)


def table(headers, rows):
    cols = [[str(h)] + [str(r[i]) for r in rows] for i, h in enumerate(headers)]
    widths = [max(len(c) for c in col) for col in cols]
    out = []
    for n, line in enumerate([headers] + rows):
        cells = [str(c).ljust(widths[i]) if i == 0 else str(c).rjust(widths[i])
                 for i, c in enumerate(line)]
        out.append('  '.join(cells))
        if n == 0:
            out.append('  '.join('-' * w for w in widths))
    return '\n'.join(out)


def best_time(f, args, repeat=3):
    best = None
    for _ in range(repeat):
        out = []
        t0 = time.perf_counter()
        f(*(args + [out]))
        dt = time.perf_counter() - t0
        best = dt if best is None or dt < best else best
    return best


def measure_counts(quick=False, log=print):
    rows = []
    for name, args, qargs in BENCHMARKS:
        a = qargs if quick else args
        src = driver.read_example(name)
        for vm in driver.VMS:
            runs, stats = {}, {}
            for mode in driver.MODES:
                b = driver.build(src, vm, mode)
                runs[mode] = b.run(a)
                if b.stats is not None:
                    stats[mode] = b.stats.as_dict()
                    stats[mode]['clean_size'] = b.fn.static_size()
            ref = runs['direct']
            for mode, r in runs.items():
                if not r.same_behaviour(ref):
                    raise AssertionError('%s on %s: %s disagrees with direct' % (name, vm, mode))
            nbc = len(driver.build(src, vm, 'direct').bytecode)
            row = {'program': name, 'vm': vm, 'args': a, 'bytecode': nbc,
                   'result': ref.value, 'output': ref.output,
                   'counts': dict((m, runs[m].count) for m in driver.MODES),
                   'spec': stats}
            c = row['counts']
            row['speedup_weval'] = c['interp'] / float(c['weval'])
            row['speedup_regs'] = c['interp'] / float(c['weval+regs'])
            row['vs_direct'] = c['weval+regs'] / float(c['direct'])
            rows.append(row)
            log('  %-8s %-7s interp %12s  weval %10s  weval+regs %9s  direct %9s'
                % (name, driver.VM_NAMES[vm], fmt_int(c['interp']), fmt_int(c['weval']),
                   fmt_int(c['weval+regs']), fmt_int(c['direct'])))
    return rows


def measure_time(quick=False, log=print):
    rows = []
    for name, args, qargs in BENCHMARKS:
        a = qargs if quick else args
        src = driver.read_example(name)
        for vm in driver.VMS:
            res = {}
            for mode in ('interp', 'weval+regs', 'direct'):
                b = driver.build(src, vm, mode)
                f = b.compiled(count=False)
                res[mode] = best_time(f, b.call_args(a))
            rows.append({'program': name, 'vm': vm, 'seconds': res,
                         'speedup': res['interp'] / res['weval+regs']})
            log('  %-8s %-7s interp %8.4fs  weval+regs %8.4fs  (%.1fx)'
                % (name, driver.VM_NAMES[vm], res['interp'], res['weval+regs'],
                   res['interp'] / res['weval+regs']))
    return rows


def measure_ablation(quick=False, log=print, vm='reg'):
    rows = []
    for name, args, qargs in BENCHMARKS:
        a = qargs if quick else args
        src = driver.read_example(name)
        ref = driver.build(src, vm, 'direct').run(a)
        row = {'program': name, 'counts': {}, 'correct': {}}
        row['counts']['interp'] = driver.build(src, vm, 'interp').run(a).count
        for ctx in driver.CONTEXTS:
            r = driver.build(src, vm, 'weval', context=ctx).run(a)
            row['counts'][ctx] = r.count
            row['correct'][ctx] = r.same_behaviour(ref)
        rows.append(row)
        c = row['counts']
        log('  %-8s interp %10s  full %10s  one-backedge %10s  none %10s  coarse %10s  correct: %s'
            % (name, fmt_int(c['interp']), fmt_int(c['full']), fmt_int(c['one-backedge']),
               fmt_int(c['none']), fmt_int(c['coarse']), all(row['correct'].values())))
    return rows


def run_all(quick=False, fuzz_n=None, log=print):
    t0 = time.perf_counter()
    results = {'quick': quick}
    log('Dynamic instruction counts')
    results['counts'] = measure_counts(quick, log)
    log('\nWall-clock time (Python back end, best of 3)')
    results['time'] = measure_time(quick, log)
    log('\nContext ablation (RegVM, registers in memory)')
    results['ablation'] = measure_ablation(quick, log)
    n = fuzz_n if fuzz_n is not None else (30 if quick else 120)
    log('\nRandom programs (%d)' % n)
    f = fuzz.run_fuzz(n=n)
    f['mismatch_count'] = len(f['mismatches'])
    results['fuzz'] = f
    log('  %d comparisons, %d mismatches' % (f['comparisons'], len(f['mismatches'])))
    results['summary'] = summarize(results)
    results['seconds'] = time.perf_counter() - t0
    return results


def summarize(results):
    s = {}
    for vm in driver.VMS:
        rows = [r for r in results['counts'] if r['vm'] == vm]
        s[vm] = {
            'geomean_weval': geomean([r['speedup_weval'] for r in rows]),
            'geomean_regs': geomean([r['speedup_regs'] for r in rows]),
            'min_regs': min(r['speedup_regs'] for r in rows),
            'max_regs': max(r['speedup_regs'] for r in rows),
            'geomean_vs_direct': geomean([r['vs_direct'] for r in rows]),
            'equal_to_direct': sum(1 for r in rows if r['counts']['weval+regs'] == r['counts']['direct']),
            'fraction_removed_weval': 1 - 1 / geomean([r['speedup_weval'] for r in rows]),
        }
        t = [r for r in results['time'] if r['vm'] == vm]
        s[vm]['time_geomean'] = geomean([r['speedup'] for r in t])
        s[vm]['time_min'] = min(r['speedup'] for r in t)
        s[vm]['time_max'] = max(r['speedup'] for r in t)
    return s


def report(results):
    """Text tables, formatted like the tables of the report."""
    out = []
    rows = []
    for r in results['counts']:
        c = r['counts']
        rows.append([r['program'], driver.VM_NAMES[r['vm']], r['bytecode'],
                     fmt_int(c['interp']), fmt_int(c['weval']), fmt_int(c['weval+regs']),
                     fmt_int(c['direct']), '%.2fx' % r['speedup_weval'], '%.2fx' % r['speedup_regs']])
    out.append('Table A: Dynamic instruction counts (bc = bytecode instructions; speed-ups relative to interp)')
    out.append(table(['Program', 'VM', 'bc', 'interp', 'weval', 'weval+regs', 'direct',
                      'weval', 'weval+regs'], rows))
    s = results['summary']
    for vm in driver.VMS:
        v = s[vm]
        out.append('%s: geomean %.2fx (weval), %.2fx (weval+regs, range %.2fx to %.2fx); '
                   'weval+regs vs direct: +%.1f%% geomean, equal for %d of %d programs'
                   % (driver.VM_NAMES[vm], v['geomean_weval'], v['geomean_regs'], v['min_regs'],
                      v['max_regs'], (v['geomean_vs_direct'] - 1) * 100, v['equal_to_direct'],
                      len(BENCHMARKS)))
    out.append('')
    rows = []
    for r in results['counts']:
        if r['vm'] != 'reg':
            continue
        st = r['spec']['weval+regs']
        rows.append([r['program'], st['contexts'], st['blocks'], st['loads_folded'],
                     st['branches_folded'], st['reg_accesses'],
                     '%d / %d' % (st['raw_size'], st['clean_size']), '%.1f' % st['time_ms']])
    out.append('Table B: Work done by the specialiser (weval+regs, RegVM)')
    out.append(table(['Program', 'Contexts', 'Spec. blocks', 'Loads folded', 'Branches folded',
                      'Reg. accesses', 'Residual raw / clean', 'Time (ms)'], rows))
    out.append('')
    rows = []
    for r in results['time']:
        t = r['seconds']
        rows.append([r['program'], driver.VM_NAMES[r['vm']], '%.4f' % t['interp'],
                     '%.4f' % t['weval+regs'], '%.4f' % t['direct'], '%.1fx' % r['speedup']])
    out.append('Table C: Wall-clock time in seconds (Python back end, best of 3)')
    out.append(table(['Program', 'VM', 'interp', 'weval+regs', 'direct', 'speed-up'], rows))
    for vm in driver.VMS:
        v = s[vm]
        out.append('%s: geomean %.1fx (range %.1fx to %.1fx)'
                   % (driver.VM_NAMES[vm], v['time_geomean'], v['time_min'], v['time_max']))
    out.append('')
    rows = []
    for r in results['ablation']:
        c = r['counts']
        rows.append([r['program'], fmt_int(c['interp']), fmt_int(c['full']),
                     fmt_int(c['one-backedge']), fmt_int(c['none']), fmt_int(c['coarse']),
                     'yes' if all(r['correct'].values()) else 'NO'])
    out.append('Table D: Context ablation on RegVM (registers in memory; executed instructions)')
    out.append(table(['Program', 'interp', 'full context', 'one back edge for JZ', 'no context',
                      'pc / 8', 'all correct'], rows))
    out.append('')
    f = results['fuzz']
    t = f['totals']
    out.append('Table E: Differential test on random programs (seed %d)' % f['seed'])
    out.append(table(['Measure', 'Result'], [
        ['Random programs / inputs', '%d / %d' % (f['programs'], f['inputs'])],
        ['Comparisons against the direct compiler', fmt_int(f['comparisons'])],
        ['Mismatches in return value or printed output', len(f['mismatches'])],
        ['Total executed, RegVM: interp / weval / weval+regs / direct',
         ' / '.join(fmt_int(x) for x in [t['reg interp'], t['reg weval'], t['reg weval+regs'],
                                           f['total_direct']])],
        ['Total executed, StackVM: interp / weval / weval+regs / direct',
         ' / '.join(fmt_int(x) for x in [t['stack interp'], t['stack weval'],
                                           t['stack weval+regs'], f['total_direct']])],
    ]))
    return '\n'.join(out)


def save(results, path):
    with open(path, 'w') as fh:
        json.dump(results, fh, indent=1)
