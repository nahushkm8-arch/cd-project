"""The pipeline: four ways to run a guest program.

    interp      the interpreter (written in MinC) executes the bytecode
    weval       the interpreter specialised on the bytecode, registers in memory
    weval+regs  the same with virtualised registers
    direct      the guest source compiled straight to IR by the MinC front end
                (stands for a hand-written compiler; the reference)

All four go through the same clean-up passes and the same back end.

Context variants of the interpreter (for the ablation of Section 6.5):
    full          the three update_context calls of the interpreter
    one-backedge  the conditional jump shares the common back edge
    none          no update_context call at all
    coarse        update_context(pc / 8): a deliberately coarse context
"""

import os

from . import minc, lower, opt, weval, guest, pybackend
from .ir import verify, format_function, to_json

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
INTERP_DIR = os.path.join(PKG_DIR, 'interps')
EXAMPLES_DIR = os.path.join(os.path.dirname(PKG_DIR), 'examples')

VMS = ('reg', 'stack')
VM_FILES = {'reg': 'regvm.mc', 'stack': 'stackvm.mc'}
VM_NAMES = {'reg': 'RegVM', 'stack': 'StackVM'}
MODES = ('interp', 'weval', 'weval+regs', 'direct')
CONTEXTS = ('full', 'one-backedge', 'none', 'coarse')


class PipelineError(Exception):
    pass


def interp_source(vm, context='full'):
    with open(os.path.join(INTERP_DIR, VM_FILES[vm])) as f:
        src = f.read()
    if context == 'one-backedge':
        pattern = 'pc = arg; update_context(pc); continue;'
        if src.count(pattern) != 1:
            raise PipelineError('cannot build the one-backedge variant of %s' % vm)
        src = src.replace(pattern, 'pc = arg;')
    elif context == 'coarse':
        src = src.replace('update_context(pc)', 'update_context(pc / 8)')
    elif context not in ('full', 'none'):
        raise PipelineError('unknown context variant %r' % context)
    return src


def lower_interp(vm, virtual_regs, context='full'):
    """The interpreter as block-local SSA (the input of the specialiser)."""
    prog = minc.parse(interp_source(vm, context))
    fn = lower.lower(prog, 'interp', virtual_regs=virtual_regs, contexts=(context != 'none'))
    verify(fn, block_local=True)
    return fn


def read_example(name):
    path = name if os.path.exists(name) else os.path.join(EXAMPLES_DIR, name)
    if not os.path.exists(path) and not path.endswith('.mc'):
        path += '.mc'
    with open(path) as f:
        return f.read()


class Run(object):
    def __init__(self, value, output, count):
        self.value = value
        self.output = output
        self.count = count

    def same_behaviour(self, other):
        return self.value == other.value and self.output == other.output

    def __repr__(self):
        return 'Run(value=%r, output=%r, count=%r)' % (self.value, self.output, self.count)


_interp_cache = {}


def _optimised_interp(vm, context):
    """Plain interpreter (registers in memory), cleaned and compiled; cached."""
    key = (vm, context)
    if key not in _interp_cache:
        fn = opt.optimize(lower_interp(vm, False, context))
        verify(fn)
        _interp_cache[key] = fn
    return _interp_cache[key]


class Build(object):
    """A guest program prepared for one configuration."""

    def __init__(self, source, vm='reg', mode='weval+regs', context='full', clean=True,
                 keep_raw=False):
        if vm not in VMS:
            raise PipelineError('unknown vm %r (use reg or stack)' % vm)
        if mode not in MODES:
            raise PipelineError('unknown mode %r (use %s)' % (mode, ', '.join(MODES)))
        self.source = source
        self.vm = vm
        self.mode = mode
        self.context = context
        self.prog = minc.parse(source)
        self.bytecode = guest.compile_guest(self.prog, vm)   # also validates the guest
        self.nparams = self.bytecode.nparams
        self.stats = None
        self.raw = None
        self.interp = None
        self._compiled = {}
        if mode == 'direct':
            fn = lower.lower(self.prog, None)
            verify(fn, block_local=True)
            self.fn = opt.optimize(fn) if clean else fn
        elif mode == 'interp':
            self.fn = _optimised_interp(vm, context)
        else:
            self.interp = lower_interp(vm, mode == 'weval+regs', context)
            args = [weval.ConstMem(self.bytecode.code), weval.RtMem(), weval.Rt(), weval.Rt()]
            try:
                res, self.stats = weval.specialize(self.interp, args)
            except weval.SpecError as e:
                raise PipelineError(str(e))
            verify(res)
            if keep_raw:
                self.raw = {'text': format_function(res, comments=True), 'cfg': to_json(res, 12)}
            self.fn = opt.optimize(res) if clean else res
        verify(self.fn)

    def call_args(self, args):
        args = list(args) + [0] * (guest.MAX_PARAMS - len(args))
        if self.mode == 'direct':
            return args[:self.nparams]
        return [list(self.bytecode.code), [0] * guest.REGS_SIZE, args[0], args[1]]

    def compiled(self, count=True, limit=None):
        key = (count, limit)
        if key not in self._compiled:
            self._compiled[key] = pybackend.compile_function(self.fn, count=count, limit=limit)
        return self._compiled[key]

    def run(self, args, count=True, limit=None, code=None):
        """Execute with the Python back end.  Returns a Run."""
        f = self.compiled(count, limit)
        cargs = self.call_args(args)
        if code is not None and self.mode != 'direct':
            cargs[0] = list(code)
        out = []
        if count:
            n = [0]
            value = f(*(cargs + [out, n]))
            return Run(value, out, n[0])
        value = f(*(cargs + [out]))
        return Run(value, out, None)

    def run_reference(self, args, step_limit=50000000):
        """Execute with the reference IR executor (slow; for tests)."""
        from .irvm import execute
        value, out, n = execute(self.fn, self.call_args(args), step_limit)
        return Run(value, out, n)

    def python_source(self, name='compiled'):
        return pybackend.to_python(self.fn, name, dispatch='auto')


def build(source, vm='reg', mode='weval+regs', context='full', clean=True, keep_raw=False):
    return Build(source, vm, mode, context, clean, keep_raw)


def compare(source, args, vms=VMS, modes=MODES):
    """Run every configuration; returns rows (vm, mode, Run)."""
    rows = []
    for vm in vms:
        for mode in modes:
            rows.append((vm, mode, build(source, vm, mode).run(args)))
    return rows
