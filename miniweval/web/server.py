"""Interactive web demo (standard library only).

    python -m miniweval serve            # http://127.0.0.1:8000

Endpoints
    GET  /                 the single-page app (static/index.html)
    GET  /api/examples     example guest programs
    POST /api/compile      {source, vm, args} -> every stage of the pipeline
    POST /api/ablation     {source, vm, args} -> context ablation counts
    GET  /api/bench        benchmark results (results.json if present, else a quick run)
"""

import json
import os
import threading
import traceback
import webbrowser

try:
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
except ImportError:      # pragma: no cover
    from http.server import HTTPServer as ThreadingHTTPServer, BaseHTTPRequestHandler

from .. import driver, bench, pybackend
from ..ir import format_function, to_json
from ..minc import MinCError
from ..irvm import ExecError

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
STEP_LIMIT = 30000000
MAX_SOURCE = 20000

EXAMPLE_ARGS = {'sum': [100], 'fib': [50], 'gcd': [30, 36], 'primes': [200],
                'collatz': [50], 'poly': [20]}
EXAMPLE_ORDER = ['sum', 'fib', 'gcd', 'primes', 'collatz', 'poly']

_bench_lock = threading.Lock()
_bench_cache = {}


class UserError(Exception):
    def __init__(self, msg, line=None):
        Exception.__init__(self, msg)
        self.line = line


def _args(req):
    args = req.get('args', [])
    if isinstance(args, str):
        args = [a for a in args.replace(',', ' ').split() if a]
    try:
        args = [int(a) for a in args]
    except (TypeError, ValueError):
        raise UserError('inputs must be integers')
    if len(args) > 2:
        raise UserError('guest programs take at most two inputs')
    return args


def _source(req):
    src = req.get('source', '')
    if not isinstance(src, str) or not src.strip():
        raise UserError('the program is empty')
    if len(src) > MAX_SOURCE:
        raise UserError('the program is too long')
    return src


def _run(b, args):
    try:
        return b.run(args, limit=STEP_LIMIT)
    except pybackend.StepLimit:
        raise UserError('the program executed more than %s instructions (step limit)'
                        % bench.fmt_int(STEP_LIMIT))
    except ZeroDivisionError:
        raise UserError('division by zero at run time')
    except IndexError:
        raise UserError('memory access out of bounds at run time')


def _cfg(fn, max_insts=None):
    return {'text': format_function(fn, comments=True), 'cfg': to_json(fn, max_insts)}


def api_examples(_req):
    out = []
    for name in EXAMPLE_ORDER:
        src = driver.read_example(name)
        first = src.splitlines()[0].lstrip('/ ').strip() if src else ''
        out.append({'name': name, 'source': src, 'args': EXAMPLE_ARGS[name], 'title': first})
    return out


def api_compile(req):
    src = _source(req)
    vm = req.get('vm', 'reg')
    if vm not in driver.VMS:
        raise UserError('unknown machine')
    args = _args(req)
    builds, modes = {}, {}
    for mode in driver.MODES:
        b = driver.build(src, vm, mode, keep_raw=(mode == 'weval+regs'))
        builds[mode] = b
        r = _run(b, args)
        entry = {'value': r.value, 'output': r.output[:100], 'count': r.count,
                 'size': b.fn.static_size(), 'blocks': len(b.fn.blocks)}
        if b.stats is not None:
            entry['stats'] = b.stats.as_dict()
        modes[mode] = entry
    ref = modes['direct']
    for m in modes.values():
        m['agrees'] = (m['value'], m['output']) == (ref['value'], ref['output'])
    wr = builds['weval+regs']
    return {
        'vm': vm, 'args': args,
        'bytecode': {'text': wr.bytecode.disassemble(), 'length': len(wr.bytecode)},
        'modes': modes,
        'interp': _cfg(builds['interp'].fn, 4),
        'weval': _cfg(builds['weval'].fn),
        'residual': {'raw': wr.raw, 'clean': _cfg(wr.fn), 'python': wr.python_source()},
        'direct': _cfg(builds['direct'].fn),
    }


def api_ablation(req):
    src = _source(req)
    vm = req.get('vm', 'reg')
    args = _args(req)
    ref = _run(driver.build(src, vm, 'direct'), args)
    rows = [{'variant': 'interp', 'count': _run(driver.build(src, vm, 'interp'), args).count,
             'correct': True}]
    for ctx in driver.CONTEXTS:
        r = _run(driver.build(src, vm, 'weval', context=ctx), args)
        rows.append({'variant': ctx, 'count': r.count, 'correct': r.same_behaviour(ref)})
    return {'rows': rows}


def _find_results():
    root = os.path.dirname(os.path.dirname(os.path.dirname(STATIC)))
    for p in (os.path.join(os.getcwd(), 'results.json'), os.path.join(root, 'results.json'),
              os.path.join(root, 'docs', 'results.json')):
        if os.path.exists(p):
            return p
    return None


def api_bench(req):
    refresh = req.get('refresh') in ('1', 'true', True)
    with _bench_lock:
        if refresh or 'results' not in _bench_cache:
            path = None if refresh else _find_results()
            if path:
                with open(path) as f:
                    res = json.load(f)
                res['source'] = os.path.basename(path)
            else:
                res = bench.run_all(quick=True, fuzz_n=20, log=lambda *a: None)
                res['source'] = 'quick run'
            res['report'] = bench.report(res)
            _bench_cache['results'] = res
        return _bench_cache['results']


ROUTES = {
    ('GET', '/api/examples'): api_examples,
    ('POST', '/api/compile'): api_compile,
    ('POST', '/api/ablation'): api_ablation,
    ('GET', '/api/bench'): api_bench,
}

CONTENT_TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript',
                 '.css': 'text/css', '.svg': 'image/svg+xml', '.json': 'application/json'}


class Handler(BaseHTTPRequestHandler):
    server_version = 'miniweval'

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def _api(self, method):
        path, _, query = self.path.partition('?')
        fn = ROUTES.get((method, path))
        if fn is None:
            return False
        req = {}
        if query:
            for part in query.split('&'):
                k, _, v = part.partition('=')
                req[k] = v
        if method == 'POST':
            n = int(self.headers.get('Content-Length') or 0)
            if n > 1000000:
                self._send(413, json.dumps({'error': 'request too large'}))
                return True
            try:
                req.update(json.loads(self.rfile.read(n) or b'{}'))
            except ValueError:
                self._send(400, json.dumps({'error': 'bad JSON'}))
                return True
        try:
            res = fn(req)
            self._send(200, json.dumps(res))
        except MinCError as e:
            self._send(200, json.dumps({'error': e.msg, 'line': e.line}))
        except (UserError, driver.PipelineError, ExecError) as e:
            self._send(200, json.dumps({'error': str(e), 'line': getattr(e, 'line', None)}))
        except Exception as e:      # report, do not crash the server
            traceback.print_exc()
            self._send(500, json.dumps({'error': 'internal error: %s' % e}))
        return True

    def do_GET(self):
        if self._api('GET'):
            return
        path = self.path.split('?')[0]
        if path in ('/', ''):
            path = '/index.html'
        full = os.path.normpath(os.path.join(STATIC, path.lstrip('/')))
        if not full.startswith(STATIC) or not os.path.isfile(full):
            self._send(404, 'not found', 'text/plain')
            return
        with open(full, 'rb') as f:
            data = f.read()
        self._send(200, data, CONTENT_TYPES.get(os.path.splitext(full)[1], 'application/octet-stream'))

    def do_POST(self):
        if not self._api('POST'):
            self._send(404, json.dumps({'error': 'not found'}))


def serve(host='127.0.0.1', port=8000, open_browser=True):
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = 'http://%s:%d/' % ('localhost' if host in ('127.0.0.1', '0.0.0.0') else host, port)
    print('miniweval demo running at %s  (Ctrl+C to stop)' % url)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\nstopped')
    finally:
        httpd.server_close()
