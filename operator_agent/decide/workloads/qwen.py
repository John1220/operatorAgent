"""Plan Qwen3 MLP dispatch from discovery samples, then gate a fresh crossover."""
import hashlib
import json
import math
from statistics import median

PHASES = ('prefill', 'decode')
LENGTHS = ('128', '1024', '4096')
TARGETS = {'gate+up': 'projection', 'SiLU*up': 'fusion'}
LIMITS = dict(min_pct=0.5, min_wins=8, max_peak_delta_mib=16, max_idle_regression_pct=1)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def metrics(rows, arm, phase):
    gains = [100*(1-r[arm][phase]/r['base'][phase]) for r in rows]
    return dict(pct=median(gains), wins=sum(v > 0 for v in gains),
                ab=median(gains[::2]), ba=median(gains[1::2]))


def validate(rows, orders):
    if len(rows) != len(orders):
        raise ValueError('Incomplete sweep')
    for row, order in zip(rows, orders):
        if tuple(row) != tuple(order):
            raise ValueError('Order mismatch')
        for sample in row.values():
            for key in (*PHASES, 'peak_mib'):
                value = sample[key]
                if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                    raise ValueError('Invalid measurement')


def correct(row, arm):
    for backend in ('sdpa', 'math'):
        check = row[backend][arm]
        if (check['different_tokens'] != 0 or not math.isfinite(check['max_abs'])
                or check['max_abs'] < 0 or check['different_logits'] < 0
                or backend == 'math' and (check['different_logits'] or check['max_abs'])):
            return False
    return True


def validate_counters(counters):
    metrics = ('dram__bytes_read.sum', 'dram__bytes_write.sum', 'lts__t_bytes.sum')
    for arm, expected in [('base', ('silu_kernel(', 'MulFunctor<')), ('fusion', ('_swiglu_kernel',))]:
        rows = counters[arm]['kernels']
        if len(rows) != len(expected):
            raise ValueError('Wrong number of NCU kernels')
        for row, marker in zip(rows, expected):
            name = row['Kernel Name']
            matches = name == marker if arm == 'fusion' else marker in name
            if not matches:
                raise ValueError('Unexpected NCU kernel')
        for metric in metrics:
            values = [int(row[metric]) for row in rows]
            if min(values) < 0 or sum(values) != counters[arm]['totals'][metric]:
                raise ValueError('Invalid NCU totals')


def validate_discovery(evidence):
    """Check both archived and live P2 evidence before issuing a plan."""
    try:
        _validate_discovery(evidence)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError('Malformed discovery evidence') from exc


def _validate_discovery(evidence):
    model, final = evidence['model'], evidence['final']
    selected, captures = evidence['selected'], evidence['captures']
    # The original v0.13 receipts predate per-case digests. Only accept that
    # exact frozen archive without them. Never infer missing hashes for new runs.
    legacy = fingerprint(evidence) == 'd00e45ff8202e34084b94264aa2f7d5bda94ba2f627a3c44b164da2d0d762208'
    dev = {f'{n}-{phase}.pt' for n in LENGTHS for phase in PHASES}
    full = dev | {f'1792-{phase}.pt' for phase in PHASES}
    if set(captures) != full or len(evidence['trials']) != 2:
        raise ValueError('Incomplete capture set or development trace')
    digests = set()
    for name, spec in captures.items():
        length, phase = name.split('-')
        shape = [1, int(length) if phase == 'prefill.pt' else 1, 6144]
        digest = spec['digest']
        if (spec['layer'] != (0 if name in dev else 19) or spec['shape'] != shape
                or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or digest in digests):
            raise ValueError('Invalid or duplicate capture')
        digests.add(digest)

    def verify(report, expected, sha):
        if (set(report['cases']) != expected or report['gpu'] != model['gpu']
                or report['source_hash'] != sha or not model['gpu']):
            raise ValueError('Replay identity mismatch')
        for name, case in report['cases'].items():
            spec = captures[name]
            counts = [case[k] for k in ('bad_elements', 'mismatches', 'elements')]
            if ((not legacy and case['capture_sha256'] != spec['digest'])
                    or any(type(v) is not int for v in counts)
                    or not 0 <= counts[0] <= counts[1] <= counts[2] == math.prod(spec['shape'])
                    or not math.isfinite(case['max_abs']) or case['max_abs'] < 0):
                raise ValueError('Invalid capture result')
        passed = all(c['bad_elements'] == 0 for c in report['cases'].values())
        if report['ok'] is not passed or (sha == selected and not passed):
            raise ValueError('Invalid selected verification')

    sources = set()
    for trial in evidence['trials']:
        sha = hashlib.sha256(trial['code'].encode()).hexdigest()
        verify(trial['verification'], dev, sha)
        sources.add(sha)
    if len(sources) != 2 or selected not in sources or model['source_hash'] != selected:
        raise ValueError('Invalid DSH source selection')
    verify(final, full, selected)
    validate_counters(evidence['counters'])


def plan(ranking, evidence):
    validate_discovery(evidence)
    model = evidence['model']
    arms = ('base', 'projection', 'fusion', 'both', 'selective')
    orders = [(arms[i:]+arms[:i])[::step] for i in range(5) for step in (1, -1)]
    priorities = {}
    for phase in PHASES:
        groups = ranking[phase]['agent']['ranked']
        priorities[phase] = [TARGETS[g['group']] for g in sorted(groups, key=lambda x: -x['us'])
                             if g['group'] in TARGETS and g['us'] > 0]
    routes = {}
    for n in LENGTHS:
        row = model['lengths'][n]
        validate(row['pairs'], orders)
        routes[n] = {}
        for phase in PHASES:
            for arm in priorities[phase]:
                if phase == 'prefill' and arm == 'projection':
                    continue  # the measured P1 implementation is decode-only
                score = metrics(row['pairs'], arm, phase)
                if correct(row, arm) and score['pct'] >= LIMITS['min_pct'] and score['wins'] >= 7:
                    routes[n][phase] = arm
                    break
    return dict(routes=routes, priorities=priorities, gpu=model['gpu'], rms_sha=model['rms_sha'],
                source_hash=model['source_hash'], discovery=fingerprint(evidence),
                ranking=fingerprint(ranking), limits=LIMITS.copy())


def decide(policy, report):
    if (report['policy'] != fingerprint(policy) or policy['limits'] != LIMITS
            or set(report['lengths']) != set(LENGTHS)
            or any(report[k] != policy[k] for k in ('gpu', 'source_hash', 'rms_sha'))):
        raise ValueError('Unbound policy trial')
    routes, decisions = {}, {}
    for n in LENGTHS:
        row = report['lengths'][n]
        rows = row['pairs']
        validate(rows, [('base', 'candidate')[::(-1)**i] for i in range(12)])
        reasons = []
        if not correct(row, 'candidate'):
            reasons.append('numeric')
        peak = max(r['candidate']['peak_mib']-r['base']['peak_mib'] for r in rows)
        if peak > LIMITS['max_peak_delta_mib']:
            reasons.append('memory')
        results = {}
        for phase in PHASES:
            score = results[phase] = metrics(rows, 'candidate', phase)
            if phase in policy['routes'][n]:
                if (score['pct'] < LIMITS['min_pct'] or score['wins'] < LIMITS['min_wins']
                        or min(score['ab'], score['ba']) <= 0):
                    reasons.append(phase)
            elif score['pct'] < -LIMITS['max_idle_regression_pct']:
                reasons.append(phase+'_regression')
        routes[n] = {} if reasons else policy['routes'][n].copy()
        decisions[n] = dict(metrics=results, peak_delta_mib=peak, reasons=reasons)
    return dict(routes=routes, decisions=decisions, policy=report['policy'], report=fingerprint(report))
