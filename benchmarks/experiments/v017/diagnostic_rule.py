"""P2: a model selects predicates and advisory checks, never executable code."""
import ast
from difflib import unified_diff
import json

from benchmarks.experiments.v014.audit import require
from benchmarks.kernelbench.run import ROOT
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.run_contract import code_hash, digest
from operator_agent.core.schemas import VerificationLevel, VerificationResult
from operator_agent.decide.input_fidelity import check_readback
from operator_agent.generate.repair_diagnoser import diagnose_candidate
from .campaign import read
from .replay import DEV, Fixture, inspect_run
from .traces import snapshot

FEATURES = ('failed_nonunit', 'paired_pass', 'failed_unit', 'paired_failure',
            'column_stride_read', 'non_power_of_two_failure')
CHECKS = {
    'column': 'Check whether every input address scales the logical column by its runtime column stride.',
    'row': 'Check whether row offsets use the original runtime row stride.',
    'launch': 'Trace strides from the public wrapper through every launch to the relevant loads.',
    'output': 'Derive output strides independently from input strides.',
    'mask': 'Check that padding is neutral throughout the reduction, including after centering.',
    'normalization': 'Check the reduction count and normalization against the logical width.',
}


def column_stride_read(source):
    # Syntactic signal only. No claim that the read reaches the right load.
    fn, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'kernel']
    inputs = {p.arg for p in fn.args.args}
    for node in ast.walk(fn):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'stride' and isinstance(node.func.value, ast.Name)
                and node.func.value.id in inputs and len(node.args) == 1
                and ast.unparse(node.args[0]) in ('1', '-1')):
            return True
    return False


def facts(f, source, rows):
    suite = {case.case_id: case for case in f.contract.correctness_suite.cases}
    require(len(rows) == len(suite) and {r['case_id'] for r in rows} == suite.keys(), 'Incomplete suite')
    flags = dict.fromkeys(FEATURES, False)
    flags['column_stride_read'] = column_stride_read(source)
    unit, failures = {}, []
    for row in rows:
        c = suite[row['case_id']]
        m = row['metrics']
        specs = m.get('input_fidelity_expected')
        require(row['layout'] == c.layout and row['pattern'] == c.pattern
                and row['verdict'] in ('passed', 'failed') and m.get('device') == 'cuda'
                and m.get('input_fidelity_verified') is True and m.get('coverage') == 1
                and m.get('reference_nonfinite') == 0 and isinstance(specs, dict)
                and set(specs) == {t.name for t in c.inputs.tensors}
                and check_readback(specs, m.get('input_fidelity'))['input_fidelity_verified'] is True,
                'Missing or inconsistent readback')
        for t in c.inputs.tensors:
            s = specs[t.name]
            item = {'fp16': 2, 'fp32': 4}[t.dtype]
            require(len(t.shape) == 2 and list(t.shape) == s['shape'] and s['dtype'] == f'<f{item}'
                    and len(s['strides']) == 2 and all(type(i) is int and i > 0 and i % item == 0
                                                      for i in s['strides'])
                    and (s['strides'][1] == item) == (c.layout == 'contiguous')
                    and isinstance(s['value_digest'], str) and len(s['value_digest']) == 64,
                    'Unexpected typed layout')
        key = digest([c.pattern, {k: [s['shape'], s['dtype'], s['value_digest']] for k, s in specs.items()}])
        if c.layout == 'contiguous':
            unit.setdefault(key, set()).add(row['verdict'])
        if row['verdict'] == 'failed':
            width = c.inputs.tensors[0].shape[-1]
            flags['non_power_of_two_failure'] |= bool(width & (width - 1))
            if c.layout == 'strided':
                failures.append(key)
            else:
                flags['failed_unit'] = True
    flags['failed_nonunit'] = bool(failures)
    flags['paired_pass'] = bool(failures) and all(unit.get(k) == {'passed'} for k in failures)
    flags['paired_failure'] = any('failed' in unit.get(k, ()) for k in failures)
    return flags


def development(root):
    # Only three sealed P1 development runs. No P1 transfer or P2 probes.
    screen = read(ROOT/'docs/v017/p1.json')['screen']
    samples = []
    for arm, name in [('B', DEV[0]), ('B', DEV[1]), ('C', DEV[1])]:
        f = Fixture.load(name)
        work = root/'dev/screen'/arm/name/'gpu'
        expected = screen[arm][name]
        source, rows = snapshot(work, expected['source'])
        result = inspect_run(work, f, source)
        require(dict(result, tokens=expected['tokens']) == expected, 'P1 source or result drift')
        samples.append(dict(seed=code_hash(f.source), source=expected['source'], status=result['status'],
                            facts=facts(f, source, rows), contract=f.contract.hash,
                            edit=''.join(unified_diff(f.source.splitlines(True), source.splitlines(True), n=1))))
    return samples


def rule_prompt(samples):
    return ('Infer one conservative diagnostic rule for a missing input column stride in rank-two '
            'Triton kernels from these development edits and verified outcomes. Avoid false positives. '
            'You choose a conjunction of required true features and a veto list of features that must '
            'be false. Each list must be nonempty, disjoint, no duplicates. Features: '
            'failed_nonunit = any failed nonunit column stride case; paired_pass = every such failure '
            'has a passing contiguous control with identical shape, dtype, pattern and values, at least one pair; '
            'failed_unit = any failed contiguous case; paired_failure = both layouts fail on identical values; '
            'column_stride_read = wrapper explicitly reads a column stride (not proof of use); '
            'non_power_of_two_failure = any failed non-power-of-two width. '
            'Choose 1 to 3 advisory checks by ID. No code. Return only JSON with four keys: '
            'require (list of feature names), exclude (list of feature names), checks (list of IDs), '
            'counterexample (short description of when the rule could be wrong, 1-300 characters). '
            'Check IDs: ' + json.dumps(CHECKS, sort_keys=True) + '\nDevelopment: ' + json.dumps(samples, sort_keys=True))


def parse_rule(answer):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), 'Repeated field')
        return dict(pairs)
    require(isinstance(answer, str), 'Missing proposal')
    rule = json.loads(answer.strip().removeprefix('```json').removesuffix('```'), object_pairs_hook=unique)
    require(type(rule) is dict and set(rule) == {'require', 'exclude', 'checks', 'counterexample'}, 'Invalid rule')
    for key, allowed in [('require', FEATURES), ('exclude', FEATURES), ('checks', CHECKS)]:
        items = rule[key]
        require(type(items) is list and 1 <= len(items) <= (3 if key == 'checks' else len(allowed))
                and all(type(x) is str and x in allowed for x in items) and len(set(items)) == len(items),
                'Invalid rule vocabulary')
    note = rule['counterexample']
    require(set(rule['require']).isdisjoint(rule['exclude']) and type(note) is str
            and 0 < len(note.strip()) <= len(note) <= 300 and note.isprintable(), 'Invalid rule constraints')
    return rule


def automatic(rule, flags):
    require(flags.keys() == set(FEATURES) and all(type(v) is bool for v in flags.values()), 'Unknown feature')
    if all(flags[x] for x in rule['require']) and not any(flags[x] for x in rule['exclude']):
        return ' '.join(CHECKS[x] for x in rule['checks'])
    return ''


def manual(f, receipt):
    require(receipt['source_hash'] == code_hash(f.source) and receipt['contract_hash'] == f.contract.hash,
            'Unbound manual feedback')
    results = [VerificationResult(**dict(v, level=VerificationLevel(v['level']))) for v in receipt['verdicts']]
    result = diagnose_candidate(f.source, build_task(f.case['declaration']), results)
    require(result['bindings']['contract_hash'] == f.contract.hash, 'Manual contract drift')
    for finding in result['findings']:
        if finding['kind'] == 'missing_input_column_stride':
            return ' '.join(finding['repair_obligations']), result['reason']
    return '', result['reason']
