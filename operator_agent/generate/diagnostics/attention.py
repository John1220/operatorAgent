"""Conservative FP16 tiled MHA hypotheses. Never execute candidate code."""
import ast
import math

from ...decide.correctness import as_suite
from ...decide.correctness_profiles import ATTENTION_PROFILE_VERSION, profile_check
from ...decide.measurement import TRANSPORT_ANSWERED, TRANSPORT_KEY


def observations(task, results):
    """Accept only a complete, trusted suite with per-element numerical failures."""
    if [(r.level.value, r.passed) for r in results] != [('L1', True), ('L2', False)]:
        return []
    m = results[1].metrics or {}
    c = m.get('correctness') or {}
    profile = profile_check(task)
    if (profile.get('status') != 'passed' or profile.get('profile') != ATTENTION_PROFILE_VERSION
            or c.get('profile') != profile or c.get('verdict') != 'failed'
            or m.get('reference_error') or m.get('reference_identity_unknown')
            or m.get('input_fidelity_verified', True) is not True
            or m.get('correctness_primary_verdict') == 'unknown'
            or m.get(TRANSPORT_KEY, TRANSPORT_ANSWERED) != TRANSPORT_ANSWERED):
        return []
    suite = as_suite(task.constraints.correctness_suite)
    cases = {case.case_id: case for case in suite.cases}
    rows = c.get('cases')
    if (c.get('suite_hash') != suite.digest() or not isinstance(rows, list)
            or len(rows) != len(cases) or c.get('declared_cases') != len(cases)):
        return []
    evidence = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('case_id'), str):
            return []
        case = cases.pop(row['case_id'], None)
        metrics = row.get('metrics')
        if (case is None or not isinstance(metrics, dict)
                or row.get('shape_key') != case.inputs.key()
                or row.get('dtypes') != dict(Q='fp16', K='fp16', V='fp16')
                or row.get('layout') != case.layout or row.get('pattern') != case.pattern
                or row.get('verdict') not in ('passed', 'failed')
                or metrics.get('input_fidelity_verified') is not True
                or metrics.get('reference_nonfinite') != 0 or metrics.get('coverage') != 1
                or metrics.get('required_matched_ratio') != 1):
            return []
        shape = case.inputs.tensors[0].shape
        bad, total = metrics.get('bad_elements'), math.prod(shape)
        error = metrics.get('max_error')
        if (type(bad) is not int or not 0 <= bad <= total or metrics.get('compared_elements') != total
                or (bad > 0) != (row['verdict'] == 'failed')
                or type(error) not in (int, float) or not math.isfinite(error) or error < 0
                or (bad and error <= 0)):
            return []
        evidence.append(dict(case_id=case.case_id, causal=case.inputs.scalars['causal'],
                             length=shape[2], pattern=case.pattern, bad=bad, total=total, max_abs=error))
    return evidence


def motifs(tree):
    # Constrain the patterns to the staged, tiled Triton implementation.
    # In particular a load mask alone does not exclude zero scores from exp2.
    funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    wrapper = funcs.get('kernel')
    if not wrapper:
        return
    launches = {ast.unparse(stmt.value.func.value) for stmt in wrapper.body
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Subscript)}
    for caller in funcs.values():
        if caller.name not in launches:
            continue
        for branch in caller.body:
            if not isinstance(branch, ast.If) or ast.unparse(branch.test) != 'IS_CAUSAL':
                continue
            for stmt in branch.orelse:
                if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
                    continue
                call = stmt.value
                inner = funcs.get(ast.unparse(call.func))
                if inner is None:
                    continue
                params = dict(zip((p.arg for p in inner.args.args), map(ast.unparse, call.args)))
                if params.get('STAGE') != '3' or params.get('q') != 'q':
                    continue
                for loop in inner.body:
                    if not isinstance(loop, ast.For) or ast.unparse(loop.iter) != 'range(lo, hi, BLOCK_N)':
                        continue
                    yield caller, branch, loop


def recognize(code, rows, policy, sites):
    failed = [r for r in rows if r['bad']]
    if not failed or len(code.encode()) > policy['max_source_bytes']:
        return []
    tree = ast.parse(code)
    if sum(1 for _ in ast.walk(tree)) > policy['max_ast_nodes']:
        return []
    blocks = [stmt.value.value for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == 'kernel'
              for stmt in f.body if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant)
              and any(ast.unparse(t) == 'BLOCK_N' for t in stmt.targets)]
    block = blocks[0] if len(blocks) == 1 and type(blocks[0]) is int else 0
    for caller, branch, loop in motifs(tree):
        if len(loop.body) < 6:
            continue
        loads, dot, mask, maximum, _, exp = loop.body[:6]
        if (not isinstance(mask, ast.If) or mask.orelse or ast.unparse(mask.test) != 'STAGE == 2'
                or len(mask.body) != 1 or ast.unparse(mask.body[0]) !=
                "qk = tl.where(offs_m[:, None] >= (start_n + offs_n)[None, :], qk, float('-inf'))"
                or ast.unparse(maximum) != 'm_new = tl.maximum(m_i, tl.max(qk, 1))'
                or ast.unparse(exp) != 'p = tl.math.exp2(qk - m_new[:, None])'):
            continue
        q_writes = [s for s in caller.body if isinstance(s, ast.Assign)
                    and any(ast.unparse(t) == 'q' for t in s.targets)]
        if (len(q_writes) == 1 and q_writes[0].lineno < branch.lineno
                and ast.unparse(q_writes[0]) == 'q = (q.to(tl.float32) * qk_scale).to(tl.float16)'
                and ast.unparse(dot) == 'qk = tl.dot(q, tl.trans(k))'
                and len({r['length'] for r in failed}) >= 2
                and all(r['causal'] and r['pattern'] == 'random'
                        and r['bad'] / r['total'] < 0.001 for r in failed)):
            kind = 'fp16_query_prescale_rounding'
            nodes = dict(query_rounding=q_writes[0], dot=dot)
            hint = 'Check rounding before QK. Test scaling the FP32 dot result, preserving exp2 units.'
        elif (block > 0 and isinstance(loads, ast.If) and len(loads.orelse) == 3
              and ast.unparse(loads.orelse[0]) == 'n_mask = start_n + offs_n < N'
              and ast.unparse(loads.orelse[1]) ==
              'k = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)'
              and ast.unparse(dot) == 'qk = tl.dot(q, tl.trans(k)) * qk_scale'
              and all(not r['causal'] and r['length'] % block for r in failed)
              and any(not r['causal'] and not r['bad'] and r['length'] % block == 0 for r in rows)):
            kind = 'noncausal_tail_softmax_padding'
            nodes = dict(key_load=loads.orelse[1], scores=dot, row_max=maximum)
            hint = 'Zero-filled keys still contribute to softmax. Check invalid columns before max and exp2.'
        else:
            continue
        locations = sites(code, nodes)
        if locations:
            return [dict(kind=kind, status='supported_hypothesis', source_sites=locations,
                         affected_observations=failed, evidence_scope='staged_triton_ast_and_suite_only',
                         repair_obligations=[hint, 'Preserve all frozen gates and reverify both mask modes.'])]
    return []
