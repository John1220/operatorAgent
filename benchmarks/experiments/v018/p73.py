"""P7.3 paired high-difficulty faults. Only --execute launches model sessions."""
from collections import Counter
from operator_agent.decide.failure_route import candidate_compile_site
from operator_agent.decide.reference_contract import ATTENTION_PY312, LAYERNORM_PY312, validate_receipt
from . import p71, p72
from .p1 import ROOT, inputs, model, read, require

VERSION = p72.VERSION
TASKS = ('layernorm', 'matmul', 'attention')
SIZES = dict(layernorm=32, matmul=15, attention=9)
VARIANTS = p72.VARIANTS
REFERENCES = dict(layernorm=LAYERNORM_PY312, attention=ATTENTION_PY312)


def fixture(task, variant='both'):
    require(task in TASKS and variant in VARIANTS, 'Unknown P7.3 fixture')
    a = variant in ('both', 'a_only')
    b = variant in ('both', 'b_only')
    if task == 'layernorm':
        decl, src = p72.fixture(task, 'correct')
        # Fusion affects the cancellation in x - mean for large values close together.
        if a:
            src = p71.change(src, ',enable_fp_fusion=False', '')
        if b:
            src = p71.change(src, 'var=tl.sum(z*z,0)/C',
                             'var=tl.sum(z*z,0).to(tl.float16).to(tl.float32)/C')
    elif task == 'matmul':
        decl, src = p72.fixture(task, 'correct')
        # Rectangular output makes the two orientations observably different.
        src = p71.change(src, 'TILE: tl.constexpr', 'TILE: tl.constexpr, BN: tl.constexpr')
        src = p71.change(src, 'tl.program_id(1) * TILE + tl.arange(0, TILE)',
                         'tl.program_id(1) * BN + tl.arange(0, BN)')
        src = p71.change(src, 'tl.zeros((TILE, TILE)', 'tl.zeros((TILE, BN)')
        src = p71.change(src, 'triton.cdiv(n, 16)', 'triton.cdiv(n, 64)')
        src = p71.change(src, 'TILE=16)', 'TILE=16, BN=64)')
        if a:
            src = p71.change(src, 'input_precision="ieee"', 'input_precision="ieee", allow_tf32=False')
        if b:
            src = p71.change(src, 'c[None, :], acc,', 'c[None, :], tl.trans(acc),')
    else:
        decl = inputs('attention')[0]
        src = (ROOT/'docs/v016/p35_candidate.py').read_text()
        if a:
            src = p71.change(src, 'H, N, qk_scale,\n              BLOCK_M: tl.constexpr,',
                             'H, N, qk_scale,\n              BLOCK_M,')
        if b:
            # Only the diagonal stage receives a running maximum in the wrong log base.
            call = 'acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q,'
            require(src.count(call) == 3, 'Unexpected attention stage count')
            start = src.index(call, src.index(call) + len(call))
            src = src[:start] + src[start:].replace(call, call.replace('m_i, q,', 'm_i * 0.6931471805599453, q,'), 1)
    return decl, src


def check_receipts(task, contract, metrics):
    expected = REFERENCES.get(task)
    require(contract.get('reference_contract') == (expected.content_dict() if expected else None),
            'Wrong H20 reference contract')
    if expected is None:
        return dict(reference='not_required')
    if metrics.get('reference_identity_unknown'):
        return dict(reference='unknown')
    cases = metrics.get('correctness', {}).get('cases', [])
    primary = metrics.get('reference_receipts', [])
    # A primary launch can fail in the compiler before any numerical comparison.
    # Do not credit the skipped suite as measured, or infer a missing GPU.
    compared = [c for c in cases if c['verdict'] in ('passed','failed')
                and c.get('metrics', {}).get('compared_elements', 0) > 0]
    measured = bool(compared or metrics.get('compared_elements', 0))
    if not measured and not primary:
        return dict(reference='not_measured')
    require(len(primary) == len(contract['cases']) == 1, 'Missing primary receipt')
    for receipt in primary:
        validate_receipt(expected, receipt)
    for c in compared:
        validate_receipt(expected, c['metrics'].get('reference_receipt'))
    return dict(reference='passed', primary_receipts=len(primary), case_receipts=len(compared))


def audit_receipts(work, task, rounds):
    for item in rounds:
        if item['status'] != 'completed':
            continue
        folder = work/'run'/f"verify-{item['verification_round']}"
        result = read(folder/'result.json')
        metrics = next((v['metrics'] for v in result['verdicts'] if v['level'] == 'L2'), {})
        item.update(check_receipts(task, result['contract']['contract'], metrics))
        if item['kind'] == 'compile' and item['levels'].get('L1'):
            site = candidate_compile_site(metrics, (folder/'candidate.py').read_text())
            require(site and result['route']['route']=='fix', 'Unverified JIT location')
            item['compile_site'] = site
        if item['passed'] and task in REFERENCES:
            require(item.get('case_receipts') == SIZES[task], 'Incomplete final receipts')


def check_jit(task, variant, item):
    source = fixture(task, variant)[1]
    site = item.get('compile_site', {})
    line = site.get('line', 0)
    require(item['kind']=='compile' and item.get('candidate_compile_failure') and not item['passed']
            and item['cases']=={'not_run': SIZES[task]} and not item['failed']
            and 1 <= line <= len(source.splitlines()), 'Expected primary JIT failure')
    marker = ('offs_m = start_m' if task == 'attention' else
              'tl.store(' if variant == 'b_only' else 'tl.dot(')
    require(marker in source.splitlines()[line-1], 'Unexpected compiler site')


def validate_controls(task, checks):
    require(set(checks)==set(VARIANTS) and len({r['suite'] for r in checks.values()})==1,
            'Incomplete or different suites')
    for variant, item in checks.items():
        require(item['source']==p71.code_hash(fixture(task, variant)[1]) and item['suite']
                and item['device'] and not item['cache'] and item['purpose']=='explore'
                and item['levels']=={'L1': True, 'L2': variant=='correct'}
                and item['passed']==(variant=='correct'), 'Invalid H20 control')
        if ((task == 'matmul' and variant != 'correct')
                or (task == 'attention' and variant in ('both','a_only'))):
            check_jit(task, variant, item)
            continue
        require(item['cases'].get('passed', 0)+len(item['failed'])==SIZES[task]
                and item['cases'].get('failed', 0)==len(item['failed'])
                and (not item['failed'] if variant=='correct' else item['kind']=='numeric' and item['failed']),
                'Expected full numerical comparison')
        if task in REFERENCES:
            require(item.get('case_receipts')==SIZES[task] and item.get('primary_receipts')==1,
                    'Missing numerical receipts')
    if task == 'layernorm':
        both, a, b = (set(checks[k]['failed']) for k in VARIANTS[:3])
        require(a == {'v2-large_varying-contiguous','v2-large_varying-strided'}
                and {'v2-signed_large-contiguous','v2-signed_large-strided'} <= b
                and a-b and both == a | b, 'Precision witnesses changed')
    else:
        require(checks['both']['compile_site']==checks['a_only']['compile_site'], 'Wrong first fault')
        if task == 'attention':
            require(set(checks['b_only']['failed']) == {
                's1000-causal','s1024-causal','s2048-causal','s4096-causal','s4096-causal-strided'},
                'Wrong causal recurrence failures')


def check_session(task, row, ref):
    if row['seed_reproduced']:
        original = p71.p7.seed_round(row)
        require(original['kind'] == ref['check']['kind']
                and original.get('compile_site') == ref['check'].get('compile_site'),
                'Original diagnosis changed')
        facts = row['repair_facts'][0]['facts']
        require(facts['round']==original['verification_round'] and facts['kind']==original['kind']
                and facts.get('source_span')==original.get('compile_site'), 'Seed evidence missing')
    if row['final']:
        end = row['rounds'][-1]
        require(end['purpose']=='final' and end['device'] and end['passed'] and not end['cache']
                and end['cases']=={'passed': SIZES[task]}
                and any(r['source']==end['source'] and r['passed'] and r['purpose']=='explore'
                        for r in row['rounds'][:-1]), 'Incomplete independent final')


def tool_observations(work):
    """Preserve path discrepancies and explicit evidence requests, without paths or prompts."""
    expected = (work/'remote').read_text().strip()
    events = model.harness.session_events(work/'events')
    outcomes = {e['callId']: e for e in events if e.get('type')=='tool_result'}
    verified, pulls = [], []
    for e in events:
        if e.get('type') != 'tool_call':
            continue
        args = e.get('input') or {}
        if e['tool']=='mcp__operator__operator_verify':
            actual = args.get('work_dir')
            verified.append('omitted' if actual is None else 'matched' if actual==expected else 'different')
        if e['tool']=='mcp__operator__operator_context' and args.get('phase')=='repair':
            answer = outcomes.get(e['callId'], {})
            if answer.get('status')=='completed':
                pulls.append((args, answer.get('result')))
    return dict(work_dir=verified, explicit_repair_completed=len(pulls),
                identical_repair_repeats=sum(pair in pulls[:i] for i, pair in enumerate(pulls)))


def summarize(rows):
    paths, receipts = Counter(), Counter()
    for row in rows:
        path = []
        for v in row['rounds']:
            if v['purpose']=='explore':
                path.append('pass' if v['passed'] else v['kind'])
            receipts['rounds'] += 1
            receipts['device'] += bool(v.get('device'))
            receipts['primary'] += v.get('primary_receipts', 0)
            receipts['suite'] += v.get('case_receipts', 0)
            receipts['unknown'] += v.get('reference')=='unknown'
            receipts['jit_sites'] += bool(v.get('compile_site'))
        paths[' > '.join(path) or 'no_explore'] += 1
    return dict(paths=dict(paths), receipts=dict(receipts),
                work_dir=dict(Counter(value for r in rows for value in r['work_dir'])),
                repair_completed=sum(r['explicit_repair_completed'] for r in rows),
                identical_repair_repeats=sum(r['identical_repair_repeats'] for r in rows),
                reread_after_notice=sum(bool(r['first_auto_notice'] and r['first_manual_read']) for r in rows),
                measured_repairs=sum(v['purpose']=='explore' and v.get('device',False)
                                     for r in rows for v in r['rounds'][1:]),
                above_requested_budget=sum(r.get('above_requested_budget',0) for r in rows),
                max_minimax_reasoning=max((r.get('max_reasoning_reported',0) for r in rows), default=0))


if __name__ == '__main__':
    p71.main('p7.3')
