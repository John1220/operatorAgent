"""Contract 36 paired crossover. Only --execute starts real model and H20 sessions."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from operator_agent.app.host_workflow import _verification_materials, prepared_task
from operator_agent.core.run_contract import digest
from operator_agent.core.schemas import VerificationLevel, VerificationResult
from operator_agent.decide.failure_route import classify
from operator_agent.generate.diagnostics.repair import repair_evidence
from operator_agent.generate.host_context import build_host_context
from . import natural34, natural35, study
from .p1 import read, require

MANIFEST = 'ba4d60702a0745ff318f0f4b965c7260147dff2ef6a3f1950e9834d531c9d848'
PRESET = '942462921e00f87b6d9508d601562ccdcc63d1cac12fef73e6f1ffefb74a77af'


def plan(gpus):
    return dict(natural35.plan(gpus), tool_version=36, manifest=MANIFEST, preset=PRESET)


def load_task(run):
    # Mirror the isolated DSH Python environment before freezing the task.
    with patch.dict(os.environ, OPERATOR_AGENT_INSTALLED_PY312='1'):
        return prepared_task(run)


def reroute(result, code):
    typed = [VerificationResult(level=VerificationLevel(v['level']), passed=v['passed'],
                                metrics=v['metrics'], message=v['message'], error_log=v['error_log'])
             for v in result['verdicts']]
    return classify(typed, source=code).as_dict()


def replay(root):
    """Rebuild context in memory only, leaving all 35 receipts untouched."""
    original = natural35.report(root)
    rows = []
    for task, sessions in original['tasks'].items():
        for key, row in sessions.items():
            run, spec, contract = load_task(root/'p2'/task/key/'run')
            previous = None
            for v in row['rounds']:
                if v['passed'] or v['status'] != 'completed':
                    continue
                code, result, _ = _verification_materials(run, contract, 'ssh', v['verification_round'])
                route = reroute(result, code)
                context = build_host_context(spec, contract, phase='repair', source=code,
                    verification=dict(result, route=route), previous_verification=previous, backend='ssh')
                facts = context['feedback'].get('repair_evidence')
                require(facts and facts['kind'] == route['kind'] and facts['round'] == result['round'],
                        'Missing replay evidence')
                rows.append(dict(task=task, session=key, source=v['source'], prior=v['kind'],
                                 action=route['route'], facts=facts))
                previous = result
    return dict(source='natural35', failed_rounds=len(rows), rows=rows)


def notices(work):
    """Read only the structured evidence projection from the original DSH messages."""
    session, = work.glob('profiles/sessions/**/session.v4.jsonl.zstd')
    for line in subprocess.check_output(['zstd', '-dcq', session]).splitlines():
        entry = json.loads(line)
        if entry['type'] != 'user/message':
            continue
        data = entry['data']
        message = data.get('message', data)
        if message.get('source', {}).get('kind') != 'operator-workflow':
            continue
        for block in message['content']:
            text = block.get('text', '')
            if text.startswith('已读取本轮 repair 上下文。'):
                brief = json.loads(text.split('\n', 1)[1])
                if 'repair_evidence' in brief:
                    require(len(text) <= 4096, 'Oversized repair message')
                    yield brief


def audit_row(work, task, row, config, *, effort='low', prompt_check=natural34.check_prompt):
    natural35.audit_row(work, task, row, config, version=36, effort=effort, prompt_check=prompt_check)
    run = work/'run'
    facts, counts = {}, Counter()
    if row.get('contract'):
        _, _, contract = load_task(run)
        previous = None
        for v in row['rounds']:
            if v['status'] != 'completed':
                continue
            code, result, _ = _verification_materials(run, contract, 'ssh', v['verification_round'])
            if v.get('candidate_compile_failure') and v['device']:
                require(v['kind'] == 'compile' and result['route']['route'] == 'fix',
                        'Compiler event misclassified')
            if v['kind'] in ('compile', 'numeric') and not v['passed']:
                require(reroute(result, code)['kind'] == v['kind'], 'Repair route drift')
                counts[v['kind']] += 1
                evidence = repair_evidence(code, result, contract.correctness_suite, previous)
                if evidence:
                    facts[result['round']] = dict(source=v['source'], facts=evidence, reads=0, automatic=0)
            previous = result
    for path in (run/'contexts').glob('*.json'):
        ctx = read(path)
        if ctx['phase'] != 'repair':
            continue
        feedback = ctx['feedback']
        evidence = feedback.get('repair_evidence')
        if not evidence:
            continue
        # The optional reproduction attachment is added after the host context is frozen.
        require(digest({k: v for k, v in ctx.items() if k not in ('hash', 'repro')}) == ctx['hash'],
                'Repair context changed')
        item = facts[evidence['round']]
        require(evidence == item['facts'] and feedback['source_hash'] == item['source']
                and feedback['contract_hash'] == row['contract'] and not feedback['hold_reasons'],
                'Repair evidence binding mismatch')
        item['reads'] += 1
    for brief in notices(work):
        item = facts[brief['round']]
        expected = {k: v for k, v in item['facts'].items() if k != 'round'}
        require(row['mode'] == 'operator' and item['reads'] and item['source'] == brief['source_hash']
                and brief['repair_evidence'] == expected, 'Automatic repair facts changed')
        item['automatic'] += 1
    row.update(repair_routes=dict(counts), repair_facts=list(facts.values()))


def group(rows):
    totals = natural35.group(rows)
    items = [item for r in rows for item in r['repair_facts']]
    totals.update(repair_routes=dict(sum((Counter(r['repair_routes']) for r in rows), Counter())),
                  evidence_rounds=len(items), evidence_read=sum(bool(i['reads']) for i in items),
                  evidence_automatic=sum(bool(i['automatic']) for i in items))
    return totals


def report(root):
    return natural35.report(root, version=36, manifest=MANIFEST, preset=PRESET,
                            audit=audit_row, aggregate=group)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', nargs=4, type=int, metavar=('SOFTMAX', 'MATMUL', 'FUSED', 'ATTENTION'))
    mode.add_argument('--replay', action='store_true', help='Reclassify the sealed contract 35 failures offline.')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.execute is not None:
        natural35.execute(root, dict(zip(study.TASKS, args.execute, strict=True)), campaign=plan)
    else:
        print(json.dumps((replay if args.replay else report)(root), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
