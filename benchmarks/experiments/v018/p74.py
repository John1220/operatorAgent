"""P7.4. Frozen P7.3 faults, one provider, only the automatic evidence hook differs."""
from collections import Counter
import json
import subprocess

from operator_agent.decide.failure_route import candidate_compile_event
from . import p71, p73
from .p1 import read, require

PRESET = '62839584f4fa125da1df647b545e8ddf14d635ed7254061b6facecfbfa26887a'
PRESETS = dict(manual='b8e129dda419359a5d38843f82ab879fdbffe0545e8206f851c59004668b5e07',
               auto='cf4e083b6745ac351af62105806a0dc8231018fcbe40b6efe2aa1742dd312dd6')
VERSION, TASKS, SIZES, VARIANTS = p73.VERSION, p73.TASKS, p73.SIZES, p73.VARIANTS
fixture = p73.fixture
EXPECTED = {
    'matmul': ('tl.dot', 'mutually_exclusive_input_precision_allow_tf32'),
    'attention': ('tl.arange', 'constexpr_required'),
}


def audit_receipts(work, task, rounds):
    p73.audit_receipts(work, task, rounds)
    expected = (work/'remote').read_text().strip()
    for item in rounds:
        if item['status'] != 'completed':
            continue
        folder = work/'run'/f"verify-{item['verification_round']}"
        result = read(folder/'result.json')
        if item['device'] and not item['cache'] and 'L2' in item['levels']:
            require(result['binding'].get('verified_work_dir') == expected, 'Unexpected actual remote directory')
            item['work_dir_verified'] = True
        if item.get('compile_site'):
            metrics = next(v['metrics'] for v in result['verdicts'] if v['level']=='L2')
            event = candidate_compile_event(metrics, (folder/'candidate.py').read_text())
            if event.get('reason'):
                item['diagnostic'] = dict(operation=event['operation'], reason=event['reason'])


def validate_controls(task, checks):
    p73.validate_controls(task, checks)
    for variant, item in checks.items():
        require(item.get('work_dir_verified'), 'Missing remote work directory receipt')
        if item.get('compile_site'):
            expected = ('tl.store', 'incompatible_dimensions') if variant == 'b_only' else EXPECTED[task]
            require(item.get('diagnostic') == dict(zip(('operation', 'reason'), expected)), 'JIT reason drift')


def check_session(task, row, ref):
    p73.check_session(task, row, ref)
    require(row['explicit_repair_completed'] == row['full_reads'] + row['compact_reads'],
            'DSH and tool event read counts disagree')
    require(row['directory_corrected'] <= row['directory_reused']
            and row['invalid'] == len(row['errors']), 'Inconsistent tool observations')
    if row['seed_reproduced'] and task in EXPECTED:
        facts = row['repair_facts'][0]['facts']
        detail = ref['check']['diagnostic']
        require(p71.p7.seed_round(row).get('diagnostic') == detail and all(facts.get(k) == v for k,v in detail.items()),
                'Seed reason or operation missing')
    for item in row['rounds']:
        if item.get('device') and not item.get('cache') and 'L2' in item.get('levels', {}):
            require(item.get('work_dir_verified'), 'Unbound device result')


def tool_observations(work):
    # The CLI event preview truncates long replies. Inspect full session messages.
    result = p73.tool_observations(work)
    session, = work.glob('profiles/sessions/**/session.v4.jsonl.zstd')
    seed_step = None
    full, compact, reused, corrected = [], 0, 0, 0
    for line in subprocess.check_output(['zstd', '-dcq', session]).splitlines():
        entry = json.loads(line)
        if entry['type'] != 'tool/result':
            continue
        message = entry['data']['message']
        if message.get('isError'):
            continue
        for block in message['content']:
            try:
                body = json.loads(block.get('text', ''))
            except ValueError:
                continue
            if not isinstance(body, dict) or body.get('ok') is not True:
                continue
            if seed_step is None and body.get('verification_purpose') == 'explore' and body.get('round'):
                seed_step = entry['data']['step']
            ctx = body.get('context') or {}
            if ctx.get('phase') == 'repair':
                full.append(ctx['hash'])
            if body.get('view') == 'repair_unchanged':
                require(body['full_context_hash'] in full, 'Elided before first full repair read')
                compact += 1
            if pin := body.get('work_dir_binding'):
                reused += 1
                corrected += bool(pin['corrected'])
    result.update(seed_step=seed_step, full_reads=len(full), compact_reads=compact, identical_repair_repeats=len(full)-len(set(full)),
                  directory_reused=reused, directory_corrected=corrected)
    return result


def summarize(rows):
    def repairs(row):
        completed = [v for v in row['rounds'] if v['status'] == 'completed' and v['purpose'] == 'explore']
        return sum(bool(v.get('device')) for v in completed[1:])

    return dict(p73.summarize(rows),
                failed_reservations=sum(v['kind']=='tool_failure' for r in rows for v in r['rounds']),
                measured_repairs=sum(repairs(r) for r in rows),
                automatic_notices=sum(v['automatic'] for r in rows for v in r['repair_facts']),
                **{k: sum(r[k] for r in rows) for k in ('full_reads', 'compact_reads', 'directory_reused', 'directory_corrected')},
                verified_dirs=sum(bool(v.get('work_dir_verified')) for r in rows for v in r['rounds']),
                reasons=dict(Counter(v['diagnostic']['reason'] for r in rows for v in r['rounds'] if v.get('diagnostic'))))


if __name__ == '__main__':
    p71.main('p7.4')
