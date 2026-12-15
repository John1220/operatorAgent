"""One independent DeepSeek low patch per arm, using only the failed source and replay report."""
import argparse
import json
import re
from pathlib import Path

from benchmarks.kernelbench.run import Ledger, ROOT, model, sha


def prompts(root):
    case = json.loads((ROOT/'benchmarks/repro/attention_causal_20261109/case.json').read_text())
    src = root/'seed/generated.py'
    failure = json.loads((root/'seed/explore').read_text())
    if not (sha(src) == failure['source_hash'] == case['origin']['source_hash']
            and failure['contract_hash'] == case['contract_hash'] and failure['levels']['L2'] is False):
        raise ValueError('Unexpected reproduction')
    report = (root/'seed/run/verify-1/report.md').read_text()
    rows = [line.split('|') for line in report.splitlines() if line.startswith('| s')]
    if len(rows) != 8:
        raise ValueError('Expected all 8 cases')
    errors = []
    for _, name, layout, status, msg, _ in rows:
        err = re.search(r'(\d\.\d+e[+-]\d+)', msg)[1]
        errors.append(float(err))
    common = f"""Fix numerical failure in FP16 MHA forward Triton on H20. Max absolute error {max(errors):.2e}, atol=3e-4, rtol=1e-2, all elements must pass. Support causal and noncausal, tails and strides. Keep ABI and tiled algorithm, no library attention. Reason briefly. Return ONLY JSON array of exact substring edits [["old","new"]]. Each edit replaces ALL occurrences sequentially. No markdown.\n"""
    failed = [r for r in rows if r[3].strip() == 'failed']
    if len(failed) != 5 or not all('-causal' in r[1] and 'random' in r[2]
                                    and 'matched_ratio=1.0000' in r[4] for r in failed):
        raise ValueError('Different failure pattern: review the diagnostic before launching')
    extra = 'Only causal random fails 5/8, matched_ratio~1.\n'
    return src.read_text(), [common, common+extra]


def apply_edits(src, reply):
    edits = json.loads(reply.strip().removeprefix('```json').removesuffix('```'))
    if not isinstance(edits, list) or not edits:
        raise ValueError('Expected edits')
    for pair in edits:
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(x, str) for x in pair):
            raise ValueError('Expected [old, new] string pair')
        old, new = pair
        if not old or old not in src:
            raise ValueError('Unmatched edit')
        src = src.replace(old, new)
    compile(src, '<candidate>', 'exec')
    return src


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--token-budget', type=int, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    src, messages = prompts(root)
    args.profile = Path.home()/'.dsh/profiles/desktop/cordis.patch.yml'
    args.provider = 'scnet'
    args.model = 'DeepSeek-V4.1-Flash-1017-Event'
    args.reasoning_effort = 'low'
    args.max_output = 9600
    ledger = Ledger(args.token_budget, args.token_budget)
    for arm, message in zip('AB', messages):
        work = root/('model'+arm)
        try:
            reply = model.generate(args, model.settings(args), work, message+src, ledger.remaining, ledger)
            (work/'answer.json').write_text(reply)
            (work/'candidate.py').write_text(apply_edits(src, reply))
        except (RuntimeError, ValueError, SyntaxError, TypeError) as exc:
            if not (work/'usage.json').exists():
                raise
            print(arm, type(exc).__name__, flush=True)
        print(arm, ledger.used, flush=True)


if __name__ == '__main__':
    main()
