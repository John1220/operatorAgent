"""Matched single-turn repair pairs on the two P2 failures. No paid calls by default."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from benchmarks.kernelbench.run import Ledger, model, sha
from .ablation import apply_edits
from .diagnosis import project


def pair(work):
    report = project(work)
    if report['phase'] != 'repair' or report['state'] != 'supported_hypothesis':
        raise ValueError('A bound P2 failure is required')
    finding, = report['findings']
    if sorted(report['failed']) != sorted(r['case_id'] for r in finding['observations']):
        raise ValueError('Incomplete diagnosis')
    src = (work/'generated.py').read_text()
    err = max(r['max_abs'] for r in finding['observations'])
    common = (f'Fix this H20 Triton FP16 MHA forward kernel. {len(report["failed"])}/{report["case_count"]} '
              f'tests failed, max abs error {err:.6g}. Every element must pass atol=3e-4 rtol=1e-2. '
              'Preserve ABI, tiled algorithm, causal and noncausal, nonaligned lengths and strides. '
              'No library attention. Focus on the observed failure. Keep reasoning short. '
              'Return ONLY a JSON array of minimal exact substring edits [["old","new"]]. '
              'Each replaces ALL occurrences sequentially. No explanation or markdown.\n')
    extra = 'Host hypothesis (verify): ' + json.dumps(finding, separators=(',', ':')) + '\n'
    return src, dict(A=common+src, B=common+extra+src)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('p2', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    os.environ['OPERATOR_AGENT_WORKFLOW'] = 'host'
    args.profile = Path.home()/'.dsh/profiles/desktop/cordis.patch.yml'
    args.provider = 'scnet'
    args.model = 'DeepSeek-V4.1-Flash-1017-Event'
    args.reasoning_effort = 'low'
    args.max_output = 17000
    conf = model.settings(args)
    cases = {k: pair((args.p2/k).resolve()) for k in ('seed', 'scale')}
    ledger = Ledger(100000, 100000)
    root = args.output.resolve()
    if args.execute:
        root.mkdir(mode=0o700)
    for name in ('seedA', 'seedB', 'scaleB', 'scaleA'):
        src, prompts = cases[name[:-1]]
        prompt = prompts[name[-1]]
        if not args.execute:
            print(name, len(prompt.encode()), args.model, args.reasoning_effort, args.max_output)
            continue
        work = root/name
        print(name, 'begin', ledger.remaining, flush=True)
        try:
            reply = model.generate(args, conf, work, prompt, ledger.remaining, ledger)
            (work/'answer.json').write_text(reply)
            candidate = apply_edits(src, reply)
            if candidate == src:
                raise ValueError('Unchanged')
            (work/'candidate.py').write_text(candidate)
            status = sha(work/'candidate.py')
        except (RuntimeError, ValueError, SyntaxError, TypeError, subprocess.TimeoutExpired) as e:
            if not json.loads((work/'usage.json').read_text())['confirmed']:
                raise
            status = type(e).__name__
        (work/'status').write_text(status)
        print(name, status, ledger.used, flush=True)


if __name__ == '__main__':
    main()
