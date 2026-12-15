"""FP16 tiled Attention prefill pilot. Local contract preflight unless --execute."""
import argparse
import json
import os
from pathlib import Path

from benchmarks.kernelbench import model, remote
from benchmarks.kernelbench.run import ROOT, Ledger, call, develop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--token-budget', type=int, default=0)
    args = parser.parse_args()
    args.provider = 'scnet'
    args.model = 'DeepSeek-V4.1-Flash-1017-Event'
    args.reasoning_effort = 'low'
    args.profile = Path.home()/'.dsh/profiles/desktop/cordis.patch.yml'
    args.max_output = 32768
    args.max_repairs = 0
    if args.execute and args.token_budget < args.max_output + 1024:
        parser.error('Insufficient pilot budget')
    work = args.output.resolve()
    work.mkdir(mode=0o700, parents=True)
    os.environ.update(OPERATOR_AGENT_WORKFLOW='host', OPERATOR_AGENT_OUTPUT_DIR=str(work/'output'),
                      OPERATOR_AGENT_KERNEL_DB=str(work/'kernel_db.jsonl'),
                      OPERATOR_AGENT_FAILURE_DB=str(work/'failure_db.jsonl'))
    declaration = json.loads((ROOT/'benchmarks/experiments/v011/attention.json').read_text())
    call(work, 'prepare', **declaration, required_caps=['real_device'],
         host_budget=dict(wall_clock_s=1500, max_verifications=2, max_model_calls=1,
                          max_output_tokens_per_call=args.max_output,
                          total_output_token_reservations=args.max_output))
    ctx = call(work, 'context', phase='generate', backend='ssh')['context']['authoritative']
    print(ctx['interface']['signature'], flush=True)
    if not args.execute:
        return
    prompt = """Return ONLY standalone Python Triton source, no markdown. Keep reasoning brief.
Implement FlashAttention-style FP16 forward MHA prefill on H20. Q,K,V shape [1,16,S,128].
S up to 4096 including 1000. Handle noncontiguous strides. Scale QK by 1/sqrt(128).
Use tiled QK and online stable softmax with FP32 running statistics and output accumulator.
Mask invalid keys and causal future keys before normalization. Return same shape FP16.
No full S by S allocations, library attention, historical solutions or tools.
""" + json.dumps(ctx, ensure_ascii=False)
    ledger = Ledger(args.token_budget, args.token_budget)
    source = model.generate(args, model.settings(args), work/'call-0', prompt, ledger.remaining, ledger)
    (work/'generated.py').write_text(source)
    directory, gpu = remote.setup('h20', work)
    (work/'remote').write_text(directory)

    def verify(**params):
        return call(work, 'verify', backend='ssh', host='h20', work_dir=directory,
                    persistent=True, timeout=480, candidate_origin='outer', **params)

    outcome = develop(work, args, prompt, lambda *_: source, verify)
    outcome.update(tokens=ledger.used, gpu=gpu)
    (work/'summary.json').write_text(json.dumps(outcome, indent=2))
    print(outcome)


if __name__ == '__main__':
    main()
