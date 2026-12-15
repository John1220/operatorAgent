"""Generate an isolated optimization proposal from P4.2 host evidence only."""
import argparse
import json
from pathlib import Path

from benchmarks.kernelbench.run import Ledger, model
from .ablation import apply_edits
from .optimize import call, environment, read, sha, write

CAP = 53967
METRICS = ('sm_throughput_pct', 'tensor_active_pct', 'warps_pct', 'long_scoreboard_pct',
           'registers_per_thread', 'shared_memory_bytes_per_block', 'l2_read_bytes',
           'dram_read_bytes', 'occupancy_limit_blocks_per_sm')


def prompt(src, opt, perf, profile, previous=None):
    if opt['decision']['action'] != 'design_experiment':
        raise ValueError('Host did not recommend an experiment')
    row, = profile['launches']
    evidence = dict(bottleneck=opt['bottleneck'], hardware=profile['hardware'],
                    measured={k: perf[k] for k in ('median_time_ms','speedup_vs_baseline')},
                    ncu={k: row.get(k) for k in (*METRICS,'grid_blocks','block_threads','sm_count',
                                                 'local_store_sectors','local_load_sectors','l2_hit_pct')},
                    resource_limits=row['resource_limits_blocks_per_sm'])
    if previous:
        evidence['prior_attempt'] = previous
    return ('Optimize the H20 FP16 Triton MHA kernel below. Primary: contiguous B=1,H=16,S=4096,D=128, '
            'noncausal. Keep causal, arbitrary tail lengths, noncontiguous strides, exact ABI, FP32 accumulation, '
            'online softmax and tiled attention. Do not call other attention libraries. '
            'Pick ONE small high-impact change based on the evidence. '
            'Keep reasoning brief. Return ONLY JSON object with keys hypothesis (short string), '
            'change (short string), metric (one of '+','.join(METRICS)+'), direction (increase or decrease), '
            'edits (JSON array of exact substring pairs [["old","new"]], replace ALL sequentially). '
            'No markdown. No other keys. Counter changes need independent latency verification.\n'
            +json.dumps(evidence,separators=(',',':'))+'\n'+src)


def parse(src, reply):
    data = json.loads(reply.strip().removeprefix('`' * 3 + 'json').removesuffix('`' * 3))
    if (not isinstance(data, dict) or data.get('metric') not in METRICS
            or data.get('direction') not in ('increase','decrease')
            or any(not isinstance(data.get(k),str) or not 0 < len(data[k].strip()) <= 1000
                   for k in ('hypothesis','change'))):
        raise ValueError('Invalid experiment')
    new = apply_edits(src, json.dumps(data['edits']))
    if new == src:
        raise ValueError('No change')
    return data, new


def propose(w, turn, parent, execute, retry=False):
    environment(w)
    step = w/f'turn{turn}'
    source = w/'base.py' if parent == 1 else w/'turn1/candidate.py'
    base = read(w/f'profile{parent}.json')
    if sha(source) != base['source_hash'] or not base['range_ok'] or base['decoy_seen']:
        raise ValueError('Unbound profile')
    ctx = call(w, 'context', backend='ssh', phase='optimize', verification_round=parent)['context']
    profile = call(w, 'context', backend='ssh', phase='profile_detail',
                   verification_round=parent, profile_id=base['profile_id'])['context']['profile']
    if not profile['reexport']['match'] or profile['source_hash'] != sha(source):
        raise ValueError('Invalid profile')
    previous = None
    if turn == 2:
        comparison = read(w/'turn1/comparison.json')
        old = read(w/'turn1/proposal.json')
        child = read(w/'profile2.json')
        if (not comparison['counters']['comparable'] or
                child['source_hash'] != sha(w/'turn1/candidate.py')):
            raise ValueError('Unbound prior experiment')
        previous = dict(change=old['change'], timing=comparison['l3'], counters=child['launches'][0],
                        revision=ctx['optimization']['decision'].get('revision'))

    text = prompt(source.read_text(), ctx['optimization'], ctx['feedback']['performance'], profile, previous)
    if retry:
        if turn != 2:
            raise ValueError('Only retry second proposal')
        text = ('Prior generation hit the output limit. Make a quick decision. '
                'Use a minimal exact edit, short hypothesis and change. Respond immediately.\n') + text
    print('prompt bytes', len(text.encode()), flush=True)
    if not execute:
        return
    args = argparse.Namespace(profile=Path.home()/'.dsh/profiles/desktop/cordis.patch.yml',
        provider='scnet', model='DeepSeek-V4.1-Flash-1017-Event', reasoning_effort='low', max_output=8192)
    remaining = CAP
    if turn == 2:
        usage = read(w/'turn1/usage.json')
        if not usage['confirmed']:
            raise ValueError('Missing usage')
        remaining -= usage['charged']
    if retry:
        failed = w/'turn2_truncated'
        usage = read(step/'usage.json')
        if (not usage['confirmed'] or usage['steps'][0]['outputTokens'] != args.max_output
                or (step/'answer.json').exists() or failed.exists()):
            raise ValueError('Expected one truncated generation')
        remaining -= usage['charged']
        step.rename(failed)
    ledger = Ledger(remaining, remaining)
    reply = model.generate(args, model.settings(args), step, text, ledger.remaining, ledger)
    (step/'answer.json').write_text(reply)
    data, candidate = parse(source.read_text(), reply)
    write(step/'proposal.json', data)
    (step/'candidate.py').write_text(candidate)
    print(data['metric'], data['direction'], 'charged', ledger.used)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--turn',type=int,choices=(1,2),default=1)
    p.add_argument('--parent',type=int,choices=(1,2),default=1)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--retry',action='store_true')
    a = p.parse_args()
    propose(a.root.resolve(), a.turn, a.parent, a.execute, a.retry)
