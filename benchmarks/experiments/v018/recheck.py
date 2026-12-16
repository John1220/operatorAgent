"""Blind H20 L2 check for P2 Attention with the smaller suite or missing device evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .p1 import PLUGIN, ROOT, inputs, read, require
from .results import evidence, score
from .study import policy, setup


def worker(work):
    from operator_agent.app import hitl_tools
    from operator_agent.app.tool_calls import ToolCall
    from time import sleep
    run = work/'run'
    hitl_tools.prepare(inputs('attention')[0], run, host_budget=read(work/'meta.json')['budget'])
    call = ToolCall('operator_verify', dict(run_dir=str(run), code=(work/'candidate.py').read_text(),
                    candidate_origin='outer', verification_purpose='explore', backend='ssh', host='h20',
                    work_dir=(work/'remote').read_text(), persistent=True, timeout=480, stop_after='L2'))
    while (reply := call.poll()) is None:
        sleep(.15)
    print(str(reply['content'][0]['text'])[:160], flush=True)


def check_candidate(work, src, session, last, gpu):
    if gpu is not None and not (work/'run').exists():
        budget = policy()
        _, uuid, env, runtime = setup(work, 'attention', session['mode'], budget, gpu)
        (work/'meta.json').write_text(json.dumps(dict(budget=budget, gpu=uuid,
            tool_version=read(PLUGIN/'manifest.json')['tool_version'])))
        (work/'candidate.py').write_bytes((src/'run'/f"verify-{last['verification_round']}"/'candidate.py').read_bytes())
        subprocess.run([sys.executable, '-m', 'benchmarks.experiments.v018.recheck', '--worker', str(work)],
                       cwd=runtime['PYTHONPATH'], env={**env, **runtime, 'PYTHONPATH':runtime['PYTHONPATH']+os.pathsep+str(ROOT)},
                       check=True, stdout=sys.stderr)
    meta = read(work/'meta.json')
    result = evidence(work/'run', meta)
    item, = result['rounds']
    require(item['source'] == last['source'] and result['suite_size'] == 9 and not item['cache'],
            'Mismatched recheck')
    return dict(gpu=meta['gpu'], delivered=session['final'], check=item, contract=result['contract'])


def recheck(root, gpu, *, completed_only=False, alternate_gpu=None):
    results = {}
    model_args = {}
    config = read(root/'setup.json') if (root/'setup.json').is_file() else {}
    if config.get('tool_version') in (35, 36):
        from .natural35 import MODEL, PROVIDER
        require((config['provider'], config['model'], config['effort']) == (PROVIDER, MODEL, 'low'),
                'Unexpected provider for Tokens Anywhere recheck')
        model_args = dict(provider=PROVIDER, model_id=MODEL)
    for src in sorted((root/'p2/attention').glob('[12]-*')):
        if completed_only and not (src/'meta.json').is_file():
            continue
        session = score(src, 'attention', 2, **model_args)
        completed = [r for r in session['rounds'] if r['status'] == 'completed']
        if not completed:
            continue
        work = root/'recheck'/src.name
        last = completed[-1]
        if session.get('suite_size') == 9 and not (
                config.get('tool_version') == 36 and last.get('kind') == 'no_device'):
            continue
        result = check_candidate(work, src, session, last, gpu)
        # Keep a failed infrastructure attempt intact. A recorded test failure
        # on an actual device is a result, never a reason to repeat the check.
        if result['check']['kind'] == 'no_device':
            failed = result
            result = check_candidate(work/'retry', src, session, last, gpu)
            require(result['contract'] == failed['contract'], 'Recheck contract changed')
            result['prior_no_device'] = failed
            # A second missing device on the same card requires an explicit
            # move. Preserve both receipts and never repeat a real verdict.
            if (result['check']['kind'] == 'no_device' and config.get('tool_version') == 36
                    and (alternate_gpu is not None or (work/'alternate/run').exists())):
                prior = result
                result = check_candidate(work/'alternate', src, session, last, alternate_gpu)
                require(result['contract'] == prior['contract'] and result['gpu'] != prior['gpu'],
                        'Alternate recheck must keep the suite and change the card')
                result['prior_no_device'] = prior
        require(result['check']['device'], 'Recheck missing device evidence')
        results[src.name] = result
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--execute-gpu', type=int)
    p.add_argument('--alternate-gpu', type=int, help='Only for two missing device receipts on contract 36.')
    p.add_argument('--completed-only', action='store_true',
                   help='Allow a separate H20 to recheck finished sessions during the crossover.')
    p.add_argument('--worker', action='store_true')
    a = p.parse_args()
    if a.worker:
        worker(a.root.resolve())
    else:
        print(json.dumps(recheck(a.root.resolve(), a.execute_gpu, completed_only=a.completed_only,
                                 alternate_gpu=a.alternate_gpu), indent=2))
