"""Project H20 explore receipts through host MCP without calling a model."""
import argparse
import json
import os
from pathlib import Path

from benchmarks.kernelbench.run import call, sha


def project(work):
    receipt = json.loads((work/'run/verify-1/result.json').read_text())
    phase = 'optimize' if receipt['levels']['L2'] else 'repair'
    response = call(work, 'context', phase=phase, verification_round=1, backend='ssh')
    diagnosis = response['context']['diagnosis']
    bindings = diagnosis['bindings']
    if (bindings['source_hash'] != sha(work/'generated.py')
            or bindings['contract_hash'] != receipt['contract_hash']
            or response['model_calls'] != 0):
        raise ValueError('Unexpected context binding or model usage')
    c = next(v for v in receipt['verdicts'] if v['level'] == 'L2')['metrics']['correctness']
    return dict(phase=phase, levels=receipt['levels'], bindings=bindings,
                suite_hash=c['suite_hash'], case_count=len(c['cases']),
                failed=[r['case_id'] for r in c['cases'] if r['verdict'] == 'failed'],
                state=diagnosis['state'], reason=diagnosis['reason'],
                findings=[dict(kind=f['kind'], sites={s['role']: s['line'] for s in f['source_sites']},
                               observations=f['affected_observations'],
                               obligations=f['repair_obligations']) for f in diagnosis['findings']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', nargs='+', type=Path)
    args = parser.parse_args()
    os.environ['OPERATOR_AGENT_WORKFLOW'] = 'host'
    print(json.dumps([project(w.resolve()) for w in args.work], indent=2))
