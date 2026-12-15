"""Reproduce an old sealed candidate under the extended Qwen contract."""
import hashlib
import json
import uuid

from operator_agent.app import hitl_tools
from operator_agent.execute.backend_ownership import owned_worker_scope


def reproduce(session, run, args):
    receipt = json.loads((session/'dsh-evidence.json').read_bytes())
    source = (session/'candidate.py').read_bytes()
    if (receipt.get('error') or receipt.get('gpu_uuid') != args.gpu_uuid
            or receipt['final']['source_hash'] != hashlib.sha256(source).hexdigest()):
        raise ValueError('Expected a sealed candidate on the same GPU')
    owner = uuid.uuid4().hex
    directory = run/'owned-worker'/owner
    directory.mkdir(parents=True)
    with owned_worker_scope(directory, owner):
        result = hitl_tools.verify(run, source.decode(), backend='ssh', host=args.host,
                                   work_dir=args.work_dir, timeout=480, persistent=True,
                                   stop_after='L3', candidate_origin='outer')
    evidence = json.loads((run/'verify-1/result.json').read_bytes())
    cases = next((v.get('metrics', {}).get('correctness', {}).get('cases', [])
                  for v in evidence['verdicts'] if v['level'] == 'L2'), [])
    if (result.get('levels', {}).get('L1') is not True or result['levels'].get('L2') is not False
            or not any(c['case_id'].startswith('model.layers.') and c.get('metrics', {}).get('bad_elements')
                       for c in cases)):
        raise ValueError('No numerical regression reproduced')
    return source.decode()
