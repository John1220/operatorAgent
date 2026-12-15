"""Three-way comparison on the real model: native / manual fused / Agent candidate.

Drives `compare_rms.py` on the card with the sealed candidate from a DSH session.
The session directory must hold `dsh-evidence.json` (with `final.source_hash`) and
`candidate.py`; the captured activations (`capture.json`, `prefill.pt`, `decode.pt`)
must be reachable on the card, or given as a local directory to upload.
"""
import argparse
import hashlib
import json
import shlex
import subprocess
import time
import uuid
from pathlib import Path

from operator_agent.execute import gpu_lease


def experiment_candidate(run, parent, gpu_uuid):
    """Only admit a verified 4-to-1 warp change of this exact sealed parent."""
    from operator_agent.app.host_workflow import _verification_materials
    from operator_agent.app.hitl_tools import _require_full_l2
    from operator_agent.core.contract import load_dict
    recorded = json.loads((run/'contract.json').read_bytes())
    contract = load_dict(recorded['contract'])
    if contract.hash != recorded['hash']:
        raise ValueError('Experiment contract mismatch')
    if parent.count(b'num_warps=4') != 1:
        raise ValueError('Unexpected parent source')
    for number, expected in enumerate((parent, parent.replace(b'num_warps=4', b'num_warps=1')), 1):
        source, result, directory = _verification_materials(run, contract, 'ssh', number)
        _require_full_l2(result, contract, number)
        metrics, = [v['metrics'] for v in result['verdicts'] if v['level'] == 'L3']
        if (result['round'] != number or source.encode() != expected or not result['levels'].get('L3')
                or metrics['timing_receipt']['calibration_identity']['runtime']['gpu_uuid'] != gpu_uuid):
            raise ValueError('Experiment source, GPU or verification mismatch')
    return directory/'candidate.py', result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True, type=Path,
                        help='DSH session directory with dsh-evidence.json and candidate.py')
    parser.add_argument('--experiment-run', type=Path, help='Evaluate a verified one-warp child of the sealed session')
    parser.add_argument('--output', type=Path, help='where to write abc.json (default: the session dir)')
    parser.add_argument('--captures', type=Path, help='local directory with capture.json/prefill.pt/decode.pt')
    parser.add_argument('--remote', default='/data3/operator-work/qwen-rms')
    parser.add_argument('--host', default='h20')
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--model', required=True, help='model directory on the card')
    parser.add_argument('--python', default='/data/miniconda3/envs/sv_service/bin/python')
    parser.add_argument('--prior-holdout', help='Remote directory of the previous split, now regression data')
    parser.add_argument('--lease-dir', default='debug/v012')
    args = parser.parse_args()

    from operator_agent.core import tolerance
    from benchmarks.experiments.v012.numeric_gate import trajectory_gate
    session = args.session.resolve()
    output = (args.output or args.experiment_run or session).resolve()
    output.mkdir(parents=True, exist_ok=True)
    candidate = session/'candidate.py'
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    receipt = json.loads((session/'dsh-evidence.json').read_bytes())
    if receipt.get('error'):
        raise SystemExit('the session did not finish: ' + str(receipt['error']))
    if receipt['final']['source_hash'] != digest:
        raise SystemExit('candidate does not match the sealed final source')
    if receipt['gpu_uuid'] != args.gpu_uuid:
        raise SystemExit('the session ran on another GPU')

    frozen = {}
    extended = receipt.get('workload') == 'qwen3-rmsnorm-bf16-v3'
    if args.experiment_run and not extended:
        parser.error('--experiment-run requires a v3 parent session')
    if extended and not args.prior_holdout:
        parser.error('v3 requires --prior-holdout from the v2 evaluation')
    if extended or receipt.get('workload') == 'qwen3-rmsnorm-bf16-v2':
        from operator_agent.decide.bench_cases import QWEN_REGRESSIONS, QWEN_REGRESSIONS_V3
        samples = QWEN_REGRESSIONS_V3 if extended else QWEN_REGRESSIONS
        run = session/'session/run'
        result = json.loads((run/f"verify-{receipt['final']['round']}"/'result.json').read_bytes())
        if result['source_hash'] != digest or not result['levels'].get('L2'):
            raise ValueError('Missing L2 evidence for the sealed candidate')
        cases = result['contract']['contract']['correctness_suite']['cases']
        frozen = {c['case_id']: c['inputs']['capture_sha256'] for c in cases
                  if c['case_id'] in samples}
        if frozen.keys() != samples.keys():
            raise ValueError('Incomplete regression contract')
    if args.experiment_run:
        candidate, child = experiment_candidate(args.experiment_run.resolve(), candidate.read_bytes(), args.gpu_uuid)
        if child['contract_hash'] != result['contract_hash']:
            raise ValueError('Use the single-request experiment with the original model contract')
        digest = child['source_hash']
    owner = uuid.uuid4().hex
    gpu_lease.acquire(Path(args.lease_dir), owner=owner, tool='qwen_three_way', host=args.host,
                       gpu_uuid=args.gpu_uuid, deadline=time.time() + 900)
    try:
        # Never reuse candidate modules, reports or holdout files from a previous run.
        base = args.remote.rstrip('/')
        remote = f'{base}/eval-{owner}'
        files = ('capture.json', 'prefill.pt', 'decode.pt')
        if args.captures and not all((args.captures/name).is_file() for name in files):
            raise ValueError('Incomplete regression captures')
        subprocess.run(['ssh', args.host, f'mkdir -p {shlex.quote(remote)}'], check=True)
        subprocess.run(['scp', '-q', candidate, tolerance.__file__, *Path(__file__).resolve().parent.glob('*.py'),
                        f'{args.host}:{remote}/'], check=True)
        if args.captures:
            subprocess.run(['scp', '-q', *[str(args.captures/name) for name in files],
                            f'{args.host}:{remote}/'], check=True)
        else:
            subprocess.run(['ssh', args.host, 'ln -s ' + shlex.join([f'../{f}' for f in files])
                            + ' ' + shlex.quote(remote + '/')], check=True)
        if extended:
            subprocess.run(['ssh', args.host, 'ln -s ' + shlex.join(
                [args.prior_holdout, remote + '/prior'])], check=True)
        prefix = shlex.join(['env', f'CUDA_VISIBLE_DEVICES={args.gpu_uuid}', 'HF_HUB_OFFLINE=1',
                             'TOKENIZERS_PARALLELISM=false', args.python, '-u'])
        model = shlex.quote(args.model)
        subprocess.run(['ssh', args.host,
                        f'cd {shlex.quote(remote)} && {prefix} fresh_capture.py {model} {1792 if extended else 1536} && '
                        f'{prefix} compare_rms.py --digest {digest} --model {model} '
                        f'--regressions {shlex.quote(json.dumps(frozen))}'],
                       timeout=1800, check=True)
        subprocess.run(['scp', '-q', f'{args.host}:{remote}/abc.json', str(output/'abc.partial.json')], check=True)
        if extended:
            subprocess.run(['ssh', args.host, f'cd {shlex.quote(remote)} && '
                            f'{prefix} trace_decode.py {model} {digest}'], timeout=600, check=True)
            subprocess.run(['scp', '-q', f'{args.host}:{remote}/trace.json', str(output)], check=True)
    finally:
        gpu_lease.release(Path(args.lease_dir), owner)
    temp = output/'abc.partial.json'
    report = json.loads(temp.read_bytes())
    if report['source_hash'] != digest:
        raise ValueError('Comparison source mismatch')
    if extended:
        trace = json.loads((output/'trace.json').read_bytes())
        report['trajectory_gate'] = trajectory_gate(trace, digest)
        report['numeric_gate'] = report['numeric_gate'] is True and report['trajectory_gate']
    report['holdout_directory'] = remote + '/holdout'
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(output/'abc.json')
    if report.get('numeric_gate') is not True:
        raise SystemExit('Qwen numeric gate failed. See abc.json')
    print(json.dumps(dict(ok=True, digest=digest, out=str(output/'abc.json'))))


if __name__ == '__main__':
    main()
