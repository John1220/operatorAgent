"""Fresh H20 runs and offline verification of the sealed L2 evidence."""
import io
import json
import os
import re
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from benchmarks.experiments.v014.audit import final_source, require, task_state, verified_candidate
from benchmarks.experiments.v08.failure_replay import _case_rows, _compile_failure, _matches
from benchmarks.kernelbench import remote
from benchmarks.kernelbench.run import ROOT
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import FrozenContract, freeze_from_task
from operator_agent.core.run_contract import code_hash, digest
from operator_agent.decide.reference_contract import registered_reference
from operator_agent.execute import gpu_lease

DEV = ('fused_ln_compile_20261118', 'fused_ln_tail_20261118')
HOLDOUT = ('matmul_strided_20261107', 'attention_causal_20261109')


def archived_task(declaration):
    """Reproduce the v0.17 eight-case fixture, never a new operator_prepare."""
    task = build_task(declaration)
    if task.source.kernel_type == 'attention':
        from operator_agent.decide.correctness_profiles import restore_legacy_attention
        restore_legacy_attention(task)
    return task


@dataclass(frozen=True)
class Fixture:
    name: str
    case: dict
    source: str
    contract: FrozenContract

    @classmethod
    def load(cls, name):
        require(name in DEV + HOLDOUT, 'Unknown regression')
        path = ROOT/'benchmarks/repro'/name
        case = json.loads((path/'case.json').read_text())
        source = (path/'candidate.py').read_bytes().decode()
        key = 'OPERATOR_AGENT_INSTALLED_PY312'
        prior = os.environ.get(key)
        try:
            os.environ[key] = '1'
            contract = freeze_from_task(archived_task(case['declaration']))
        finally:
            if prior is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prior
        ref = contract.reference_contract
        historical = contract
        if ref is not None:
            original = registered_reference(ref.profile)
            legacy = replace(ref.execution, native_libraries=original.execution.native_libraries)
            require(replace(ref, execution=legacy) == original, 'Non-runtime reference change')
            historical = replace(contract, reference_contract=original)
        require(historical.compute_hash() == case['contract_hash'] and
                code_hash(source) == case['origin']['source_hash'], 'Frozen fixture drift')
        return cls(name, case, source, contract)

    def manifest(self):
        return dict(name=self.name, archived_contract=self.case['contract_hash'],
                    source=code_hash(self.source), contract=self.contract.hash,
                    suite=self.contract.correctness_suite.digest())


def feedback(receipt):
    """Only measured observations are permitted in the prompt."""
    failure = _compile_failure(receipt)
    if failure:
        return {'compile': {k: failure[k] for k in ('producer', 'line', 'column')}}
    rows = _case_rows(receipt)
    failed = [r for r in rows if r['verdict'] == 'failed']
    keys = ('max_error', 'matched_ratio', 'first_bad_index', 'bad_elements', 'compared_elements')
    return dict(total=len(rows), failed=len(failed),
                examples=[dict(case=r['case_id'], **{k: r['metrics'].get(k) for k in keys})
                          for r in failed[:8]],
                controls=[r['case_id'] for r in rows if r['verdict'] == 'passed'][:4])


def inspect_run(work, fixture, source, *, seed=False):
    job = json.loads((work/'job.json').read_bytes())
    require(job['seed'] is seed and job['source'] == source and job['source_hash'] == code_hash(source)
            and job['contract'] == fixture.contract.hash and job['declaration'] == fixture.case['declaration'],
            'Job mismatch')
    run = work/'run'
    records = task_state(run)['records']
    purposes = [r['purpose'] for r in records]
    require(purposes in (['explore'], ['explore', 'final']), 'Unexpected verification sequence')
    rounds = []
    suite = fixture.contract.correctness_suite
    expected_contract = digest(fixture.contract.as_dict())
    ids = sorted(c.case_id for c in suite.cases)
    for i, record in enumerate(records, 1):
        r = verified_candidate(run/f'verify-{i}'/'candidate.py')
        binding = r['binding']
        require(record['id'] == r['round'] == i and record['status'] == 'completed'
                and record['source_hash'] == r['source_hash'] == binding['source_hash'] == code_hash(source)
                and fixture.contract.hash == r['contract_hash'] == binding['contract_hash'] == r['contract']['hash']
                and digest(r['contract']['contract']) == expected_contract
                and r['environment'] == binding['environment'] and r['environment'].get('name') == 'NVIDIA H20'
                and r['environment'].get('device') == 'cuda' and r['backend'] == 'ssh'
                and binding['pinned_target']['host'] == 'h20'
                and binding['pinned_target']['gpu'] == job['gpu']
                and record['gpu_lease_key'] == 'h20|' + job['gpu']
                and r['stop_after'] == binding['stop_after'] == 'L2'
                and r['ok'] is True and r['evidence_complete'] is True, 'Verification drift')
        passed = r['levels'].get('L2') is True
        require(r['passed'] is passed and record['full_l2_passed'] is passed, 'Conflicting L2 verdict')
        rows = _case_rows(r)
        if 'L2' in r['levels']:
            checks = next(v for v in r['verdicts'] if v['level'] == 'L2')['metrics']['correctness']
            require(checks.get('suite_hash') == suite.digest()
                    and sorted(row['case_id'] for row in rows) == ids, 'Incorrect suite')
        if passed:
            require(r['levels']['L1'] is True
                    and all(row['verdict'] == 'passed' for row in rows), 'Incomplete L2')
        else:
            require(r['route']['counts_as_iteration'] is True, 'Inconclusive execution')
        rounds.append(dict(purpose=record['purpose'], passed=passed,
                           cases_passed=sum(row['verdict'] == 'passed' for row in rows)))
    if seed:
        observed = dict(levels=r['levels'], cases=_case_rows(r), compile_failure=_compile_failure(r),
                        contract_hash=r['contract_hash'], source_hash=r['source_hash'])
        ok, reason = _matches(dict(fixture.case, contract_hash=fixture.contract.hash), observed)
        require(len(rounds) == 1 and ok, 'Regression did not reproduce: ' + reason)
        return feedback(r)
    require(rounds[0]['passed'] == (len(rounds) == 2), 'Independent final required after L2')
    if passed:
        final_source(run)
    return dict(status='passed' if passed else 'failed', source=code_hash(source),
                rounds=rounds, evidence={} if passed else feedback(r))


def verify(work, fixture, source, *, seed=False, gpu_index=2):
    work.mkdir(mode=0o700, parents=True)
    directory, gpu = remote.setup('h20', work, gpu_index=gpu_index)
    job = dict(gpu=gpu, gpu_index=gpu_index, source=source, source_hash=code_hash(source), seed=seed,
               declaration=fixture.case['declaration'], contract=fixture.contract.hash)
    (work/'job.json').write_text(json.dumps(job))
    files = subprocess.check_output(['git', 'ls-files', '-z', 'operator_agent', 'remote_scripts'],
                                    cwd=ROOT).decode().split('\0')
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode='w:gz') as tar:
        for name in files:
            if name:
                tar.add(ROOT/name, arcname=name, recursive=False)
        tar.add(Path(__file__).with_name('h20_worker.py'), arcname='h20_worker.py')
        tar.add(work/'job.json', arcname='job.json')
    owner = uuid.uuid4().hex
    gpu_lease.acquire(work, owner=owner, tool='rsi', host='h20', gpu_uuid=gpu, deadline=time.time()+1800)
    cmd = f'cd {directory} && tar xzf - && .venv/bin/python3.12 -I h20_worker.py'
    with (work/'worker.log').open('w') as log:
        proc = subprocess.run(['ssh', '-o', 'ServerAliveInterval=5', 'h20', cmd], input=bundle.getvalue(), stdout=log,
                              stderr=subprocess.STDOUT, timeout=1600)
    if 0 <= proc.returncode < 255:
        gpu_lease.release(work, owner)
    proc.check_returncode()
    fetch_run(work)
    return inspect_run(work, fixture, source, seed=seed)


def fetch_run(work):
    """Fetch the original run after SSH loss without starting a second worker."""
    directory = (work/'remote').read_text().strip()
    require(re.fullmatch(r'/data3/operator-work/kb-[0-9a-f]{32}', directory)
            and not (work/'run').exists(), 'Invalid or already fetched run')
    archive = subprocess.check_output(['ssh', 'h20', f'cd {directory} && test ! -e run/gpu-lease.json '
                                       '&& test -f run/verify-1/complete.json && tar czf - run'], timeout=90)
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
        if any(not (m.isfile() or m.isdir()) or Path(m.name).parts[0] != 'run' or '..' in Path(m.name).parts
               for m in tar):
            raise ValueError('Unexpected run archive')
        tar.extractall(work, filter='data')
