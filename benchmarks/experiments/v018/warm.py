"""Pre-materialize public synthetic H20 inputs before the runner's first RPC.

Only immutable input bytes enter the per-process cache. Client manifests,
SHA-256 matching, missing uploads, commit, decoding, candidate execution,
fresh L2 and the independent final remain on the original protocol.
"""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

from .p1 import ROOT, SSHExecutor, inputs, remote, require, sha

PRELOAD = '''
# Benchmark-only, never shares outputs or session state between runs.
from operator_agent.decide.bench_cases import BenchmarkCase
from operator_agent.decide.correctness import CorrectnessCase
from session_inputs import prepare_inputs
def warm_inputs(cache):
    import hashlib
    with open(os.path.join(_HERE, 'specs.json')) as f:
        specs = json.load(f)
    total = 0
    for cls, rows in ((BenchmarkCase, specs['primary']), (CorrectnessCase, specs['suite'])):
        for row in rows:
            packed = prepare_inputs(cls.from_dict(row).materialize())
            for raw in getattr(packed, 'raw_storages', ()):
                key = hashlib.sha256(raw).hexdigest()
                if key not in cache.blobs and total+len(raw) <= cache.capacity:
                    cache.blobs[key] = raw
                    total += len(raw)
warm_inputs(_INPUTS)
'''


CAPTURE = '''
from pathlib import Path
import hashlib
for path in (Path(_HERE)/'storages').glob('*.bin'):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.stem:
        raise RuntimeError('Capture changed')
    _INPUTS.blobs[path.stem] = raw
'''


def capture_files(archive):
    from unittest.mock import patch
    from operator_agent.app.hitl_tools import build_task
    from operator_agent.core.contract import freeze_from_task
    from operator_agent.decide.session_inputs import prepare_inputs
    from .p4 import fixture
    seen = set()
    with patch.dict(os.environ, OPERATOR_AGENT_QWEN_CASES=str(ROOT/'debug/v012/repair-cases')):
        contract = freeze_from_task(build_task(fixture('rmsnorm')[0]))
        for case in (*contract.cases, *contract.correctness_suite.cases):
            packed = prepare_inputs(case.materialize())
            for ref, raw in zip(packed.get('storages', []), getattr(packed, 'raw_storages', ())):
                key = ref['sha256']
                if key not in seen:
                    entry = tarfile.TarInfo('storages/'+key+'.bin')
                    entry.mode = 0o600
                    entry.size = len(raw)
                    archive.addfile(entry, io.BytesIO(raw))
                    seen.add(key)


def deploy_warm(work, gpu_index, *, captured=False):
    from operator_agent.app.hitl_tools import build_task
    from operator_agent.core.contract import freeze_from_task
    tree = work.parent/('.runtime-'+work.name)
    tree.mkdir(mode=0o700)
    for target in ('operator_agent', 'remote_scripts'):
        shutil.copytree(ROOT/target, tree/target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    server = tree/'remote_scripts/runner_server.py'
    marker = '_INPUTS = SessionInputs()'
    source = server.read_text()
    require(source.count(marker) == 1, 'Runner changed')
    server.write_text(source.replace(marker, marker+(CAPTURE if captured else PRELOAD)))
    directory, gpu = remote.setup('h20', work, gpu_index=gpu_index)
    contract = freeze_from_task(build_task(inputs('attention')[0])).as_dict()
    specs = dict(primary=contract['cases'], suite=contract['correctness_suite']['cases'])
    (tree/'specs.json').write_text(json.dumps(specs))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        for src, dst in SSHExecutor(host='h20')._remote_files():
            archive.add(tree/Path(src).relative_to(ROOT), arcname=Path(dst).name)
        archive.add(tree/'specs.json', arcname='specs.json')
        archive.add(tree/'operator_agent', arcname='operator_agent')
        if captured:
            capture_files(archive)
    (work/'runner.sha256').write_text(sha(server))
    subprocess.run(['ssh', 'h20', f'cd {directory} && tar xzf - && '
                    '.venv/bin/python3.12 -c "from operator_agent.decide.correctness import CorrectnessCase"'],
                   input=buf.getvalue(), check=True)
    return directory, gpu, tree
