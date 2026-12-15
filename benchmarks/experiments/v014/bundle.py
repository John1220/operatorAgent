"""Build a deterministic standalone example from the frozen v0.13 inputs."""
import json
import sys
import zipfile
from pathlib import Path

from operator_agent.decide.workloads.bundle import SCHEMA, digest, replay


def build(path):
    root = Path(__file__).resolve().parents[3]
    docs = root/'docs/v013'
    kernels = root/'benchmarks/experiments/v013/kernels'
    data = {f.name: f.read_bytes() for f in (docs/'profile.json', docs/'swiglu/evidence.json',
                                           docs/'policy/trial.json', kernels/'candidate.py', kernels/'kernel.py')}
    manifest = dict(schema=SCHEMA, files={k: digest(v) for k, v in data.items()})
    data['manifest.json'] = json.dumps(manifest, sort_keys=True).encode()
    with zipfile.ZipFile(path, 'w') as out:
        for name, raw in sorted(data.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            out.writestr(info, raw)
    return replay(path)['bundle_sha256']


if __name__ == '__main__':
    print(build(sys.argv[1]))
