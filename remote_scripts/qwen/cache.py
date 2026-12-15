"""Prepare a private cache namespace before importing the GPU runtime."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import stat
import sys


def namespace(root, identity):
    root = Path(root).absolute()
    raw = json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    key = hashlib.sha256(raw).hexdigest()
    slot = root/key
    for path in (root, slot, slot/'triton', slot/'cuda'):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Require private user-owned cache directory')
    return dict(TRITON_CACHE_DIR=str(slot/'triton'), CUDA_CACHE_PATH=str(slot/'cuda'))


def configure(root, gpu, driver, plan, wheel):
    if 'torch' in sys.modules or 'triton' in sys.modules:
        raise RuntimeError('Configure before importing the GPU stack')
    versions = {k: importlib.metadata.version(k) for k in ('torch','triton','transformers')}
    identity = dict(gpu=gpu, driver=driver, plan=plan, wheel=wheel, packages=versions,
                    python=sys.version, platform=os.uname().machine)
    env = namespace(root, identity)
    os.environ.update(env)
    return env


def main():
    import subprocess
    plan = json.loads(Path('plan.json').read_bytes())
    driver = subprocess.check_output(['nvidia-smi', '-i', 'GPU-'+plan['gpu'],
                                     '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    with next(Path('..').glob('*.whl')).open('rb') as stream:
        wheel = hashlib.file_digest(stream, 'sha256').hexdigest()
    configure(sys.argv[1], plan['gpu'], driver, plan, wheel)
    from .run import main as collect
    collect(*sys.argv[2:])


if __name__ == '__main__':
    main()
