"""Remove only staged RMSNorm capture blobs created for this campaign."""
import argparse
from pathlib import Path
import re
import subprocess

from .p1 import read, require


def cleanup(work):
    directory = (work/'remote').read_text().strip()
    require(read(work/'setup.json')['declaration']['operator']=='rmsnorm'
            and re.fullmatch('/data3/operator-work/kb-[0-9a-f]{32}',directory),
            'Not a lab RMSNorm directory')
    script = """
import hashlib
from pathlib import Path
import re
folder = Path('storages')
assert not folder.is_symlink()
files = list(folder.glob('*.bin'))
for f in files:
    assert f.is_file() and not f.is_symlink() and re.fullmatch(r'[0-9a-f]{64}', f.stem)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==f.stem
for f in files:
    f.unlink()
if folder.exists():
    folder.rmdir()
print(len(files))
"""
    count = subprocess.check_output(['ssh','h20',f'cd {directory} && .venv/bin/python3.12 -'],
                                    input=script, text=True).strip()
    print(work, 'removed', int(count))
    (work/'cleanup.txt').write_text(count+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--execute', type=Path, nargs='+', required=True)
    for work in p.parse_args().execute:
        cleanup(work)
