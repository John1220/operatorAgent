"""Capture a separate prompt in a native process before importing the candidate."""
import json
import os
import sys
from pathlib import Path

import torch

import rmsnorm


if __name__ == '__main__':
    Path('holdout').mkdir(exist_ok=False)
    os.chdir('holdout')
    torch.set_num_threads(1)
    with torch.inference_mode():
        manifest = rmsnorm.capture(sys.argv[1], holdout=int(sys.argv[2]))
    Path('capture.json').write_text(json.dumps(manifest, indent=2))
