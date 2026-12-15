"""Offline model replay. Read a fixed set of data members without extracting or importing code."""
import hashlib
import io
import json
import zipfile
from pathlib import Path

from .qwen import decide, plan
from .ranking import summarize

SCHEMA = 'operator-agent.qwen3-replay.v1'
FILES = {'profile.json', 'evidence.json', 'trial.json', 'candidate.py', 'kernel.py'}
LIMIT = 16 * 1024 * 1024


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError('Duplicate JSON key')
    return data


def _read(path, expected):
    with Path(path).open('rb') as src:
        raw = src.read(LIMIT+1)
    sha = digest(raw)
    if len(raw) > LIMIT or expected is not None and sha != expected:
        raise ValueError('Bundle size or digest mismatch')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        if len(names) != len(FILES)+1 or set(names) != FILES | {'manifest.json'}:
            raise ValueError('Missing, duplicate or unexpected member')
        if sum(f.file_size for f in archive.infolist()) > LIMIT:
            raise ValueError('Oversized members')
        if any(f.compress_type != zipfile.ZIP_STORED or f.flag_bits & 1 for f in archive.infolist()):
            raise ValueError('Expected uncompressed, unencrypted bundle')
        manifest = json.loads(archive.read('manifest.json'), object_pairs_hook=_unique)
        data = {k: archive.read(k) for k in FILES}
    hashes = {k: digest(v) for k, v in data.items()}
    if manifest != dict(schema=SCHEMA, files=hashes):
        raise ValueError('Manifest or member digest mismatch')
    return sha, hashes, {k: json.loads(v, object_pairs_hook=_unique)
                         for k, v in data.items() if k.endswith('.json')}


def replay(path, expected=None):
    try:
        sha, hashes, files = _read(path, expected)
        profile, evidence, trial = (files[k] for k in ('profile.json', 'evidence.json', 'trial.json'))
        ranking = summarize(profile)
        policy = plan(ranking, evidence)
        if (profile['uuid'] != policy['gpu'] or profile['source_hash'] != policy['rms_sha']
                or hashes['candidate.py'] != policy['rms_sha'] or hashes['kernel.py'] != policy['source_hash']
                or not profile['torch'] == evidence['model']['torch'] == trial['torch']):
            raise ValueError('Source, device or runtime mismatch')
        decision = decide(policy, trial)
        outcomes = {k: 'adopt_candidate' if route else 'keep_reference'
                    for k, route in decision['routes'].items()}
        result = dict(ok=True, schema=SCHEMA, bundle_sha256=sha, ranking=ranking,
                      plan=policy, decision=decision, outcomes=outcomes)
        json.dumps(result, allow_nan=False)
        return result
    except (OSError, zipfile.BadZipFile, KeyError, TypeError, AttributeError, ArithmeticError,
            IndexError, RecursionError, RuntimeError) as exc:
        raise ValueError(f'Invalid model replay material: {exc}') from exc
