"""An installed controller needs only the bundle to recompute the historical decision."""
import json
import zipfile
from pathlib import Path

import pytest

from benchmarks.experiments.v014.bundle import build
from operator_agent.app.cli import main
from operator_agent.decide.workloads.bundle import digest, replay

DOC = Path(__file__).resolve().parents[3]/'docs/v013'


def test_replay_from_empty_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sha = build('sample.zip')
    assert build('second.zip') == sha
    assert main(['model', 'replay', '--bundle', 'sample.zip', '--sha256', sha]) == 0
    result = json.loads(capsys.readouterr().out)
    for key, path in [('ranking', 'ranking'), ('plan', 'policy/plan'), ('decision', 'policy/decision')]:
        assert result[key] == json.loads((DOC/(path+'.json')).read_bytes())
    assert set(result['outcomes'].values()) == {'adopt_candidate'}
    with pytest.raises(ValueError):
        replay('sample.zip', '0'*64)


@pytest.mark.parametrize('damage', ['source', 'holdout', 'gpu', 'order', 'torch', 'extra', 'checksum', 'bad_zip'])
def test_fail_closed_even_after_manifest_update(tmp_path, capsys, damage):
    path = tmp_path/'sample.zip'
    build(path)
    with zipfile.ZipFile(path) as z:
        files = {k: z.read(k) for k in z.namelist()}
    manifest = json.loads(files.pop('manifest.json'))
    trial = json.loads(files['trial.json'])
    if damage == 'source':
        files['kernel.py'] = b'raise RuntimeError()'
    elif damage == 'holdout':
        data = json.loads(files['evidence.json'])
        data['captures'].pop('1792-decode.pt')
        files['evidence.json'] = json.dumps(data).encode()
    elif damage in ('gpu', 'torch'):
        trial[damage] = 'wrong'
    elif damage == 'order':
        trial['lengths']['1024']['pairs'].reverse()
    elif damage == 'extra':
        files['decision.json'] = b'{}'
    files['trial.json'] = json.dumps(trial).encode()
    manifest['files'] = {k: digest(v) for k, v in files.items()}
    if damage == 'checksum':
        files['profile.json'] += b' '
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('manifest.json', json.dumps(manifest))
        for name, data in files.items():
            z.writestr(name, data)
    if damage == 'bad_zip':
        path.write_bytes(b'bad')
    assert main(['model', 'replay', '--bundle', str(path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result['outcome'] == 'insufficient_evidence'
    assert 'decision' not in result
