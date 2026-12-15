import json
from pathlib import Path

import pytest

from benchmarks.experiments.v014.installed import jobs
from operator_agent.app.workloads import swiglu_session
from operator_agent.app.cli import main
from operator_agent.decide.workloads.windows import noise, startup, window
from remote_scripts.qwen.cache import namespace
from remote_scripts.qwen.recipe import render


def test_namespace(tmp_path):
    metadata = dict(gpu='1', wheel='x', driver='a')
    old = namespace(tmp_path, metadata)
    assert old == namespace(tmp_path, dict(reversed(list(metadata.items()))))
    for key in metadata:
        assert old != namespace(tmp_path, {**metadata, key:'changed'})
    Path(old['CUDA_CACHE_PATH']).chmod(0o755)
    with pytest.raises(ValueError):
        namespace(tmp_path, metadata)


def test_private(tmp_path):
    link = tmp_path/'link'
    link.symlink_to(tmp_path)
    with pytest.raises(ValueError):
        namespace(link, {})


def test_cold_schedule():
    tasks = list(jobs('cold'))
    assert len(tasks) == 54 and tasks[::2] == tasks[1::2]
    assert len({item[2] for item in tasks}) == 27


@pytest.mark.parametrize('expr', ['g / u', 'bad(g)', 'sigmoid(g, u)', 'g[0]', 'g.attr', '0', 'g**2'])
def test_reject(expr):
    with pytest.raises(ValueError):
        render(dict(expr=expr,block=1024,warps=4))


def test_dsl_and_session(tmp_path, monkeypatch):
    recipe = dict(expr='bf16(g * sigmoid(g)) * u', block=1024, warps=4)
    assert 'tl.sigmoid(g)' in render(recipe)
    monkeypatch.setattr(swiglu_session, 'verify', lambda root, mode, spec: dict(ok=True, source='x'))
    sess = swiglu_session.Session(tmp_path)
    with pytest.raises(ValueError):
        sess.call('swiglu_verify', recipe)
    sess.call('swiglu_prepare', {})
    with pytest.raises(ValueError):
        sess.call('swiglu_final', dict(source='x'))
    for _ in range(2):
        sess.call('swiglu_verify', recipe)
    with pytest.raises(ValueError):
        sess.call('swiglu_verify', recipe)
    assert sess.call('swiglu_final', dict(source='x'))['closed']
    with pytest.raises(ValueError):
        sess.call('swiglu_verify', recipe)
    with pytest.raises(FileExistsError):
        swiglu_session.Session(tmp_path).call('swiglu_prepare', {})


def test_order_bias():
    rows = [dict(base=dict(decode=100), candidate=dict(decode=x)) for x in (100,101)*3]
    assert not noise(rows,'decode')['valid']


def test_missing(tmp_path,capsys):
    assert main(['model','windows','--root',str(tmp_path)]) == 2
    assert json.loads(capsys.readouterr().out)['outcome'] == 'insufficient_evidence'


def test_frozen_source():
    root = Path(__file__).resolve().parents[3]
    for name in ('candidate.py','kernel.py'):
        assert (root/'remote_scripts/qwen'/name).read_bytes() == (
            root/'benchmarks/experiments/v013/kernels'/name).read_bytes()


ARCHIVE = Path(__file__).resolve().parents[3]/'docs/v014/installed'


def test_installed_recompute():
    from operator_agent.decide.workloads.windows import report
    result = report(ARCHIVE)
    assert result == json.loads((ARCHIVE/'summary.json').read_bytes())['lengths']
    assert [n for n,t in result.items() if t['performance_confirmed']] == ['1024']
    assert result['1024']['cold']['empty']['break_even_requests'] == 43
    assert result['4096']['cold']['reuse']['break_even_requests'] is None
    assert 'prefill_regression' in result['128']['windows'][1]['flags']
    assert result['4096']['windows'][1]['phases']['decode']['noise']['band'] < 0.5
    assert 'decode_noise' in result['4096']['windows'][1]['flags']


@pytest.mark.parametrize('damage', ['cache','missing','negative','token','jit'])
def test_cold_reject(damage):
    rows = list(map(json.loads,(ARCHIVE/'cold/results.jsonl').read_text().splitlines()))[:18]
    if damage == 'cache':
        rows[3]['before'] = 0
    elif damage == 'missing':
        rows.pop()
    elif damage == 'negative':
        rows[4]['pack_ms'] = -1
    elif damage == 'token':
        rows[4]['first']['token'] = 'a'*64
    else:
        rows[4]['jit_ms'] = []
    with pytest.raises(ValueError):
        startup(rows,128)


@pytest.mark.parametrize('damage', ['order','nan','repeat','token','total'])
def test_window_reject(damage):
    run = json.loads((ARCHIVE/'w1/results.jsonl').read_bytes())
    data = run['results']['1024']
    if damage == 'order':
        data['bc'].reverse()
    elif damage == 'nan':
        data['aa'][0][1]['X']['decode'] = float('nan')
    elif damage == 'repeat':
        data['aa'][0].pop()
    elif damage == 'token':
        data['bc'][0][0]['C']['token'] = 'b'*64
    else:
        data['abc'][0]['A']['total'] = 1
    with pytest.raises(ValueError):
        window(data, run['policy']['routes']['1024'], True)


@pytest.mark.parametrize('version, expected', [('False 2.14.0+cu130', False), ('True 2.11.0+cu130',False),
                                              ('True 2.14.0+cu130', True)])
def test_installed_runtime_pin(monkeypatch, version, expected):
    from operator_agent.execute.remote_executor import SSHExecutor
    executor = SSHExecutor(host='h20', work_dir='/data/private')
    monkeypatch.setenv('OPERATOR_AGENT_INSTALLED_PY312', '1')
    commands = []
    monkeypatch.setattr(executor, '_ssh_exec', lambda cmd: commands.append(cmd) or version)
    if expected:
        assert executor._setup_uv_env()
        assert executor._verified_python == '.venv/bin/python'
    else:
        with pytest.raises(RuntimeError):
            executor._setup_uv_env()
        assert not executor._uv_setup
    assert len(commands) == 1 and '.venv/bin/python -I' in commands[0]
