import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from benchmarks.kernelbench.run import Ledger, develop, main


@pytest.mark.parametrize('changed', [True, False])
def test_first_l2_is_final_even_if_l3_failed(tmp_path, changed):
    actions = []
    prompts = []

    def propose(i, text):
        prompts.append(text)
        return f'code{i}'

    def verify(verification_purpose, **kw):
        actions.append(verification_purpose)
        if verification_purpose == 'explore':
            path = tmp_path/'run'/f'verify-{len(actions)}'/'candidate.py'
            path.parent.mkdir(parents=True)
            path.write_text(kw['code'])
        else:
            assert set(kw) == {'code_file'}
            assert Path(kw['code_file']).read_text() == 'code1'
        return dict(source_hash=hashlib.sha256(b'code0' if changed else b'code1').hexdigest(),
                    levels=dict(L2=len(actions)>1, L3=False), passed=False,
                    verdicts=[dict(message='tile coverage')])

    result = develop(tmp_path, SimpleNamespace(max_repairs=2), 'generate', propose, verify)
    assert result == dict(status='final_source_mismatch' if changed else 'verified', repairs=1)
    assert actions == ['explore', 'explore', 'final']
    assert 'tile coverage' in prompts[1] and 'code0' in prompts[1]


def test_duplicate_and_limit(tmp_path):
    def fail(**kwargs):
        assert kwargs['verification_purpose'] == 'explore'
        return dict(levels=dict(L2=False))

    args = SimpleNamespace(max_repairs=2)
    assert develop(tmp_path, args, '', lambda *_: 'same', fail)['status'] == 'duplicate'
    assert develop(tmp_path, args, '', lambda i, _: str(i), fail)['repairs'] == 2


def test_reserve_failed_calls_and_include_cache(tmp_path):
    ledger = Ledger(110, 100)
    (tmp_path/'request.json').write_text('{"bound": 50}')
    ledger.settle(tmp_path, [dict(phase='step_end', usage=dict(inputTokens=20,
        outputTokens=5, cacheReadTokens=15, totalTokens=40))])
    assert ledger.remaining == 60
    with pytest.raises(RuntimeError):
        ledger.settle(tmp_path, [])
    assert ledger.remaining == 10
    ledger.current = 0
    assert ledger.remaining == 20


def test_off_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr('sys.argv', ['run', '--output', str(tmp_path), '--reasoning-effort', 'off'])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


@pytest.mark.parametrize('protocol', ['completions', 'responses'])
def test_request_guard(tmp_path, protocol):
    gate = Path('benchmarks/kernelbench/gate.cjs').resolve()
    script = """
    const assert = require('node:assert/strict')
    let sent = 0
    global.fetch = async () => ++sent
    require(process.argv[1])
    const send = (effort, max_tokens) => fetch('mock', {body:JSON.stringify({
      model:'test', ...(process.env.PROTOCOL === 'responses'
        ? {reasoning:{effort}, max_output_tokens:max_tokens}
        : {reasoning_effort:effort, max_tokens})
    })})
    async function test(){
      await assert.rejects(send('off', 100))
      await assert.rejects(send('low', 2000))
      await assert.rejects(send('low', 950))
      assert.equal(sent,0)
      await send('low', 100)
      await assert.rejects(send('low', 100))
      assert.equal(sent,1)
    }
    test().catch(e => { console.error(e); process.exitCode = 1 })
    """
    subprocess.run(['node','-e',script,str(gate)], cwd=tmp_path, check=True,
                   env=dict(PROTOCOL=protocol, KB_MODEL='test', KB_OUTPUT='1000', KB_REMAINING='2000',
                            KB_EFFORT='low', PATH=os.environ['PATH']))
    assert json.loads((tmp_path/'request.json').read_text())['effort'] == 'low'


@pytest.mark.parametrize('usage', ['broken', {'totalTokens': 2, 'inputTokens': -1, 'outputTokens': 3}])
def test_corrupt_usage_reserves_remaining_when_bound_unreadable(tmp_path, usage):
    ledger = Ledger(200, 100)
    (tmp_path/'request.json').write_text('{')
    with pytest.raises(RuntimeError):
        ledger.settle(tmp_path, [dict(phase='step_end', usage=usage)])
    assert ledger.remaining == 0 and ledger.reserved == 100
