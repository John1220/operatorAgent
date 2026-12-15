from argparse import Namespace
import json

import pytest

from benchmarks.experiments.v016 import chain


def test_repair_applies_only_current_edit(tmp_path, monkeypatch):
    parent = tmp_path/'parent'
    parent.mkdir()
    src = parent/'generated.py'
    src.write_text('a = 1\n')
    report = dict(bindings=dict(source_hash=chain.sha(src)), failed=['f'], findings=[dict(kind='test')])
    monkeypatch.setattr(chain, 'project', lambda p: report)
    monkeypatch.setattr(chain, 'pair', lambda p: (src.read_text(), dict(B='evidence')))
    monkeypatch.setattr(chain.model, 'settings', lambda a: {})

    def generate(args, conf, work, prompt, remaining, ledger):
        assert prompt == 'evidence' and args.max_output == 7500 and remaining == 20000
        work.mkdir()
        return '[["1","2"]]'

    monkeypatch.setattr(chain.model, 'generate', generate)
    ledger = chain.Ledger(20000, 20000)
    out = chain.repair(parent, tmp_path/'turn', Namespace(), ledger)
    assert out.read_text() == 'a = 2\n'
    assert src.read_text() == 'a = 1\n'
    src.write_text('changed')
    with pytest.raises(ValueError, match='drift'):
        chain.repair(parent, tmp_path/'other', Namespace(), ledger)


@pytest.mark.parametrize('expanded_ok', [True, False])
def test_chain_only_requests_second_edit_after_failure(tmp_path, monkeypatch, expanded_ok):
    case = chain.ROOT/'benchmarks/repro/attention_causal_20261109'
    seed = tmp_path/'seed'
    seed.mkdir()
    (seed/'generated.py').write_bytes((case/'candidate.py').read_bytes())
    (seed/'explore').write_text(json.dumps(dict(contract_hash=chain.read(case/'case.json')['contract_hash'])))
    parents, probes = [], []

    def repair(parent, work, args, ledger):
        parents.append(parent.name)
        return work/'candidate.py'

    def replay(work, src, *, tail, explore):
        assert tail == (work.name != 'original')
        assert explore == (work.name == 'original')
        assert src.parent.name == ('turn2' if work.name == 'repaired' else 'turn1')
        work.mkdir()
        if work.name == 'expanded' and not expanded_ok:
            return False
        (work/'final').write_text('{"levels":{"L2":true}}')
        return True

    monkeypatch.setenv('OPERATOR_AGENT_WORKFLOW', 'host')
    monkeypatch.setattr(chain, 'repair', repair)
    monkeypatch.setattr(chain, 'replay', replay)
    monkeypatch.setattr(chain.subprocess, 'run', lambda cmd, check: probes.append(cmd[-1]))
    chain.run(tmp_path, Namespace(execute=True))
    assert parents == (['seed'] if expanded_ok else ['seed', 'expanded'])
    assert probes == ['--fresh', '--stress']
