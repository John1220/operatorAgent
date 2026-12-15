import json
import shutil

import pytest

from benchmarks.experiments.v016.ablation import ROOT, apply_edits, prompts


def test_feedback_only_changes_evidence(tmp_path):
    case = ROOT / 'benchmarks/repro/attention_causal_20261109'
    data = json.loads((case / 'case.json').read_text())
    seed = tmp_path / 'seed'
    run = seed / 'run/verify-1'
    run.mkdir(parents=True)
    shutil.copy(case / 'candidate.py', seed / 'generated.py')
    (seed / 'explore').write_text(json.dumps(dict(source_hash=data['origin']['source_hash'],
        contract_hash=data['contract_hash'], levels={'L2': False})))
    report = run / 'report.md'
    report.write_text('| s1000-causal | random | failed | 1.95e-03 matched_ratio=1.0000 |\n' * 5
                      + '| s1024-nocausal | random | passed | 2.44e-04 |\n' * 3)
    src, (a, b) = prompts(tmp_path)
    assert src == (case / 'candidate.py').read_text()
    assert b == a + 'Only causal random fails 5/8, matched_ratio~1.\n'
    assert data['expected']['failure_kind'] not in b
    report.write_text(report.read_text().replace('failed', 'passed', 1))
    with pytest.raises(ValueError, match='pattern'):
        prompts(tmp_path)


def test_exact_edits():
    assert apply_edits('x=x', '[["x","y"],["y","z"]]') == 'z=z'
    for invalid in ('[]', '["xy"]', '[["x",1]]', '[["bad","z"]]', '[['):
        with pytest.raises(ValueError):
            apply_edits('x=x', invalid)


def test_p3_feedback_only_differs_by_host_finding(tmp_path, monkeypatch):
    from benchmarks.experiments.v016 import repair_pairs

    src = 'def kernel(): pass\n'
    (tmp_path / 'generated.py').write_text(src)
    finding = dict(kind='hypothesis', observations=[dict(case_id='tail', max_abs=0.01)])
    report = dict(phase='repair', state='supported_hypothesis', findings=[finding],
                  failed=['tail'], case_count=9)
    monkeypatch.setattr(repair_pairs, 'project', lambda path: report)
    code, prompts = repair_pairs.pair(tmp_path)
    assert code == src and all(p.endswith(src) for p in prompts.values())
    common, extra = prompts['B'].removesuffix(src).split('Host hypothesis (verify): ')
    assert common + src == prompts['A']
    assert json.loads(extra) == finding
    report['failed'].append('missing')
    with pytest.raises(ValueError):
        repair_pairs.pair(tmp_path)
