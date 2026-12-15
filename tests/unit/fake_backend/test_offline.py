"""Offline fixtures exercise candidates and retain the normal evidence gates."""
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.core.artifact_store import ArtifactStore
from operator_agent.core.backend_caps import Cap
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.environment import compare_fingerprints, fingerprint_of
from operator_agent.decide.measurement import Validity, assess
from operator_agent.decide.verifier import Verifier
from operator_agent.execute.fake_backend import FakeBackend, FakeConfig, FakeLLM
from operator_agent.execute.llm_budget import ProductionBudgetExhausted, ProductionLLMCallBudget
from operator_agent.execute.task_budget import TaskBudgetConfig
from operator_agent.app import cli, mcp_server
from operator_agent.execute import llm_client, llm_transport, mock_gpu
from operator_agent.execute.task_clock import monotonic


CODE = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n'
FIXED = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0).copy()\n'
DECL = dict(operator='relu', precision='fp32', request='relu', shapes=[[4, 8]], dsl='python', min_speedup=0.)






def test_backend_executes_wrong_candidate_instead_of_substituting_reference():
    inputs = {'X': np.array([-2., 3.], dtype=np.float32)}
    wrong = 'import numpy as np\ndef kernel(X):\n    return np.minimum(X, 0)\n'
    backend = FakeBackend()
    assert backend.compile(wrong)
    output = backend.execute(wrong, inputs)
    np.testing.assert_array_equal(output.output, [-2., 0.])
    assert output.metrics['input_fidelity']


@pytest.mark.parametrize('scenario', ['compile-repair', 'correctness-repair'])
def test_injected_fault_persists_for_same_source_and_repairs_with_new_source(scenario):
    backend = FakeBackend(FakeConfig(scenario=scenario))
    inputs = {'X': np.array([-2., 3.], dtype=np.float32)}
    if scenario == 'compile-repair':
        for _ in range(2):
            with pytest.raises(SyntaxError, match='injected'):
                backend.compile(CODE)
        assert backend.compile(FIXED)
    else:
        for _ in range(2):
            np.testing.assert_array_equal(backend.execute(CODE, inputs).output, [1., 4.])
        np.testing.assert_array_equal(backend.execute(FIXED, inputs).output, [0., 3.])


@pytest.mark.parametrize('source', ['import torch\ndef kernel(X):\n return X\n',
                                    'import triton\ndef kernel(X):\n return X\n',
                                    'def kernel(X):\n return __import__("torch")\n'])
def test_accelerator_source_is_refused_without_import(source):
    with pytest.raises(ValueError):
        FakeBackend().compile(source)


@pytest.mark.parametrize('source', [
    pytest.param('from numpy import load\ndef kernel(X):\n return load("candidate.npy")\n',
                 id='io-from-import'),
    pytest.param('from numpy import load as read_array\ndef kernel(X):\n'
                 ' return read_array("candidate.npy")\n', id='io-import-alias'),
    pytest.param('from numpy import ctypeslib as native\ndef kernel(X):\n'
                 ' return native.load_library("candidate", ".")\n', id='native-import-alias'),
    pytest.param('from numpy.ctypeslib import load_library as native_loader\n'
                 'def kernel(X):\n return native_loader("candidate", ".")\n',
                 id='native-submodule-import'),
    pytest.param('import numpy.lib.npyio as npyio\ndef kernel(X):\n'
                 ' return npyio.DataSource().exists("http://127.0.0.1:9/fake")\n',
                 id='datasource-submodule-alias'),
    pytest.param('from numpy.lib.npyio import DataSource as Source\ndef kernel(X):\n'
                 ' return Source().exists("http://127.0.0.1:9/fake")\n',
                 id='datasource-from-submodule-alias'),
    pytest.param('from numpy import DataSource as Source\ndef kernel(X):\n'
                 ' return Source().exists("http://127.0.0.1:9/fake")\n',
                 id='datasource-from-import-alias'),
    pytest.param('import numpy as np\ndef kernel(X):\n'
                 ' return np.lib.npyio.DataSource().exists("http://127.0.0.1:9/fake")\n',
                 id='datasource-attribute-url'),
    pytest.param('import numpy as np\ndef kernel(X):\n'
                 ' np.savez("candidate.npz", X=X)\n return X\n', id='io-attribute'),
])
@pytest.mark.parametrize('operation', ['compile', 'execute'])
def test_numpy_io_is_refused_before_candidate_dispatch(source, operation, monkeypatch):
    from operator_agent.execute.fake_backend import backend as fake_backend
    forbidden = Mock(side_effect=AssertionError('IO source reached candidate execution or network'))
    monkeypatch.setattr(fake_backend, 'run_compile', forbidden)
    monkeypatch.setattr(fake_backend, 'run_candidate', forbidden)
    monkeypatch.setattr('urllib.request.urlopen', forbidden)
    backend = FakeBackend()
    with pytest.raises(ValueError):
        if operation == 'compile':
            backend.compile(source)
        else:
            backend.execute(source, {'X': np.array([1.], dtype=np.float32)})
    forbidden.assert_not_called()


def test_hardware_profiles_are_synthetic_distinct_and_missing_stays_missing():
    small = FakeBackend(FakeConfig(profile='small'))
    large = FakeBackend(FakeConfig(profile='large'))
    unknown = FakeBackend(FakeConfig(profile='unknown')).get_hardware_info()
    assert not unknown['hardware_report']
    a, b = small.get_hardware_info(), large.get_hardware_info()
    assert a['hardware_report']['shared_memory_per_sm_kb'] < b['hardware_report']['shared_memory_per_sm_kb']
    assert compare_fingerprints(fingerprint_of(a, small.label), fingerprint_of(b, large.label)).drifted
    assert not a['cuda_available'] and 'uuid' not in a['hardware_report']
    assert Cap.REAL_DEVICE not in small.capabilities
    with pytest.raises(RuntimeError, match='hardware probe failure'):
        FakeBackend(FakeConfig(scenario='hardware-missing')).get_hardware_info()


def test_fixed_performance_is_not_progress_or_gpu_acceptance_even_with_real_device_claim():
    backend = FakeBackend(FakeConfig(scenario='no-improvement'))
    first = backend.benchmark(CODE, {})
    assert first == backend.benchmark(FIXED, {})
    assert first['baselines']['fake_fixture']['median_time_ms'] == first['median_time_ms']
    assessment = assess(median_time_ms=1., launch_floor_us=0.,
                        backend_caps={Cap.TEST_ONLY, Cap.REAL_DEVICE}, correctness_verified=True)
    assert assessment.validity is Validity.UNINFORMATIVE
    assert assessment.l3_pass_is_refused and assessment.l3_pass_refusal_causes
    assert not assessment.can_gate and not assessment.can_count_stagnation


def test_fake_model_uses_finite_budget_without_api_usage(tmp_path):
    budget = ProductionLLMCallBudget(TaskBudgetConfig(max_llm_calls=1).llm_limits(), tmp_path/'journal')
    llm = FakeLLM('relu', call_budget=budget)
    assert llm.chat_json([], caller_tag='Designer')['algorithm'] == 'elementwise'
    with pytest.raises(ProductionBudgetExhausted) as stopped:
        llm.chat([], caller_tag='Coder')
    assert stopped.value.reason == 'llm_call_budget'
    assert budget.summary()['reserved_calls'] == 1


