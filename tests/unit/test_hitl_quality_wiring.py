"""The public MCP repair route consumes shared guidance and online diagnosis."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from operator_agent.app import hitl_tools as ht, mcp_server
from operator_agent.generate.generation_spec import GENERATION_SPEC, generation_spec_identity
from operator_agent.execute.llm_client import LLMClient
from operator_agent.core.schemas import VerificationLevel as Level, VerificationResult
from operator_agent.core.tolerance import effective_atol
from operator_agent.core.contract import freeze_from_task
from operator_agent.decide.verifier import Verifier
from operator_agent.generate.generation_context import validate_candidate_record
from operator_agent.core.run_contract import code_hash


@pytest.mark.parametrize('operator', ('layernorm', 'softmax', 'relu'))
def test_prepare_uses_the_trusted_single_input_profile_not_legacy_affine_names(tmp_path, operator):
    declaration = dict(operator=operator, request=operator+' fp32', precision='fp32', shapes=[[7,33]])
    prepared = ht.prepare(declaration, tmp_path/operator)
    assert set(prepared['inputs']) == {'X'}
    assert prepared['generation_spec'] == generation_spec_identity()
    task = ht.build_task(declaration)
    from operator_agent.core.contract import freeze_from_task
    from operator_agent.decide.verifier import Verifier
    inputs = freeze_from_task(task).cases[0].materialize()
    assert Verifier.correctness_preflight(task, inputs) is None
    assert inputs['X'].shape == (7,33)




def test_real_cpu_layernorm_public_verify_preserves_full_suite(tmp_path):
    run = tmp_path/'cpu'
    ht.prepare(dict(operator='layernorm', request='layernorm fp32', precision='fp32', shapes=[[7,33]]), run)
    source = ('import numpy as np\ndef kernel(X):\n'
              '    z = X - X.mean(axis=-1, keepdims=True)\n'
              '    return z / np.sqrt((z*z).mean(axis=-1, keepdims=True)+1e-5)\n')
    result = ht.verify(run, source, stop_after='L2')
    assert result['levels'] == {'L1':True, 'L2':True}
    assert result['verdicts'][-1]['metrics']['correctness']['verdict'] == 'passed'
