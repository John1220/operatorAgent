"""Offline mock lineage/negative controls. NO real HTTP, SSH, CUDA or speed claims."""
import contextlib
import copy
import io
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import _numerical_repair as nr
from benchmarks.drivers import workload_codegen_h20 as d
from operator_agent.execute import llm_client as lc
from operator_agent.generate.bounded_repair import repair_lineage, validate_repair
from operator_agent.execute.llm_budget import LLMCallBudget, LLMCallLimits, LLMCallRefused
from operator_agent.decide.reference_contract import check_observed
from operator_agent.core.run_contract import atomic_json, code_hash, digest, json_value
from operator_agent.core.schemas import VerificationLevel as Level, VerificationResult
from operator_agent.generate.search_objective import results_dict
from operator_agent.generate.single_candidate_coder import SingleCandidateCoder, audit_generation
from tests.unit.test_workload_codegen_driver import retain_model
from tests.unit.test_reference_contract import ProtocolSSH
from tests.unit.test_single_candidate_coder import response

SOURCE = (Path(__file__).resolve().parents[1]/'fixtures/single_candidate_unmasked_variance.txt').read_text()
# Static mock response only, not a production mechanical rewrite or GPU proof.
CHANGED = SOURCE + '\nfixture_revision = 1\n'




def repair_coder(tmp_path, task, xs, repair):
    limits=LLMCallLimits(**dict(d.asdict(d.LIMITS),allowed_callers=('SingleCandidateRepair',)))
    llm=lc.LLMClient(base_url='https://fixture.invalid/v1',model='fixture',temperature=.1,timeout=60,
        call_budget=LLMCallBudget(limits,tmp_path/'repair-journal'))
    return SingleCandidateCoder(llm,task,d.sketch(),xs,repair=repair)


def mutate(path, change):
    data=json.loads(path.read_text());change(data);path.chmod(0o600);path.write_text(json.dumps(data))


















