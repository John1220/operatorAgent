"""Search selection must remain auditable after ordinary artifact reload."""
import copy
import json
from pathlib import Path

import pytest

from operator_agent.core.artifact_store import ArtifactStore
from operator_agent.core.report import build_report
from operator_agent.core.run_contract import audit_value, json_value
from operator_agent.core.schemas import KernelArtifact, MemoryPlan, PipelineStage, UnifiedSketch
from tests.unit.test_workload_evidence import task




def test_sketch_uses_registered_schema_roundtrip_not_dataclass_keyword_names(tmp_path):
    sketch = UnifiedSketch(algorithm='layernorm', version=2,
        memory_plan=MemoryPlan(['X'], ['smem'], ['acc']),
        pipeline=[PipelineStage('load', 'global', 'local', 'coalesced')],
        optimization_hints=['old', 'new'], hints_this_version=['new'], target_dsl='triton')
    store = ArtifactStore(str(tmp_path))
    saved = store.save(KernelArtifact(code='source', sketch=sketch))
    assert store.load(str(saved)).sketch.to_dict() == sketch.to_dict()


def test_only_registered_search_keys_are_serialized_with_explicit_nonfinite_diagnostics(tmp_path):
    metadata = dict(search_objective=dict(identity={'schema':'audit'}, best=None,
                                         diagnostic=[float('nan'), float('inf')]),
                    candidate_selection=dict(selected_round=None),
                    last_probe_stop=dict(reason='passed'), unregistered='private-context')
    store = ArtifactStore(str(tmp_path));saved = store.save(KernelArtifact(code='source', metadata=metadata))
    raw = json.loads((saved/'result.json').read_text())
    for key in ('search_objective', 'candidate_selection', 'last_probe_stop'):
        assert raw[key] == audit_value(metadata[key]) == store.load(str(saved)).metadata[key]
    assert 'metadata' not in raw and 'unregistered' not in raw and 'private-context' not in str(raw)
    assert '$nonfinite' in str(raw)


def test_no_search_keys_or_report_section_are_invented_for_legacy_artifacts(tmp_path):
    store = ArtifactStore(str(tmp_path));saved = store.save(KernelArtifact(code='source'))
    raw = json.loads((saved/'result.json').read_text());loaded = store.load(str(saved))
    for key in ('search_objective', 'candidate_selection', 'last_probe_stop'):
        assert key not in raw and key not in loaded.metadata
    assert '声明 workload 的搜索选优' not in build_report(artifact=loaded)
    assert 'reward (对本轮前 best)' not in build_report(artifact=loaded)






