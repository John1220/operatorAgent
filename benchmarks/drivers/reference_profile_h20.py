"""Bounded production Conductor acceptance of native fp16 LayerNorm v2.

Uses owned private scratch and existing H20 runtime; no dependency installation,
no broad process cleanup. Only candidate generation is stubbed. Small L3 windows
may honestly hold: this is NOT a speedup/corpus-admission claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks._retired import LegacyInnerLoopRetired
from benchmarks.calibration.calibrate_layernorm import candidate_source
from benchmarks.drivers.correctness_profiles_h20 import ProfileSSH, assess, compact_trace, primary
from benchmarks.drivers.input_fidelity_h20 import dumps, validate_scratch
from operator_agent.core.artifact_store import ArtifactStore
from operator_agent.core.backend_caps import Cap
from operator_agent.core.contract import freeze_from_task
from operator_agent.decide.correctness import as_suite
from operator_agent.core.kernel_db import FailureDatabase
from operator_agent.decide.reference_contract import registered_reference, validate_receipt
from operator_agent.core.run_layout import (new_run_root, run_layout, ROLE_HARNESS, ROLE_ORACLE,
                                        ROLE_REPORT_WRITER)
from operator_agent.core.schemas import UnifiedSketch, VerificationLevel as Level
from operator_agent import IntentParser, KernelDatabase


def trial_code(variant):
    if variant == "output-fp32":
        return candidate_source("unfused-fp32").replace("device=X.device,dtype=X.dtype", "device=X.device,dtype=torch.float32")
    return candidate_source(variant)

def main() -> int:
    """2026-12-08：旧内层循环退役 —— 这个驱动的执行段（生成 / 多轮 / 修复）**没有**
    替代实现：host 路径是产品面的替代，但它不是这个驱动能直接复用的编排层。

    驱动里**活着的**是那些判据层的纯函数（计划、审计、读数口径）—— 它们被库形态的
    测试直接调用；死掉的是「跑一遍真机」这件事本身。于是这里显式停下，而不是让
    `python <driver>.py` 静默跑完什么也不做。见 benchmarks/_retired.py。
    """
    raise LegacyInnerLoopRetired("reference_profile_h20")


if __name__ == "__main__":
    raise SystemExit(main())

