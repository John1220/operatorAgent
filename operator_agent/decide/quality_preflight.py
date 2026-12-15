"""质量评测的就绪前置：**能力检查与回执校验**（解释层）。

2026-12-08 收窄：探针的**传输**（`_preflight_ssh` / `_remote_path` / `_finish` /
`preflight_identity` 与探针常量）已下沉到 `execute/ssh/` —— 传输属于执行层。这里保留
`preflight_backend`：按后端声明的能力分派、校验回执形状与哈希。回执由执行层产出，
这里只判它能不能用。

评测器身份（`quality_evaluation.evaluator_identity()`）继续覆盖本文件；探针代码的身份
由 `protocol_identity()` 里的 `execute/ssh/*` 条目承担。
"""
from __future__ import annotations

import contextlib
import io

from ..core.backend_caps import Cap
from ..core.run_contract import digest
from ..execute.ssh.preflight import PREFLIGHT_VERSION, _finish


def preflight_backend(backend) -> dict:
    """Call a declared readonly readiness provider before creating a model.

    Capabilities are the dispatch contract. The provider owns its probe and
    returns passed/failed/unknown evidence; only ``passed`` permits generation.
    Readiness never bypasses candidate L2.
    """
    checks = []
    identity = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            capabilities = frozenset(backend.capabilities)
    except Exception as error:
        checks.append(dict(name='backend_capabilities', status='unknown', error_type=type(error).__name__))
        return _finish(checks, identity, 'unknown')
    required = {Cap.REAL_DEVICE, Cap.REMOTE_VERIFY, Cap.GPU_PINNING,
                Cap.READONLY_QUALITY_PREFLIGHT}
    missing = required - capabilities
    if missing or capabilities & {Cap.EMULATED, Cap.SIMULATED_PERF}:
        checks.append(dict(name='backend_capabilities', status='failed',
                           missing=sorted(cap.value for cap in missing)))
        return _finish(checks, identity, 'failed')
    checks.append(dict(name='backend_capabilities', status='passed'))

    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = backend.quality_preflight()
        if (not isinstance(result, dict) or result.get('schema') != PREFLIGHT_VERSION
                or result.get('status') not in ('passed', 'failed', 'unknown')
                or not isinstance(result.get('identity'), dict)
                or (result.get('status') == 'passed' and result.get('runner_verified') is not True)
                or result.get('hash') != digest({k: v for k, v in result.items() if k != 'hash'})
                or type(result.get('model_calls')) is not int or result['model_calls'] != 0
                or result.get('dependencies_installed') is not False
                or result.get('runner_deployed') is not False
                or result.get('candidate_correctness_proven') is not False
                or result.get('performance_measured') is not False):
            raise ValueError('invalid readonly quality preflight receipt')
        return result
    except Exception as error:
        checks.append(dict(name='readonly_quality_preflight', status='unknown', error_type=type(error).__name__))
        return _finish(checks, identity, 'unknown')
