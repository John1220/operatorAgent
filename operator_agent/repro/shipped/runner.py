"""在评测主机上逐个用例执行提交的回归测试，产出 JUnit XML 与结构化结果。

## 为什么不用 pytest 跑

评测主机是共享 GPU 机的 `.venv`（有 torch / triton / numpy），里面没有 pytest 也装不上
（无外网）。提交的测试仍然必须是 `unittest.TestCase` —— 它天然能被维护者用普通 pytest
收集，交付形态不变；这里用 stdlib 的 `unittest` 跑，并自己写一份标准 JUnit XML。
于是评测不依赖任何第三方包，两个后端（本机 CPU、远端 GPU）走同一条执行路径。

## 它必须能独立运行

这个文件会被单独拷到评测目录里执行，不能 import `operator_agent`。所以它是 stdlib only。

## 它判什么、不判什么

只报「每个用例的结局」，不判 reproduced：`kind` 里的 `gate_failure` 表示失败来自
`repro_gate` 的数值断言（消息带标记），`assertion_failure` 表示别的断言，`error` /
`import_error` / `timeout` 表示根本没比上。结论由评测器按 case 的冻结预期给出。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import signal
import sys
import time
import traceback
import unittest
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

SCHEMA = "repro-runner-result-v1"
GATE_MARKER = "[repro-gate]"


class _Timeout(Exception):
    """单个用例超时（SIGALRM）。"""


def _alarm(_signum, _frame):
    raise _Timeout("单个用例超出墙钟上限")


class _Result(unittest.TestResult):
    """记录每个用例的结局、耗时与首行消息，并在边界上切换 gate 上下文。"""

    def __init__(self, gate, per_test_timeout):
        super().__init__()
        self.gate = gate
        self.per_test_timeout = per_test_timeout
        self.rows = []
        self._started = 0.0
        self._current = None

    # -- 边界 --
    def startTest(self, test):
        super().startTest(test)
        self._current = {"id": _test_id(test), "outcome": "passed", "kind": "passed",
                         "message": "", "detail": ""}
        self._started = time.time()
        if self.gate is not None:
            self.gate.set_context(self._current["id"])
        if self.per_test_timeout:
            signal.setitimer(signal.ITIMER_REAL, float(self.per_test_timeout))

    def stopTest(self, test):
        if self.per_test_timeout:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if self._current is not None:
            self._current["duration"] = round(time.time() - self._started, 6)
            self.rows.append(self._current)
            self._current = None
        super().stopTest(test)

    # -- 结局 --
    def _mark(self, outcome, kind, message, detail=""):
        if self._current is None:
            return
        self._current.update(outcome=outcome, kind=kind, message=message, detail=detail)

    def addSuccess(self, test):
        super().addSuccess(test)

    def addFailure(self, test, err):
        super().addFailure(test, err)
        text = self._exc_info_to_string(err, test)
        kind = "gate_failure" if GATE_MARKER in text else "assertion_failure"
        self._mark("failed", kind, _summary_line(text), text)

    def addError(self, test, err):
        super().addError(test, err)
        text = self._exc_info_to_string(err, test)
        kind = "error"
        if isinstance(err[1], _Timeout) or "Timeout" in text and "_Timeout" in text:
            kind = "timeout"
        elif "ModuleNotFoundError" in text or "ImportError" in text:
            kind = "import_error"
        self._mark("error", kind, _summary_line(text), text)

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._mark("skipped", "skip", str(reason))

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self._mark("skipped", "expected_failure", _summary_line(self._exc_info_to_string(err, test)))

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self._mark("failed", "unexpected_success", "标记为预期失败，实际通过了")


def _test_id(test):
    cls = type(test)
    return f"{cls.__module__}.py::{cls.__name__}::{getattr(test, '_testMethodName', '?')}"


def _summary_line(text):
    """取最后一行非空内容。

    `_exc_info_to_string` 的第一行永远是 "Traceback (most recent call last):"，
    拿它当消息等于什么都没说 —— 设备不可用、断言不匹配都会写成同一句话。
    真正的信息在最后一行（异常类型与消息）。
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return (lines[-1] if lines else "")[:400]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _collect(module):
    classes = []
    for value in vars(module).values():
        if (isinstance(value, type) and issubclass(value, unittest.TestCase)
                and value is not unittest.TestCase and value.__module__ == module.__name__):
            classes.append(value)
    return classes


def _env_snapshot():
    env = {"python": ".".join(str(part) for part in sys.version_info[:3])}
    for name in ("torch", "triton", "numpy"):
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None) if module else None
        if version is None:
            try:
                module = importlib.import_module(name)
                version = getattr(module, "__version__", None)
            except Exception:  # noqa: BLE001 — 记录环境, 不是判定
                version = None
        if version:
            env[name] = str(version)
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    try:
        if cuda is not None and cuda.is_initialized():
            index = cuda.current_device()
            properties = cuda.get_device_properties(index)
            env["cuda_device"] = {"index": index, "name": properties.name,
                                  "uuid": str(getattr(properties, "uuid", "")),
                                  "runtime": str(torch.version.cuda or "")}
    except (AttributeError, RuntimeError):
        pass
    return env


def _junit_xml(rows, suite_name, total_seconds):
    failures = sum(1 for row in rows if row["outcome"] == "failed")
    errors = sum(1 for row in rows if row["outcome"] == "error")
    skipped = sum(1 for row in rows if row["outcome"] == "skipped")
    out = ['<?xml version="1.0" encoding="utf-8"?>']
    out.append(f'<testsuite name={quoteattr(suite_name)} tests="{len(rows)}" '
               f'failures="{failures}" errors="{errors}" skipped="{skipped}" '
               f'time="{total_seconds:.3f}">')
    for row in rows:
        classname, _, name = row["id"].rpartition("::")
        out.append(f'  <testcase classname={quoteattr(classname)} name={quoteattr(name)} '
                   f'time="{row.get("duration", 0.0):.3f}">')
        if row["outcome"] == "failed":
            out.append(f'    <failure message={quoteattr(row["message"])}>'
                       f'{escape(row.get("detail", ""))}</failure>')
        elif row["outcome"] == "error":
            out.append(f'    <error message={quoteattr(row["message"])}>'
                       f'{escape(row.get("detail", ""))}</error>')
        elif row["outcome"] == "skipped":
            out.append(f'    <skipped message={quoteattr(row["message"])}/>')
        out.append("  </testcase>")
    out.append("</testsuite>")
    return "\n".join(out) + "\n"


def _read_calls(path):
    calls = {}
    if not path.exists():
        return calls
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("kind") == "call":
            calls.setdefault(record.get("test_id", ""), []).append(record)
    return calls


def run(directory: Path, test_name: str, *, per_test_timeout: float = 300.0):
    directory = Path(directory).resolve()
    sys.path.insert(0, str(directory))
    started = time.time()
    result = {"schema": SCHEMA, "test": test_name, "status": "ok", "reason": "",
              "tests": [], "calls": {}, "env": {}, "started_at": started}

    try:
        gate = _load_module("repro_gate", directory / "repro_gate.py")
        module = _load_module(Path(test_name).stem, directory / test_name)
    except Exception:  # noqa: BLE001 — 连测试都加载不了, 这是环境事实而不是数值结论
        result.update(status="infra", reason=traceback.format_exc()[-2000:])
        result["finished_at"] = time.time()
        return result

    classes = _collect(module)
    if not classes:
        result.update(status="infra",
                      reason=f"{test_name} 里没有 unittest.TestCase 子类；提交形态不合约定")
        result["finished_at"] = time.time()
        return result

    previous = signal.signal(signal.SIGALRM, _alarm)
    try:
        for cls in classes:
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(cls)
            recorder = _Result(gate, per_test_timeout)
            suite.run(recorder)
            result["tests"].extend(recorder.rows)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)

    result["calls"] = _read_calls(directory / "gate_calls.jsonl")
    result["env"] = _env_snapshot()
    result["finished_at"] = time.time()
    result["duration"] = round(result["finished_at"] - started, 6)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--test", default="test_repro.py")
    parser.add_argument("--out", default="result.json")
    parser.add_argument("--junit", default="junit.xml")
    parser.add_argument("--per-test-timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    result = run(args.dir, args.test, per_test_timeout=args.per_test_timeout)
    out = Path(args.dir) / args.out
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    junit = Path(args.dir) / args.junit
    junit.write_text(_junit_xml(result["tests"], Path(args.test).stem,
                                result.get("duration", 0.0)), encoding="utf-8")
    print(json.dumps({"status": result["status"], "tests": len(result["tests"]),
                      "verdicts": {row["id"]: row["kind"] for row in result["tests"]}},
                     ensure_ascii=False))
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
