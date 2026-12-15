"""包根的兼容导出和冷启动行为。"""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[2]


def _run_python(source):
    result = subprocess.run(
        [sys.executable, "-B", "-c", dedent(source)], cwd=ROOT,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_version_and_export_discovery_do_not_load_submodules():
    _run_python("""
        import sys
        import operator_agent

        assert operator_agent.__version__
        assert {"TaskSchema", "core"} <= set(dir(operator_agent))
        loaded = [name for name in sys.modules if name.startswith("operator_agent.")]
        assert not loaded, loaded
    """)


def test_schema_import_leaves_app_and_generation_unloaded():
    _run_python("""
        import sys
        from operator_agent.core.schemas import TaskSchema

        loaded = [name for name in sys.modules
                  if name.startswith(("operator_agent.app", "operator_agent.generate"))]
        assert not loaded, loaded
    """)


def test_root_exports_resolve_to_the_original_objects():
    _run_python("""
        import operator_agent

        public_names = {name for name in dir(operator_agent) if not name.startswith("_")}
        from operator_agent import TaskSchema, core
        from operator_agent.core.schemas import TaskSchema as Implementation

        assert TaskSchema is Implementation is operator_agent.TaskSchema
        assert TaskSchema is core.schemas.TaskSchema
        namespace = {}
        exec("from operator_agent import *", namespace)
        assert set(namespace) - {"__builtins__"} == public_names
        assert namespace["TaskSchema"] is TaskSchema and namespace["core"] is core
    """)


def test_retired_loop_names_are_not_exported_from_the_package_root():
    """2026-12-08：`Conductor` / `Router` 随旧内层循环退役，包根不再导出它们。

    包根导出是**公开 API** —— 留着名字却指向一个不存在的模块，就是一条「import
    得了、调用即炸」的路。所以它们必须**认不出来**（`AttributeError`），而不是
    静默换成别的东西。
    """
    _run_python("""
        import operator_agent

        for name in ("Conductor", "Router"):
            assert name not in dir(operator_agent), name
            try:
                getattr(operator_agent, name)
            except AttributeError:
                pass
            else:
                raise AssertionError(name + " must not be exported any more")
    """)


def test_host_mcp_tool_listing_does_not_load_the_legacy_loop(host_workflow):
    _run_python("""
        import io
        import json
        import sys

        from operator_agent.app import mcp_server

        request = dict(jsonrpc="2.0", id=1, method="tools/list")
        output = io.StringIO()
        mcp_server.serve(io.StringIO(json.dumps(request) + "\\n"), output, log=io.StringIO())
        tools = {tool["name"] for tool in json.loads(output.getvalue())["result"]["tools"]}
        assert "operator_framework_accept" in tools and "operator_run" not in tools
        assert "operator_agent.app.conductor" not in sys.modules
    """)
