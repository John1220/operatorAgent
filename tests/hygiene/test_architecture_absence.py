"""架构守卫：**同一份事实只允许被解释一次**。

这里钉的不是某个函数的输出，而是「某条路径**不存在**」—— 这类守卫必须写成
对源码/结构的断言，而不是对行为的断言：行为断言拦不住「多解释一次」被重新加回来，
因为重新加回来的那次解释在多数输入上恰好给出同一个答案。

背景（v0.9 任务声明收敛）：`build_task` 此前会拿 `declaration["request"]` 再跑一次
规则版 `IntentParser`，再用声明覆盖其中几项。没被覆盖的字段就继承了关键词猜测，
于是「宿主以为声明的是 A、冻结契约实际是 B」。这个形状已经咬过人（`precision` 被
覆盖之后，早先按 FP32 算出的正确性套件成了脏值，只能在末尾再算一遍兜住）。

现在：`build_task` 是纯映射，`request` 只进产物与审计；关键词解析退到
`normalize_declaration` / `declaration_from_request`（**宿主侧**），它们只产出提案。
"""
import ast
import io
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

from operator_agent.app import hitl_tools as ht                             # noqa: E402
from operator_agent.core.contract import freeze_from_task                  # noqa: E402
from operator_agent.core.task_declaration import (ALLOWED_DECLARATION_KEYS,  # noqa: E402
                                                 DECLARATION_SCHEMA,
                                                 DeclarationError,
                                                 parse_declaration)

HITL = ROOT / "operator_agent" / "app" / "hitl_tools.py"

# 2026-12-08：旧内层循环**物理删除**（第二批）。删文件是一次性动作 ——
# 「没人再 import 它」不等于「没人会把它写回来」。这里把退役名单钉成
# 「文件不得存在」，与 `tests/unit/test_input_seed_spec.py` 的
# 「身份清单不得复现退役项」是同一件事的两面。
RETIRED_LOOP_FILES = (
    # 旧内层循环本体
    "operator_agent/app/conductor.py",
    "operator_agent/app/autonomous.py",
    "operator_agent/decide/quality_pairing.py",
    # 2026-12-09：判据层的两个内层循环模块（第三批）。它们是**升级门**与
    # **停滞出口**的判据本体 —— 唯一生产读者（旧内层循环）在第二批已退役，
    # 于是它们自己也没有读者了。同一批把「量具的生产者」这条活事实单独搬走
    # （见 `tests/unit/test_hardware_fact_single_source.py`），量具本体不留。
    "operator_agent/decide/escalation.py",
    "operator_agent/decide/exhaustion.py",
    "operator_agent/generate/agent_logger.py",
    "operator_agent/generate/agent_runtime.py",
    "operator_agent/generate/agents.py",
    "operator_agent/generate/bandit.py",
    "operator_agent/generate/coder_pipeline.py",
    "operator_agent/generate/fixer.py",
    "operator_agent/generate/optimization_planner.py",
    "operator_agent/generate/planner.py",
    "operator_agent/generate/repair_loop.py",
    "operator_agent/generate/selection.py",
    "operator_agent/generate/triton_opt_rules.py",
    # 配套的 prompt 模板
    "operator_agent/prompts/coder_from_plan.md",
    "operator_agent/prompts/coder_repair.md",
    "operator_agent/prompts/fixer_reflexion.md",
    "operator_agent/prompts/planner_plan.md",
)


def _function_tree(path: Path, name: str) -> ast.AST:
    tree = ast.parse(io.open(path, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{path.name} 里找不到函数 {name}")


def _imported_names(node: ast.AST) -> set:
    """函数体里出现的 import 目标（含局部 import）与属性名。"""
    names = set()
    for child in ast.walk(node):
        if isinstance(child, ast.ImportFrom):
            names.update(alias.name for alias in child.names)
            names.update(alias.asname for alias in child.names if alias.asname)
        elif isinstance(child, ast.Import):
            names.update(alias.name for alias in child.names)
        elif isinstance(child, ast.Attribute):
            names.add(child.attr)
        elif isinstance(child, ast.Name):
            names.add(child.id)
    return names


class TestTheFrozenPathDoesNotInterpretNaturalLanguage:
    def test_build_task_never_reaches_the_intent_parser(self):
        """`build_task` 里不出现 `IntentParser` —— 判据层不该有第二个语义来源。

        这是本类里唯一一条**结构**断言，也是最重要的一条：它拦的是「又加回一次解释」，
        而不是「这次解释给出了不同的值」。
        """
        used = _imported_names(_function_tree(HITL, "build_task"))
        assert "IntentParser" not in used, (
            "build_task 里又出现了 IntentParser —— 冻结路径不该再解释自然语言；"
            "要起草请走 normalize_declaration（宿主侧），别把推断塞回判据层")
        assert "draft_from_request" not in used, "同上"

    def test_the_parser_still_lives_but_only_as_a_drafter(self):
        """解析器没有消失，它退到了提案侧 —— 这条防止有人把它当死代码删掉。

        删掉它不会让任何用例变红（宿主可以直接给显式字段），但会让 CLI / 实验脚本
        失去起草能力，而那是另一个能力的静默丧失。
        """
        drafting = _imported_names(_function_tree(HITL, "normalize_declaration"))
        assert "draft_from_request" in drafting, (
            "提案侧不再起草了 —— 解析器被误当死代码删掉的形状")


class TestTheRequestTextCannotMoveTheContract:
    """改自然语言不许改判据。这是「两次需求理解」的直接反证。"""

    BASE = {"operator": "layernorm", "precision": "fp32", "shapes": [[8, 32]],
            "hardware": "mock_gpu", "dsl": "python"}

    def _hash(self, **changes):
        declaration = dict(self.BASE, **changes)
        return freeze_from_task(ht.build_task(declaration)).hash

    def test_rewording_the_request_leaves_the_contract_identical(self):
        first = self._hash(request="layernorm fp32")
        second = self._hash(request="帮我写一个 layernorm，fp32 精度，8 行 32 列")
        assert first == second, (
            "request 的措辞改变了契约哈希 —— 说明判据层又在读自然语言了")

    def test_the_request_is_still_required_and_still_recorded(self):
        """`request` 不参与判据，但**仍然必填**：它是审计字段，不是可选装饰。"""
        with pytest.raises(ht.ToolError) as caught:
            ht.build_task({k: v for k, v in self.BASE.items()})
        assert caught.value.code == "request_required"

    def test_an_unresolved_semantic_marker_still_changes_the_task(self):
        """检测器是活着的：认不出的语义必须**看得见**，不是被静默丢弃。

        这条与上面两条不矛盾 —— 前者说「措辞不该有影响」，这条说「**声明的语义范围**
        有影响」。检测器不推断任何值，只标记「这里有未解析的语义」并让下游 fail closed。
        """
        plain = ht.build_task(dict(self.BASE, request="layernorm fp32"))
        marked = ht.build_task(dict(self.BASE, request="layernorm fp32, eps=1e-5 affine=True"))
        assert not plain.source.semantic_parameters.get("unresolved_request")
        assert marked.source.semantic_parameters.get("unresolved_request")

    def test_explicit_builtin_layernorm_epsilon_is_not_a_new_semantic(self):
        plain = self._hash(request="layernorm fp32")
        explicit = self._hash(request="layernorm fp32, eps=1e-5")
        assert explicit == plain
        changed = ht.build_task(dict(self.BASE, request="layernorm fp32, eps=1e-3"))
        assert changed.source.semantic_parameters.get("unresolved_request")
        with_affine = ht.build_task(dict(
            self.BASE, request="layernorm fp32, eps=1e-5 affine=True"))
        assert with_affine.source.semantic_parameters.get("unresolved_request")


class TestSemanticFieldsMustBeExplicit:
    """`operator` / `precision` 没有默认值：缺了就拒绝，不猜。"""

    def test_missing_operator_is_refused_with_an_actionable_list(self):
        with pytest.raises(ht.ToolError) as caught:
            ht.build_task({"request": "写个 layernorm", "precision": "fp32",
                           "shapes": [[8, 32]]})
        assert caught.value.code == "explicit_declaration_required"
        assert "operator" in caught.value.detail

    def test_an_operator_outside_the_closed_vocabulary_is_refused(self):
        with pytest.raises(ht.ToolError) as caught:
            ht.build_task({"request": "写个 x", "operator": "not_an_operator",
                           "precision": "fp32", "shapes": [[8, 32]]})
        assert caught.value.code == "unsupported_operator"

    def test_documented_defaults_are_reported_rather_than_silently_applied(self):
        """默认值可以存在，但必须**可见** —— 静默默认是「宿主以为 A、契约是 B」的另一条通道。"""
        declaration = {"request": "layernorm fp32", "operator": "layernorm",
                       "precision": "fp32", "shapes": [[8, 32]]}
        _, assumptions = parse_declaration(declaration)
        fields = {a.field for a in assumptions}
        assert {"dsl", "hardware", "framework", "min_speedup", "complexity"} <= fields
        prepared = ht.prepare(declaration, Path(tempfile.mkdtemp(prefix="absence-")))
        assert {row["field"] for row in prepared["assumptions"]} >= {"dsl", "hardware"}


class TestOneAuthorityForTheDeclarationVocabulary:
    def test_the_tool_whitelist_is_the_core_whitelist(self):
        """工具层的白名单不是一个副本，而是同一个对象。"""
        assert ht.ALLOWED_KEYS is ALLOWED_DECLARATION_KEYS

    def test_the_hardware_table_has_one_implementation(self):
        """硬件 → (CU, warp) 的映射只有一处；解析器那一份必须转调过去。"""
        from operator_agent.app import intent_parser
        source = io.open(intent_parser.__file__, encoding="utf-8").read()
        assert "hardware_profile" in source
        assert 'cu_map = {"nvidia_gpu"' not in source, (
            "解析器里又抄了一份硬件映射表 —— 两份表迟早会漂")

    def test_the_declaration_schema_is_versioned(self):
        assert DECLARATION_SCHEMA == "task-declaration-v1"
        with pytest.raises(DeclarationError) as caught:
            parse_declaration({"schema_version": "task-declaration-v0",
                               "request": "x", "operator": "relu",
                               "precision": "fp32", "shapes": [[2, 2]]})
        assert caught.value.code == "unsupported_schema_version"


class TestTheDrafterOnlyProposesWhatTheToolAccepts:
    """`normalize` 说「可用」的提案，`prepare` 必须真的收得下。

    两张精度表分开的后果实测过：`normalize` 对 `relu bf16` / `relu int8` 都返回
    `state.ok=true`，提案里就带着 bf16 / int8，而公开的 prepare schema 只收 fp32/fp16。
    宿主照着提案回填，当场违反工具契约 —— 而两边都自称是对的。
    """

    #: 形状按算子给：matmul 要 3 维，其余二维。形状错会让 prepare 因别的原因拒绝，
    #: 那样这条用例就测不到它想测的东西。
    PROMPTS = (('relu bf16', [[4, 8]]), ('relu int8', [[4, 8]]),
               ('relu fp16', [[4, 8]]), ('matmul fp32', [[4, 8, 8]]),
               ('layernorm fp16', [[4, 8]]), ('softmax fp32', [[4, 8]]))

    def test_every_proposal_marked_ok_survives_prepare(self, tmp_path):
        from operator_agent.app import hitl_tools as tools
        for prompt, shapes in self.PROMPTS:
            draft = tools.normalize_declaration({'request': prompt, 'shapes': shapes})
            proposed = dict(draft['proposed'])
            if not draft['state']['ok']:
                # 拒绝也要**可归因**：得说出是哪一格的取值不支持。
                assert draft['state']['unsupported_fields'], prompt
                continue
            proposed.pop('schema_version', None)
            prepared = tools.prepare(proposed, tmp_path / prompt.replace(' ', '-'))
            assert prepared['ok'] is True, prompt

    def test_the_two_vocabularies_are_one_list(self):
        """工具 schema 的精度枚举与本层的清单是同一份值，不是抄的。"""
        from operator_agent.app import mcp_server
        from operator_agent.core.task_declaration import SUPPORTED_PRECISIONS
        prepare = next(tool for tool in mcp_server._tool_definitions(host_mode=True)
                       if tool['name'] == 'operator_prepare')
        assert prepare['inputSchema']['properties']['precision']['enum'] == list(
            SUPPORTED_PRECISIONS)


class TestTheWorkflowSwitchBehavesAsDocumented:
    """默认值是一条架构决定，所以它要被钉住 —— 钉的是**现实**，不是愿望。

    2026-12-08：旧内层循环退役，`legacy` 工作流模式随之退役，只剩 `host` 一条路。
    此前 Python 侧默认是 `legacy`（正式路径靠捆包 `cordis.patch.yml` 设 `host`），
    理由是「独立 CLI 与裸跑保留原行为」—— 该依据已失效（那条无人值守流程没有
    真实用户），于是默认值与之一致，模式本身也退役。

    这几条守的是「不会悄悄漂」：默认值改了、模式名拼错了、或者旧启动器还指着
    已退役的模式 —— 都得有人看见。
    """

    def test_the_current_default_is_pinned(self, monkeypatch):
        from operator_agent.app import host_workflow
        monkeypatch.delenv("OPERATOR_AGENT_WORKFLOW", raising=False)
        assert host_workflow.DEFAULT_WORKFLOW == "host"
        assert host_workflow.enabled() is True

    def test_the_retired_legacy_mode_is_refused_not_silently_downgraded(self, monkeypatch):
        """旧启动器还指着 `legacy` 时必须**响**。

        静默降级到 host 的形状是：旧启动器以为自己跑的是无人值守内层循环，实际
        拿到的是普通验证 —— 读数会被当成整段运行的结果，且没有任何东西会红。
        """
        from operator_agent.app import host_workflow
        from operator_agent.app.hitl_tools import ToolError
        monkeypatch.setenv("OPERATOR_AGENT_WORKFLOW", "legacy")
        with pytest.raises(ToolError) as caught:
            host_workflow.mode()
        assert caught.value.code == "legacy_workflow_retired"

    def test_the_inner_generation_entry_is_gone_from_every_surface(self, monkeypatch):
        """退役不是「藏起来」，是**删掉**：清单、工具定义、CLI 入口都没有它。

        留着入口再拒绝调用，是另一种退役 —— 宿主会反复撞到它，工具面也仍然宣称
        有过这条路。
        """
        from operator_agent.app import mcp_server
        from operator_agent.app.hitl_tools import ToolError
        monkeypatch.delenv("OPERATOR_AGENT_WORKFLOW", raising=False)
        names = {tool["name"] for tool in mcp_server._tool_definitions()}
        assert names & {"operator_run", "operator_repair", "operator_bench"} == set()
        with pytest.raises(ToolError) as caught:
            mcp_server._call_tool("operator_run", {"run_dir": "x"})
        assert caught.value.code == "unknown_tool"

    def test_the_mode_can_be_scoped_without_leaking(self, monkeypatch):
        """`workflow_mode` 是限定作用域的：pytest 一个进程跑完，全局改 env 会串味。

        退役后只剩一个模式，所以「限定作用域」这条对 host 本身已无区别 ——
        但**不能**借它把作用域切进已退役的模式，那会让旧路径复活。
        """
        from operator_agent.app import host_workflow
        monkeypatch.delenv("OPERATOR_AGENT_WORKFLOW", raising=False)
        with pytest.raises(ValueError):
            with host_workflow.workflow_mode("legacy"):
                pass
        with host_workflow.workflow_mode("host"):
            assert host_workflow.enabled() is True
        assert host_workflow.enabled() is True

    def test_a_typo_in_the_mode_is_refused_not_defaulted(self, monkeypatch):
        """拼错模式名不许静默退回某个默认值 —— 那是「配了却没生效」的经典形状。"""
        from operator_agent.app import host_workflow
        from operator_agent.app.hitl_tools import ToolError
        monkeypatch.setenv("OPERATOR_AGENT_WORKFLOW", "hst")
        with pytest.raises(ToolError) as caught:
            host_workflow.mode()
        assert caught.value.code == "invalid_workflow"


class TestTheConductorIsNotReachableFromTheDeclaredPath:
    """`build_task` 不许把活儿委派给 Conductor —— 那是第二条生成路径。"""

    def test_build_task_does_not_construct_a_conductor(self):
        used = _imported_names(_function_tree(HITL, "build_task"))
        assert "Conductor" not in used


class TestTheRetiredInnerLoopFilesStayDeleted:
    """2026-12-08：旧内层循环**物理删除**（第二批）。

    退役名单在 [退役记录](../../docs/architecture/legacy-loop-retirement-20261208.md)
    的 §8.1 里逐个点名。这里的守卫和那份名单是同一份事实的两个副本 ——
    删了名单而不钉住文件，下一轮有人「顺手恢复一下」就是静默复活。
    """

    @pytest.mark.parametrize("rel", RETIRED_LOOP_FILES)
    def test_the_file_does_not_exist(self, rel):
        assert not (ROOT / rel).exists(), f"{rel} 已被退役物理删除，不得复活"

    def test_the_package_root_still_imports(self):
        """退役不许把包本身弄坏 —— 删的是旧循环，不是入口。"""
        import operator_agent  # noqa: F401

    def test_the_retired_names_are_not_importable(self):
        """从包根导入旧名字必须失败 —— 不是「导入成功但返回空」。"""
        import operator_agent

        for name in ("Conductor", "Router"):
            assert not hasattr(operator_agent, name), f"{name} 已退役，不得再从包根导出"