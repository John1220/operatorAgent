"""构建期清单守卫：**一份手抄的名单**比没有名单更危险。

背景：JS 的模型预算门（`host-model-budget.mjs`）与 Python 的工具面各存一份同样的
七条工具名。Python 改了工具面，JS 那份不会响 —— 而它是判据。落后的名单不会让任何
东西编译失败，只会让那道门守着一个已经不存在的工具集，并且看起来一切正常。

现在：Python 在构建期生成 `integrations/dsh-operator/manifest.json`，JS 读它。
这个文件钉三件事：

1. **清单没腐烂** —— 提交在仓里的那份必须等于现算出来的那份。改了工具面忘了重新
   生成，这里就红。重新生成：`python -m operator_agent.app.mcp_server --emit-manifest`
2. **清单自洽** —— 声明的 host 工具必须真的被定义，标记与清单不许分家。
3. **没有第二份名单** —— JS 里不许再出现手抄的工具名数组；npm 必须把清单打进去。
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "integrations" / "dsh-operator"
MANIFEST = PLUGIN / "manifest.json"

from operator_agent import __version__ as package_version                  # noqa: E402
from operator_agent.app import mcp_server                                  # noqa: E402
from operator_agent.core.task_journal import OPERATIONS                     # noqa: E402
import yaml

REGENERATE = ("重新生成：python -m operator_agent.app.mcp_server --emit-manifest"
              "（改了任何工具 schema 都必须重跑）")


class TestTheManifestDoesNotRot:
    def test_the_committed_manifest_matches_a_fresh_generation(self):
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        fresh = mcp_server.build_manifest()
        assert committed == fresh, (
            "清单与工具面不一致 —— 工具改了但清单没重新生成。" + REGENERATE)

    def test_the_manifest_is_self_consistent(self):
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert mcp_server.manifest_problems(committed) == []

    def test_every_defined_tool_is_in_the_manifest(self):
        """反向也要成立：定义了却没进清单的工具，宿主永远看不到它。"""
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        defined = {tool["name"] for tool in mcp_server._tool_definitions(host_mode=True)}
        assert defined == {row["name"] for row in committed["tools"]}

    def test_the_host_tool_list_has_one_source(self):
        """清单里的 host_tools 就是 `HOST_TOOLS`，不是它的副本。"""
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert committed["host_tools"] == sorted(mcp_server.HOST_TOOLS)

    def test_the_manifest_describes_the_production_surface_only(self):
        """清单按**正式路径**（host 模式）枚举，legacy 三支不在里面。

        2026-12-08 起它们**已经退役**：不只是「清单不给」，而是运行时工具面里
        也没有了。此前那版纪律是「一处是不给清单，一处是给了也拒」；退役后这两处
        合成了「不存在」，所以这里断言的是「工具面里也没有」。
        """
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        names = {row["name"] for row in committed["tools"]}
        assert names == set(mcp_server.HOST_TOOLS)
        legacy = {"operator_run", "operator_repair", "operator_bench"}
        assert names & legacy == set()
        # 2026-12-08：旧内层循环退役，这三支**被删了而不是被藏起来** ——
        # 运行时工具面里也不该再有它们（否则清单与实际分家）。
        research = {tool["name"] for tool in mcp_server._tool_definitions(host_mode=False)}
        assert legacy & research == set(), "退役的工具仍在运行时工具面里"

    def test_the_manifest_names_what_must_not_be_exposed(self):
        """清单要说清「哪些工具存在但不该出现在正式路径上」。

        否则 JS 侧只能手抄一份排除名单 —— 又一张会漂的表，而且漂了不会响：
        它只在「本该排除某工具」的那条用例上静默变成空转。

        2026-12-08：旧内层循环退役后**没有**这类工具了，`legacy_tools` 因此为空 ——
        但这张表必须留着：它仍是「哪些工具存在但不该出现在正式路径上」的唯一出处，
        下次再加回兼容工具时，JS 侧要读它而不是手抄。
        """
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert committed["legacy_tools"] == []
        assert set(committed["legacy_tools"]) & set(committed["host_tools"]) == set()
        assert "operator_run" not in json.dumps(committed, ensure_ascii=False), (
            "退役的工具不该再出现在清单的任何一处")

    def test_the_plugin_reads_its_versions_from_the_manifest(self):
        """doctor 的「配对版本 / 工具契约」也**不许手抄** —— 清单里两个数都有。

        手抄的失效方向是反的，所以更难发现：Python 把契约 12 → 13（`operator` /
        `precision` 变必填、`operator_normalize` 出现），手抄的 12 不会让任何东西
        编译失败，只会让 `/op doctor` 在真机上报「工具契约 13 ≠ 期望 12」——
        用过期数字否掉了当场的正确工具面。
        """
        source = (PLUGIN / "index.mjs").read_text(encoding="utf-8")
        assert re.search(r'EXPECTED_TOOL_VERSION\s*=\s*\d+', source) is None, (
            "index.mjs 里又出现了手抄的工具契约号；从 MANIFEST.tool_version 取")
        assert re.search(r'PAIRED_PYTHON\s*=\s*"\d+\.\d+\.\d+"', source) is None, (
            "index.mjs 里又出现了手抄的配对版本；从 MANIFEST.package_version 取")
        assert "MANIFEST.tool_version" in source and "MANIFEST.package_version" in source
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert committed["tool_version"] == mcp_server.TOOL_VERSION
        assert committed["package_version"] == package_version

    def test_the_read_only_list_is_in_the_manifest(self):
        """只读集合也随清单发 —— 它是 JS 模型门的第三个手抄副本。"""
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert committed["read_only_tools"] == sorted(mcp_server.READ_ONLY_TOOLS)
        assert set(committed["read_only_tools"]) <= set(committed["host_tools"])


class TestTheJournalOperationsAgree:
    def test_the_plugin_accepts_the_job_operations_python_writes(self):
        source = (PLUGIN / "journal.mjs").read_text(encoding="utf-8")
        match = re.search(r"\bOPERATIONS\s*=\s*new\s+Set\(\s*\[(.*?)\]\s*\)", source, re.S)
        assert match is not None, "找不到 JS 账本校验的 operation 词表"
        plugin_operations = re.findall(r"['\"]([^'\"]+)['\"]", match.group(1))
        assert set(plugin_operations) == set(OPERATIONS)


class TestTheToolVersionIsPairedWithTheSchema:
    """`TOOL_VERSION` 手工改、`tools_hash` 由工具面算出来 —— 两者必须**成对**前进。

    只钉 `tool_version` 不够：改了任一工具 schema 却忘了升版本号，今天没有任何东西会红
    —— 清单会重新生成、`tools_hash` 跟着变，而版本号还是旧的。于是宿主按旧契约号以为
    工具面没变，`/op doctor` 也照样报「配对」。`tools_hash` 本身有消费方
    （`benchmarks/delivery/install_dsh.py` 核它与工具行一致），但没有一处把它和版本号
    绑在一起 —— 缺的正是这一格。
    """

    #: 版本号 → 那个版本号下的工具面哈希。升 `TOOL_VERSION` 时**追加**一行，旧行留着
    #: （历史配对可查）；改了 schema 而没升版本号 ⇒ 现算的哈希对不上该版本号那一行。
    PAIRED = {
        23: "53d67720df9660aa2cc1b3d5afb46a2d83fed2710075a7d83c9d7253850611ed",
        24: "588cbe81004ede49b09a4bb713a5b406a191b7ac9766349d37c250209c93a4f2",
        25: "9510f43e3f858c52c5b49459c09548bf3fad72c6db5bb05e6c2cb5d3feb1e882",
        26: "c764bd6a98cf196bacc143be94886d2fc6555ff72ff6a0c44fd3e3e5975ab4b5",
        27: "75b3c5f1e5f2aaae47b3b07d202f8a71ac80b669b0c928ce426479ea58569f45",
        28: "55c525d07838e501a103beea6bc0b4050ad4c43a1d813714bc7e0723dab4a05b",
        29: "ae7e8b50495cbbbbb3c54953e3d1e71d0f1a098b2ed4fe607328cb73e47a23ac",
        30: "cffe23fc9a45b94f855b60612f6702196dd032141020fe04a1b816537fd45cc0",
        31: "a0035b28da0f4471af9c3f7933f516e6dec3d68a2b793c98fb01c3dd3dccd3fd",
        33: "4182497fcf8a80d1f5010c764cc3c3d2ccfefafc7963300c093cb1503a6f00d0",
        34: "8e8c630be0c79f6d4349d4d370d5608460b2f88d766e41321d03d5cc3066358c",
        35: "8a688da90c12f83046601a3d335231a553843d25cf39f47ae9b614d4126ac77f",
        36: "8a688da90c12f83046601a3d335231a553843d25cf39f47ae9b614d4126ac77f",
        37: "203b59f491b0a2d0899be0e0d3d3f8f153f5dda0413ede11133787b86a623343",
        38: "7e3a420d924e931bc53491649498a150a8efef0283824740efc7564ebe1201b7",
        32: "493fcbebb053c7d1362cdb1aede96c10ada9ae40c71a920dbeeae365a40f369b",
    }

    def test_the_current_version_has_its_recorded_schema_hash(self):
        fresh = mcp_server.build_manifest()
        version = fresh["tool_version"]
        assert version in self.PAIRED, (
            "TOOL_VERSION %s 没有登记它对应的 tools_hash。\n"
            "升版本号时要在这里追加一行：%d: %r" % (version, version, fresh["tools_hash"]))
        assert fresh["tools_hash"] == self.PAIRED[version], (
            "工具面变了（tools_hash=%s）但 TOOL_VERSION 还是 %s。\n"
            "改了 schema 就必须升 TOOL_VERSION（operator_agent/app/hitl_tools.py）"
            "并在这里登记新配对 —— 否则宿主会按旧契约号以为工具面没变。"
            % (fresh["tools_hash"], version))


class TestTheDescriptionsOnlyNameToolsThatExist:
    """工具描述里提到的工具必须真的存在。

    这条是**我自己踩出来的**：`operator_prepare` 的 schema 曾经写着「拿不准就先调
    `operator_normalize` 起草一份」，而那个工具并不存在。宿主照着描述做会直接失败，
    而且没有任何东西会响 —— 描述是写给模型读的契约，读到不存在的工具名是一种
    不会被执行的错误。
    """

    #: 描述里出现、但**不是**工具名的 `operator_*` 词。
    NOT_TOOLS = {"operator_agent"}

    @staticmethod
    def _strings(node):
        """schema 里所有字符串（描述、字段描述、枚举……）。"""
        if isinstance(node, str):
            yield node
        elif isinstance(node, dict):
            for value in node.values():
                yield from TestTheDescriptionsOnlyNameToolsThatExist._strings(value)
        elif isinstance(node, list):
            for item in node:
                yield from TestTheDescriptionsOnlyNameToolsThatExist._strings(item)

    def test_every_named_tool_can_actually_be_called(self):
        """整个 inputSchema 一起扫，不止工具描述 —— 字段描述同样会被模型读到。"""
        tools = mcp_server._tool_definitions(host_mode=True)
        # 「提到」不等于「可调」：`candidate_origin` 的描述要解释「inner_fixer 是
        # operator_repair 的内层模型改的」，那是在讲归因词汇，不是叫模型去调。
        # 所以判据是「这个名字在**某个**模式里真的被定义过」，而不是「在 host 面里」。
        defined = {tool["name"] for mode in (True, False)
                   for tool in mcp_server._tool_definitions(host_mode=mode)}
        mentioned = set()
        for tool in tools:
            for text in self._strings(tool.get("inputSchema", {})):
                mentioned.update(re.findall(r"\boperator_[a-z_]+", text))
            mentioned.update(re.findall(r"\boperator_[a-z_]+", tool.get("description", "")))
        dangling = sorted(mentioned - defined - self.NOT_TOOLS)
        assert dangling == [], (
            f"工具描述里提到了不存在的工具 {dangling} —— 模型会照着调，然后失败")

    def test_the_instructions_point_at_the_drafter(self):
        """`instructions` 是宿主读的第一段契约，同样会提到工具名，同样会漂。

        2026-12-08：旧内层循环退役后只剩 `HOST_INSTRUCTIONS` 一份说明 ——
        server 现在无条件发它（`legacy` 工作流模式已退役）。
        """
        imported = set(re.findall(r"\boperator_[a-z_]+", mcp_server.HOST_INSTRUCTIONS))
        defined = {tool["name"] for mode in (True, False)
                   for tool in mcp_server._tool_definitions(host_mode=mode)}
        dangling = sorted(imported - defined - self.NOT_TOOLS)
        assert dangling == [], f"instructions 里提到了不存在的工具 {dangling}"

    def test_the_operator_field_points_at_the_drafter(self):
        """缺 `operator` / `precision` 时该去哪儿起草，字段描述里得说清楚。

        宿主是在读 `operator` 这一格时才发现自己不知道填什么的，入口就该在那里；
        只写在工具描述里，读者已经错过那一屏了。
        """
        prepare = next(tool for tool in mcp_server._tool_definitions(host_mode=True)
                       if tool["name"] == "operator_prepare")
        for field in ("operator", "precision"):
            described = prepare["inputSchema"]["properties"][field]["description"]
            assert "operator_normalize" in described, f"{field} 的描述没给起草入口"


class TestThereIsNoSecondCopyOfTheToolList:
    def test_the_js_budget_gate_reads_the_manifest(self):
        loader = (PLUGIN / "manifest.mjs").read_text(encoding="utf-8")
        assert "manifest.json" in loader, "加载器没有读清单文件"
        gate = (PLUGIN / "host-model-budget.mjs").read_text(encoding="utf-8")
        assert "MANIFEST.host_tools" in gate, "预算门没有从清单派生工具名单"

    def test_the_js_budget_gate_has_no_hand_written_tool_array(self):
        """手抄形状的守卫：出现连续两个工具名当字面量，就是第二份名单回来了。"""
        source = (PLUGIN / "host-model-budget.mjs").read_text(encoding="utf-8")
        hand_written = re.search(r'\[\s*"operator_\w+"\s*,\s*"operator_\w+"', source)
        assert hand_written is None, (
            "host-model-budget.mjs 里又出现了手写的工具名数组 —— "
            "那是第二份会漂的真相，应该从 MANIFEST.host_tools 派生")

    def test_the_npm_package_ships_the_manifest(self):
        """清单不进包，装了就等于没有 —— 而且会在装载期直接炸。"""
        package = json.loads((PLUGIN / "package.json").read_text(encoding="utf-8"))
        assert "manifest.json" in package["files"]

    def test_no_js_module_keeps_its_own_tool_array(self):
        """全仓扫：`test/` 之外任何 `.mjs` 都不许出现两个以上工具名的字面量数组。

        这是**唯一**拦得住「以后又抄一份」的形状。单点断言只能守住已经被收掉的那四处，
        拦不住第五处；逐个文件写断言又会随文件增减而腐烂。
        """
        pattern = re.compile(r'\[\s*"operator_[a-z_]+"\s*,\s*"operator_[a-z_]+')
        offenders = sorted(
            str(path.relative_to(ROOT))
            for path in PLUGIN.rglob("*.mjs")
            if "/test/" not in path.as_posix() and pattern.search(path.read_text(encoding="utf-8")))
        assert offenders == [], (
            f"这些 JS 模块还在手抄工具名单：{offenders} —— 应该从 manifest.mjs 派生")

    def test_every_js_consumer_imports_the_shared_loader(self):
        """四处曾经的手抄副本，现在都必须走 `manifest.mjs`。"""
        for name in ("host-model-budget.mjs", "host-session-lifecycle.mjs", "bin/setup.mjs"):
            source = (PLUGIN / name).read_text(encoding="utf-8")
            assert "manifest.mjs" in source, f"{name} 没有走共享加载器"

    def test_the_manifest_loader_is_shipped(self):
        package = json.loads((PLUGIN / "package.json").read_text(encoding="utf-8"))
        assert "manifest.mjs" in package["files"]

    def test_bind_tools_are_in_the_manifest(self):
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert committed["bind_tools"] == sorted(mcp_server.BIND_TOOLS)
        assert set(committed["bind_tools"]) <= set(committed["host_tools"])

    def test_the_bundle_actually_selects_the_mode_the_manifest_describes(self):
        """清单描述的是**host 模式**的工具面，捆包就必须真的选 host。

        v0.9 起 `host` 已是 Python 侧的默认，捆包这行是**显式重复**而不是唯一依据。
        这条仍然值得留：捆包若被改成 legacy，实际暴露的工具面与清单立刻分家，
        而这种分家不会让任何东西编译失败。
        """
        import yaml
        patch = yaml.safe_load((PLUGIN / "cordis.patch.yml").read_text(encoding="utf-8"))

        def find_env(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key == "OPERATOR_AGENT_WORKFLOW":
                        return value
                    found = find_env(value)
                    if found is not None:
                        return found
            elif isinstance(node, list):
                for item in node:
                    found = find_env(item)
                    if found is not None:
                        return found
            return None

        assert find_env(patch) == "host", (
            "捆包没有把 OPERATOR_AGENT_WORKFLOW 设成 host —— "
            "清单描述的是 host 模式工具面（十支），捆包若跑 legacy 就会暴露另一套")

    def test_a_manifest_from_another_build_is_refused_loudly(self):
        """schema 不认识就必须当场炸，不许降级成空集合（空集合 = 谁也不拦）。"""
        loader = (PLUGIN / "manifest.mjs").read_text(encoding="utf-8")
        assert "dsh-operator-manifest-v1" in loader
        assert "throw new Error" in loader
        # 拒绝的形状也要钉住：不许出现「读失败就退回空集合」这种降级。
        assert "?? []" not in loader and "|| []" not in loader, (
            "加载器出现了降级到空集合的写法 —— 空集合意味着谁也不拦")
