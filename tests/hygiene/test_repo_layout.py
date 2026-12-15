"""仓库布局守卫：根目录只放该放的，平铺目录不许无限长，缓存与产物不许入库。

为什么需要这一条：本仓 2.0 GB 的工作树里，1.0 GB 是 `output/`（审计证据）、
905 MB 是 `triton/`（本地检出），两者都在 `.gitignore` 里 —— 也就是说**没有任何
一次提交会提醒你**它们正在和源码同级膨胀，而 `git status` 永远是干净的。2026-10-30
的处置是把证据目录搬出仓库、仓内只留符号链接；这里把那件事的**结果**钉成检查，
顺便给三个平铺目录（`operator_agent/`、`benchmarks/`、`tests/`）设条目预算：
新增文件必须显式抬预算，而抬预算是一次可评审的 diff。
"""
import ast
import json
import os
import re
import subprocess
import tempfile
import unittest
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: 仓库根允许出现的东西。加新条目要连同这份清单一起改 —— 这正是目的：
#: 根目录是人的第一屏，它长出新东西应该是一次有意识的选择，不是 `_tmp.py` 随手一放。
ALLOWED_ROOT = {
    # 版本控制与宿主
    ".git", ".gitignore", ".github",
    # 构建与元数据
    "README.md", "LICENSE", "NOTICE", "MANIFEST.in", "THIRD_PARTY_NOTICES.md",
    "pyproject.toml", ".python-version", "config.example.yaml",
    # 源码与文档
    "operator_agent", "remote_scripts", "benchmarks", "tests", "docs",
    "integrations", "operator-dev-agent-design",
    # 2026-12-08：原来那三个根目录真机脚本（`test_nvidia_matmul.py` /
    # `test_nvidia_layernorm.py` / `test_nvidia_attention.py`）随旧内层循环退役删除 ——
    # 它们的整条流程是「自然语言 → 意图解析 → Conductor 调度」，Conductor 没了，脚本
    # 也没有可运行路径了。真机驱动现在都在 `benchmarks/drivers/` 下。
    # 被 .gitignore 覆盖的运行期/本地目录：允许存在，但不许入库
    "output", "logs", "debug", "triton", "config.yaml", "__pycache__",
    ".pytest_cache", ".pytest_tmp", ".uploads", ".trae-html-share-packages", ".DS_Store",
    ".venv", ".workbuddy",
    # 2026-12-06：编码工具的本机会话配置（`settings.local.json` 里的权限白名单）。
    # 与 `.workbuddy` 同族 —— 是这台机器的状态，不是仓库内容；`.gitignore` 里已忽略。
    ".claude",
}

#: **单层**条目预算：一个目录里直接放多少个 tracked 文件就到头了。
#: 2026-10-31 把 tests/（264 个平铺）与 benchmarks/（142 个平铺）按用途分了目录，
#: 这条守卫的职责从「总量别涨」变成「别再摊回一层」。
#: `operator_agent/` 还是 99 个平铺模块 —— 目标是 60 以内，分包的方案在
#: docs/design/repo-slimming-20261031.md 里，尚未执行。
#:
#: **棘轮只往下走**：删了文件就把预算调到实际数，让「删了」这件事在表上留痕。
#: 2026-12-08（旧内层循环退役，第二批）按这个口径把一批预算下调到了实际数 ——
#: 每一行旁边写清「为什么是这个数」，免得下一个读表的人以为是随手写的。
DIRECTORY_BUDGETS = {
    # 2026-12-08：6 → 4。`tests/` 只剩 conftest + fixtures/ + golden_regression.py + legacy/。
    "tests": 4,
    # 2026-12-08：220 → 179。旧内层循环带走了 40 个测试文件（它们钉的是那条主循环），
    # 另有若干文件被剪成库形态。剩下的 179 是实际数。
    # 2026-12-09：179 → 177（实际数）。`test_escalation.py` / `test_exhaustion.py`
    # 随两个判据模块一起退役（它们钉的就是那两件判据）；量具的「生产者事实」
    # 单独搬进 `test_hardware_fact_single_source.py`，没有跟着消失。
    # 2026-12-11：177 → 179（实际数）。昇腾机制那一片的两个测试文件：
    # `test_hap_anchor.py`（每用例解析算出的硬件锚定上限 = 性能那一轴的第二锚）
    # 与 `test_failure_knowledge.py`（负样本写者 + 近失清单 + 按阶段切分知识）。
    # 2026-12-11：179 → 180（实际数）。约束前移那一片的
    # `test_structural_constraints.py`（目标硬件的结构约束清单：生成侧看得见 +
    # 与检查侧同一个 smem 上界 + 缺席而非 0 + 落进上下文与回执）。
    "tests/unit": 180,
    # 2026-12-08：60 → 5（实际数）。这个预算从来没有反映过实际 —— 现在反映了。
    "tests/acceptance": 5,
    # 2026-12-08：10 → 6（实际数）。
    "tests/hygiene": 6,
    # 2026-12-08：新增行。`tests/legacy/` 只减不增（见该目录的 README），
    # 现在只剩 README —— 预算 1 钉住「别往里加」。
    "tests/legacy": 1,
    # 2026-12-08：10 → 7（实际数）。多出来的那个是 `benchmarks/_retired.py`：
    # 旧内层循环退役后真机驱动用得着的那一个显式报错入口。
    "benchmarks": 7,
    # 2026-12-08：25 → 24。`evidence_ablation_h20.py` 随它的实验对象（修复循环）一起退役。
    "benchmarks/drivers": 24,
    # 2026-12-08：4 → 2（实际数）。
    "operator_agent": 2,
    # 2026-12-08：30 → 29（实际数）。
    "operator_agent/core": 29,
    # 2026-12-08：36 → 35（实际数）。`decide/quality_pairing.py` 随配对实验退役。
    # 2026-12-09：35 → 33（实际数）。`decide/escalation.py`（升级门）与
    # `decide/exhaustion.py`（停滞出口的覆盖判据）随旧内层循环一起退役 ——
    # 它们的唯一生产读者是那个循环，读者没了它们自己也没读者了。
    # 2026-12-06 的那条注记仍然成立：这一层不能靠搬文件腾位置 ——
    # `run_contract.protocol_identity()` 按**路径**登记 `decide/` 下的模块，
    # `quality_evaluation.evaluator_identity()` 按**文件名**做哈希键。
    # v0.10 P1 adds profile_comparison.py for counter and L3 comparisons.
    "operator_agent/decide": 34,
    "operator_agent/execute": 20,
    # 2026-12-08：26 → 12（实际数）。`generate/` 下 11 个模块随旧内层循环退役，
    # 剩下 12 个是 host 路径真在用的那些（`host_context` / `prompt_manager` / …）。
    # 2026-12-11：12 → 13（实际数）。约束前移那一片新增
    # `structural_constraints.py`（目标硬件事实 → 生成侧的结构约束清单；生成侧与
    # 检查侧对 smem 上界用**同一个**口径，所以它住在能同时引用 core 与 decide 的
    # 这一层）。
    "operator_agent/generate": 13,
    # 2026-12-08：12 → 9（实际数）。`app/conductor.py` 与 `app/autonomous.py` 退役。
    # 2026-12-09：复现工具入口绑定 host 任务与原验证轮次。
    # 2026-12-11：9 → 11（实际数）。复现工具面新增两个入口：
    # `app/repro_tools.py`（按需数值复现的 observe/export）与
    # `app/training_repro_tools.py`（训练快照复现的 select/export/verify）。
    # 两个都是工具面的**薄壳**，真正实现在 `operator_agent/repro/` 下。
    "operator_agent/app": 11,
    # 2026-12-11：新增行。复现/观测/评测的执行层，从 `operator_agent/` 的平铺里分出来。
    # 13 个直接模块：输入规格、观测、导出、评测、封账、绑定与那张"选样尺"。
    "operator_agent/repro": 13,
    # 2026-12-11：新增行。SSH 传输与远端准备等基础设施。
    "operator_agent/repro/infra": 3,
    # 2026-12-11：新增行。**按字节**下发到目标卡的判定代码 —— 选样尺、参考实现与
    # 容差。进程内与远端跑的是同一段字节，两处各写一遍就会漂。
    "operator_agent/repro/shipped": 6,
    # 2026-12-07：框架验收层（取证据 / 交错测量 / 决定 → 下一步）从 `benchmarks/` 搬进
    # 发行包，成第六个层目录。搬的理由是发行边界：`benchmarks/` 是研究场，不进 wheel，
    # 留在那里等于这个能力只在仓库树里存在。老路径保留为转发壳（路径是契约身份）。
    # SSH 传输由独立的 remote.py 负责，model_forward.py 专注于两臂交错测量。
    "operator_agent/framework": 5,
    "operator_agent/framework/adapters": 4,   # __init__ + compare / sdpa_mha / softmax_head
    # 2026-12-08：62 → 55（实际数）。
    "docs/design": 55,
    # 2026-12-08：75 → 72（实际数）。
    "docs/research": 72,
    "docs/status": 51,            # v0.7.2：预算、生命周期、自动入口、封版与待办记录
    # 2026-12-08：8 → 5（实际数）。
    "docs/phase1": 5,
    # 2026-12-08：新增行。架构评审与退役记录住在这里（`docs/architecture/`），
    # 此前它没有预算 —— 于是「文档可以随便长」是默认状态。
    "docs/architecture": 8,
    # 2026-12-11：新增行。v09 训练复现链的方案、评审与两份 DSH 会话证据。
    "docs/v09": 5,
    # 2026-12-11：新增行。复现链的单元测试 —— 观测规格、选样、导出、复验与两条
    # DSH 驱动（Agent 侧与交付侧）。
    "tests/unit/repro": 8,
    # 2026-12-13：新增行。v0.12 真实模型负载那一片的单元测试 —— 真实捕获用例的
    # 契约、漂移拒收与线上字节。新目录按版本分，不摊回 tests/unit（那一层已经到
    # 预算上限，摊平守卫会直接失败）。
    "tests/unit/v012": 1,
    # 2026-12-13：新增行。v0.12 的文档与证据（原生基线、手写融合、自主优化会话、
    # 三方对比与两份探针的原始记录各两次运行）。按版本分目录，与 docs/v010 /
    # docs/v011 同一层。
    "docs/v012": 11,
}

#: 绝不该出现在 `git ls-files` 里的形态：缓存、构建产物、被搬走的证据目录。
FORBIDDEN_TRACKED = (
    re.compile(r"(^|/)__pycache__/"),
    re.compile(r"(^|/)\.pytest_cache/"),
    re.compile(r"(^|/)\.trae-html-share-packages/"),
    re.compile(r"\.pyc$"),
    re.compile(r"(^|/)\.DS_Store$"),
    re.compile(r"(^|/)dist/"),
    re.compile(r"(^|/)output/"),
    re.compile(r"(^|/)logs/"),
    re.compile(r"(^|/)triton/"),
    re.compile(r"(^|/)node_modules/"),
)


def tracked_files():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=str(ROOT),
                         capture_output=True, text=True, check=True).stdout
    return [name for name in out.split("\0") if name]


class TestRepoLayout(unittest.TestCase):

    def test_the_root_only_holds_known_entries(self):
        unknown = sorted(set(os.listdir(ROOT)) - ALLOWED_ROOT)
        self.assertEqual(unknown, [], (
            "根目录多了清单外的条目：%s\n"
            "要么它该进某个子目录，要么把它加进 ALLOWED_ROOT 并说明为什么该放根目录"
            % unknown))

    def test_cache_build_and_evidence_paths_are_never_tracked(self):
        hits = [name for name in tracked_files()
                if any(pattern.search(name) for pattern in FORBIDDEN_TRACKED)]
        self.assertEqual(hits, [], "这些路径不该被版本控制：%s" % hits[:10])

    def test_evidence_stays_out_of_the_worktree(self):
        """`output/` 只能是符号链接，或者干脆不存在。

        搬走的理由不是「占地方不好看」：1.0 GB 的证据与源码同级会让每次
        `git status`/`rg`/`find` 都扫过它，而这些证据本身需要的是**离线备份**，
        不是版本控制。搬走后仓内留链接，是为了让 94 处 `../../output/...` 文档链接
        和四个按绝对路径读证据的测试继续可用。
        """
        target = ROOT / "output"
        if not target.exists():
            return                      # fresh clone：没有证据目录是正常状态
        self.assertTrue(target.is_symlink(), (
            "output/ 又是实体目录了：证据应放在仓库外并在这里留符号链接；"
            "若确实要临时重跑实验，先迁移再跑，别把 1.0 GB 重新长回工作树"))

    def test_no_directory_piles_files_back_into_one_layer(self):
        """按**直接子文件数**算，不按递归总数 —— 摊回一层正是这次要防的退化。"""
        files = tracked_files()
        direct = {}
        for name in files:
            directory = name.rsplit("/", 1)[0] if "/" in name else ""
            direct[directory] = direct.get(directory, 0) + 1
        over = ["%s: %d > %d" % (d, direct.get(d, 0), budget)
                for d, budget in DIRECTORY_BUDGETS.items() if direct.get(d, 0) > budget]
        self.assertEqual(over, [], (
            "这些目录又摊平了：%s\n正确反应是分组，而不是把预算调大" % over))

    def test_the_evidence_pointer_is_documented(self):
        """搬走之后必须留下「证据在哪、怎么重建」的说明，否则下一个人找不到。"""
        note = ROOT / "docs" / "research" / "evidence-location.json"
        self.assertTrue(note.is_file(), "缺少证据位置说明：%s" % note)
        data = json.loads(note.read_text(encoding="utf-8"))
        self.assertIn("path", data)
        self.assertIn("why", data)
        self.assertTrue(data["path"].startswith("~"), "证据路径请写成家目录相对形式，别写死本机绝对路径")


#: 层按依赖顺序从低到高排列。向上导入按文件和目标层登记，新增或移除都会触发检查。
LAYER_ORDER = ("core", "decide", "execute", "framework", "generate", "app")
UPWARD_IMPORTS = {
    "core/candidates.py -> decide",
    "core/confirm.py -> decide",
    "core/contract.py -> decide",
    "core/corpus_admission.py -> decide",
    "core/environment.py -> decide",
    "core/execution_audit.py -> decide",
    "core/execution_audit.py -> execute",
    "core/run_contract.py -> decide",
    "core/run_contract.py -> generate",
    "core/schemas.py -> decide",
    "core/workload.py -> decide",
    "decide/oracle.py -> execute",
    "decide/quality_evaluation.py -> execute",
    "decide/quality_evaluation.py -> generate",
    "decide/quality_portfolio.py -> generate",
    "decide/quality_preflight.py -> execute",
    "decide/verifier.py -> execute",
    # 旧的框架模块命令通过此入口转发给 app 层的 CLI。
    "framework/from_run.py -> app",
    # 2026-12-08：旧内层循环退役，删掉两行陈旧登记 ——
    #   · `core/execution_audit.py -> generate`：那份 `full_l2_passed` 判据搬进了
    #     `core/execution_audit.py` 自己（判据住在判据层），不再向上依赖 generate。
    #   · `decide/quality_pairing.py -> execute`：整个文件随配对实验一起退役。
    # 陈旧行不许留着 —— 留着等于给一张越来越假的历史表（这条守卫自己就是这么写的）。
}


def _upward_imports(root=ROOT):
    package_root = root / "operator_agent"
    rank = {layer: index for index, layer in enumerate(LAYER_ORDER)}
    found = set()
    for layer in LAYER_ORDER:
        for path in sorted((package_root / layer).rglob("*.py")):
            relative_path = path.relative_to(package_root)
            package = ".".join(("operator_agent", *relative_path.parts[:-1]))
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if node.level:
                        module = resolve_name("." * node.level + module, package)
                    if module == "operator_agent":
                        modules = [f"{module}.{alias.name}" for alias in node.names]
                    else:
                        modules = [module]
                else:
                    continue
                for module in modules:
                    root_name, _, submodule = module.partition(".")
                    target = submodule.partition(".")[0]
                    if (root_name == "operator_agent" and target in rank
                            and rank[target] > rank[layer]):
                        found.add(f"{relative_path.as_posix()} -> {target}")
    return found


class TestLayerDirection(unittest.TestCase):
    """向上依赖的变动需要在登记表中显式审查。"""

    def test_upward_imports_do_not_grow(self):
        found = _upward_imports()
        new = sorted(found - UPWARD_IMPORTS)
        direction = " → ".join(reversed(LAYER_ORDER))
        self.assertEqual([], new, (
            "新增了向上依赖：%s\n"
            "层的方向是 %s。"
            "要用上层的函数请反转依赖（回调/参数注入），或把这条登记进 UPWARD_IMPORTS 并写明理由"
            % (new, direction)))

    def test_the_ratchet_table_has_no_stale_rows(self):
        """拆掉依赖也要来改表 —— 否则这张表会变成一份越来越假的历史。"""
        stale = sorted(UPWARD_IMPORTS - _upward_imports())
        self.assertEqual([], stale, "这些行已经不再是向上依赖了，请从 UPWARD_IMPORTS 删掉: %s" % stale)

    def test_nested_imports_resolve_to_their_target_layer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapters = root / "operator_agent" / "framework" / "adapters"
            adapters.mkdir(parents=True)
            imports = {
                "absolute_from.py": "from operator_agent.app.framework_accept import accept",
                "absolute_import.py": "import operator_agent.app",
                "root_from.py": "from operator_agent import app as application",
                "relative.py": "from ... import app",
                "same_layer.py": "from . import app\nfrom ..model_forward import measure",
            }
            for name, statement in imports.items():
                (adapters / name).write_text(statement + "\n", encoding="utf-8")
            self.assertEqual(_upward_imports(root), {
                "framework/adapters/absolute_from.py -> app",
                "framework/adapters/absolute_import.py -> app",
                "framework/adapters/root_from.py -> app",
                "framework/adapters/relative.py -> app",
            })


if __name__ == "__main__":
    unittest.main()
