"""配方库与硬件能力表之间的结构一致性守卫。

这一类缺陷不会让测试变红, 只会让配方**永远选不出来**或让 plan() 直接崩:

  1. 配方写 `requires_caps: has_tma=True`, 而 HardwareCaps 上没有 has_tma 字段
     → getattr 默认 False → 该配方在任何硬件上都不会被选中。R-MATMUL-07 的
     `registers_per_thread >= 255` 就是这么死掉一整条优化的 (字段存在, 但值恒为
     上限 255, 条件恒假)。
  2. 配方写 `requires_caps: compute_capability >= 90`, 而该字段是字符串 "9.0"
     → 数值比较抛 TypeError, 打断整轮 plan()。
  3. 别处 (skill 文档 / 代码注释) 引用 R-MATMUL-12, 而配方库里没有这一条
     → Coder prompt 里每轮都出现一个「关键性能优化」, Planner 永远选不出来。

三者共同点: 静默失效, 没有任何运行期信号。所以只能靠结构性断言守住。
"""

import ast
import dataclasses
import os
import re
import unittest

from operator_agent.core.hardware_caps import _KNOWN_HARDWARE, HardwareCaps
from operator_agent.core.schemas import TilingStrategy
from pathlib import Path

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECIPE_MD = os.path.join(REPO_ROOT, "operator_agent", "skills",
                         "optimization_recipes.md")
SKILLS_DIR = os.path.join(REPO_ROOT, "operator_agent", "skills")

_RECIPE_ID = re.compile(r"^###\s+(R-[A-Z]+-\d+)\s*:", re.MULTILINE)
_RECIPE_REF = re.compile(r"\bR-[A-Z]+-\d+\b")
_CAPS_FIELD_NAMES = {f.name for f in dataclasses.fields(HardwareCaps)}


def _recipe_text() -> str:
    with open(RECIPE_MD, encoding="utf-8") as fh:
        return fh.read()


def _recipe_ids() -> set:
    return set(_RECIPE_ID.findall(_recipe_text()))


def _recipe_blocks() -> dict:
    """{recipe_id: 该条配方的正文} —— 按 `### R-XXX-NN:` 切分。"""
    text = _recipe_text()
    ids = list(_RECIPE_ID.finditer(text))
    blocks = {}
    for i, m in enumerate(ids):
        end = ids[i + 1].start() if i + 1 < len(ids) else len(text)
        blocks[m.group(1)] = text[m.start():end]
    return blocks








class TestRecipeCrossReferences(unittest.TestCase):
    """条件 3: 仓库里出现的每个 R-XXX-NN 都必须在配方库里真实存在。"""

    def test_no_dangling_recipe_id_anywhere_in_repo(self):
        known = _recipe_ids()
        dangling = {}
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs
                       if d not in {".git", "__pycache__", "triton", "logs",
                                    "node_modules", ".venv"}]
            for fn in files:
                if not fn.endswith((".md", ".py")):
                    continue
                path = os.path.join(root, fn)
                rel = os.path.relpath(path, REPO_ROOT)
                if rel == os.path.relpath(__file__, REPO_ROOT):
                    continue        # 本文件的 docstring 里有示例 ID
                try:
                    with open(path, encoding="utf-8") as fh:
                        body = fh.read()
                except (UnicodeDecodeError, OSError):
                    continue
                for rid in set(_RECIPE_REF.findall(body)) - known:
                    dangling.setdefault(rid, []).append(rel)
        self.assertEqual(
            {}, dangling,
            f"引用了配方库里不存在的配方 ID (Planner 永远选不出来): {dangling}")

    def test_recipe_ids_are_unique(self):
        ids = _RECIPE_ID.findall(_recipe_text())
        dupes = {i for i in ids if ids.count(i) > 1}
        self.assertEqual(set(), dupes, f"配方 ID 重复: {dupes}")






class TestSkillDocsReferenceOnlyRealRecipes(unittest.TestCase):
    """skills/ 下的其它文档若点名推荐某条配方, 也必须是真的。"""

    def test_coder_skill_references_resolve(self):
        known = _recipe_ids()
        for fn in os.listdir(SKILLS_DIR):
            if not fn.endswith(".md") or fn == os.path.basename(RECIPE_MD):
                continue
            with open(os.path.join(SKILLS_DIR, fn), encoding="utf-8") as fh:
                body = fh.read()
            missing = set(_RECIPE_REF.findall(body)) - known
            self.assertEqual(set(), missing,
                             f"{fn} 引用了不存在的配方: {sorted(missing)}")


class TestRecipeFileStructureIntact(unittest.TestCase):
    """编辑配方文件时容易顺手吃掉一个 `## ` 分节标题 (真实发生过一次)。"""

    EXPECTED_SECTIONS = [
        "Matmul / GEMM 优化配方", "通用 (算子无关) 优化配方",
        "Softmax 优化配方", "LayerNorm 优化配方",
        "Element-wise 优化配方", "Reduction 优化配方",
        "优化阶梯 (Curriculum)", "新硬件适配指南",
    ]

    def test_all_top_level_sections_present_and_ordered(self):
        with open(RECIPE_MD, encoding="utf-8") as fh:
            found = [m.group(1).strip()
                     for m in re.finditer(r"^##\s+(.+)$", fh.read(), re.MULTILINE)]
        self.assertEqual(self.EXPECTED_SECTIONS, found)

    def test_every_recipe_has_the_five_required_fields(self):
        required = ("applies_to", "applies_when", "priority",
                    "requires_caps", "expected_impact")
        for rid, block in _recipe_blocks().items():
            for field in required:
                self.assertIn(f"**{field}**", block, f"{rid} 缺字段 {field}")

    def test_recipe_file_is_valid_utf8_and_no_tabs(self):
        with open(RECIPE_MD, encoding="utf-8") as fh:
            text = fh.read()
        self.assertNotIn("\t", text, "配方文件里出现 tab, Markdown 缩进会错乱")


if __name__ == "__main__":
    unittest.main()


class TestPdlRecipeDoesNotFailItsOwnCompile(unittest.TestCase):
    """配方不许教模型写一个编译不过的装饰器。

    2026-11-04 真机：配方原写 `@triton.jit(launch_pdl=True)`，而 triton 3.7.1 的
    `jit()` 没有这个参数 ⇒ 照抄的候选 L1 必挂，且当时还被判成 infra_retry。
    """

    def test_decorator_form_of_launch_pdl_never_appears(self):
        from pathlib import Path
        text = Path(__file__).resolve().parents[2].joinpath(
            'operator_agent/skills/optimization_recipes.md').read_text(encoding='utf-8')
        self.assertNotIn('@triton.jit(launch_pdl', text.replace(' ', ''),
                         '配方又在教装饰器带 launch_pdl：triton.jit() 不接受它，候选必编译失败')
        self.assertIn('launch_pdl=True', text,
                      '启动点的写法不见了：PDL 只在那里生效')
