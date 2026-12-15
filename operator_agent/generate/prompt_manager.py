"""
Prompt 管理器
从 prompts/ 目录加载 .md 模板，支持 {{variable}} 占位符渲染
集成 skills/ 目录的 SKILL 规范，支持按 Agent 角色切片注入
"""

import re
from pathlib import Path
from typing import Optional

from ..decide.failure_route import ROUTE_KINDS
from ..generate.generation_spec import GENERATION_SPEC


# SKILL.md 中各 section 对应的 Agent 角色映射
# key = section 编号, value = 该 section 注入给哪些 Agent
_SKILL_SECTION_AGENTS = {
    "1": ["coder"],       # Prohibitions -> Coder (生成代码时必须遵守)
    "2": ["coder"],       # Required Patterns -> Coder
    "3": ["search"],      # Optimization Priority -> Search (优化时参考)
    "4": ["designer"],    # Tile Size Guidelines -> Designer (设计 tiling)
    "5": ["designer", "coder"],  # Common Patterns -> Designer + Coder
    "6": ["coder"],       # Correctness Checklist -> Coder
}

#: 阶段 → 技能分节。**排除**的判据是「这一节在这一阶段不适用」，不是「这一节没用」。
#:
#: 阶段名与 `generate/host_context.PHASES` 是同一批字符串（generate / repair / optimize）——
#: 那边已经按阶段选模板了，这边补上**知识**那一维：外部一手（AgenticCANN,
#: arXiv:2607.26661）的做法是「同一套知识按阶段只给一部分」，而不是把整套规则一次
#: 倒给模型。本仓原先只有**角色**这一维（designer / coder / search）。
#:
#: 三处排除各自的理由:
#: ① 优化优先级（第 3 节）不进 generate / repair —— 那两个阶段的目标是**算对**，
#:    不是算快; 先按「哪条更重要」去排性能, 正是把性能当正确性换的典型失败。
#: ② tile 选型指南（第 4 节）不进 repair —— 修复阶段面对的是**一个已定位的数值缺陷**,
#:    改 tile 不是修它的手段 (近失那一类: 改结构会掩盖错误的假设)。
#: ③ 正确性清单（第 6 节）不进 optimize —— 走到优化阶段说明正确性**已经确立**
#:    (没过的那一轮不会进这一阶段), 再倒一份检查清单是白占上下文。
#:
#: 第 1 节 (禁令) 与第 5 节 (常见模式) 三个阶段都要: 禁令永远成立, 模式在任何阶段
#: 都可能用到。**不传阶段时行为与从前逐字相同**（下面的 `phase=None` 分支）。
#: 失败状态 → 技能分节。状态取 `decide/failure_route.Route.kind`
#: (compile / numeric / performance / infra / silent), 它比**阶段**细一维: 同样是
#: repair 阶段, 「编不过」与「算错了」要的知识点根本不同 —— 数值正确性清单对一次
#: 编译失败没有意义 (它讲的是数值对不对, 不是能不能编过)。
#:
#: 空元组 = 任何状态都要。外部一手 (KOPE, arXiv:2608.25570) 的做法是「主动的、
#: 预算化的、**按状态条件化**的上下文装配」: token 从 15.9B 降到 1.113B 的同时
#: 通过率从 60.0% 升到 84.6%。
_SKILL_SECTION_STATES = {
    "1": (),
    "2": (),
    # 第 3 节 (优化优先级) **不按状态切** (评审 P2): 它已经由**阶段**限定在 optimize
    # 了, 而 optimize 阶段的内容**不依赖失败类型** —— 一次全通过的回执 (silent) 照样
    # 会进 optimize, 那时正是最需要这份调优指南的时候。此前写成 ("performance",) 的
    # 后果是: optimize + silent 把搜索角色**唯一**的那一节切掉了 (实测: 分节 = []),
    # 于是「成功的核要调快」这件事没有任何读物。
    # 状态过滤只用于**确实依赖失败类型**的内容 —— 目前只有第 6 节 (正确性清单: 数值
    # 失败时才需要) 与第 3 节曾经误用的一条。
    "3": (),
    "4": (),
    "5": (),
    "6": ("numeric",),
}

#: 分节的**优先级** (数字小的先留): 预算不够时从后往前丢。
#:
#: 顺序的依据是「丢了会不会让这一轮做错事」: 禁令与必守模式是**任何**代码都要守的
#: (丢了就可能写出会被反作弊拦下的核); 正确性清单是数值失败时的判据; 常见模式是
#: 写法参考; 优化优先级与 tile 选型是**调优**期的读物, 丢掉只影响效率不影响正确性。
_SKILL_SECTION_PRIORITY = {"1": 0, "2": 1, "6": 2, "5": 3, "3": 4, "4": 5}

_SKILL_SECTION_PHASES = {
    "1": ("generate", "repair", "optimize"),
    "2": ("generate", "repair", "optimize"),
    "3": ("optimize",),
    "4": ("generate", "optimize"),
    "5": ("generate", "repair", "optimize"),
    "6": ("generate", "repair"),
}


#: 段与段之间的分隔符 ("\n---\n") 占几个字节。
_SECTION_SEPARATOR_BYTES = len("\n---\n")


def _assembled_bytes(parts: list, overhead: int = 0) -> int:
    """装配出来的文本**实际**占多少字节。

    为什么按「装配后的长度」算而不是「各节长度之和」: 段与段之间还有分隔符, 标题
    (header) 也要占地方 —— 预算算的是**上下文里真正被占掉的字节**, 不是各节自己
    的身长之和。少算的部分正好落在「最紧的那一档」上, 而那一档恰恰是预算开始咬
    的地方。
    """
    bodies = [text for _sid, text in parts if text]
    if not bodies:
        return overhead
    return (overhead + sum(len(body.encode("utf-8")) for body in bodies)
            + _SECTION_SEPARATOR_BYTES * (len(bodies) - 1))


def _fit_budget(parts: list, budget: int, *, overhead: int = 0) -> tuple:
    """按优先级把分节塞进预算; 塞不下就**从后往前丢**, 并如实说丢了哪几节。

    为什么要有预算: 外部一手 (KOPE) 的结论是「主动的、预算化的上下文装配」优于被动
    堆砌 —— 省 token 与涨效果可以同时发生 (token −93%, 通过率 +24.6pp)。本仓此前
    只有一个整包上限 (40 KB), 超了就把模板正文**全**丢掉, 那不是预算化, 是全丢。

    两条纪律:
    ① **禁令永不丢** (优先级 0): 丢了它, 宿主可能写出会被反作弊拦下的核 ——
       那种失败比少一条知识贵得多。
    ② 丢的次序按优先级**从大到小**, 同优先级按节号, 所以结果可复算。

    `overhead` 是标题占的字节 (连同它后面那个换行): 它算进预算, 但它不是一节,
    所以永远丢不掉。`budget` 取不到或 <= 0 = **不限** (不是「什么都不给」——
    那会让禁令也丢, 与纪律 ① 冲突)。
    """
    if budget is None or budget <= 0:
        return list(parts), []
    kept = list(parts)
    if _assembled_bytes(kept, overhead) <= budget:
        return kept, []
    order = sorted(range(len(kept)),
                   key=lambda i: (-_SKILL_SECTION_PRIORITY.get(kept[i][0], 9), kept[i][0]))
    for index in order:
        if _assembled_bytes(kept, overhead) <= budget:
            break
        sec_id, text = kept[index]
        if _SKILL_SECTION_PRIORITY.get(sec_id, 9) == 0:
            continue                      # 禁令: 永不丢
        kept[index] = (sec_id, "")
    dropped = [sec_id for sec_id, text in kept if not text]
    return [(sec_id, text) for sec_id, text in kept if text], dropped


class PromptManager:
    """
    Prompt 模板管理器 + Skill 规范注入器

    - 从 prompts/ 目录加载 .md 模板
    - 从 skills/ 目录加载 SKILL 规范
    - render() 时自动注入对应 Agent 角色的 SKILL 片段
    - 支持 {{variable}} 占位符渲染
    - 支持 {{skill:<section>}} 语法在模板中显式引用 SKILL 片段

    使用方式:
        pm = PromptManager()
        prompt = pm.render("coder_generate_triton", kernel_type="matmul",
                          _agent_role="coder", block_m=64, ...)
    """

    def __init__(
        self,
        prompts_dir: Optional[str] = None,
        skills_dir: Optional[str] = None,
        skill_file: Optional[str] = None,
        generation_instructions: str = "",
    ):
        base = Path(__file__).resolve().parents[1]
        self._prompts_dir = Path(prompts_dir) if prompts_dir else base / "prompts"
        self._skills_dir = Path(skills_dir) if skills_dir else base / "skills"
        self._skill_file = skill_file
        self._generation_instructions = generation_instructions
        self._template_cache: dict[str, str] = {}
        self._skill_cache: Optional[dict[str, str]] = None

    def list_prompts(self) -> list[str]:
        if not self._prompts_dir.exists():
            return []
        return [f.stem for f in self._prompts_dir.glob("*.md")]

    def list_skills(self) -> list[str]:
        if not self._skills_dir.exists():
            return []
        return [f.name for f in self._skills_dir.glob("*.md")]

    # ------------------------------------------------------------------
    # Skill 加载
    # ------------------------------------------------------------------

    def _load_skill(self, skill_name: str) -> str:
        """加载并缓存完整 SKILL 文件"""
        path = self._skills_dir / f"{skill_name}.md"
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8").strip()

    def _parse_skill_sections(self, skill_content: str) -> dict[str, str]:
        """
        将 SKILL 文件按 ## N. 标题 切片为 {section_id: section_content}
        返回的 dict 可按 section 编号索引
        """
        sections: dict[str, str] = {}
        current_num = ""
        current_lines: list[str] = []

        for line in skill_content.split("\n"):
            # 匹配 "## 1. xxx" 或 "## 1 xxx" 格式
            m = re.match(r"^##\s+(\d+)\s*[.．]\s*", line)
            if m:
                if current_num and current_lines:
                    sections[current_num] = "\n".join(current_lines).strip()
                current_num = m.group(1)
                current_lines = [line]
            elif current_num:
                current_lines.append(line)

        if current_num and current_lines:
            sections[current_num] = "\n".join(current_lines).strip()

        return sections

    def _get_skill_for_agent(self, agent_role: str, skill_name: str,
                             phase: Optional[str] = None,
                             state: Optional[str] = None,
                             budget: Optional[int] = None) -> str:
        """
        根据 Agent 角色、**阶段**与**失败状态**筛选出相关的 SKILL 片段，拼接为注入文本。
        agent_role: "designer" / "coder" / "search"
        phase: "generate" / "repair" / "optimize"; None = 不按阶段切（与从前逐字相同）
        state: "compile" / "numeric" / "performance" / "infra" / "silent";
               None / 空串 = 不按状态切 (认不出状态就按「不切」处理)
        budget: 注入文本的字节上限; 超出时按优先级从后往前丢 (禁令永不丢)
        """
        # 只取文本的那条路 = `skill_material` 那条路的结果。**一个装配器**: 两份装配
        # 逻辑迟早会漂 (上次就漂过: 一份按角色选、一份按阶段选, 阶段那份没跟上),
        # 而漂了的代价是「宿主看到的技能」与「日志里记的技能」不一样。
        # 不传阶段/状态/预算时, 逐字与从前相同 (下头那条用例钉着)。
        return self.skill_material(agent_role, skill_name, phase=phase,
                                   state=state, budget=budget)["text"]

    def skill_material(self, agent_role: str, skill_name: str, *,
                       phase: Optional[str] = None,
                       state: Optional[str] = None,
                       budget: Optional[int] = None) -> dict:
        """选中哪些节、**丢了哪些节**、拼出来的文本。

        为什么丢了也要报: 「没丢」与「丢了但没说」在日志里长得一样, 而预算化装配的
        效果恰恰体现在「丢了哪几节」上 —— 只看最终文本的人看不出这次少了什么。
        """
        raw = self._load_skill(skill_name)
        if not raw:
            return dict(text="", sections=[], dropped=[], bytes=0)
        sections = self._parse_skill_sections(raw)
        if not sections:
            # 技能文件没有分节 ⇒ **切不动** (不知道哪一段是禁令), 于是整份给出。
            # 预算在这里不生效: 硬砍一刀就会砍掉禁令, 与「禁令永不丢」冲突。
            # `bytes` 如实报出体量, 由调用方 (宿主上下文) 自己决定要不要留。
            return dict(text=raw, sections=[], dropped=[], bytes=len(raw.encode("utf-8")))
        picked = []
        for sec_id, sec_content in sections.items():
            allowed_agents = _SKILL_SECTION_AGENTS.get(sec_id, [])
            if agent_role.lower() not in allowed_agents:
                continue
            if phase is not None:
                phases = _SKILL_SECTION_PHASES.get(sec_id)
                if phases and phase not in phases:
                    continue
            # `state` 取不到 (None / 空串) 或**认不出** (不在闭合词表里) ⇒ 不按状态切。
            # 认不出状态就少给知识是危险的方向 (少给的那两节正是数值判据与优化优先级),
            # 而多给不会致命 —— 所以「认不出」不许被当成「某个状态」。
            if state in ROUTE_KINDS:
                states = _SKILL_SECTION_STATES.get(sec_id, ())
                if states and state not in states:
                    continue
            picked.append((sec_id, sec_content))
        if not picked:
            return dict(text="", sections=[], dropped=[], bytes=0)
        header = f"> SKILL SPECIFICATION ({agent_role.upper()} role)"
        # 标题 (连同它后面那个换行) 也占上下文, 所以算进预算: 预算算的是**上下文里
        # 真正被占掉的字节**。
        overhead = len(header.encode("utf-8")) + 1
        kept, dropped = _fit_budget(picked, budget, overhead=overhead)
        text = header + "\n" + "\n---\n".join(body for _sid, body in kept)
        return dict(text=text, sections=[sid for sid, _ in kept], dropped=dropped,
                    bytes=len(text.encode("utf-8")))

    def get_skill_section(self, section_num: str, skill_name: Optional[str] = None) -> str:
        """获取指定 section 编号的 SKILL 片段（供模板 {{skill:N}} 引用）"""
        name = skill_name or self._skill_file
        if not name:
            return ""
        raw = self._load_skill(name)
        if not raw:
            return ""
        sections = self._parse_skill_sections(raw)
        return sections.get(section_num, "")

    # ------------------------------------------------------------------
    # Template 加载与渲染
    # ------------------------------------------------------------------

    def get_raw(self, name: str) -> str:
        if name in self._template_cache:
            return self._template_cache[name]
        path = self._prompts_dir / f"{name}.md"
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path}")
        content = path.read_text(encoding="utf-8").strip()
        self._template_cache[name] = content
        return content

    def render(self, name: str, **kwargs) -> str:
        """
        渲染模板，替换所有 {{key}} 为 kwargs 中的值。
        支持两种特殊占位符:
          - {{skill}}: 注入当前 Agent 角色的完整 SKILL 片段
          - {{skill:N}}: 注入 SKILL 的第 N 个 section
        需要 kwargs 中传入 _agent_role (designer/coder/search) 和
        _skill_name (如 "triton_skill")，否则不注入 SKILL。
        """
        template = self.get_raw(name)
        agent_role = kwargs.pop("_agent_role", None)
        skill_name = kwargs.pop("_skill_name", self._skill_file)

        def replacer(match: re.Match) -> str:
            key = match.group(1).strip()

            # 处理 {{skill}} 和 {{skill:N}} 语法
            if key == "skill":
                if agent_role and skill_name:
                    return self._get_skill_for_agent(agent_role, skill_name)
                return ""
            if key.startswith("skill:"):
                sec_num = key.split(":", 1)[1].strip()
                return self.get_skill_section(sec_num, skill_name)

            # 普通变量替换
            if key not in kwargs:
                return match.group(0)
            val = kwargs[key]
            return str(val) if val is not None else ""

        rendered = re.sub(r"\{\{(.+?)\}\}", replacer, template)
        # Template names also cover callers which do not pass _agent_role
        # (notably Fixer); no new placeholder or per-call opt-in is required.
        if (name.startswith(("designer_", "planner_", "coder_", "fixer_", "search_"))
                or agent_role in ("designer", "planner", "coder", "fixer", "search")):
            prefix = GENERATION_SPEC
            if self._generation_instructions:
                prefix += "\n\n" + self._generation_instructions
            return prefix + "\n\n" + rendered
        return rendered

    def reload(self, name: Optional[str] = None):
        if name:
            self._template_cache.pop(name, None)
        else:
            self._template_cache.clear()
        self._skill_cache = None

    def __repr__(self) -> str:
        prompts = self.list_prompts()
        skills = self.list_skills()
        return (f"PromptManager(templates={len(prompts)}, "
                f"skills={len(skills)}, dir={self._prompts_dir})")
