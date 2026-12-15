"""目标硬件事实 → **生成侧**的结构约束清单。

为什么有它: `prompts/designer_sketch.md` 已经在问「每 SM 的共享内存多少」「每 SM 最大
线程数」「最大 blocks per SM」, 而**上下文里此前没有这些数** —— 宿主拿一份 raw 模板
(`rendering=raw_reference_template_not_messages`) 去组装消息, 占位符填不上就只能留空
或猜。于是生成侧与检查侧各用各的: 检查侧 (`decide/resource_check`) 拿 caps 的 smem
上界去拒一个放不下的核, 生成侧**根本不知道有上界**。

这份清单是「约束前移」的那一步: 把**同一份硬件事实**投影成生成侧能用的话, 并且用
**同一个口径** —— 生成侧与检查侧对同一个数达成一致, 两边才不会各说各话。

三条纪律:

1. **缺证据 ≠ 0**: 认不出的键**缺席** (不补默认值)。0 会被读成「一点都放不下」,
   而事实是「这个上界我们不知道」—— 那正是 `decide/resource_check.smem_limit_bytes`
   把 None 与 0 分开的原因, 这里沿用同一条纪律。
2. **出处随值走**: 清单带 `source` (规格行 / 任务声明的档)。「出处就是可信度」是本仓
   认硬件事实的老规矩 (`verifier._PEAK_SOURCE` 那一族)。
3. **只搬事实, 不搬判据**: 这里**不新增任何门**。约束被违反要不要拒, 那是判定层的
   事; 本模块只让生成侧**看得见**这些约束。

为什么放在 generate 层: 它是**给生成侧用的话** (模板占位符填的就是这些键), 而它要的
事实住在 core (caps)、口径住在 decide (smem 上界)。generate 在这两层之上, 于是可以
直接引用它们, 不必把数字抄第二遍。
"""

from __future__ import annotations

from typing import Optional

from ..core.hardware_caps import (UnknownHardware, canonical_hardware_key,
                                  get_caps_for_target, row_source)
from ..decide.resource_check import smem_limit_bytes

#: 清单里可能出现的键。**键名与模板占位符同名** (`prompts/designer_sketch.md`):
#: `shared_mem_kb` / `max_threads_per_sm` / `max_blocks_per_sm` / `warp_size`。
#: 宿主拿这份清单去填模板, 键名不一致就是两份词表 —— 那正是「各说各话」的开始。
#:
#: 键的语义 (这里是**定义**, 别处只引用):
#: * `shared_mem_kb` / `smem_budget_bytes` —— 每 SM 的共享内存 (KB) 与**检查侧用的
#:   字节上界**。两者是同一个事实的两种写法: 检查侧的口径是 `int(kb * 1024)` (不是
#:   `int(kb) * 1024`), 所以**字节那个必须由检查侧那个函数给** —— 小数 KB 时两者差
#:   一整 KB, 而「生成侧按 KB 自己乘」正是会让两边对不上的那一步。
#: * `max_threads_per_sm` / `max_blocks_per_sm` —— occupancy 的两个上界。
#: * `warp_size` —— 一个 warp/sub-group 多少线程。**tile 必须是它的倍数**。
#: * `vector_width_bytes` —— 原生向量加载宽度 (字节)。
#: * `registers_per_thread` —— 每线程寄存器上限 (超了 spill)。
#: * `l2_cache_kb` —— 工作集装不装得进 L2 (影响 tile 大小, 不影响能不能跑)。
#: * `launch_floor_us` —— 空闲卡上 launch 的地板 (低于它的数是派发开销, 不是核慢)。
#: * `launch_floor_basis` —— 那个地板的**测量口径** (空闲 GPU / L2 冲刷)。同一条地板
#:   两种口径差 4 倍, 而卡表里两行各自用的是不同口径 ⇒ 口径必须跟着值走, 否则读的人
#:   不知道手上那个数是哪种 (评审 P3)。
#: * `supported_dsls` —— 这张卡认哪些 DSL (目标不认的 DSL 写出来也跑不了)。
#: * `compute_capability` —— 算力档 (Triton 支持下限由它判)。
CONSTRAINT_KEYS = (
    "shared_mem_kb", "smem_budget_bytes", "max_threads_per_sm", "max_blocks_per_sm",
    "warp_size", "vector_width_bytes", "registers_per_thread", "l2_cache_kb",
    "launch_floor_us", "launch_floor_basis", "supported_dsls", "compute_capability",
)

#: 规格行这一层能给的键 (卡表的行) 与任务声明档那一层能给的键 (声明里就那两样)。
#: 卡表认不出这张卡时, 后者之外的一切**一律缺席** (不编): 缺席的键列在返回值的
#: `unknown` 里 —— 缺证据 ≠ 0, 而 0 会被读成「一点都放不下」。


def _positive_int(value) -> Optional[int]:
    """认得出正整数 ⇒ 它; 否则 None (不是 0: 0 会被读成「一点都放不下」)。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and value != int(value):
        return None
    number = int(value)
    return number if number > 0 else None


def _values_from_caps(caps) -> dict:
    """规格行 → 约束值。

    ⚠️ **表里没写的字段沿用 `HardwareCaps` 的保守默认值** (max_threads_per_sm=2048、
    registers_per_thread=255 ……)。那不是「这张卡实测出来的数」, 是本仓在认不出时
    采取的保守值 —— 所以这一层的 `source` 写 `caps_table`, 而不是「实测」。
    """
    values = {}
    budget = smem_limit_bytes(caps)
    if budget is not None:
        # 检查侧 (预检 / 剪枝) 用的就是这个上界: 生成侧与检查侧对同一个数达成一致,
        # 两边才不会各说各话 (这里**不重算** int(kb*1024), 那是口径的第二份实现)。
        values["smem_budget_bytes"] = budget
        values["shared_mem_kb"] = int(getattr(caps, "shared_mem_per_sm_kb", 0) or 0)
    for key, field in (("max_threads_per_sm", "max_threads_per_sm"),
                        ("max_blocks_per_sm", "max_blocks_per_sm"),
                        ("warp_size", "sub_group_size"),
                        ("vector_width_bytes", "vector_width_bytes"),
                        ("registers_per_thread", "registers_per_thread"),
                        ("l2_cache_kb", "l2_cache_size_kb")):
        number = _positive_int(getattr(caps, field, 0))
        if number is not None:
            values[key] = number
    floor = getattr(caps, "launch_floor_us", None)
    if isinstance(floor, (int, float)) and not isinstance(floor, bool) and floor > 0:
        values["launch_floor_us"] = float(floor)
    basis = str(getattr(caps, "launch_floor_basis", "") or "")
    if basis:
        values["launch_floor_basis"] = basis
    dsls = sorted(str(d) for d in (getattr(caps, "supported_dsls", None) or ()))
    if dsls:
        values["supported_dsls"] = dsls
    cc = str(getattr(caps, "compute_capability", "") or "")
    if cc:
        values["compute_capability"] = cc
    return values


def _values_from_declared(target) -> dict:
    """任务声明档 → 约束值。

    ⚠️ 这是**声明**的档 (`core.task_declaration.hardware_profile` 按硬件名取的家族档),
    不是核实过的卡: 卡表里没有这个卡时, 家族档与它的**保守默认值**兜底。所以这一层
    只给声明里有的那两样, 且 `source` 写 `declared_profile`。

    ⚠️ 单位: 声明里的 `vector_width` 是**位** (128 位 = 16 字节 = float4), 而卡表的
    `vector_width_bytes` 是**字节**。直接抄会得到 128 字节的向量宽度 —— 比真的宽 8 倍,
    于是「按向量宽度取 tile」会算错。这里显式换算, 不把两种单位混进同一个键。
    """
    values = {}
    warp = _positive_int(getattr(target, "warp_size", 0))
    if warp is not None:
        values["warp_size"] = warp
    bits = _positive_int(getattr(target, "vector_width", 0))
    if bits is not None and bits % 8 == 0:
        values["vector_width_bytes"] = bits // 8
    return values


def _hint_keys(caps, card: str, values: dict) -> list:
    """哪些值只是**提示** —— 不是这张卡的硬约束。

    两种来源:

    ① **整行未核**: 卡表那一行的出处带 ⚠ (示例配置 / 未核 / 出处未记录) ⇒ 那一行的
       所有数都不是核实过的规格 (`ascend910b` 那一行就是「示例配置」)。
    ② **继承来的默认值**: 表里**没写**的字段沿用 `HardwareCaps` 的保守默认值 ——
       那是本仓在认不出时采取的保守值, **不是**这张卡的实测。哪一行写了哪些字段由
       `HardwareCaps.declared_fields` 记着 (`_row()` 填的)。

    为什么要在清单里标出来 (评审 P3): 宿主拿 `max_threads_per_sm=2048` 当「这张卡的
    上界」, 于是据此排 tile —— 而那个数可能只是默认值, 或者是示例配置里的占位。
    标成提示, 它就还是**提示**: 宿主可以参考, 但不能拿它当硬约束。
    """
    hints = set()
    if row_source(card).startswith("⚠"):
        hints |= set(values)
    declared = set(getattr(caps, "declared_fields", ()) or ())
    for key, field in (("max_threads_per_sm", "max_threads_per_sm"),
                       ("max_blocks_per_sm", "max_blocks_per_sm"),
                       ("warp_size", "sub_group_size"),
                       ("vector_width_bytes", "vector_width_bytes"),
                       ("registers_per_thread", "registers_per_thread"),
                       ("l2_cache_kb", "l2_cache_size_kb"),
                       ("shared_mem_kb", "shared_mem_per_sm_kb")):
        if key in values and field not in declared:
            hints.add(key)
    return sorted(hints)


def _observed_row(observed_hardware: str, declared: str, dsl: str = "") -> tuple:
    """机器上**探测到**的那个型号 → 卡表里对应的那一行 (认不出或不相容 ⇒ 空)。

    为什么要有这条路: 声明常常给的是**族名** ("nvidia_gpu" / "ascend"), 而卡表按
    **具体型号**分行 ⇒ 族名在卡表里没有对应行, 生成侧于是**只拿到声明里有的那两样**
    (warp / 向量宽), smem 上界、每 SM 最大线程数、blocks per SM **全部缺席** ——
    正是第三片 (约束前移) 要补的那个缺口, 在族名声明下**原样还在**: 生成侧看不见、
    检查侧 (真机上按探测到的型号取 caps) 看得见, 于是失败发生在最贵的地方。

    ⚠️ **只借「同族」的那一行**: 声明说 "ascend" 而机器上是 NVIDIA H20 (拿 H20 当
    开发台), 那**不能**把 H20 的数当成昇腾的约束发布出去 —— 核是要往昇腾上跑的。
    判据用 **vendor**: 声明名以那一行的 vendor 开头 (同一族的族名) 才借。
    声明若是**具体型号** (卡表里本来就有行), 一律用声明那行 —— 观测到的是开发台,
    不是目标。

    返回: (行键, 该行的 caps) 或 ('', None)。
    """
    row = canonical_hardware_key(str(observed_hardware or ""))
    if not row:
        return "", None
    try:
        caps = get_caps_for_target(row, dsl)
    except UnknownHardware:
        return "", None
    vendor = str(getattr(caps, "vendor", "") or "").lower()
    name = str(declared or "").lower()
    if not vendor or not name.startswith(vendor):
        return "", None
    return row, caps


def structural_constraints(target, observed_hardware: str = "") -> dict:
    """目标硬件的**结构约束清单** (生成侧用)。

    入参是 `core.schemas.TargetSpec`。返回:

        {"values": {...}, "source": ..., "card": ..., "provenance": ...,
         "hints": [...], "unknown": [...], "note": ..., "observed_hardware": ...}

    * `values` —— 键 → 值。键名与模板占位符同名 (见 `CONSTRAINT_KEYS`)。
    * `source` —— `caps_table` (卡表里的规格行) / `declared_profile` (任务声明的档)。
    * `card` —— 认出的那张卡 (规范键; 认不出时是原样的硬件名)。
    * `hints` —— **只是提示**的那些键: 整行未核 (示例配置) 或继承来的默认值。宿主
      可以参考, 但**不能拿它们当硬约束** (评审 P3)。
    * `provenance` —— **这个数凭什么**。「出处就是可信度」是本仓认硬件事实的老规矩:
      昇腾那一行标着「示例配置」, 没有出处跟着走的话, 它会被当成**这张卡的事实**
      发布出去。
      ⚠️ 开头 = **这个数没有可核的硬件出处**: 卡表那一行未核 / 示例 / 未记录, 或者
      这个数干脆来自任务声明的家族档 (卡表里没有这张卡)。**不带** ⚠️ = 那一行是
      核实过的规格行。
      「未核」的两档要用 `source` 区分 (`caps_table` / `declared_profile`) ——
      两档都是「没有可核的硬件出处」, 但一档是表里的行, 另一档是声明。
    * `unknown` —— **缺席**的那些键 (缺证据 ≠ 0: 缺席才是「不知道」)。
    * `observed_hardware` —— 机器上**探测到**的型号 (声明给的是族名时, 用它认出那一行);
      没有观测就**缺席** (不是空串)。

    为什么清单里没有「违反要不要拒」: 那是判定层的事 (`decide/resource_check`)。
    本模块只让生成侧**看得见**约束 —— 看得见与要不要拦是两件事。
    """
    hardware = str(getattr(target, "hardware", "") or "")
    dsl = str(getattr(target, "dsl", "") or "")
    observed = str(observed_hardware or "").strip()
    try:
        caps = get_caps_for_target(hardware, dsl)
    except UnknownHardware:
        caps = None
    borrowed = ""
    if caps is None:
        # 卡表里没有**声明的这张卡** ⇒ 先看机器上探测到的是哪一张 (族名声明的常见情形)
        row, row_caps = _observed_row(observed, hardware, dsl)
        if row_caps is not None:
            caps, borrowed = row_caps, row
    if caps is None:
        # 卡表里没有这张卡 ⇒ 用任务声明的家族档, 并**说清**那是声明档。
        source = "declared_profile"
        card = hardware
        values = _values_from_declared(target)
        # ⚠️ 标记 = 「这个数没有可核的硬件出处」。卡表里**没有这张卡** ⇒ 那两个数
        # (warp_size / vector_width_bytes) 没有任何硬件出处跟着, 所以标出来。
        # 不标的后果很具体: 家族名 "ascend" 的声明档说 warp=16, 而卡表里
        # "ascend910b" 那行说 32 —— 两张表互相矛盾; 不标就分不清哪个是核实过的,
        # 而「按 ⚠️ 过滤可信度」的读法会把声明档排在示例配置那一行**之上**。
        provenance = "⚠️任务声明的家族档 (卡表里没有这张卡; 不是核实过的卡)"
        note = "只有声明就有的那两样 (warp_size / vector_width_bytes); 其余一律缺席"
    else:
        source = "caps_table"
        card = canonical_hardware_key(hardware) or hardware
        if borrowed:
            # 声明给的是族名, 用的是机器上探测到的那一行 ⇒ 卡键与出处都跟**那一行**走。
            card = borrowed
        values = _values_from_caps(caps)
        # **这一行的出处随值走**: 上一片把卡表事实投影成约束之后, 「示例配置」那一行
        # (ascend910b) 会被当成**这张卡的事实**发布出去 —— 除非出处跟着走。
        # 行键与出处键同源: `canonical_hardware_key` 与 `get_caps_for_target` 共用
        # `_match_known_key` ⇒ 这里报出来的出处一定是**命中的那一行**的出处。
        provenance = row_source(card)
        note = "表里没写的字段沿用 HardwareCaps 的保守默认值 (不是这张卡的实测)"
        if borrowed:
            note += ("; 声明给的是族名 %r, 机器上探测到的是 %r ⇒ 用卡表里 %r 那一行"
                     % (hardware, observed, borrowed))
    unknown = sorted(k for k in CONSTRAINT_KEYS if k not in values)
    # 哪些值只是**提示**: 整行未核 (示例配置) 或继承来的默认值。宿主可以参考, 但不能
    # 拿它们当硬约束 (评审 P3)。
    hints = _hint_keys(caps, card, values) if caps is not None else sorted(values)
    manifest = dict(values=values, source=source, card=card, unknown=unknown,
                    provenance=provenance, hints=hints, note=note)
    if observed:
        manifest["observed_hardware"] = observed
    return manifest
