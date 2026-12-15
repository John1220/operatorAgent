"""可达上界: 从已有产物聚合「这台卡到底跑到过多少」(缺口 3 的分母, doc 51 §五 A 片)

为什么不是公式而是聚合: doc 42 量出可达上界是**按 shape 索引的一条曲线**, 标量分母装不下;
doc 48 又量出「离标称峰值还有多远」把「厂商手写核也到不了标称」混了进来 (94.7% vs 86.8%)。
所以分母只能从**这台卡自己的读数**里长出来。原料是 #63 (`b0505b1`) 才落进血缘的
`iteration_history[].roofline` + `gflops`。

一个曲线点的算法 (不需要新字段):
    有效带宽 GB/s = gflops / arithmetic_intensity
因为 AI = FLOPs / Bytes ⇒ FLOPs/s ÷ (FLOPs/Byte) = Byte/s。这是**有效**带宽
(按理论传输量算的), 与 roofline 的横轴同口径, 不是 profiler 计数 —— 所以它可比,
但它不是硬件实测的 HBM 利用率。

三条纪律 (每条对应本仓已经犯过的一个错):

1. **只有 `measurement_validity == "valid"` 的读数有资格定义天花板。** doc 50 §7.4 那批
   全是 `uninformative` (launch 地板占 70~72%) —— 拿它们当上限会把派发开销当成「这台卡的
   可达速率」。被排除的条数**照样报出来**: 「拒了 0 条」与「压根没被问」不许长得一样 (doc 48)。
2. **样本不够就拒绝给百分数**, 并仍然给原始散布 (doc 48 那条「分母 <4 拒绝打印百分数」)。
   这不是保守, 是因为一个 n=1 的「可达上界」会被下游当分母用, 而它的失效方式是**静默的**。
3. **没有轴的产物算「没有轴」, 不算「速率为 0」** (缺键 ≠ 零值, doc 49 §7.9 那条三态纪律)。

跑法 (读一份 output 树, 只打印事实, 不改任何判决):
    /usr/bin/python3 -B -m operator_agent.achievable [output_dir]
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# 一个格子至少要几个样本才允许打印百分数 —— 与 doc 48 的 `MIN_DENOMINATOR` 同一个数,
# 故意不注释成「经验值」: 它是个**门槛**, 改它就是在改判决资格, 必须显式。
MIN_SAMPLES_FOR_PCT = 4


@dataclass(frozen=True)
class Key:
    hardware: str
    precision: str
    kernel_type: str
    ai: float        # 算术强度, 按**观测值**分组; doc 51 §六 第 1 条: 分档还没定, 所以不分档
    l2_band: str     # "fits_l2" / "exceeds_l2" / "unknown"


def _model_of(hw_name, cc) -> str:
    """曲线点的硬件身份 = **设备型号** (不是架构号)。

    为什么: H20 与 H100 的 compute capability **都是 9.0** —— 用 cc 当身份, 两张卡的
    读数落进同一个格子, 于是「这台卡实测到过多少」这个分母会**串卡** (评审 P2:
    「点的硬件键取 compute capability, H20 和 H100 同为 9.0」)。分母串卡的失效方式是
    **静默**的: 报出来的仍是「一个上界」, 只是它不属于这台卡。

    认不出型号时**分三档** (评审 P3):
    1. **认得出的型号** ⇒ 用规范键 (卡表里的那一行; 例如 "NVIDIA H20" → "h20");
    2. **有名字但卡表不认** ⇒ 保留**规范化后的那个名字** (例如 "NVIDIA H200" →
       "nvidiah200") —— 它虽然不是核实过的规格, 但**它是这台设备的身份**; 把它塞进
       `cc:` 桶就是把它和「只剩架构号的旧记录」混在一起 (评审 P3: H200 / GH200 /
       空名三份回执都落进 cc:9.0, 于是不同设备被并成了一个上界);
    3. **连名字都没有** ⇒ 退回**带前缀的架构号** (`"cc:" + cc`), 与型号格**分开**:
       那批读数留在自己那一格, 不与任何型号混 (评审: 「旧记录仅有架构号时单独保留」)。
       前缀是为了让它**不可能**与一个型号键撞上。
    """
    name = str(hw_name or "").strip()
    cc = str(cc or "").strip()
    if name:
        try:
            from .hardware_caps import canonical_hardware_key
            key = canonical_hardware_key(name)
        except Exception:                               # noqa: BLE001 — 认不出就是认不出
            key = None
        if key:
            return key
        try:
            from .hardware_caps import _normalized_hardware
            normalized = _normalized_hardware(name)
        except Exception:                               # noqa: BLE001 — 认不出就是认不出
            normalized = ""
        if normalized:
            return normalized            # 有名字: 保留它自己的身份 (不混进 cc 桶)
    if cc:
        return "cc:" + cc
    return name.lower() or "unknown"


@dataclass
class Cell:
    key: Key
    bandwidth_gbs: list[float] = field(default_factory=list)
    gflops: list[float] = field(default_factory=list)
    excluded: dict = field(default_factory=dict)   # 档位 -> 被排除的条数

    @property
    def n(self) -> int:
        return len(self.bandwidth_gbs)

    def peak_bandwidth_gbs(self) -> float | None:
        return max(self.bandwidth_gbs) if self.bandwidth_gbs else None

    def spread_pct(self) -> float | None:
        """同一格子内 max/min 相对中位的散布。样本 <2 时是 None (不是 0.0)。"""
        return spread_pct_of(self.bandwidth_gbs)


def _l2_band(bytes_transferred: float | None, l2_cache_kb: float | None) -> str:
    """工作集是否溢出 L2。缺任何一侧都返回 "unknown", 不猜。

    只做两档 (doc 51 §四 吸纳 ②): 四层 hierarchical roofline 需要每层各自的标定与读者,
    而今天这条链上只有一个轴。
    """
    if not bytes_transferred or not l2_cache_kb:
        return "unknown"
    return "fits_l2" if bytes_transferred <= l2_cache_kb * 1024.0 else "exceeds_l2"


def points_from_rounds(rounds: Iterable[dict]) -> list[tuple[Key, float, float, str]]:
    """把一轮的血缘记录换成 (格子, 有效带宽, gflops, 档位)。

    没有 `roofline` 键、没有 `gflops`、或 AI <= 0 的轮次**直接不产点** —— 调用方要单独
    统计「没有轴」的条数, 所以这里不吞成 0。

    **一轮可以有多个点**: 主 case 一条, `case_rooflines` 里每个形状各一条 ——
    「可达上界按形状索引」这条曲线要的就是每个形状各一个读数, 只收主 case 的话它只
    长一个形状 (那正是 doc 42 说它「按 shape 索引」却长不出来的原因)。
    """
    out = []
    for r in rounds or ():
        kernel_type = str(r.get("kernel_type") or "")
        out.extend(_points_of(r.get("roofline"), r.get("gflops"),
                              r.get("measurement_validity"), kernel_type))
        for _case_key, entry in (r.get("case_rooflines") or {}).items():
            if not isinstance(entry, dict):
                continue
            out.extend(_points_of(entry.get("roofline"), entry.get("gflops"),
                                  entry.get("measurement_validity"), kernel_type))
    return out


def _points_of(axes, gflops, validity, kernel_type) -> list:
    """一组 (轴, 速率, 档位) → 一个曲线点; 读不出来 ⇒ **不产点** (不是产一个 0)。"""
    if not isinstance(axes, dict) or not axes or not gflops:
        return []
    ai = axes.get("arithmetic_intensity") or 0.0
    if ai <= 0:
        return []
    key = Key(hardware=_model_of(axes.get("hw_name"), axes.get("hw_compute_capability")),
              precision=str(axes.get("compute_used") or ""),
              kernel_type=kernel_type,
              ai=round(float(ai), 4),
              l2_band=_l2_band(axes.get("bytes_transferred"),
                               axes.get("l2_cache_size_kb")))
    return [(key, float(gflops) / float(ai), float(gflops), str(validity or ""))]


def collect(artifacts_dir: str | Path) -> tuple[dict, dict]:
    """扫一棵产物树, 返回 (格子表, 统计)。

    统计里必须有「读不到」的那一类: 一个聚合器只报它成功读到多少, 就又是一份「算了没人读」。
    """
    root = Path(artifacts_dir)
    cells: dict[Key, Cell] = {}
    stats = {"result_files": 0, "rounds": 0, "no_axes": 0, "invalid_points": 0,
             "by_validity": {}, "unreadable_files": 0}
    for path in sorted(root.rglob("result.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stats["unreadable_files"] += 1
            continue
        stats["result_files"] += 1
        rounds = data.get("iteration_history") or []
        for r in rounds:
            r.setdefault("kernel_type", ((data.get("task") or {}).get("source") or {})
                         .get("kernel_type", ""))
        stats["rounds"] += len(rounds)
        pts = points_from_rounds(rounds)
        if not pts:
            stats["no_axes"] += len(rounds)
            continue
        for key, bw, gf, validity in pts:
            stats["by_validity"][validity or "(空)"] = \
                stats["by_validity"].get(validity or "(空)", 0) + 1
            cell = cells.setdefault(key, Cell(key=key))
            if validity == "valid":
                cell.bandwidth_gbs.append(bw)
                cell.gflops.append(gf)
            else:
                # 排除不等于消失: 被排除的条数本身就是「这批机时够不够」的答案
                cell.excluded[validity or "(空)"] = cell.excluded.get(validity or "(空)", 0) + 1
                stats["invalid_points"] += 1
    return cells, stats


def report(cells: dict[Key, Cell], stats: dict) -> list[str]:
    """只打印有资格的话。没有可信样本时**明说测不到**, 不给一个看着像数的 0。"""
    lines = [f"产物 {stats['result_files']} 份 / 轮 {stats['rounds']} 条 / "
             f"没有轴的轮 {stats['no_axes']} 条 / 读不动的文件 {stats['unreadable_files']} 份",
             f"档位分布: {stats['by_validity'] or '(一个点都没有)'} / "
             f"被排除(不足以定义天花板)的点: {stats['invalid_points']} 个"]
    if not cells:
        lines.append("可达上界: **一个格子都没有** —— 产物里没有带 roofline 轴的轮次。"
                     "这不是 0, 是测不到。")
        return lines
    trusted = {k: c for k, c in cells.items() if c.n > 0}
    if not trusted:
        lines.append(f"可达上界: **测不到** —— {len(cells)} 个格子里没有一个有 valid 读数 "
                     f"(全被档位门挡住)。分母需要先补机时, 不是先补公式。")
        return lines
    for key, cell in sorted(trusted.items(), key=lambda kv: str(kv[0])):
        if cell.n >= MIN_SAMPLES_FOR_PCT:
            spread = cell.spread_pct()
            pct = f"  散布 {spread:.1f}%" if spread is not None else ""
        else:
            pct = f"  (样本 {cell.n} < {MIN_SAMPLES_FOR_PCT}, 拒绝打印任何百分数)"
        lines.append(f"  {key.kernel_type or '?'} / 卡={key.hardware or '?'} / "
                     f"{key.precision or '?'} / AI={key.ai} / L2={key.l2_band}: "
                     f"峰值有效带宽 {cell.peak_bandwidth_gbs():.1f} GB/s, "
                     f"n={cell.n}, 排除 {sum(cell.excluded.values())} 个{pct}")
    lines.extend(_band_lines(trusted))
    return lines


def _band_lines(trusted: dict) -> list[str]:
    """按**数量级**看的那一段: 这是新形状唯一能问到的分母。

    逐位格子只对逐位相同的形状成立, 所以新形状问不到任何东西; 幂次带把「一个形状
    一个格子」并成「一个数量级一个格子」, 样本才攒得够、门才开得了。
    """
    merged = band_cells(trusted)
    if not merged:
        return []
    lines = ["  按数量级 (幂次带) 合起来看:"]
    for key, cell in sorted(merged.items(), key=lambda kv: str(kv[0])):
        if cell.n >= MIN_SAMPLES_FOR_PCT:
            spread = cell.spread_pct()
            pct = f"  散布 {spread:.1f}%" if spread is not None else ""
            top = f"{cell.peak_bandwidth_gbs():.1f} GB/s"
        else:
            pct = f"  (样本 {cell.n} < {MIN_SAMPLES_FOR_PCT}, 拒绝给上限)"
            top = "测不到"
        lines.append(f"  {key.kernel_type or '?'} / 卡={key.hardware or '?'} / "
                     f"{key.precision or '?'} / AI∈[{key.ai:g}, {key.ai * 2:g}) / "
                     f"L2={key.l2_band}: {top}, n={cell.n}, "
                     f"排除 {sum(cell.excluded.values())} 个{pct}")
    return lines


def spread_pct_of(points) -> float | None:
    """一组速率的 max/min 相对中位的散布 (%). 样本 <2 时是 None (不是 0.0)。

    中位取排序后的**中间位** (不是平均值): 一个离群的高点不该把「稳不稳」这个读数
    拉平。样本少的时候给 None 而不是 0.0 —— 「只有一个样本」与「所有样本一样」是两件事。
    """
    values = [float(v) for v in (points or ())]
    if len(values) < 2:
        return None
    values.sort()
    mid = values[len(values) // 2]
    return None if mid <= 0 else (values[-1] - values[0]) / mid * 100.0


#: 一个曲线点算术强度的**分档**: 幂次带 (2 的幂), 返回带的下沿。
#:
#: 为什么需要它: `Key.ai` 是**逐位**的算术强度, 于是「这台卡实测到多少」这件事
#: **只对逐位相同的形状**成立 —— 新形状的 AI 不会与任何旧格子逐位相等, 它的格子
#: 永远是 n=0, 聚合器于是永远说「测不到」。那正是 doc 42 那条曲线被说成「按 shape
#: 索引」的原因: **没有分档, 就没有能给新形状当分母的那一格**。
#:
#: 幂次带是**可复算的规则**, 没有任何拟合出来的边界: 带下沿 = 2^floor(log2(AI))。
#: 边界落在数量级上, 不落在某个经验常数上 —— 与 roofline 的两条轴 (算力 / 带宽)
#: 本来就按数量级分档是同一件事。
def ai_band(ai) -> float | None:
    """算术强度 → 幂次带的下沿。取不到输入 ⇒ None (不猜)。"""
    if isinstance(ai, bool) or not isinstance(ai, (int, float)):
        return None
    value = float(ai)
    if not math.isfinite(value) or value <= 0:
        return None
    return 2.0 ** math.floor(math.log2(value))


def band_key(key: "Key") -> "Key":
    """逐位格子 → 幂次带格子 (只换 ai 那一维, 其余维度不动)。"""
    edge = ai_band(key.ai)
    if edge is None or edge == key.ai:
        return key
    return Key(key.hardware, key.precision, key.kernel_type, edge, key.l2_band)


def band_cells(cells: dict) -> dict:
    """把逐位格子汇成**幂次带**格子: 同带、同其余维度的点合并成一个格子。

    逐位格子是「一个形状一个格子」, 样本天然只有 1 —— 合并到带上之后, 一台卡跑过
    几十个形状就能在每个数量级上攒够样本, `MIN_SAMPLES_FOR_PCT` 那道门才可能开。
    被排除的条数**照样累加** (排除不等于消失)。
    """
    out: dict = {}
    for key, cell in (cells or {}).items():
        target_key = band_key(key)
        target = out.setdefault(target_key, Cell(key=target_key))
        target.bandwidth_gbs.extend(cell.bandwidth_gbs)
        target.gflops.extend(cell.gflops)
        for tier, count in (cell.excluded or {}).items():
            target.excluded[tier] = target.excluded.get(tier, 0) + count
    return out


def ceiling_in_band(cells: dict, *, hardware: str, precision: str,
                     kernel_type: str, ai, l2_band: str) -> dict:
    """这个数量级上, 这台卡实测到的最高有效带宽 (GB/s) —— 三态, 缺证据从不说 0。

    * `measured` —— 样本够 (≥ `MIN_SAMPLES_FOR_PCT`): 给出上限、样本数与散布;
    * `insufficient` —— 这一带有样本但**不够**: **不给上限** (doc 48 那条「分母 <4
      拒绝打印百分数」; 一个 n=1 的「可达上界」会被下游当分母用, 而它的失效方式是
      **静默的**);
    * `unmeasured` —— 这一带一个点都没有 (不是 0, 是测不到)。

    `excluded` 报的是**被档位门挡掉的条数**: 「拒了 0 条」与「压根没被问」不许长得
    一样 (doc 48)。

    ⚠️ **`l2_band` 是必填**: 上界必须**按 L2 档位**查 (评审 P2)。工作集装得进 L2 的点
    与装不进的点走的不是同一条带宽曲线; 两档的样本并在一起算, 会出现「每档都不够
    样本、合并后却够」—— 门槛 (样本数) 被合并绕过, 而被合并出来的那个上界**两边都
    不代表**。
    """
    edge = ai_band(ai)
    empty = dict(status="unmeasured", ceiling_gbs=None, n=0, excluded=0,
                 spread_pct=None, band=edge)
    if edge is None:
        empty["reason"] = "算术强度不可用 ⇒ 分不出数量级"
        return empty
    pooled = [cell for key, cell in band_cells(cells).items()
              if key.hardware == hardware and key.precision == precision
              and key.kernel_type == kernel_type and key.ai == edge
              and key.l2_band == l2_band]
    if not pooled:
        empty["reason"] = "这一带没有这个 (硬件, 精度, 算子, L2 档位) 的读数"
        return empty
    points = [b for cell in pooled for b in cell.bandwidth_gbs]
    excluded = sum(sum(cell.excluded.values()) for cell in pooled)
    if len(points) < MIN_SAMPLES_FOR_PCT:
        return dict(status="insufficient", ceiling_gbs=None, n=len(points),
                    excluded=excluded, spread_pct=spread_pct_of(points), band=edge,
                    reason=(f"样本 {len(points)} < {MIN_SAMPLES_FOR_PCT}, 拒绝给上限: "
                            f"一个 n=1 的上界会被下游当分母用, 而它的失效方式是静默的"))
    return dict(status="measured", ceiling_gbs=max(points), n=len(points),
                excluded=excluded, spread_pct=spread_pct_of(points), band=edge)


def attainment_in_band(cells: dict, *, hardware: str, precision: str,
                        kernel_type: str, ai, l2_band: str,
                        actual_bandwidth_gbs) -> float | None:
    """候选的速率离「这台卡实测可达」有多远 (%), 读不到分母就返回 None。

    **它是一根读数, 不是判决**: 出口 (`reference_ceiling_reached`) 仍然只认实测的
    参考下界。缺分母 (样本不够 / 这一带没测过) ⇒ None, 不返回 0。

    `l2_band` 必填, 与 `ceiling_in_band` 同一条纪律 (上界按档位查)。
    """
    ceiling = ceiling_in_band(cells, hardware=hardware, precision=precision,
                              kernel_type=kernel_type, ai=ai, l2_band=l2_band)
    if ceiling.get("status") != "measured":
        return None
    actual = actual_bandwidth_gbs
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return None
    if not math.isfinite(float(actual)) or float(actual) <= 0:
        return None
    top = ceiling.get("ceiling_gbs")
    if not isinstance(top, (int, float)) or top <= 0:
        return None
    return float(actual) / float(top) * 100.0


def main(argv: list[str]) -> int:
    target = argv[1] if len(argv) > 1 else "output"
    cells, stats = collect(target)
    print(f"\n{'=' * 66}\n可达上界聚合 (doc 51 §五 A 片)  来源: {target}\n{'=' * 66}")
    for line in report(cells, stats):
        print(line)
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
