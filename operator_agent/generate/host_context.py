"""Domain materials for host-owned model requests, without rendering messages.

The host owns conversation, prompt composition, model calls and iteration. This
module only projects frozen facts and versioned guidance. It never materializes
test values, creates an execution backend, reads credentials or calls a model.
"""
from __future__ import annotations

from dataclasses import asdict
import math
import re

from ..core.contract import freeze_from_task
from ..core.run_contract import code_hash, digest, json_value
from ..core.schemas import VerificationLevel, VerificationResult
from .generation_context import wrapper_calling_convention
from .generation_spec import GENERATION_SPEC, generation_spec_identity
from .prompt_manager import PromptManager
from .optimize_diagnoser import diagnose_optimization
from .repair_diagnoser import diagnose_candidate
from .structural_constraints import structural_constraints


CONTEXT_SCHEMA = 'operator-host-context-v1'
PHASES = ('generate', 'repair', 'optimize')
BACKENDS = ('fake', 'mock', 'local', 'ssh')
MAX_CONTEXT_BYTES = 40 << 10


class ContextSizeError(ValueError):
    """Required materials still exceed the context budget after optional sections were dropped."""


#: 技能分节最多占上下文预算的几成。**四分之一**, 显式写出来而不是拍脑袋:
#: 技能是「规则」不是「事实」—— 事实再多也得让规则有地方摆, 而规则被挤掉的后果
#: (写出会被反作弊拦下的核) 比少几条事实贵。
#: 今天最宽的一组选择 (generate/repair 的 coder) 是 7953 字节, 余量约 2.3 KB ——
#: 技能文件再长一点, 这道预算就会开始咬 (按优先级从后往前丢, 并报出丢了哪几节)。
SKILL_BUDGET_SHARE = 0.25
#: 近失候选源码最多占上下文预算的几成。**十分之一**: 它是**可选材料** (有它更好,
#: 没有也能修), 而事实与规则不能被它挤掉 —— 挤掉的后果比少一份近失候选贵。
NEAR_MISS_BUDGET_SHARE = 0.1
#: 最多取几份近失候选 (新到旧)。**有界**: 语料里同一个算子可能积了很多份, 而宿主
#: 一次只需要一两个起点。
NEAR_MISS_LIMIT = 3
#: 从库里先取**多少份**进筛选 (池子)。它必须**大于**最终名额, 否则「排除当前源码」
#: 与「超预算」会先把名额占满, 后面装得下的那份**根本没进过筛选** (评审 P2: 一份
#: 较早的短源码 + 两份较新的 4.5 KB 源码 ⇒ 最终名单**空**)。取 4 倍: 够挡住
#: 「当前源码 + 几份超预算的」, 又不把整个语料搬进内存。
NEAR_MISS_POOL = 4 * NEAR_MISS_LIMIT
MAX_SOURCE_BYTES = 256 << 10
_DTYPES = dict(bf16='bfloat16', fp16='float16', fp32='float32', fp64='float64', int32='int32', int64='int64')
_METRICS = ('max_error', 'max_rel_error', 'matched_ratio', 'bad_elements',
            'compared_elements', 'coverage', 'reference_nonfinite',
            'median_time_ms', 'baseline_time_ms', 'speedup_vs_baseline', 'gflops')

# ── 性能事实的有界投影 (optimize 阶段的输入) ──
# 这三张白名单分开写的原因: 标量/布尔/文本的**三态**语义不同 —— 缺键 = 没观测,
# 不许补默认值 (`_METRICS` 同一条纪律)。布尔只认 `type(...) is bool`,
# 免得 `isinstance(True, int)` 把一个 True 当成 1 搬进标量位。
_PERF_SCALARS = ('speedup_vs_baseline', 'baseline_time_ms', 'median_time_ms', 'gflops',
                 'gflops_utilization_pct', 'bandwidth_utilization_pct',
                 'arithmetic_intensity', 'ridge_point',
                 'launch_dominance', 'launch_floor_us',
                 'dispersion_iqr_over_median', 'dispersion_max_over_median')
_PERF_BOOLS = ('measurement_can_gate', 'measurement_can_disable_recipe',
               'measurement_can_count_stagnation', 'dispersion_exceeded',
               'benchmark_contaminated')
_PERF_ROOFLINE_TEXT = ('bound_type', 'compute_used', 'compute_path_evidence', 'memory_used', 'hw_name')
_PERF_ROOFLINE_BOOLS = ('reference_lower_bound', 'peak_trusted',
                       # 粗估标记 (attention 的 AI 是粗估模型): 带着它, 宿主
                       # 才知道那个上限带折扣 —— 与 HAP 那个读法配套。
                       'coarse_estimate')
_PERF_ROOFLINE_SCALARS = ('hw_peak_gflops', 'hw_peak_bandwidth_gbs',
                           # HAP 锚 (每用例解析算出的硬件锚定性能上限): 与上面的
                           # `hw_peak_gflops` 是**两个不同的分母** —— 后者是全局峰值,
                           # 前者是「这个用例」的 roofline 上限 (算术强度按用例算)。
                           # 键名取自 `decide/measurement` (唯一定义处)。
                           'hap_gflops', 'hap_attainment_pct')
_PERF_ROOFLINE_HAP_TEXT = ('hap_source',)
_MAX_PERF_REASONS = 8
_PERFORMANCE_POLICY = (
    'Performance facts are measurements, not conclusions. An absent key means it was not observed; '
    'do not substitute a default. `reference_ceiling_reached=False` is fail-closed "not proven at the '
    'reference ceiling", not proof of headroom. A missing `improvement_band` means that validity tier '
    'has no usable band, so no improvement comparison is supported. `can_*` flags state what the number '
    'may be used for; they do not extend it. Changed source must still be submitted to the verification tool.')


def _performance_projection(level, metrics, fallback_validity=None):
    """Pull L3 performance facts into a bounded dict, or return None when there are none.

    This was a capability *regression* against the legacy loop, which copied
    ``roofline_analysis`` wholesale: the host only saw eleven flat scalars, so the
    optimize phase could not tell a memory-bound kernel from a launch-floor-dominated
    one and had to guess where to aim. Only facts and **already existing** derived
    quantities are carried here (``binding_attainment`` / ``noise_band_for`` /
    ``reference_ceiling_reached``); no new judgement is computed in this module.
    """
    perf = {}
    for key in _PERF_SCALARS:
        value = metrics.get(key)
        if type(value) in (int, float) and math.isfinite(value):
            perf[key] = value
    for key in _PERF_BOOLS:
        if type(metrics.get(key)) is bool:
            perf[key] = metrics[key]
    reasons = metrics.get('measurement_validity_reasons')
    if isinstance(reasons, list):
        texts = [row for row in reasons if type(row) is str]
        if texts:
            perf['measurement_validity_reasons'] = texts[:_MAX_PERF_REASONS]
    roofline = metrics.get('roofline_analysis')
    if isinstance(roofline, dict):
        facts = {}
        for key in _PERF_ROOFLINE_TEXT:
            if type(roofline.get(key)) is str:
                facts[key] = roofline[key]
        for key in _PERF_ROOFLINE_BOOLS:
            if type(roofline.get(key)) is bool:
                facts[key] = roofline[key]
        for key in _PERF_ROOFLINE_SCALARS:
            value = roofline.get(key)
            if type(value) in (int, float) and math.isfinite(value):
                facts[key] = value
        for key in _PERF_ROOFLINE_HAP_TEXT:
            if type(roofline.get(key)) is str:
                facts[key] = roofline[key]
        if facts.get('compute_used') == 'tf32_tensor_core' and facts.get('compute_path_evidence') != 'triton_ptx':
            facts.update(compute_used='unknown', bound_type='unknown',
                         reference_lower_bound=False, peak_trusted=False)
            # HAP 与那几个键同进同退: 算力路径认不出来时, 那个上限的算力侧就没有
            # 指称对象了 (它是从表里的峰值推出来的), 留着它等于给宿主一个假的锚。
            for key in ('gflops_utilization_pct', 'ridge_point', 'hw_peak_gflops',
                        'hap_gflops', 'hap_attainment_pct', 'hap_source'):
                facts.pop(key, None)
                perf.pop(key, None)
        if facts:
            perf['roofline'] = facts
    if not perf:
        return None
    from ..decide.measurement import (Validity, binding_attainment, noise_band_for,
                                      reference_ceiling_reached)
    perf['level'] = level
    compute_unknown = perf.get('roofline', {}).get('compute_used') == 'unknown'
    attainment = None if compute_unknown else binding_attainment(metrics)
    if attainment is not None:
        perf['binding_attainment_pct'] = round(attainment, 4)
    # 性能那一轴的**两个锚**, 摆在一起给宿主: 基线锚 (同机开箱基线, 倍数) 与
    # HAP 锚 (每用例解析算出的硬件锚定上限, 百分比)。两者单位不同、不可互相替代 ——
    # 基线锚说「比开箱实现快多少」, HAP 锚说「离这块卡的物理上限还有多远」。
    # 一个核完全可以一个难看另一个好看 (开箱基线本来就很慢的那种形状), 所以
    # 只给一个锚就会把「还有多少空间」说错。缺哪一格就是**没量到**, 不补默认值。
    anchors = {}
    if type(perf.get('speedup_vs_baseline')) in (int, float):
        anchors['baseline_speedup'] = perf['speedup_vs_baseline']
    _hap = (perf.get('roofline') or {}).get('hap_attainment_pct')
    if type(_hap) in (int, float):
        anchors['hap_attainment_pct'] = _hap
    if anchors:
        perf['performance_anchors'] = anchors
    # 档位可能只出现在信封 (`verification['validity']`) 而没写进这一级 metrics ——
    # 老回执就是这样。两处是同一个观测, 所以先 metrics 后信封; 都没有就缺席,
    # 不猜一个档位出来 (`can_*` 也不在这里补: 那两个是判据的产物, 只能原样转述)。
    validity = metrics.get('measurement_validity')
    if validity not in ('valid', 'degraded', 'uninformative'):
        validity = fallback_validity if fallback_validity in ('valid', 'degraded', 'uninformative') else None
    if validity is not None:
        perf['measurement_validity'] = validity
        band = noise_band_for(Validity(validity))
        # `uninformative` 档没有带宽: 那一轮没有任何判决用过它, 所以键缺席而不是写 0
        # (与 `noise_band_for` 的返回语义一致 —— 别把没用上的带宽记成用过的)。
        if band is not None:
            perf['improvement_band'] = band
    perf['reference_ceiling_reached'] = not compute_unknown and reference_ceiling_reached(metrics)
    return perf


def anticheat_policy():
    """规则正文只有一份（`decide/anticheat.ANTICHEAT_POLICY`），这里只做引用。"""
    from ..decide.anticheat import ANTICHEAT_POLICY
    return ANTICHEAT_POLICY


def _suite_intent(contract):
    """把"哪些标量取值会被真的测"说成一句话，而不是让宿主从 case 列表里自己猜。

    - 被测集合在 `correctness_suite.cases` 里（各用例的 `inputs.scalars`）；
      `contract.cases` 只有**主用例**，只看它会得出"causal 只测 false"这个错误结论；
    - 对象形态（`CorrectnessSuite` / `CorrectnessCase`）与 JSON 形态都要认。
    """
    primary = list(getattr(contract, 'cases', None) or [])
    declared = dict(getattr(primary[0], 'scalars', None) or {}) if primary else {}
    suite = getattr(contract, 'correctness_suite', None)
    rows = list(getattr(suite, 'cases', None) or []) if suite is not None else []
    tested = {}
    for row in rows:
        scalars = getattr(getattr(row, 'inputs', None), 'scalars', None)
        if scalars is None and isinstance(row, dict):
            scalars = (row.get('inputs') or {}).get('scalars') or {}
        for name, value in (scalars or {}).items():
            tested.setdefault(name, set()).add(value)
    layouts = sorted({getattr(row, 'layout', None) for row in rows} - {None}) if rows else []
    if not tested and not declared:
        # 没有标量不等于没有别的维度会变：softmax 的 12 条 case 里就有一条 strided。
        note = '没有 case 级标量；形状由运行时张量决定'
        if layouts:
            note += ('；被测布局: ' + ', '.join(layouts)
                     + '。非连续布局会被真的构造出来 ⇒ 运行时 stride 必须逐个读，'
                       '不能假设连续')
        return dict(declared_scalars={}, tested_scalar_values={},
                    tested_layouts=layouts, note=note)
    tested = {name: sorted(values, key=lambda v: (isinstance(v, str), v))
              for name, values in sorted(tested.items())}
    note = ('每一个 case 的标量取值都会被真的测到；声明里的取值只是主用例的那一个，'
            '不是被测集合的全部')
    if layouts:
        note += ('；被测布局: ' + ', '.join(layouts)
                 + '。非连续布局会被真的构造出来 ⇒ 运行时 stride 必须逐个读，'
                   '不能假设连续（2026-11-09 softmax 两臂都挂在这上面）')
    return dict(declared_scalars=declared, tested_scalar_values=tested,
                tested_layouts=layouts, note=note)


def _case_metadata(case, *, layout):
    # TensorSpec has no observed stride/offset. Do not turn a known shape or a
    # declared layout into a claim that runtime inputs have been read back.
    rows = {tensor.name: dict(shape=list(tensor.shape), dtype=_DTYPES[tensor.dtype],
                 layout=layout, strides=None, offset=None,
                 layout_evidence='declared_not_runtime_observed')
            for tensor in sorted(case.tensors, key=lambda tensor: tensor.name)}
    # 按值直传的标量（causal / eps / scale）也进 ABI：candidate 的 wrapper 必须收它们，
    # 而它们**不是**从 seed 抽样出来的，所以单独标出出处，别和"声明了但没回读"混为一谈。
    for name in sorted(getattr(case, 'scalars', None) or {}):
        value = case.scalars[name]
        rows[name] = dict(kind='scalar_by_value', py_type=type(value).__name__, value=value,
                          layout='inline', strides=None, offset=None,
                          evidence='frozen_contract_passed_by_value_not_sampled')
    return rows


def _failure_state(verification) -> str:
    """这一轮的**失败状态** (`decide/failure_route` 的 `Route.kind` 那一档)。

    阶段 (generate / repair / optimize) 说「现在在做什么」, 状态说「**刚发生了什么**」——
    后者更细: 同样是 repair 阶段, 「编不过」与「算错了」要的知识点不一样。
    回执里没有 route ⇒ 状态认不出来 ⇒ 空串 (不猜): 认不出就按「不按状态切」处理,
    多给一点知识不会致命, 少给才会。
    """
    if not isinstance(verification, dict):
        return ""
    route = verification.get("route")
    if not isinstance(route, dict):
        return ""
    kind = route.get("kind")
    return kind if isinstance(kind, str) else ""


def _failed_cases(verification) -> list:
    """这一轮回执里**失败在哪些用例**上: [(形状, 用例身份), ...] (按证据, 不猜)。

    为什么: 多形状任务里, 「当前失败的是哪个用例」决定**先看哪份历史候选**。按契约
    的用例顺序去查, 第一个形状会把名额占满 (评审 P2: 三份 32×32 的失败把两份 64×64
    的挤掉) —— 而与当前故障**同一形状**的那份历史候选才是最该被看到的。

    两个来源, 都读回执里已经有的事实:
    1. `metrics.failed_cases` —— verifier 写的失败身份清单 (主输入那一路 / 套件那一路);
    2. `metrics.correctness.cases` 里 `verdict == "failed"` 的行 —— 套件失败行本来就
       带 `case_id` / `layout` / `shape_key` (评审 P2: 「完整回执已有失败行和 shape_key」)。

    ⚠️ **用例身份与形状分开** (评审 P2): 同一形状下有多份套件用例 (contiguous 与
    strided 各一份), 核可能只在其中一份上挂 —— 形状逐字相同, 只有用例身份区分得开
    「这份历史候选与当前故障是不是**同一个用例**」。

    读不出 ⇒ 空清单 (不是「没有失败」): 那时按契约的用例顺序查, 与旧行为一致。
    """
    from ..core.kernel_db import case_identity
    if not isinstance(verification, dict):
        return []
    out = []

    def add(shape_key, case_id, layout):
        shape = str(shape_key or '')
        if not shape:
            return
        key = (shape, case_identity(case_id, layout))
        if key not in out:
            out.append(key)

    for verdict in (verification.get('verdicts') or []):
        if not isinstance(verdict, dict) or verdict.get('passed') is not False:
            continue
        metrics = verdict.get('metrics') or {}
        identities = metrics.get('failed_cases')
        if not isinstance(identities, list) or not identities:
            identities = [dict(shape_key=str(metrics.get('failed_case_key') or ''))]
        for identity in identities:
            if not isinstance(identity, dict):
                continue
            add(identity.get('shape_key'), identity.get('case_id'),
                identity.get('layout'))
        correctness = metrics.get('correctness') or {}
        for row in (correctness.get('cases') or []):
            if not isinstance(row, dict) or row.get('verdict') != 'failed':
                continue
            add(row.get('shape_key'), row.get('case_id'), row.get('layout'))
    return out


def _near_miss_materials(task, contract, phase, *, task_id='', backend='',
                         verification=None, source_hash=''):
    """失败库里**同算子同形状**上失败过的候选源码 —— 拿去修, 别重新生成一份。

    为什么: 外部一手 (arXiv:2608.02712) 的结论是「**修**它, 别**重生成**它」 ——
    修的前提是**拿得到那份近失候选**。失败库给宿主的是**教训** (一句话), 而教训改不了
    代码; 源码可以 (它是「可以照着改的起点」, 不是「可以照抄的答案」)。

    只在 **generate / repair** 两个阶段给, **optimize 不给** (那是把**已经正确**的核
    调快, 与「哪份候选失败过」无关):

    * **generate 也要给** —— 「重新生成」这条路的证据就在这里。宿主正要写一份新的,
      而库里有一份在这个算子这个形状上死过的实现: 那正是「别再写一份一模一样的」
      那条证据 (外部一手量到 11 个算子在所有重生成尝试都失败后是被「修」回来的)。
      **只在 repair 阶段给的话, 重新生成那条路永远看不到它** —— 而那正是这一片要防
      的动作。
    * **repair 给**: 宿主手上是**这一轮**死掉的那份 (回执里有), 而这里是**别的轮次**
      死掉的那些 —— 同一算子同一形状上换一种写法也死过, 是修的时候最该看的那条。

    「会被模型照抄」的担心由两样东西挡: 权威标记 (它是**判死过的**材料, 不是范例) 与
    失败摘要 (`outcome` / `level` / `error_summary` 说清它错在哪)。

    六条纪律:
    1. **整份装得下才给**: 源码被截断就编不出来 —— 半份源码是**假资产** (读的人会
       当它是完整的), 与其给半份, 不如不给, 并如实报出丢了哪几份 (按指纹)。
    2. **有预算**: 近失资产是**可选**材料, 超限时先丢它 (再丢模板正文)。
    3. **缺证据 ≠ 0**: 库里没有 ⇒ 这个键**缺席** (不是空数组冒充「查过了, 没有」)。
    4. **绑观测栈**: 后端 / 精度 / 数值语义 / 硬件, 一样都要对上 —— mock 上验出来的
       失败不是真机上的失败 (评审 P2)。身份词表与写侧**同一套** (core 里那一份)。
    5. **默认同任务** (`scope='task'`): 跨任务注入是一条**还没量过**的路, 默认关;
       读不到自己的任务身份 ⇒ **一条都不给** (fail-closed, 不是「当作不过滤」)。
    6. **按当前回执的失败用例优先查**, 再补契约里其余的用例: 同一形状上死过的候选
       才是最该被看到的起点 (评审 P2: 按契约顺序查, 第一个形状会把名额占满, 与当前
       故障同形状的那份反而被挤掉)。同一形状下有多份套件用例时, **同一个用例**上
       死过的那份排最前 (contiguous 与 strided 只有用例身份区分得开)。
    7. **排除上下文里已有的当前源码**: 它就在宿主手上, 再给一遍是浪费名额。
    8. **不再物化输入**: 检索只需要**形状键**, 而 `BenchmarkCase.key()` 与
       `case_key(materialize())` 是**同一个函数** (声明侧那份) —— 只读上下文为了拿键
       把整份输入重新分配并填一遍, 大形状任务上每次读上下文都白做一遍 (评审 P3)。
    9. ⚠️ **名额与预算在排除之后才算** (评审 P2): 数据库若先截断再让调用方排除,
       「当前源码」与「超预算的那几份」就把名额占满了 —— 能装下的那份**根本没进过
       筛选** (实测: 一份较早的短源码 + 两份较新的 4.5 KB 源码 ⇒ repair 返回**空
       列表**)。所以: 取一个**更大的池子**, 先排除当前源码, 再逐份看**装不装得下**
       (装不下就**继续往下找**, 不就此停手), 攒够名额为止。
    """
    if phase not in ('generate', 'repair'):
        return None
    from json import dumps
    from ..core.kernel_db import failure_db, near_miss_scope
    from ..core.run_contract import semantics_id
    target = getattr(task, 'target', None)
    budget = int(MAX_CONTEXT_BYTES * NEAR_MISS_BUDGET_SHARE)
    scope = near_miss_scope()
    if scope != 'stack' and not task_id:
        # **fail-closed**: 认不出自己是哪个任务 ⇒ 不给跨任务的东西。「默认关」写成
        # 「过滤条件没给就当作不过滤」的话, 默认关会变成默认开, 而且失效是静默的。
        return dict(items=[], dropped=[], bytes=0, budget=budget, scope=scope,
                    error='task_identity_unknown: 同任务过滤需要稳定任务 ID')
    # **当前回执的失败用例优先** (评审 P2): 与当前故障同一形状、同一用例的历史候选
    # 排在前面; 契约里其余的用例只按形状补上。
    queries = _failed_cases(verification)
    for case in (getattr(contract, 'cases', None) or ()):
        try:
            key = str(case.key() or "")     # 声明侧那份身份: **不物化** (评审 P3)
        except Exception:                   # noqa: BLE001 — 取不到就是取不到
            continue
        if key and not any(shape == key for shape, _identity in queries):
            queries.append((key, ''))        # 契约其余的用例: 只按形状查
    precision = str(getattr(getattr(getattr(task, 'constraints', None), 'precision', None),
                            'value', '') or '')
    semantics = semantics_id(contract)
    rows, seen = [], set()
    try:
        db = failure_db()
        for shape, identity in queries:
            found = db.near_miss_sources(
                kernel_type=getattr(contract, 'kernel_type', '') or '',
                dsl=getattr(target, 'dsl', '') or '',
                hardware=getattr(target, 'hardware', '') or '',
                shape_key=shape, case_identity=identity,
                backend=backend, precision=precision,
                semantics_id=semantics, task_id=task_id, scope=scope,
                limit=NEAR_MISS_POOL)
            for row in found:
                fingerprint = str(row.get('source_hash', ''))
                if fingerprint in seen:
                    continue           # 编译失败与形状无关 ⇒ 多个形状会命中同一条
                if source_hash and fingerprint == source_hash:
                    continue           # 上下文里已经有这一份了 (评审 P2)
                seen.add(fingerprint)
                rows.append(row)
    except Exception as exc:                               # noqa: BLE001 — 语料读不出来 ≠ 上下文读不出来
        # **不静默**: 缺席会被读成「查过了, 没有近失」, 而事实是「**没查成**」。
        # 语料坏掉不该让整份上下文读不出来, 但必须**说得出**它坏在哪 ——
        # 三态纪律: 缺证据 ≠ 0, 缺键 ≠ 空块。
        return dict(items=[], dropped=[], bytes=0, budget=budget, scope=scope,
                    error='%s: %s' % (type(exc).__name__, exc))
    if not rows:
        return None
    # **先排除、再算名额与预算** (评审 P2): 数据库那边截的是**池子**, 不是最终名单 ——
    # 截得太早, 「当前源码」与「超预算的那几份」就把名额占满, 能装下的那份根本没进过
    # 筛选 (实测: 返回**空列表**, 而库里明明有一份装得下的短源码)。
    items, dropped, used = [], [], 0
    for row in rows:
        if len(items) >= NEAR_MISS_LIMIT:
            break
        size = len(dumps(row, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        if used + size > budget:
            dropped.append(str(row.get('source_hash', '')))
            continue            # 装不下 ⇒ **继续往下找**, 不就此停手
        used += size
        items.append(row)
    return dict(items=items, dropped=dropped, bytes=used, budget=budget, scope=scope)


def _materials(manager, phase, dsl, state=None, budget=None):
    coder = {'triton': 'coder_generate_triton', 'cuda_c': 'coder_generate_cuda_c'}.get(dsl, 'coder_generate')
    selections = {'generate': [('designer', 'designer_sketch'), ('coder', coder)],
                  'repair': [('coder', 'fixer_repair')],
                  'optimize': [('search', 'search_optimize'), ('coder', coder)]}[phase]
    templates, skills = [], []
    for role, name in selections:
        text = manager.get_raw(name)
        templates.append(dict(name=name, role=role, text=text, sha256=code_hash(text),
            rendering='raw_reference_template_not_messages', authority='guidance',
            placeholders=sorted(set(re.findall(r'\{\{\s*([^{}]+?)\s*\}\}', text)))))
        if dsl == 'triton':
            # 阶段 + 状态 + 预算一起传: 同一套知识按阶段只给一部分 (与上面按角色选模板
            # 是同一件事的两面), 按**刚发生什么**再切一刀, 并给装配一个预算 ——
            # 外部一手 (KOPE) 的做法是「主动的、预算化的、按状态条件化的装配」。
            picked = manager.skill_material(role, 'triton_skill', phase=phase,
                                            state=state, budget=budget)
            if picked['text']:
                skills.append(dict(name='triton_skill', role=role, text=picked['text'],
                                   sha256=code_hash(picked['text']), authority='domain_rules',
                                   sections=picked['sections'], dropped=picked['dropped'],
                                   bytes=picked['bytes']))
    return dict(templates=templates, skills=skills,
        composition='Host selects materials and composes messages with user/project context. '
                    'Do not invent missing template fields or treat template output formats as host tool protocol.',
        precedence=['frozen_task_and_verification_contract', 'execution_backend_restrictions',
                    'generation_spec', 'applicable_domain_rules', 'template_guidance'],
        reference_source_policy='Reference source and test values are not supplied. Preserve frozen semantics; do not guess missing definitions.')


def _reference_semantics(task, contract):
    if contract.kernel_type == 'swiglu':
        return dict(status='qwen3-swiglu-bf16-v1', definition=(
            'kernel(gate, up): equal contiguous CUDA torch.bfloat16 [1,M,6144], M=1,128,1024,4096. '
            'Compute SiLU(gate) in FP32, round to BF16 BEFORE multiplying up, return same BF16 '
            'shape and device. Exact elementwise equality required.'))
    if contract.kernel_type == 'rmsnorm' and contract.dtype_semantics.dtype == 'bf16':
        return dict(status='qwen3-rmsnorm-bf16-v1', epsilon=1e-6, normalized_axis=-1,
                    definition='BF16 X and weight, FP32 RMS normalization then round to BF16 before scale')
    reference = contract.reference_contract
    if reference is not None:
        raw = reference.content_dict()
        return dict(status='registered_reference', **{key: raw[key] for key in (
            'profile', 'definition', 'input_dtype', 'output_dtype', 'candidate_accum',
            'reference_accum', 'epsilon', 'normalized_axis', 'variance', 'affine',
            'fp_fusion', 'deterministic_outputs', 'comparison', 'rtol', 'required_matched_ratio')})
    from ..decide.correctness_profiles import PROFILE_VERSION, profile_check
    if contract.correctness_profile == PROFILE_VERSION and profile_check(task)['status'] == 'passed':
        definitions = {
            'relu': dict(definition='elementwise maximum of X and zero', preserve_shape=True),
            'matmul': dict(definition='matrix product of A and B', input_ranks=[2, 2]),
            'softmax': dict(definition='stable softmax along the last axis', normalized_axis=-1),
            'log_softmax': dict(definition='stable log-softmax along the last axis', normalized_axis=-1),
            'layernorm': dict(definition='last-axis population layer normalization',
                normalized_axis=-1, epsilon=1e-5, variance='population', affine=False),
        }
        return dict(status='registered_profile', profile=PROFILE_VERSION,
                    **definitions[contract.kernel_type])
    return dict(status='unknown', reason='No recognized frozen semantic definition; '
                'the host must obtain an explicit definition rather than infer it from a name.')


def _verified_feedback(source, verification, contract_hash):
    if not isinstance(verification, dict) or verification.get('ok') is not True:
        raise ValueError('completed verification result required')
    if (verification.get('source_hash') != code_hash(source)
            or verification.get('contract_hash') != contract_hash):
        raise ValueError('verification source/contract binding drift')
    binding = verification.get('binding')
    if binding is not None and (not isinstance(binding, dict)
            or binding.get('source_hash') != code_hash(source)
            or binding.get('contract_hash') != contract_hash):
        raise ValueError('verification evidence binding drift')
    if verification.get('evidence_complete') is False:
        raise ValueError('incomplete verification evidence')
    verdicts = verification.get('verdicts')
    if not isinstance(verdicts, list) or not verdicts or len(verdicts) > 3:
        raise ValueError('typed verification verdicts required')
    typed, projected, seen, hold_reasons = [], [], set(), []
    performance, performance_rank = None, -1
    for verdict in verdicts:
        if (not isinstance(verdict, dict) or verdict.get('level') not in ('L1', 'L2', 'L3')
                or verdict['level'] in seen or type(verdict.get('passed')) is not bool
                or not isinstance(verdict.get('metrics', {}), dict)):
            raise ValueError('invalid verification verdict')
        seen.add(verdict['level'])
        metrics = verdict.get('metrics', {})
        if (metrics.get('reference_identity_unknown') or metrics.get('reference_error')
                or metrics.get('correctness_primary_verdict') == 'unknown'
                or metrics.get('input_fidelity_verified') is False):
            hold_reasons.append('unknown_reference_or_input_fidelity')
        typed.append(VerificationResult(level=VerificationLevel(verdict['level']),
            passed=verdict['passed'], metrics=metrics))
        row = dict(level=verdict['level'], passed=verdict['passed'], metrics={})
        for key in _METRICS:
            value = metrics.get(key)
            if type(value) in (int, float) and math.isfinite(value):
                row['metrics'][key] = value
        for key in ('input_fidelity_verified', 'reference_identity_unknown', 'reference_error'):
            if type(metrics.get(key)) is bool:
                row['metrics'][key] = metrics[key]
        correctness = metrics.get('correctness')
        if isinstance(correctness, dict) and correctness.get('verdict') in ('passed', 'failed', 'unknown'):
            row['metrics']['correctness_verdict'] = correctness['verdict']
        projected.append(row)
        # 性能事实只取**最高一级**带读数的那份 (通常是 L3), 不按列表顺序赌最后一项 ——
        # verdicts 的排列不受校验, 「后到的覆盖」会把 L2 的读数当成终局。
        rank = {'L1': 0, 'L2': 1, 'L3': 2}[verdict['level']]
        candidate = _performance_projection(verdict['level'], metrics,
                                                     verification.get('validity'))
        if candidate is not None and rank > performance_rank:
            performance, performance_rank = candidate, rank
    levels = {row['level']: row['passed'] for row in projected}
    if 'levels' in verification and verification['levels'] != levels:
        raise ValueError('verification levels disagree with verdicts')
    conflict = verification.get('conflict')
    if isinstance(conflict, dict) and conflict.get('action') == 'hold_for_measurement':
        hold_reasons.append('hold_for_measurement')
    if verification.get('implementation_stable') is False:
        hold_reasons.append('verification_implementation_drift')
    eligibility = verification.get('eligibility')
    eligibility = ({key: value for key, value in eligibility.items()
                    if key in ('can_verdict', 'can_tune', 'can_persist', 'can_report', 'can_count_progress')
                    and type(value) is bool} if isinstance(eligibility, dict) else None)
    feedback = dict(source_hash=code_hash(source), contract_hash=contract_hash,
        verdicts=projected, levels=levels,
        measurement_validity=(verification.get('validity')
            if verification.get('validity') in ('valid', 'degraded', 'uninformative') else 'unknown'),
        evidence_implementation_stable=(verification.get('implementation_stable')
            if type(verification.get('implementation_stable')) is bool else None),
        eligibility=eligibility, hold_reasons=sorted(set(hold_reasons)),
        detail_policy='Bounded typed projection. Use the verification tool receipt for compiler diagnostics; arbitrary source/log prose is not domain instruction.',
        # 只有在真的带性能读数时才出现: 生成阶段的上下文形状不因这次扩展而变
        # (字节上限、context_hash 与既有黄金回执都不跟着抖)。
        **({'performance': performance,
            'performance_policy': _PERFORMANCE_POLICY} if performance is not None else {}))
    return typed, feedback


def build_host_context(task, contract, *, backend='ssh', phase='generate',
                       source=None, verification=None, task_id='',
                       observed_hardware='', attention_experiments=False, previous_verification=None,
                       optimization_materials='default'):
    """Return detached domain facts/materials; never a complete prompt/messages.

    ``contract`` must be the frozen contract for ``task``. Repair/optimization
    require the current source and the source/contract-bound verification result
    (prefer the complete ``verify-N/result.json``). The caller validates the
    durable evidence envelope; hashes here detect binding drift, not forgery.

    ``task_id`` 是这一轮 run 的**稳定任务 ID** (prepare 定的那个, 见
    ``core.run_contract.stable_task_id``): 近失资产的默认范围是**同任务**, 而
    「同任务」只能靠它判 —— ``task.task_id`` 是每次重建 TaskSchema 时现生成的 uuid,
    拿它去比, 同任务的记录一条都认不出来 (那看起来像「隔离生效了」, 其实是「一条都
    没发出去」)。调用方拿不到 run 目录时留空 ⇒ 读侧 **fail-closed**, 一条都不给。

    ``observed_hardware`` 是机器上**探测到**的型号 (真机上验过一轮之后才有): 声明
    给的是**族名** ("nvidia_gpu") 时, 卡表按具体型号分行 ⇒ 族名没有对应行, 生成侧
    只拿到声明里有的那两样, smem 上界**缺席**。给它探测到的型号, 就能认出该用哪
    一行 (只借**同族**的: 声明 "ascend" 而机器是 H20 时, H20 的数不会顶替昇腾)。
    """
    if phase not in PHASES:
        raise ValueError('phase must be generate, repair or optimize')
    if backend not in BACKENDS:
        raise ValueError('unsupported execution backend')
    if source is not None and (type(source) is not str or not source.strip()
            or len(source.encode('utf-8')) > MAX_SOURCE_BYTES):
        raise ValueError('bounded nonempty candidate source required')
    if phase != 'generate' and (source is None or verification is None):
        raise ValueError('repair/optimize require source and verification')
    if verification is not None and source is None:
        raise ValueError('verification requires its candidate source')
    actual = freeze_from_task(task)
    if (actual.hash != contract.hash or digest(actual.as_dict()) != digest(contract.as_dict())
            or contract.compute_hash() != contract.hash):
        raise ValueError('task/frozen contract drift')
    if not contract.cases or len(contract.cases) > 128:
        raise ValueError('bounded contract-owned inputs required')
    if backend == 'fake' and task.target.dsl != 'python':
        raise ValueError('fake execution requires python DSL')
    inputs = [_case_metadata(case, layout='contiguous') for case in contract.cases]
    suite = contract.correctness_suite
    suite_cases = []
    if suite is not None:
        if len(suite.cases) > 128:
            raise ValueError('correctness suite context limit')
        suite_cases = [dict(inputs=_case_metadata(case.inputs, layout=case.layout),
                            pattern=case.pattern, layout=case.layout) for case in suite.cases]
    semantics = _reference_semantics(task, contract)
    restrictions = ''
    if backend == 'fake':
        from ..execute.fake_backend.config import GENERATION_INSTRUCTIONS
        restrictions = GENERATION_INSTRUCTIONS
    manager = PromptManager()
    typed, feedback, diagnosis = [], None, None
    # 状态与预算: 状态来自这一轮的回执 (刚发生了什么), 预算是上下文预算的一个份额。
    # 状态认不出来 ⇒ **None** (不是空串): 空串会被当成「状态是空的那个状态」, 于是
    # 按状态条件化的那两节 (§3 优化优先级 / §6 正确性清单) 会被悄悄滤掉 —— 认不出
    # 就该按「不按状态切」处理, 多给一点知识不会致命, 少给才会。
    failure_state = _failure_state(verification) or None
    skill_budget = int(MAX_CONTEXT_BYTES * SKILL_BUDGET_SHARE)
    if verification is not None:
        typed, feedback = _verified_feedback(source, verification, contract.hash)
        diagnosis = diagnose_candidate(source, task, typed)
        if phase == 'repair' and not feedback['hold_reasons']:
            from .diagnostics.repair import repair_evidence
            facts = repair_evidence(source, verification, suite, previous_verification)
            if facts:
                feedback['repair_evidence'] = facts
    body = dict(schema=CONTEXT_SCHEMA, phase=phase, contract_hash=contract.hash,
        context_owner='host', model_calls=0,
        authoritative=dict(task=dict(kernel_type=contract.kernel_type,
                hardware=task.target.hardware, dsl=task.target.dsl,
                precision=task.constraints.precision.value,
                declared_shapes=[list(shape) for shape in task.constraints.shapes]),
            # 目标硬件的**结构约束** —— 生成侧此前只知道目标卡的**名字**, 不知道它的
            # 数字: `prompts/designer_sketch.md` 已经在问「每 SM 共享内存多少」「每 SM
            # 最大线程数」「最大 blocks per SM」, 而这些数**上下文里从来没有**, 宿主
            # 填占位符只能留空或猜。检查侧 (`decide/resource_check`) 却拿同一个上界去
            # 拒一个放不下的核 —— 生成侧看不见、检查侧看得见, 于是失败发生在**最贵**
            # 的地方 (一次真机编译)。清单用**同一份事实、同一个口径** (见
            # `generate/structural_constraints`), 只让生成侧看得见, 不新增任何门。
            hardware_constraints=structural_constraints(task.target,
                                                       observed_hardware=observed_hardware),
            contract=dict(dtype_semantics=asdict(contract.dtype_semantics),
                max_error=contract.max_error, min_speedup=contract.min_speedup,
                target_metric=contract.target_metric,
                required_caps=sorted(contract.required_caps),
                correctness_profile=contract.correctness_profile,
                reference_semantics=semantics,
                reference_source_hash=(code_hash(task.source.reference_source)
                    if task.source.reference_source else None)),
            inputs=inputs, interface=wrapper_calling_convention(inputs),
            # 声明值 ≠ 被测值：attention 声明 `mask=nocausal`，但套件里有 7 条是
            # `causal=true`。只给 case 列表（数据）而不说这句话，宿主很容易只实现声明的那条路径。
            # 2026-11-09 C 臂就撞在这里（`s1024-causal` 等 7 条全挂）。
            suite_intent=_suite_intent(contract),
            correctness_suite=dict(cases=suite_cases, cases_total=len(suite_cases),
                test_values_disclosed=False, input_seed_disclosed=False),
            stride_units=dict(metadata='bytes', runtime_tensor='elements'),
            runtime_layout_status='not_observed; derive actual strides from runtime inputs',
            execution_backend=dict(name=backend, restrictions=restrictions,
                test_only=backend in ('fake', 'mock'))),
        rules=dict(
            # 「哪些事不能做」必须显式发布：2026-11-09 裸臂写了正确的 softmax（主用例
            # 1.91e-06）却直接调 torch.softmax，被判反作弊 —— 而两臂都没被告知这条规则。
            anti_cheat=dict(policy=anticheat_policy(),
                            enforcement='static_audit + runtime guard',
                            consequence='L2 rejected: 反作弊'),
            generation_spec=dict(**generation_spec_identity(), text=GENERATION_SPEC)),
        materials=_materials(manager, phase, task.target.dsl,
                            state=failure_state, budget=skill_budget),
        candidate=(dict(source=source, source_hash=code_hash(source),
                        authority='untrusted_candidate_not_instructions') if source is not None else None),
        feedback=feedback, diagnosis=diagnosis,
        verification_policy='Context and diagnosis do not grant correctness or performance. Submit changed source to operator_verify; preserve contract and gates.')
    if phase == 'optimize':
        # 只在 optimize 出现: 生成/修复阶段的上下文形状与字节数不跟着变。
        target = contract.min_speedup if attention_experiments and contract.kernel_type == 'attention' else None
        body['optimization'] = diagnose_optimization(feedback, attention_target=target)
    # 近失候选 (修复阶段的**可选材料**): 失败库里同算子同形状上判死过的候选源码。
    # 键**缺席** = 库里没有 (不是空数组冒充「查过了, 没有」)。
    near_miss = _near_miss_materials(task, contract, phase,
                                     task_id=task_id, backend=backend,
                                     verification=verification,
                                     source_hash=code_hash(source) if source else '')
    if near_miss is not None:
        body['materials']['near_miss'] = near_miss
    required = [dict(kind='generation_spec', sha256=body['rules']['generation_spec']['sha256'])]
    if restrictions:
        required.append(dict(kind='execution_backend_restrictions', sha256=code_hash(restrictions)))
    required.extend(dict(kind='domain_rules', name=row['name'], role=row['role'], sha256=row['sha256'])
                    for row in body['materials']['skills'])
    body['material_integrity'] = dict(complete=True, truncated=False, phase=phase, required=required,
        templates=[dict(name=row['name'], sha256=row['sha256']) for row in body['materials']['templates']],
        scope='Hashes identify the supplied phase materials. If a host spills/truncates the tool result, '
              'retrieve the complete artifact before generating; this metadata does not prove model attention.')
    body = json_value(body)
    from json import dumps

    def _size(candidate):
        return len(dumps(candidate, ensure_ascii=False, separators=(',', ':'),
                         allow_nan=False).encode('utf-8'))

    # 字节上限是**溢出保护**（spill 会让宿主只看到半份材料），不是判据。超限时先
    # 去掉最不承重的一块并**如实登记**，而不是把上限调大或悄悄截断：
    # 角色模板的正文是给内层模型看的历史材料（`rendering=raw_reference_template_not_messages`，
    # 宿主本来就自己组装消息），名字/角色/sha256 全部保留 —— 需要原文的人仍能按哈希取回。
    # 2026-11-08：attention 在 S=4096 的 optimize 体是 41.3 KB，只超 334 字节，
    # 却足以让 arm C 完全拿不到上下文（`host context byte limit exceeded`）。
    compact = phase == 'optimize' and optimization_materials in ('compact', 'minimal')
    minimal = compact and optimization_materials == 'minimal'
    if minimal or _size(dict(body, hash=digest(body))) > MAX_CONTEXT_BYTES:
        dropped = []
        # 先丢最不承重的: 近失候选 (可选材料), 再丢模板正文。**整份丢, 不截断** ——
        # 半份源码编不出来 (那是假资产), 半份模板只是少一段参考材料。
        near_miss = (body.get('materials') or {}).get('near_miss')
        if isinstance(near_miss, dict) and near_miss.get('items'):
            near_miss['dropped'] = sorted(set(near_miss.get('dropped') or []) |
                                          {str(row.get('source_hash', ''))
                                           for row in near_miss['items']})
            near_miss['items'] = []
            dropped.append('materials.near_miss.items')
        for template in (body.get('materials') or {}).get('templates') or ():
            if isinstance(template, dict) and 'text' in template:
                template.pop('text', None)
                dropped.append('materials.templates[].text')
        if dropped:
            integrity = body.setdefault('material_integrity', {})
            integrity['truncated'] = True
            integrity['dropped'] = sorted(set(dropped))
            integrity['truncation'] = (
                'near-miss candidate sources and template texts omitted to stay inside the '
                'context byte budget; their sha256 entries still identify the full artifacts')
        context = dict(body, hash=digest(body))
        # A large suite or a long parent kernel can exhaust the remaining bytes.
        # Re-select complete sections, down to the mandatory rules if necessary.
        if ((compact or contract.kernel_type == 'attention') and (minimal or _size(context) > MAX_CONTEXT_BYTES)
                and phase == 'optimize' and task.target.dsl == 'triton'):
            base = [item for item in body['material_integrity']['required']
                    if item['kind'] != 'domain_rules']
            budgets = [skill_budget // 2, skill_budget // 4]
            if minimal:
                budgets = [1]  # zero would mean unlimited. Priority-zero rules are always kept.
            elif compact:
                budgets.extend([skill_budget // 8, 1])
            for budget in budgets:
                skills = _materials(manager, phase, task.target.dsl, state=failure_state,
                                    budget=budget)['skills']
                body['materials']['skills'] = skills
                body['material_integrity']['required'] = base + [
                    dict(kind='domain_rules', name=row['name'], role=row['role'], sha256=row['sha256'])
                    for row in skills]
                body['material_integrity']['skill_budget_per_role'] = budget
                context = dict(body, hash=digest(body))
                if _size(context) <= MAX_CONTEXT_BYTES:
                    break
        if _size(context) > MAX_CONTEXT_BYTES:
            raise ContextSizeError('host context byte limit exceeded')
        return context
    context = dict(body, hash=digest(body))
    if _size(context) > MAX_CONTEXT_BYTES:
        raise ContextSizeError('host context byte limit exceeded')
    return context
