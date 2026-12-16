"""
核心数据结构定义
Defines all schemas and data structures used across the operator agent system.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional
import math
import uuid
import time

# 聚合口径的词表与契约**共用一份常量**（只有一个来源, 免得任务侧与契约侧漂成两个
# 词表）。`contract` 不 import 本模块 ⇒ 无环（见那边的模块 docstring）。
from ..core.contract import CASE_AGGREGATES, BenchCaseError, BenchmarkCase
from ..decide.correctness import as_suite
from ..core.backend_caps import Cap


class TaskType(Enum):
    """任务类型"""
    OPERATOR_GENERATION = "operator_generation"
    MODEL_ADAPTATION = "model_adaptation"
    CODE_TRANSLATION = "code_translation"


class DSLEnum(Enum):
    """支持的 DSL (Domain Specific Language) 类型"""
    PYTHON = "python"       # 纯 Python / NumPy (CPU)
    TRITON = "triton"       # Triton (GPU, 需要 CUDA)
    CUDA_C = "cuda_c"       # CUDA C/C++
    OPENCL = "opencl"       # OpenCL
    SYCL = "sycl"           # SYCL (oneAPI)

    @classmethod
    def is_gpu_dsl(cls, dsl: str) -> bool:
        """判断是否为 GPU 类型的 DSL"""
        gpu_dsls = {cls.TRITON.value, cls.CUDA_C.value, cls.OPENCL.value, cls.SYCL.value}
        return dsl.lower() in gpu_dsls

    @classmethod
    def is_triton(cls, dsl: str) -> bool:
        """判断是否为 Triton DSL"""
        return dsl.lower() == cls.TRITON.value


class TaskComplexity(Enum):
    """算子复杂度"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Precision(Enum):
    """精度类型"""
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"

    @property
    def itemsize(self) -> int:
        """一个元素占几字节

        roofline 的 Byte 轴要用**任务声明的精度**, 不能用调用方传进来的数组 dtype:
        runner 会按声明精度转换输入 (`remote_scripts/run_kernel.py`: precision == "fp16"
        时 `.to(torch.float16)`), 所以控制端拿到的 float32 数组是核**根本见不到**的形态。
        用错会让算数强度整体偏小 2 倍 (matmul 4096³: 682.67 而不是 1365.33)。
        TF32 不是独立精度而是 fp32 的一种计算档位, 存储仍是 4 字节。
        """
        return {Precision.FP32: 4, Precision.FP16: 2,
                Precision.BF16: 2, Precision.INT8: 1}[self]


class TaskState(Enum):
    """任务状态机"""
    PENDING = "pending"
    ANALYZING = "analyzing"
    ROUTED = "routed"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    OPTIMIZING = "optimizing"
    DONE = "done"
    FAILED = "failed"


class RouteType(Enum):
    """适配路线

    2026-12-08：`Router` 随旧内层循环退役 —— **`RouteType` 现在没有生产者**。
    它留在包根导出里（公开 API，收窄会让历史回执读不出来），但没有任何活代码产出它。

    它本来只有两个值是**可到达**的: `Router.route()` 的全部出口就是这两个。原来还有第三个
    `CODE_TRANSLATION`, 而它没有任何生产者 (tests/test_p1 那条断言因此长期红), 于是
    「有三条路线」这件事是声明出来的而不是实现的 —— 已删。真正的问题不是少一个枚举值,
    而是这个决策**没有任何消费者** (只被 print 了一次), 见 doc 49 §7.14。
    """
    COMPILER_BACKEND = "compiler_backend"
    AGENT_GENERATION = "agent_generation"


class VerificationLevel(Enum):
    """验证级别"""
    L1_COMPILE = "L1"       # 编译验证
    L2_FUNCTION = "L2"      # 功能验证
    L3_PERFORMANCE = "L3"   # 性能验证


@dataclass
class TritonCompileConfig:
    """Triton 编译配置 - 控制 Triton JIT 编译行为"""
    num_warps: int = 4           # 每个 program 的 warp 数量
    num_stages: int = 2          # 软件流水线阶段数
    enable_warp_specialization: bool = False  # warp 特化 (Triton 2.1+)
    enable_fp_fusion: bool = True # FP 融合 (FMA)
    max_num_imprecise_acc: int = 0  # 不精确累加最大次数 (None=全部精确)

    def to_dict(self) -> dict:
        return {
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "enable_warp_specialization": self.enable_warp_specialization,
            "enable_fp_fusion": self.enable_fp_fusion,
            "max_num_imprecise_acc": self.max_num_imprecise_acc,
        }

    def validate(self) -> list[str]:
        """校验 Triton 编译配置, 返回错误列表"""
        errors = []
        if not isinstance(self.num_warps, int) or self.num_warps <= 0:
            errors.append(f"TritonCompileConfig.num_warps 必须是正 int, 实际 {self.num_warps!r}")
        elif self.num_warps & (self.num_warps - 1):
            errors.append(
                f"TritonCompileConfig.num_warps={self.num_warps} 必须是 2 的幂 "
                "(否则 warp 调度会产生未定义行为)"
            )
        if not isinstance(self.num_stages, int) or self.num_stages <= 0:
            errors.append(f"TritonCompileConfig.num_stages 必须是正 int, 实际 {self.num_stages!r}")
        elif self.num_stages > 8:
            errors.append(
                f"[WARNING] TritonCompileConfig.num_stages={self.num_stages} 超过 8, "
                "可能超出共享内存容量 (A100 常用 3~5)"
            )
        if not isinstance(self.enable_warp_specialization, bool):
            errors.append("TritonCompileConfig.enable_warp_specialization 必须是 bool")
        if not isinstance(self.enable_fp_fusion, bool):
            errors.append("TritonCompileConfig.enable_fp_fusion 必须是 bool")
        if not isinstance(self.max_num_imprecise_acc, int) or self.max_num_imprecise_acc < 0:
            errors.append(f"TritonCompileConfig.max_num_imprecise_acc 必须是非负 int, 实际 {self.max_num_imprecise_acc!r}")
        return errors

    @classmethod
    def from_dict(cls, d: dict) -> "TritonCompileConfig":
        return cls(
            num_warps=d.get("num_warps", 4),
            num_stages=d.get("num_stages", 2),
            enable_warp_specialization=d.get("enable_warp_specialization", False),
            enable_fp_fusion=d.get("enable_fp_fusion", True),
            max_num_imprecise_acc=d.get("max_num_imprecise_acc", 0),
        )


@dataclass
class SourceSpec:
    """源算子描述"""
    framework: str = "pytorch"
    code_path: Optional[str] = None
    kernel_type: str = ""
    fused_ops: list = field(default_factory=list)
    complexity: TaskComplexity = TaskComplexity.MEDIUM
    #: 可外挂参考实现的 Python 源码 (须定义 `def reference(**inputs)`)。
    #: 非空时 L2/L3 的参考与 eager 基线**都用它**, 不再按 kernel_type 查内建表。
    #: 新架构算子 (CSA/HCA/MLA…) 没有库对手, 参考只能由任务侧带来 ——
    #: 见 `operator_agent/decide/reference.py` 与 `operator_agent/ops/csa_compress.py`。
    reference_source: Optional[str] = None
    # Explicit/unresolved operator parameters are not implied by kernel_type.
    semantic_parameters: dict = field(default_factory=dict)

    # 已在项目中实现 / 被 KernelDB 收录的算子类型, 用于 Designer/Verifier 中做合法值范围校验
    _KNOWN_KERNEL_TYPES = frozenset({
        "matmul", "gemm",
        "softmax", "log_softmax",
        "layernorm", "rmsnorm", "swiglu",
        "attention", "flash_attention", "flash_attention_v2",
        "add", "relu", "gelu", "silu",
        "conv2d",
        # 新架构算子 (带 reference_source 才有意义; 不带时内建参考表查不到)
        "csa_compress", "csa_kv_compress",
        # 已注册的融合族。它有受信任的 correctness profile、参考实现与 case 生成器
        # (`decide/correctness_profiles.py` 的 REGISTERED_FUSED_KERNEL_TYPES),
        # 此前只是**没进这张词表** —— 于是「已知类型」与「系统真能跑的算子」两张表
        # 对不上。结构化声明要求 operator 落在闭合词表里，这个不一致就浮出来了。
        "fused_layernorm_residual",
    })

    def validate(self) -> list[str]:
        errors = []
        if not isinstance(self.kernel_type, str) or not self.kernel_type.strip():
            errors.append("source.kernel_type 不能为空字符串")
        elif self.kernel_type.lower() not in self._KNOWN_KERNEL_TYPES:
            # 非已知类型只 Warning (允许探索新算子), 不阻塞
            errors.append(
                f"[WARNING] source.kernel_type='{self.kernel_type}' 不在已知集合 "
                f"{sorted(self._KNOWN_KERNEL_TYPES)} 内, 请确认拼写"
            )
        if not isinstance(self.fused_ops, list):
            errors.append(f"source.fused_ops 必须是 list, 实际 {type(self.fused_ops).__name__}")
        if not isinstance(self.semantic_parameters, dict):
            errors.append("source.semantic_parameters 必须是映射")
        if not isinstance(self.complexity, TaskComplexity):
            errors.append(f"source.complexity 必须是 TaskComplexity 枚举")
        return errors


@dataclass
class TargetSpec:
    """目标硬件描述"""
    hardware: str = "mock_gpu"
    dsl: str = "python"          # python | triton | cuda_c | opencl | sycl
    compute_units: int = 64
    warp_size: int = 32
    vector_width: int = 128
    triton_config: Optional[TritonCompileConfig] = None  # Triton 专用编译配置
    #: 这次运行**要求执行侧具备**的 `Cap`。消费方声明自己需要什么 (与 `Backend.require()`
    #: 同一套词汇), 缺了不是「降级继续」而是「这份读数没有资格判定 L3」——
    #: 见 `measurement.provenance_conflicts` 与 doc 49 §3.5 第 2/3 处。
    #:
    #: 默认空集是有意的: 本地 mock 运行本来就没有真卡, 无条件要求 `REAL_DEVICE`
    #: 等于把整条离线链路判死。要真卡的是**量具与真机驱动**, 由它们显式声明
    #: (`benchmarks/drivers/harness_pass_rate.py` 就是这么声明的)。
    required_caps: tuple = ()

    # 已知硬件 + 已知 DSL (允许 Router 的 _DSL_CAPABILITY 之外的值, 只做 warning)
    # 2026-12-08：`Router` 已退役 ⇒ 这条宽容分支**没有活读者**了（只被 Router 调用过）。
    _KNOWN_HARDWARE = frozenset({
        "nvidia_gpu", "mock_gpu",
        "ascend", "npu",
        "amd_gpu", "rocm",
    })
    _KNOWN_DSL = frozenset({e.value for e in DSLEnum})

    def __post_init__(self):
        """当 dsl 为 triton 但未提供 config 时，自动创建默认配置"""
        if DSLEnum.is_triton(self.dsl) and self.triton_config is None:
            self.triton_config = TritonCompileConfig()
        # `required_caps` 一律归一成 `Cap` 成员的 frozenset。走 `Cap(v)` 而不是原样收
        # 字符串: 闭合词汇的意义就是「拼错的名字在写下的那一刻炸」。收字符串的话,
        # 一个拼错的要求会被下游的集合差读成「不要求任何事」, 门就此静默敞开
        # (doc 49 §4.1 第 2 条)。
        self.required_caps = frozenset(Cap(v) for v in (self.required_caps or ()))

    def validate(self) -> list[str]:
        errors = []
        if not isinstance(self.hardware, str) or not self.hardware.strip():
            errors.append("target.hardware 不能为空")
        elif self.hardware.lower() not in self._KNOWN_HARDWARE:
            errors.append(
                f"[WARNING] target.hardware='{self.hardware}' 不在已知集合 "
                f"{sorted(self._KNOWN_HARDWARE)} 内"
            )
        if not isinstance(self.dsl, str) or not self.dsl.strip():
            errors.append("target.dsl 不能为空")
        elif self.dsl.lower() not in self._KNOWN_DSL:
            errors.append(
                f"target.dsl='{self.dsl}' 不在允许集合 {sorted(self._KNOWN_DSL)} 内"
            )
        for name in ("compute_units", "warp_size", "vector_width"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                errors.append(f"target.{name} 必须是正 int, 实际 {value!r}")
        if DSLEnum.is_triton(self.dsl) and self.triton_config is not None:
            errors.extend(self.triton_config.validate())
        return errors


def _as_case(item):
    """`ConstraintSpec.cases` 的一项 → `BenchmarkCase`

    两条都收：**JSON 原生的 dict**（落盘/传输那条路）与**已经在进程里的 `BenchmarkCase`**
    （真机驱动那条路 —— 声明就是从它手里那组输入派生的，再往返一趟 JSON 只会多一个会漂的
    环节）。读不出来抛 `BenchCaseError`（失败关闭）。
    """
    if isinstance(item, BenchmarkCase):
        return item
    return BenchmarkCase.from_dict(item)


@dataclass
class ConstraintSpec:
    """约束条件"""
    precision: Precision = Precision.FP32
    min_speedup: float = 1.0
    max_error: float = 1e-5
    #: §6.2 条款 2/4：必须参与判决的 case（`contract.case_key` 的字符串，缺一不可）。
    #: 空 = **任务没声明** ⇒ 契约里也是空 ⇒ 判据按「未确立」走，不是「都通过了」。
    required_cases: tuple = ()
    #: §6.2 条款 3：`{case: 允许的回退比例}`（JSON 原生 dict；冻结进契约时转成
    #: tuple-of-pairs 以进 hash）。negative 值 = 要求**比基线更快**（值必须 > -1）。
    max_regression: dict = field(default_factory=dict)
    #: §6.2 的**目标函数**: `{case: 权重}`（JSON 原生 dict；冻结进契约时转 tuple-of-pairs
    #: 以进 hash）。权重之和必须 > 0；负权与坏值一律拒绝（失败关闭）。
    case_weights: dict = field(default_factory=dict)
    #: §6.2 的聚合口径（`contract.CASE_AGGREGATES` 之一）。空串 = 没声明。
    aggregate: str = ""
    #: §3.4 的**形状分布**：kernel 级 shape（matmul 是 `(M,N,K)`、归一化/逐元素是 `(M,N)`）。
    #: 空 = 任务没声明（契约里仍是老的代表形状，不派生 case）。声明了 ⇒ 契约按它派生
    #: `cases`（**具体输入**）；并且 §3.4 规范 2 的原话是「候选须在**全部**形状上通过」⇒
    #: 派生出的全部 case 进 `required_cases`（除非任务自己显式声明了 `required_cases`）。
    shapes: tuple = ()
    #: §3.4 的 `BenchmarkCase`（**具体输入**）：`({"name":…, "seed":…, "tensors": [{"name":…,
    #: "shape":[…], "dtype":…}, …]}, …)`（JSON 原生 —— 任务要能落盘、能过传输）。与 `shapes`
    #: 同时声明时两处必须对得上（派生 key 集合一致），否则**拒绝冻结**（两个真相来源会漂）。
    cases: tuple = ()
    #: §20: independent L2 inputs; never used as L3 performance cases.
    #: Accepts a CorrectnessSuite or its JSON-native content_dict() representation.
    correctness_suite: Optional[Any] = None
    # None keeps legacy behavior. New formal entry points require a trusted profile.
    correctness_profile: Optional[str] = None
    reference_contract: Optional[Any] = None
    #: 框架验收判据（可选，闭合子键见 `task_declaration.FRAMEWORK_ACCEPT_KEYS`）。声明了 ⇒
    #: 冻结进契约 hash，`accept` 的运行时参数必须与它一致（否则拒判）；None = 未声明
    #: （`accept` 沿用运行时参数，向后兼容）。与 `tolerance` 不同：它是纯声明的判据，进 hash。
    framework_accept: Optional[dict] = None
    _frozen_tolerance: Optional[tuple[Precision, dict]] = field(
        default=None, init=False, repr=False, compare=False)
    # Only reconstruction of a sealed pre-37 task may opt into the old suite.
    _legacy_attention: bool = field(default=False, init=False, repr=False, compare=False)

    def bind_frozen_tolerance(self, frozen: dict) -> None:
        """Bind the prepared run's L2 tolerance as runtime metadata."""
        self._frozen_tolerance = (self.precision, dict(frozen))

    @property
    def frozen_tolerance(self) -> Optional[dict]:
        bound = self._frozen_tolerance
        # A correctness-suite case can change the precision of its task copy.
        if bound is not None and bound[0] == self.precision:
            return dict(bound[1])
        return None

    def validate(self) -> list[str]:
        errors = []
        if not isinstance(self.precision, Precision):
            errors.append("constraints.precision 必须是 Precision 枚举")
        if self.correctness_profile is not None and not isinstance(self.correctness_profile, str):
            errors.append("constraints.correctness_profile 必须是字符串版本或 None")
        if self.reference_contract is not None:
            from ..decide.reference_contract import as_reference
            try:
                as_reference(self.reference_contract)
            except (ValueError, TypeError) as exc:
                errors.append(f"constraints.reference_contract: {exc}")
        if self.framework_accept is not None:
            # 复用声明层那一份闭合词表校验，免得任务侧与声明侧漂成两个词表。
            from .task_declaration import DeclarationError, _framework_accept
            try:
                _framework_accept(self.framework_accept)
            except DeclarationError as exc:
                errors.append(f"constraints.framework_accept: {exc.detail}")
        if self.correctness_suite is not None:
            try:
                as_suite(self.correctness_suite)
            except (ValueError, TypeError) as exc:
                errors.append(f"constraints.correctness_suite: {exc}")
        if not isinstance(self.min_speedup, (int, float)) or isinstance(self.min_speedup, bool):
            errors.append(f"constraints.min_speedup 必须是数值, 实际 {type(self.min_speedup).__name__}")
        elif self.min_speedup < 0:
            errors.append(f"constraints.min_speedup 不能为负, 实际 {self.min_speedup}")
        if not isinstance(self.max_error, (int, float)) or isinstance(self.max_error, bool):
            errors.append(f"constraints.max_error 必须是数值, 实际 {type(self.max_error).__name__}")
        elif self.max_error < 0:
            errors.append(f"constraints.max_error 不能为负, 实际 {self.max_error}")
        # §6.2 条款 2/3 的两项声明: 读不出来就报错。「一条读不出来的硬回退上限」比
        # 「没声明」危险得多 —— 判据面会以为自己有量具。
        for case in self.required_cases or ():
            if not isinstance(case, str) or not case.strip():
                errors.append(f"constraints.required_cases 里有一条不是非空字符串, 实际 {case!r}")
        if self.max_regression and not isinstance(self.max_regression, Mapping):
            errors.append("constraints.max_regression 必须是 {case: 数值} 映射, "
                          f"实际 {type(self.max_regression).__name__}")
        else:
            for case, limit in (self.max_regression or {}).items():
                if not isinstance(case, str) or not case.strip():
                    errors.append(f"constraints.max_regression 的 case 不是非空字符串, 实际 {case!r}")
                if not isinstance(limit, (int, float)) or isinstance(limit, bool):
                    errors.append(f"constraints.max_regression[{case!r}] 必须是数值, "
                                  f"实际 {type(limit).__name__}")
                elif not math.isfinite(float(limit)) or float(limit) <= -1.0:
                    errors.append(f"constraints.max_regression[{case!r}] 必须 > -1 且有限, "
                                  f"实际 {limit!r}")
        if self.case_weights and not isinstance(self.case_weights, Mapping):
            errors.append("constraints.case_weights 必须是 {case: 权重} 映射, "
                          f"实际 {type(self.case_weights).__name__}")
        else:
            _w_sum = 0.0
            for case, weight in (self.case_weights or {}).items():
                if not isinstance(case, str) or not case.strip():
                    errors.append(f"constraints.case_weights 的 case 不是非空字符串, 实际 {case!r}")
                if not isinstance(weight, (int, float)) or isinstance(weight, bool):
                    errors.append(f"constraints.case_weights[{case!r}] 必须是数值, "
                                  f"实际 {type(weight).__name__}")
                elif not math.isfinite(float(weight)) or float(weight) < 0.0:
                    errors.append(f"constraints.case_weights[{case!r}] 必须 >= 0 且有限, "
                                  f"实际 {weight!r}")
                else:
                    _w_sum += float(weight)
            if self.case_weights and _w_sum <= 0:
                errors.append("constraints.case_weights 的权重之和必须 > 0")
        # §3.4 的形状分布与具体输入：读不出来就报错（同 `max_regression` 那条纪律 —— 一条
        # 读不出来的声明比「没声明」危险得多，契约会以为自己有量具）。
        if self.shapes and not isinstance(self.shapes, (list, tuple)):
            errors.append("constraints.shapes 必须是 shape 序列, "
                          f"实际 {type(self.shapes).__name__}")
        else:
            for shape in self.shapes or ():
                if not isinstance(shape, (list, tuple)) or not shape:
                    errors.append(f"constraints.shapes 里有一条不是非空 shape: {shape!r}")
                    continue
                for dim in shape:
                    if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
                        errors.append(f"constraints.shapes 的维度必须是非负 int: {shape!r}")
                        break
        if self.cases and not isinstance(self.cases, (list, tuple)):
            errors.append("constraints.cases 必须是 case 声明序列, "
                          f"实际 {type(self.cases).__name__}")
        else:
            for item in self.cases or ():
                try:
                    _as_case(item)
                except BenchCaseError as exc:
                    errors.append(f"constraints.cases 里有一条读不出来: {exc}")
        # 聚合口径走契约的词表（同一份常量, 免得任务侧与契约侧漂成两个词表）
        if self.aggregate and self.aggregate not in CASE_AGGREGATES:
            errors.append(f"constraints.aggregate 不在词表里 {CASE_AGGREGATES}, "
                          f"实际 {self.aggregate!r}")
        return errors


@dataclass
class TaskSchema:
    """标准任务描述 - 所有下游模块的统一契约"""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    task_type: TaskType = TaskType.OPERATOR_GENERATION
    source: SourceSpec = field(default_factory=SourceSpec)
    target: TargetSpec = field(default_factory=TargetSpec)
    constraints: ConstraintSpec = field(default_factory=ConstraintSpec)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        target_dict = {
            "hardware": self.target.hardware,
            "dsl": self.target.dsl,
            "compute_units": self.target.compute_units,
            "warp_size": self.target.warp_size,
        }
        if self.target.triton_config:
            target_dict["triton_config"] = self.target.triton_config.to_dict()
        # 只在非空时写: 产物里一个恒为 [] 的键会被读成「任务声明过、要求为空」,
        # 而绝大多数任务确实没声明 —— 这两种情况该在产物里长得不一样。
        if self.target.required_caps:
            target_dict["required_caps"] = sorted(
                c.value for c in self.target.required_caps)
        constraints_dict = {
            "precision": self.constraints.precision.value,
            "min_speedup": self.constraints.min_speedup,
            "max_error": self.constraints.max_error,
        }
        # 只在非空时写（同 target.required_caps 的理由）：产物里一个恒为 [] / {} 的键会被
        # 读成「任务声明过、要求为空」，而绝大多数任务确实没声明 —— 两种情形该长得不一样。
        if self.constraints.required_cases:
            constraints_dict["required_cases"] = list(self.constraints.required_cases)
        if self.constraints.max_regression:
            constraints_dict["max_regression"] = dict(self.constraints.max_regression)
        # 同 `required_cases` 的纪律: **非空才写** —— 空 = 没声明（老任务载荷里本来也
        # 没有这两个键），于是「有↔无」在 to_dict 这一层也是可区分的。
        if self.constraints.case_weights:
            constraints_dict["case_weights"] = dict(self.constraints.case_weights)
        if self.constraints.aggregate:
            constraints_dict["aggregate"] = str(self.constraints.aggregate)
        # §3.4 的两项（形状分布 / 具体输入）同一条纪律: **非空才写**。空 = 没声明 —— 老任务
        # 载荷里本来也没有这两个键，于是「有↔无」在 to_dict 这一层也是可区分的。
        if self.constraints.shapes:
            constraints_dict["shapes"] = [[int(d) for d in s] for s in self.constraints.shapes]
        if self.constraints.cases:
            constraints_dict["cases"] = [_as_case(c).to_dict()
                                         for c in self.constraints.cases]
        if self.constraints.correctness_suite is not None:
            constraints_dict["correctness_suite"] = as_suite(
                self.constraints.correctness_suite).content_dict()
        if self.constraints.correctness_profile is not None:
            constraints_dict["correctness_profile"] = self.constraints.correctness_profile
        if self.constraints.reference_contract is not None:
            from ..decide.reference_contract import as_reference
            constraints_dict["reference_contract"] = as_reference(self.constraints.reference_contract).content_dict()
        if self.constraints.framework_accept is not None:
            constraints_dict["framework_accept"] = dict(self.constraints.framework_accept)
        source_dict = {
            "framework": self.source.framework,
            "kernel_type": self.source.kernel_type,
            "fused_ops": self.source.fused_ops,
            "complexity": self.source.complexity.value,
        }
        if self.source.semantic_parameters:
            source_dict["semantic_parameters"] = dict(self.source.semantic_parameters)
        return {
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "source": source_dict,
            "target": target_dict,
            "constraints": constraints_dict,
        }

    def validate(self) -> list[str]:
        """校验任务描述契约, 统一收集所有子字段的错误; 返回空列表=全部通过"""
        errors = []
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            errors.append("task.task_id 不能为空")
        if not isinstance(self.task_type, TaskType):
            errors.append("task.task_type 必须是 TaskType 枚举")
        # 子结构校验: 合并各组件的错误, 加上所属前缀便于定位
        for prefix, obj in (
            ("task.source", self.source),
            ("task.target", self.target),
            ("task.constraints", self.constraints),
        ):
            sub_errs = obj.validate()
            for e in sub_errs:
                # WARNING 不加前缀, 保持可读性; 其他错误标明来源
                if e.startswith("[WARNING]"):
                    errors.append(e)
                else:
                    errors.append(f"{prefix}: {e}")
        return errors


@dataclass
class TilingStrategy:
    """Tiling策略"""
    block_m: int = 64
    block_n: int = 64
    block_k: int = 32

    # 允许的 tile 取值 (2 的幂, 覆盖小/中/大矩阵常见配置)
    _ALLOWED_BLOCK_M_N = frozenset({16, 32, 64, 128, 256, 512})
    _ALLOWED_BLOCK_K = frozenset({16, 32, 64, 128})

    def validate(self) -> list[str]:
        """校验 tile 参数合法性, 返回错误列表 (空=通过)"""
        errors = []
        for name, value, allowed in (
            ("block_m", self.block_m, self._ALLOWED_BLOCK_M_N),
            ("block_n", self.block_n, self._ALLOWED_BLOCK_M_N),
            ("block_k", self.block_k, self._ALLOWED_BLOCK_K),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                errors.append(f"tiling.{name} 必须是 int, 实际 {type(value).__name__}")
                continue
            if value <= 0:
                errors.append(f"tiling.{name} 必须为正整数, 实际 {value}")
            elif value not in allowed:
                errors.append(
                    f"tiling.{name}={value} 不在允许集合 {sorted(allowed)} 内; "
                    "请选 2 的幂的常见 tile (避免非对齐 tile 导致编译/性能异常)"
                )
        return errors


@dataclass
class MemoryPlan:
    """内存层次规划"""
    global_memory: list = field(default_factory=list)
    local_memory: list = field(default_factory=list)
    register_memory: list = field(default_factory=list)


@dataclass
class PipelineStage:
    """流水线阶段"""
    stage: str = ""
    source: str = ""
    destination: str = ""
    hint: str = ""


@dataclass
class UnifiedSketch:
    """Designer Agent 输出的统一设计草图"""
    algorithm: str = ""
    version: int = 1
    tiling: TilingStrategy = field(default_factory=TilingStrategy)
    memory_plan: MemoryPlan = field(default_factory=MemoryPlan)
    pipeline: list = field(default_factory=list)
    target_dsl: str = "python"
    optimization_hints: list = field(default_factory=list)
    # C2 热/冷两层 (docs/research/20 第三节)。`optimization_hints` 是**累计日志**
    # (冷层, 只进快照与 SearchAgent); `hints_this_version` 是本轮 SearchAgent 新提的
    # 那条 (热层, 唯一进 Coder prompt 的)。
    # 这里刻意不做摘要/压缩器: 一手证据是递归摘要会毁掉事实与操作性约束, 而我方
    # 的历史负担是「逐轮堆积」—— 不注入就行, 不需要压。
    hints_this_version: list = field(default_factory=list)

    def hot_hints(self) -> list:
        """给 Coder 看的那一份: 本轮新 hint; 第一轮还没有「本轮」, 退回全量日志"""
        return self.hints_this_version or self.optimization_hints

    def to_prompt_dict(self) -> dict:
        """渲染进 prompt 的 sketch 结构: **不带任何 hint**

        hint 在 prompt 里只留一个通道 —— 模板的 {{optimization_hints}} 块 (渲染的是
        hot_hints())。此前 sketch JSON 与该块是同一份内容的两个注入点, 实测每条
        hint 在 Coder prompt 里出现两次。
        """
        d = self.to_dict()
        d.pop("optimization_hints", None)
        d.pop("hints_this_version", None)
        return d

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "version": self.version,
            "tiling": {
                "block_m": self.tiling.block_m,
                "block_n": self.tiling.block_n,
                "block_k": self.tiling.block_k,
            },
            "memory_plan": {
                "global": self.memory_plan.global_memory,
                "local": self.memory_plan.local_memory,
                "register": self.memory_plan.register_memory,
            },
            "pipeline": [
                {"stage": p.stage, "from": p.source, "to": p.destination, "hint": p.hint}
                for p in self.pipeline
            ],
            "target_dsl": self.target_dsl,
            "optimization_hints": self.optimization_hints,
            "hints_this_version": self.hints_this_version,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UnifiedSketch":
        """从 to_dict() 产物反序列化, 缺失字段用默认值填充 (向前兼容)"""
        tiling_d = d.get("tiling") or {}
        mem_d = d.get("memory_plan") or {}
        pipe_d = d.get("pipeline") or []
        return cls(
            algorithm=d.get("algorithm", "matmul"),
            version=int(d.get("version") or 1),
            tiling=TilingStrategy(
                block_m=int(tiling_d.get("block_m") or 64),
                block_n=int(tiling_d.get("block_n") or 64),
                block_k=int(tiling_d.get("block_k") or 32),
            ),
            memory_plan=MemoryPlan(
                global_memory=mem_d.get("global", ""),
                local_memory=mem_d.get("local", ""),
                register_memory=mem_d.get("register", ""),
            ),
            pipeline=[
                PipelineStage(
                    stage=p.get("stage"),
                    source=p.get("from"),
                    destination=p.get("to"),
                    hint=p.get("hint"),
                )
                for p in pipe_d
                if isinstance(p, dict)
            ],
            target_dsl=d.get("target_dsl", "python"),
            optimization_hints=list(d.get("optimization_hints") or []),
            hints_this_version=list(d.get("hints_this_version") or []),
        )

    _KNOWN_ALGORITHMS = frozenset({
        "tiled_gemm", "tiled_matmul", "gemm", "matmul",
        "online_softmax", "softmax",
        "layernorm", "rmsnorm", "swiglu",
        "flash_attention_v1", "flash_attention_v2", "flash_attention",
        "elementwise",
    })

    def validate(self) -> list[str]:
        """校验 Sketch 合法性校验, 返回错误列表 (空=通过); 对应 Hermes Function-Calling 的 function schema 校验

        该方法拦截 LLM 在 Designer 输出的典型错误(乱码)."""
        errors = []
        if not isinstance(self.algorithm, str) or not self.algorithm.strip():
            errors.append("sketch.algorithm 不能为空 (Designer 必须给出明确算法名)")
        elif self.algorithm.lower() not in self._KNOWN_ALGORITHMS:
            errors.append(
                f"[WARNING] sketch.algorithm='{self.algorithm}' 不在已知集合 "
                f"{sorted(self._KNOWN_ALGORITHMS)} 内, 请确认; 仅当确实在探索新算子时才允许"
            )
        if not isinstance(self.version, int) or isinstance(self.version, bool) or self.version <= 0:
            errors.append(f"sketch.version 必须是正 int, 实际 {self.version!r}")

        # Tiling
        tiling_errs = self.tiling.validate()
        errors.extend(f"sketch: {e}" for e in tiling_errs)

        # pipeline 中每个 stage 的结构校验
        if not isinstance(self.pipeline, list):
            errors.append(f"sketch.pipeline 必须是 list, 实际 {type(self.pipeline).__name__}")
        else:
            for i, stage in enumerate(self.pipeline):
                if not isinstance(stage, PipelineStage):
                    errors.append(
                        f"sketch.pipeline[{i}] 必须是 PipelineStage 实例, 实际 {type(stage).__name__}")

        # target_dsl 校验
        if not isinstance(self.target_dsl, str) or not self.target_dsl.strip():
            errors.append("sketch.target_dsl 不能为空")
        elif self.target_dsl.lower() not in {e.value for e in DSLEnum}:
            errors.append(
                f"sketch.target_dsl='{self.target_dsl}' 不在允许集合 {sorted(e.value for e in DSLEnum)} 内"
            )

        # optimization_hints 类型校验
        if not isinstance(self.optimization_hints, list):
            errors.append("sketch.optimization_hints 必须是 list")
        elif any(not isinstance(h, str) for h in self.optimization_hints):
            errors.append("sketch.optimization_hints 所有元素必须是 str")

        # memory_plan 类型
        mp = self.memory_plan
        for name in ("global_memory", "local_memory", "register_memory"):
            val = getattr(mp, name)
            if not isinstance(val, list):
                errors.append(f"sketch.memory_plan.{name} 必须是 list, 实际 {type(val).__name__}")
        return errors


@dataclass
class VerificationResult:
    """验证结果"""
    level: VerificationLevel
    passed: bool
    message: str = ""
    metrics: dict = field(default_factory=dict)
    error_log: Optional[str] = None


@dataclass
class KernelArtifact:
    """最终输出的 Kernel 产物"""
    kernel_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    task_id: str = ""
    code: str = ""
    language: str = "python"           # python | triton | cuda_c
    sketch: Optional[UnifiedSketch] = None
    verification_results: list = field(default_factory=list)
    benchmark_data: dict = field(default_factory=dict)
    compile_info: dict = field(default_factory=dict)  # 编译元信息 (Triton: num_warps, registers, etc.)
    iteration_history: list = field(default_factory=list)  # 血缘: 每轮 {round, action, all_passed, gflops}
    #: 本次运行的环境指纹 (`environment.fingerprint_of` 的产物)。它以前只在
    #: 旧内层循环里被 `print` 一次就丢掉 (doc 49 §3.5 第 1 处), 于是「环境漂移自检」
    #: 这句注释描述的是一个不存在的机制。落盘的读者是**下一次运行**: 没有它, 下一次
    #: 就无从比较。
    environment_fingerprint: dict = field(default_factory=dict)
    #: 与上一次运行的指纹比较结果 (`environment.EnvironmentDrift.as_dict()`)。
    #: None = 本次没做比较 (无从比较时也写一个 comparable=False 的字典, 不写 None)。
    environment_drift: Optional[dict] = None
    metadata: Optional[dict] = None    # 存放成本监控账单 / 执行快照路径 等外挂字段 (可 JSON 化)
    #: 续跑的实际结果 (`resumed` / `no_snapshot` / `unreadable_snapshot` / `task_mismatch`
    #: / `not_requested`, 带候选数与原因)。
    #: ⚠️ **刻意不塞进 `metadata`**: `metadata` 整个不进 `result.json`
    #: (`artifact_store.py:73` 的注释), 挂在那儿就是下一份「算了没人读」—— 而这一项的
    #: 读者正是「这次续跑到底续上了没有」这件事本身 (doc 50)。
    resume_status: Optional[dict] = None
    #: 两次独立重测确认记录 (`confirm.ConfirmRecord` 兼容形态: 有
    #: ok/speedup/validity/independent 属性即可)。
    #: WHY (spine-review P2-10): 旧内层循环的入库写入点用
    #: `getattr(artifact, "remeasure", None)` 读它, 但字段从未声明 →
    #: 生产路径无人写入 → 要求两次确认时入库率 100% 归零。
    #: 声明字段让「没有重测」与「有重测但没过」成为可写、可查的数据。
    #: ⚠️ 今天两次确认是**不变量**（设计 §3.5, 见 CHECKLOG I79）: `all_passed` 的产物
    #: 一定会被写进这个字段, 所以「字段在、值恒 None」这一档不再可能。
    remeasure: Optional[Any] = None
    saved_dir: str = ""                # ArtifactStore.save 落盘目录 (由编排层赋值, 便于引用)
    created_at: float = field(default_factory=time.time)

    @property
    def all_passed(self) -> bool:
        return all(v.passed for v in self.verification_results)

    @property
    def is_triton(self) -> bool:
        """判断是否为 Triton kernel"""
        return DSLEnum.is_triton(self.language)

    def to_summary(self) -> dict:
        """生成摘要信息"""
        return {
            "kernel_id": self.kernel_id,
            "task_id": self.task_id,
            "language": self.language,
            "code_length": len(self.code),
            "sketch_version": self.sketch.version if self.sketch else None,
            "all_passed": self.all_passed,
            "benchmark": self.benchmark_data,
            "compile_info": self.compile_info,
        }
