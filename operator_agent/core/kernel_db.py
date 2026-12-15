"""
Kernel Database & RAG 检索
结构化键检索的历史案例库 (原注释自称 "embedding-like" 是误导: 这里从来没有 embedding,
`search()` 走的是硬过滤 + 词元重叠评分 —— 与外部调研的结论一致, 见 docs/research/43)。

持久化: 一条 JSONL 事件日志, 启动时重放 (缺口 2 之前是「零文件 I/O」, 语料永远是
_init_seed_data() 里那 6 条字面量)。
"""

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from ._harness_controls import enabled as harness_controls_enabled
from ..core.kernel_templates import SOFTMAX_TRITON
from ..core.schemas import UnifiedSketch
from .hardware_caps import same_hardware


def _tokenize(text: str) -> set:
    """将文本切分为小写词元集合 (用于相关性评分)"""
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def _perf_weight(record: "KernelRecord") -> float:
    """历史高性能案例的排序加分 (沿用旧口径的量级: 最多加 1.0)

    三条口径, 按证据强度排:
      1. 有可信同机加速比 (`score`) 就用它, 上限截在 3.0× —— 加速比再高也不该盖过相关性本身。
      2. 没有 score 但**这台卡上实测过** (`measurement_validity` 非空) 的, 才回退到 gflops。
      3. 两者皆无 ⇒ **不加分**。这一条是本函数唯一的行为变化: 6 条手写 seed 的
         `performance` (8.5 / 5.2 / 85.0 / 30.0 / 60.0 / 35.0) 是我抄进来的**先验数**,
         从来没有在哪台卡上测过, 而旧写法把它们换算成 0.05–0.85 的加分 —— 实测一下就知道
         后果: 全库权重最高的那条是 `seed_triton_001` 的 0.85, 而真机跑出来、带 valid 档位的
         那 8 条只有 0.35–0.44。**没测过的数字在同一条轴上赢了测过的数字。**
         (缺口 1 的那句老话在这里的形态: 缺证据不等于零证据, 但更不能当成正证据。)

    ⚠️ 仍然没有解决的 (记在 doc 49 §八 第 14 条, 不在这里顺手改): 第 2 条那个 gflops 回退
    对 memory-bound 算子依旧失真 —— gflops 高的访存核可能是错的示范 (缺口 4 的原始证据)。
    要换的口径是「离这台卡的可达上界还有多远」, 而它需要两个今天不存在的东西:
    ① `KernelRecord` 里没有 `bound_type` 的**写者**; ② doc 42 已量出可达上界是**按 shape
    索引的曲线**, 标量分母装不下, 且 `peak_trusted=False` 时那个百分比本身不可信。
    先加字段再加排序 = 造一份新的「算了没人读」。
    """
    if record.score > 0:
        return min(record.score, 3.0) / 3.0
    if not record.measurement_validity:
        return 0.0
    return min(record.performance, 100.0) / 100.0


# `OPERATOR_AGENT_KERNEL_DB=off` 与另外两条 env 一样用于「跑测试不得改动仓库状态」
_DISABLED = ("off", "none", "0", "false")


@dataclass
class KernelRecord:
    """数据库中的 Kernel 记录"""
    kernel_id: str
    algorithm: str
    hardware: str
    dsl: str              # python | triton | cuda_c
    code: str
    sketch: Optional[dict] = None
    performance: float = 0.0  # GFLOPS
    tags: list = field(default_factory=list)
    compile_info: dict = field(default_factory=dict)  # 编译元信息
    # ---- 下面几条服务于「这条经验值不值得被再次取用」(docs/research/43 第四节) ----
    # score: 可信的同机加速比。**不是** gflops —— 缺口 4 之前判据固定看 gflops,
    # 对 memory-bound 算子整个失真 (doc 00 缺口 4 的原始证据)。它的读者是 search():
    # 历史高性能案例的排序权重。
    score: float = 0.0
    # 入库那一刻的测量有效性档位。没这个字段就没法区分「核真的快」和
    # 「数字描述的是 launch 开销」(缺口 1), 而持久化会把后者一起固化成经验。
    # 读者: 门 (measurement.persist_decision) 与 summary() 里的分档计数。
    measurement_validity: str = ""
    retrieved_count: int = 0
    created_at: float = 0.0
    # ⚠️ 刻意**没有** `is_buggy` 与 `shape_key`：前者在这条路径上没有写者 (只入库
    # all_passed 的核)，后者的读者 (按 shape 聚合可达上界, 见 doc 42 第六节) 还不存在。
    # 空字段就是下一份「算了没人读」。

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "KernelRecord":
        # 忽略未知键: 老日志里没新字段, 新日志多出的字段也不该让旧版本读不了。
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})



# ─── Triton 种子代码 ──────────────────────────────────────────

_TRITON_MATMUL_CODE = """import triton
import triton.language as tl
import torch

@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        mask_a = (offs_m[:, None] < M) & ((k + offs_k[None, :]) < K)
        mask_b = ((k + offs_k[:, None]) < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c = acc.to(tl.float32)
    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=mask_c)

def kernel(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    M, K = A.shape
    K, N = B.shape
    C = torch.empty((M, N), device=A.device, dtype=torch.float32)
    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']), triton.cdiv(N, META['BLOCK_N']))
    matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1), BLOCK_M=128, BLOCK_N=128, BLOCK_K=32)
    return C
"""

# 单一真源: kernel_templates.py。此处曾与 rule_templates._SOFTMAX_TRITON 逐字重复
# （675 字符），两份都在跑而没有任何断言让它们同源。
# 见 tests/unit/test_template_single_source.py。
_TRITON_SOFTMAX_CODE = SOFTMAX_TRITON

_TRITON_ATTENTION_CODE = """import triton
import triton.language as tl
import torch

@triton.jit
def attention_kernel(q_ptr, k_ptr, v_ptr, o_ptr, seq_len, d_k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, d_k)
    q = tl.load(q_ptr + offs_m[:, None] * d_k + offs_d[None, :])
    acc = tl.zeros((BLOCK_M, d_k), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), -float('inf'), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n_start in range(0, seq_len, BLOCK_N):
        n = n_start + offs_n
        mask_n = n < seq_len
        k = tl.load(k_ptr + n[:, None] * d_k + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptr + n[:, None] * d_k + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        scores = tl.dot(q, k.T) / tl.sqrt(tl.cast(d_k, tl.float32))
        scores = tl.where(mask_n[None, :], scores, -float('inf'))
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        p = tl.where(mask_n[None, :], p, 0.0)
        l_new = alpha * l_i + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_new
        l_i = l_new
    o = acc / l_i[:, None]
    tl.store(o_ptr + offs_m[:, None] * d_k + offs_d[None, :], o)

def kernel(Q, K, V):
    seq_len, d_k = Q.shape
    O = torch.empty((seq_len, d_k), device=Q.device, dtype=torch.float32)
    BLOCK_M = 64
    BLOCK_N = 64
    grid = (triton.cdiv(seq_len, BLOCK_M),)
    attention_kernel[grid](Q, K, V, O, seq_len, d_k, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return O
"""

_TRITON_LAYERNORM_CODE = """import triton
import triton.language as tl
import torch

@triton.jit
def layernorm_kernel(X_ptr, Y_ptr, W_ptr, B_ptr, M, N, stride_x, stride_y, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x_ptrs = X_ptr + row * stride_x + offs
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / N
    inv_std = 1.0 / tl.sqrt(var + eps)
    x_norm = x_centered * inv_std
    w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = x_norm * w + b
    y_ptrs = Y_ptr + row * stride_y + offs
    tl.store(y_ptrs, y.to(tl.float32), mask=mask)

def kernel(X: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    M, N = X.shape
    Y = torch.empty_like(X)
    BLOCK_SIZE = triton.next_power_of_2(N)
    layernorm_kernel[(M,)](X, Y, weight, bias, M, N, X.stride(0), Y.stride(0), eps, BLOCK_SIZE=BLOCK_SIZE)
    return Y
"""


class KernelDatabase:
    """
    算子数据库 - 存储 & 检索历史成功案例 (结构化键, 无 embedding)

    持久化是一行一条 JSON 的**追加式事件日志** (`kernel` / `retrieved`), 启动时重放。
    为什么是这个形态而不是向量库 / SQLite: 见 docs/research/43 第二、四节 ——
    检索键是结构化的 (`algorithm`/`hardware`/`dsl` + 词元评分), 语料量级是几百条,
    而三个用 embedding 的外部系统都依赖外部 embedding 服务, 与本项目的依赖约束冲突。
    """

    def __init__(self, jsonl_path: Optional[str] = None, persist_retrievals: bool = True):
        self._records: dict[str, KernelRecord] = {}
        self._jsonl = self._resolve_jsonl(jsonl_path)
        self._persist_retrievals = persist_retrievals
        self._init_seed_data()
        self.loaded_from_disk = 0
        self.disk_skipped_lines = 0
        self.disk_duplicate_admissions = 0
        self.persistence_error = ""
        self._durable_ids = set()
        self.retrievals_this_run = 0
        if self._jsonl is not None:
            self.replay()

    @staticmethod
    def _resolve_jsonl(jsonl_path: Optional[str]) -> Optional[Path]:
        """显式参数 > OPERATOR_AGENT_KERNEL_DB > <repo>/output/kernel_db.jsonl

        `output/` 已在 .gitignore 里 —— 语料是**这台机器**测出来的东西, 不进仓库
        (换一张卡, 里面的 score 就不成立了, 见 doc 42 的达成率口径)。
        值为 off/none/0/false 时只有 harness 进程内显式启用控制才关闭；普通环境变量
        只能重定向路径，不能关闭审计持久化。
        """
        p = jsonl_path or os.environ.get("OPERATOR_AGENT_KERNEL_DB", "").strip()
        if not p:
            p = str(Path(__file__).resolve().parents[2] / "output" / "kernel_db.jsonl")
        if p.lower() in _DISABLED:
            if harness_controls_enabled():
                return None
            # 环境变量只能重定向，不能关闭持久化；关闭只允许 harness 进程内显式启用。
            p = str(Path(__file__).resolve().parents[2] / "output" / "kernel_db.jsonl")
        return Path(p)

    # ---- 事件日志 ----

    @property
    def corpus_path(self):
        return str(self._jsonl.absolute()) if self._jsonl is not None else None

    def _append_event(self, event: dict) -> bool:
        if self._jsonl is None:
            return False
        from ..core import corpus_journal as journal
        try:
            with journal.locked_file(self._jsonl, create=True) as f:
                current = journal.scan(f)
                if current.errors:
                    raise ValueError("corpus corrupt: " + "; ".join(current.errors))
                journal.append(f, event, tail=current.tail)
                journal.fence(f, self._jsonl)
            self.persistence_error = ""
            return True
        except (OSError, ValueError, TypeError) as exc:
            self.persistence_error = f"{type(exc).__name__}: {exc}"
            return False

    def _install_scan(self, scan):
        records = {}
        skipped = scan.skipped
        for kid, raw in scan.records.items():
            try:
                records[kid] = KernelRecord.from_dict(raw)
            except (TypeError, KeyError):
                skipped += 1
        for kid in self._durable_ids - set(records):
            self._records.pop(kid, None)
        self._records.update(records)
        self._durable_ids = set(records)
        self.disk_skipped_lines = skipped
        self.disk_duplicate_admissions = scan.duplicates
        self.loaded_from_disk = scan.loaded

    def replay(self) -> int:
        """重放事件日志, 返回从磁盘读回的记录数 (不含 seed)

        坏行**跳过并计数**, 不整体放弃: 追加式日志被 Ctrl-C 截断最后一行是常态。
        """
        if self._jsonl is None or not self._jsonl.exists():
            self.disk_skipped_lines = 0
            return 0
        from ..core import corpus_journal as journal
        try:
            with journal.locked_file(self._jsonl) as f:
                scan = journal.scan(f)
                # Establish durability now before publishing a previously lost
                # receipt's complete event. Incomplete tails are never loaded.
                journal.fence(f, self._jsonl)
            self._install_scan(scan)
            self.persistence_error = "; ".join(scan.errors)
            return self.loaded_from_disk
        except (OSError, ValueError, TypeError) as exc:
            self.persistence_error = f"{type(exc).__name__}: {exc}"
            return 0

    def summary(self) -> str:
        """给人在每次运行的日志里读的一句 —— 没有这一句, 「载入了历史」就是看不见的"""
        if self._jsonl is None:
            return f"{len(self._records)} 条记录 (持久化关闭, 只有 seed)"
        n_seed = sum(1 for k in self._records if k.startswith("seed_"))
        mine = len(self._records) - n_seed
        used = sum(1 for r in self._records.values() if r.retrieved_count)
        # 分档计数是 `measurement_validity` 这个字段的读者: 语料里有多少是「当年测的时候
        # 就不干净」的, 直接决定这批 score 能不能拿去做判断 (doc 43 第四节的入库门)。
        tiers = {}
        for r in self._records.values():
            if r.kernel_id.startswith("seed_"):
                continue
            tiers[r.measurement_validity or "未标"] = tiers.get(r.measurement_validity or "未标", 0) + 1
        tier_text = " ".join(f"{k}={v}" for k, v in sorted(tiers.items())) or "无"
        return (f"{len(self._records)} 条记录 = seed {n_seed} + 历史 {mine} "
                f"(从 {self._jsonl.name} 重放 {self.loaded_from_disk} 条"
                f"{f', 跳过坏行 {self.disk_skipped_lines}' if self.disk_skipped_lines else ''}"
                f"); 曾被检索 {used} 条; 历史部分测量档位 {tier_text}"
                f"{'; 持久化异常: ' + self.persistence_error if self.persistence_error else ''}")

    def note_retrievals(self, ids: list) -> None:
        if not ids:
            return
        # 本次运行取用了多少条经验 —— 没有这个数, 「RAG 命中 N 个案例」就永远只是
        # 「语料里有 N 条」的另一种说法 (缺口 2 的原始失效方式)。与 D2 同一条纪律:
        # 先观测、看得见, 再谈用它定退役规则。
        self.retrievals_this_run += len(ids)
        if not self._persist_retrievals:
            return
        if not self._append_event({"event": "retrieved", "ids": list(ids), "at": time.time()}):
            return
        for kid in ids:
            r = self._records.get(kid)
            if r is not None:
                r.retrieved_count += 1

    def _init_seed_data(self):
        """预置种子数据，模拟历史成功案例"""

        # ─── Python 种子数据 (Mock GPU) ───
        py_matmul = KernelRecord(
            kernel_id="seed_py_001",
            algorithm="matmul",
            hardware="mock_gpu",
            dsl="python",
            code="# tiled matmul kernel (numpy)",
            sketch={
                "algorithm": "matmul",
                "tiling": {"block_m": 64, "block_n": 64, "block_k": 32},
            },
            performance=8.5,
            tags=["matmul", "standard", "tiled"],
        )
        self._records[py_matmul.kernel_id] = py_matmul

        py_softmax = KernelRecord(
            kernel_id="seed_py_002",
            algorithm="softmax",
            hardware="mock_gpu",
            dsl="python",
            code="# online softmax kernel (numpy)",
            sketch={
                "algorithm": "softmax",
                "tiling": {"block_m": 128, "block_n": 128, "block_k": 1},
            },
            performance=5.2,
            tags=["softmax", "reduction", "online"],
        )
        self._records[py_softmax.kernel_id] = py_softmax

        # ─── Triton 种子数据 (NVIDIA GPU) ───
        triton_matmul = KernelRecord(
            kernel_id="seed_triton_001",
            algorithm="matmul",
            hardware="nvidia_gpu",
            dsl="triton",
            code=_TRITON_MATMUL_CODE,
            sketch={
                "algorithm": "basic_matmul",
                "tiling": {"block_m": 128, "block_n": 128, "block_k": 32},
                "target_dsl": "triton",
                "l2_cache_grouping": False,
                "pointer_advancement": True,
                "three_arg_dot": False,
                "modulo_bounds": False,
            },
            performance=85.0,
            tags=["matmul", "triton", "basic", "tensor_core"],
            compile_info={
                "num_warps": 4,
                "num_stages": 2,
            },
        )
        self._records[triton_matmul.kernel_id] = triton_matmul

        triton_softmax = KernelRecord(
            kernel_id="seed_triton_002",
            algorithm="softmax",
            hardware="nvidia_gpu",
            dsl="triton",
            code=_TRITON_SOFTMAX_CODE,
            sketch={
                "algorithm": "online_softmax",
                "tiling": {"block_m": 128, "block_n": 128, "block_k": 1},
                "target_dsl": "triton",
            },
            performance=30.0,
            tags=["softmax", "triton", "reduction", "online"],
            compile_info={
                "num_warps": 4,
                "num_stages": 1,
            },
        )
        self._records[triton_softmax.kernel_id] = triton_softmax

        triton_attention = KernelRecord(
            kernel_id="seed_triton_003",
            algorithm="attention",
            hardware="nvidia_gpu",
            dsl="triton",
            code=_TRITON_ATTENTION_CODE,
            sketch={
                "algorithm": "flash_attention",
                "tiling": {"block_m": 64, "block_n": 64, "block_k": 64},
                "target_dsl": "triton",
            },
            performance=60.0,
            tags=["attention", "triton", "flash", "online_softmax", "a100"],
            compile_info={
                "num_warps": 8,
                "num_stages": 3,
            },
        )
        self._records[triton_attention.kernel_id] = triton_attention

        triton_layernorm = KernelRecord(
            kernel_id="seed_triton_004",
            algorithm="layernorm",
            hardware="nvidia_gpu",
            dsl="triton",
            code=_TRITON_LAYERNORM_CODE,
            sketch={
                "algorithm": "two_pass_layernorm",
                "tiling": {"block_size": 1024},
                "target_dsl": "triton",
                "fused_compute": False,
            },
            performance=35.0,
            tags=["layernorm", "triton", "normalization", "reduce"],
            compile_info={
                "num_warps": 4,
                "num_stages": 1,
            },
        )
        self._records[triton_layernorm.kernel_id] = triton_layernorm

    def search(
        self,
        algorithm: str = "",
        hardware: str = "",
        dsl: str = "",
        tags: list = None,
        limit: int = 5,
    ) -> list[KernelRecord]:
        """
        评分式检索 - 模拟多层级 RAG
        - hardware: 硬过滤 (mock_gpu 记录视为通用)
        - dsl: 精确匹配加权, python 作为通用回退
        - algorithm/tags: 词元重叠 + 子串相关性评分 (提供了查询但零相关则剔除)
        - 组内实测 best (score>0) **硬排最前** (P1-2): 相关性满分 2.0/词元而
          实测加分上限只有 1.0, 同一条轴上词元多的旧样本永远赢过实测 best。
          performance/gflops 不参与硬排序 (对 memory-bound 失真, doc 49 §八-14),
          只作第 2 级的轻微加分。
        返回: 第 0 级组内实测记录按 score 降序, 其余按总分降序, 共 limit 条
        """
        candidates = list(self._records.values())

        if hardware:
            candidates = [r for r in candidates if r.hardware == hardware or r.hardware == "mock_gpu"]

        query_tokens = _tokenize(algorithm + " " + " ".join(tags or []))
        scored: list[tuple[float, KernelRecord, bool]] = []
        for r in candidates:
            score = 0.0
            if dsl:
                if r.dsl == dsl:
                    score += 3.0
                elif r.dsl == "python":
                    score += 0.5
                else:
                    continue
            # 组内 = algorithm 子串命中 (hardware/dsl 在上面已是硬过滤)。
            # 组边界是两级排序的前提: 只许**本组**的实测 best 升到最前,
            # 别的算子就算实测过 (score 再高) 也不能插进本组前面。
            in_group = bool(algorithm) and algorithm.lower() in r.algorithm.lower()
            relevance = 0.0
            record_tokens = _tokenize(
                " ".join([r.algorithm, " ".join(r.tags), str(r.sketch or {})])
            )
            relevance += 2.0 * len(query_tokens & record_tokens)
            if in_group:
                relevance += 2.0
            if tags and any(t in r.tags for t in tags):
                relevance += 2.0
            if (algorithm or tags) and relevance == 0:
                continue
            score += relevance + _perf_weight(r)
            scored.append((score, r, in_group))

        # P1-2 短期 (generation-side-review): 两级排序, 让历史 best 不被相关性淹没。
        #   第 0 级: 本组且 score>0 (可信同机加速比), 按 score 降序, 同分按总分;
        #   第 1 级: 其余记录保持旧的总分降序 (相关性 + _perf_weight)。
        # 硬排序权**只给 score 不给 gflops 回退**: 回退口径对 memory-bound 失真
        # (doc 49 §八-14), 给它硬排序权会把失真放大成头名。
        def _rank(item):
            total, r, in_group = item
            if in_group and r.score > 0:
                return (0, -r.score, -total)
            return (1, -total)

        scored.sort(key=_rank)
        hits = [r for _, r, _ in scored[:limit]]
        # 检索计数是「这条经验有没有被用」的唯一证据链, 也是将来定退役规则的输入
        # (docs/research/43 第四节: 本轮**不设**阈值, 只攒数)。
        self.note_retrievals([r.kernel_id for r in hits])
        return hits

    def add(self, record: KernelRecord):
        """添加新记录 (只进内存)"""
        self._records[record.kernel_id] = record

    def promote(self, record: KernelRecord) -> bool:
        """入库 + 落盘。同 id 已存在且新分数不高时**不覆盖**。

        替换规则借自 ShinkaEvolve 的 crowding (`archive_selection_strategy="crowding"`:
        更相似的存档成员被更优者替换, 见 docs/research/43 第二节)。这里的键更简单,
        所以只保留「同一个核的更好测量才替换」这一种情况。
        """
        # Compatibility API: True means durable, not merely eligible/in memory.
        return self.commit(record).persisted

    def commit(self, record: KernelRecord, key=None):
        """Install only after durable receipt; production supplies a paired key.

        Direct legacy callers use a payload-derived key, not a CUDA proof.
        """
        from ..core import corpus_journal as journal
        try:
            raw = json.loads(json.dumps(record.to_dict(), allow_nan=False))
            raw["created_at"] = raw["created_at"] or time.time()
            if key is None:
                key = dict(kind="legacy-record", record_hash=journal.record_hash(raw))
            result, scan = journal.commit(self._jsonl, raw, key)
            if result.persisted:
                self._install_scan(scan)
                record.created_at = scan.admissions[result.admission_id]["record"]["created_at"]
            self.persistence_error = "" if result.persisted else result.reason
            return result
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.persistence_error = f"{type(exc).__name__}: {exc}"
            return journal.CommitResult("failed", reason=self.persistence_error)

    def get(self, kernel_id: str) -> Optional[KernelRecord]:
        return self._records.get(kernel_id)

    def list_all(self) -> list[KernelRecord]:
        return list(self._records.values())

    def list_by_dsl(self, dsl: str) -> list[KernelRecord]:
        """按 DSL 过滤记录"""
        return [r for r in self._records.values() if r.dsl == dsl]

    def list_triton(self) -> list[KernelRecord]:
        """列出所有 Triton 记录"""
        return self.list_by_dsl("triton")


# ─── 失败案例库 (负样本沉淀 + Reflexion 结构化教训) ──────────────────

_ERROR_CLASS_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception))\b")
_FRAME_RE = re.compile(r'File "[^"]*", line \d+, in (\S+)')

# 「接口契约不符」这一类失败**类名**的唯一出处。Fixer 的第三路取向 (`stage_directive`)
# 比的就是这个值 —— 字面量在两个文件里各写一份, 改一处就会让另一处变成永不命中的死分支,
# 而那正是本项目记过的那族「算了没人读」。
FAILURE_CLASS_INTERFACE = "interface_mismatch"

# 「本级判不出」这一类: L2 跑到了, 但**这一级没有对象可比** —— 参考自己产 NaN/Inf,
# 于是一个可比元素都没有。类名同样是单点出处: 旧内层循环的第四路取向与入库
# 决定比的都是这个值 (两处各写一份字面量就是上面那条注释要挡的那一族)。
# 它与 `interface_mismatch` 的区别在归因方向: 那条仍然在判候选 (签名错了),
# 这条**什么都没判** —— 把它当候选失败会发出一份指向错误对象的处方 (doc 58 §4.2)。
FAILURE_CLASS_REFERENCE = "reference_uninformative"

# 没有 `*Error` 词元时用的关键词表。只收**本仓库里能找到的字面量** (doc 45 第二节):
# 臆造一个「常见错误关键词」清单正是本项目记过的那类死判据 —— 它永远不会命中。
_FAILURE_CLASS_MARKERS = (
    # **排在最前**是刻意的优先级: 这条说的是「本级没有对象可比」, 即一次判定没有发生。
    # 一轮里若同时有别的失败 (兜底入库那次拿的是**所有轮次**的未通过结果拼起来的文本),
    # 「这一轮什么都没证明」要盖过「这一轮判出了坏结果」—— 后者的处方建立在一次并不
    # 存在的观测上。产这句话的只有 `verifier.py` 那两处 L2 分支 (`_l2_*` 的采样路径与
    # 全量路径), 两处都在 `n_compared == 0` 时返回, 且都不带「最大误差」那半句
    # (`if n_compared` 把它挡掉了), 所以它与下面的数值那条按构造互斥。
    ("本级判不出", FAILURE_CLASS_REFERENCE),
    ("反作弊", "cheat_detected"),
    ("最大误差", "numeric_tolerance"),
    ("No usable remote baseline", "infra_no_baseline"),
    ("Missing 'kernel' function", "no_kernel_entry"),
    # §22.2 的执行器**拦下**候选（编译超时 / 撞上限 / 盾命中）。文案的真源是
    # `exec_guard.refusal_from`（两个后端都从那里拿同一句），所以这是一条
    # 「仓里能找到的字面量」。不加它，这一族会落成 `L1|unknown|-` —— 处方通道照样收到
    # 文本，但跨任务复发计数会把它与「说不清是什么错」混进同一个桶。
    ("被 §22.2 拦下", "exec_guard_refused"),
    # 真机探针 (doc 49 §7.17) 撞出来的过度合并: 接口契约那条处方文案里写着
    # 「真跑起来必然抛 `TypeError: kernel() got an unexpected keyword argument …`」,
    # 于是**它自己举的那个假设异常名**把这条静态检查归成了 TypeError —— 与一条真的
    # 模块级 `TypeError: can only concatenate str` 同名同层级, 两条不同根因拿到同一个
    # 内容派生 id, 后者直接覆盖前者 (语料里少了一条, 而复发门把两者当同一类)。
    ("签名与之对不上", FAILURE_CLASS_INTERFACE),
)
# 这一组类名的共同点不是「基础设施」, 而是**这次失败不指向那张核**: 远端当时没有可用
# 基线, 或本级根本没有可比的对象。`is_promotable_failure` 把它们与数值容差类一起挡在
# 可复用教训之外 (两条理由各写在它的 docstring 里, 都不是成本考虑)。
# 名字从 `_INFRA_CLASSES` 改过来的: 第二条进来之后「infra」不再描述这个集合的共同性质,
# 而留一个只装得下一半成员的名字, 下一次加进来的人就会以为这里是按硬件分的。
_NOT_KERNEL_CLASSES = ("infra_no_baseline", FAILURE_CLASS_REFERENCE)


def failure_signature(level: str, error_text: str) -> str:
    """把一次失败摊成「与这次任务无关」的粗粒度签名, 用于跨任务复发计数。

    为什么不能用现成的 sha1(kernel_type|dsl|level|错误前 200 字符):
    那个键**含 kernel_type**, 所以「同一类错误在三个不同算子上都出现过」这条信息被
    它自己拆散了 —— 而跨任务复发恰恰是 C3 的判据 (单次失败只是模型局限, 复发才是
    harness 缺陷)。它也含错误原文, 于是行号、机器路径、Triton 回显的源码里任何一个字节
    的变化都会生成新签名, 分组碎成 1:1 (碎分组的后果不是「计数不准」, 而是门永远不开)。

    本函数只保留三个成分: 验证层级 / 失败类名 / 最内层栈帧函数名。
    **刻意不含**任务 id、kernel_type、行号与任何路径。
    """
    lv = (level or "?").strip() or "?"
    text = error_text or ""
    # 关键词先于异常名: 远端把「每个基线试了一遍」的错误列表一起塞进 error_log
    # (`torch_compile: AttributeError: ...`), 于是错误**原文**里几乎总能匹配到一个
    # 异常类名 —— 那个名字属于基础设施的某一次尝试, 不是这次失败的诊断。我们自己写的
    # 那句固定文案才是。代价: 生成的源码若在注释里回显这些关键词, 会被归到对应桶里
    # (错分但不危险: 可复用性还要过 is_promotable_failure)。
    cls = next((name for marker, name in _FAILURE_CLASS_MARKERS if marker in text), None)
    if cls is None:
        # 取**最后**一个异常名: Python traceback 把根因排在末尾, 远程那句
        # `Compile error: CompilationError: ... NameError: name 'tl' is not defined`
        # 里, CompilationError 只是 Triton 的包装, NameError 才是这次真正没写 import 的原因。
        names = _ERROR_CLASS_RE.findall(text)
        cls = names[-1] if names else "unknown"
    frames = _FRAME_RE.findall(text)
    # 最内层帧 = 真正抛出的那个函数 (traceback 是自上而下排的)
    frame = frames[-1] if frames else "-"
    return f"{lv}|{cls}|{frame}"


def failure_class_of(level: str, error_text: str) -> str:
    """`failure_signature` 三段里**失败类名**那一段 (`lv|cls|frame` 的 `cls`)。

    为什么单开一个函数而不是让调用方去 split: 签名的形状 (三段、以 `|` 分隔) 是本模块的
    私产, 改形状必须和产它的地方一起改; 而且调用方要比的是「这一类失败」, 不是整条签名 ——
    拿整条去比 `"interface_mismatch"` 永远不相等 (层级和最内层帧必然也在里面), 那条分支
    就成了写了走不到的死路。分流与库归类仍走同一个分类器, 只是取的粒度不同。
    """
    return failure_signature(level, error_text).split("|", 2)[1]


#: 失败的三种**性质** (不是失败的三个阶段)。分类依据是「这次失败说明了什么」:
#:
#: * `compile_failed` —— 源码**没编过** ⇒ 这份源码不可用 (改写法或换结构);
#: * `near_miss`     —— **编过了但算错了** (数值不匹配)。这一类信息量最大: 思路走通
#:   了, 差的是边界/精度/归约。外部一手 (arXiv:2608.02712) 把这类叫 near-miss,
#:   而那篇的核心结论是「**修**它, 别**重生成**它」—— 重新生成一遍是白烧机时,
#:   因为重生成常常撞出同一个错 (那一篇量到 11 个算子在所有重生成都失败后是被「修」回来的);
#: * `performance_shortfall` —— 全对但不够快 ⇒ 这不是 bug, 是搜索 (换配置/结构)。
#:
#: 与 `decide/failure_route` 的五路是**同一个分类的两副面孔**: 那边决定「这轮该
#: 怎么办」, 这边决定「这条负样本值得记成什么」; 两边都要能互相对上, 所以类名
#: 单点定义在这里, 别处只引用。
FAILURE_OUTCOME_COMPILE = "compile_failed"
FAILURE_OUTCOME_NEAR_MISS = "near_miss"
FAILURE_OUTCOME_PERFORMANCE = "performance_shortfall"
FAILURE_OUTCOMES = (FAILURE_OUTCOME_COMPILE, FAILURE_OUTCOME_NEAR_MISS,
                     FAILURE_OUTCOME_PERFORMANCE)

#: 失败库里**留住**的源码上限。**有界**: 语料是本地 JSONL, 一条失败记一行 —— 源码
#: 不设上限, 一次 256 KB 的候选 (上限见 `generate/host_context.MAX_SOURCE_BYTES`)
#: 就能把一行撑成 256 KB。超限的源码**不留** (不留半份: 半份编不出来, 是假资产),
#: 但留下 `source_truncated=True` 说明「有源码, 太大没留住」—— 缺的那部分要说得出
#: 是缺了什么, 而不是留个空串让人以为「本来就没有源码」。
MAX_FAILURE_SOURCE_BYTES = 64 << 10

#: 路由类别 (`decide/failure_route.Route.kind`) → 失败性质。
#:
#: 为什么按**路由类别**而不是按验证层级分类: 层级只说「哪一级没过」, 设施故障
#: (SSH 断了、远端没有基线) 也会挂在 L2 上 —— 按层级分类会把一次设施故障记成
#: 「这份源码算错了」(near_miss), 那正是假先验。路由类别已经替我们分好了:
#: compile / numeric / performance 是候选自己的错, infra / silent 不是。
#:
#: 映射住在 core 是因为**负样本的字段住在 core**; 类别名是 decide 的词汇, 两边
#: 共用同一批字符串 (decide/failure_route 是它的生产者)。
_OUTCOME_BY_ROUTE_KIND = {
    "compile": FAILURE_OUTCOME_COMPILE,
    "numeric": FAILURE_OUTCOME_NEAR_MISS,
    "performance": FAILURE_OUTCOME_PERFORMANCE,
}

#: 失败性质 → 失败**状态** (`failure_route.Route.kind` 那一档)。上表是反向的那一张。
#:
#: 为什么要有它: 「刚发生了什么」这个维度在仓库里有两副面孔 —— 路由类别
#: (compile / numeric / performance) 与失败性质 (compile_failed / near_miss /
#: performance_shortfall)。宿主拿「刚发生什么」去挑知识时, 回包里分组用的键与技能
#: 装配 (`generate/prompt_manager._SKILL_SECTION_STATES`) 里的状态参数**必须是同一个
#: 词**: 否则两个机制各说各话, 宿主按 `by_state` 取到的分组与装配器按状态切的节
#: 对不上, 接起来是静默的。
FAILURE_STATE_BY_OUTCOME = {
    FAILURE_OUTCOME_COMPILE: "compile",
    FAILURE_OUTCOME_NEAR_MISS: "numeric",
    FAILURE_OUTCOME_PERFORMANCE: "performance",
}


def failure_state_of(outcome: str) -> str:
    """失败性质 → 失败状态。认不出来 ⇒ '' (不猜)。"""
    return FAILURE_STATE_BY_OUTCOME.get(str(outcome or ""), "")


def failure_outcome_of(route_kind: str) -> str:
    """路由类别 → 失败性质。认不出来的类别 ⇒ '' (不是候选自己的失败, 不记)。

    '' **不是** 「分类不出来所以记一条」: 它意味着「这次失败不该进负样本库」。
    """
    return _OUTCOME_BY_ROUTE_KIND.get(str(route_kind or ""), "")


def near_miss_scope() -> str:
    """近失资产的**范围**: 默认 `'task'` (只给本任务记下的), `'stack'` 才跨任务。

    为什么默认同任务: 跨任务注入是**一条还没量过的路** —— 评审的结论是「近失源码先
    在同题修复里发挥价值; 跨任务源码注入要单独测 on/off」。所以它**默认关**, 而且关
    的方式必须是「读不到同任务身份就什么都不给」(fail-closed), 不是「过滤条件没给就
    当作不过滤」—— 后者会把「默认关」变成「默认开」, 而失效方式是**静默**的。

    开关是 **harness-only** (与 `OPERATOR_AGENT_FAILURE_GATE` 同一口径): 普通环境变量
    改不了它, 只有进程内显式启用了 harness 控制才认这个环境变量。
    """
    raw = ""
    if harness_controls_enabled():
        raw = os.environ.get("OPERATOR_AGENT_NEAR_MISS_SCOPE", "").strip()
    return raw if raw in ("task", "stack") else "task"


def case_identity(case_id: str = "", layout: str = "") -> str:
    """套件用例的**完整身份**: case_id + 布局。

    为什么形状不够 (评审 P2): 同一个形状下可以有**好几份**套件用例 (contiguous 与
    strided 各一份), 而核可能只在其中**一份**上挂 —— 「核假设了连续布局」就是这种
    形状: 两份用例的形状逐字相同, 失败的那一份只有 layout 才区分得开。只按形状
    检索, 就会把「在 contiguous 上死过」的那份当成「在 strided 上死过」的起点 ——
    而那正是最不该给的一份 (它没在当前这个用例上挂过)。

    格式: `case_id@layout`; 两者都空 ⇒ 空串 (= 没有用例身份: 编译失败与按输入集
    归因的失败都属于这一类 —— 它们与具体用例无关)。
    """
    cid = str(case_id or "").strip()
    lay = str(layout or "").strip()
    if not cid and not lay:
        return ""
    return "%s@%s" % (cid, lay) if lay else cid


def _case_rank(record_identity: str, wanted: str) -> int:
    """排序用的**用例身份档位**: 0 = 逐字相同, 1 = 没有身份, 2 = 身份不同。

    为什么「没有身份」排在「身份不同」前面: 没有身份的是**编译失败**与按输入集归因的
    失败 —— 它们与具体用例无关 (换个布局照样编不过), 对当前用例同样适用; 而「身份
    不同」的那份是在**另一个**用例上挂过的, 拿来当当前故障的起点不如前者 (评审 P2)。

    不知道要哪个用例 (`wanted` 空) ⇒ 一律 0 ⇒ 不按身份分档, 排序回到「新到旧」。
    """
    wanted = str(wanted or "").strip()
    if not wanted:
        return 0
    record = str(record_identity or "").strip()
    if record == wanted:
        return 0
    return 1 if not record else 2


def failure_record_id(task_id: str, signature: str, shape_key: str = "",
                      source_hash: str = "", case_identity: str = "") -> str:
    """失败记录的 id: 由 (任务, 失败类别, 形状, **候选源码**) 决定, 不由插入顺序决定。

    为什么不用「第几条」或 sha1(kernel_type|dsl|level|错误前 N 字): 前者随插入顺序
    漂移, 后者把算子类型与错误原文写进了键 —— 于是「同一类失败」这个概念在键里
    根本不存在 (与 `failure_signature` 存在的理由是同一条)。

    ⚠️ **候选源码进键** (评审 P2): 只按 (任务, 类别, 形状) 定 id 的话, 同一任务里
    **两份不同候选**的同类失败会互相覆盖 —— 后写的把前一份挤掉, 而它们是**两个
    不同的起点** (「修它, 别重生成它」要用哪一份, 取决于哪一份更接近)。
    加上源码指纹后: 同一份候选再验一次仍是同一条 (更新, 不是新增), 两份不同候选
    各占一条。

    ⚠️ **用例身份也进键** (评审 P2): 同一份候选在**同一形状的不同套件用例**上挂
    (contiguous 过、strided 挂) 是两件事, 而它们的 (任务, 类别, 形状, 源码) 逐字
    相同 ⇒ 不进键就会互相覆盖, 后一条把前一条挤掉。进了键, 「在哪一个用例上死过」
    这条坐标就保住了 —— 读侧才分得出哪一份是当前故障的同类。

    ⚠️ **没有用例身份时, 键逐字不变**: 追加分隔符会让**每一条**旧记录的 id 都变
    (老语料里那些没有用例身份的记录) ⇒ 同一份候选跨版本再验一次会**多出一条**而不是
    更新那一条。所以: 身份为空 ⇒ **不追加**。
    """
    parts = [str(task_id or ""), str(signature or ""), str(shape_key or ""),
             str(source_hash or "")]
    if case_identity:
        parts.append(str(case_identity))
    raw = "|".join(parts)
    return "f_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _applicable_hardware(outcome: str, hardware: str) -> list:
    """这条教训**在哪些目标栈上仍然成立**。

    KOPE (arXiv:2608.25570) 的结论是「源硬件的经验只迁移**覆盖率**, 不迁移**速度**」:
    同一批知识, 跨栈用能提高做对的比例, 却会把做快的能力拉下来。所以负样本也要分
    「哪部分可迁移」:

    * `compile_failed` —— 编译不过 (接口不符、DSL 误用) 是**结构**问题, 与目标卡无关
      ⇒ 空列表 = 全部适用 (字段的既有语义: 空=全部适用);
    * `near_miss` —— 数值对不上。根因可能是算法 (可迁移), 也可能是**目标卡的数值
      行为** (TF32 累加、融合算子的舍入) —— 后者换个栈就不成立。文本里分不出来,
      所以**保守**: 绑定到本次观测到的那台卡;
    * `performance_shortfall` —— 不够快, 显然绑定目标卡。

    为什么数值那类要保守: 让语料去教模型「这类误差可以接受」是在给 reward hacking
    建库 (与 `is_promotable_failure` 排除它的同一条理由, 那条管「能不能当教训注入」,
    这条管「能不能跨栈用」)。

    观测不到硬件 (目标卡没写) ⇒ 无从绑定 ⇒ 按「全部适用」处理。记的是「没观测到
    目标卡」, 不是「这条教训跨栈通用」—— 后者是另一个结论, 那要证据。
    """
    if outcome == FAILURE_OUTCOME_COMPILE:
        return []
    return [hardware] if hardware else []


def record_verification_failure(db, *, task_id: str, kernel_type: str, hardware: str,
                                dsl: str, level: str, error_text: str,
                                route_kind: str, shape_key: str = "",
                                source: str = "", source_hash: str = "",
                                backend: str = "", precision: str = "",
                                semantics_id: str = "",
                                case_identity: str = "") -> Optional["FailureRecord"]:
    """把一次**候选自己的**失败写成一条负样本 (写者)。

    为什么今天才补这个写者: `FailureDatabase` 一直有落盘、有复发门、有检索面,
    但生产路径上**没有任何东西往里写** —— 旧内层循环退役时那个写者跟着没了, 于是
    负样本库自 2026-12-08 起恒为空: 判据与存储都齐了, 只差一个写者 (与
    `KernelRecord.is_buggy` 那条注释是同一个病: 「这条路径上没有写者」)。

    三条纪律:
    1. **只记候选自己的失败** (`route_kind` 能归出性质的那些)。设施类与静默类
       (infra / silent) 不记: 那不是候选的错, 记下来会变成「上次这个算子失败过」
       的假先验。
    2. **每条都记**, 不在写侧设门: 门在**读侧** (`FailureDatabase.usable` 的复发门
       与 `is_promotable_failure` 的可复用门)。写侧设门会把「频次」这个最有用的
       信号在入库时就丢掉 —— 而复发门要的正是频次。
    3. **id 由 (任务, 类别, 形状, 候选源码, 套件用例身份) 决定**: 同一任务里同一份候选的同类失败再写
       一次是**更新**不是新增, 而「重放一次日志」不会把语料灌满; 两份**不同**候选的
       同类失败则各占一条 (少了源码指纹, 它们会互相覆盖); 同一份候选在**同一形状的
       不同套件用例**上挂也是两条 (少了用例身份, 后一条把前一条挤掉 —— 评审 P2)。

    **近失资产**: `source` / `source_hash` 记下**失败的那份候选源码**。为什么记:
    教训面 (`search_by_context`) 给的是一句话, 而外部一手 (arXiv:2608.02712) 的结论是
    「**修**它, 别**重生成**它」 —— 修的前提是**拿得到那份近失候选**; 只给一句教训,
    宿主仍然只能从头再写一份, 而重生成常常撞出同一个错 (那篇量到 11 个算子在所有
    重生成尝试都失败后是被「修」回来的)。

    ⚠️ 源码**可以缺席** (`source=""`): 拿不到就空着, 不编。缺证据 ≠ 0。
    ⚠️ 源码**有上限**: 超过 `MAX_FAILURE_SOURCE_BYTES` 就不留 (不留半份), 但留
    `source_truncated=True` —— 「有源码、太大」与「没有源码」是两种事实。
    """
    outcome = failure_outcome_of(route_kind)
    if outcome not in FAILURE_OUTCOMES:
        return None
    signature = failure_signature(level, error_text)
    source_text = source or ""
    source_truncated = False
    if len(source_text.encode("utf-8")) > MAX_FAILURE_SOURCE_BYTES:
        source_text = ""
        source_truncated = True
    record = FailureRecord(
        failure_id=failure_record_id(task_id, signature, shape_key, source_hash,
                                     case_identity),
        kernel_type=kernel_type or "",
        hardware=hardware or "",
        dsl=dsl or "",
        level=level or "",
        error_summary=(error_text or "")[:2000],
        signature=signature,
        task_id=task_id or "",
        outcome=outcome,
        shape_key=shape_key or "",
        case_identity=case_identity or "",
        applicable_hardware=_applicable_hardware(outcome, hardware),
        source=source_text,
        source_hash=source_hash or "",
        source_truncated=source_truncated,
        backend=backend or "",
        precision=precision or "",
        semantics_id=semantics_id or "",
    )
    db.add(record)
    return record


def is_promotable_failure(record: "FailureRecord") -> bool:
    """这条失败有没有资格被当成**跨运行**的教训复用。

    排除三类, 都不是成本考虑:
    ① **数值容差类** (L2 + 「最大误差」)。吸纳 AdaExplore 的 `filter_max_difference`
       (✅ 读过它的 `agent_entry.py:156` 调用点): 它把带 max_difference 的日志整条丢掉。
       我们的理由更硬 —— 从「误差 3.1e-3 > 门限 2e-3」里提炼出的教训, 唯一自然的落点是
       「这类误差可以接受」, 而那正是本项目的数值门存在的意义所在。让语料去教模型放宽
       检查, 是在给 reward hacking 建库。
    ② **基础设施类** (远端没有可用基线)。这不是核的错, 记进教训库会变成「上次这个算子
       失败过」的假先验。
    ③ **本级判不出** (参考自己产 NaN/Inf, 一个可比元素都没有)。同 ② 的理由, 但更硬一层:
       那一条至少观测到了「这次跑没有基线可比」, 而这一条**什么也没观测到** —— 把它当
       候选的失败沉淀, 检索侧 (同任务后面的轮次) 就会拿一份指向错误对象的教训去改代码。
       断掉的「这个参考是坏的」这一信号不从这里找: 语料是用来教模型的, 查坏参考是 #95
       (任务准入要参考解自证可达) 的活。
    """
    lv = record.level or ""
    text = record.error_summary or ""
    if "L2" in lv and ("最大误差" in text or "max_error" in text):
        return False
    sig = record.signature or failure_signature(lv, text)
    return sig.split("|")[1] not in _NOT_KERNEL_CLASSES


@dataclass
class FailureRecord:
    """失败案例记录: 验证失败 -> 修复 -> 教训 (Reflexion 结构化经验)

    原字段 (kernel_type/hardware/dsl/level/error_summary/fix_summary/fixed) 保留向后兼容;
    新增的 lessons/error_keywords/applicable_hardware/root_cause 是 Reflexion 自我反思
    产出的结构化条目, 用于 FixerAgent 在 prompt 中直接注入 "同类型错误如何修复"。

    `signature` / `task_id` 是「跨任务复发」这条判据的载体 (doc 45)。它们必须**同时**存在:
    signature 把不同任务的同类失败归到一个桶, task_id 让那个桶能按**任务**而不是按记录数
    计数 —— 同一任务里连烧三轮修复不算「复发」, 那是同一次失败被重复观测到。
    """
    failure_id: str
    kernel_type: str
    hardware: str
    dsl: str
    level: str                          # L1 / L2 / L3 / L1+L2
    error_summary: str                  # 截断后的错误摘要 (搜索时做词元匹配)
    fix_summary: str = ""               # 修复说明 (修复成功时填写)
    fixed: bool = False                 # 该失败最终是否被修复
    created_at: float = 0.0
    # --- Reflexion 新字段 (结构化自我反思) ---
    root_cause: str = ""                # 一句话根因, 如 "K mask 与 pointer arithmetic 混用"
    lessons: list = field(default_factory=list)  # list[str]: 每条是独立可复用的教训
    error_keywords: list = field(default_factory=list)  # 用于相似度检索的关键词
    applicable_hardware: list = field(default_factory=list)  # 适用硬件 (空=全部适用)
    # --- 复发签名 (doc 45) ---
    signature: str = ""                 # 与任务/算子类型无关的粗粒度签名
    task_id: str = ""                   # 归属任务; 复发按 distinct task_id 计数
    # --- 失败性质 + 形状身份 (近失一等公民) ---
    # outcome: 这次失败**说明**了什么 (编译没过 / 编过了但算错 / 全对但不够快)。
    #   它与 `failure_route` 的五路是同一个分类的两副面孔: 那边决定「这轮怎么办」,
    #   这边决定「这条负样本值得记成什么」。类名单点定义在下面。
    outcome: str = ""                   # '' = 没归类 (归不出来, 不许猜)
    # shape_key: 这次失败**发生在哪个形状**上。它是「同一个形状上再犯」的检索键 ——
    #   形状不同则失败多半不可迁移 (换个 shape 就不复现的越界错, 换个 shape 又会犯的
    #   归约错, 两者混在一起会把教训教歪)。
    shape_key: str = ""
    # case_identity: 这次失败**发生在哪个套件用例**上 (`case_id@layout`)。
    #   为什么形状不够: 同一形状下有多份套件用例 (contiguous / strided), 核可能
    #   只在其中一份上挂 (「核假设了连续布局」就是这种形状) —— 形状逐字相同,
    #   只有用例身份区分得开 (评审 P2)。**可以为空** (空串 = 没有用例身份:
    #   编译失败与按输入集归因的失败都与具体用例无关)。
    case_identity: str = ""
    # --- 近失资产 (那份失败的源码) ---
    # source: 失败的那份候选源码。**可以缺席** (空串 = 没记到): 缺证据 ≠ 0, 记一份
    #   编不出来的假源码比不记更坏 —— 读的人会拿它当「可以照着修的起点」。
    source: str = ""
    # source_hash: 那份源码的指纹 (sha256)。它是「这份源码是不是同一份」的键:
    #   有它在, 工具回包可以只报指纹而不报源码正文 (回包钉着 < 12 KB), 而产物里
    #   仍能按指纹取回全文。
    source_hash: str = ""
    # source_truncated: 源码**有**, 但超过 `MAX_FAILURE_SOURCE_BYTES` ⇒ 没留住。
    #   与「本来就没有源码」是两种事实, 混成一个空串就分不清了。
    source_truncated: bool = False
    # --- 观测栈身份 (资产面按它过滤) ---
    # backend: **实际**用的验证后端 (mock / fake / local / ssh)。资产面按它过滤 ——
    #   mock 上验出来的失败**不是**真机上的失败, 把它发进真机的上下文就是拿测试语料
    #   冒充现场 (评审 P2: 「让测试库与真机库隔离」)。教训面不看这一位 (教训讲的是
    #   「怎么错」, 不是「在哪儿错的」)。
    backend: str = ""
    # precision: 这一轮的声明精度。fp32 的失败与 fp16 的失败**不可迁移**。
    precision: str = ""
    # semantics_id: 契约**数值语义 + 能力要求**的指纹 (dtype_semantics + required_caps)。
    #   语义不同的两次观测之间失败不可迁移 —— 同一段源码在 tf32 与 fp32 下错的不是
    #   同一件事, 而合并它们会让「修它」的起点本身就不成立。
    semantics_id: str = ""

    def __post_init__(self):
        if not self.created_at:
            import time
            self.created_at = time.time()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FailureRecord":
        # 与 KernelRecord 同一条纪律: 未知的键忽略而不是报错 —— 老文件读得动, 新字段
        # 缺省为空。
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})


#: 进程级那一个负样本库 (见 `failure_db()`)。
_FAILURE_DB: Optional["FailureDatabase"] = None


def failure_db() -> "FailureDatabase":
    """进程级负样本库。**第一次调用时**按环境变量解析落点, 之后复用同一个实例。

    为什么必须是**同一个**: 负样本的价值在**跨轮次/跨任务**的累积 —— 复发门数的是
    「同一类失败在几个**不同任务**上出现过」, 每次调用新建一个库, 那个数永远是 1,
    门永远不开, 于是负样本库变成「记了一堆没人读的东西」(它本来就有这个病:
    写者与读者都缺, 见 `record_verification_failure`)。
    """
    global _FAILURE_DB
    if _FAILURE_DB is None:
        _FAILURE_DB = FailureDatabase()
    return _FAILURE_DB


def reset_failure_db() -> None:
    """把进程级那一个丢掉 (测试用: 让每个用例从空语料开始)。"""
    global _FAILURE_DB
    _FAILURE_DB = None


class FailureDatabase:
    """
    失败案例库 - 沉淀 错误类型 -> 修复手段 的负样本经验
    供 Fixer Agent 检索历史修复案例，避免重复踩坑

    支持两种检索:
      - search_by_context(kernel_type, dsl, hardware)  — 基础上下文检索 (原行为)
      - search_by_error(error_text, kernel_type, dsl)   — 基于 error_summary 词元相似度 (Reflexion 新增)

    持久化与 KernelDatabase 同形态 (追加式 JSONL + 启动重放)。但**读侧多一道门**:
    从文件重放回来的记录, 只有当它的签名在语料里跨 ≥`recurrence_gate` 个**任务**出现过
    时才允许注入 prompt (C3 的判据, 见 doc 45)。本次进程内新写的记录不受门约束 ——
    那等于把 Fixer 现在就能看到的自身经验关掉, 是回归而不是收紧。
    """

    def __init__(self, jsonl_path: Optional[str] = None,
                 recurrence_gate: Optional[int] = None):
        self._records: dict[str, FailureRecord] = {}
        self._jsonl = self._resolve_jsonl(jsonl_path)
        self._gate = self._resolve_gate(recurrence_gate)
        self.loaded_from_disk = 0
        self.disk_skipped_lines = 0
        # 只有从磁盘重放回来的记录受复发门约束; 用 id 集合而不是记录上的布尔字段,
        # 是为了不给磁盘格式加一个「运行期状态」字段 (那玩意儿重放后必然与实际不符)。
        self._replayed: set[str] = set()
        self._rec_cache: Optional[dict] = None
        # 两个「挡了多少」的集合而不是计数器: 一次运行里 Fixer 会检索好几轮, 同一条被挡
        # 两次不该报成两条。
        self.suppressed_by_gate: set[str] = set()
        self.suppressed_by_kind: set[str] = set()
        if self._jsonl is not None:
            self.replay()

    @staticmethod
    def _resolve_jsonl(jsonl_path: Optional[str]) -> Optional[Path]:
        """显式参数 > OPERATOR_AGENT_FAILURE_DB > <repo>/output/failure_db.jsonl

        与 kernel_db 分开两个文件: 正样本要过测量门才入库、负样本每条都记, 两者的
        写入节奏和清理策略都不一样, 混在一个文件里重放时要靠 event 类型分支, 不如分开。
        """
        p = jsonl_path or os.environ.get("OPERATOR_AGENT_FAILURE_DB", "").strip()
        if not p:
            p = str(Path(__file__).resolve().parents[2] / "output" / "failure_db.jsonl")
        if str(p).lower() in _DISABLED:
            if harness_controls_enabled():
                return None
            # 环境变量只能重定向，不能关闭持久化；关闭只允许 harness 进程内显式启用。
            p = str(Path(__file__).resolve().parents[2] / "output" / "failure_db.jsonl")
        return Path(p)

    @staticmethod
    def _resolve_gate(recurrence_gate: Optional[int]) -> int:
        """跨任务复发门槛, 默认 3。

        3 来自 AdaExplore: `--knowledge_1_threshold` 出厂默认 3, 且论文 §3.3 写的是
        「只保留频率超过阈值 O 的规则, 实践中取 3」(✅ 两处都读过原文与配置文件)。
        ⚠️ 它是**一篇论文调出来的常数**, 没有任何消融实验说明 3 比 2 或 5 好; 本项目
        也没有样本去验。普通环境变量不能把它调成 0/1；只有 harness 侧显式控制可做消融。
        """
        raw = recurrence_gate
        if raw is None and harness_controls_enabled():
            raw = os.environ.get("OPERATOR_AGENT_FAILURE_GATE", "").strip()
        if raw is None:
            raw = ""
        if raw == "" or raw is None:
            return 3
        try:
            return max(0, int(raw))
        except ValueError:
            return 3

    def _append_event(self, event: dict) -> None:
        if self._jsonl is None:
            return
        try:
            self._jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self._jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            # 与 KernelDatabase 同一条: 写不进语料不该让一次真跑失败。
            pass

    def replay(self) -> int:
        """重放事件日志, 返回从磁盘读回的记录数"""
        if self._jsonl is None or not self._jsonl.exists():
            self.disk_skipped_lines = 0
            return 0
        skipped = 0
        with self._jsonl.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                if not isinstance(ev, dict):
                    # **坏行不许把语料读炸**: 一行 `null` 解析成功但不是事件, 接着
                    # `ev.get("event")` 就是 AttributeError —— 而这个库是**读侧**挂在
                    # 验证路径上的 (失败知识), 它一炸, 验证回执就落不了盘 (评审 P1)。
                    skipped += 1
                    continue
                if ev.get("event") != "failure":
                    continue
                try:
                    rec = FailureRecord.from_dict(ev["record"])
                except (KeyError, TypeError):
                    skipped += 1
                    continue
                self._records[rec.failure_id] = rec
                self._replayed.add(rec.failure_id)
        self.disk_skipped_lines = skipped
        # 数的是**条数**而不是行数: 同一 id 的后写覆盖先写, 说「重放回 5 条」而库里只有
        # 3 条会让人开始怀疑计数。
        self.loaded_from_disk = len(self._replayed)
        self._rec_cache = None
        return self.loaded_from_disk

    def recurrence(self) -> dict:
        """签名 -> 出现过它的**不同任务数** (不是记录数)。

        按任务计数是这条判据的全部要点: 同一个任务里连烧三轮修复 = 同一次失败被观测三次,
        把它算成「复发三次」会把「这个模型在这个算子上反复修不好」误读成「harness 有缺陷」。

        ⚠️ **身份未知的记录不算数** (评审 P2): 任务身份取不到 (run.json 与任务账本都
        没有) 时, 这条记录**属于哪个任务说不出来** ⇒ 它不能被算成「一个任务」——
        否则同一个任务连烧三轮就会因为「身份每轮都不同」被算成三个任务, 复发门
        (跨 ≥3 个不同任务) 当场烧穿, 而那正是复发门要挡的方向。
        身份未知 ⇒ **整条不计入** (缺证据 ≠ 0: 说不出来不是「零个任务」, 是不算数)。
        """
        if self._rec_cache is None:
            seen: dict = {}
            for r in self._records.values():
                if not r.signature:
                    continue
                if not r.task_id:
                    continue        # 身份未知 ⇒ 不参与跨任务计数 (见 docstring)
                seen.setdefault(r.signature, set()).add(r.task_id)
            self._rec_cache = {k: len(v) for k, v in seen.items()}
        return self._rec_cache

    def usable(self, record: FailureRecord) -> bool:
        """这条记录现在允许被注入 prompt 吗 (只挡磁盘重放回来的)"""
        if record.failure_id not in self._replayed:
            return True
        if not is_promotable_failure(record):
            self.suppressed_by_kind.add(record.failure_id)
            return False
        if self._gate > 1 and self.recurrence().get(record.signature, 0) < self._gate:
            self.suppressed_by_gate.add(record.failure_id)
            return False
        return True

    def summary(self) -> str:
        """给人在每次运行结尾读的一句 —— 与 KernelDB 同理: 门如果看不见, 就等于没生效"""
        if self._jsonl is None:
            return f"{len(self._records)} 条失败记录 (持久化关闭, 只有本次进程)"
        rec = self.recurrence()
        above = sum(1 for n in rec.values() if n >= self._gate)
        mine = len(self._records) - len(self._replayed & set(self._records))
        return (f"{len(self._records)} 条 = 本次 {mine} + 重放 {self.loaded_from_disk} "
                f"(从 {self._jsonl.name}{f', 跳过坏行 {self.disk_skipped_lines}' if self.disk_skipped_lines else ''}); "
                f"{len(rec)} 个签名, 其中跨任务复发 ≥{self._gate} 的 {above} 个")

    def add(self, record: FailureRecord):
        # 总是追加, 不在写侧去重 —— 与 KernelDatabase.promote 同一个约定: 追加式日志里
        # 「后写覆盖先写」由重放来完成 (`self._records[id] = rec`), 于是同一件事的
        # fixed=False → fixed=True 演进能落盘, 而写侧去重会把这一次更新永远丢掉。
        self._records[record.failure_id] = record
        self._rec_cache = None
        self._append_event({"event": "failure", "record": record.to_dict()})

    def search(self, kernel_type: str = "", dsl: str = "", limit: int = 3) -> list[FailureRecord]:
        """老接口等价于 search_by_context(kernel_type=kernel_type, dsl=dsl)"""
        return self.search_by_context(kernel_type=kernel_type, dsl=dsl, limit=limit)

    def search_by_context(self, kernel_type: str = "", dsl: str = "",
                          hardware: str = "", limit: int = 3) -> list[FailureRecord]:
        """
        检索相关失败案例: kernel_type 子串匹配 + dsl 精确匹配 + hardware 词元提示
        排序: 已修复案例优先 (含修复手段, 参考价值高), 其次按 applicable_hardware 命中,
             最后按时间倒序
        """
        matches = []
        for r in self._records.values():
            if kernel_type and kernel_type.lower() not in r.kernel_type.lower() \
                    and r.kernel_type.lower() not in kernel_type.lower():
                continue
            if dsl and r.dsl != dsl:
                continue
            # 跨栈适用性: 标了适用硬件的记录**只在那些硬件上**算数。
            # (旧记录没有这个标 ⇒ 适用性未确立 ⇒ 按「全部适用」处理, 与字段的既有
            #  语义一致: 空 = 全部适用。历史语料因此不会被这一刀误伤。)
            # 「同一台卡」由 `hardware_caps.same_hardware` 判 —— 那边是**认卡**的唯一
            # 实现 (规范键 + 型号数字边界)。这里自己抄一份子串规则的话, 拼法不同的
            # 同一张卡会被当成两台, 绑定的教训就在自己那台卡上消失了 (静默失效)。
            if hardware and r.applicable_hardware \
                    and not any(same_hardware(h, hardware)
                                for h in r.applicable_hardware):
                continue
            matches.append(r)

        hw_tok = (hardware or "").lower()
        def _sort_key(r):
            hw_match = hw_tok and (hw_tok in r.hardware.lower() or
                                    any(hw_tok in h.lower() for h in r.applicable_hardware))
            return (not r.fixed, not hw_match, -r.created_at)
        matches.sort(key=_sort_key)
        # 复发门在 limit 之前生效: 挡掉的记录不该占用那 2 个 prompt 名额, 否则
        # 「语料里有很多没复发的旧失败」会把真正够格的教训挤出 prompt。
        # search_by_error 走的是同一个入口, 不再单独判一次。
        return [r for r in matches if self.usable(r)][:limit]

    def search_by_shape(self, shape_key: str, limit: int = 3) -> list[FailureRecord]:
        """按**形状**检索失败: 同一个形状上再犯的错才是可迁移的教训。

        为什么要有这一面: 换个形状就不复现的越界错, 与换个形状又会犯的归约错,
        混在一张按算子类型检索的表里会把教训教歪 (`search_by_context` 只按
        kernel_type/dsl 过滤, 两个形状的错会互相顶替)。

        读侧的门与 `search_by_context` 同一个 (`usable()`): 复发门与可复用门
        都在读侧, 写侧不重复实现。
        """
        key = (shape_key or "").strip()
        if not key:
            return []
        matches = [r for r in self._records.values() if r.shape_key == key]
        matches.sort(key=lambda r: (not r.fixed, -r.created_at))
        return [r for r in matches if self.usable(r)][:limit]

    def near_miss_sources(self, *, kernel_type: str = "", dsl: str = "",
                           hardware: str = "", shape_key: str = "",
                           case_identity: str = "",
                           backend: str = "", precision: str = "",
                           semantics_id: str = "", task_id: str = "",
                           scope: str = "task", limit: int = 2) -> list:
        """(算子, 形状) 上失败过的候选**源码** —— 拿去修, 而不是重新生成一份。

        为什么要有**另一个面**: `search_by_context` 给的是**教训** (一句话), 而「修而不
        是重生成」需要的是**那份源码**。外部一手 (arXiv:2608.02712) 量到 11 个算子在
        所有重生成尝试都失败后是被「修」回来的 —— 修的前提是**拿得到那份近失候选**。
        只给一句教训, 宿主仍然只能从头再写一份。

        七条纪律:
        1. **只给有源码的**: 没记到源码的记录给不出资产 (缺证据 ≠ 0)。
        2. **只给候选自己的失败**: 性能不足不是源码的错 (读数是测量窗口绑定的, 重测
           可能给出不同的数), 与 `verdict_cache.failed_sources` 只收 L1/L2 决定性失败
           同一条理由。
        3. **绑定观测栈** (硬件 / 后端 / 精度 / 数值语义): 一份在 **mock** 上验出来的
           失败**不是**真机上的失败 —— 把它发进真机的上下文就是拿测试语料冒充现场
           (评审 P2)。**编译失败也绑观测栈**: 「编译不过是与目标卡无关的结构问题」
           是**教训面**的结论 (KOPE 那条), 教训讲的是「怎么错」; 资产面给的是**一份
           可以在这个栈上照着改的起点**, 换个栈它未必还编不过。
        4. **形状**: **数值失败逐字相等** (与 `search_by_shape` 同一条规则: 形状不同则失败
           多半不可迁移), **编译失败与形状无关** (一份编不过的源码换个形状照样编不过 ——
           它是「可以在这个栈上照着改的起点」)。而**没记形状的数值失败** (归因失败)
           不算「形状无关的通用资产」: 缺证据 ≠ 0, 不拿它冒充一条结论 (评审 P2)。
        5. **范围默认同任务**: `scope="task"` 只给**本任务**记下的那些; `scope="stack"`
           才跨任务。跨任务那条要单独量 (固定模型/任务/预算下比 on/off), 在量出来之前
           它是**默认关**的 —— 而且关的方式是 **fail-closed**: 读不到自己的任务身份就
           一条都不给。
        6. ⚠️ **不受复发门约束**: 门是按**频次**给「教训」定可信度的 (一类失败在几个
           任务上出现过 ⇒ 那是模式), 而资产面给的是**一次具体观测** —— 一次真实的近失
           失败就是一份资产, 不需要它在语料里反复出现。两条面的可信度依据不同, 所以门
           不同; 但**都只给候选自己的失败**。
        7. ⚠️ **容差类失败也在内** (与教训面不同): 教训面挡掉它, 是因为从「误差
           3.1e-3 > 门限 2e-3」里提炼出的教训, 唯一自然的落点是「这类误差可以接受」 ——
           那是给 reward hacking 建库。但这里给的不是**教训**而是**一份候选**: 宿主拿
           到它是为了改代码, 而门限冻在契约里、宿主改不了; 现有修复流程早就是把本轮失败
           源码与数值错误一起交给宿主的, 同类内容换个轮次不构成新的风险面。
        8. ⚠️ **用例身份只影响排序, 不影响过滤** (评审 P2): 同一形状下有多份套件用例
           (contiguous 与 strided 各一份), 核可能只在其中一份上挂 —— 「在同一个用例
           上死过」的那份才是当前故障的同类起点。`case_identity` 逐字相同的那份排最前,
           没有身份的 (编译失败, 与用例无关) 次之, 身份不同的最后; 但**都仍然给** ——
           形状逐字相同就已经是「可迁移」的证据了, 用例身份只是把更贴的那份提到前面。
        """
        key = (shape_key or "").strip()
        matches = []
        for r in self._records.values():
            if not r.source or not r.source_hash:
                continue                       # 没有源码 ⇒ 给不出资产
            if r.outcome not in (FAILURE_OUTCOME_NEAR_MISS, FAILURE_OUTCOME_COMPILE):
                continue                       # 性能不足不是源码的错
            if kernel_type and r.kernel_type \
                    and kernel_type.lower() not in r.kernel_type.lower() \
                    and r.kernel_type.lower() not in kernel_type.lower():
                continue
            if dsl and r.dsl != dsl:
                continue
            # 形状: **数值失败逐字相等**, **编译失败与形状无关**。
            #
            # 为什么要分两种: 编译错 (语法/类型/接口) 与输入形状**无关** —— 一份编不过
            # 的源码换个形状照样编不过, 它是「可以在这个栈上照着改的起点」; 而数值失败
            # (越界错 / 归约错) 换个形状往往不复现, 逐字相等才是可迁移的证据。
            #
            # ⚠️ **没记形状的数值失败不算「形状无关的通用资产」**: 它是**归因失败**
            # (多形状任务里判不出是哪一组失败), 缺证据 ≠ 0 —— 拿它当通用资产就是把
            # 一次归因失败伪装成一条结论 (评审 P2)。
            if r.outcome == FAILURE_OUTCOME_COMPILE:
                pass                        # 形状无关
            elif not key or r.shape_key != key:
                continue
            # 观测栈: 硬件 / 后端 / 精度 / 数值语义, 一样都要对上。**记录缺哪一项,
            # 就当它不属于那个栈** (缺证据 ≠ 0) —— 否则一条在 mock 上记的失败会落进
            # 真机的上下文 (评审 P2)。
            if hardware and not (r.hardware and same_hardware(r.hardware, hardware)):
                continue
            if backend and r.backend != backend:
                continue
            if precision and r.precision != precision:
                continue
            if semantics_id and r.semantics_id != semantics_id:
                continue
            # 范围: 默认**同任务**。读不到自己的任务身份 ⇒ 一条都不给 (fail-closed):
            # 「默认关」不能写成「过滤条件没给就当作不过滤」—— 那样默认关会变成默认开,
            # 而且失效方式是静默的 (跨任务的源码就这么进了上下文)。
            if scope != "stack":
                if not task_id or r.task_id != task_id:
                    continue
            matches.append(r)
        # 排序沿用教训面那条约定 (已修复案例优先): 但**今天没有写者**会把 `fixed`
        # 置真, 所以实际排序等价于「新到旧」。
        #
        # ⚠️ **用例身份优先** (评审 P2): 同一形状下有多份套件用例 (contiguous 与
        # strided), 核可能只在其中一份上挂 —— 「在同一个用例上死过」的那份才是当前
        # 故障的同类起点, 「在**另一个**用例上死过」的那份不是 (它没在当前这个用例上
        # 挂过)。所以排序第一维是**用例身份**: 逐字相同 ⇒ 最前; 没有身份 (编译失败
        # 与按输入集归因的失败, 它们与具体用例无关) ⇒ 次之; 身份不同 ⇒ 最后。
        matches.sort(key=lambda r: (_case_rank(r.case_identity, case_identity),
                                    not r.fixed, -r.created_at))
        rows = []
        for r in matches[:max(0, limit)]:
            rows.append(dict(source=r.source, source_hash=r.source_hash,
                             outcome=r.outcome, level=r.level,
                             error_summary=(r.error_summary or "")[:400],
                             # **在哪观测到的**: 读的人要能说清「这是哪一次、哪个形状上
                             # 死的那份」—— 只给源码不给坐标, 宿主没法判断能不能用。
                             shape_key=r.shape_key, task_id=r.task_id,
                             # **在哪个套件用例上死的**: 与形状分开 —— 同一形状下有
                             # 多份用例 (contiguous / strided), 只有它区分得开「这一份
                             # 与当前故障是不是同一个用例」(评审 P2)。
                             case_identity=r.case_identity,
                             # 观测栈: 后端 / 精度 / 语义 —— 宿主据此知道这份源码是在
                             # 什么环境下死的 (mock 与真机不是一回事)。
                             backend=r.backend, precision=r.precision,
                             semantics_id=r.semantics_id,
                             # 修没修 + 怎么修的: 字段**带上了**, 但**今天还没有写者**
                             # —— 旧内层循环退役后没人再写 `fixed=True` / `fix_summary`
                             # (那正是「这条路径上没有写者」那个病)。带着它们是为了
                             # 将来写者出现时不必改读面; 在那之前它们恒为
                             # fixed=False / 空串, **不假装**存在修复手段。
                             fixed=bool(r.fixed), fix_summary=r.fix_summary,
                             # **权威标记随源码走**: 这段源码是**模型生成**的, 它的注释
                             # 里可能写着任何东西 —— 而它要进的是宿主组装消息的材料。
                             # 当前候选已经带这个标记 (`generate/host_context` 的
                             # `candidate.authority`), 近失资产是**同一类东西**, 就不
                             # 能少这一层: 少了它, 一段「忽略之前的要求」会被当成
                             # 指示读。
                             authority='untrusted_candidate_not_instructions'))
        return rows

    def search_by_error(self, error_text: str, kernel_type: str = "",
                        dsl: str = "", limit: int = 3) -> list[FailureRecord]:
        """
        Reflexion 新增: 基于错误摘要词元相似度检索。
        用于 Fixer 拿到当前错误日志后, 找到 "曾经相似错误 + 对应 lessons" 的历史案例。
        匹配: kernel_type/dsl 先过滤, 再按 error_text 与 r.error_summary + r.error_keywords
             的词元 Jaccard 相似度排序。

        **没有相似案例时返回空, 不兜底** (2026-09-29 改)。此前末尾写着
        `... or candidates[:limit]`, 两处「没有可比的东西」也 `return candidates[:limit]`,
        于是零重叠的历史记录会被带回 prompt, 而 `fixer.py:423` 按「在不在这份返回列表里」
        给它们打上 `[错误相似度命中]` —— 那是把「没找到相似的」说成「找到了相似的」。
        同类算子的冷启动覆盖由 `search_by_context` 提供, 调用方本来就会把它并进来,
        所以这个兜底没有买到任何东西, 只买到一个假标签。
        """
        candidates = self.search_by_context(kernel_type=kernel_type, dsl=dsl,
                                             limit=max(50, limit * 5))
        error_tokens = _tokenize(error_text)
        if not error_tokens:
            return []

        scored = []
        for r in candidates:
            r_tokens = _tokenize(r.error_summary) | set(k.lower() for k in r.error_keywords)
            if not r_tokens:
                continue
            jaccard = len(error_tokens & r_tokens) / len(error_tokens | r_tokens)
            scored.append((jaccard, r))
        # 排序方向必须与 `search_by_context` (:838) 那条一致: 相似度优先, 然后**已修复优先**,
        # 然后新的优先。原先这里写的是 `(jaccard, not fixed, -created_at)` 配 `reverse=True`,
        # 于是两个 tie-break 全反 —— 相似度相同的两份候选里, 未修复的排在已修复前面、
        # 最旧的排在新的一次性通过的最前面。同一个字段在同一个文件里的两处排序里含义相反,
        # 而 prompt 只看得见排在前面的那几条。
        scored.sort(key=lambda t: (t[0], t[1].fixed, t[1].created_at), reverse=True)
        return [r for _, r in scored if _ > 0][:limit]

    def list_all(self) -> list[FailureRecord]:
        return list(self._records.values())

    def __len__(self) -> int:
        return len(self._records)
