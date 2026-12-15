"""挑一张空着的卡。

默认落到 device 0 是错的：共享机上谁都能把 0 号填满，而「显存不够」和「实现算错了」
在回执里长得完全不一样 —— 前者会让人去改输入，后者才该去改代码。本仓已经踩过一次：
PR2 的第一次观测就撞上 `CUDA error: out of memory`，而那张卡被别人占了 97 GB / 97.8 GB。

所以卡的选择按**此刻的空闲情况**来：空闲显存最多者优先，同分时利用率低者优先，
再同分取序号小的。选择结果只影响执行，不进输入规格 —— 同一份规格换一张卡，仍是同一批输入。

不依赖 nvidia-smi 之外的东西；取不到就返回 None（不钉卡，按环境默认走），
而不是让整次观测失败 —— 观测失败的原因应当是被测实现，不是查卡这一步。
"""
from __future__ import annotations

import re
import subprocess

from . import remote

#: 低于这个空闲量就不算「空着」：注意力案例本身只要几 MB，2 GB 留给 workspace 足矣。
MIN_FREE_MIB = 2048

_QUERY = ("nvidia-smi --query-gpu=index,uuid,memory.total,memory.used,utilization.gpu "
          "--format=csv,noheader,nounits")

#: 裸 UUID（`8-4-4-4-12` 十六进制）。
_UUID = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.IGNORECASE)


def pin_value(requested):
    """把请求的卡标识整理成 `CUDA_VISIBLE_DEVICES` **认得**的写法。

    CUDA 认的是序号，或者 `GPU-<uuid>` —— 带 `GPU-` 前缀的那种（`nvidia-smi -L` 就是那么打）。
    裸 uuid 会被当成**序号**去解析，取前导数字：`0c16a8be-…` 于是悄悄变成 device 0，
    而且**不报错** —— 跑完了，回执看着也正常，只是跑在别人的卡上。
    实测（2026-12-10，H20）：`CUDA_VISIBLE_DEVICES=0c16a8be-…` 落到 `GPU-e4f8f9cd-…`
    （0 号卡）；`CUDA_VISIBLE_DEVICES=GPU-0c16a8be-…` 才落到指定的那张。

    回执里 torch 报的正是**裸** uuid，所以从回执继承卡片时必须过这一道。
    """
    text = str(requested).strip()
    if _UUID.match(text):
        return 'GPU-' + text
    return text


def parse(rows: str) -> list:
    """把 `--format=csv,noheader,nounits` 的输出解析成行。认不出的行跳过。"""
    out = []
    for line in (rows or "").splitlines():
        parts = [part.strip() for part in line.strip().split(",")]
        if len(parts) < 5:
            continue
        try:
            out.append({"index": int(float(parts[0])), "uuid": parts[1],
                        "total_mib": int(float(parts[2])),
                        "used_mib": int(float(parts[3])),
                        "util": int(float(parts[4].rstrip("%")))})
        except ValueError:
            continue
    return out


def choose(rows, *, min_free_mib: int = MIN_FREE_MIB):
    """空闲显存最多 → 利用率最低 → 序号最小。都不到门槛就返回 None。"""
    best = None
    for row in rows:
        free = row["total_mib"] - row["used_mib"]
        row = dict(row, free_mib=free)
        if free < min_free_mib:
            continue
        key = (-free, row["util"], row["index"])
        if best is None or key < best[0]:
            best = (key, row)
    return best[1] if best else None


def pick(host, *, port=None, user=None, key_path=None, timeout: float = 8,
         min_free_mib: int = MIN_FREE_MIB, deadline=None):
    """问一次远端。查不到就返回 None —— 调用方按「不钉卡」处理。"""
    try:
        argv = remote.ssh_base(host, port, user, key_path)
        if deadline is not None:
            timeout = min(timeout, remote.remaining(deadline))
        completed = remote.shell(argv, _QUERY, timeout=timeout)
    except (subprocess.SubprocessError, OSError, ValueError):
        return None
    if completed.returncode != 0:
        return None
    return choose(parse(completed.stdout), min_free_mib=min_free_mib)


def resolve(requested, *, backend, host, port=None, user=None, key_path=None,
            min_free_mib: int = MIN_FREE_MIB, timeout: float = 8, deadline=None):
    """把 CLI 的 `--gpu` 解析成 (CUDA_VISIBLE_DEVICES 的值, 选择方式)。

    `requested` 的三种写法：
      * 具体值（序号或 UUID）→ 照用，不给第二次猜测的机会；
      * `"none"` → 不钉卡；
      * 空 → 自动挑一张空着的（本地后端没有卡可选，直接不钉）。
    """
    if backend != "ssh":
        return None, "local"
    if requested == "none":
        return None, "none"
    if requested:
        return pin_value(requested), "explicit"
    picked = pick(host, port=port, user=user, key_path=key_path,
                  min_free_mib=min_free_mib, timeout=timeout, deadline=deadline)
    if picked is None:
        return None, "unavailable"
    # 自动挑出来的那张也要过 `pin_value`：nvidia-smi 报的是**裸** uuid，而 CUDA
    # 把裸 uuid 当序号解析（`0c16a8be-…` → device 0，不报错）。不钉这一道，
    # 「挑了空闲最多的一张」会变成「安静地跑在 0 号卡上」—— 选卡与用卡对不上。
    return pin_value(picked["uuid"]), "auto"
