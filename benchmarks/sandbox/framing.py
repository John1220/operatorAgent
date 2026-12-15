"""带长度前缀的帧：只认第一帧，之后的一律记为 `late`。

为什么需要它（设计 §5.9 第 3 条）：现行一次性路径取的是「**最后一个** JSON 行」
（`remote_executor._ssh_exec_json` 倒序扫描），而 `run_kernel.py` 是 `print(...)`
之后才走退出流程 —— `atexit` 排在 `print` 之后。于是候选只要注册一个会打印 JSON
的 `atexit`，伪造行就落在真结果之后，正好被「取最后一行」读到。容器化之后一次性
路径成为主路径，这条从边缘变成主干。

两条对策，都在这里：

1. **有长度前缀**：一帧的边界由帧头决定，不由「一行」决定。候选打印的 JSON 是
   噪声，不是候选结果的竞争对手。
2. **只认第一帧**：同一 kind 的后续帧、以及结果帧之后的任何字节，都进 `late`，
   永远不覆盖已取到的值。`late` 不静默 —— 它进回执，供审计（§5.9）。

本模块不做策略：`late` 非空该不该整次拒判，是启动器的判断，不是传输层的。
传输层只保证「它没有被悄悄吃掉」。

本模块不 import 仓库里任何东西（部署为裸模块）。
"""
from __future__ import annotations


import json
import re
from typing import Any, Dict, List, Optional, Tuple

#: 帧魔数。换格式就换魔数，让旧入口产的帧以「缺帧」失败，而不是以「解析出半个
#: 对象」失败 —— 后者会被读成一次正常的自检。
MAGIC = b"OPF1"

KIND_SELFCHECK = "selfcheck"
KIND_RESULT = "result"
KINDS: Tuple[str, ...] = (KIND_SELFCHECK, KIND_RESULT)

#: 单帧上限。自检记录只有几十个字段；超过这个量的东西不是自检记录。
MAX_FRAME_BYTES = 1 << 20

_HEADER = re.compile(rb"^OPF1 (selfcheck|result) ([0-9]{1,9})$")


class FramingError(ValueError):
    """帧本身不成立（未知 kind、超长、非法 JSON）。"""


def encode(kind: str, obj: Any) -> bytes:
    """把一条记录编成帧。`obj` 必须是可 JSON 化的对象。"""
    if kind not in KINDS:
        raise FramingError(f"未知帧类型: {kind!r}")
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(payload) > MAX_FRAME_BYTES:
        raise FramingError(f"帧超长: {len(payload)} > {MAX_FRAME_BYTES}")
    return MAGIC + b" " + kind.encode("ascii") + b" " + str(len(payload)).encode("ascii") \
        + b"\n" + payload


class Seal:
    """边收边解析。取到的东西不再改动，后到的东西只登记。

    用法::

        seal = Seal()
        seal.feed(chunk)                  # 可以任意切片
        record = seal.first(KIND_SELFCHECK)
        result = seal.first(KIND_RESULT)
        if seal.late:                     # 候选侧在封存之后还发过东西
            ...
    """

    def __init__(self):
        self._buf = bytearray()
        self._pending: Optional[Tuple[str, int]] = None
        self._frames: Dict[str, Any] = {}
        self._raw: Dict[str, str] = {}
        self._closed = False           # 取到 result 帧之后
        self.late: List[str] = []      # 封存之后的帧或行，一律只登记
        self.noise: List[str] = []     # 结果之前的非帧行（uv / triton 的杂音是常态）
        self.errors: List[str] = []    # 帧头非法、JSON 坏、超长

    # ── 收 ───────────────────────────────────────────────────────
    def feed(self, data: bytes) -> None:
        if not data:
            return
        self._buf.extend(data)
        while True:
            if self._pending is not None:
                kind, size = self._pending
                if len(self._buf) < size:
                    return
                payload = bytes(self._buf[:size])
                del self._buf[:size]
                self._pending = None
                self._take(kind, payload)
                continue
            index = self._buf.find(b"\n")
            if index < 0:
                # 半行也留着，等下一次 feed。
                if len(self._buf) > MAX_FRAME_BYTES:
                    self._note("error", f"没有换行的超长行: {len(self._buf)} 字节")
                    self._buf.clear()
                return
            line = bytes(self._buf[:index])
            del self._buf[:index + 1]
            self._header(line)

    def _header(self, line: bytes) -> None:
        match = _HEADER.match(line)
        if match:
            kind = match.group(1).decode("ascii")
            size = int(match.group(2))
            if size > MAX_FRAME_BYTES:
                self._note("error", f"帧头声明超长: {kind} {size}")
                return
            self._pending = (kind, size)
            return
        if line.startswith(MAGIC):
            self._note("error", f"坏帧头: {line[:80]!r}")
            return
        self._note("line", line.decode("utf-8", "replace")[:200])

    def _take(self, kind: str, payload: bytes) -> None:
        try:
            obj = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            self._note("error", f"{kind} 帧不是合法 JSON: {error}")
            return
        if kind in self._frames:
            # 同 kind 的第二帧：只登记，不覆盖。
            self._note("late", f"重复的 {kind} 帧")
            return
        if self._closed:
            self._note("late", f"{kind} 帧出现在结果帧之后")
            return
        self._frames[kind] = obj
        self._raw[kind] = payload.decode("utf-8", "replace")[:200]
        if kind == KIND_RESULT:
            # 结果帧一到，通道就关了：之后任何字节都是候选侧的东西。
            self._closed = True

    def _note(self, where: str, text: str) -> None:
        if where == "error":
            self.errors.append(text)
        elif where == "late":
            self.late.append(text)
        elif self._closed:
            # 结果之后的一行，不管它长得像不像 JSON，都算候选侧输出。
            if text.strip().startswith("{"):
                self.late.append(f"非帧 JSON 行: {text}")
            else:
                self.noise.append(text)
        else:
            self.noise.append(text)

    # ── 取 ───────────────────────────────────────────────────────
    def first(self, kind: str) -> Optional[Any]:
        """第一次收到的那个 `kind`。取不到就是 `None` —— 调用方按「缺帧」处置。"""
        return self._frames.get(kind)

    @property
    def clean(self) -> bool:
        """没有任何东西出现在封存之后，且帧本身没坏。

        注意：`clean=True` 只说明**通道**没被污染，不说明自检通过。两件事分开报。
        """
        return not self.late and not self.errors

    def as_dict(self) -> Dict[str, Any]:
        return {
            "frames": sorted(self._frames),
            "late": list(self.late),
            "errors": list(self.errors),
            "noise_lines": len(self.noise),
            "clean": self.clean,
        }