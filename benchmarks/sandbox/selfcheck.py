"""自检记录的判读：**任一项不成立即拒判**，缺读数与读数不对同等处置。

这一层的存在理由：设计 §5.9 让启动器在发任务**之前**拿到容器自报的读数并封存。
封存给了它可信的来路，但没给它对错 —— 「来路可信」和「值符合要求」是两件事，
混在一起就是本仓记过多次的那类自欺（「设不上」被读成「没有超限」）。

三条判读纪律：

1. **缺项 = 不成立。** 没有 `cap_bnd` 不等于 cap 为 0，等于没观测到。
2. **同等值不算够。** `cpuset` 要比集合相等而不是包含：少了几个核，launch 地板
   就变了，而读数看上去仍然「在允许的核上」。
3. **多挂也是错。** 白名单是相等比对，不是包含比对 —— 少一个挂载是配置漏了，
   多一个挂载是有人加过东西，两个都不该判通过。

判读结果是 `Enforcement`（`item` / `state` / `requested` / `reason` / `reading`），
形状与 `execute/exec_guard.py` 的同名对象一致，词表沿用 `ENFORCED` 与
`NOT_ENFORCED`。**这里刻意复制一份而不是 import**：本模块要作为裸模块部署到 GPU
主机，而 `exec_guard.py` 是控制端的。两份定义由
`tests/unit/sandbox/test_selfcheck.py` 钉成相等 —— 漂移会红，不会静默。
"""
from __future__ import annotations


from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ENFORCED = "enforced"
NOT_ENFORCED = "not_enforced"
ENFORCEMENT_STATES: Tuple[str, ...] = (ENFORCED, NOT_ENFORCED)

#: 强制项的名字。每一个都要有读者：`judge` 产出、`not_enforced` 取用、回执落盘、
#: 探针逐项对照（设计 §7.1）。
ITEM_UID = "uid"
ITEM_GID = "gid"
ITEM_CAPS = "caps"
ITEM_NO_NEW_PRIVS = "no_new_privs"
ITEM_SECCOMP = "seccomp"
ITEM_ROOTFS_RO = "rootfs_ro"
ITEM_CODE_RO = "code_ro"
ITEM_MOUNTS = "mounts"
ITEM_HOME_PRIVATE = "home_private"
ITEM_NETWORK = "network"
ITEM_RESOURCES = "resources"
ITEM_GPU = "gpu"
ITEMS: Tuple[str, ...] = (ITEM_UID, ITEM_GID, ITEM_CAPS, ITEM_NO_NEW_PRIVS,
                          ITEM_SECCOMP, ITEM_ROOTFS_RO, ITEM_CODE_RO, ITEM_MOUNTS,
                          ITEM_HOME_PRIVATE, ITEM_NETWORK, ITEM_RESOURCES, ITEM_GPU)


@dataclass(frozen=True)
class Enforcement:
    item: str
    state: str
    requested: Optional[int] = None
    reason: str = ""
    reading: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"item": self.item, "state": self.state, "requested": self.requested,
                "reason": self.reason, "reading": self.reading}


def _missing(item: str, key: str) -> Enforcement:
    return Enforcement(item=item, state=NOT_ENFORCED,
                       reason=f"缺读数: {key}（没有观测到不等于没有被要求）")


def _expect(frame: Mapping, item: str, key: str):
    """从自检帧取一个数。取不到就返回一条拒判，而不是 `None` 或默认值。"""
    if not isinstance(frame, Mapping) or key not in frame or frame[key] is None:
        return None, _missing(item, key)
    return frame[key], None


def judge(frame: Mapping[str, Any], expectation: Mapping[str, Any],
          *, result_origin: str = "in_container_self_reported",
          judge_isolated: bool = False) -> Tuple[Enforcement, ...]:
    """逐项判读。顺序即 `ITEMS` 的顺序，产物可直接落回执。

    `result_origin` / `judge_isolated` 不参与判读：它们是**已知的事实**（第二步
    候选与判卷同进程），由启动器写进回执，不靠容器自报。
    """
    if not isinstance(frame, Mapping):
        # 帧坏了不该是「零项通过」，而是每一项都不成立。
        return tuple(Enforcement(item=item, state=NOT_ENFORCED,
                                 reason="自检帧缺失或不是对象") for item in ITEMS)

    rows: List[Enforcement] = []

    rows.append(_identity(frame, expectation, ITEM_UID, "uid"))
    rows.append(_identity(frame, expectation, ITEM_GID, "gid"))
    rows.append(_caps(frame))
    rows.append(_flag(frame, ITEM_NO_NEW_PRIVS, "no_new_privs", 1,
                      "需要 no-new-privileges：setuid 位不得重新获得权限"))
    rows.append(_flag(frame, ITEM_SECCOMP, "seccomp", 2,
                      "需要 seccomp filter 模式（2），0/1 表示未过滤"))
    rows.append(_rootfs(frame))
    rows.append(_code_ro(frame, expectation))
    rows.append(_mounts(frame, expectation))
    rows.append(_home_private(frame))
    rows.append(_network(frame))
    rows.append(_resources(frame, expectation))
    rows.append(_gpu(frame, expectation))
    return tuple(rows)


# ── 逐项 ──────────────────────────────────────────────────────
def _identity(frame, expectation, item, key) -> Enforcement:
    value, bad = _expect(frame, item, key)
    if bad:
        return bad
    want = expectation.get(key)
    if type(value) is not int:
        return Enforcement(item=item, state=NOT_ENFORCED, requested=want,
                           reading=repr(value), reason="不是整数")
    if value == 0:
        # 非零是 I3 的第一条：0 就是宿主 root，其它条件全部作废。
        return Enforcement(item=item, state=NOT_ENFORCED, requested=want,
                           reading=str(value), reason="有效身份为 0")
    if want is not None and value != want:
        return Enforcement(item=item, state=NOT_ENFORCED, requested=want,
                           reading=str(value), reason="与 profile 配置不一致")
    return Enforcement(item=item, state=ENFORCED, requested=want, reading=str(value))


def _caps(frame) -> Enforcement:
    eff, bad = _expect(frame, ITEM_CAPS, "cap_eff")
    if bad:
        return bad
    bounded, bad = _expect(frame, ITEM_CAPS, "cap_bnd")
    if bad:
        return bad
    reading = f"eff={eff} bnd={bounded}"
    if eff != 0 or bounded != 0:
        # 只查 CapEff 有盲区：边界集非空时，一个 setuid 程序能把权限拿回来。
        return Enforcement(item=ITEM_CAPS, state=NOT_ENFORCED, requested=0,
                           reading=reading, reason="CapEff/CapBnd 必须都为 0")
    return Enforcement(item=ITEM_CAPS, state=ENFORCED, requested=0, reading=reading)


def _flag(frame, item, key, want, why) -> Enforcement:
    value, bad = _expect(frame, item, key)
    if bad:
        return bad
    if value != want:
        return Enforcement(item=item, state=NOT_ENFORCED, requested=want,
                           reading=str(value), reason=why)
    return Enforcement(item=item, state=ENFORCED, requested=want, reading=str(value))


def _rootfs(frame) -> Enforcement:
    """根挂载只读用**试写**判，不用 `statvfs` 的标志。

    `statvfs` 读的是文件系统标志，不是「这一次能不能写」。镜像里预置一个 DAC 允许
    候选写入的空目录，写它得到 `EROFS` 才算只读。`ENOENT`（目录不存在）和
    `EACCES`（属主不对）都判失败 —— 它们不是「只读」，是「这个探针没跑成」。
    """
    value, bad = _expect(frame, ITEM_ROOTFS_RO, "rootfs_write")
    if bad:
        return bad
    if value != "EROFS":
        return Enforcement(item=ITEM_ROOTFS_RO, state=NOT_ENFORCED,
                           reading=str(value),
                           reason="根挂载试写未得到 EROFS；ENOENT/EACCES 视为未证实")
    return Enforcement(item=ITEM_ROOTFS_RO, state=ENFORCED, reading="EROFS")


def _code_ro(frame, expectation) -> Enforcement:
    """判卷代码来自只读挂载：runner 挂载点必须是 `ro`。"""
    dst = expectation.get("runner_dst") or "/opt/operator"
    mounts = frame.get("mounts")
    if not isinstance(mounts, Mapping):
        return _missing(ITEM_CODE_RO, "mounts")
    entry = mounts.get(dst)
    if not isinstance(entry, Mapping) or "ro" not in entry:
        return _missing(ITEM_CODE_RO, f"mounts[{dst}].ro")
    if entry["ro"] is not True:
        return Enforcement(item=ITEM_CODE_RO, state=NOT_ENFORCED, reading="rw",
                           reason="runner 挂载可写 —— 候选能改判卷代码")
    return Enforcement(item=ITEM_CODE_RO, state=ENFORCED, reading="ro")


def _is_path_suffix(full: str, suffix: str) -> bool:
    """`full` 是否以 `suffix` 结尾，且断在路径边界上。

    边界这里容易写错：`/srv/op/runner` 与 `/op/runner` 的「前一个字符」是 `v`，
    但 `/op/runner` 自己就以 `/` 开头 —— 那个 `/` 已经是边界。只看前一个字符会把
    合法情形判死（2026-11-26 就是这么写错的）。
    """
    if not suffix:
        return False
    if full == suffix:
        return True
    if not full.endswith(suffix):
        return False
    return suffix.startswith("/") or full[-len(suffix) - 1:-len(suffix)] == "/"


def _mounts(frame, expectation) -> Enforcement:
    """挂载集合**相等**比对：多挂、少挂、模式不符、来源被替换，四条都拒。"""
    observed = frame.get("mounts")
    if not isinstance(observed, Mapping):
        return _missing(ITEM_MOUNTS, "mounts")
    approved: Mapping = expectation.get("mounts") or {}
    dirs: Sequence = expectation.get("mount_dirs") or ()
    file_prefixes: Sequence = expectation.get("mount_file_prefixes") or ()
    exact: Sequence = expectation.get("mount_exact") or ()
    sources: Mapping = expectation.get("mount_sources") or {}

    for dst, mode in approved.items():
        entry = observed.get(dst)
        if not isinstance(entry, Mapping):
            return Enforcement(item=ITEM_MOUNTS, state=NOT_ENFORCED,
                               reading=sorted(observed),
                               reason=f"少挂: {dst}")
        seen = "ro" if entry.get("ro") is True else "rw"
        if seen != mode:
            return Enforcement(item=ITEM_MOUNTS, state=NOT_ENFORCED,
                               reading=f"{dst}={seen}", reason=f"{dst} 期望 {mode}")
        want_src = sources.get(dst)
        if want_src:
            got = entry.get("src")
            if not got:
                return Enforcement(item=ITEM_MOUNTS, state=NOT_ENFORCED,
                                   reading=f"{dst} src 未观测",
                                   reason="绑定挂载来源未观测，无法排除源替换")
            # mountinfo 的 `root=` 是**设备相对**路径：宿主的绑定源在 /data3（独立文件
            # 系统）时，容器里看到的是 `/probe-123/runner` 而不是 `/data3/probe-123/runner`
            # —— 2026-11-26 在 H20 实测。所以这里只能按「整段后缀 + 路径边界」比，
            # 逐字等值会比出一堆假失败。精确等值在启动器侧用 `docker inspect` 做（那里
            # 拿到的是绝对源路径），两处合起来才等于「来源没被替换」。
            expected, seen = str(want_src), str(got).rstrip("/")
            if seen in ("", "/"):
                # `root=/` 表示绑定源就是设备根，后缀比对在这里没有信息量。
                # 精确等值由启动器用 `docker inspect` 的 `Mounts[].Source` 做，
                # 那是必过的一道门，所以这里不重复判死。
                pass
            elif not _is_path_suffix(expected, seen):
                return Enforcement(item=ITEM_MOUNTS, state=NOT_ENFORCED,
                                   reading=f"{dst} src={got}",
                                   reason=f"来源可疑：设备相对路径 {got!r} 不是 "
                                          f"{want_src!r} 的尾段")

    extras = []
    for dst in observed:
        path = str(dst)
        if path in approved or path in exact:
            continue
        # 目录前缀按边界匹配，文件名前缀按字面匹配；两者混成一条规则，
        # 要么漏认驱动库（`libnvidia-` 后面没有斜杠），要么放过 `/procfoo`。
        if any(path == d or path.startswith(str(d).rstrip("/") + "/") for d in dirs):
            continue
        if any(path.startswith(str(f)) for f in file_prefixes):
            continue
        extras.append(dst)
    if extras:
        return Enforcement(item=ITEM_MOUNTS, state=NOT_ENFORCED, reading=sorted(extras),
                           reason="出现白名单外的挂载")
    return Enforcement(item=ITEM_MOUNTS, state=ENFORCED,
                       reading=f"{len(approved)} 项批准挂载 + 前缀白名单")


def _home_private(frame) -> Enforcement:
    """`~/.ssh` 不存在。这一条幂等但不充分 —— 真正的判据是 `mounts` 的相等比对。"""
    value, bad = _expect(frame, ITEM_HOME_PRIVATE, "home_ssh_present")
    if bad:
        return bad
    if value is not False:
        return Enforcement(item=ITEM_HOME_PRIVATE, state=NOT_ENFORCED,
                           reading=repr(value), reason="任务 home 里出现了 .ssh")
    return Enforcement(item=ITEM_HOME_PRIVATE, state=ENFORCED, reading="absent")


def _network(frame) -> Enforcement:
    value, bad = _expect(frame, ITEM_NETWORK, "net_external")
    if bad:
        return bad
    ifaces = frame.get("net_interfaces")
    if not isinstance(ifaces, list) or [str(i) for i in ifaces] != ["lo"]:
        return Enforcement(item=ITEM_NETWORK, state=NOT_ENFORCED,
                           reading=str(ifaces), reason="接口不止 loopback")
    if value != "unreachable":
        return Enforcement(item=ITEM_NETWORK, state=NOT_ENFORCED,
                           reading=str(value), reason="对外地址可达")
    return Enforcement(item=ITEM_NETWORK, state=ENFORCED, reading="loopback only")


def _resources(frame, expectation) -> Enforcement:
    """cgroup / rlimit / tmpfs / CPU 亲和性必须与 profile 声明一致。

    tmpfs 的页计入主存限额，所以 T、S 与 M 一起看：T+S 逼近 M 时，内存与临时盘
    两条限额会互相顶掉，回执里归因会指向错的那一条（设计 §5.5）。
    """
    checks = (
        ("cgroup", "memory_max", "memory_bytes"),
        ("cgroup", "pids_max", "pids"),
        ("rlimit", "file_size", "file_size_bytes"),
        ("rlimit", "nofile", "nofile"),
    )
    for group, key, want_key in checks:
        bucket = frame.get(group)
        if not isinstance(bucket, Mapping) or bucket.get(key) is None:
            return _missing(ITEM_RESOURCES, f"{group}.{key}")
        got, want = bucket.get(key), expectation.get(want_key)
        if want is not None and got != want:
            return Enforcement(item=ITEM_RESOURCES, state=NOT_ENFORCED,
                               reading=f"{key}={got}", reason=f"期望 {want}")
    # tmpfs 的容量按挂载点分别核对：`/tmp` 来自 --tmpfs，`/dev/shm` 来自 --shm-size，
    # 两者都计入主存限额，所以这里少一项就等于少核对一条限额。
    for dst, want in (expectation.get("tmpfs") or {}).items():
        bucket = frame.get("tmpfs")
        if not isinstance(bucket, Mapping) or bucket.get(dst) is None:
            return _missing(ITEM_RESOURCES, f"tmpfs.{dst}")
        if bucket.get(dst) != want:
            return Enforcement(item=ITEM_RESOURCES, state=NOT_ENFORCED,
                               reading=f"{dst}={bucket.get(dst)}", reason=f"期望 {want}")
    cpuset = frame.get("cpuset")
    want_set = expectation.get("cpuset")
    if not isinstance(cpuset, list):
        return _missing(ITEM_RESOURCES, "cpuset")
    if want_set is not None and sorted(int(c) for c in cpuset) != list(want_set):
        # 集合不等而不是包含：少几个核，launch 地板就变了。
        return Enforcement(item=ITEM_RESOURCES, state=NOT_ENFORCED,
                           reading=str(sorted(cpuset)), reason=f"期望 {list(want_set)}")
    caps = ", ".join(f"{dst}={size}" for dst, size in (expectation.get("tmpfs") or {}).items())
    return Enforcement(item=ITEM_RESOURCES, state=ENFORCED,
                       reading=f"M={expectation.get('memory_bytes')} {caps} "
                               f"cpu={expectation.get('cpuset')}")


def _gpu(frame, expectation) -> Enforcement:
    """容器只看得到租约那**一张**卡，且就是那张物理 UUID（设计 §5.4）。"""
    count, bad = _expect(frame, ITEM_GPU, "gpu_count")
    if bad:
        return bad
    uuid_value, bad = _expect(frame, ITEM_GPU, "gpu_uuid")
    if bad:
        return bad
    if count != 1:
        return Enforcement(item=ITEM_GPU, state=NOT_ENFORCED, requested=1,
                           reading=f"count={count}", reason="容器应恰好看到一张卡")
    want = expectation.get("gpu_uuid")
    if want and str(uuid_value) != str(want):
        return Enforcement(item=ITEM_GPU, state=NOT_ENFORCED, reading=str(uuid_value),
                           reason=f"不是租约卡 {want}")
    return Enforcement(item=ITEM_GPU, state=ENFORCED, requested=1, reading=str(uuid_value))


# ── 消费 ──────────────────────────────────────────────────────
def not_enforced(rows: Sequence[Enforcement]) -> List[str]:
    return [row.item for row in rows if row.state == NOT_ENFORCED]


def fully_enforced(rows: Sequence[Enforcement]) -> bool:
    """**每一项都在**且都是 `ENFORCED`。缺项由 `judge` 变成 `NOT_ENFORCED`，所以
    这里不需要再查长度 —— 但顺序与长度仍对 `ITEMS` 断言一次，防 `judge` 改漏。"""
    names = [row.item for row in rows]
    return names == list(ITEMS) and all(row.state == ENFORCED for row in rows)