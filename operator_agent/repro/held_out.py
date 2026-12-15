"""留出答案（held-out）的存放与读取控制：加密在盘，密钥在盘外。

模块名叫 `held_out` 而不是 `oracle`：`operator_agent/decide/oracle.py` 已经占了
那个词，指的是评测器唯一的收口点（契约哈希 → 心跳窗口 → 资格位 → 观测）。两个
`oracle` 在同一个包里指两件不相干的事，读到的人要先猜错一次。这里管的是**答案放在哪、
谁能读**，不是“谁说了算”。

## 它解决的是什么

留出案例里**不能让被测方看见**的东西有三样：修复版源码、历史回归测试、根因标签。
把它们放进 `held-out/` 或加一行 `.gitignore` 都不是保证 —— 同一个 uid 的进程照样能 `cat`。

这里给的是可核对的最小机制：留出材料在盘上只有密文（`*.enc`），明文只在评测那一刻
出现在一个临时目录里；密钥**不在仓里**，由评测方在运行时提供（`--key-file` 或
`REPRO_HELD_OUT_KEY`）。于是「盘上有什么」这件事可以逐字节核对：`probe` 会把
可见目录、密文目录、以及「不给密钥能不能解开」三件事分开报出来。

## 它不解决什么（必须一起说清楚）

**同 uid 的文件权限在这里给不出隔离。** 评测机只有一个用户，Agent 与评测方共用它，
所以一个能读到 `held-out/` 的进程也能读到任何别的路径。上面的机制只保证「盘上不存在
明文」；密钥一旦出现在 Agent 的环境里（同一个 shell、同一个 `.env`、同一个
`--key-file` 路径），机制就失效。要真正的隔离，密钥必须只出现在 Agent 够不着的地方：
人自己的终端、CI secret、或者独立的评测账号/机器。`probe` 的 `without_key` 那一栏
是这句话的可复核版本，而不是它的替代品。

## 顺带挡住的另一类泄漏

判定的**次数**也是信息。反复提交、每次只改一个元素，就能把参考值二分出来。所以
同一 case 的判定次数记在账上（`attempts.jsonl`），超过上限直接拒绝。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

SCHEMA = "repro-held-out-manifest-v1"
SUFFIX = ".enc"
ATTEMPTS = "attempts.jsonl"
DEFAULT_MAX_ATTEMPTS = 8


class HeldOutError(RuntimeError):
    """留出材料缺失、损坏或密钥不对 —— 都不是被测实现的错。"""


def _pass_file(key: str) -> Path:
    handle = tempfile.NamedTemporaryFile("w", delete=False, suffix=".pass")
    handle.write(key if key.endswith("\n") else key + "\n")
    handle.close()
    path = Path(handle.name)
    os.chmod(path, 0o600)
    return path


def _openssl(args, *, data=None) -> bytes:
    environment = os.environ.copy()
    environment.pop("REPRO_HELD_OUT_KEY", None)
    completed = subprocess.run(["openssl", *args], input=data,
                               capture_output=True, env=environment)
    if completed.returncode != 0:
        raise HeldOutError((completed.stderr or b"").decode("utf-8", "replace")[-500:])
    return completed.stdout


def _encrypt(source: Path, dest: Path, pass_file: Path) -> None:
    payload = _openssl(["enc", "-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-salt",
                        "-pass", f"file:{pass_file}"], data=source.read_bytes())
    dest.write_bytes(payload)


def _decrypt(source: Path, dest: Path, pass_file: Path) -> None:
    payload = _openssl(["enc", "-d", "-aes-256-cbc", "-pbkdf2", "-iter", "200000",
                        "-pass", f"file:{pass_file}"], data=source.read_bytes())
    dest.write_bytes(payload)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _member(root: Path, name: str) -> Path:
    path = root / name
    if Path(name).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise HeldOutError(f"材料清单路径超出目录: {name!r}")
    return path


def seal(case_dir, out_dir, key: str) -> dict:
    """把整个 case 目录加密到 `out_dir`；manifest 只留文件名与明文哈希。"""
    case_dir, out_dir = Path(case_dir), Path(out_dir)
    if not key:
        raise HeldOutError("没有密钥，加密出来的东西等于没加密")
    out_dir.mkdir(parents=True, exist_ok=True)
    pass_file = _pass_file(key)
    try:
        files = []
        for path in sorted(p for p in case_dir.rglob("*") if p.is_file()):
            relative = path.relative_to(case_dir)
            if relative.name == ATTEMPTS:
                # 判定次数台账是评测侧的运行状态，不是材料，留在明文里。
                continue
            target = out_dir / (str(relative) + SUFFIX)
            target.parent.mkdir(parents=True, exist_ok=True)
            _encrypt(path, target, pass_file)
            files.append({"name": str(relative), "ciphertext": str(relative) + SUFFIX,
                          "sha256": _sha256(path), "bytes": path.stat().st_size})
    finally:
        pass_file.unlink(missing_ok=True)
    manifest = {"schema": SCHEMA, "case_id": Path(case_dir).resolve().name,
                "files": files, "cipher": "aes-256-cbc/pbkdf2-200000"}
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def unseal(enc_dir, dest, key: str) -> list:
    """解开到 `dest`，逐个核对明文哈希；任何一项不符即整份作废。"""
    enc_dir, dest = Path(enc_dir), Path(dest)
    if not key:
        raise HeldOutError("未提供密钥：留出材料在盘上只有密文")
    manifest_path = enc_dir / "manifest.json"
    if not manifest_path.exists():
        raise HeldOutError(f"{enc_dir} 不是留出材料目录（缺 manifest.json）")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise HeldOutError(f"manifest.json 的 schema 是 {manifest.get('schema')!r}")

    pass_file = _pass_file(key)
    try:
        with tempfile.TemporaryDirectory(prefix="repro-unseal-") as directory:
            files = []
            for item in manifest["files"]:
                source = _member(enc_dir, item["ciphertext"])
                target = _member(dest, item["name"])
                staged = Path(directory) / str(len(files))
                _decrypt(source, staged, pass_file)
                if _sha256(staged) != item["sha256"]:
                    raise HeldOutError(f"{item['name']} 解密后哈希不符：请检查密钥或密文")
                files.append((staged, target))
            for staged, target in files:
                target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                shutil.copyfile(staged, target)
    finally:
        pass_file.unlink(missing_ok=True)
    return manifest["files"]


def count_attempt(enc_dir, *, limit: int = DEFAULT_MAX_ATTEMPTS) -> int:
    """记一次判定请求；超过上限就拒绝（反复试探能把参考值二分出来）。"""
    import fcntl

    path = Path(enc_dir) / ATTEMPTS
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        attempts = sum(1 for line in handle if line.strip())
        if attempts >= limit:
            raise HeldOutError(f"同一 case 的判定次数已达上限 {limit}")
        handle.write(json.dumps({"at": time.time(), "pid": os.getpid()}) + "\n")
    return attempts + 1


def probe(visible_dir, enc_dir) -> dict:
    """把「盘上到底有什么、不给密钥能不能读」逐项报出来。结果不猜，只测。"""
    visible_dir, enc_dir = Path(visible_dir), Path(enc_dir)
    report = {"visible": {"path": str(visible_dir), "readable": False, "files": []},
              "sealed": {"path": str(enc_dir), "files": [], "plaintext_present": False},
              "without_key": {"unseal_ok": False, "reason": ""}}

    try:
        report["visible"]["files"] = sorted(
            str(path.relative_to(visible_dir))
            for path in visible_dir.rglob("*") if path.is_file())
        report["visible"]["readable"] = True
    except OSError as exc:
        report["visible"]["error"] = str(exc)

    manifest_path = enc_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report["sealed"]["files"] = [item["ciphertext"] for item in manifest.get("files", [])]
        names = {item["name"] for item in manifest.get("files", [])}
        report["sealed"]["plaintext_present"] = any(_member(enc_dir, name).exists() for name in names)
        # 密文里的明文特征串：解不开就一个都不该出现
        report["sealed"]["plaintext_markers"] = _markers(enc_dir, manifest)
    else:
        report["sealed"]["error"] = "缺 manifest.json"

    scratch = Path(tempfile.mkdtemp(prefix="held-out-probe-"))
    try:
        unseal(enc_dir, scratch, key="")
    except HeldOutError as exc:
        report["without_key"].update(unseal_ok=False, reason=str(exc))
    else:
        report["without_key"].update(unseal_ok=True, reason="没有密钥也解开了 —— 机制失效")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return report


def _markers(enc_dir: Path, manifest: dict) -> dict:
    """在密文里找明文特征：拦不住「读得到」，但能证明「读到的东西不可用」。"""
    found = {}
    for item in manifest.get("files", []):
        cipher = _member(enc_dir, item["ciphertext"]).read_bytes()
        hits = [token for token in (b"def ", b"import ", b"class ", b"torch.")
                if token in cipher]
        if hits:
            found[item["ciphertext"]] = [token.decode() for token in hits]
    return found


#: 留出答案里**真正是答案**的那几份：输入张量与这份案例的快照。
#:
#: 参考实现、判据、测试骨架这些是工具面本来就有的东西（参考与尺子随每个导出包一起
#: 走），把它们算进「泄漏」会让「盘上有一份正常的导出包」变成不盲 —— 那不是盲测
#: 的问题，是口径定错了。输入张量才是那组「Agent 没见过的输入」。
ANSWER_FILES = ('target.npz', 'control.npz', 'snapshot.json')


def blindness(visible_dir, enc_dir, *, consumed=(), key="", roots=()) -> dict:
    """盘上还留得下留出答案吗 —— **逐项实测**，不靠声明。

    「密文 + 密钥在别处」本身不是盲测：同一个账号下，DSH 的 `bash` 能读到盘上任何
    路径，密钥文件也在那儿。于是这里测三件分开的事：

    * **留出明文还在不在盘上**。按**内容摘要**找，不按路径找 —— 采集原件里那几份
      样本与冻结案例里的 `target.npz` 是同一批字节，路径不同、内容相同，光看
      「密文目录里没有明文」会漏掉它。只认 `ANSWER_FILES` 那几份（真答案）；
      参考与判据是工具面本来就有的，不算。
    * **密钥还在不在盘上**。密钥一旦落进任何文件，盲测就不成立。
    * **不给密钥能不能解开**（`probe` 那一栏）。

    同一账号下的进程仍然能读别人的内存与 `/proc` —— 那不是这里能挡住的：真正的
    隔离要换账号或换机器（见模块说明）。
    """
    visible_dir, enc_dir = Path(visible_dir), Path(enc_dir)
    report = probe(visible_dir, enc_dir)
    report['consumed'] = []
    report['plaintext_left'] = []
    report['key_on_disk'] = False
    report['key_files'] = []
    for item in consumed:
        path = Path(item['path'])
        left = path.exists()
        report['consumed'].append(dict(path=str(path), removed=not left,
                                       files=item.get('files', 0)))
        if left:
            report['plaintext_left'].append(str(path))
    manifest_path = enc_dir / "manifest.json"
    digests = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            digests = {item["sha256"]: item["name"] for item in manifest.get("files", [])
                       if item.get("name") in ANSWER_FILES}
        except (OSError, ValueError):
            digests = {}
    needles = [key.encode("utf-8")] if key else []
    for root in roots:
        base = Path(root)
        if not base.exists():
            continue
        for path in base.rglob("*"):
            try:
                if not path.is_file() or path.is_symlink() or path.stat().st_size > 64 << 20:
                    continue
                payload = path.read_bytes()
            except OSError:
                continue
            for needle in needles:
                if needle in payload:
                    report['key_on_disk'] = True
                    report['key_files'].append(str(path))
                    break
            digest = hashlib.sha256(payload).hexdigest()
            if digest in digests:
                report['plaintext_left'].append(str(path))
    report['plaintext_left'] = sorted(set(report['plaintext_left']))
    report['blind'] = (not report['plaintext_left'] and not report['key_on_disk']
                        and not report['sealed'].get('plaintext_present')
                        and not report['without_key'].get('unseal_ok'))
    return report

# ── CLI 与自检 ───────────────────────────────────────────────────────────────

_SELFTEST_CASE = {
    "reference.py": "def reference(*, x):\n    return x * 2.0\n",
    "fixed.py": "def kernel(*, x):\n    return x * 2.0\n",
    "labels.json": json.dumps({"root_cause": "合成的自检用根因标签"}, ensure_ascii=False),
}


def selftest() -> dict:
    """把机制本身跑一遍：密封 → 盘上无明文 → 无密钥解不开 → 有密钥解得开且哈希对。

    合成的 case 只用来验证机制，不涉及任何真实留出材料；所以这个自检可以在任何机器上
    反复跑，也不会泄漏什么。
    """
    work = Path(tempfile.mkdtemp(prefix="held-out-selftest-"))
    case, sealed, opened = work / "case", work / "sealed", work / "opened"
    case.mkdir()
    for name, text in _SELFTEST_CASE.items():
        (case / name).write_text(text, encoding="utf-8")
    key = os.urandom(24).hex()
    report = {"case_files": sorted(_SELFTEST_CASE), "key_in_report": False}
    try:
        seal(case, sealed, key)
        report["sealed"] = probe(case, sealed)
        try:
            unseal(sealed, opened, key="")
            report["without_key"] = {"unseal_ok": True}
        except HeldOutError as exc:
            report["without_key"] = {"unseal_ok": False, "reason": str(exc)[:200]}
        try:
            wrong = work / "wrong-key"
            unseal(sealed, wrong, key=os.urandom(24).hex())
            report["wrong_key"] = {"unseal_ok": True, "detail": "错密钥也解开了 —— 机制失效"}
        except HeldOutError as exc:
            report["wrong_key"] = {"unseal_ok": False, "reason": str(exc)[:120]}
        files = unseal(sealed, opened, key)
        report["right_key"] = {"unseal_ok": True,
                               "files": [item["name"] for item in files],
                               "sha256_match": all(
                                   _sha256(opened / item["name"]) == item["sha256"]
                                   for item in files)}
        report["ok"] = (report["sealed"]["sealed"]["plaintext_present"] is False
                        and report["without_key"]["unseal_ok"] is False
                        and report["wrong_key"]["unseal_ok"] is False
                        and report["right_key"]["sha256_match"] is True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return report


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="留出答案的密封、解封与探针")
    sub = parser.add_subparsers(dest="command", required=True)

    seal_cmd = sub.add_parser("seal", help="把 case 目录加密到密封目录")
    seal_cmd.add_argument("--src", required=True, type=Path)
    seal_cmd.add_argument("--out", required=True, type=Path)
    seal_cmd.add_argument("--key-file", type=Path, required=True)

    open_cmd = sub.add_parser("unseal", help="解开到目标目录（逐文件核对哈希）")
    open_cmd.add_argument("--src", required=True, type=Path)
    open_cmd.add_argument("--out", required=True, type=Path)
    open_cmd.add_argument("--key-file", type=Path, required=True)

    probe_cmd = sub.add_parser("probe", help="报告盘上有什么、不给密钥能不能读")
    probe_cmd.add_argument("--visible", required=True, type=Path)
    probe_cmd.add_argument("--sealed", required=True, type=Path)

    sub.add_parser("selftest", help="在临时目录里把机制跑一遍")

    args = parser.parse_args(argv)
    if args.command == "selftest":
        print(json.dumps(selftest(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "probe":
        print(json.dumps(probe(args.visible, args.sealed), ensure_ascii=False, indent=2))
        return 0
    key = args.key_file.read_text(encoding="utf-8").strip()
    if args.command == "seal":
        manifest = seal(args.src, args.out, key)
        print(json.dumps({"files": len(manifest["files"]),
                          "out": str(args.out)}, ensure_ascii=False))
        return 0
    files = unseal(args.src, args.out, key)
    print(json.dumps({"files": [item["name"] for item in files]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
