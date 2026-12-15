"""独立终评决定训练复现任务的**终态**与**最终交付**。

## 为什么要有这一层

工具面上的复验（`operator_training_repro_verify`）判的是**可见的回归包** —— 那份包在
Agent 手里，它能改到通过为止。这条「通过」只说明：**Agent 认为**这份修复在它看得见的
输入上成立。

真正的判据是**预留的额外输入**：那组材料在会话期间**根本不在盘上**（只有密文，密钥
只在评测方手里），Agent 读不到。于是「Agent 说通过了」与「这条修复真的成立」是两件
事，而前者**不能自己给自己封账**。

所以分工是：

    可见复验通过  →  只记「**候选已提交**」，账**不封**
    独立终评（会话之外）→  决定任务终态与最终交付

封账只有一个出口 `task_closed`，由本模块写：

    两次终评都是 reproduced  →  completed / training_repro_verified
    否则                      →  failed    / training_repro_rejected

终评结论与产物位置写进 `final-receipt.json` —— 那是**最终交付**；Agent 在会话里写的
那段说明只是「它打算交什么」，不能替代它。

## 终评也要被核对

本模块不是「看到 reproduced 就封账」。它同时核对：

* 两份回执**都在**，且都判 `reproduced`；
* 两份回执里**被判的那份源码**与账本里**提交的候选**是同一份（按 sha256）——
  否则就会出现「终评判的是另一份候选」的拼接；
* 账本里确实有一次**提交候选**的记录（没有候选就没有可交付的东西）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ..core import task_journal

SCHEMA = 'training-repro-final-receipt-v1'

#: 封账原因。词表是闭合的：读的人只该看到这两个。
VERIFIED = 'training_repro_verified'
REJECTED = 'training_repro_rejected'

#: 终评回执里「被判的那份源码」在哪。
_FIX_PATH = ('identity', 'versions', 'fix', 'sha256')


class FinalizeError(RuntimeError):
    """终评的输入不成立 —— 不是候选的错。"""


def _fix_digest(receipt) -> str:
    """回执里被判的那份源码的 sha256。认不出就返回空串（不是猜）。"""
    node = receipt or {}
    for key in _FIX_PATH:
        node = node.get(key) if isinstance(node, dict) else None
        if node is None:
            return ''
    return node if isinstance(node, str) else ''


def candidate_of(run) -> dict:
    """账本里最近一次**提交候选**的记录。没有就空字典。

    只认 `training_repro_verify` 这条 operation 上带着 `candidate` 的终态事件 ——
    「Agent 调过复验」与「有一份候选被提交过」不是一回事。
    """
    found = {}
    for event in task_journal.read_events(run):
        if event.get('kind') != 'job_finished':
            continue
        if event.get('operation') != 'training_repro_verify':
            continue
        candidate = event.get('candidate')
        if isinstance(candidate, dict):
            found = dict(candidate, invocation=event.get('invocation', ''),
                         job_id=event.get('job_id', ''))
    return found


def decide(*, visible=None, held_out=None) -> dict:
    """两份终评回执 → 接不接受。

    判定口径只有一条：**两份都在，且都判 reproduced**。少一份就是证据不足，
    不是「大概没问题」。
    """
    problems = []
    verdicts = {}
    for name, receipt in (('visible', visible), ('held_out', held_out)):
        if not receipt:
            problems.append(f'{name} 终评回执缺失：证据不足')
            continue
        verdict = receipt.get('verdict')
        verdicts[name] = verdict
        if verdict != 'reproduced':
            problems.append(f'{name} 终评判 {verdict!r}（{receipt.get("reason_code", "")}）')
    return dict(accepted=not problems, verdicts=verdicts, problems=problems)


def finalize(run, *, visible=None, held_out=None, artifacts=None) -> dict:
    """按终评结论给任务封账，并把最终交付写进 `final-receipt.json`。

    返回那份最终回执。调用方（验收方 / CI）拿它当交付说明。
    """
    run = Path(run)
    candidate = candidate_of(run)
    if not candidate:
        raise FinalizeError('no_candidate: 账本里没有「候选已提交」的记录，没有可交付的东西')
    verdict = decide(visible=visible, held_out=held_out)
    problems = list(verdict['problems'])
    candidate_sha = candidate.get('sha256') or ''
    for name, receipt in (('visible', visible), ('held_out', held_out)):
        digest = _fix_digest(receipt)
        if not digest:
            problems.append(f'{name} 终评回执里认不出被判源码的摘要')
            continue
        if candidate_sha and digest != candidate_sha:
            problems.append(
                f'{name} 终评判的源码（{digest[:12]}…）与账本里提交的候选'
                f'（{candidate_sha[:12]}…）不是同一份')
    accepted = not problems
    receipt = dict(
        schema=SCHEMA,
        accepted=accepted,
        reason=VERIFIED if accepted else REJECTED,
        verdicts=verdict['verdicts'],
        reasons=problems or ['可见回归包与预留的额外输入都判 reproduced，且判的是账本里提交的那份候选'],
        candidate=candidate,
        artifacts=dict(artifacts or {}),
        decided_at=time.time(),
    )
    target = run / 'final-receipt.json'
    target.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
                      encoding='utf-8')
    try:
        task_journal.append(run, 'task_closed',
                            outcome='completed' if receipt['accepted'] else 'failed',
                            reason=receipt['reason'], finished_at=receipt['decided_at'],
                            final_receipt=str(target))
    except task_journal.JournalError as error:
        raise FinalizeError(f'{error.code}: {error.detail}') from error
    return receipt


def _load(path) -> dict:
    if path is None:
        return {}
    target = Path(path)
    if not target.is_file():
        raise FinalizeError(f'终评回执不存在: {target}')
    try:
        body = json.loads(target.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise FinalizeError(f'终评回执读不出来: {error}') from error
    return body if isinstance(body, dict) else {}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-dir', required=True, type=Path,
                        help='导出任务目录（复验与候选都在这里）')
    parser.add_argument('--visible-receipt', type=Path, default=None,
                        help='可见回归包的独立终评回执')
    parser.add_argument('--held-out-receipt', type=Path, default=None,
                        help='预留额外输入的独立终评回执')
    parser.add_argument('--output', type=Path, default=None, help='把最终回执另存一份')
    args = parser.parse_args(argv)
    try:
        receipt = finalize(args.run_dir,
                           visible=_load(args.visible_receipt),
                           held_out=_load(args.held_out_receipt))
    except FinalizeError as error:
        print(f'终评封账失败: {error}', file=sys.stderr)
        return 3
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2)
                               + '\n', encoding='utf-8')
    print(json.dumps(dict(accepted=receipt['accepted'], reason=receipt['reason'],
                          verdicts=receipt['verdicts'], reasons=receipt['reasons']),
                     ensure_ascii=False, indent=2))
    return 0 if receipt['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
