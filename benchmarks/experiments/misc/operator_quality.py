"""Plan, replay, execute or compare fixed operator quality experiments.

2026-12-08：随旧内层循环退役，`--paired` 与 `--initial-source` 两个模式一起没了，
`--strategy` 也没了 —— 修复策略那条臂（「内层修复带不带诊断」）测的正是被退役之物。
现在只剩一条臂：生成一次、判一次（`quality_evaluation._verify_candidate`）。

`--portfolio` 保留：它要三个显式生成槽位，`repair_calls=0`，本来就没碰内层循环。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from operator_agent.decide.quality_evaluation import make_plan, run_plan, run_preflight
from operator_agent.decide.quality_portfolio import (make_portfolio_plan, run_portfolio_plan,
    validate_portfolio_plan)
from operator_agent.decide.quality_suite import compare_reports

PORTFOLIO_PLAN_SCHEMA = 'operator-portfolio-quality-plan-v1'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--execute', metavar='PLAN')
    actions.add_argument('--preflight', metavar='PLAN', help='Check an existing SSH runtime; no model calls')
    actions.add_argument('--replay', metavar='RESPONSES')
    actions.add_argument('--compare', nargs=2, metavar=('LEFT', 'RIGHT'))
    parser.add_argument('--model', default=os.environ.get('LLM_MODEL', 'offline-replay'))
    parser.add_argument('--backend', choices=('mock', 'ssh'), default='mock')
    parser.add_argument('--host', default='')
    parser.add_argument('--portfolio', action='store_true',
                        help='Generate three strategy candidates and select the first full L2 pass')
    parser.add_argument('--case', action='append', dest='cases')
    parser.add_argument('--output', help='Plan file, or a NEW directory for execution/replay')
    args = parser.parse_args(argv)
    if args.portfolio and args.compare:
        parser.error('--portfolio freezes three generation slots; do not combine with --compare')
    read = lambda path: json.loads(Path(path).read_text())
    if args.compare:
        result = compare_reports(*(read(path) for path in args.compare))
    elif args.execute:
        if not args.output:
            parser.error('--execute requires --output NEW_DIRECTORY')
        plan = read(args.execute)
        portfolio = plan.get('schema') == PORTFOLIO_PLAN_SCHEMA
        if args.portfolio and not portfolio:
            parser.error('--portfolio requires a portfolio frozen plan')
        runner = run_portfolio_plan if portfolio else run_plan
        result = runner(plan, args.output, host=args.host)
    elif args.preflight:
        if not args.output:
            parser.error('--preflight requires --output NEW_DIRECTORY')
        plan = read(args.preflight)
        portfolio = plan.get('schema') == PORTFOLIO_PLAN_SCHEMA
        if args.portfolio and not portfolio:
            parser.error('--portfolio requires a portfolio frozen plan')
        if portfolio:
            validate_portfolio_plan(plan)
            plan = plan['base_plan']
        result = run_preflight(plan, args.output, host=args.host)
    elif args.replay:
        if not args.output:
            parser.error('--replay requires --output NEW_DIRECTORY')
        if args.portfolio:
            plan = make_portfolio_plan(model='offline-replay', case_ids=args.cases)
            result = run_portfolio_plan(plan, args.output, responses=read(args.replay))
        else:
            plan = make_plan(model='offline-replay', case_ids=args.cases)
            result = run_plan(plan, args.output, responses=read(args.replay))
    else:
        options = dict(model=args.model, endpoint=os.environ.get('LLM_BASE_URL', ''),
                       backend=args.backend, host=args.host, case_ids=args.cases)
        result = (make_portfolio_plan(**options) if args.portfolio else
                  make_plan(**options))
        if args.output:
            with Path(args.output).open('x') as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
