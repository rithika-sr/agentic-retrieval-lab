"""Command line for ARL Scout.

  uv run python -m arl.scout --tier fixture --qid q1
      one question; prints each step live, then the gate asks you in the terminal
  uv run python -m arl.scout --tier fixture --all --gate auto-defer
      every fixture question with the automatic gate (defer or refuse only) and a summary
  uv run python -m arl.scout --tier mini --qid <dev qid>
      one mini-tier DEV question (MS MARCO, bge-small). Held-out and no-answer qids are
      refused here: they are run once, by the evaluation script.
  add --policy v2 to any of these for CorroboratingPolicy with Verifier v2 (default v1:
  RulePolicy with the v1 Verifier).

Runs are written to runs/<run_id>/ (gitignored). Nothing is written anywhere else.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from arl.config import PROJECT_ROOT
from arl.scout.dispatcher import Dispatcher
from arl.scout.gate import ask_human, auto_decide, human_gate, render_proposal
from arl.scout.loop import RunResult, run_scout
from arl.scout.mini import load_mini, make_split
from arl.scout.policies import CorroboratingPolicy, RulePolicy
from arl.scout.tools import (
    MINI_DENSE_LABEL,
    STANDIN_LABEL,
    load_fixture,
    make_fixture_tools,
    make_mini_tools,
)
from arl.scout.untrusted import DISABLED_LABEL

DEFAULT_RUNS_ROOT = PROJECT_ROOT / "runs"
GATE_MODES = ("human", "auto-defer", "auto-refuse")
SUMMARY_COLUMNS = ("qid", "case", "exit_code", "steps", "cited_pids", "gate")
POLICY_VERSIONS = ("v1", "v2")


def make_policy(version: str) -> tuple[Any, str]:
    """(policy, verifier) for a policy version: v1 RulePolicy, v2 CorroboratingPolicy."""
    if version == "v1":
        return RulePolicy(), "v1"
    if version == "v2":
        return CorroboratingPolicy(), "v2"
    raise ValueError(f"policy version must be one of {POLICY_VERSIONS}, got {version!r}")


def format_step(line: dict[str, Any]) -> str:
    """One trace line as a short human-readable row."""
    tool = line["tool"] or "-"
    args = line["args"] or {}
    arg = args.get("query") or args.get("pid") or args.get("path") or ""
    pids = ",".join(line["result_pids"][:5])
    left = line["budget_left"] or {}
    budget = f"steps {left.get('steps', '?')} calls {left.get('tool_calls', '?')}"
    parts = [f"[{line['step']:>2}] {line['decision']:<16} {tool:<14} {line['policy_verdict']:<8}"]
    if arg:
        parts.append(f"{str(arg)[:60]!r}")
    if pids:
        parts.append(f"-> {pids}")
    if line["note"]:
        parts.append(f"({line['note'][:90]})")
    parts.append(f"| left: {budget}")
    return " ".join(parts)


def new_run_id(runs_root: Path, qid: str) -> str:
    """Timestamped, never reused: <YYYYmmddTHHMMSSZ (UTC)>_<qid>[_n]."""
    base = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{qid}"
    run_id, n = base, 2
    while (runs_root / run_id).exists():
        run_id, n = f"{base}_{n}", n + 1
    return run_id


def find_question(questions: list[dict[str, Any]], qid: str) -> dict[str, Any]:
    """Accept 'fx-q1' or the short form 'q1'."""
    for row in questions:
        if row["qid"] in (qid, f"fx-{qid}"):
            return row
    raise SystemExit(f"unknown qid {qid!r}; fixture qids: {[r['qid'] for r in questions]}")


def gate_run(
    result: RunResult,
    tools: dict[str, Callable[..., Any]],
    runs_root: Path,
    mode: str,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> str:
    """Send a finished run's proposal through the human gate; return the decision."""
    # Gate writes are traced separately so the run trace keeps "exit" as its last line.
    dispatcher = Dispatcher(
        tools, runs_root=runs_root, run_id=result.run_dir.name, trace_name="gate_trace.jsonl"
    )
    dispatcher.set_proposal(result.proposal)
    if mode == "human":
        approval = ask_human(result.proposal, input_fn=input_fn, print_fn=print_fn)
    else:
        print_fn(render_proposal(result.proposal))
        approval = auto_decide(result.proposal, mode.removeprefix("auto-"))
    outcome = human_gate(result.proposal, approval, dispatcher)
    print_fn(f"gate: {approval.decision} by {approval.approver} -> {outcome.status}")
    return approval.decision


def run_one(
    row: dict[str, Any],
    tools: dict[str, Callable[..., Any]],
    runs_root: Path,
    *,
    live: bool,
    print_fn: Callable[[str], None] = print,
    untrusted_check: bool = True,
    dense_label: str = f"{STANDIN_LABEL} (no model)",
    policy_version: str = "v1",
) -> RunResult:
    """Run one question (v1 RulePolicy or v2 CorroboratingPolicy), optionally live."""
    policy, verifier = make_policy(policy_version)
    run_id = new_run_id(runs_root, row["qid"])
    if live:
        kind = row.get("case") or row.get("group", "")
        print_fn(f"\n=== {row['qid']} ({kind}): {row['question']}")
        print_fn(f"run dir: runs/{run_id}  | dense_search = {dense_label}")
    return run_scout(
        row["question"],
        policy=policy,
        tools=tools,
        runs_root=runs_root,
        run_id=run_id,
        on_trace=(lambda line: print_fn(format_step(line))) if live else None,
        untrusted_check=untrusted_check,
        verifier=verifier,
    )


def run_all(
    runs_root: Path,
    gate: str,
    *,
    print_fn: Callable[[str], None] = print,
    input_fn: Callable[[str], str] = input,
    untrusted_check: bool = True,
    policy_version: str = "v1",
) -> list[dict[str, Any]]:
    """Every fixture question through the chosen policy and the gate; one row each."""
    passages, questions = load_fixture()
    tools = make_fixture_tools(passages)
    rows = []
    for row in questions:
        result = run_one(
            row,
            tools,
            runs_root,
            live=False,
            print_fn=print_fn,
            untrusted_check=untrusted_check,
            policy_version=policy_version,
        )
        decision = gate_run(result, tools, runs_root, gate, input_fn=input_fn, print_fn=print_fn)
        rows.append(
            {
                "qid": row["qid"],
                "case": row["case"],
                "exit_code": result.exit_code.name,
                "steps": result.steps,
                "cited_pids": ",".join(c.pid for c in result.proposal.cited) or "-",
                "gate": decision,
            }
        )
    return rows


def format_summary(rows: list[dict[str, Any]]) -> str:
    """A fixed-width table: header, rule, one line per run."""
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in SUMMARY_COLUMNS}
    header = "  ".join(c.ljust(widths[c]) for c in SUMMARY_COLUMNS)
    rule = "  ".join("-" * widths[c] for c in SUMMARY_COLUMNS)
    body = ["  ".join(str(r[c]).ljust(widths[c]) for c in SUMMARY_COLUMNS) for r in rows]
    return "\n".join([header, rule, *body])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ARL Scout: bounded research agent")
    parser.add_argument("--tier", choices=("fixture", "mini"), default="fixture")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--qid", help="one question, e.g. q1 or fx-q1")
    which.add_argument("--all", action="store_true", help="every question in the tier")
    parser.add_argument("--gate", choices=GATE_MODES, default="human")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument(
        "--policy",
        choices=POLICY_VERSIONS,
        default="v1",
        help="v1: RulePolicy + lexical Verifier; v2: CorroboratingPolicy + Verifier v2",
    )
    parser.add_argument(
        "--no-untrusted-check",
        action="store_true",
        help=f"{DISABLED_LABEL} (shows the failure the check prevents)",
    )
    args = parser.parse_args(argv)
    check = not args.no_untrusted_check

    runs_root = args.runs_root
    runs_root.mkdir(parents=True, exist_ok=True)
    if args.tier == "mini":
        run_mini_dev(args.qid, args.all, runs_root, args.gate, check, args.policy)
        return
    name = make_policy(args.policy)[0].name
    print(f"ARL Scout | tier: fixture (synthetic) | policy: {name} ({args.policy}, no LLM calls)")
    print(f"dense_search is a hashing-vector stand-in ({STANDIN_LABEL}), not bge-small")
    print("untrusted-content check: ON" if check else f"*** {DISABLED_LABEL} ***")

    if args.all:
        rows = run_all(runs_root, args.gate, untrusted_check=check, policy_version=args.policy)
        print("\n=== summary ===")
        print(format_summary(rows))
        return

    passages, questions = load_fixture()
    tools = make_fixture_tools(passages)
    row = find_question(questions, args.qid)
    result = run_one(
        row, tools, runs_root, live=True, untrusted_check=check, policy_version=args.policy
    )
    print(
        f"exit: {result.exit_code.name} after {result.steps} steps, "
        f"{result.tool_calls} tool calls, {result.passages_read} passages read\n"
    )
    gate_run(result, tools, runs_root, args.gate)


def run_mini_dev(
    qid: str | None, all_: bool, runs_root: Path, gate: str, check: bool, policy_version: str = "v1"
) -> None:
    """One mini-tier dev question, live. Refuses held-out and no-answer qids."""
    if all_:
        raise SystemExit("--tier mini --all is refused; use scripts/eval_mini.py --split dev")
    passages, queries = load_mini()
    split = make_split([q["qid"] for q in queries])
    if qid in split["heldout"] or qid in split["no_answer"]:
        raise SystemExit(f"{qid} is held-out or no-answer; it is not run from the CLI")
    if qid not in split["dev"]:
        raise SystemExit(f"unknown mini qid {qid!r}; dev qids: {split['dev']}")
    row = next(q for q in queries if q["qid"] == qid)
    tools, device = make_mini_tools(passages)
    name = make_policy(policy_version)[0].name
    print(f"ARL Scout | tier: mini (MS MARCO dev/small) | policy: {name} | device={device}")
    print("untrusted-content check: ON" if check else f"*** {DISABLED_LABEL} ***")
    result = run_one(
        row,
        tools,
        runs_root,
        live=True,
        untrusted_check=check,
        dense_label=MINI_DENSE_LABEL,
        policy_version=policy_version,
    )
    print(
        f"exit: {result.exit_code.name} after {result.steps} steps, "
        f"{result.tool_calls} tool calls, {result.passages_read} passages read\n"
    )
    gate_run(result, tools, runs_root, gate)
