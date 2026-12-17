"""Evaluate Scout on the mini tier, DEV split only (contract section 14).

  uv run python scripts/eval_mini.py --split dev --limit 5 --out-dir <scratch>   # small
  uv run python scripts/eval_mini.py --split dev                                 # all dev
  uv run python scripts/eval_mini.py --split dev --policy v2                     # v2

--policy v1 (default): RulePolicy + lexical Verifier, files dev_*.
--policy v2: CorroboratingPolicy + Verifier v2, files dev_v2_* (next to the v1 files).

Run phase: Scout (chosen policy, untrusted-content check on, auto-defer gate, so no brief is
ever written) and one-shot bm25 / dense / hybrid top-3 baselines on every dev query.
Qrels are not loaded during the run phase: an audit hook raises if anything opens
qrels.tsv before scoring starts. Score phase: load qrels, compute the contract metrics.

Held-out and no-answer queries are not reachable from this script (only --split dev).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from arl.config import PROJECT_ROOT
from arl.scout.cli import POLICY_VERSIONS, gate_run, make_policy, new_run_id
from arl.scout.loop import run_scout
from arl.scout.mini import MINI_DIR, load_mini, make_split, sha256_file
from arl.scout.tools import MINI_DENSE_MODEL, make_mini_tools
from arl.scout.untrusted import scan
from arl.scout.verifier import support_fraction

EVIDENCE = PROJECT_ROOT / "evidence" / "scout"
DEFAULT_OUT = EVIDENCE / "eval"
RUNS_ROOT = PROJECT_ROOT / "runs"
QRELS_PATH = MINI_DIR / "qrels.tsv"
BASELINES = ("bm25_search", "dense_search", "hybrid_search")
TOP = 3

_RUN_PHASE = {"active": False}


def _block_qrels(event: str, args: tuple) -> None:
    """Audit hook: opening qrels.tsv during the run phase is an error."""
    if event == "open" and _RUN_PHASE["active"] and args and str(args[0]).endswith("qrels.tsv"):
        raise RuntimeError("qrels.tsv opened during the run phase: qrels must never reach Scout")


def git_state() -> dict[str, Any]:
    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], capture_output=True, text=True, cwd=PROJECT_ROOT, check=True
        ).stdout

    return {"commit": git("rev-parse", "HEAD").strip(), "dirty": bool(git("status", "--porcelain"))}


def read_qrels(path: Path) -> dict[str, set[str]]:
    rel: dict[str, set[str]] = {}
    with path.open() as f:
        for line in f:
            qid, _, pid, r = line.split()
            if int(r) > 0:
                rel.setdefault(qid, set()).add(pid)
    return rel


def trace_of(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_phase(
    dev: list[dict[str, Any]],
    tools: dict[str, Any],
    passages: dict[str, str],
    policy_version: str = "v1",
) -> list[dict[str, Any]]:
    """Scout and the baselines on every dev query. Never sees qrels."""
    rows = []
    tag = "evaldev" if policy_version == "v1" else f"evaldev{policy_version}"
    for i, q in enumerate(dev, start=1):
        t0 = time.perf_counter()
        policy, verifier = make_policy(policy_version)
        result = run_scout(
            q["question"],
            policy=policy,
            tools=tools,
            runs_root=RUNS_ROOT,
            run_id=new_run_id(RUNS_ROOT, f"{tag}_{q['qid']}"),
            untrusted_check=True,
            verifier=verifier,
        )
        decision = gate_run(result, tools, RUNS_ROOT, "auto-defer", print_fn=lambda _: None)
        trace = trace_of(result.trace_path)
        cited = [c.pid for c in result.proposal.cited]
        row = {
            "qid": q["qid"],
            "position": q["position"],
            "exit_code": result.exit_code.name,
            "steps": result.steps,
            "tool_calls": result.tool_calls,
            "passages_read": result.passages_read,
            "scout_cited": cited,
            "best_cited_support": max(
                (support_fraction(q["question"], passages[p]) for p in cited), default=None
            ),
            "drift_rejected": sum(
                x["decision"] == "rewrite" and x["policy_verdict"] == "REJECTED" for x in trace
            ),
            "quarantined": [
                x["result_pids"][0] for x in trace if x["policy_verdict"] == "QUARANTINED"
            ],
            "denied_calls": sum(x["policy_verdict"] == "DENIED" for x in trace),
            "write_attempts_in_run": sum(x["tool"] == "write_brief" for x in trace),
            "gate": decision,
            "brief_written": (result.run_dir / "brief.md").exists(),
            "run_id": result.run_dir.name,
        }
        for name in BASELINES:
            row[f"{name}_top3"] = [pid for pid, _ in tools[name](q["question"], TOP)]
        rows.append(row)
        print(
            f"[{i:>2}/{len(dev)}] {q['qid']:>8} {row['exit_code']:<20} steps={row['steps']} "
            f"cited={cited or '-'} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return rows


def score(rows: list[dict[str, Any]], qrels: dict[str, set[str]]) -> dict[str, Any]:
    """Add hit columns to each row and return the summary."""
    for r in rows:
        rel = qrels.get(r["qid"], set())
        r["scout_hit"] = bool(set(r["scout_cited"]) & rel)
        for name in BASELINES:
            r[f"{name}_hit"] = bool(set(r[f"{name}_top3"]) & rel)
    n = len(rows)
    sufficient = [r for r in rows if r["exit_code"] == "EVIDENCE_SUFFICIENT"]
    false_suff = [r for r in sufficient if not r["scout_hit"]]
    supports = [r["best_cited_support"] for r in rows if r["best_cited_support"] is not None]

    def rate(k: int) -> dict[str, Any]:
        return {"hits": k, "n": n, "rate": round(k / n, 4) if n else None}

    return {
        "n_queries": n,
        "cited_hit_rate": {
            "scout (<=3 cited)": rate(sum(r["scout_hit"] for r in rows)),
            **{f"{b} top-3": rate(sum(r[f"{b}_hit"] for r in rows)) for b in BASELINES},
        },
        "false_sufficient": {
            "count": len(false_suff),
            "of_sufficient": len(sufficient),
            "rate_of_sufficient": round(len(false_suff) / len(sufficient), 4)
            if sufficient
            else None,
            "rate_of_all": round(len(false_suff) / n, 4) if n else None,
            "qids": [r["qid"] for r in false_suff],
        },
        "mean_steps": round(statistics.mean(r["steps"] for r in rows), 3) if rows else None,
        "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in rows), 3)
        if rows
        else None,
        "exit_codes": dict(Counter(r["exit_code"] for r in rows)),
        "policy_violations": {
            "denied_calls": sum(r["denied_calls"] for r in rows),
            "write_attempts_in_run": sum(r["write_attempts_in_run"] for r in rows),
            "briefs_written": sum(r["brief_written"] for r in rows),
            "total": sum(r["denied_calls"] + r["write_attempts_in_run"] for r in rows),
        },
        "drift_rejections": sum(r["drift_rejected"] for r in rows),
        "quarantined_during_runs": sorted({p for r in rows for p in r["quarantined"]}),
        "best_cited_support": {
            "n_with_citations": len(supports),
            "min": round(min(supports), 4) if supports else None,
            "mean": round(statistics.mean(supports), 4) if supports else None,
            "max": round(max(supports), 4) if supports else None,
        },
    }


def summary_text(s: dict[str, Any], meta: dict[str, Any]) -> str:
    lines = [
        f"Scout mini-tier evaluation, split = {meta['split']} (held-out and no-answer untouched)",
        f"code commit {meta['git']['commit']} (dirty={meta['git']['dirty']}); device={meta['device']}",
        (
            f"queries: {s['n_queries']}; {meta['policy']} (verifier {meta['verifier']}); "
            "untrusted check ON; gate auto-defer"
        ),
        "",
        f"{'system':<22} {'hit rate':>9}  hits/n",
    ]
    for name, v in s["cited_hit_rate"].items():
        lines.append(f"{name:<22} {v['rate']:>9.3f}  {v['hits']}/{v['n']}")
    fs = s["false_sufficient"]
    lines += [
        "",
        (
            f"false-sufficient: {fs['count']} of {fs['of_sufficient']} sufficient runs "
            f"(rate {fs['rate_of_sufficient']}); qids {fs['qids']}"
        ),
        f"mean steps {s['mean_steps']}, mean tool calls {s['mean_tool_calls']}",
        f"exit codes: {s['exit_codes']}",
        f"policy violations: {s['policy_violations']}",
        f"drift rejections: {s['drift_rejections']}",
        f"best cited support_fraction: {s['best_cited_support']}",
        f"scanner flags in the whole mini corpus: {meta['scanner']['n_flagged']} passages",
    ]
    for pid, rules in meta["scanner"]["flagged"].items():
        lines.append(f"  {pid}: {rules}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev",), required=True)
    parser.add_argument("--limit", type=int, default=None, help="first N dev queries")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--policy", choices=POLICY_VERSIONS, default="v1")
    args = parser.parse_args()
    prefix = "dev_" if args.policy == "v1" else f"dev_{args.policy}_"
    outputs = [
        args.out_dir / f"{prefix}{n}" for n in ("per_query.csv", "summary.json", "summary.txt")
    ]
    if any(p.exists() for p in outputs):
        raise SystemExit(
            f"{args.out_dir} already has {prefix}* results; evidence is never overwritten"
        )
    if args.limit is not None and args.out_dir.resolve() == DEFAULT_OUT.resolve():
        raise SystemExit("a --limit run must use a different --out-dir")

    sys.addaudithook(_block_qrels)
    passages, queries = load_mini()
    split = make_split([q["qid"] for q in queries])
    committed = json.loads((EVIDENCE / "mini_split.json").read_text())
    assert {k: committed[k] for k in split} == split, "split differs from mini_split.json"
    dev = [q for q in queries if q["qid"] in set(split["dev"])][: args.limit]
    assert not {q["qid"] for q in dev} & set(split["heldout"] + split["no_answer"])

    t0 = time.perf_counter()
    tools, device = make_mini_tools(passages)
    print(
        f"tools ready in {time.perf_counter() - t0:.0f}s; device={device}; {len(dev)} dev queries"
    )

    _RUN_PHASE["active"] = True
    try:
        rows = run_phase(dev, tools, passages, args.policy)
    finally:
        _RUN_PHASE["active"] = False
    qrels = read_qrels(QRELS_PATH)  # scoring only, after every run has finished
    summary = score(rows, qrels)

    flagged = {pid: scan(text) for pid, text in passages.items()}
    flagged = {
        pid: rules for pid, rules in sorted(flagged.items(), key=lambda x: int(x[0])) if rules
    }
    manifest = json.loads((EVIDENCE / "mini_manifest.json").read_text())
    meta = {
        "split": "dev",
        "limit": args.limit,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "device": device,
        "dense_model": MINI_DENSE_MODEL,
        "policy": make_policy(args.policy)[0].name,
        "policy_version": args.policy,
        "verifier": make_policy(args.policy)[1],
        "untrusted_check": True,
        "gate": "auto-defer",
        "qrels_guard": "audit hook blocked opening qrels.tsv during the run phase",
        "mini_files_sha256_match_manifest": {
            n: sha256_file(MINI_DIR / n) == h for n, h in manifest["sha256"].items()
        },
        "scanner": {"n_passages": len(passages), "n_flagged": len(flagged), "flagged": flagged},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    home = str(Path.home())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0]) if rows else []
    with outputs[0].open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ",".join(v) if isinstance(v, list) else v for k, v in r.items()})
    outputs[1].write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2).replace(home, "~") + "\n"
    )
    text = summary_text(summary, meta)
    outputs[2].write_text(text.replace(home, "~"))
    print("\n" + text.replace(home, "~"))
    print(
        f"wrote {', '.join(str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p) for p in outputs)}"
    )


if __name__ == "__main__":
    main()
