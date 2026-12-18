"""Numeric summary of one training run, read from MLflow.

Usage: analyze_run.py <run-id> [--prev <run-id>] [--json] [--tracking-uri URI]
"""

import argparse
import json
import sys

import marl_run as mr


def summary(run, prev=None):
    commit, confidence, late = mr.effective_commit(run)
    rows = mr.epochs(run.history)
    best = max(rows, key=lambda r: r[2]) if rows else None
    out = {
        "run": run.name,
        "mlflow_run_id": run.run_id,
        "status": run.status,
        "launched": run.start.isoformat(),
        "ended": run.end.isoformat() if run.end else None,
        "epochs_evaluated": len(rows),
        "epochs_planned": run.params.get("nb_epoch"),
        "last_step": max(
            (p[-1][0] for p in run.history.values() if p), default=None
        ),
        "effective_commit": commit,
        "commit_confidence": confidence,
        "late_commits": late,
        "eval": [
            {"epoch": e, "step": s, "eval_prec": p, "eval_recs": r}
            for e, s, p, r in rows
        ],
        "best_epoch": best[0] if best else None,
        "train_by_epoch": {
            e: {
                k: {"mean": m, "sd": sd, "n": n}
                for k, (m, sd, n) in row.items()
            }
            for e, row in mr.train_by_epoch(run.history).items()
        },
        "signals": mr.signals(run.history),
        "kdir": (
            str(mr.find_kdir(run).relative_to(mr.REPO))
            if mr.find_kdir(run)
            else None
        ),
    }
    if run.start and run.end and rows:
        out["minutes_per_epoch"] = (
            (run.end - run.start).total_seconds() / 60 / len(rows)
        )
    if prev is not None:
        prev_commit, _, _ = mr.effective_commit(prev)
        out["prev"] = {
            "run": prev.name,
            "params_diff": mr.param_diff(prev.params, run.params),
            "commits_between": mr.git(
                "log",
                "--oneline",
                f"{prev_commit}..{commit}",
                "--",
                *mr.CODE_PATHS,
            ).splitlines(),
            "code_diff": mr.substantive_diff(prev_commit, commit),
        }
    return out


def show(out):
    print(
        f"{out['run']}  {out['status']}  launched {out['launched']}  "
        f"epochs {out['epochs_evaluated']}/{out['epochs_planned']}  step {out['last_step']}"
    )
    print(
        f"effective commit {out['effective_commit'][:8]} ({out['commit_confidence']})"
    )
    for _, date, subject in out["late_commits"]:
        print(f"  late: {date} {subject}")
    print(
        f"{'epoch':>5} {'step':>8} {'eval_prec':>9} {'eval_recs':>9} {'train_prec':>10} "
        f"{'loss':>8}"
    )
    for row in out["eval"]:
        train = out["train_by_epoch"].get(row["epoch"], {})
        tp = train.get("train_prec", {}).get("mean")
        loss = train.get("loss", {}).get("mean")
        mark = " *" if row["epoch"] == out["best_epoch"] else ""
        print(
            f"{row['epoch']:>5} {row['step']:>8} {row['eval_prec']:>9.3f} "
            f"{row['eval_recs'] if row['eval_recs'] is None else format(row['eval_recs'], '.3f'):>9} "
            f"{'' if tp is None else format(tp, '.3f'):>10} "
            f"{'' if loss is None else format(loss, '.4f'):>8}{mark}"
        )
    if "prev" in out:
        prev = out["prev"]
        print(f"vs {prev['run']}:")
        for key, (a, b) in prev["params_diff"].items():
            print(f"  param {key}: {a} -> {b}")
        for line in prev["commits_between"]:
            print(f"  commit {line}")
        for path, (added, removed) in prev["code_diff"].items():
            print(f"  code {path} +{added} -{removed}")
    for line in out["signals"]:
        print(f"signal: {line}")
    print(f"archive: {out['kdir'] or 'none (run_identity.py)'}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--prev")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--tracking-uri")
    args = parser.parse_args(argv)
    run = mr.load(args.run, args.tracking_uri)
    prev = mr.load(args.prev, args.tracking_uri) if args.prev else None
    out = summary(run, prev)
    print(json.dumps(out, indent=1, default=str) if args.json else "", end="")
    if not args.json:
        show(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
