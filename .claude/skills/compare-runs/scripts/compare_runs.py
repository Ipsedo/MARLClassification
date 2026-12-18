"""Compare training runs at equal epoch, reference first.

Usage: compare_runs.py <ref> <run2> [<run3> ...] [--keys eval_prec,eval_recs,train_prec]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "analyze-run" / "scripts")
)

import marl_run as mr  # noqa: E402


def at_equal_epoch(histories, keys):
    """{key: [(epoch, [value per run or None])]} up to the last epoch every run reached."""
    per_run = [mr.epochs(h) for h in histories]
    common = min((len(rows) for rows in per_run), default=0)
    train = [mr.train_by_epoch(h) for h in histories]
    table = {}
    for key in keys:
        lines = []
        for epoch in range(common):
            values = []
            for rows, by_epoch in zip(per_run, train):
                if key == "eval_prec":
                    values.append(rows[epoch][2])
                elif key == "eval_recs":
                    values.append(rows[epoch][3])
                else:
                    values.append(by_epoch.get(epoch, {}).get(key, (None,))[0])
            lines.append((epoch, values))
        table[key] = lines
    return table


def best(histories):
    out = []
    for history in histories:
        rows = mr.epochs(history)
        top = max(rows, key=lambda r: r[2]) if rows else None
        out.append((top[0], top[2]) if top else (None, None))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument(
        "--keys", default="eval_prec,eval_recs,train_prec,loss"
    )
    parser.add_argument("--tracking-uri")
    args = parser.parse_args(argv)
    if len(args.runs) < 2:
        parser.error("two runs at least, the reference first")
    runs = [mr.load(r, args.tracking_uri) for r in args.runs]
    commits = []
    for run in runs:
        commit, confidence, late = mr.effective_commit(run)
        commits.append(commit)
        kdir = mr.find_kdir(run)
        analysis = kdir / "analysis.md" if kdir else None
        state = (
            "missing" if not analysis or not analysis.exists() else "present"
        )
        print(
            f"{run.name}: {run.status}, {len(mr.epochs(run.history))} epochs, commit "
            f"{commit[:8]} ({confidence}), analysis.md {state}"
        )
        for _, date, subject in late:
            print(f"  late: {date} {subject}")
    for (a, ca), (b, cb) in zip(
        zip(runs, commits), zip(runs[1:], commits[1:])
    ):
        print(f"{a.name} -> {b.name}:")
        for key, (va, vb) in mr.param_diff(a.params, b.params).items():
            print(f"  param {key}: {va} -> {vb}")
        for path, (added, removed) in mr.substantive_diff(ca, cb).items():
            print(f"  code {path} +{added} -{removed}")
        missing = sorted(set(a.history) ^ set(b.history))
        if missing:
            print(f"  metrics logged by one run only: {', '.join(missing)}")
    histories = [r.history for r in runs]
    names = [r.short for r in runs]
    for key, lines in at_equal_epoch(histories, args.keys.split(",")).items():
        print(f"\n{key} at equal epoch")
        print("epoch " + " ".join(f"{n:>12}" for n in names))
        for epoch, values in lines:
            cells = " ".join(
                f"{'' if v is None else format(v, '.4f'):>12}" for v in values
            )
            print(f"{epoch:>5} {cells}")
    print(
        "\nbest eval_prec (epoch, value): "
        + "; ".join(
            f"{n} {e} {v if v is None else format(v, '.3f')}"
            for n, (e, v) in zip(names, best(histories))
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
