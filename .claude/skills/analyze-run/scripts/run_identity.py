"""Create (or find) the archive folder of a run and print it.

Usage: run_identity.py <run-id> [--tracking-uri URI]
Run it on the machine that launched the run, while it runs: the uncommitted diff at launch is
only capturable then (saved as launch.patch).
"""

import argparse
import socket
import sys

import marl_run as mr


def identity(run, commit, confidence, dirty):
    rows = [
        ("run", f"`{run.name}` (MLflow `{run.run_id}`)"),
        ("launched", run.start.strftime("%Y-%m-%d %H:%M:%S %z")),
        ("host", socket.gethostname()),
        ("status at capture", run.status),
        ("commit at launch", f"`{commit[:8]}` ({confidence})"),
        ("uncommitted at capture", "yes, `launch.patch`" if dirty else "no"),
        ("output dir", f"`{run.params.get('output_dir', '?')}`"),
    ]
    params = ", ".join(
        f"`{k}={v}`"
        for k, v in sorted(run.params.items())
        if k not in ("output_dir", "model_dir")
    )
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    return (
        f"# {run.name}\n\n| identity | |\n|---|---|\n{table}\n\n"
        f"Parameters: {params}\n\n## Hypothesis\n\n## Established facts\n"
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--tracking-uri")
    args = parser.parse_args(argv)
    run = mr.load(args.run, args.tracking_uri)
    kdir = mr.find_kdir(run)
    if kdir is None:
        kdir = mr.KNOWLEDGE / "runs" / mr.kdir_name(run)
        kdir.mkdir(parents=True)
        commit, confidence, _ = mr.effective_commit(run)
        patch = (
            mr.git("diff", "HEAD", "--", *mr.CODE_PATHS)
            if run.status == "RUNNING"
            else ""
        )
        if patch:
            (kdir / "launch.patch").write_text(patch + "\n")
        (kdir / "run.md").write_text(
            identity(run, commit, confidence, bool(patch))
        )
        index = mr.KNOWLEDGE / "INDEX.md"
        rel = kdir.relative_to(mr.KNOWLEDGE)
        with index.open("a") as out:
            out.write(
                f"- [{run.name}]({rel}/run.md) — launched {run.start:%Y-%m-%d}\n"
            )
    print(kdir.relative_to(mr.REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
