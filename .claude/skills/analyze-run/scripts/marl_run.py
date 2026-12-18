"""Read a MARLClassification training run from MLflow and from git.

Loading (MLflow, git) is kept apart from the pure readings, which the tests exercise on
synthetic histories.
"""

import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev

REPO = Path(
    subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
)
KNOWLEDGE = REPO / ".claude" / "knowledge"
EXPERIMENT = "MARLClassification"
EVAL_KEYS = ("eval_prec", "eval_recs")
TRAIN_KEYS = ("train_prec", "train_rec", "error", "path_loss", "loss")
CODE_PATHS = ("src", "pyproject.toml")
LATE_COMMIT_MIN = 90


@dataclass
class Run:
    name: str
    run_id: str
    status: str
    start: datetime
    end: datetime | None
    params: dict
    tags: dict
    history: dict = field(default_factory=dict)

    @property
    def short(self):
        return self.name.removeprefix("train_")


def git(*args, repo=REPO):
    res = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True
    )
    return res.stdout.strip()


def _client(tracking_uri=None):
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault(
        "MLFLOW_TRACKING_URI", f"sqlite:///{REPO / 'mlflow.db'}"
    )
    from mlflow.tracking import (  # pylint: disable=import-outside-toplevel
        MlflowClient,
    )

    return MlflowClient(tracking_uri=tracking_uri)


def _when(ms):
    return (
        datetime.fromtimestamp(ms / 1000, tz=timezone.utc).astimezone()
        if ms
        else None
    )


def load(run, tracking_uri=None):
    """`run` is the --run-id given at launch, the MLflow run name, or the MLflow run id."""
    client = _client(tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise SystemExit(
            f"no MLflow experiment {EXPERIMENT!r} at {client.tracking_uri}"
        )
    found = []
    for name in (f"train_{run}", run):
        found = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"attributes.run_name = '{name}'",
            order_by=["attributes.start_time DESC"],
        )
        if found:
            break
    if not found:
        try:
            found = [client.get_run(run)]
        except Exception as error:  # pylint: disable=broad-exception-caught
            raise SystemExit(
                f"no run named train_{run} or {run}, nor run id {run}"
            ) from error
    if len(found) > 1:
        print(
            f"! {len(found)} runs named {found[0].info.run_name}: the latest is read"
        )
    info, data = found[0].info, found[0].data
    loaded = Run(
        name=info.run_name,
        run_id=info.run_id,
        status=info.status,
        start=_when(info.start_time),
        end=_when(info.end_time),
        params=dict(data.params),
        tags=dict(data.tags),
    )
    for key in data.metrics:
        loaded.history[key] = sorted(
            (m.step, m.value, m.timestamp)
            for m in client.get_metric_history(info.run_id, key)
        )
    return loaded


# Pure readings ------------------------------------------------------------------------------


def epochs(history):
    """One row per evaluated epoch: (epoch, step, eval_prec, eval_recs)."""
    prec = history.get("eval_prec", [])
    recs = {step: value for step, value, _ in history.get("eval_recs", [])}
    return [
        (e, step, value, recs.get(step))
        for e, (step, value, _) in enumerate(prec)
    ]


def train_by_epoch(history, keys=TRAIN_KEYS):
    """Mean and sd of each train metric between two evaluations: {epoch: {key: (mean, sd, n)}}."""
    bounds = [step for _, step, _, _ in epochs(history)]
    out = {}
    for epoch, upper in enumerate(bounds):
        lower = bounds[epoch - 1] if epoch else -1
        row = {}
        for key in keys:
            values = [
                v
                for s, v, _ in history.get(key, [])
                if lower < s <= upper and isfinite(v)
            ]
            if values:
                row[key] = (mean(values), pstdev(values), len(values))
        out[epoch] = row
    return out


def signals(history):
    """Automatic flags, each a lead to read, never a verdict."""
    rows = epochs(history)
    found = []
    if not rows:
        return [
            "no evaluation logged yet: the run has not finished its first epoch"
        ]
    best = max(rows, key=lambda r: r[2])
    last = rows[-1]
    if best[0] < last[0] - 1 and last[2] < best[2] - 0.01:
        found.append(
            f"eval_prec peaked at epoch {best[0]} ({best[2]:.3f}) and ends at {last[2]:.3f}: "
            "read the checkpoint of the peak, not the last one"
        )
    train = (
        train_by_epoch(history, ("train_prec",))
        .get(last[0], {})
        .get("train_prec")
    )
    if train and train[0] - last[2] > 0.10:
        found.append(
            f"train_prec {train[0]:.3f} vs eval_prec {last[2]:.3f} at epoch {last[0]}: "
            "gap > 10 points (train_prec is a windowed in-sample mean)"
        )
    for key, points in history.items():
        if not all(isfinite(v) for _, v, _ in points):
            found.append(f"{key} has non-finite values")
    if len(rows) >= 4:
        tail = [r[2] for r in rows[-3:]]
        if max(tail) - min(tail) < 0.005:
            found.append(
                f"eval_prec flat over the last 3 epochs ({min(tail):.3f}–{max(tail):.3f})"
            )
    return found


def param_diff(
    params_a, params_b, ignore=("output_dir", "model_dir", "run_id")
):
    keys = sorted(set(params_a) | set(params_b))
    return {
        k: (params_a.get(k), params_b.get(k))
        for k in keys
        if k not in ignore and params_a.get(k) != params_b.get(k)
    }


def _trivial(line):
    body = line[1:].strip()
    return not body or body.startswith("#")


def substantive_diff(a, b, paths=CODE_PATHS, repo=REPO):
    """Files whose code differs between two commits, comments and whitespace ignored."""
    out = git(
        "diff",
        "-w",
        "--ignore-blank-lines",
        "-U0",
        "--no-color",
        a,
        b,
        "--",
        *paths,
        repo=repo,
    )
    files, current = {}, None
    for line in out.splitlines():
        if line.startswith("diff --git"):
            current = line.split(" b/", 1)[1]
            files[current] = [0, 0]
        elif current is None or line.startswith(("+++", "---")):
            continue
        elif line.startswith("+") and not _trivial(line):
            files[current][0] += 1
        elif line.startswith("-") and not _trivial(line):
            files[current][1] += 1
    return {f: c for f, c in files.items() if c[0] or c[1]}


def commit_at(when, repo=REPO):
    return git(
        "rev-list", "-1", f"--before={when.isoformat()}", "HEAD", repo=repo
    )


def effective_commit(run, repo=REPO):
    """(commit, confidence, late commits): MLflow's git tag first, else the last commit before
    launch; commits ≤ LATE_COMMIT_MIN min after launch may hold the run's code.
    """
    tagged = run.tags.get("mlflow.source.git.commit")
    base = tagged or commit_at(run.start, repo)
    late = git(
        "log",
        "--format=%h|%cI|%s",
        f"--since=@{run.start.timestamp():.0f}",
        f"--until=@{run.start.timestamp() + LATE_COMMIT_MIN * 60:.0f}",
        "HEAD",
        "--",
        *CODE_PATHS,
        repo=repo,
    )
    late = [line.split("|", 2) for line in late.splitlines()]
    confidence = "mlflow tag" if tagged else "last commit before launch"
    if late:
        confidence += f"; {len(late)} commit(s) on src within {LATE_COMMIT_MIN} min after launch"
    return base, confidence, late


def kdir_name(run):
    return f"{run.start.strftime('%Y-%m-%d-%H-%M-%S')}_{run.name}"


def find_kdir(run):
    hits = sorted((KNOWLEDGE / "runs").glob(f"*_{run.name}"))
    return hits[-1] if hits else None
