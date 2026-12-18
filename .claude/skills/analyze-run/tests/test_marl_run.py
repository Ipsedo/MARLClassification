import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "compare-runs" / "scripts")
)

import compare_runs  # noqa: E402
import marl_run as mr  # noqa: E402


def history(evals, train=()):
    """evals: [(step, prec, recs)]; train: [(step, train_prec, loss)]."""
    return {
        "eval_prec": [(s, p, 0) for s, p, _ in evals],
        "eval_recs": [(s, r, 0) for s, _, r in evals],
        "train_prec": [(s, p, 0) for s, p, _ in train],
        "loss": [(s, l, 0) for s, _, l in train],
    }


def test_epochs_pair_prec_and_recs_by_step():
    h = history([(10, 0.5, 0.4), (20, 0.6, 0.55)])
    assert mr.epochs(h) == [(0, 10, 0.5, 0.4), (1, 20, 0.6, 0.55)]


def test_train_metrics_are_grouped_between_evaluations():
    h = history(
        [(10, 0.5, 0.5), (20, 0.6, 0.6)],
        [(0, 0.1, 2.0), (10, 0.3, 1.0), (15, 0.5, 0.5), (20, 0.7, 0.5)],
    )
    by_epoch = mr.train_by_epoch(h, ("train_prec",))
    assert by_epoch[0]["train_prec"][0] == pytest.approx(0.2)
    assert by_epoch[1]["train_prec"][0] == pytest.approx(0.6)
    assert by_epoch[1]["train_prec"][2] == 2


def test_signals_peak_gap_and_no_eval():
    assert "no evaluation" in mr.signals({})[0]
    h = history(
        [(1, 0.5, 0.5), (2, 0.8, 0.8), (3, 0.6, 0.6), (4, 0.55, 0.55)],
        [(4, 0.9, 0.1)],
    )
    found = " | ".join(mr.signals(h))
    assert "peaked at epoch 1" in found
    assert "gap > 10 points" in found


def test_flat_tail_and_non_finite():
    h = history(
        [(1, 0.3, 0.3), (2, 0.5, 0.5), (3, 0.501, 0.5), (4, 0.502, 0.5)],
        [(4, float("nan"), 0.1)],
    )
    found = " | ".join(mr.signals(h))
    assert "flat over the last 3 epochs" in found
    assert "train_prec has non-finite values" in found


def test_param_diff_ignores_paths():
    a = {"lr": "1e-3", "output_dir": "a", "f": "6"}
    b = {"lr": "1e-4", "output_dir": "b", "f": "6", "gamma": "0.9"}
    assert mr.param_diff(a, b) == {
        "gamma": (None, "0.9"),
        "lr": ("1e-3", "1e-4"),
    }


def test_equal_epoch_stops_at_the_least_advanced_run():
    a = history([(1, 0.5, 0.4), (2, 0.6, 0.5), (3, 0.7, 0.6)])
    b = history([(1, 0.55, 0.45), (2, 0.65, 0.5)])
    table = compare_runs.at_equal_epoch([a, b], ["eval_prec", "eval_recs"])
    assert table["eval_prec"] == [(0, [0.5, 0.55]), (1, [0.6, 0.65])]
    assert compare_runs.best([a, b]) == [(2, 0.7), (1, 0.65)]


def sh(repo, *args):
    return subprocess.run(
        args, cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_substantive_diff_ignores_comments_and_blank_lines(tmp_path):
    sh(tmp_path, "git", "init", "-q")
    sh(tmp_path, "git", "config", "user.email", "t@t")
    sh(tmp_path, "git", "config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("x = 1\n")
    (tmp_path / "src/b.py").write_text("y = 1\n")
    sh(tmp_path, "git", "add", "-A")
    sh(tmp_path, "git", "commit", "-qm", "init")
    first = sh(tmp_path, "git", "rev-parse", "HEAD")
    (tmp_path / "src/a.py").write_text("# the x\n\nx = 1\n")
    (tmp_path / "src/b.py").write_text("y = 2\n")
    sh(tmp_path, "git", "commit", "-qam", "change")
    assert mr.substantive_diff(first, "HEAD", repo=tmp_path) == {
        "src/b.py": [1, 1]
    }


def test_load_reads_a_run_from_an_mlflow_store(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(mr.EXPERIMENT)
    with mlflow.start_run(run_name="train_unit"):
        mlflow.log_params({"lr": 0.001, "nb_epoch": 2})
        for step in (0, 5):
            mlflow.log_metrics(
                {"train_prec": 0.1 * (step + 1), "loss": 1.0}, step=step
            )
        mlflow.log_metrics({"eval_prec": 0.4, "eval_recs": 0.35}, step=5)
    run = mr.load("unit", uri)
    assert run.name == "train_unit" and run.short == "unit"
    assert run.params["nb_epoch"] == "2"
    assert mr.epochs(run.history) == [(0, 5, 0.4, 0.35)]
    assert run.start <= datetime.now(timezone.utc).astimezone()
