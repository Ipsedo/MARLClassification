import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import kb  # noqa: E402
import kb_query  # noqa: E402
import stale_evidence as se  # noqa: E402

PREMISES = {"reward": ["src/reward*"], "network": ["src/net"], "owner": []}
RUN = ".claude/knowledge/runs/2026-12-01-00-00-00_train_mnist_42"


def sh(repo, *args):
    return subprocess.run(
        args, cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def commit(repo, message, files):
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    sh(repo, "git", "add", "-A")
    sh(repo, "git", "commit", "-q", "-m", message)
    return sh(repo, "git", "rev-parse", "--short=8", "HEAD")


@pytest.fixture
def repo(tmp_path):
    sh(tmp_path, "git", "init", "-q")
    sh(tmp_path, "git", "config", "user.email", "t@t")
    sh(tmp_path, "git", "config", "user.name", "t")
    base = commit(
        tmp_path,
        "init",
        {"src/reward.py": "r = 1\n", "src/net/a.py": "a = 1\n"},
    )
    commit(
        tmp_path,
        "docs: tags",
        {
            "docs/decisions.md": (
                "| date | lever | status | words | evidence |\n|---|---|---|---|---|\n"
                f"| 2026-11-01 | miss cost | removed | tried | `ev={base} on=reward` |\n"
                "| 2026-11-02 | cubemap selector | refused | | `ev=none on=owner` |\n"
            ),
            f"{RUN}/run.md": (
                "# train_mnist_42\n\n## Established facts\n\n"
                "- range aliasing refuted: AUC 0.94\n"
                f"  on aligned rows `ev={base} on=network,reward`\n"
            ),
            ".claude/knowledge/INDEX.md": "- [train mnist_42](runs/x/run.md) — range aliasing refuted\n",
        },
    )
    return tmp_path


def entries(repo):
    return {
        e.title.split()[0] if e.path.endswith("decisions.md") else "run": e
        for e in kb.all_entries(repo)
    }


def test_entries_parse_rows_and_multiline_bullets(repo):
    found = entries(repo)
    assert found["2026-11-01"].premises == ["reward"]
    assert found["2026-11-02"].premises == ["owner"]
    assert found["run"].title.startswith("range aliasing refuted")
    assert found["run"].line == 6


def test_comment_only_commit_is_not_a_change(repo):
    commit(
        repo, "style: comment", {"src/reward.py": "# r is the reward\nr = 1\n"}
    )
    assert se.changes(repo, entries(repo)["2026-11-01"], PREMISES) == []


def test_substantive_commit_flags_only_entries_on_that_premise(repo):
    sha = commit(repo, "feat: net", {"src/net/a.py": "a = 2\n"})
    found = entries(repo)
    assert se.changes(repo, found["2026-11-01"], PREMISES) == []
    change = se.changes(repo, found["run"], PREMISES)
    assert [c["commit"] for c in change] == [sha[: len(change[0]["commit"])]]
    assert change[0]["files"] == {"src/net/a.py": [1, 1]}


def test_mark_moves_the_check_point_to_head(repo):
    commit(repo, "feat: reward", {"src/reward.py": "r = 2\n"})
    entry = entries(repo)["2026-11-01"]
    assert len(se.changes(repo, entry, PREMISES)) == 1
    head = sh(repo, "git", "rev-parse", "--short=8", "HEAD")
    se.mark(repo, entry.id, head)
    entry = entries(repo)["2026-11-01"]
    assert entry.chk == head
    assert se.changes(repo, entry, PREMISES) == []


def test_date_evidence_resolves_to_last_commit_of_that_day(repo):
    assert kb.resolve(repo, "2099-12") == sh(repo, "git", "rev-parse", "HEAD")
    assert kb.resolve(repo, "2000-01-15") == ""


def test_unknown_premise_and_owner_entries_in_report(repo, capsys):
    entry = entries(repo)["2026-11-01"]
    entry.premises = ["rewards"]
    se.report(repo, [entry, entries(repo)["2026-11-02"]], PREMISES, False, 5)
    out = capsys.readouterr().out
    assert "unknown premise: rewards" in out
    assert "1 owner entries skipped" in out


def test_premise_with_no_path_at_base_is_reported(repo):
    entry = entries(repo)["2026-11-01"]
    entry.premises = ["reward", "network"]
    premises = {
        "reward": ["src/reward*", "src/later*"],
        "network": ["src/gone"],
    }
    assert se.absent_premises(repo, entry, premises) == ["network"]


def test_premises_table_parses_backticked_paths(tmp_path):
    path = tmp_path / "p.md"
    path.write_text(
        "| premise | paths | covers |\n|---|---|---|\n| reward | `a*` `b` | x |\n"
        "| owner | | y |\n"
    )
    assert kb.load_premises(path) == {"reward": ["a*", "b"], "owner": []}


def test_real_premises_cover_every_tag_in_use():
    premises = kb.load_premises()
    used = {p for e in kb.all_entries() for p in e.premises}
    assert used <= set(premises)


def test_query_terms_run_premise_and_status(repo):
    hits = kb_query.search(repo, ["aliasing"])
    assert {h[0] for h in hits} == {
        f"{RUN}/run.md",
        ".claude/knowledge/INDEX.md",
    }
    assert {
        h[0] for h in kb_query.search(repo, ["aliasing"], run="mnist_42")
    } == {f"{RUN}/run.md", ".claude/knowledge/INDEX.md"}
    assert {
        h[0] for h in kb_query.search(repo, ["refuted"], run="mnist_4")
    } == set()
    assert kb_query.search(repo, [], run="mnist_7") == []
    assert [h[1] for h in kb_query.search(repo, [], premise="network")] == [6]
    assert [
        h[2].split("|")[2].strip()
        for h in kb_query.search(repo, [], status="refused")
    ] == ["cubemap selector"]
