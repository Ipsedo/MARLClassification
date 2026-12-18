import calendar
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO = Path(
    subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
)
SKILL = Path(__file__).resolve().parents[1]
PREMISES = SKILL / "premises.md"
DECISIONS = "docs/decisions.md"
KNOWLEDGE = ".claude/knowledge"

TAG = re.compile(r"`ev=(?P<ev>\S+) on=(?P<on>\S+)(?: chk=(?P<chk>\S+))?`")
DATE = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")


@dataclass
class Entry:
    path: str
    line: int
    title: str
    ev: str
    premises: list
    chk: str | None

    @property
    def id(self):
        return f"{self.path}:{self.line}"

    @property
    def base(self):
        return self.chk or self.ev


def git(repo, *args):
    res = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True
    )
    return res.stdout.strip()


def load_premises(path=PREMISES):
    premises = {}
    for line in Path(path).read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if (
            len(cells) < 3
            or cells[0] in ("premise", "---")
            or not line.startswith("|")
        ):
            continue
        premises[cells[0]] = re.findall(r"`([^`]+)`", cells[1])
    return premises


def _title(path, text):
    if path.endswith("decisions.md"):
        cells = [c.strip() for c in text.strip().strip("|").split("|")]
        return (
            f"{cells[0]} {cells[1]} [{cells[2]}]" if len(cells) > 2 else text
        )
    return text.lstrip("- ").strip()


def entries_in(repo, rel):
    lines = (Path(repo) / rel).read_text().splitlines()
    entries, head = [], ""
    for number, line in enumerate(lines, 1):
        if line.startswith(("- ", "| ")):
            head = line
        match = TAG.search(line)
        if match:
            entries.append(
                Entry(
                    path=rel,
                    line=number,
                    title=_title(rel, head)[:110],
                    ev=match["ev"],
                    premises=match["on"].split(","),
                    chk=match["chk"],
                )
            )
    return entries


def knowledge_files(repo):
    root = Path(repo) / KNOWLEDGE
    return sorted(str(p.relative_to(repo)) for p in root.rglob("*.md"))


def all_entries(repo=REPO):
    files = [DECISIONS] + [
        f for f in knowledge_files(repo) if f.endswith("/run.md")
    ]
    return [
        e
        for f in files
        if (Path(repo) / f).exists()
        for e in entries_in(repo, f)
    ]


def resolve(repo, ref):
    if DATE.match(ref):
        year, month = int(ref[:4]), int(ref[5:7])
        day = (
            ref
            if len(ref) == 10
            else f"{ref}-{calendar.monthrange(year, month)[1]}"
        )
        return git(repo, "rev-list", "-1", f"--before={day}T23:59:59", "HEAD")
    return git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
