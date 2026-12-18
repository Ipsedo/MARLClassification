"""List the knowledge entries whose premises changed in the code since their last check.

Usage: stale_evidence.py [--entry TEXT] [--all] [--limit N] [--mark PATH:LINE ...]
"""

import argparse
import fnmatch
import sys
from functools import lru_cache
from pathlib import Path

import kb


def _trivial(line):
    body = line[1:].strip()
    return not body or body.startswith("#")


@lru_cache(maxsize=None)
def _substantive_files(repo, commit, paths):
    out = kb.git(
        repo,
        "show",
        "-w",
        "--ignore-blank-lines",
        "-U0",
        "--no-color",
        "--format=",
        commit,
        "--",
        *paths,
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


def premise_paths(entry, premises):
    unknown = [p for p in entry.premises if p not in premises]
    paths = tuple(
        sorted({path for p in entry.premises for path in premises.get(p, [])})
    )
    return paths, unknown


def changes(repo, entry, premises):
    paths, _ = premise_paths(entry, premises)
    base = kb.resolve(repo, entry.base)
    if not paths or not base:
        return []
    log = kb.git(
        repo,
        "log",
        "--no-merges",
        "--reverse",
        "--format=%h|%cs|%s",
        f"{base}..HEAD",
        "--",
        *paths,
    )
    found = []
    for line in log.splitlines():
        commit, date, subject = line.split("|", 2)
        files = _substantive_files(repo, commit, paths)
        if files:
            found.append(
                {
                    "commit": commit,
                    "date": date,
                    "subject": subject,
                    "files": files,
                }
            )
    return found


def matches(file, pattern):
    return fnmatch.fnmatchcase(file, pattern) or file.startswith(
        pattern.rstrip("/") + "/"
    )


@lru_cache(maxsize=None)
def _tree(repo, commit):
    return kb.git(repo, "ls-tree", "-r", "--name-only", commit).splitlines()


def absent_premises(repo, entry, premises):
    base = kb.resolve(repo, entry.base)
    if not base:
        return []
    tree = _tree(repo, base)
    return [
        p
        for p in entry.premises
        if premises.get(p)
        and not any(matches(f, pat) for f in tree for pat in premises[p])
    ]


def mark(repo, entry_id, head):
    rel, line = entry_id.rsplit(":", 1)
    path = Path(repo) / rel
    lines = path.read_text().splitlines(keepends=True)
    index = int(line) - 1
    match = kb.TAG.search(lines[index])
    if not match:
        raise SystemExit(f"no evidence tag at {entry_id}")
    tag = f"`ev={match['ev']} on={match['on']} chk={head}`"
    lines[index] = (
        lines[index][: match.start()] + tag + lines[index][match.end() :]
    )
    path.write_text("".join(lines))
    return tag


def _premise_of(file, entry, premises):
    hits = [
        p
        for p in entry.premises
        if any(matches(file, pat) for pat in premises.get(p, []))
    ]
    return ",".join(hits)


def report(repo, entries, premises, show_all, limit):
    stale = 0
    for entry in entries:
        if entry.premises == ["owner"]:
            continue
        _, unknown = premise_paths(entry, premises)
        found = changes(repo, entry, premises)
        absent = absent_premises(repo, entry, premises)
        if not found and not unknown and not absent and not show_all:
            continue
        stale += bool(found)
        state = "STALE" if found else "intact"
        print(f"{state} {entry.id}  {entry.title}")
        print(
            f"  on={','.join(entry.premises)}  since {entry.base}  "
            f"({len(found)} substantive commits)"
        )
        if unknown:
            print(f"  ! unknown premise: {', '.join(unknown)}")
        if absent:
            print(
                f"  ! no path of {', '.join(absent)} exists at {entry.base} (renamed? check by hand)"
            )
        for change in found[:limit]:
            files = "; ".join(
                f"{f} +{a} -{d} [{_premise_of(f, entry, premises)}]"
                for f, (a, d) in change["files"].items()
            )
            print(f"  {change['commit']} {change['date']} {change['subject']}")
            print(f"      {files}")
        if len(found) > limit:
            print(f"  … {len(found) - limit} more (--limit)")
    checked = sum(e.premises != ["owner"] for e in entries)
    print(
        f"\n{stale} stale / {checked} entries with evidence "
        f"({len(entries) - checked} owner entries skipped)"
    )
    return stale


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", help="substring of the entry id or title")
    parser.add_argument(
        "--all", action="store_true", help="also print intact entries"
    )
    parser.add_argument(
        "--limit", type=int, default=25, help="commits printed per entry"
    )
    parser.add_argument(
        "--mark",
        nargs="+",
        metavar="PATH:LINE",
        help="set chk to HEAD on these entries (triaged intact or answered)",
    )
    args = parser.parse_args(argv)
    repo = kb.REPO
    if args.mark:
        head = kb.git(repo, "rev-parse", "--short=8", "HEAD")
        for entry_id in args.mark:
            print(f"{entry_id}  {mark(repo, entry_id, head)}")
        return 0
    entries = kb.all_entries(repo)
    if args.entry:
        entries = [
            e
            for e in entries
            if args.entry in e.id or args.entry.lower() in e.title.lower()
        ]
    report(repo, entries, kb.load_premises(), args.all, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
