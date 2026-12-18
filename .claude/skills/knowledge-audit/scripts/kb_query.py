"""Search the knowledge base and the decisions register.

Usage: kb_query.py [TERM ...] [--run N] [--on PREMISE] [--status S] [--files] [--limit N]
Terms are case-insensitive substrings, all required on the same line.
"""

import argparse
import re
import sys
from pathlib import Path

import kb


def _run_scope(files, run):
    name = re.compile(rf"(?<![A-Za-z0-9]){re.escape(run)}(?![A-Za-z0-9])")
    folder = re.compile(rf"/runs/[^/]*_(?:train_)?{re.escape(run)}/")
    own = [
        f
        for f in files
        if folder.search(f)
        or ("/comparisons/" in f and name.search(Path(f).name))
    ]
    shared = [
        f for f in files if "/runs/" not in f and "/comparisons/" not in f
    ]
    return own, shared, name


def search(repo, terms, run=None, premise=None, status=None):
    files = [kb.DECISIONS] + kb.knowledge_files(repo)
    own, shared, number = (
        (files, [], None) if run is None else _run_scope(files, run)
    )
    terms = [t.lower() for t in terms]
    hits = []
    for rel in own + shared:
        path = Path(repo) / rel
        if not path.exists():
            continue
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            low = line.lower()
            if not all(t in low for t in terms):
                continue
            if (
                rel in shared
                and number is not None
                and not number.search(line)
            ):
                continue
            tag = kb.TAG.search(line)
            if premise and not (tag and premise in tag["on"].split(",")):
                continue
            if status:
                cells = line.strip().strip("|").split("|")
                if (
                    rel != kb.DECISIONS
                    or len(cells) < 3
                    or status not in cells[2]
                ):
                    continue
            hits.append((rel, line_no, line.strip()))
    return hits


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("terms", nargs="*")
    parser.add_argument(
        "--run", help="run id: its folder + lines naming it elsewhere"
    )
    parser.add_argument(
        "--on",
        dest="premise",
        help="entries whose evidence tag has this premise",
    )
    parser.add_argument(
        "--status", help="decisions rows whose status contains this word"
    )
    parser.add_argument(
        "--files", action="store_true", help="file paths and hit counts only"
    )
    parser.add_argument("--limit", type=int, default=60)
    args = parser.parse_args(argv)
    hits = search(kb.REPO, args.terms, args.run, args.premise, args.status)
    if args.files:
        counts = {}
        for rel, _, _ in hits:
            counts[rel] = counts.get(rel, 0) + 1
        for rel, count in counts.items():
            print(f"{count:4d}  {rel}")
    else:
        for rel, line_no, text in hits[: args.limit]:
            print(f"{rel}:{line_no}: {text[:240]}")
        if len(hits) > args.limit:
            print(f"… {len(hits) - args.limit} more (--limit, --files)")
    print(f"{len(hits)} hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
