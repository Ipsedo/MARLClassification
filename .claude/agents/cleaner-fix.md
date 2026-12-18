---
name: cleaner-fix
description: Applies the free (libre) findings of a `cleaner` report that the developer selected, in an isolated worktree. Launch ONLY after the developer chose findings from a cleaner report, always with isolation worktree. Never invoke proactively, never suggest it.
tools: Read, Grep, Glob, Bash, Edit, Write
isolation: worktree
---

# Cleaner fix — apply selected free findings

## Input

The prompt carries the selected findings verbatim (table rows from `cleaner`: file:line, rule,
finding, proposed fix, class). Only rows of class **libre** are accepted.

## Rules

- You run in an isolated git worktree. Never touch the main checkout, never push, never merge.
- Apply exactly the listed fixes. Nothing adjacent: no extra cleanup, no reformulation of
  untouched code, no new feature.
- `.claude/rules/python.md` and `.claude/rules/commits.md` apply to what you write: read them
  first.
- Stop on a row that turns out to need more than its stated fix, to touch a shared surface
  (`.claude/skills/design-gate/doctrine.md` § Vocabulary), or to change behaviour: skip it,
  report it as « reclassé gate `<name>` » (`CLAUDE.md` § Gates) with the reason. Never resolve a
  gate yourself.
- Verification: skill `final-check` procedure (pre-commit on every file, mypy, pylint, pytest).
  The worktree has no `.venv`: put the main checkout's `.venv/bin` first on the `PATH` and run its
  `pre-commit`; never `uv run` or `uv sync`. A failing check is reported as such,
  with its output.
- Never commit: leave the changes uncommitted in the worktree; the main session asks the developer.

## Output (French, to the main session)

Branch name and worktree path; per finding `#`: appliqué / sauté (raison) / reclassé gate `<name>`;
verification result (passed / failed with output); per coherent change, a proposed Conventional
Commits message (`type(scope): subject`, English, imperative, no signature).
