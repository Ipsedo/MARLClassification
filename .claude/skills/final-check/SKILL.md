---
name: final-check
description: Final verification of code modifications — pre-commit on every file (whitespace, black, pycln, isort, mypy, pylint, pytest). ALWAYS the last step after modifying Python code, before declaring the work done or committing (« vérifie », « final check », « lance le check », « assure-toi que tout passe »).
---

# Final check

`.pre-commit-config.yaml`, in order, `fail_fast`: whitespace and end-of-file fixers, toml / yaml
checks, black, pycln, isort, then mypy and pylint on `src/marl_classification` and `tests`, then
`pytest tests`. CI (`.github/workflows/ci.yml`) runs pre-commit: formatting, mypy, pylint and pytest.

## 0. Self-review first

The pipeline checks that the code type-checks and passes; it does not check that it is right.
Before running it, re-read the diff against `CLAUDE.md` and `.claude/rules/python.md`:

- no shared surface changed without a validated question (`design-gate` § Self-review: accessors,
  threaded parameters, usage leaks, flags/defaults);
- no comment longer than one line, none that paraphrases or justifies;
- nothing unrequested: no extra option, default, feature, refactor.

## 1. Run

From the repo root (`.venv` absent ⟹ skill `setup-venv` first):

```shell
PATH="$PWD/.venv/bin:$PATH" .venv/bin/pre-commit run --all-files
```

The local hooks (mypy, pylint, pytest) call those executables by name: without `.venv/bin` on
the `PATH` they fail as « not found ». Never `uv run` here: on this machine it may rebuild `.venv`
with another interpreter (skill `setup-venv`).

Untracked files are checked only once staged (`git add -N <file>` for a new file). The fixers
rewrite files in place: a first run that fixes reports « Failed »; their fixes are part of the
change, run again. The hook environments are installed at the first run (network, about a
minute).

## 2. Read failures

- **Fixers, black, pycln, isort**: rewrites, not errors. Run again.
- **mypy / pylint**: a real failure. Read the message, fix the cause; never a `# type: ignore` or
  a `# pylint: disable` to get green unless the developer asks for it.
- **pytest**: a real failure. A test that fails without your change is environmental or
  pre-existing — say so, with its output.

## 3. Done criterion

One full run where every hook reports « Passed ». Otherwise the work is not done: quote the
failing hook's output and say what remains.
