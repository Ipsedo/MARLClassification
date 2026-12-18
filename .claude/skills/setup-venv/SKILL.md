---
name: setup-venv
description: Create or sync the Python virtualenv (.venv) at the repo root with uv. Run when `./.venv/bin/python` is absent, or after a change to the dependencies in pyproject.toml.
---

# Setup venv

Idempotent. From the repo root:

```shell
uv sync --python 3.14
./.venv/bin/python --version
```

- The interpreter is pinned on the command: `.python-version` is ignored by git, and uv otherwise
  picks the newest installed Python (3.15), for which torch has no wheel, deleting the existing
  `.venv` to do so. The same holds for `uv run`: call `./.venv/bin/…` instead.

- `uv sync` installs the project and the `dev` group (pytest, mypy, pylint, pre-commit) from
  `uv.lock`; a dependency is added with `uv add`, never `pip install`.
- Never `source` the activate script (non-interactive shell).
- Datasets are downloaded by `resources/download_*.sh` (README § Installation): a download is
  under the launch gate.
- Report: venv created or synced, Python version.
