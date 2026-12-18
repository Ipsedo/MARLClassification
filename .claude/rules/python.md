---
paths:
  - "src/**"
  - "tests/**"
  - "notebooks/**"
  - "resources/*.sh"
  - "pyproject.toml"
  - ".pre-commit-config.yaml"
  - ".github/**"
---

# Product code

Find the best design, not the smallest diff. The four invariants of skill `design-gate` hold in
every line: tell, don't ask; constructor injection; no usage leak; minimal signatures.

- A getter, a setter, a flag or one more parameter coming to mind is the moment for skill
  `design-gate`.
- Module boundaries: the dependency order of `CLAUDE.md` § Project, never upward; `networks`
  carries no training-only signal; MLflow is called from the entry points (`train.py`, `eval.py`)
  only, the trainer reports through its injected `MetricLogger`.
- A change to a CLI option or its default, a dataset, a dependency or the install procedure
  updates `README.md` in the same commit.
- Comments: one line, for what the code cannot say (tensor shape, unit, axis) or to title a
  step. A comment a change makes false is deleted.
- Python 3.14, fully typed (`mypy` with `disallow_untyped_defs`). Classes `PascalCase`, functions
  and variables `snake_case`, constants `SCREAMING_CASE`, private members `__name`. Tensor
  shapes are written in the order the code indexes them.
- Formatting is black + isort at line length 79, pycln for imports (a hook formats each edited
  file).
- A logged metric is added through the behaviour gate.
- Python edits end with skill `final-check`.

Rationale: φtransmission-belt, φsystems-of-compensations
