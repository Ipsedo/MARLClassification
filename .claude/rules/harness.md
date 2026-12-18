---
paths:
  - ".claude/**"
  - "CLAUDE.md"
---

# Harness files

Rework before adding: the default change is an edit or a deletion of existing text.

- A harness file is written as skill `kaizen` § Writing an element says.
- An edit under `.claude/skills/*/scripts/` or `*/tests/` is followed by
  `.venv/bin/python -m pytest -q .claude/skills` (a few seconds), green before the commit is asked.
- The archive (`.claude/knowledge/`) holds facts about runs, appended by the instrument skills.

Rationale: φthree-layer-harness, φkaizen
