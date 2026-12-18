---
name: work-plan
description: The developer asks to write down, anchor or resume a piece of work — « écris le plan », « fais un plan », « ancre ça », « écris-moi ça », « je lancerai une nouvelle session », « on a consommé trop de tokens », « applique le plan », « code le plan X », « c'est quoi la suite » — and at the commit of code that a plan describes.
---

# Work plan — the state of a work, outside the conversation

## Doctrine

- The conversation is for thinking; the file is for remembering. Written on the developer's
  request.
- A plan is a backlog: it says what is left. What was done is git's.
- Distilled, not appended, each time control returns to the developer: a session that dies loses
  nothing.
- A plan validates nothing: a piece is validated by the developer's answer to its own gate.
- The plan dies with the work.

## The file

`.claude/plans/YYYY-MM-DD_<kebab-slug>.md`, one per piece of work; `ls .claude/plans/` first, an
existing plan on the same subject is rewritten. A session with nothing but the file can resume.

- **Goal**: what must be true when this file is deleted.
- **Decided**: the developer's answers that bind the work left, each with the gate it answered.
- **Open**: the pieces still to put to the developer, each with its gate and its options.
- **Steps left**: ordered, a marker on the current one; each with the area it touches and how it
  is verified. Public docs to update are steps.
- **Tests**: the evaluators and their decision rule, written before the code exists.

The design is shown to the developer in the chat (rule `answers`); the file keeps the decision.

## Asks

- **Write it**: draft the file, put each open piece through its gate, write the answers in. Then
  ask whether to commit it (`docs(plan): …`) and whether to execute here or stop.
- **Apply it**: read it whole, check every code fact it states against the tree, put the
  remaining open pieces through their gates, then build step by step, the validated pieces only.
  A step that turns out wrong goes back to the developer and the plan is redrawn; it is not
  worked around in the code. Python ends with skill `final-check`, then the plan's tests.
- **What's next**: the current step, said from the first level the developer lacks down to the
  item, one line per level.
- **Hand over to a new session**: the state goes in the file first; the chat gives the one line
  that starts the next session (« applique le plan <slug> »).

## Close

What must outlive the plan goes to its home first (rule `documents`). Report against the goal:
done, deviations, test verdicts, what is not done or not verified. The commit that completes the
work deletes the file; a plan the developer abandons is deleted by a commit of its own.

Rationale: φsession-state, φattractors, φcontext-economics
