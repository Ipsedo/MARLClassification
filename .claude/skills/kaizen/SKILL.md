---
name: kaizen
description: Trigger word « kaizen ». Any work on the harness itself — a rule, a skill, an agent, a hook — « mets ça dans le harnais », « améliore le harnais », « crée un skill », « pourquoi tu n'as pas suivi la règle ».
---

# Kaizen — the harness improves in its own session

## Doctrine

- Kaizen is a session the developer opens, not an edit made mid-task: in flow, a correction fixes
  the work and the task goes on.
- Feedback lands at the lowest layer that absorbs it: the know-how first, the doctrine when the
  know-how could not, the philosophy only when the understanding of the activity changed.
- A fix shaped like the incident is tampering (Deming): a few whys (Ohno) climb from the incident
  to the pull that caused it, and the pull is what gets fixed.
- Reorient before compensating: rename, reshape the flow; a compensation comes last and is called
  one.
- Rework before adding: the fix is an edit or a deletion; a new line shows that no existing home
  fits.
- A fix that contradicts its rationale: one of the two changes, explicitly.
- The harness is not responsible for a misprompt.

## Opening

Everything that went wrong in the scope goes on the table: this session by default, or the scope
the developer names. The misses are grouped by the pull they share; one root, one group, one
round, one fix. A group is named in the session's words, never by the mechanism of its fix. One
number per group; the developer answers with the numbers, the rest is dropped on purpose.

A miss is the harness's when a loaded line pulled toward it or failed to pull against it. It is
the request's when the words asked for it and nothing loaded could have told: those go in their
own group, dropped by default.

A rule the developer states (« mets ça dans le harnais ») is a round of its own, opened at once.

## Round

One group per turn. Read `.claude/philosophy/README.md`, then the rationale files of the harness
files the group touches, whole, before the edit.

The turn holds:
1. the moment in plain words, the developer's own words quoted, why it is an issue;
2. the attractors: each loaded line that pulled, by its words, where it sits, how it pulled, the
   doctrine among them;
3. the verdict, from the triage below;
4. the lines that change, as a diff;
5. the same pull elsewhere in the harness.

```
 know-how followed, went wrong      ──▶ rewrite the know-how
 several pulls on the same moment   ──▶ what loads together, where each line sits
 doctrine not complied with         ──▶ the step pulling against it, or the maxim's place
 doctrine complied with, unfit      ──▶ rewrite the doctrine, up to its rationale
```

The developer decides; the edit lands before the next group, then its commit is asked. A line is
tested against the cases it was right about: a fix that would now miss them is the pendulum. A
change to a gate, to the developer's authority or to what counts as free work is itself a
question to the developer.

When what the edit governs can be produced on demand (a chat answer, a report), a fresh sub-agent
receives a real case from the session and the edited element alone; the developer validates the
expected output once.

## Where a line lives

| it applies… | home | loaded |
|---|---|---|
| to every task | `CLAUDE.md` (postures, gates) or an unscoped file of `.claude/rules/` | always |
| when touching some files | a file of `.claude/rules/` with `paths:` | on those files |
| inside one procedure | that skill's body | when the skill triggers |
| the skill did not trigger | its `description`: the situation in the session's words, the developer's literal phrasing | every prompt |
| to one bounded step in a fresh context | `.claude/agents/<name>.md` | at dispatch |
| mechanically, without judgement | a hook or a script (settings through skill `update-config`) | outside the model |
| as the reason of a prescription | `.claude/philosophy/<name>.md` | at kaizen |

A fact about a run, a decision of the developer, a fact about the product or the machine is not
harness text: rule `documents`, § Where it goes.

## Writing an element

- Shape: the doctrine, a few maxims that hold in every case, identifiable at the top; the
  know-how after it, what usually works and what it is for; a footer `Rationale: φ<name>`. A line
  that carries a condition or a step is know-how.
- Held goes unsaid: what the model, Claude Code's docs or the loaded context already hold is not
  written; what departs from the default is.
- One home per fact, pointers elsewhere. A rule holds one concept, so a fix reads and edits one
  file; a rule that needs explaining to apply is a skill.
- Named after the concept, never after the symptom it was written against.
- The ruling only: no date, no quote, no story of the incident; those go in the commit message.
- A behaviour is named to push away from it only when the model goes to it unprompted, and then by
  its own pejorative name.
- An example only where the line is ambiguous without one: the line first, the illustration
  after, anonymous.
- An agent is one step's context: the facts and skills that step needs; its definition says what
  it brings back.
- English, the field's own terms; the developer's trigger phrases stay French in descriptions.

Rationale: φkaizen, φthree-layer-harness, φattractors, φsystems-of-compensations, φcontext-economics
