---
name: knowledge-audit
description: The archive's procedure — search what was tried or measured, check that a piece of evidence still holds in the current code, tag a new fact. Run by agent `archivist`; in session when writing a `run.md` fact or a `docs/decisions.md` row that establishes, refutes or rules out something, and for « vérifie les preuves », « la preuve tient-elle encore », « est-ce encore vrai ».
---

# Knowledge audit — the archive, and evidence the code has since changed

## Doctrine

- Everything tried is traced, refutations included; a trace binds only while its premises hold.
- The archive is queried, never browsed: a question in, a few lines out.
- Stale is a reason to triage, not a verdict.

**Premise** = a code part a piece of evidence was produced under (`premises.md`: name → git
pathspecs). **Stale** = a substantive commit (comments and whitespace ignored) touched a premise
of an entry after its check point.

## Evidence tag

`` `ev=<commit|YYYY-MM-DD|YYYY-MM> on=<premise>[,<premise>…] chk=<commit>` ``

- `ev`: the code state the evidence was measured under — the run's commit at launch (`run.md`),
  the evaluation or bench script's commit; several runs ⟹ the oldest; no commit known ⟹ the
  date (resolved to the last commit of that day or month).
- `on`: every premise whose change could change the measurement, the instrument included
  (`eval`, `instrument`) when the evidence is its reading. `ev=none on=owner` is the developer's
  preference or principle, never stale.
- `chk`: the last commit the entry was triaged against; absent = `ev`. Set by `--mark` only.
- Place: `docs/decisions.md` last column `evidence`; `run.md` at the end of the fact's bullet.
- Carried by every new `decisions.md` row and every `run.md` fact that refutes, establishes or
  rules out a cause, hypothesis or lever. A premise missing from `premises.md` gets its row.

## Search

`S=.claude/skills/knowledge-audit/scripts`, all under 2 s, free.

| need | command |
|---|---|
| lines with all terms (case-insensitive) | `.venv/bin/python $S/kb_query.py message reward` |
| one run: its folder and the lines naming it elsewhere | `… kb_query.py --run mnist_3 [terms]` |
| which files talk about it | `… kb_query.py window size --files` |
| tagged entries on a premise | `… kb_query.py --on reward` |
| decisions by status | `… kb_query.py --status refused [terms]` |
| code that existed and left | `git log --oneline -S'<symbol>' -- src tests`, `git log --oneline -i --grep='<term>'` |

Per symptom or lead: the `*root_cause*`, `*_cause*` and timeline notes of every run back to the
last change of the piece in question, the last chain section first.

## Stale check

1. `.venv/bin/python $S/stale_evidence.py [--entry TEXT] [--all]` (under 15 s, free: reads git).
   Per stale entry: id (`path:line`), premises, commits with files and the premise each hits.
   `!` lines: unknown premise (fix the tag or `premises.md`), path absent at the check point
   (renamed: check the old name by hand).
2. Triage each stale entry against the mechanism of its evidence: the entry, its source (run
   note, evaluation report), `git show <commit> -- <file>` of the listed commits.
   - **intact**: the change does not reach what was measured (another network, another term, a
     refactor, an instrument output added) ⟹ `$S/stale_evidence.py --mark <path:line>`.
   - **weakened**: a premise the evidence relies on changed; the conclusion may survive.
   - **void**: the measured mechanism no longer exists or changed where the conclusion rests.

## Audit on the developer's request

In session, after the triage: one figure (entries → the commit that moved the premise → verdict),
then per weakened or void entry one line: what changed, which fast evaluator would re-measure it,
its cost. `AskUserQuestion` multiSelect « marquer vérifiées » over them. Re-opening a decision is
the developer's, said in the chat; unanswered entries stay stale. Then ask the commit of the `chk`
updates.

Rationale: φexperiment-memory, φstrong-inference
