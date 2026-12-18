# Documents

Whatever outlives the turn: harness text, archive notes, plans, public docs, code comments.
Terse, plain, short.

## Where it goes

State goes in the shortest-lived store that outlives it: the conversation a turn, a work file the
work, the repo what the work leaves behind. One home per fact; everything else points to it.

| what | home |
|---|---|
| a fact about a run, a measurement, a refuted hypothesis | its run folder in the archive, with its line in `.claude/knowledge/INDEX.md` |
| a verdict on the fixed test set the developer names | `.claude/knowledge/test_verdicts.md`, with the checkpoint and the dataset |
| a decision of the developer on a lever or a design | one row in `docs/decisions.md` |
| what exists in the product | `README.md` (installation, datasets, CLI, results), in the commit that changes it |
| a pitfall the code cannot show | one line in the public doc read when working there |
| how Claude works | the harness, at kaizen |
| a fact about this machine | memory |

## The ruling, not the minutes

- Rewrite, never amend: the reader sees the result, as from outside a refactoring. « now »,
  « instead of », « no longer » are amendments.
- How a decision was reached, its date, who said what: the commit message. The file holds what is
  true today.
- What is dropped is deleted. An open decision keeps its options: they are its state.
- A line says what is left; what was done is git's. Scaffolding leaves with its purpose: debug
  traces, temporary files, a finished work file.

The archive is the one log kept on purpose: its notes are dated facts, appended, and read through
agent `archivist`.

## For its reader

- Written for the one who reads it cold: the result first, the order chosen for them, not the
  order things were met.
- For an agent, the field's own term; a figure, a table or a list where it carries more than a
  sentence.
- A source being rewritten is closed while drafting: the new text takes its structure from its
  reader, not from the old file.

Rationale: φsession-state, φattractors, φcontext-economics, φexperiment-memory
