# Experiment memory

**Thesis.** Science requires that everything tried be traced, negative results included; context requires that an abandoned lead not be named where work happens. Both hold when the trace is an archive that is written by the instruments, never loaded, and queried through a sub-agent whose context is thrown away.

## Two rigours in conflict

| rigour | demands | violated by |
|---|---|---|
| of science (φstrong-inference) | every experiment recorded with its conditions and its result | deleting what failed |
| of context (φattractors, φcontext-economics) | nothing in the window that is not for the task at hand | a loaded register of what failed |

A loaded register fails twice: it costs context at every session, and each line "X was tried and dropped" is a pink elephant that proposes X again. Read in sequence, a log also gives superseded choices the same standing as current ones. Deletion fails the other way: the file drawer (Rosenthal). The experiment is repeated, the same dead end is reached by a longer path, and research turns in a circle.

## The archive is an event store

```
 instruments ───── append ─────▶ archive                       never loaded
 (run identity, analysis,        .claude/knowledge/: run folders,
  evaluation, comparison)        comparisons, test verdicts
                                 docs/decisions.md · git history
                                      ▲
 working session ── question ──▶ archivist ── a few lines ──▶ working session
                                 (context discarded)
```

As in event sourcing (Fowler), the log is append-only and is not what the application reads: the working session reads the current state — the code, the rules, the folder of the run in hand. The instruments write the events, so the trace does not depend on anyone remembering to keep it (φthree-layer-harness, a guarantee rather than prose).

## The query

The archive is consulted at two moments, the only ones where its content changes a decision: when a lead is about to be proposed, and when a measurement is about to be launched. The `archivist` reads whatever it needs and returns a few lines:

- where it was tried, and under which conditions;
- the result, and why the lead was dropped;
- whether the premises still hold in the current code.

The last line is what keeps a negative result honest. Evidence is about the system that produced it: once the reward, the episode rule, the input, the data split or the instrument has changed, an old refutation is stale and binds nothing until re-examined. The `comparator` works the same way for run comparisons: many metric histories and diffs go in, a verdict with its confounds comes out.

Because the sub-agent's context dies with it (φcontext-economics), the session receives the answer to its question and none of the neighbouring dead leads.

## Related

- Why a negative result is a result, and what a confound is: φstrong-inference.
- Why the leads are not listed in loaded text: φattractors.
- The firewall that makes the query cheap: φcontext-economics.
- The archive is the one log kept on purpose; everything else is a backlog: φsession-state.
