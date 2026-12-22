---
name: rl-hypothesis
description: A learning problem of the agents, a cause to find, an idea of a fix to test — eval precision stuck, agents that do not explore the image, a class always confused, a regression after a peak, messages that carry nothing. « pourquoi il n'apprend pas », « quel est le vrai problème », « quelle piste », « comment vérifier que X marche », « teste mon idée », « et si on… », and before any change to reward, network, loss, observation window, message passing, action space, data pipeline or hyperparameter.
---

# Hypothesis, refuting test, held-out data judges

## Doctrine

- Every claim is a hypothesis; it is worth the measurement that could refute it.
- Several rival hypotheses, and the test whose outcome differs between them (Chamberlin, Platt).
- The cheapest loop that can refute goes first.
- A remedy removes the cause: pushed to its limit, the symptom vanishes.
- One variable against a clean reference.
- Only held-out data judges.
- The developer holds the idea of the solution; Claude holds its test. "Refuted" and "nothing
  found" are results, said first.

Vocabulary, loops, instruments, reading discipline: `method.md`, beside this file, read first.

## Finding the cause

1. **Pin the symptom**: numbers, epoch, split, the chance floor ($1/C$ for $C$ classes), the
   reference run at equal epoch. The latest facts come from `analyze-run` and its written output
   when up to date. Every symptom recorded on the agents is listed, not the one at hand alone.
2. **Ask the archivist**, per symptom: where it was already seen, what was measured on it, what
   was varied without moving it. A symptom present on several runs is a circle to name before any
   measurement.
3. **Rival causes**, in one table: each candidate chain, the recorded symptoms it reaches, and the
   measurement whose outcome differs from its rivals'. The boring ones are candidates too: bug,
   metric artefact, code/run mismatch, split noise, data pipeline, a feature extractor that
   already solves the task alone. A cause that reaches every symptom outranks one cause per
   symptom.
4. **Budget**, in chat before the first launch: every launch the plan needs, summed, with its
   clock end time; the verdict that ends the investigation and the budget after which it stops
   undecided; per evaluator, the predicted effect against the standard error of the planned n —
   an evaluator whose predicted effect is under 2 standard errors is resized or replaced.
5. **Run the tests**, cheapest loop first, every free one in the same turn, the rivals side by
   side. A new or patched instrument first returns a known answer on a short case (an untrained
   network as chance reference, a synthetic image, an oracle episode, a placebo); that
   known-answer run is the first item of the launch question, with « stop if not met ».
6. **Report**: per candidate, established / within noise / undecided, with counts. A refuted
   candidate leaves the next ones standing. While no chain has every link measured, the report
   ends on the next measurement of the problem.

## Testing a remedy

The remedy is the developer's: their idea, or the candidate they picked and reworded from
`idea-scout`. Claude carries it as stated.

1. **Ask the archivist** whether it, or something close, was tried: conditions, result, why it was
   dropped, whether that evidence still holds in the current code.
2. **State it whole**: the full formula or structure after the change, what it replaces, what it
   removes. A piece that touches the formulation is drawn where it plugs in, with its gradient
   path.
3. **Removal test** (`method.md`), on every recorded symptom and every population where each is
   observed: limit value, proposed value. One table.
4. **Verdict first.** Passed: the gates below. Failed: « ne supprime pas la cause », with the
   failing cells and what remains at the limit; a remedy that failed is reported, not offered as
   an option of a question. The developer decides what comes next.

| situation | gate |
|---|---|
| the remedy changes the formulation | formulation gate: the detail first, one question per piece |
| it changes a default, an option, a hyperparameter default | behaviour gate |
| it changes a shared surface | skill `design-gate` |
| only a training can decide a remedy that passed its removal test | training gate |
| the test cannot isolate one variable | confound gate; a typed imposition is recorded in the run's `analysis.md` with the attribution lost |

## Ideas on command

The developer asks for ideas (« je sèche », « des idées », « propose des solutions »): dispatch
agent `idea-scout`. Its brief holds the objective (the developer's criteria), every recorded
symptom in the task's words, the facts measured on their mechanism, established and refuted,
each with its figure (asked of the archivist first: facts about the agents and the world, never
about a design), and the rules of the world (actions, glimpse, messages, episode, reward,
dataset); it holds neither the current solution, nor the remedies tried, nor the developer's
belief about the cause: that belief is a hypothesis of its own, tested beside the candidates.
Each candidate it returns then goes to the archivist, then to its removal test (`method.md`) on
existing checkpoints when a script under 1 min can run it. The developer sees one figure per
candidate, with the condition of the brief it lifts, what the archivist found, the failing cells
and the refusals it brushes, picks, and says it in their own words: that statement is the remedy
to test.

## After the answer

- Build the validated pieces, and those only.
- Before a tactical training: the tree differs from the reference by the tested variable only
  (`git diff <reference effective commit> -- src`); name the epochs where the decision rule will
  be read.
- When the run has data: `analyze-run`, then the test set if the rule says so; apply the decision
  rule as written beforehand; the verdict, refutation included, goes into the run's folder with
  its evidence tag (skill `knowledge-audit`).

Rationale: φstrong-inference, φsystems-of-compensations, φtransmission-belt, φexperiment-memory
