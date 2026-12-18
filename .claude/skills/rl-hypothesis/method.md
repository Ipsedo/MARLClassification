# Experimental method — vocabulary, instruments, reading

Reference of skill `rl-hypothesis` and of the instrument skills (`analyze-run`, `compare-runs`).

## Vocabulary

- **Symptom**: an observed behaviour of a metric (MLflow metric, confusion matrix, an episode's
  trajectory), with its epoch and step.
- **Cause**: a mechanism in the code or in the formulation that produces the symptom, named as a
  causal chain whose every link is measured. Until then it is a **lead** (« piste »), and the
  unmeasured link is named.
- **Hypothesis**: `cause ⟹ symptom`, stated so that a measurement can contradict it.
- **Evaluator**: the measurement that decides a hypothesis or a remedy: metric, population (which
  images, classes, steps, checkpoints), prediction if true, prediction if false, noise floor,
  cost.
- **Fast evaluator**: an evaluator that needs no training.
- **Remedy**: a change that removes the cause, established by the removal test. A change that only
  moves the symptom is a compensation (rule `compensation`).
- **Removal test**: the remedy's fast evaluator, read on every population where the symptom is
  observed, beyond a noise floor written before the reading:
  1. at the **limit value** — the change pushed to its extreme ($\gamma = 1$, a coefficient at 0
     or $\infty$, the window as large as the image, the oracle version of the piece) — the
     symptom is gone;
  2. at the **proposed value**, wherever the evaluator can be computed there, the effect holds.

  The limit failing means the knob is not the cause: the cause is what remains at the limit, and
  the next step is its measurement.
- **Tactical training**: a training launched to decide a remedy, whatever its length (training
  gate).
- **Confound**: two or more differences between the compared conditions: several code changes,
  code and params, another dataset or image size, a redefined metric, uncommitted code, a reused
  output folder (confound gate). The random split differs between every two runs: a gap within
  its noise is no effect.
- **Noise floor**: variability between identical configurations (one seed and one random split
  per run). Unknown until measured: the first comparison that needs it asks for two identical
  runs (training gate) and records the spread of `eval_prec` at equal epoch in the archive.
- **Chance floor**: $1/C$ precision for $C$ classes, and the metric of an untrained network on the
  same split: the reference for "has it learned".
- **Structural effect**: imposed mechanically by the code, established by reading the code.
  Everything else must beat the noise floor.
- **Held-out evaluation**: `eval_prec` / `eval_recs` on the run's own 15 % split, once per
  epoch; it selects the checkpoint, so it is itself optimistic.
- **Test verdict**: `test` subcommand on a fixed test folder the developer names, on the
  checkpoint selected beforehand; recorded in `.claude/knowledge/test_verdicts.md`.
- **Indicator**: a gap on a train metric (`train_prec`, `loss`, `path_loss`, `error`) or on an
  intermediate quantity (glimpse coverage, message variance, per-step precision). Reported as
  « indicateur (entraînement), effet en évaluation non mesuré ».

## The loops, cheapest first

```
 algebra on tensors or histories already logged   seconds     free
 offline reading of MLflow runs, confusion PNGs    < 1 min     free
 inference on a checkpoint (episodes, probes)      minutes     launch gate
 test-set evaluation of a checkpoint               minutes     launch gate
 disposable smoke run (does it run)                minutes     free, scratchpad, never a result
 tactical training                                 hours       training gate, the developer launches
```

A hypothesis is sent to the cheapest loop whose outcome can refute it. A scope limit of a fast
evaluator (one checkpoint, a network not retrained) is stated with its verdict.

## Instruments

- precision per class and per step of the episode: a global mean hides the mechanism;
- glimpse positions over the episode (`visualization.py`): coverage of the image, agents
  overlapping, agents stuck on a border;
- prediction of each agent alone vs the averaged vote: what the messages add;
- message ablation at inference (zeroed, shuffled between agents): whether they carry anything;
- the feature extractor alone on full images, linear probe on its features: the ceiling of the
  glimpse encoder;
- reward and return decomposition per step; the advantage the policy actually receives;
- oracle substitution at inference (a policy replaced by a scripted scan), to bound what a
  perfect version of that piece yields;
- an intervention at inference (reset, clamp, ablation, weight swap) separates two causes named
  beforehand: announced as « diagnostic jetable, pas un remède », with the cause each outcome
  supports;
- trajectory across epoch checkpoints.

Measurement code lives with the skills' scripts (`.claude/skills/*/scripts/`), outside the
trainer, the episode and the network classes.

## Reading discipline

- Compare at equal epoch and equal dataset, image size, number of agents and steps.
- An effect holds over several epochs and at each run's best epoch.
- The code that matters is the code of the run (effective commit).
- Every quantitative statement carries its epoch and step, and the split.
- Artefacts ruled out first: windowed in-sample `train_prec`, a metric redefined between commits,
  a different random split, a reused output folder overwriting checkpoints, the last epoch read
  instead of the best.
- A held-out result is a prediction of the test verdict, stated as such.

Rationale: φstrong-inference, φsystems-of-compensations
