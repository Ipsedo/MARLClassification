---
name: compare-runs
description: Several training runs (MLflow runs train_<run-id>) must be compared, or the effect of a change between runs read from their metrics. « compare mnist_3 mnist_4 », « mnist_4 vs mnist_3 », « est-ce que le changement X a servi », « lequel est le meilleur ».
---

# Run comparison

## Doctrine

- Only held-out data judges: train metrics are indicators.
- A comparison is worth exactly what is known about what differs.
- One variable: more than one difference is a confound, the gap goes to none of them.
- Establish facts, expose options; the developer decides.
- Run by sub-agent `comparator` in a fresh context: the caller receives the verdict and the path
  of the written comparison; the working tables stay here.

Vocabulary (confound, noise floor, structural effect): `.claude/skills/rl-hypothesis/method.md`.

## Input, output

Input: two or more runs, **reference first**, optionally the question asked.
Output: `.claude/knowledge/comparisons/<YYYY-MM-DD>_<run1>_vs_<run2>[_vs_…].md`.

## One up-to-date analysis per run

A run whose `<kdir>/analysis.md` is missing or older than its last epoch (the script reports it)
goes through `analyze-run` first. Then read every `analysis.md`.

## Comparative tables

From the repo root:

```shell
.venv/bin/python .claude/skills/compare-runs/scripts/compare_runs.py <ref> <run2> [<run3> …] [--keys eval_prec,eval_recs,train_prec,loss]
```

Prints: state and effective commit of each run, differing params and code diff excluding comments
between consecutive runs (in the given order), metrics logged by one run only, each key at equal
epoch up to the least advanced run, best `eval_prec` per run.

## Inventory of differences

For each pair:

- **params**: every differing key (agents, steps, window, hidden sizes, lr, batch size, γ…);
- **code**: the real diff between effective commits (`git diff <a> <b> -- <file>`); reward,
  losses, episode, networks first;
- **outside git**: uncommitted code at launch, reused output folder (`<kdir>/run.md`);
- **data**: dataset, image size, and the split, always different between runs;
- **metrics**: a metric whose definition changed between the commits
  (`git log -S'"<name>"' <a>..<b>`) is not comparable as is — say it.

Attribution of a confounded gap needs the isolating control run: a tactical training (training
gate, `CLAUDE.md` § Gates).

## Comparing

- **Equal epoch**; stop at the epoch reached by the least advanced run; flag running runs.
- **Noise floor** (one seed, one random split per run): `method.md`. Require a gap held over
  several epochs, and on the best epoch of each run.
- **Structural vs noise**: an effect mechanically imposed by the code is established by reading
  the code; a precision gap is established only beyond the noise floor.
- `train_prec` is windowed and in-sample: it does not compare across batch sizes or log intervals.
- Already measured or refused on a run outside the comparison? Sub-agent `archivist`.
- The metrics cannot decide and the fixed test set can ⟹ ask to run `test` on the best
  checkpoint of each run (launch gate).

## Writing the comparison

English:

1. **Runs**: state, epochs reached, effective commit.
2. **Differences**: params, code (summary of the real diff), outside git, data, metrics;
   confounds.
3. **Table at equal epoch** of the metrics that answer the question (not every metric).
4. **Trajectories**: best epochs, where each run breaks away.
5. **Verdict** per question: established / within noise / undecided, with numbers.
6. **To decide**: what it would take (epochs to reach, test-set evaluation, control run isolating
   one variable).

Rationale: φstrong-inference, φexperiment-memory, φcontext-economics
