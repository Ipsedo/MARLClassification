---
name: analyze-run
description: A training run (MLflow run train_<run-id>, its output folder) must be read — where the run stands, what happened in it, or any question answered from its metric history (a turn, a plateau, a regression). « analyse mnist_3 », « où en est le run », « regarde le run resisc45 », « qu'est-ce qui s'est passé dans ce run », « la précision eval baisse », « regarde à la fin ».
---

# Run analysis

## Doctrine

- Only held-out data judges: train metrics are indicators; « bon / meilleur » is said on
  `eval_prec` / `eval_recs` at equal epoch, and finally on the fixed test set.
- Establish facts, expose options; the developer decides.
- A run is read against its own code: the effective commit, not the working tree.
- All metrics are read together; a signal or a co-movement is a lead, a cause goes through
  `rl-hypothesis`.
- Every number carries its epoch and step.

Vocabulary, noise floor, reading discipline: `.claude/skills/rl-hypothesis/method.md`.

## Input, output

Input: the `--run-id` given at launch (`mnist_3` for MLflow run `train_mnist_3`), the run name, or
the MLflow run id.
Output: `<kdir>/analysis.md`, a short chat summary linking the file.
`<kdir>` = the run's folder of the archive, created and printed by
`.venv/bin/python .claude/skills/analyze-run/scripts/run_identity.py <run>` on the machine that
launched the run, ideally while it runs (the uncommitted diff is only capturable then).

## Numeric summary

From the repo root, `S=.claude/skills/analyze-run/scripts`:

```shell
.venv/bin/python $S/analyze_run.py <run> [--prev <reference_run>] [--json]
```

Reads the MLflow store (`MLFLOW_TRACKING_URI`, default `mlflow.db` at the repo root; else
`--tracking-uri`). Prints: status, epochs evaluated / planned, effective commit (MLflow git tag,
else last commit before launch) and commits on `src` within 90 min after launch, one row per epoch
(`eval_prec`, `eval_recs`, train means between two evaluations), the best epoch, parameter and
code diff (comments and whitespace excluded) against `--prev`, automatic signals.

## The run's code

1. **Effective commit.** Confirm the script's estimate: MLflow params equal the CLI defaults of
   `__main__.py` at that commit (`git show <hash>:<path>`) except the options given; `<kdir>/run.md`
   (identity table, `launch.patch`). Note and git disagreeing is a finding: state it.
2. **Code at the effective commit** for everything the params do not hold: reward and returns
   (`training/functions.py`), losses (`training/trainer.py`), episode (`core/`), networks
   (`networks/`), split and checkpoints (`train.py`), metric definitions (`metrics.py`).
3. **What differs from the previous run**: the real diff of the files the script lists
   (`git diff <from> <to> -- <file>`), not commit messages. Name the change(s) under test.
   Several ⟹ **confounded**: say it, attribute nothing.

## Metrics

| metric | logged | meaning |
|---|---|---|
| `eval_prec`, `eval_recs` | once per epoch, at the trainer's step | macro precision / recall over classes on the run's own 15 % held-out split, last-step prediction averaged over agents |
| `train_prec`, `train_rec` | every 100 steps (`log_interval`) | same, on the training stream, windowed in-sample meter |
| `error` | idem | prediction loss of the vote |
| `path_loss` | idem | policy-gradient loss of the agents' moves |
| `loss` | idem | total: actor (path + error) + critic (smooth L1 on returns) |

Artefacts in the output folder: `confusion_matrix_epoch_<e>_eval.png` per epoch (`Read` it for a
per-class reading), `models/nn_models_epoch_<e>.pt`, `marl.json`, `class_to_idx.json`.

## Interpreting

- Compare at **equal epoch** and equal dataset, batch size and number of agents; steps differ
  when the batch size does.
- Each run draws its own random split (`th.randperm`, no seed): eval metrics of two runs are read
  on different held-out images. Gaps under the noise floor of `method.md` are not effects.
- The checkpoint to keep is the best epoch on `eval_prec`, not the last.
- Regimes to recognise: overfit (train ↑, eval ↓ over ≥ 2 epochs), collapse to a majority class
  (confusion matrix one column), path loss dominating the error, non-finite loss.
- Already measured, refused or ruled out on another run? Sub-agent `archivist`; options hold only
  levers it does not report refused, causes it does not report ruled out.

## Writing `<kdir>/analysis.md`

English, no filler, LaTeX for any formula:

1. **Header**: run, dataset, agents × steps, launch → last epoch, running/finished, effective
   commit (with confidence).
2. **What this run tests**: params + code diff vs the previous run, hypothesis (`run.md`),
   confounded changes, any typed imposition by the developer.
3. **Reading**: per-epoch trajectory, best epoch, key numbers at equal epoch against the
   reference runs named in `run.md`.
4. **Diagnosis**: mechanisms with their evidence; separate established / within noise /
   undecided.
5. **Options** (no decision), each with its fast evaluator, and **markers**: what to watch, at
   which epoch.

A newly established fact updates `<kdir>/run.md` (« Established facts », with its evidence tag,
skill `knowledge-audit`) and the run's line in `.claude/knowledge/INDEX.md`.

Rationale: φstrong-inference, φexperiment-memory, φcontext-economics
