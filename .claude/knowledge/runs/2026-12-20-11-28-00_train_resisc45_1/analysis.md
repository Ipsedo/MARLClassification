# train_resisc45_1 — analysis (2026-12-21, FINISHED)

| | |
|---|---|
| dataset | NWPU-RESISC45, 45 classes, `img_size=256` |
| agents × steps | 16 × 16, window 12 × 12, batch 8, lr 1e-3, γ 0.99 |
| progress | 50 / 50 epochs, step 167 350; launched 2026-12-20 11:28, ended 20:40; 11.1 min/epoch |
| effective commit | `4416caa7` (MLflow git tag, nothing uncommitted at capture): high confidence |

## What this run tests

No hypothesis written in `run.md`; no earlier run in the archive. Options given against the CLI
defaults of `4416caa7`: the README's RESISC45 configuration (16 agents, 16 steps, window 12).
Only reference: the published RESISC45 model of the README (eval precision 68.7 %, recall 67.8 %
at epoch 49), trained on older code (before `d59c79f`, which changed the credit of each move) and
another random split. Any gap to it is confounded (code, split, seed): nothing is attributed.

## Reading

| epoch | step | eval_prec | eval_recs | train_prec | gap train − eval |
|---|---|---|---|---|---|
| 0 | 3 347 | 0.386 | 0.372 | 0.186 | −0.200 |
| 10 | 36 817 | 0.651 | 0.651 | 0.644 | −0.007 |
| 20 | 70 287 | 0.704 | 0.698 | 0.724 | +0.020 |
| 30 | 103 757 | 0.721 | 0.714 | 0.766 | +0.045 |
| 40 | 137 227 | 0.746 | 0.744 | 0.796 | +0.050 |
| **47** | **160 656** | **0.750** | **0.745** | 0.805 | +0.055 |
| 49 | 167 350 | 0.746 | 0.738 | 0.809 | +0.063 |

Eval precision per block of ten epochs (mean, sd across epochs, range):

| epochs | mean | sd | range |
|---|---|---|---|
| 20–29 | 0.714 | 0.012 | 0.039 |
| 30–39 | 0.730 | 0.009 | 0.030 |
| 40–49 | 0.744 | 0.006 | 0.022 |

- Best checkpoint: epoch 47 (`models/nn_models_epoch_47.pt`), `eval_prec` 0.750, `eval_recs`
  0.745. Epochs 40–49 all lie within 0.728–0.750: a plateau, the best epoch is one draw of it
  and is selected on this split, hence optimistic.
- Gain per block shrinks: +1.6 pt (20s → 30s), +1.4 pt (30s → 40s). Not saturated at epoch 49 by
  this reading, but slow.
- Single-epoch drops: 36 (−2.5 pts), 45 (−1.6 pts), each followed by a return to the plateau.
  Epoch-to-epoch differences over 37–49 have sd 0.011: within-run fluctuation, not the noise
  floor between runs (seed, split), which stays unmeasured.
- No overfit by the definition (eval ↓ over ≥ 2 epochs): the train − eval gap widens to +6 pts
  while eval keeps its level.
- Confusion matrix epoch 47 (eval): clean diagonal, no collapse to a class; the weakest diagonal
  cells read ≈ 0.5.
- Against the README's published model at epoch 49: 0.746 vs 0.687 precision. Confounded (code
  `d59c79f`, split, seed): nothing attributed.

## Losses

Means between two evaluations; critic = `loss − error − path_loss`.

| epoch | error | path_loss | critic |
|---|---|---|---|
| 0 | 2.82 | 0.002 | 3.54 |
| 10 | 1.11 | 0.000 | 5.88 |
| 20 | 1.14 | 0.000 | 6.53 |
| 30 | 0.86 | 0.000 | 6.48 |
| 40 | 0.74 | 0.000 | 6.22 |
| 49 | 0.81 | 0.000 | 6.64 |

- `path_loss` ≈ 0 from epoch 10: the policy has collapsed to one constant action,
  $\log \pi(a_t) \approx 0$ on every draw ([move_ablation.md](move_ablation.md)).
- Critic loss rises from 3.5 (epoch 0) to ~6.2–6.6 and stays there to the end while the error
  falls 2.82 → ~0.8. Smooth L1 at 6.4 means a mean absolute error of ≈ 6.9 on returns that are
  sums of ≤ 16 rewards. Undecided: the critic does not follow the returns, or the per-agent
  returns are wide. Not measured.

## Diagnosis

- Established: the run learns to a plateau of 0.744 ± 0.006 eval precision over epochs 40–49,
  best 0.750 at epoch 47; no collapse, no overfit by the definition.
- Within noise (floor unmeasured): the single-epoch drops (36, 45); the choice of epoch 47 over
  its neighbours; the gap to the published 68.7 %.
- Established ([move_ablation.md](move_ablation.md)): the moves serve the vote, +7.2 ± 0.6 pts
  accuracy over static agents at epoch 47; the learned policy is one constant action (`[-1, 0]`)
  from epoch 10, independent of the image.
- Established ([move_ablation.md](move_ablation.md)): of the +7.2 pts, ≈ 4.7 come from moving at
  all (other fixed scans, never executed by the policy: 0.775–0.794 accuracy vs 0.738 static) and
  ≈ 2.5 from the learned direction (+1.6 to +3.6 pts over each other scan).
- Undecided: whether the critic fits the returns; whether the direction's advantage is the networks
  tuned to their single trajectory or a property of the images.

## Options

- Final verdict: `test` subcommand on the fixed test folder the developer names, checkpoint
  epoch 47 (chosen here, before the test).
- Critic fit, fast evaluator: load a checkpoint on CPU, a few batches, compare `step_values` to
  `returns` (explained variance, and the error of a constant baseline). Under 1 min, no GPU.
- Noise floor: a second identical run (training gate) before any comparison of RESISC45 runs
  under ~2 pts.
