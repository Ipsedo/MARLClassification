# train_resisc45_1 — analysis (2026-12-20 18:25, RUNNING)

| | |
|---|---|
| dataset | NWPU-RESISC45, 45 classes, `img_size=256` |
| agents × steps | 16 × 16, window 12 × 12, batch 8, lr 1e-3, γ 0.99 |
| progress | epochs 0–36 evaluated of 50, step 126 600; ~11.2 min/epoch, end expected ~20:50 |
| effective commit | `4416caa7` (MLflow git tag, nothing uncommitted at capture): high confidence |

## What this run tests

No hypothesis written in `run.md`; no earlier run in the archive. Options given against the CLI
defaults of `4416caa7`: the README's RESISC45 configuration (16 agents, 16 steps, window 12).
Only reference: the published RESISC45 model of the README (eval precision 68.7 %, recall 67.8 %
at epoch 49), trained on older code (before `d59c79f`, which changed the credit of each move) and
another random split. Any gap to it is confounded (code, split, seed): nothing is attributed.

## Reading

| epoch | eval_prec | eval_recs | train_prec | gap train − eval |
|---|---|---|---|---|
| 0 | 0.386 | 0.372 | 0.186 | −0.200 |
| 10 | 0.651 | 0.651 | 0.644 | −0.007 |
| 20 | 0.704 | 0.698 | 0.724 | +0.020 |
| 30 | 0.721 | 0.714 | 0.766 | +0.045 |
| **35** | **0.739** | **0.728** | 0.783 | +0.044 |
| 36 | 0.714 | 0.708 | 0.783 | +0.069 |

- Best checkpoint so far: epoch 35 (step 120 492), `eval_prec` 0.739, `eval_recs` 0.728.
- Eval still rises, slowly: ≈ +0.3 pt/epoch over epochs 20–35 (0.704 → 0.739).
- Epoch 36: −2.5 pts, the largest single-epoch drop of the run (earlier drops ≤ 1.4 pts at
  epochs 16, 21, 26, 32). One epoch, noise floor unmeasured: not an overfit by the definition
  (eval ↓ over ≥ 2 epochs).
- Train − eval gap opens from epoch ~15 and reaches +4.4 pts (epoch 35) / +6.9 pts (epoch 36).
- Confusion matrix epoch 35 (eval): clean diagonal, no collapse to a class. Most visible off-diagonal
  cell, read on the figure (≈ 0.3): `basketball_court` predicted `thermal_power_station`.

## Losses

Means between two evaluations; critic = `loss − error − path_loss`.

| epoch | error | path_loss | critic |
|---|---|---|---|
| 0 | 2.78 | 0.001 | 3.61 |
| 10 | 1.11 | 0.000 | 5.88 |
| 20 | 1.14 | 0.000 | 6.53 |
| 35 | 0.95 | 0.000 | 6.50 |

- `path_loss` ≈ 0 at every epoch: expected by construction, not a sign of a dead policy. With
  standardized advantages $\hat A$ (zero mean over the batch),
  $\mathbb{E}[-\log \pi \cdot \hat A] = -\mathrm{Cov}(\log \pi, \hat A)$, small whatever the
  gradient. The logged value says nothing on whether the moves learn.
- Critic loss rises from 3.6 (epoch 0) to ~6.3 and stays there, while the error falls 2.78 → ~0.9.
  Smooth L1 at 6.3 means a mean absolute error of ≈ 6.8 on returns that are sums of ≤ 16 rewards
  each $\le 1$. Undecided: either the critic does not follow the returns, or the per-agent
  rewards are strongly negative and wide (per-agent cross-entropy, not the vote's). Not measured.

## Diagnosis

- Established: the run learns and has not peaked on eval at epoch 35; no collapse.
- Within noise (floor unmeasured): the epoch-36 drop; the gap to the published 68.7 %.
- Undecided: whether the critic fits the returns; whether the moves contribute (no measurement of
  the policy against random moves).

## Options and markers

- Markers: epochs 37–38 — eval back ≥ 0.72 (36 was noise) or a second drop (start of overfit
  with the widening gap). Keep the best `eval_prec` checkpoint, not epoch 49.
- Critic fit, fast evaluator: load a checkpoint on CPU, a few batches, compare `step_values` to
  `returns` (explained variance, and the error of a constant baseline). Under 1 min, no GPU.
- Contribution of the moves, fast evaluator: eval precision of a checkpoint with the learned
  policy vs uniform random moves, same images.
- Final verdict: `test` subcommand on the fixed test folder the developer names, best checkpoint.
