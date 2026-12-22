# train_resisc45_2 — analysis at epoch 49 (finished)

RESISC45, 16 agents × 16 steps, window 12, image 256, batch 8, 3 347 steps per epoch. Launched
2026-12-21 10:29, finished 16:38 (50/50 epochs), host the-machine. Effective commit `5e00f8e6`
(MLflow git tag; high confidence: `marl.json` and the MLflow params agree, output folder holds
only files of this run). The identity was captured after the end of the run: an uncommitted diff
at launch cannot be excluded.

## What this run tests

One parameter against `train_resisc45_1` (commit `4416caa7`): the displacement of every move,
`actions = [[8,0],[-8,0],[0,8],[0,-8],[0,0]]` instead of 1 px. `git diff 4416caa7 5e00f8e6 -- src
tests` is empty: same reward, losses, episode, networks, split code. No hypothesis was recorded
at launch.

Not controlled: the random split and the seed (one unseeded `randperm` per run), the host
(the-voyager for run 1). The noise floor between two identical runs is unmeasured.

Structural reach of one agent that is never blocked, window $f = 12$, $T = 16$ moves of $s$ px
in one direction: area $f\,(f + T s)$, i.e. 336 px² at $s = 1$ and 1 680 px² at $s = 8$. Sixteen
agents without overlap: at most 8.2 % of the 65 536 px of the image at 1 px, 41.0 % at 8 px. A
move that would leave the image is refused and the agent stays in place
(`core/environment.py`, `__transition`).

## Reading

Held-out macro precision / recall on each run's own 15 % split; `train_prec` is the mean of the
logged values of the epoch. Run 1 figures are those of its archive note (its MLflow run is not
in the local store).

| epoch | step | run 2 eval_prec | run 2 eval_recs | run 1 eval_prec | gap (pts) | run 2 train − eval | run 1 train − eval |
|---|---|---|---|---|---|---|---|
| 0 | 3 347 | 0.274 | 0.289 | 0.386 | −11.2 | −0.162 | −0.200 |
| 10 | 36 817 | 0.728 | 0.710 | 0.651 | +7.7 | +0.018 | −0.007 |
| 20 | 70 287 | 0.771 | 0.764 | 0.704 | +6.7 | +0.055 | +0.020 |
| 30 | 103 757 | 0.805 | 0.804 | 0.721 | +8.4 | +0.065 | +0.045 |
| 40 | 137 227 | 0.813 | 0.808 | 0.746 | +6.7 | +0.081 | +0.050 |
| 47 | 160 656 | 0.810 | 0.806 | 0.750 | +6.0 | +0.081 | +0.055 |
| 48 | 164 003 | 0.822 | 0.820 | — | — | +0.076 | — |
| 49 | 167 350 | 0.811 | 0.807 | 0.746 | +6.5 | +0.097 | +0.063 |

eval_prec per block of ten epochs, mean ± sd:

| epochs | run 2 | run 1 | gap (pts) |
|---|---|---|---|
| 20–29 | 0.785 ± 0.013 | 0.714 ± 0.012 | +7.1 |
| 30–39 | 0.806 ± 0.007 | 0.730 ± 0.009 | +7.6 |
| 40–49 | 0.812 ± 0.006 | 0.744 ± 0.006 | +6.8 |

- Best epoch: 48 (step 164 003), eval_prec 0.822 / eval_recs 0.820; checkpoint to keep
  `out/train_resisc45_final_2/models/nn_models_epoch_48.pt`. Run 1's best: 0.750 at epoch 47.
- Run 2 passes run 1's best (0.750) at epoch 15 and stays above it from epoch 16 on.
- Epochs 40–49 lie within 0.798–0.822; eval_recs 0.808 ± 0.007.
- Confusion matrix at epoch 48: diagonal, no column collecting the predictions.
- No non-finite value in any metric.

## Diagnosis

Established (held-out, equal epoch):

- Run 2 is above run 1 by 6.0 to 8.4 pts of eval_prec at every epoch recorded from 10 to 49,
  +6.8 pts on the 40–49 block, +7.2 pts best against best. The gap is 11 times the within-run
  sd of a block (0.006) and above every spread measured so far (episode starts at fixed networks
  ≤ 1.7 pts, single-epoch drops ≤ 2.5 pts). Scope: one run per condition, different random
  splits, between-run noise unmeasured; it predicts the test verdict, it is not one.
- The fast evaluator of run 1 had the opposite sign: 8 px executed on the networks trained at
  1 px gave −8.7 ± 0.7 pts at step 16 (epoch 47, accuracy on 4 500 mostly-training images).
  Trained at 8 px, the stride gains. That fall belonged to networks not trained for the stride,
  not to the stride.
- No collapse to a class. One dip of eval_prec over three epochs, 0.818 → 0.798 from epoch 42
  to 45 with `train_prec` flat (0.900 → 0.897), recovered to the best at epoch 48; the block
  means rise to the end, so no lasting overfit.

Indicators (training, effect in evaluation not measured):

- The train − eval gap is wider than run 1's and still opening: +8.1 pts at epoch 40, +9.7 at
  epoch 49 (run 1: +5.0, +6.3). eval_prec gains +0.6 pts between the last two blocks, `train_prec`
  +1.4 pts between epochs 40 and 49.
- `loss = path_loss + error + critic` (`training/trainer.py`): the critic term, read as
  `loss − error − path_loss`, stays between 5.3 and 5.7 from epoch 10 to 49 while `error` falls
  from 0.84 to 0.43; it is 92 % of the total at epoch 49.
- `path_loss` is ≈ 0 over the whole run (mean absolute value 0.0006 after epoch 10).

Moves of the epoch-48 checkpoint ([move_ablation.md](move_ablation.md), 4 500 images, ≈ 85 %
training images, paired):

- They serve: accuracy 0.904 learned, 0.857 uniform random, 0.672 static; +23.2 ± 0.7 pts over
  static (+7.2 at 1 px), +4.6 ± 0.5 over random (+4.2 at 1 px).
- The policy is two actions, up 47.4 % and left 52.6 %, never the three others: not the single
  constant move of run 1, although `path_loss` is ≈ 0 in both.
- Mean displacement 111.7 px of 128: 12.7 % of the moves are refused at the top or left border.
  The episode stops gaining at step 10.
- Critic $R^2 = 0.17$ of the returns, in line with the flat critic term.

Undecided (leads, the unmeasured link named):

- What selects up or left at a draw: the step, the position (a border), the image, or chance.
  Unmeasured: action frequency per step and per position, probability of the executed action.
- Why steps 10–16 add nothing: blocked agents, or glimpses already seen by another agent.
- Whether coverage still limits the vote, as it did in run 1 (4 episodes 0.879 vs 0.810).
- Whether the wider train − eval gap is the start of a ceiling: needs more epochs or the test
  verdict.

## Options (no decision)

| option | evaluator | cost |
|---|---|---|
| Break the learned moves down: frequency of up / left per step of the episode and per position (interior, top border, left border), probability of the executed action; fixed scans up and left alone | `move_ablation.py` extended, fast (inference) | ≈ 1 min per run of the probe |
| Vote of 4 episodes from redrawn starts on the epoch-48 checkpoint | `move_ablation.py --vote`, fast | ≈ 2 min, launch gate |
| Test verdict of the epoch-48 checkpoint on the fixed test set the developer names, against run 1's epoch 47 (checkpoint on the-voyager) | `test` subcommand | minutes, launch gate |
| Second identical run to measure the between-run noise of eval_prec | spread of the 40–49 block at equal epoch | ≈ 6 h 10 of training, training gate |
| Another stride (12 px = the window, the paper's $f_m$; or 16 px) | eval_prec of the 40–49 block against 0.812 | ≈ 6 h 10 per run, training gate |

Markers for a next run on this configuration: block 40–49 of eval_prec against 0.812 ± 0.006;
the train − eval gap at epochs 40 and 49 against +8.1 and +9.7 pts.
