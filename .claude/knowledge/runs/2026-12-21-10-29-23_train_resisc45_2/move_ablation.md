# train_resisc45_2 — do the moves serve? (move_ablation, 2026-12-22)

Instrument: `.claude/skills/rl-hypothesis/scripts/move_ablation.py` at `44c1fae` (unchanged since
`4153d47`), checkpoint `nn_models_epoch_48.pt`, 16 agents × 16 steps. Population: 4 500 RESISC45
images, 100 per class, seed 0, the sample used on `train_resisc45_1`; about 85 % are training
images of the run (split not saved), so levels are optimistic and are not `eval_prec`. Differences
are paired per image, starts and initial states identical across conditions. Raw output:
`out/train_resisc45_final_2/move_ablation_epoch_48.json`.

```shell
.venv/bin/python .claude/skills/rl-hypothesis/scripts/move_ablation.py \
  --run-dir out/train_resisc45_final_2 --epoch 48 --data resources/downloaded/NWPU-RESISC45 \
  --nb-agent 16 --step 16 --per-class 100 --seed 0 --conditions learned,random,static
```

57 s of inference on the RTX 3060.

## Accuracy at the last step

| executed moves | accuracy | macro precision | mean L1 displacement (px) | learned − condition (pts) |
|---|---|---|---|---|
| learned | 0.904 | 0.906 | 111.7 | — |
| uniform random | 0.857 | 0.861 | 30.2 | +4.6 ± 0.5 |
| static (no move) | 0.672 | 0.700 | 0 | +23.2 ± 0.7 |

Same sample, `train_resisc45_1` at epoch 47 (1 px): learned 0.810, random 0.768, static 0.738;
learned − random +4.2 ± 0.6, learned − static +7.2 ± 0.6.

## Executed actions under the learned policy

1 152 000 draws (4 500 images × 16 agents × 16 moves), actions as in `marl.json`:

| `[8,0]` | `[-8,0]` (up) | `[0,8]` | `[0,-8]` (left) | `[0,0]` |
|---|---|---|---|---|
| 0.000005 | 0.4737 | 0 | 0.5263 | 0.000001 |

Up and left never cancel, so the L1 displacement is 8 px per executed move: 111.7 px is 13.96
moves of 16, i.e. 12.7 % of the moves are refused at the top or left border.

## Accuracy per step of the episode

| step | 0 | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| learned | 0.533 | 0.736 | 0.796 | 0.846 | 0.878 | 0.889 | 0.904 | 0.905 | 0.903 | 0.904 |
| random | 0.533 | 0.717 | 0.760 | 0.796 | 0.818 | 0.834 | 0.838 | 0.848 | 0.851 | 0.857 |
| static | 0.533 | 0.692 | 0.710 | 0.700 | 0.691 | 0.684 | 0.677 | 0.675 | 0.675 | 0.672 |

## Critic fit (learned condition)

$R^2 = 0.17$ of the training returns; mean absolute error 5.71 against 7.56 for the mean return
per step; returns mean −0.35, sd 11.5, minimum −239.

## Reading

Established on this sample, epoch 48:

- The moves serve: +23.2 ± 0.7 pts over static, three times the +7.2 pts of the 1-px run.
- The policy is not one constant move: two actions, up 47.4 % and left 52.6 %; the opposite
  directions and the stay are never executed (≤ 6 draws per million).
- The learned moves beat uniform random ones by +4.6 ± 0.5 pts, the same margin as at 1 px
  (+4.2 ± 0.6).
- Without moves the 8-px networks are 6.6 pts below the 1-px ones on the same images (0.672 vs
  0.738): they lean more on the moves.
- The learned episode stops gaining at step 10 (0.904, then 0.903–0.906 to step 16); random
  moves still gain at step 16; static loses 3.8 pts after step 2.
- The critic explains 17 % of the return variance (30 % in the 1-px run).

Not measured:

- What picks up or left at a given draw: the step of the episode, the position (a border), the
  image, or chance. `path_loss` ≈ 0 in training suggests probabilities near 0 or 1, i.e. a rule
  on the state rather than a coin; the probability of the executed action is not read here.
- What each of the two directions is worth alone (fixed scans), and why steps 10–16 add nothing.
- Whether a vote over several episodes still gains, as at 1 px.
