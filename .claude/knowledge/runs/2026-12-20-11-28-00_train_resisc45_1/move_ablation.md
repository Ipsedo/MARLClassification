# train_resisc45_1 — do the moves serve? (2026-12-21)

Instrument: `.claude/skills/rl-hypothesis/scripts/move_ablation.py` (product episode unchanged, only
the executed moves replaced; same start positions, initial states and policy draws per batch).
Known answers met: `learned` reproduces the product episode bit for bit; `static` never moves;
`random` draws each action 20 %; untrained network: accuracy 0.022 = 1/45 in all three conditions.

Population: 4 500 RESISC45 images, 100 per class, class-stratified, seed 0. The run's held-out split
is not saved (unseeded `randperm` in `train.py`): ≈ 85 % of these images are training images, so
levels are optimistic (`train_prec` 0.805 at epoch 47); the contrast between conditions is paired.

## Epoch 47 (step 160 656)

| moves executed | macro precision | accuracy | mean L1 displacement (px) |
|---|---|---|---|
| learned policy | **0.816** | **0.810** | 15.4 |
| uniform random | 0.775 | 0.768 | 4.0 |
| none (static) | 0.749 | 0.738 | 0 |

Paired accuracy differences (mean ± standard error, per image):

| | Δ accuracy |
|---|---|
| learned − random | +4.2 ± 0.6 pts |
| learned − static | +7.2 ± 0.6 pts |
| random − static | +3.0 ± 0.5 pts |

Accuracy per step (vote of the 16 agents at step $t$; step 0 identical by construction):

| step | 0 | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| learned | 0.535 | 0.718 | 0.760 | 0.782 | 0.792 | 0.804 | 0.810 |
| random | 0.535 | 0.715 | 0.757 | 0.768 | 0.766 | 0.765 | 0.768 |
| static | 0.535 | 0.711 | 0.750 | 0.746 | 0.743 | 0.738 | 0.738 |

Static stops gaining after step 2; the learned moves keep gaining to step 16.

## The learned policy is one constant action

Frequency of each executed action under the learned policy, actions as in `marl.json` (180 images,
46 080 draws per epoch):

| epoch | `[1,0]` | `[-1,0]` | `[0,1]` | `[0,-1]` | `[0,0]` |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0.896 | 0.104 |
| 3 | 0 | 0.069 | 0.002 | 0.910 | 0.019 |
| 5 | 0.002 | 0.269 | 0.001 | 0.596 | 0.132 |
| 10 | 0 | 0.997 | 0 | 0 | 0.003 |
| 20, 35, 47 | 0 | 1.000 | 0 | 0 | 0 |

From epoch 10 the policy executes `[-1, 0]` at every step, for every agent and image: a fixed
16-pixel straight scan along the first image axis, independent of what is observed. Hence
$\log \pi(a_t) \approx 0$ on every drawn action, and `path_loss` ≈ 0 from epoch 10 is the trace
of this collapse.

## Reading

- Established: moving serves the vote at epoch 47 (+7.2 ± 0.6 pts over static, paired, mostly
  training images).
- Established: the learned policy is constant from epoch 10; it does not depend on the image.
- Undecided: whether the gain over random comes from coverage (a straight scan sees 336 distinct
  pixels per agent, a random walk fewer) or from the networks being tuned to this one trajectory.
  Fast evaluator: the three other constant scans (`[1,0]`, `[0,1]`, `[0,-1]`) at epoch 47 — equal
  to the learned scan ⟹ coverage; lower ⟹ tuned to the trajectory.
