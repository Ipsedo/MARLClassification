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
- Coverage vs trajectory: see the fixed scans below.

## Fixed scans (epoch 47, same 4 500 images, same seeds)

Each scan executes one action at every step for every agent (`--conditions const<i>`); known
answers met on 90 images: `const1` = `learned` exactly, `const4` = `static` exactly.

| moves executed | accuracy | macro precision | mean L1 displacement (px) | learned − condition |
|---|---|---|---|---|
| learned = up `[-1,0]` | **0.810** | **0.816** | 15.4 | — |
| left `[0,-1]` | 0.794 | 0.800 | 15.5 | +1.6 ± 0.6 pts |
| right `[0,1]` | 0.786 | 0.793 | 15.5 | +2.4 ± 0.6 pts |
| down `[1,0]` | 0.775 | 0.781 | 15.5 | +3.6 ± 0.6 pts |
| uniform random | 0.768 | 0.775 | 4.0 | +4.2 ± 0.6 pts |
| none (static) | 0.738 | 0.749 | 0 | +7.2 ± 0.6 pts |

- Established: a fixed scan the policy never executed, same length and coverage, already gains
  +3.7 to +5.6 pts over static (mean of the three other scans 0.785): most of the gain of the
  moves is seeing more of the image.
- Established: the learned direction beats every other scan by 1.6 to 3.6 pts (≥ 2.7 standard
  errors): the remaining ≈ 2.5 pts are tied to that one direction.
- Undecided: whether that tie is the networks tuned to the only trajectory they were trained on,
  or the upward scan being better on RESISC45 images. Not separated by this measurement.

## Per-image oracle and critic fit (2026-12-21)

Same instrument, same 4 500 images; `#k` redraws start positions and initial states only
(`learned#k` = the same up-scan from other starts). Known answers met on 96 images:
`oracle[learned,const1]` = `learned`; `learned` = `const1` bit for bit. Oracle = an image counts
as right if any member of the group classifies it right.

| epoch 47 | accuracy |
|---|---|
| learned (up-scan) | 0.810 |
| up-scan from 3 other starts (`learned#1..3`) | 0.802, 0.793, 0.810 |
| oracle over 4 directions (up, down, right, left) | 0.928 |
| oracle over 4 starts of the up-scan | **0.948** |

Paired per image: directions − starts −2.1 ± 0.35 pts; directions − learned +11.8 ± 0.5 pts.

| epoch 5 (policy mixed: up 0.27, left 0.60, stay 0.13) | accuracy |
|---|---|
| learned | 0.584 |
| up / left / down / right | 0.580 / 0.584 / 0.574 / 0.562 |
| static | 0.534 |

Critic fit (learned condition; returns as `trainer.py`, γ 0.99):

| epoch | R² | MAE | MAE of a constant per step | return mean | return sd | return min |
|---|---|---|---|---|---|---|
| 5 | 0.28 | 6.75 | 8.77 | −4.4 | 13.3 | −204 |
| 47 | 0.30 | 6.75 | 9.55 | −3.3 | 14.5 | −285 |

- Established: choosing the scan direction per image gains no more than redrawing the starts of
  one scan (oracle 0.928 vs 0.948, −2.1 ± 0.35 pts). The +12 pts of headroom over the learned
  scan is chance spread of the episode, not image-dependent value of the direction.
- Established: at epoch 5 the four directions lie within 2.2 pts (up 0.580, left 0.584); up's
  1.6–3.6 pt lead at epoch 47 grew with training on that single trajectory (co-adaptation), not
  from the images.
- Established: one image's correctness depends heavily on the starts (single episode 0.79–0.81,
  any-of-4 0.948). Whether a vote over several episodes gains is not measured (predictions not
  saved).
- Established: the critic explains ≈ 30 % of return variance at epochs 5 and 47. Returns are
  heavy-tailed below (min −285 against a reward ceiling of 1 per step): the reward
  $(\log C - \mathrm{CE})/\log C$ is unbounded below.
  `ev=4416caa7 on=episode,environment,network,reward,loss,instrument`

## Coverage: vote over episodes, larger strides (2026-12-21)

Same instrument, same 4 500 images, epoch 47. `vote[...]` averages the agent-mean logits of the
last step over episodes from redrawn starts (`#k`): 16 × K agents, each episode blind to the
others. `const1*k` = the up-scan with every displacement × k, a stride never trained on. Known
answers met on 96 images: `const1*1` = `learned`, `const4*8` = `static`, `vote[learned]` and
`vote[learned,learned]` = `learned`.

| condition | accuracy | step 4 | step 8 | mean L1 displacement (px) |
|---|---|---|---|---|
| learned (up-scan, 1 px) | 0.810 | 0.782 | 0.792 | 15.4 |
| vote over 2 episodes | 0.858 | | | |
| vote over 4 episodes | **0.879** | | | |
| up-scan, 2 px | 0.812 | 0.790 | 0.808 | 29.8 |
| up-scan, 4 px | 0.796 | **0.802** | 0.806 | 55.1 |
| up-scan, 8 px | 0.723 | 0.799 | 0.787 | 92.4 |
| static | 0.738 | 0.746 | 0.743 | 0 |

Paired against `learned`: 2 px +0.1 ± 0.5, 4 px −1.4 ± 0.6, 8 px −8.7 ± 0.7 pts; single
episodes from other starts −0.1 to −1.7 pts.

- Established: at fixed networks, 4 episodes voting (4 × the pixels seen) reach 0.879, +6.9 pts
  over one episode. Confounded: the vote also averages the noise of one episode; seeing more and
  averaging are not separated.
- Established: at step 4, every larger stride beats the 1 px scan (0.790–0.802 vs 0.782); at
  step 16, 4 and 8 px fall below it. The networks were trained on 1 px only and agents moving
  8 px up for 16 steps reach the top border (a blocked move leaves the agent in place): the fall
  is not separated into distribution shift and border.
  `ev=4416caa7 on=episode,environment,network,instrument`
