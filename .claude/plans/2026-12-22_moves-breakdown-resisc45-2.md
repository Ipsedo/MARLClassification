# Moves of train_resisc45_2 at epoch 48: per step, per border zone, vote

Runs on the-machine: the checkpoint and its output folder `out/train_resisc45_final_2` exist
there only.

## Goal

The archive folder `.claude/knowledge/runs/2026-12-21-10-29-23_train_resisc45_2/` states, with
figures, for the epoch-48 checkpoint at fixed networks:

- why steps 10–16 of the episode add nothing to the accuracy;
- what selects up or left at a draw;
- whether seeing other places still raises a vote over several episodes.

Each is established, within noise or undecided.

## Decided

- Launch gate: the batch below, one launch, on the-machine. Its duration and clock end time are
  said in one line before it starts.
- No second identical training to measure the between-run noise.

## Open

Nothing.

## Steps left

1. ▶ Check the tree and the machine. `git pull --rebase`; `move_ablation.py` holds the `@k`
   suffix and the `per_step` output (commit `32ec009`); `out/train_resisc45_final_2/marl.json`
   has `actions = [[8,0],[-8,0],[0,8],[0,-8],[0,0]]`;
   `models/nn_models_epoch_48.pt` and `resources/downloaded/NWPU-RESISC45` exist; `nvidia-smi`
   shows the GPU free.
2. Launch. About 4 min on the RTX 3060: 19 s per condition at the 3-condition pass, 11
   conditions.

   ```shell
   .venv/bin/python .claude/skills/rl-hypothesis/scripts/move_ablation.py \
     --run-dir out/train_resisc45_final_2 --epoch 48 --data resources/downloaded/NWPU-RESISC45 \
     --nb-agent 16 --step 16 --per-class 100 --seed 0 \
     --conditions 'learned,random,static,const1,const3,learned#1,learned#2,learned#3,learned@1,learned@2,learned@3' \
     --vote 'learned,learned#1' --vote 'learned,learned#1,learned#2,learned#3' \
     --vote 'learned,learned@1' --vote 'learned,learned@1,learned@2,learned@3' \
     --json out/train_resisc45_final_2/move_breakdown_epoch_48.json
   ```

   `const1` is the up scan, `const3` the left scan; `#k` redraws the starts, `@k` keeps them and
   redraws the initial states and the policy's draws.
3. Known answer (Tests, T0). Not met: stop, report the cells that differ, read nothing else.
4. Read T1, T2, T3 with the rules below, applied as written. Answer the developer in the chat.
5. Archive: a dated note `move_breakdown.md` in the run folder (command, population, tables,
   reading), its facts in `run.md` with their evidence tags (skill `knowledge-audit`), the line
   of `.claude/knowledge/INDEX.md`. Verified by `.venv/bin/python -m pytest -q .claude/skills`.
6. Ask the commit (`docs(knowledge): …`); it deletes this file.

## Tests

Population: 4 500 RESISC45 images, 100 per class, seed 0, about 85 % of them training images of
the run. Levels are not `eval_prec`; every reading is an indicator at fixed networks on one
checkpoint, its effect on held-out data not measured.

Noise floor: a paired difference against `learned` is read beyond 2 of its printed standard
errors. A difference between two votes is read beyond 1.3 pts (2 standard errors of an unpaired
difference of two accuracies near 0.90 at n = 4 500).

A move $t$ goes from step $t$ to step $t+1$; `per_step` lists are indexed by move, except
`team_coverage` (by step).

**T0 — known answer.** To 3 decimals, as `move_ablation.md` of the run:

| condition | accuracy | other |
|---|---|---|
| `learned` | 0.904 | `action_freq` up 0.474, left 0.526; `refused_move_share` 0.127 (1 − 111.7 / 128) |
| `random` | 0.857 | |
| `static` | 0.672 | `refused_move_share` 0, `team_coverage` equal at every step |
| `learned@k` | | `team_coverage[0]` equal to that of `learned` |

**T1 — why steps 10–16 add nothing.** An agent that moves 8 px onto unseen ground adds
$8 \times 12 = 96$ px. Per move of `learned`, with $r_t$ = `refused_move_share` and $n_t$ =
`new_px_per_agent`, the 96 px split into refused $96\,r_t$, already seen $96\,(1 - r_t) - n_t$
and new $n_t$. Mean of each share over moves 10–15 and over moves 0–9:

| reading over moves 10–15 | verdict |
|---|---|
| new share ≥ half of its value over moves 0–9 | networks saturated: new ground keeps coming and the accuracy stays at 0.904 |
| new share < a quarter of its value over moves 0–9, refused > already seen | agents blocked at a border |
| new share < a quarter of its value over moves 0–9, already seen > refused | ground already seen |
| otherwise | undecided, the three shares reported |

`random`, which still gains at step 16, is reported beside it with the same split.

**T2 — what selects up or left.**

| reading on `learned` | verdict |
|---|---|
| `policy_draw_prob_share_above_0.99` ≥ 0.9 | a rule on the state; below, a draw |
| in zone `top` left ≥ 0.95 and in zone `left` up ≥ 0.95 | the border selects the direction there |
| share of up differs by more than 0.2 between two moves of `per_step.action_freq` | the step of the episode selects |
| `learned` − `const1` and `learned` − `const3` both within 2 standard errors | mixing the two directions adds nothing over one scan |

The `interior` frequencies are reported as they are.

**T3 — does seeing other places still raise the vote.** With $V_\#$ the accuracy of
`vote[learned,learned#1,learned#2,learned#3]`, $V_@$ that of
`vote[learned,learned@1,learned@2,learned@3]` and $L$ that of `learned`:

| reading | verdict |
|---|---|
| $V_\# - V_@ > 1.3$ pts | coverage still limits: other starts add what averaging does not |
| $\lvert V_\# - V_@ \rvert \le 1.3$ pts | the vote gains by averaging only ($V_@ - L$ reported) |
| `team_coverage` of the `@` vote > 1.2 × the last `team_coverage` of `learned` | same starts are not the same ground: undecided, read on the coverages |

Reference on `train_resisc45_1` at epoch 47, 1 px: 4 episodes from redrawn starts 0.879 against
0.810 for one, averaging not separated. The `team_coverage` of each vote and of one episode is
reported: it is the share of the image seen, never measured on this run.
