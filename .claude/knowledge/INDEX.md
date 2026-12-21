# Knowledge index

One line per run note of this directory, appended by `analyze-run/scripts/run_identity.py`. Test
verdicts: `test_verdicts.md`. A note is a dated fact: reward, losses, split and defaults are read
in the code at the relevant commit, and `docs/decisions.md` prevails on what is refused, removed
or validated.
- [train_resisc45_1](runs/2026-12-20-11-28-00_train_resisc45_1/run.md) — launched 2026-12-20; RESISC45 16 agents × 16 steps, window 12; finished 50/50, best eval_prec 0.750 at epoch 47, plateau 0.744 ± 0.006 over epochs 40–49; policy collapsed to one constant move from epoch 10, moves +7.2 pts over static, direction choice per image worth no more than redrawn starts, critic R² 0.30, vote of 4 episodes 0.879 vs 0.810 (coverage limits) ([analysis](runs/2026-12-20-11-28-00_train_resisc45_1/analysis.md))
