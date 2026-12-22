# train_resisc45_2

| identity | |
|---|---|
| run | `train_resisc45_2` (MLflow `0301428aae954a1699be285538690ee0`) |
| launched | 2026-12-21 10:29:23 +0100 |
| host | the-machine |
| status at capture | FINISHED |
| commit at launch | `5e00f8e6` (mlflow tag) |
| uncommitted at capture | no |
| output dir | `./out/train_resisc45_final_2` |

Parameters: `actions=[[8, 0], [-8, 0], [0, 8], [0, -8], [0, 0]]`, `batch_size=8`, `cuda=True`, `device=cuda`, `ft_extr_str=resisc45`, `gamma=0.99`, `hidden_size_action=512`, `hidden_size_belief=512`, `hidden_size_linear_action=758`, `hidden_size_linear_belief=768`, `hidden_size_msg=64`, `hidden_size_msg_output=96`, `hidden_size_state=16`, `img_size=256`, `learning_rate=0.001`, `nb_agent=16`, `nb_class=45`, `nb_epoch=50`, `resources_dir=./resources`, `run_id=resisc45_2`, `state_dim=2`, `step=16`, `window_size=12`

## Hypothesis

## Established facts
- Finished 50/50 epochs. Best eval_prec 0.822 / eval_recs 0.820 at epoch 48 (step 164 003),
  checkpoint to keep; 0.812 ± 0.006 (mean ± sd) over epochs 40–49. No collapse to a class, no
  lasting overfit (one dip 0.818 → 0.798 over epochs 42–45, recovered); train − eval gap
  +9.7 pts at epoch 49. [analysis.md](analysis.md)
  `ev=5e00f8e6 on=reward,loss,episode,environment,network,dataset,split,hyperparams,eval`
- Moves of 8 px instead of 1 px, same code (`git diff 4416caa7 5e00f8e6 -- src` empty), sole
  parameter changed against `train_resisc45_1`: eval_prec +6.0 to +8.4 pts at every epoch
  recorded from 10 to 49, +6.8 pts on the 40–49 block (0.812 vs 0.744), 11 times the within-run
  sd. One run per condition, random splits differ, between-run noise unmeasured, no test
  verdict. The −8.7 pts of 8 px executed on the 1-px-trained networks (run 1, epoch 47, step 16)
  does not carry over to networks trained at 8 px. [analysis.md](analysis.md)
  `ev=4416caa7 on=reward,loss,episode,environment,network,dataset,split,hyperparams,eval`
- Moves serve at epoch 48: accuracy 0.904 learned vs 0.857 random vs 0.672 static moves, paired
  differences +4.6 ± 0.5 and +23.2 ± 0.7 pts (4 500 images, ≈ 85 % training images, split not
  saved); at 1 px the same sample gave +4.2 and +7.2 pts. The learned policy executes two actions
  only, up `[-8,0]` 47.4 % and left `[0,-8]` 52.6 %, the three others ≤ 6 draws per million: not
  one constant move. Mean displacement 111.7 px of 128 (12.7 % of the moves refused at a border);
  no gain after step 10 of the episode; critic R² 0.17. What selects up or left is not measured.
  [move_ablation.md](move_ablation.md)
  `ev=5e00f8e6 on=episode,environment,network,reward,loss,instrument`
