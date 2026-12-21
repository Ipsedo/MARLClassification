# train_resisc45_1

| identity | |
|---|---|
| run | `train_resisc45_1` (MLflow `767ac3aedc5e4218ba69818857db1b19`) |
| launched | 2026-12-20 11:28:00 +0100 |
| host | the-voyager |
| status at capture | RUNNING |
| commit at launch | `4416caa7` (mlflow tag) |
| uncommitted at capture | no |
| output dir | `./out/resisc45_1` |

Parameters: `actions=[[1, 0], [-1, 0], [0, 1], [0, -1], [0, 0]]`, `batch_size=8`, `cuda=True`, `device=cuda`, `ft_extr_str=resisc45`, `gamma=0.99`, `hidden_size_action=512`, `hidden_size_belief=512`, `hidden_size_linear_action=758`, `hidden_size_linear_belief=768`, `hidden_size_msg=64`, `hidden_size_msg_output=96`, `hidden_size_state=16`, `img_size=256`, `learning_rate=0.001`, `nb_agent=16`, `nb_class=45`, `nb_epoch=50`, `resources_dir=./resources`, `run_id=resisc45_1`, `state_dim=2`, `step=16`, `window_size=12`

## Hypothesis

## Established facts
- Finished 50/50 epochs. Eval precision plateaus at 0.744 ± 0.006 (mean ± sd over epochs 40–49);
  best 0.750 precision / 0.745 recall at epoch 47 (step 160 656), checkpoint to keep. No collapse
  to a class, no overfit (eval never ↓ over ≥ 2 epochs; train − eval gap +6 pts at epoch 49).
  `ev=4416caa7 on=reward,loss,episode,environment,network,dataset,split,hyperparams,eval`
- Moves serve at epoch 47: accuracy 0.810 learned vs 0.768 random vs 0.738 static moves, paired
  differences +4.2 ± 0.6 and +7.2 ± 0.6 pts (4 500 images, ≈ 85 % training images, split not
  saved). The learned policy is one constant action `[-1, 0]` from epoch 10 (frequency 0.997 at
  epoch 10, 1.000 at 20, 35, 47), independent of the image. [move_ablation.md](move_ablation.md)
  `ev=4416caa7 on=episode,environment,network,reward,loss,instrument`
- Of the +7.2 pts of the moves at epoch 47, fixed scans in the three directions the policy never
  executes reach 0.775–0.794 accuracy (static 0.738, learned up-scan 0.810, same 4 500 images):
  ≈ 4.7 pts come from moving, ≈ 2.5 from the learned direction (each other scan 1.6–3.6 pts
  below, ≥ 2.7 SE). [move_ablation.md](move_ablation.md)
  `ev=4416caa7 on=episode,environment,network,reward,loss,instrument`
- Per image, choosing the scan direction gains no more than redrawing the starts of the up-scan
  (oracle over 4 directions 0.928 vs over 4 starts 0.948, −2.1 ± 0.35 pts, epoch 47, 4 500
  images); at epoch 5 the directions lie within 2.2 pts, so up's lead is co-adaptation. The
  critic explains ≈ 30 % of return variance (epochs 5, 47); returns reach −285, the reward being
  unbounded below. [move_ablation.md](move_ablation.md)
  `ev=4416caa7 on=episode,environment,network,reward,loss,instrument`
- Coverage limits the vote at epoch 47: 4 episodes from redrawn starts voting reach 0.879
  accuracy vs 0.810 for one (+6.9 pts, confounded with averaging episode noise); untrained larger
  strides beat 1 px at step 4 (0.790–0.802 vs 0.782) and fall below it by step 16.
  [move_ablation.md](move_ablation.md) `ev=4416caa7 on=episode,environment,network,instrument`
