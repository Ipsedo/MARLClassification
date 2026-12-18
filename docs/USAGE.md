# Usage

## Install

Requires Python ≥ 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Ipsedo/MARLClassification.git
cd MARLClassification
uv sync
```

The download scripts use the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) (`uv sync`
installs it in the dev group, it needs a Kaggle API token), `wget`, `unzip`, `unrar`.

## Command line

```bash
uv run python -m marl_classification --run-id <id> [-a N] [--step T] [--cuda] {train,test,infer} [mode options]
```

Global options come before the mode; `test` and `infer` need the `-a` and `--step` of the
training run: `marl.json` does not record them.

| option | default | description |
|---|---|---|
| `--run-id` | required | MLflow run name `train_<id>` (`train` only; required by every mode) |
| `-a`, `--agents` | `3` | number of agents $N$ |
| `--step` | `7` | steps per episode $T$ |
| `--cuda` | off | run on CUDA |

## Train

```bash
uv run python -m marl_classification --run-id mnist_1 -a 3 --step 5 --cuda \
    train --ft-extr mnist --res-folder ./resources --nb-class 10 \
    --action "[[1,0],[-1,0],[0,1],[0,-1]]" --f 6 -o ./out/mnist_1
```

| option | default | description |
|---|---|---|
| `--ft-extr` | `mnist` | dataset and its CNN: `aid`, `kneemri`, `mnist`, `resisc45`, `skin_cancer`, `worldstrat` |
| `--res-folder` | `src/resources` | folder holding `downloaded/` (layouts below); pass `./resources` from a source checkout |
| `--nb-class` | `10` | number of classes $M$; must match the dataset |
| `--img-size` | `28` | logged only; the image size is read from the tensors |
| `-d`, `--dim` | `2` | position dimension $d$: 2 for images, 3 for volumes (`kneemri`) |
| `--action` | `[[1, 0], [-1, 0], [0, 1], [0, -1]]` | action set: list of integer displacements of length $d$, written without spaces; the default, with spaces, is rejected by the parser, so pass it explicitly |
| `--f` | `7` | window side $f$, in pixels |
| `--nb` | `64` | belief LSTM size $n_b$ |
| `--na` | `16` | action LSTM size $n_a$ |
| `--nm` | `16` | message size $n_m$ |
| `--nmo` | `24` | decoded message size $n_{mo}$ |
| `--nd` | `4` | position features $n_d$ |
| `--nlb` | `128` | hidden size of the prediction head $n_{lb}$ |
| `--nla` | `128` | hidden size of the policy and value heads $n_{la}$ |
| `-o`, `--output-dir` | required | outputs, created if needed |
| `--batch-size` | `8` | images per batch, training and held-out evaluation |
| `--lr`, `--learning-rate` | `1e-3` | Adam learning rate |
| `--gamma` | `0.99` | discount factor $\gamma$ |
| `--nb-epoch` | `10` | epochs |

The dataset is split at random, 85 % training and 15 % held out, at every launch (no seed). Every
epoch trains on the first part, then evaluates the second.

## Test

Evaluates a checkpoint on a folder of images, one sub-folder per class
([`ImageFolder`](https://pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html)),
and prints the confusion matrix, the precision and recall per class and their means. Nothing is
written to `-o` and nothing is logged to MLflow.

```bash
uv run python -m marl_classification --run-id mnist_1 -a 3 --step 5 \
    test --json-path ./out/mnist_1/marl.json \
    --state-dict-path ./out/mnist_1/models/nn_models_epoch_9.pt \
    --dataset-path /data/mnist_test -o ./out/mnist_1_test
```

| option | default | description |
|---|---|---|
| `--json-path` | required | `marl.json` of the training run |
| `--state-dict-path` | required | checkpoint `nn_models_epoch_<e>.pt` |
| `--dataset-path` | required | `ImageFolder` root; its class folders must sort like the training ones |
| `--batch-size` | `8` | images per batch |
| `--img-size` | `28` | unused |
| `-o`, `--output-dir` | required | created if needed |

## Infer

Runs one episode per image and draws the windows the agents visited.

```bash
uv run python -m marl_classification --run-id mnist_1 -a 3 --step 5 \
    infer --json-path ./resources/trained_models/mnist/marl.json \
    --state-dict-path ./resources/trained_models/mnist/nn_models_epoch_49.pt \
    --class2idx ./resources/trained_models/mnist/class_to_idx.json \
    --images "/data/digits/**/*.png" -o ./out/mnist_infer
```

| option | default | description |
|---|---|---|
| `--json-path` | required | `marl.json` of the training run |
| `--state-dict-path` | required | checkpoint |
| `--class2idx` | required | `class_to_idx.json` of the training run |
| `--images` | required | image paths or glob patterns (`**` recursive), one or more |
| `-o`, `--output-image-dir` | required | one sub-folder per image, created if needed |

Images are loaded as RGB, without resizing.

## Datasets

Every dataset is read from `<res-folder>/downloaded/`. The scripts of `resources/` download and
extract them there.

| `--ft-extr` | dataset | classes | layout under `downloaded/` | script |
|---|---|---|---|---|
| `mnist` | [MNIST](https://www.kaggle.com/datasets/playlist/mnistzip) PNG, 28 × 28, train and valid merged | 10 | `mnist_png/all_png/<class>/*.png` | `download_mnist.sh` |
| `resisc45` | [NWPU-RESISC45](https://arxiv.org/abs/1703.00121), 256 × 256 | 45 | `NWPU-RESISC45/<class>/*` | `download_resisc45_helper.sh` (manual download of the `.rar`) |
| `aid` | [AID](https://www.kaggle.com/datasets/jiayuanchengala/aid-scene-classification-datasets), 600 × 600 | 30 | `AID/<class>/*` | `download_AID.sh` |
| `worldstrat` | [WorldStrat](https://zenodo.org/record/6810792) high-resolution RGB, class = `IPCC Class` of `metadata.csv` | 7 | `WorldStrat/metadata.csv`, `WorldStrat/<id>/<id>_rgb.png` | `download_world_strat.sh` |
| `kneemri` | [Knee MRI](https://www.kaggle.com/datasets/sohaibanwaar1203/kneemridataset) volumes, zero-padded to the largest, class = `aclDiagnosis` | 3 | `kneemridataset/metadata.csv`, `kneemridataset/*/*.pck` | `download_knee_mri.sh` |
| `skin_cancer` | skin lesion images ([issue #4](https://github.com/Ipsedo/MARLClassification/issues/4)) | folder count | `skin_cancer/<class>/*` | none |

Images of one batch must share their size: there is no resizing. `kneemri` needs `-d 3` and
actions of length 3. `download_BigEarthNet-S2.sh`, `download_fMoW_rgb.sh`,
`download_kinetics.sh` and `download_modelnet10.sh` fetch datasets that no `--ft-extr` reads.

## Outputs

`train` writes into `-o`:

| file | when | content |
|---|---|---|
| `marl.json` | start | network options (`ModelConfig`), read by `test` and `infer` |
| `class_to_idx.json` | start | class name → index |
| `models/nn_models_epoch_<e>.pt` | each epoch, $e$ from 0 | `ModelsWrapper` state dict |
| `confusion_matrix_epoch_<e>_eval.png` | each epoch | held-out confusion matrix, rows normalised |
| `pred_original.png`, `pred_step_<t>.png`, `animated_gif.gif` | end | one episode on a random held-out image |

`infer` writes into `<output-image-dir>/<image file name>/`: `info.txt` (image, `marl.json` and
checkpoint paths), `pred_original.png`, `pred_step_<t>.png` (windows visited up to step $t$, the
vote's class and probability) and `animated_gif.gif`.

## Tracking

`train` logs to the MLflow experiment `MARLClassification`, run `train_<run-id>`, in the default
tracking store (`mlflow.db` in the working directory) unless `MLFLOW_TRACKING_URI` is set.
Parameters: every option of `train`, `output_dir`, `model_dir`, `device`.

| metric | step | description |
|---|---|---|
| `loss` | every 100 batches | total loss of the batch |
| `error` | every 100 batches | cross-entropy of the agents' vote, mean over steps |
| `path_loss` | every 100 batches | policy-gradient term |
| `train_prec`, `train_rec` | every 100 batches | macro precision and recall of the last step's vote, over the last 64 batches |
| `eval_prec`, `eval_recs` | end of each epoch | macro precision and recall of the last step's vote on the held-out 15 % |

The step is the number of batches seen. The value loss is shown in the progress bar, not logged.
Definitions: [`marl_formulation.md`](marl_formulation.md).

## Checks

```bash
uv run pre-commit install
uv run pre-commit run --all-files   # black, isort, pycln, mypy, pylint, pytest
```
