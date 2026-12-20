<div align="center">

# MARLClassification

[![CI](https://github.com/Ipsedo/MARLClassification/actions/workflows/ci.yml/badge.svg)](https://github.com/Ipsedo/MARLClassification/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Ipsedo/MARLClassification?label=release)](https://github.com/Ipsedo/MARLClassification/releases)
![Python](https://img.shields.io/badge/python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![uv](https://img.shields.io/badge/packaging-uv-de5fe9)](https://docs.astral.sh/uv/)
[![MLflow](https://img.shields.io/badge/tracking-MLflow-0194e2)](https://mlflow.org/)

</div>

PyTorch implementation of **multi-agent image classification by reinforcement learning**
([Mousavi et al., 2019](https://arxiv.org/abs/1905.04835)): agents that each see only a small
window of the image move it across the image, exchange messages, and vote on the class.
`train` / `test` / `infer` command-line interface, MLflow experiment tracking.

<div align="center">
<img src="https://raw.githubusercontent.com/Ipsedo/MARLClassification/master/resources/trained_models/resisc45/animated_gif.gif" width="480" alt="16 agents exploring a NWPU-RESISC45 image over 16 steps"/>
</div>

## How it works

$N$ agents are placed at random on an image. At each step $t = 0, \dots, T$, agent $i$ observes
the $f \times f$ window at its position $p_i(t)$, reads the mean of the messages the other agents sent
at the previous step, and updates two LSTMs shared by all agents: a belief unit, which emits its
next message and its class logits $q_i(t)$, and an action unit, which gives a policy over
displacements and a value; the $T$ moves happen between the $T+1$ observations. The class is the
argmax of the agents' mean logits at the last step:

$$\hat y = \arg\max_k \frac{1}{N} \sum_{i=1}^{N} q_{i,k}(T)$$

Each agent is rewarded at every step by how much its prediction beats a uniform guess,
$r_i(t) = 1 - \mathrm{CE}(q_i(t), y) / \log M$ with $M$ classes. The policy is trained by
advantage actor-critic, each move credited with the discounted rewards of the predictions made
after it; the vote is trained by a cross-entropy at every step.

## Features

- Any number of agents, steps, window size and action set (integer displacements), from the
  command line.
- Images (2-D) and volumes (3-D); one CNN per dataset, selected by name.
- Communication by the mean of the other agents' messages, belief and action LSTMs, A2C with a
  learned value and per-step rewards.
- Six datasets wired in (MNIST, NWPU-RESISC45, AID, WorldStrat, Knee MRI, skin cancer), with
  download scripts.
- Per-epoch held-out precision, recall and confusion matrix, checkpoints, MLflow tracking; GIFs of
  the agents' trajectories.
- Typed code base (mypy), pylint, pytest and pre-commit, checked in CI.

## Installation

Requires Python ≥ 3.14.

From [PyPI](https://pypi.org/project/marl-classification/), with pip:

```bash
pip install marl-classification
```

or with [uv](https://docs.astral.sh/uv/), as a project dependency or as a standalone CLI:

```bash
uv add marl-classification
uv tool install marl-classification
```

From source, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Ipsedo/MARLClassification.git
cd MARLClassification
uv sync
```

The commands below run from a source checkout (`uv run python -m marl_classification …`); once
installed from PyPI, call `marl-classification …` directly.

## Quick start

### Command line

Download MNIST into `resources/downloaded/` (needs a
[Kaggle API token](https://github.com/Kaggle/kaggle-api)):

```bash
./resources/download_mnist.sh
```

Train 3 agents for 5 steps (global options come before the mode; datasets are read from
`./resources/downloaded/`, `--res-folder` to change it):

```bash
uv run python -m marl_classification --run-id mnist_1 -a 3 --step 5 --cuda \
    train --ft-extr mnist --nb-class 10 \
    --action "[[1,0],[-1,0],[0,1],[0,-1],[0,0]]" --f 6 --nb 80 --na 80 \
    --nm 16 --nmo 24 --nd 8 --nlb 112 --nla 112 \
    --batch-size 32 --lr 1e-3 --nb-epoch 50 -o ./out/mnist_1
```

Run the published MNIST model on your own images and draw the agents' windows:

```bash
uv run python -m marl_classification --run-id mnist_infer -a 3 --step 5 \
    infer --json-path ./resources/trained_models/mnist/marl.json \
    --state-dict-path ./resources/trained_models/mnist/nn_models_epoch_49.pt \
    --class2idx ./resources/trained_models/mnist/class_to_idx.json \
    --images "./my_digits/*.png" -o ./out/mnist_infer
```

Full CLI help:

```bash
uv run python -m marl_classification --help
uv run python -m marl_classification train --help
```

### Python

```python
import torch as th

from marl_classification.config import ModelConfig
from marl_classification.core import EpisodeSampler

config = ModelConfig.load_marl_config("resources/trained_models/mnist/marl.json")
networks, agents, env = config.build_marl(nb_agents=3)
networks.load_state_dict(
    th.load("resources/trained_models/mnist/nn_models_epoch_49.pt", map_location="cpu")
)
networks.eval()

sampler = EpisodeSampler(agents, env, nb_step=5)

x = th.rand(4, 3, 28, 28)  # (batch, channels, height, width)
with th.no_grad():
    output = sampler.run_episode(x)

output.step_preds.shape  # (steps + 1, agents, batch, classes) logits
output.step_pos.shape  # (steps + 1, agents, batch, 2) observed positions
predicted = output.step_preds[-1].mean(dim=0).argmax(dim=-1)  # (batch,)
```

## Datasets

| `--ft-extr` | dataset | classes | download |
|---|---|---|---|
| `mnist` | [MNIST](https://www.kaggle.com/datasets/playlist/mnistzip) | 10 | `resources/download_mnist.sh` |
| `resisc45` | [NWPU-RESISC45](https://arxiv.org/abs/1703.00121) | 45 | `resources/download_resisc45_helper.sh` |
| `aid` | [AID](https://www.kaggle.com/datasets/jiayuanchengala/aid-scene-classification-datasets) | 30 | `resources/download_AID.sh` |
| `worldstrat` | [WorldStrat](https://zenodo.org/record/6810792) | 7 | `resources/download_world_strat.sh` |
| `kneemri` | [Knee MRI](https://www.kaggle.com/datasets/sohaibanwaar1203/kneemridataset) (3-D) | 3 | `resources/download_knee_mri.sh` |
| `skin_cancer` | skin lesions ([issue #4](https://github.com/Ipsedo/MARLClassification/issues/4)) | — | — |

Expected layouts: [`docs/USAGE.md`](https://github.com/Ipsedo/MARLClassification/blob/master/docs/USAGE.md#datasets).

## Results

Published models in [`resources/trained_models/`](https://github.com/Ipsedo/MARLClassification/tree/master/resources/trained_models),
epoch 50 (`nn_models_epoch_49.pt`). Macro precision and recall of the last step's vote: « train »
over the last 64 training batches, « eval » on the held-out 15 % of the random split of that run.
↑ better.

| dataset | agents | steps | window | train precision | train recall | eval precision | eval recall |
|---|---|---|---|---|---|---|---|
| MNIST | 3 | 5 | 6 × 6 | 81.6 % | 81.3 % | 82.4 % | 81.2 % |
| NWPU-RESISC45 | 16 | 16 | 12 × 12 | 71.4 % | 71.8 % | 68.7 % | 67.8 % |
| AID | 16 | 16 | 24 × 24 | 80.9 % | 80.6 % | 73.7 % | 72.5 % |
| WorldStrat | | | 24 × 24 | 65.8 % | 53.9 % | 55.6 % | 55.8 % |

Network sizes of each model: [`docs/neural_architecture.md`](https://github.com/Ipsedo/MARLClassification/blob/master/docs/neural_architecture.md#published-models).

## Documentation

| document | content |
|---|---|
| [`docs/USAGE.md`](https://github.com/Ipsedo/MARLClassification/blob/master/docs/USAGE.md) | every mode, option and default, dataset layouts, output files, logged metrics |
| [`docs/ARCHITECTURE.md`](https://github.com/Ipsedo/MARLClassification/blob/master/docs/ARCHITECTURE.md) | modules, classes, tensor shapes, training and inference flows |
| [`docs/neural_architecture.md`](https://github.com/Ipsedo/MARLClassification/blob/master/docs/neural_architecture.md) | the agent's networks, CNN per dataset, sizes, initialisation |
| [`docs/marl_formulation.md`](https://github.com/Ipsedo/MARLClassification/blob/master/docs/marl_formulation.md) | environment, agent step, vote, reward, loss, deviations from the paper |
| [`docs/decisions.md`](https://github.com/Ipsedo/MARLClassification/blob/master/docs/decisions.md) | register of design decisions |

The notebooks in [`notebooks/`](https://github.com/Ipsedo/MARLClassification/tree/master/notebooks)
read the WorldStrat, BigEarthNet and Kinetics datasets.

## Development

```bash
uv sync
uv run pre-commit install
uv run pre-commit run --all-files   # black, isort, pycln, mypy, pylint, pytest
```

Contributions are welcome — new datasets in particular: one entry in `DATASET_REGISTRY`
(`src/marl_classification/registry.py`), a dataset class and its CNN.

## Reference

[1] [Multi-Agent Image Classification via Reinforcement Learning](https://arxiv.org/abs/1905.04835),
Hossein K. Mousavi, Mohammadreza Nazari, Martin Takáč, Nader Motee — 2019

## License

[MIT](https://github.com/Ipsedo/MARLClassification/blob/master/LICENSE)
