# Neural architecture

`ModelsWrapper` (`networks/models.py`) holds every network of an agent; the $N$ agents share it.
One call computes one step for all agents at once, the agent axis folded into the batch. What the
step computes and how it is trained: [`marl_formulation.md`](marl_formulation.md).

Sizes below are the defaults of [`USAGE.md`](USAGE.md#train) with `--ft-extr mnist`: window
$f = 7$, CNN output 64. $N_a$ is the number of agents, $N_b$ the batch size, $|\mathcal{A}|$ the
number of actions, $M$ the number of classes.

## One step

```mermaid
flowchart TB
    O["window o<br/>(N_a, N_b, 1, 7, 7)"] --> CNN["CNN of the dataset<br/>64"]
    P["position / image size<br/>2"] --> POS["position network<br/>Linear 2 → 4 · LN · SiLU"]
    MSG["messages of step t<br/>(N_a, N_b, 16)"] --> AGG["mean over the other agents<br/>16"]
    AGG --> DEC["message decoder<br/>16 → 32 → 24"]
    CNN --> U["u = concat<br/>64 + 24 + 4 = 92"]
    DEC --> U
    POS --> U
    U --> LB["belief LSTMCell<br/>92 → h, c (64)"]
    U --> LA["action LSTMCell<br/>92 → ĥ, ĉ (16)"]
    LB --> PRED["prediction head<br/>64 → 128 → M logits"]
    LB --> SEND["message encoder<br/>64 → 32 → 16<br/>read at step t+1"]
    LA --> POL["policy head<br/>16 → 128 → |A| · softmax"]
    LA --> CRI["value head<br/>16 → 128 → 1"]
```

| network | class | layers | option |
|---|---|---|---|
| CNN | `VisionCnnModule` (per dataset, below) | per stage: Conv $3^d$, stride 2, pad 1 · GroupNorm · SiLU; then flatten | `--f`, `--ft-extr` |
| position | `StateToFeatures` | Linear $d \to n_d$ · LayerNorm · SiLU | `-d`, `--nd` |
| message decoder | `MessageReceiver` | Linear $n_m \to 2n_m$ · LN · SiLU · Linear $2n_m \to n_{mo}$ · LN · SiLU | `--nm`, `--nmo` |
| belief unit | `LSTMCellWrapper` | `LSTMCell` $F + n_{mo} + n_d \to n_b$ | `--nb` |
| action unit | `LSTMCellWrapper` | `LSTMCell` $F + n_{mo} + n_d \to n_a$ | `--na` |
| message encoder | `MessageSender` | Linear $n_b \to 2n_m$ · LN · SiLU · Linear $2n_m \to n_m$ · LN · SiLU | `--nm` |
| prediction head | `Prediction` | Linear $n_b \to n_{lb}$ · LN · SiLU · Linear $n_{lb} \to M$ | `--nlb`, `--nb-class` |
| policy head | `Policy` | Linear $n_a \to n_{la}$ · LN · SiLU · Linear $n_{la} \to \lvert\mathcal{A}\rvert$ · Softmax | `--nla`, `--action` |
| value head | `Critic` | Linear $n_a \to n_{la}$ · LN · SiLU · Linear $n_{la} \to 1$ | `--nla` |

$F$ is the CNN output size. Messages pass through a final SiLU: they are bounded below by
$\min \mathrm{SiLU} \approx -0.28$.

## CNN per dataset

Each stage halves every side of the window: $s \leftarrow \lceil s / 2 \rceil$. The output size is
$F = C_{last} \cdot \lceil f / 2^L \rceil^d$, $L$ the number of stages.

| `--ft-extr` | class | input | stages (channels) | GroupNorm groups | $F$ at the published $f$ |
|---|---|---|---|---|---|
| `mnist` | `MnistCnn` | 2-D, channel 0 of the RGB image | 1 → 8 → 16 | 2, 4 | 64 ($f = 6$) |
| `resisc45` | `Resisc45Cnn` | 2-D, RGB | 3 → 16 → 32 → 64 | 2, 4, 8 | 256 ($f = 12$) |
| `aid` | `AidCnn` | 2-D, RGB | 3 → 16 → 32 → 64 → 128 | 2, 4, 8, 16 | 512 ($f = 24$) |
| `worldstrat` | `WorldStratCnn` | 2-D, RGB | 3 → 16 → 32 → 64 → 128 | 2, 4, 8, 16 | 512 ($f = 24$) |
| `skin_cancer` | `SkinCancerCnn` | 2-D, RGB | 3 → 16 → 32 → 64 | 2, 4, 8 | no published model |
| `kneemri` | `KneeMriCnn` | 3-D, 1 channel | 1 → 8 → 16 → 32 (Conv3d) | 2, 4, 8 | no published model |

## Published models

`resources/trained_models/<name>/marl.json`; parameters counted on the networks it builds.

| model | $f$ | $n_b$ | $n_a$ | $n_m$ | $n_{mo}$ | $n_d$ | $n_{lb}$ | $n_{la}$ | $\lvert\mathcal{A}\rvert$ | $M$ | parameters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `mnist` | 6 | 80 | 80 | 16 | 24 | 8 | 112 | 112 | 5 | 10 | 149 616 |
| `resisc45` | 12 | 512 | 512 | 64 | 96 | 16 | 768 | 758 | 5 | 45 | 4 947 435 |
| `aid` | 24 | 768 | 768 | 128 | 192 | 16 | 1024 | 1024 | 5 | 30 | 11 971 764 |
| `world_strat` | 24 | 768 | 768 | 128 | 192 | 16 | 1024 | 1024 | 5 | 7 | 11 948 189 |

## Initialisation

`init_layers`, applied to every sub-module:

| parameters | init |
|---|---|
| Linear, Conv2d, Conv3d weights | orthogonal, gain $\sqrt 2$ |
| LSTMCell `weight_ih`, `weight_hh` | orthogonal, gain $\sqrt 2$ |
| every bias (LSTMCell forget gate included) | 0 |
| LayerNorm, GroupNorm | weight 1, bias 0 |
