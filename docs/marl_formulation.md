# MARL formulation

The classification game, the agents' step, the reward, the losses and the evaluation, read in the
code (`core/`, `networks/`, `training/`, `train.py`, `eval.py`), then set against the paper:
H. K. Mousavi, M. Nazari, M. Takáč, N. Motee, « Multi-Agent Image Classification via
Reinforcement Learning », 2019 ([arXiv:1905.04835](https://arxiv.org/abs/1905.04835)). Network
layers and tensor sizes: [`neural_architecture.md`](neural_architecture.md). Options:
[`USAGE.md`](USAGE.md).

## Notation

| symbol | meaning | option |
|---|---|---|
| $N$ | number of agents | `-a` |
| $T$ | number of steps of an episode | `--step` |
| $x \in \mathbb{R}^{C \times S_1 \times \dots \times S_d}$ | image ($d = 2$) or volume ($d = 3$) | `--ft-extr` |
| $y \in \{1, \dots, M\}$ | true class, $M$ classes | `--nb-class` |
| $f$ | side of the observation window, in pixels | `--f` |
| $\mathcal{A} \subset \mathbb{Z}^d$ | action set, one displacement vector per action | `--action` |
| $p_i(t) \in \mathbb{Z}^d$ | top-left corner of agent $i$'s window at step $t$ | |
| $\gamma$ | discount factor | `--gamma` |

## Environment

Positions are drawn uniformly at reset, independently per agent and per image:
$p_{i,k}(0) \sim \mathcal{U}\{0, \dots, S_k - f - 1\}$.

Observation: the window $o_i(t) = x[:,\ p_i(t) : p_i(t) + f]$, of size $C \times f^d$.

Transition: the action $a_i(t) \in \mathcal{A}$ is a displacement, applied only if the whole
window stays strictly inside the image along every axis:

$$p_i(t+1) = \begin{cases} p_i(t) + a_i(t) & \text{if } \forall k,\ 0 \le p_{i,k}(t) + a_{i,k}(t) \text{ and } p_{i,k}(t) + a_{i,k}(t) + f < S_k \\ p_i(t) & \text{otherwise} \end{cases}$$

The strict inequality keeps the window off the last row and column: they are never observed.
The default $\mathcal{A}$ is the four unit moves; the published models add the null move
$(0, 0)$ and use moves of 3 (AID) or 6 (WorldStrat) pixels.

## Agent step

The $N$ agents share one set of weights (`ModelsWrapper`). At reset, the recurrent states
$h, c, \hat h, \hat c$ are drawn from $\mathcal{N}(0, 1)$ and the messages are zero, at training
and at evaluation alike. At each step $t = 0, \dots, T$, for every agent $i$:

| | operation | network (paper's name) |
|---|---|---|
| observation | $b_i = B(o_i(t))$ | CNN of the dataset ($b_{\theta_5}$) |
| position | $\lambda_i = \Lambda\big(p_i(t) \oslash S\big)$, position divided by the image size | $\lambda_{\theta_7}$ |
| messages | $\bar d_i = D\Big(\frac{1}{N-1} \sum_{j \ne i} m_j(t)\Big)$; $N = 1$: $D(0)$ | $d_{\theta_6}$ |
| input | $u_i = [b_i;\ \bar d_i;\ \lambda_i]$ | |
| belief | $(h_i, c_i) \leftarrow \mathrm{LSTM}_b(u_i, (h_i, c_i))$ | $f_{\theta_1}$ |
| action unit | $(\hat h_i, \hat c_i) \leftarrow \mathrm{LSTM}_a(u_i, (\hat h_i, \hat c_i))$ | $f_{\theta_2}$ |
| message sent | $m_i(t+1) = \mathcal{M}(h_i)$ | $m_{\theta_4}$ |
| policy | $\pi_i = \mathrm{softmax}(\Pi(\hat h_i))$, $a_i(t) \sim \pi_i$ | $\pi_{\theta_3}$ |
| value | $V_i(t) = \mathcal{V}(\hat h_i)$ | none |
| prediction | $q_i(t) = Q(h_i) \in \mathbb{R}^M$, logits | $q_{\theta_8}$ |

For $t < T$ the environment then moves every window by $a_i(t)$. Step $T$ reads $o_i(T)$, the
window the last move led to: its prediction $q_i(T)$ is kept, its action and value are discarded.
An episode holds $T$ actions and $T+1$ predictions. A message sent at step $t$ is read at step
$t+1$.

## Decision

The vote of step $t$ is the mean of the agents' logits, the class its argmax:

$$\bar q(t) = \frac{1}{N} \sum_{i=1}^{N} q_i(t), \qquad \hat y = \arg\max_k \bar q_k(T)$$

Evaluation (`eval_prec`, `eval_recs`, `test`, `infer`) reads the last step only. Actions are
sampled from $\pi$ at evaluation too: with the random positions and recurrent states, two
evaluations of one checkpoint on the same images differ.

## Reward and returns

Each agent is rewarded at every step by its own prediction, cross-entropy normalised by that of
a uniform guess:

$$r_i(t) = \frac{\log M - \mathrm{CE}\big(q_i(t), y\big)}{\log M} = 1 + \frac{\log \mathrm{softmax}(q_i(t))_y}{\log M}$$

$r = 0$ for a uniform prediction, $r \to 1$ for a certain and correct one, unbounded below.
The action $a_i(t)$ is credited with the rewards of the predictions made after it, $r_i(t)$ being
fixed before $a_i(t)$ is drawn. Discounted return and advantage, for $t = 0, \dots, T-1$:

$$G_i(t) = \sum_{k=t+1}^{T} \gamma^{k-t-1}\, r_i(k), \qquad A_i(t) = G_i(t) - V_i(t), \qquad \hat A = \frac{A - \operatorname{mean}(A)}{\operatorname{std}(A) + 10^{-8}}$$

mean and standard deviation taken over every action, agent and image of the batch.

## Loss

$$\mathcal{L} = \underbrace{\operatorname{mean}_{t < T,\, i,\, b}\Big[-\log \pi_i\big(a_i(t)\big)\, \mathrm{sg}(\hat A_i(t))\Big]}_{\texttt{path\_loss}} + \underbrace{\operatorname{mean}_{t \le T,\, b}\, \mathrm{CE}\big(\bar q(t), y\big)}_{\texttt{error}} + \operatorname{mean}_{t < T,\, i,\, b}\, \mathrm{SmoothL1}\big(V_i(t), \mathrm{sg}(G_i(t))\big)$$

$\mathrm{sg}$ = stop-gradient: the reward carries no gradient. The prediction head is trained by
the supervised term `error` only, the policy head by the policy-gradient term only, the value head
by the smooth L1 term ($\beta = 1$) only. The action unit receives the policy and value terms; the
belief unit the supervised term, and the other two through the messages it sends; the CNN, the
position network and the message decoder all three, through $u$. One Adam step per batch,
learning rate `--lr`, no gradient clipping, no schedule.

## Split and evaluation

`train` splits the dataset at random, 85 % training and 15 % held out, with an unseeded
`torch.randperm`: two `train` launches hold out different images. At the end of every epoch the
held-out part is evaluated (`eval_prec`, `eval_recs`, confusion matrix). `test` evaluates a
checkpoint on a separate folder.

Precision and recall are per class from the confusion matrix, then averaged over the $M$
classes; a class never predicted counts as precision 0, a class absent as recall 0.

## Deviations from the paper (facts, not remedies)

- **Reward**: per agent and per step, normalised cross-entropy of the agent's own prediction,
  discounted by $\gamma$. The paper rewards once, at the end of the episode, with
  $r = -f_l(\bar q(T) - e_y)$, $f_l$ a differentiable loss (e.g. L2), and no discount.
- **Reward gradient**: the paper's reward $r = -f_l(\bar q(T) - e_y)$ is differentiable;
  $-\nabla r$ is a supervised gradient on the final vote, the paper's only one. Here the reward
  is detached and that role is held by `error`, the cross-entropy of the vote at every step.
- **Supervised term**: cross-entropy of the vote $\bar q(t)$ at every step, not only at $T$.
- **Critic**: a value head on the action unit, advantage standardised per batch (A2C). The paper
  has no baseline and no critic.
- **Prediction input**: $Q$ reads the belief hidden state $h_i$ at every step; the paper reads the
  cell state $c_i(T)$ at the last step.
- **Message aggregation**: mean of the other agents' raw messages, then one decoder; the paper
  decodes each message, then averages over the in-neighbours of a directed graph. Here the graph is
  complete.
- **Initial positions**: uniform at random; the paper starts from a pre-determined configuration.
- **Actions**: any set of integer displacements (`--action`); the paper moves up, down, left,
  right by $f_m$ pixels.
- **Schedule**: every network trained jointly from the first batch; the paper first trains with
  random walks, then freezes all but the decision module.
- **Layers**: LayerNorm and SiLU in every head, strided convolutions with GroupNorm in the CNN,
  orthogonal initialisation; the paper uses ReLU fully connected layers and two convolutions.
- **Dimension**: $d = 3$ is supported (volumes, `kneemri`).
