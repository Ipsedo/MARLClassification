"""Do the agents' moves serve the classification? Policy substitution at inference.

Runs the product episode (``EpisodeSampler``, ``MultiAgent``, unchanged) on a checkpoint and
replaces only the moves the environment executes:

- ``learned``: the moves drawn from the policy, as in training and evaluation;
- ``random``: uniform over the action set, from a separate generator;
- ``static``: the no-move action at every step (agents stay at their start);
- ``const<i>``: action ``i`` of the action set at every step, for every agent (a fixed scan).

Per batch the global RNG is reseeded before each condition, so start positions, initial
hidden states and the policy's own draws are identical across conditions: only the executed
moves differ. A suffix ``#k`` (e.g. ``const1#2``) shifts that seed, redrawing start positions
and initial states: repeats of one condition give the chance level of a per-image oracle.
A suffix ``*k`` (e.g. ``const1*8``) multiplies every displacement of the action set by ``k``:
a stride the networks were never trained on.
A suffix ``@k`` (e.g. ``learned@2``) keeps the start positions and redraws the initial hidden
states and the policy's draws: repeats that share their starts, against ``#k`` repeats, separate
what a vote gains by averaging from what it gains by seeing other places.
Prediction: last step, mean over agents, as ``eval.py``.

Per step of the episode, for every condition: frequency of each executed action; share of
refused moves (a displacement asked, the agent stayed: it would have left the image); share of
the image seen by the team so far, and the pixels each agent adds to it (an agent that moves
``s`` px onto unseen ground adds ``s * window``); probability the policy gave to its own draw.
Per zone: executed-action frequencies by the borders within one stride of the agent before the
move (``top`` = low index of the first dimension, the direction of a negative displacement).

Per-image oracle (``--oracle``): accuracy when each image keeps whichever listed condition
classifies it right, over each comma-separated group of conditions given; compare a group of
distinct scans with a group of seed repeats of one scan.

Critic fit (first condition): the training returns (``classification_rewards`` then
``discounted_returns`` on steps 1..T, as ``trainer.py``) against the critic's ``step_values``,
as R^2 and mean absolute error, beside a constant baseline (the mean return per step).

Vote (``--vote``): accuracy of the mean, over a group of conditions, of the agent-mean logits
of the last step; over seed repeats it is a team of several times the agents, each episode
blind to the others. Reported with the share of the image seen by the union of its episodes.

Population: a class-stratified sample of the dataset folder. The run's held-out split is
not saved (unseeded ``randperm`` in ``train.py``): on the dataset the run trained on, about
85 % of the sampled images are training images.
"""

import argparse
import json
import time
from pathlib import Path

import torch as th
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from marl_classification.config import ModelConfig
from marl_classification.core import EpisodeSampler
from marl_classification.core.environment import Environment
from marl_classification.metrics import ConfusionMeter
from marl_classification.registry import default_image_pipeline
from marl_classification.training import (
    classification_rewards,
    discounted_returns,
)

DEFAULT_CONDITIONS = "learned,random,static"


class SubstitutedEnvironment(Environment):
    """The product environment with the executed moves replaced."""

    def __init__(self, actions, window_size, generator):
        super().__init__(actions, window_size)
        self.condition = "learned"
        self.generator = generator
        self.reseed: int | None = None
        self.executed: list[th.Tensor] = []
        self.no_move = [list(a) for a in actions].index([0] * len(actions[0]))

    def reset(self, img_batch, nb_agents):
        obs = super().reset(img_batch, nb_agents)
        if self.reseed is not None:
            th.manual_seed(self.reseed)
        return obs

    def step(self, action_indices):
        if self.condition == "random":
            action_indices = th.randint(
                self.nb_actions,
                tuple(action_indices.size()),
                generator=self.generator,
                device="cpu",
            ).to(action_indices.device)
        elif self.condition == "static":
            action_indices = th.full_like(action_indices, self.no_move)
        elif self.condition.startswith("const"):
            action_indices = th.full_like(
                action_indices, int(self.condition.removeprefix("const"))
            )
        else:
            assert self.condition == "learned", self.condition
        self.executed.append(action_indices.flatten().cpu())
        return super().step(action_indices)


def stratified_indices(dataset, per_class, seed):
    gen = th.Generator().manual_seed(seed)
    targets = th.tensor(dataset.targets)
    out = []
    for c in range(len(dataset.classes)):
        idx = (targets == c).nonzero().flatten()
        out += idx[
            th.randperm(idx.numel(), generator=gen)[:per_class]
        ].tolist()
    return out


ZONE_BORDERS = ("top", "bottom", "left", "right")


def seen_mask(pos, window, sizes):
    """[Na, Nb, 2] positions -> [Nb, H, W]: pixels inside the window of an agent."""
    inside = []
    for d, s in enumerate(sizes):
        v = th.arange(s, device=pos.device)
        low = pos[..., d, None]
        inside.append((low <= v) & (v < low + window))
    return (inside[0][..., :, None] & inside[1][..., None, :]).any(dim=0)


def team_coverage(step_pos, window, sizes):
    """[Ns + 1, Na, Nb, 2] -> share of the image seen by the team up to each
    step, [Ns + 1, Nb], and the pixels seen over the episode, [Nb, H, W]."""
    seen = th.zeros(
        step_pos.size(2), *sizes, dtype=th.bool, device=step_pos.device
    )
    shares = []
    for pos in step_pos:
        seen = seen | seen_mask(pos, window, sizes)
        shares.append(seen.flatten(1).float().mean(dim=1))
    return th.stack(shares), seen


def refused_moves(step_pos, moves):
    """[Ns, Na, Nb]: a displacement was asked ([Ns, Na, Nb, 2]) and the agent stayed."""
    stayed = (step_pos[1:] == step_pos[:-1]).all(dim=-1)
    return stayed & (moves.abs().sum(dim=-1) > 0)


def border_zones(pos, reach, window, sizes):
    """[..., 2] positions -> [...] code with one bit per border within ``reach`` px,
    in the order of ZONE_BORDERS: a move of ``reach`` px towards it is refused.
    """
    code = th.zeros(pos.shape[:-1], dtype=th.long, device=pos.device)
    for d, s in enumerate(sizes):
        code |= (pos[..., d] < reach).long() << (2 * d)
        code |= (pos[..., d] + reach + window >= s).long() << (2 * d + 1)
    return code


def zone_name(code):
    borders = [n for i, n in enumerate(ZONE_BORDERS) if code >> i & 1]
    return "+".join(borders) or "interior"


def paired_diff(a, b):
    """Mean and standard error of the per-image difference of correctness a - b."""
    d = a.float() - b.float()
    return d.mean().item(), (d.std(unbiased=True) / d.numel() ** 0.5).item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, help="output folder of the run")
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--data", required=True, help="ImageFolder root")
    p.add_argument("--nb-agent", type=int, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--per-class", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-batches", type=int, default=0, help="0: all")
    p.add_argument("--untrained", action="store_true", help="chance reference")
    p.add_argument(
        "--device", default="cuda" if th.cuda.is_available() else "cpu"
    )
    p.add_argument(
        "--conditions",
        default=DEFAULT_CONDITIONS,
        help="comma-separated, among learned, random, static, const<i>, with "
        "optional suffixes *k (stride), #k (starts redrawn), @k (states "
        "redrawn); differences are paired against the first",
    )
    p.add_argument(
        "--oracle",
        action="append",
        default=[],
        help="comma-separated group of conditions for a per-image oracle; repeatable",
    )
    p.add_argument(
        "--vote",
        action="append",
        default=[],
        help="comma-separated group of conditions whose predictions are averaged; repeatable",
    )
    p.add_argument("--gamma", type=float, default=0.99, help="as the run")
    p.add_argument("--json", type=Path, help="write the result here")
    args = p.parse_args()
    conditions = args.conditions.split(",")

    run_dir = Path(args.run_dir)
    device = th.device(args.device)
    cfg = ModelConfig.load_marl_config(str(run_dir / "marl.json"))
    nets = cfg.build_networks()
    if not args.untrained:
        ckpt = run_dir / "models" / f"nn_models_epoch_{args.epoch}.pt"
        nets.load_state_dict(th.load(ckpt, map_location=device))
    nets.to(device).eval()

    from marl_classification.core import (  # pylint: disable=import-outside-toplevel
        MultiAgent,
    )

    agents = MultiAgent(args.nb_agent, nets)

    def parse(condition):
        """condition -> (base, stride, start shift, state shift)"""
        rest, _, state = condition.partition("@")
        rest, _, shift = rest.partition("#")
        base, _, stride = rest.partition("*")
        return base, int(stride or 1), int(shift or 0), int(state or 0)

    envs, samplers = {}, {}
    for stride in sorted({parse(c)[1] for c in conditions}):
        envs[stride] = SubstitutedEnvironment(
            [[d * stride for d in a] for a in cfg.actions],
            cfg.window_size,
            th.Generator().manual_seed(args.seed + 1),
        )
        samplers[stride] = EpisodeSampler(agents, envs[stride], args.step)

    dataset = ImageFolder(args.data, transform=default_image_pipeline())
    run_classes = json.loads((run_dir / "class_to_idx.json").read_text())
    assert (
        dataset.class_to_idx == run_classes
    ), "class index differs from the run"
    sub = Subset(
        dataset, stratified_indices(dataset, args.per_class, args.seed)
    )
    loader = DataLoader(
        sub, batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    meters = {c: ConfusionMeter(nets.nb_class) for c in conditions}
    correct = {c: [] for c in conditions}
    displacement = {c: [] for c in conditions}
    executed = {c: [] for c in conditions}
    step_correct = {c: [] for c in conditions}
    critic = {"returns": [], "values": []}
    voted = {c for g in args.vote for c in g.split(",")}
    preds = {c: [] for c in conditions if c in voted}
    vote_coverage = {g: [] for g in args.vote}
    nb_actions = len(cfg.actions)
    step_actions = {
        c: th.zeros(args.step, nb_actions, dtype=th.long) for c in conditions
    }
    zone_actions = {
        c: th.zeros(2 ** len(ZONE_BORDERS), nb_actions, dtype=th.long)
        for c in conditions
    }
    refused = {c: [] for c in conditions}
    coverage = {c: [] for c in conditions}
    draw_prob = {c: [] for c in conditions}
    labels = []
    t0 = time.time()
    with th.no_grad():
        for b, (x, y) in enumerate(loader):
            if args.max_batches and b >= args.max_batches:
                break
            x, y = x.to(device), y.to(device)
            labels.append(y.cpu())
            sizes = list(x.shape[2:])
            last_seen = {}
            for c in conditions:
                base, stride, shift, state = parse(c)
                start_seed = args.seed * 100_003 + b + 7_919 * shift
                th.manual_seed(start_seed)
                env = envs[stride]
                env.condition, env.executed = base, []
                env.reseed = start_seed + 104_729 * state if state else None
                out = samplers[stride].run_episode(x)
                pred = out.step_preds[-1].mean(dim=0)
                if c in preds:
                    preds[c].append(pred.cpu())
                meters[c].add(pred, y)
                correct[c].append((pred.argmax(-1) == y).cpu())
                step_pred = out.step_preds.mean(dim=1).argmax(-1)
                step_correct[c].append((step_pred == y[None]).cpu())
                disp = (out.step_pos[-1] - out.step_pos[0]).abs().sum(-1)
                displacement[c].append(disp.float().flatten().cpu())
                executed[c].append(th.cat(env.executed))
                pos = out.step_pos.cpu()
                exe = th.stack(env.executed).view(args.step, args.nb_agent, -1)
                one_hot = th.nn.functional.one_hot(exe, nb_actions)
                step_actions[c] += one_hot.sum(dim=(1, 2))
                reach = max(abs(d) for a in env.actions for d in a)
                zones = border_zones(pos[:-1], reach, cfg.window_size, sizes)
                zone_actions[c] += th.bincount(
                    (zones * nb_actions + exe).flatten(),
                    minlength=zone_actions[c].numel(),
                ).view_as(zone_actions[c])
                refused[c].append(
                    refused_moves(pos, th.tensor(env.actions)[exe]).flatten(1)
                )
                shares, seen = team_coverage(
                    out.step_pos, cfg.window_size, sizes
                )
                coverage[c].append(shares.cpu())
                if c in voted:
                    last_seen[c] = seen
                draw_prob[c].append(out.step_log_probas.exp().flatten(1).cpu())
                if c == conditions[0]:
                    rewards = classification_rewards(out.step_preds, y)
                    critic["returns"].append(
                        discounted_returns(rewards[1:], args.gamma).cpu()
                    )
                    critic["values"].append(out.step_values.cpu())
            for group in args.vote:
                union = th.stack([last_seen[c] for c in group.split(",")])
                vote_coverage[group].append(
                    union.any(dim=0).flatten(1).float().mean(dim=1).cpu()
                )
    elapsed = time.time() - t0

    res = {
        "n_images": sum(t.numel() for t in correct[conditions[0]]),
        "seconds": elapsed,
    }
    for c in conditions:
        cor = th.cat(correct[c])
        acts = th.bincount(th.cat(executed[c]), minlength=nb_actions).float()
        cov = th.cat(coverage[c], dim=1).mean(dim=1)
        stuck = th.cat(refused[c], dim=1).float()
        prob = th.cat(draw_prob[c], dim=1)
        zone_total = zone_actions[c].sum(dim=1)
        res[c] = {
            "macro_precision": meters[c].precision().mean().item(),
            "macro_recall": meters[c].recall().mean().item(),
            "accuracy": cor.float().mean().item(),
            "mean_L1_displacement_px": th.cat(displacement[c]).mean().item(),
            "action_freq": (acts / acts.sum()).tolist(),
            "accuracy_per_step": th.cat(step_correct[c], dim=1)
            .float()
            .mean(dim=1)
            .tolist(),
            "refused_move_share": stuck.mean().item(),
            "policy_draw_prob_share_above_0.99": (prob > 0.99)
            .float()
            .mean()
            .item(),
            "per_step": {
                "action_freq": (
                    step_actions[c] / step_actions[c].sum(dim=1, keepdim=True)
                ).tolist(),
                "refused_move_share": stuck.mean(dim=1).tolist(),
                "team_coverage": cov.tolist(),
                "new_px_per_agent": (
                    cov.diff() * sizes[0] * sizes[1] / args.nb_agent
                ).tolist(),
                "policy_draw_prob": prob.mean(dim=1).tolist(),
            },
            "zones": {
                zone_name(z): {
                    "share": (zone_total[z] / zone_total.sum()).item(),
                    "action_freq": (
                        zone_actions[c][z] / zone_total[z]
                    ).tolist(),
                }
                for z in range(zone_total.numel())
                if zone_total[z] > 0
            },
        }
        correct[c] = cor
    ref = conditions[0]
    for c in conditions[1:]:
        m, se = paired_diff(correct[ref], correct[c])
        res[f"{ref}_minus_{c}_accuracy"] = {"mean": m, "se": se}

    y_all = th.cat(labels)
    for group in args.vote:
        members = group.split(",")
        mean_pred = th.stack([th.cat(preds[c]) for c in members]).mean(dim=0)
        hit = mean_pred.argmax(-1) == y_all
        res[f"vote[{group}]"] = {
            "accuracy": hit.float().mean().item(),
            "best_member_accuracy": max(
                correct[c].float().mean().item() for c in members
            ),
            "team_coverage": th.cat(vote_coverage[group]).mean().item(),
        }
        correct[f"vote[{group}]"] = hit

    for group in args.oracle:
        members = group.split(",")
        hit = th.stack([correct[c] for c in members]).any(dim=0)
        res[f"oracle[{group}]"] = {
            "accuracy": hit.float().mean().item(),
            "best_member_accuracy": max(
                correct[c].float().mean().item() for c in members
            ),
        }

    g = th.cat(critic["returns"], dim=-1)
    v = th.cat(critic["values"], dim=-1)
    g_step = g.mean(dim=(1, 2), keepdim=True)
    res["critic_fit"] = {
        "condition": conditions[0],
        "r2": (1 - ((g - v) ** 2).sum() / ((g - g.mean()) ** 2).sum()).item(),
        "mae": (g - v).abs().mean().item(),
        "mae_constant_per_step": (g - g_step).abs().mean().item(),
        "return_mean": g.mean().item(),
        "return_std": g.std().item(),
        "return_min": g.min().item(),
        "value_mean": v.mean().item(),
    }

    print(json.dumps(res, indent=1))
    res["per_image_correct"] = {
        c: correct[c].int().tolist() for c in conditions
    }
    if args.json:
        args.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
