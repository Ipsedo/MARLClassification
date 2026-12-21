"""Do the agents' moves serve the classification? Policy substitution at inference.

Runs the product episode (``EpisodeSampler``, ``MultiAgent``, unchanged) on a checkpoint and
replaces only the moves the environment executes:

- ``learned``: the moves drawn from the policy, as in training and evaluation;
- ``random``: uniform over the action set, from a separate generator;
- ``static``: the no-move action at every step (agents stay at their start);
- ``const<i>``: action ``i`` of the action set at every step, for every agent (a fixed scan).

Per batch the global RNG is reseeded before each condition, so start positions, initial
hidden states and the policy's own draws are identical across conditions: only the executed
moves differ. Prediction: last step, mean over agents, as ``eval.py``.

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

DEFAULT_CONDITIONS = "learned,random,static"


class SubstitutedEnvironment(Environment):
    """The product environment with the executed moves replaced."""

    def __init__(self, actions, window_size, generator):
        super().__init__(actions, window_size)
        self.condition = "learned"
        self.generator = generator
        self.executed: list[th.Tensor] = []
        self.no_move = [list(a) for a in actions].index([0] * len(actions[0]))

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
        help="comma-separated, among learned, random, static, const<i>; "
        "differences are paired against the first",
    )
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
    env = SubstitutedEnvironment(
        cfg.actions, cfg.window_size, th.Generator().manual_seed(args.seed + 1)
    )
    sampler = EpisodeSampler(agents, env, args.step)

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
    t0 = time.time()
    with th.no_grad():
        for b, (x, y) in enumerate(loader):
            if args.max_batches and b >= args.max_batches:
                break
            x, y = x.to(device), y.to(device)
            for c in conditions:
                th.manual_seed(args.seed * 100_003 + b)
                env.condition, env.executed = c, []
                out = sampler.run_episode(x)
                pred = out.step_preds[-1].mean(dim=0)
                meters[c].add(pred, y)
                correct[c].append((pred.argmax(-1) == y).cpu())
                step_pred = out.step_preds.mean(dim=1).argmax(-1)
                step_correct[c].append((step_pred == y[None]).cpu())
                disp = (out.step_pos[-1] - out.step_pos[0]).abs().sum(-1)
                displacement[c].append(disp.float().flatten().cpu())
                executed[c].append(th.cat(env.executed))
    elapsed = time.time() - t0

    res = {
        "n_images": sum(t.numel() for t in correct[conditions[0]]),
        "seconds": elapsed,
    }
    for c in conditions:
        cor = th.cat(correct[c])
        acts = th.bincount(
            th.cat(executed[c]), minlength=env.nb_actions
        ).float()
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
        }
        correct[c] = cor
    ref = conditions[0]
    for c in conditions[1:]:
        m, se = paired_diff(correct[ref], correct[c])
        res[f"{ref}_minus_{c}_accuracy"] = {"mean": m, "se": se}

    print(json.dumps(res, indent=1))
    if args.json:
        args.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
