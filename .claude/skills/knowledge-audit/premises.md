# Premises

Audience: Claude. A **premise** names a part of the code a piece of evidence was produced under;
`stale_evidence.py` reads this table (backticked git pathspecs, glob allowed, `*` crosses `/`).
Paths are current paths; a glob is kept wide enough to also match the old names of renamed files.
`owner` has no path: the entry rests on the developer's preference, never on a measurement.

| premise | paths | covers |
|---|---|---|
| reward | `src/marl_classification/training/functions*` | classification reward, discounted returns, standardisation |
| loss | `src/marl_classification/training/trainer*` | actor (path) loss, prediction error, critic loss, optimiser step, logged metrics |
| episode | `src/marl_classification/core/episode*` `src/marl_classification/core/agent*` | number of steps, agents' step, votes, last-step prediction |
| environment | `src/marl_classification/core/environment*` | glimpse extraction, window size, position update, borders |
| network | `src/marl_classification/networks` | vision encoder, belief / action cells, messages, policy, critic, prediction head, init |
| dataset | `src/marl_classification/data` `src/marl_classification/registry*` | datasets, transforms, per-dataset feature extractor, image pipeline |
| split | `src/marl_classification/train*` | train / eval split, data loaders, per-epoch evaluation and checkpoints |
| hyperparams | `src/marl_classification/__main__*` `src/marl_classification/config*` | CLI options and their defaults, model config |
| eval | `src/marl_classification/eval*` `src/marl_classification/metrics*` | test-set evaluation, precision / recall, confusion matrix |
| instrument | `.claude/skills/analyze-run/scripts` `.claude/skills/compare-runs/scripts` `.claude/skills/rl-hypothesis/scripts` | the harness's readers of MLflow runs and its inference probes on checkpoints |
| owner | | the developer's preference or principle: never stale |
