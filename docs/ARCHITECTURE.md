# Architecture

Package `marl_classification` (`src/marl_classification/`): agents that move a window over an
image, exchange messages and vote on its class; a CLI with three modes (`train`, `test`,
`infer`), MLflow tracking. Formulation: [`marl_formulation.md`](marl_formulation.md). Networks:
[`neural_architecture.md`](neural_architecture.md). Commands: [`USAGE.md`](USAGE.md).

## Module graph

Dependencies point downwards only.

```mermaid
flowchart TD
    main["__main__ (CLI)"] --> train
    main --> eval
    main --> infer
    main --> config
    train --> training
    train --> visualization
    train --> config
    eval --> config
    eval --> metrics
    infer --> visualization
    infer --> config
    main --> registry
    train --> core
    train --> registry
    eval --> core
    eval --> registry
    infer --> core
    infer --> registry
    infer --> data
    config --> core
    config --> networks
    config --> registry
    training --> core
    training --> networks
    training --> metrics
    visualization --> core
    registry --> data
    registry --> networks
    core --> networks
```

| module | content |
|---|---|
| `data/abstract_dataset` | `AbstractDataset`: item `(image, class index)`, `class_to_idx` |
| `data/datasets` | `MnistDataset`, `Resisc45Dataset`, `AidDataset`, `SkinCancerDataset` (`ImageFolder`), `WorldStratDataset`, `KneeMriDataset`; `KineticsDataset` unregistered |
| `data/transforms` | normalisation transforms (`NormalNorm`, `MinMaxNorm`, …), unused by the pipeline |
| `networks/vision` | `VisionCnnModule` and one CNN per dataset |
| `networks/models` | `ModelsWrapper`: every network of an agent; `ModelOutput`, `RecurrentOutput` |
| `networks/message` | `aggregate_messages`, `MessageSender`, `MessageReceiver` |
| `networks/recurrent`, `state`, `policy`, `prediction` | `LSTMCellWrapper`, `StateToFeatures`, `Policy` and `Critic`, `Prediction` |
| `networks/init` | `init_layers` |
| `metrics` | `ConfusionMeter` (precision, recall, confusion matrix image), `LossMeter`, `format_metric` |
| `core/environment` | `Environment`: image batch, positions, observation, transition |
| `core/agent` | `MultiAgent`: recurrent state, last messages, action sampling |
| `core/episode` | `EpisodeSampler`: runs $T$ steps, returns the tensors of every step |
| `registry` | `DATASET_REGISTRY`: `--ft-extr` name → `DatasetSpec` (dataset, CNN); `default_image_pipeline` (`ToTensor`) |
| `training/functions` | `classification_rewards`, `discounted_returns`, `standardize` |
| `training/trainer` | `Trainer`: one A2C epoch, one evaluation pass; metric logging injected |
| `config` | `MainConfig`, `ModelConfig`, `TrainConfig`, `EvalConfig`, `InferConfig` (pydantic); `ModelConfig` reads and writes `marl.json` and builds the networks, agents and environment |
| `visualization` | `visualize_steps`: frames and GIF of one episode |
| `train`, `eval`, `infer` | the three modes |

Adding a dataset is one `DatasetSpec` entry in `DATASET_REGISTRY`: a dataset class and a CNN.

## Episode

```mermaid
classDiagram
    class EpisodeSampler {
        run_episode(img_batch) EpisodeDetailedOutput
        run_episode_get_last_step(img_batch) EpisodeOutput
    }
    class MultiAgent {
        reset(batch_size)
        act(observation, norm_pos) AgentOutput
    }
    class Environment {
        reset(img_batch, nb_agents) observation
        step(action_indices) observation
        positions
        normalized_positions
    }
    class ModelsWrapper {
        forward(img_patch, msg_t, norm_pos, recurrent_hidden) ModelOutput, RecurrentOutput
        random_first_state(nb_agents, batch_size) RecurrentOutput
        zero_first_message(nb_agents, batch_size)
    }
    class VisionCnnModule {
        <<abstract>>
        out_size
        forward(o_t)
    }
    EpisodeSampler o-- MultiAgent
    EpisodeSampler o-- Environment
    MultiAgent o-- ModelsWrapper
    ModelsWrapper *-- VisionCnnModule
```

Legend: `*--` owns, `o--` holds a reference.

`Environment` owns the image and the positions; `MultiAgent` sees only the windows and the
normalised positions it is given. Tensors are agent-first:

| tensor | shape |
|---|---|
| observation | `(N_a, N_b, C, f, f)` (`f, f, f` in 3-D) |
| positions | `(N_a, N_b, d)` long |
| recurrent states, messages | `(N_a, N_b, size)` |
| `step_preds` | `(T + 1, N_a, N_b, M)` logits, one per observation $o(0) \dots o(T)$ |
| `step_log_probas`, `step_values` | `(T, N_a, N_b)`, one per action $a(0) \dots a(T-1)$ |
| `step_pos` | `(T + 1, N_a, N_b, d)`, observed positions $p(0) \dots p(T)$ |

## Flows

### Train

```mermaid
sequenceDiagram
    participant CLI as __main__
    participant T as train_main
    participant R as Trainer
    participant E as EpisodeSampler
    participant F as MLflow
    CLI->>T: MainConfig, ModelConfig, TrainConfig
    T->>F: set_experiment(MARLClassification), start_run(train_RUN_ID), log_params
    T->>T: marl.json, class_to_idx.json, random 85 / 15 split
    loop epoch
        loop batch (shuffle)
            R->>E: run_episode(x)
            E-->>R: step_preds, step_log_probas, step_values
            R->>R: rewards, returns, advantages, loss, Adam step
            R->>F: loss, error, path_loss, train_prec, train_rec (every 100 batches)
        end
        R->>E: run_episode_get_last_step(x) on the held-out 15 %
        T->>F: eval_prec, eval_recs
        T->>T: confusion matrix PNG, checkpoint of the epoch
    end
    T->>T: visualize_steps on a random held-out image
```

### Test and infer

`test` rebuilds the networks from `marl.json`, loads the checkpoint, and runs
`run_episode_get_last_step` over an `ImageFolder`; `infer` does the same per image with
`visualize_steps`. Both take $N$ and $T$ from the global options `-a` and `--step`.
