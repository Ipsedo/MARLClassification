from dataclasses import dataclass

import torch as th

from .agent import MultiAgent
from .environment import Environment


@dataclass
class EpisodeOutput:
    prediction: th.Tensor
    actions_log_probs: th.Tensor


@dataclass
class EpisodeDetailedOutput:
    # observations o(0) .. o(T): [Ns + 1, Na, Nb, Nc]
    step_preds: th.Tensor
    # actions a(0) .. a(T - 1): [Ns, Na, Nb]
    step_log_probas: th.Tensor
    # [Ns, Na, Nb]
    step_values: th.Tensor
    # observed positions p(0) .. p(T): [Ns + 1, Na, Nb, d]
    step_pos: th.Tensor


class EpisodeSampler:
    def __init__(
        self, agents: MultiAgent, env: Environment, nb_step: int
    ) -> None:
        self.__agents = agents
        self.__env = env

        self.__nb_step = nb_step

    def __episode_impl(self, img_batch: th.Tensor) -> EpisodeDetailedOutput:
        device = self.__agents.device
        img_batch = img_batch.to(device)

        batch_size = img_batch.size(0)

        obs = self.__env.reset(img_batch, len(self.__agents))
        self.__agents.reset(batch_size)

        step_pos = th.zeros(
            self.__nb_step + 1,
            *self.__env.positions.size(),
            dtype=th.long,
            device=device,
        )

        step_preds = th.zeros(
            self.__nb_step + 1,
            len(self.__agents),
            batch_size,
            self.__agents.nb_class,
            device=device,
        )

        step_probas = th.zeros(
            self.__nb_step,
            len(self.__agents),
            batch_size,
            device=device,
        )

        step_values = th.zeros(
            self.__nb_step,
            len(self.__agents),
            batch_size,
            device=device,
        )

        for t in range(self.__nb_step):
            step_pos[t] = self.__env.positions

            output = self.__agents.act(obs, self.__env.normalized_positions)
            obs = self.__env.step(output.actions)

            step_preds[t] = output.predictions
            step_probas[t] = output.actions_log_probs
            step_values[t] = output.values

        # read o(T): the last move is observed, the action drawn here is not
        step_pos[-1] = self.__env.positions
        step_preds[-1] = self.__agents.act(
            obs, self.__env.normalized_positions
        ).predictions

        return EpisodeDetailedOutput(
            step_preds, step_probas, step_values, step_pos
        )

    def run_episode(self, img_batch: th.Tensor) -> EpisodeDetailedOutput:
        return self.__episode_impl(img_batch)

    def run_episode_get_last_step(self, img_batch: th.Tensor) -> EpisodeOutput:
        detailed_output = self.__episode_impl(img_batch)

        return EpisodeOutput(
            prediction=detailed_output.step_preds[-1],
            actions_log_probs=detailed_output.step_log_probas[-1],
        )
