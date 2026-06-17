# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses as dc

from etils import epath
import jax
from toy_model.agents.agent_pool import AgentPool
from toy_model.environments import indirect_matrix_game
from toy_model.environments import iterated_matrix_game
from toy_model.environments.base import CompositeSpec
from toy_model.experiments import experiment
from toy_model.utils import common as specs
import toy_model.utils.agent as agent_utils


def setup_phase(workdir: epath.Path, writer, phase_name: str) -> epath.Path:
  print(f"===== {phase_name.capitalize()} =====")
  phase_workdir = workdir / phase_name
  phase_workdir.mkdir(parents=True, exist_ok=True)
  if writer:
    writer.next_phase(phase_name)
  return phase_workdir


def get_env(config):
  if config.env_id == "MultiTaskIMG":
    env = iterated_matrix_game.MultiTaskIMG(
        episode_length=config.episode_length,
        payout_threshold=config.img_payout_threshold,
        asymmetric=False,
        automatic_reset=True,
        discrete_payout_sampling=config.discrete_payout_sampling,
    )
  elif config.env_id == "MultiTaskIndirectIMG":
    env = indirect_matrix_game.MultiTaskIndirectIMG(
        episode_length=config.episode_length,
        payout_threshold=config.img_payout_threshold,
        num_npcs=config.num_npcs,
        automatic_reset=True,
        cyclic_npc_ordering=config.cyclic_npc_ordering,
        discrete_payout_sampling=config.discrete_payout_sampling,
    )
  else:
    raise ValueError(f"Unknown env_id: {config.env_id}")
  return env


def adapt_config_to_env(data_config, model_cfg):
  # Populate the model config with the environment config.
  env = get_env(data_config)

  assert isinstance(env.action_spec, specs.DiscreteArray)

  if isinstance(env.observation_spec, CompositeSpec):
    d_obs = sum(sub_spec.size for sub_spec in env.observation_spec.spaces)
  else:
    d_obs = env.observation_spec.size

  new_model_cfg = dc.replace(
      model_cfg,
      obs_spec=env.observation_spec,
      d_obs=d_obs,
      d_action=env.action_spec.num_values,
  )

  return new_model_cfg, env


def initialize_runner(config, rng_key=None):
  # Set config for self-play.
  if config.self_play_ratio == 1.0:
    config.num_agent_cls = 1
    config.agent_cls_1 = None
  else:
    assert (
        config.num_agent_cls > 1
    ), "Number of agents must be greater than 1 if other-play is enabled."

  if config.self_play_ratio == 0.0:
    # Evenly split the batch size across all agents.

    batch_sizes = [0] + [config.batch_size // (config.num_agent_cls - 1)] * (
        config.num_agent_cls - 1
    )
  else:
    batch_sizes = [
        int(config.batch_size * config.self_play_ratio),
    ]
    for _ in range(config.num_agent_cls - 1):
      # Split the remaining batch size across all agents.
      batch_sizes.append(
          int(config.batch_size * (1 - config.self_play_ratio))
          // (config.num_agent_cls - 1)
      )
  print(f"batch_sizes: {batch_sizes}")

  env = get_env(config)
  if config.num_agent_cls == 1:
    assert not hasattr(config, "agent_cls_1") or config.agent_cls_1 is None, (
        "Self-play is enabled but agent_cls_1 is not None. Are you sure you"
        " wanted to use self-play?"
    )

  agent_cls = [
      agent_utils.get_agent(env, getattr(config, f"agent_cls_{id}"))
      for id in range(config.num_agent_cls)
  ]

  agent = AgentPool(
      agent_cls=agent_cls,
      num_players=env.num_players,
      batch_sizes=batch_sizes,
      self_play=config.self_play_ratio > 0.0,
  )

  runner = experiment.Experiment(
      agent_pool=agent,
      env=env,
      num_training_epochs=config.num_episodes,
      episode_length=config.episode_length,
      trajectories_limit=config.trajectories_limit,
  )

  if rng_key is None:
    rng_key = jax.random.PRNGKey(config.seed)

  runner_state = runner.reset(rng_key)

  return runner, runner_state
