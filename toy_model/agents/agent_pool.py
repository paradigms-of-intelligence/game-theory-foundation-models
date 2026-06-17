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

import typing
from typing import List, Optional

import chex
import flax
import jax
from toy_model.agents import base
from toy_model.environments.base import cat_dict

AgentStateDict = typing.Dict[int, base.AgentState]


@flax.struct.dataclass
class AgentPoolState:
  """State for the AgentPool, mapping agent index to their individual states."""
  agent_idx_to_states: AgentStateDict


class AgentPool:
  """A wrapper class for a pool of agents that can be treated as a single agent.

  This class manages multiple agents (typically 2) and allows acting on them
  simultaneously by distributing timesteps and collecting actions.
  """

  def __init__(
      self,
      agent_cls: List[base.Agent],  # List of agent classes in the pool
      num_players: int,
      self_play: bool = False,
      batch_sizes: Optional[List[int]] = None,
  ):
    assert num_players == 2, "Only 2 players supported for now."

    self.num_players = num_players
    self.self_play = self_play
    self.batch_sizes = batch_sizes

    if self_play and len(agent_cls) == 1:
      agent_cls = [agent_cls[0], agent_cls[0]]
      if self.batch_sizes is not None and len(self.batch_sizes) == 1:
        self.batch_sizes = [self.batch_sizes[0], self.batch_sizes[0]]

    self.num_agents = len(agent_cls)
    self.agent_cls = agent_cls

  def reset(self, rng: chex.PRNGKey, empty_timestep) -> AgentPoolState:
    # Here, we assume that all trajectories have the same shape for each agent.
    empty_timestep_single_agent = jax.tree.map(
        lambda x: x[0],
        cat_dict(
            empty_timestep, [0] * self.num_agents
        ),  # Allows for more than 2 agents.
    )
    agent_idx_to_states = {}
    # Using the "slow" for loop since this is not called very often.
    for agent_idx in range(self.num_agents):
      rng, current_rng = jax.random.split(rng)
      agent_idx_to_states[agent_idx] = self.agent_cls[agent_idx].reset(
          current_rng, empty_timestep_single_agent
      )

    return AgentPoolState(
        agent_idx_to_states=agent_idx_to_states,  # Dict[int, jax.tree]
    )

  def reset_context(self, agent_state, timestep):
    # Change dict to ndarray, otherwise jax.tree.map fails.
    timestep = cat_dict(timestep, range(self.num_agents))

    empty_context = {}
    for agent_idx in range(self.num_agents):
      empty_context[agent_idx] = self.agent_cls[agent_idx].reset_context(
          agent_state.agent_idx_to_states[agent_idx],
          jax.tree.map(lambda x: x[agent_idx], timestep),
      )
    return empty_context

  def act(self, rng, agent_state, context, timestep):
    player_id_to_timestep = cat_dict(timestep, range(self.num_players))

    agent_rngs = jax.random.split(rng, self.num_agents)
    actions = {}
    new_contexts = {}
    metrics = {}
    for agent_idx in range(2):
      agent_timestep = jax.tree.map(
          lambda x: x[agent_idx], player_id_to_timestep
      )
      action, new_context, agent_metrics = self.agent_cls[agent_idx].act(
          agent_rngs[agent_idx],
          agent_state.agent_idx_to_states[agent_idx],
          context[agent_idx],
          agent_timestep,
      )
      actions[agent_idx] = action
      new_contexts[agent_idx] = new_context
      metrics[agent_idx] = agent_metrics

    return actions, new_contexts, metrics
