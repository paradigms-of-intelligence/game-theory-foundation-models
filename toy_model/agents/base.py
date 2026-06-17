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

import abc
import typing

import chex
import flax


@flax.struct.dataclass
class AgentState:
  """Base class for agent states."""
  pass


@flax.struct.dataclass
class AgentContext:
  """Base class for agent contexts."""
  pass


class Agent(abc.ABC):
  """Base class for agents."""

  @abc.abstractmethod
  def reset(self, rng: chex.PRNGKey, batch_timestep) -> AgentState:
    """Initializes the agent state."""
    raise NotImplementedError("reset")

  @abc.abstractmethod
  def reset_context(
      self, state: AgentState, batch_initial_timestep
  ) -> AgentContext:
    """Initializes the agent context.

    Args:
      state: The agent state.
      batch_initial_timestep: The initial timestep, expected to have a batch
        dimension.
    """
    raise NotImplementedError("reset")

  @abc.abstractmethod
  def act(
      self,
      rng: chex.PRNGKey,
      state: AgentState,
      context: AgentContext,
      timestep,
  ) -> typing.Tuple[chex.Array, chex.Array, typing.Dict[str, chex.Array]]:
    """Computes the action and updates state/context.

    Args:
      rng: Random number generator.
      state: The agent state.
      context: The agent context.
      timestep: The current timestep.

    Returns:
      A tuple containing:
        - action: The computed action.
        - context: The updated agent context.
        - info: A dictionary with additional metrics or info.
    """
    raise NotImplementedError("act")
