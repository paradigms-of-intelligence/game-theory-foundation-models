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
from typing import Any, Dict, NamedTuple, Optional

import chex
import flax
import jax
import jax.numpy as jnp


def cat_dict(named_tuple, dict_keys, axis=0):
  for k in named_tuple._fields:
    if k == "env_states":  # env_states is not a dict
      continue
    named_tuple = named_tuple._replace(**{
        k: (
            jax.tree.map(
                lambda *array: jnp.stack(array, axis=axis),
                *[getattr(named_tuple, k)[key] for key in dict_keys],
            )
            if getattr(named_tuple, k) is not None
            else None
        )
    })
  return named_tuple


class Spec(NamedTuple):
  name: str
  size: int
  dtype: str  # "categorical" or "continuous"


class CompositeSpec(NamedTuple):
  spaces: tuple[Spec]


class Trajectory(NamedTuple):
  """Container for a trajectory of interactions in the environment."""

  observations: chex.Array
  # next_observations: chex.Array
  rewards: chex.Array
  discounts: chex.Array
  actions: chex.Array
  infos: Optional[Dict[int, chex.Array]] = None
  logits: Optional[chex.Array] = None
  opponent_id: Optional[chex.Array] = None


class TimeStep(NamedTuple):
  """Container for the feedback from the environment at each step."""
  reward: Any
  discount: Any
  observation: Any
  infos: Optional[Dict[int, chex.Array]] = None


@flax.struct.dataclass
class EnvironmentState:
  pass


class MultiAgentEnv(abc.ABC):
  """Abstract base class for multi-agent environments.

  Environments manage the state transitions and provide observations, rewards,
  and discounts to the agents.
  """

  @property
  def episode_length(self):
    pass

  @property
  def agents(self):
    pass

  @property
  def num_players(self):
    pass

  @property
  def observation_spec(self):
    pass

  @property
  def action_spec(self):
    pass

  @abc.abstractmethod
  def reset(self, rng):
    pass

  @abc.abstractmethod
  def step(
      self,
      rng,
      state,
      actions,
  ):
    pass
