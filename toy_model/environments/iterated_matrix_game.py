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

"""Iterated Matrix Game environments."""

import functools
import typing

import chex
import flax
import jax
from jax import numpy as jnp
from toy_model.environments import base
from toy_model.utils import common as specs


@flax.struct.dataclass
class IMGState(base.EnvironmentState):
  step: int
  past_actions: typing.Dict[int, int]
  done: bool
  payout_matrix: chex.Array


class IMG(base.MultiAgentEnv):
  """Iterated Matrix Game environment.

  Two agents play a matrix game repeatedly or a sequence of different matrix
  games for a fixed number of steps.
  """

  def __init__(
      self,
      episode_length: int,
      payout_matrix: chex.Array,
      stochastic_length: bool = False,
      automatic_reset: bool = False,
      asymmetric: bool = False,
  ):
    self._episode_length = episode_length
    if len(payout_matrix.shape) == 2:
      self.payout_matrix = jnp.stack(
          [payout_matrix.transpose(), payout_matrix], axis=2
      )
    else:
      self.payout_matrix = payout_matrix
    self._num_actions = payout_matrix.shape[0]
    assert not asymmetric, "Asymmetric games are not supported."
    self._num_states = self._num_actions + 1
    self.stochastic_length = stochastic_length
    self.automatic_reset = automatic_reset
    self.asymmetric = asymmetric

  @property
  def episode_length(self):
    return self._episode_length

  @property
  def agents(self):
    return list(range(2))

  @property
  def num_players(self):
    return 2

  @property
  def roles(self):
    return (
        {agent: i for i, agent in enumerate(self.agents)}
        if self.asymmetric
        else {agent: 0 for agent in self.agents}
    )

  @property
  def observation_spec(self):
    """Observation space for all agent."""
    return base.Spec("obs", self._num_states, "categorical")

  @property
  def action_spec(self):
    """Action space for a given agent."""
    return specs.DiscreteArray(self._num_actions)

  def _get_observation(self, state: IMGState):

    def get_obs_for_agent(agent):
      return jax.lax.cond(
          state.step == 0,
          lambda: jnp.zeros(self._num_states).at[-1].set(1.0),
          lambda: jnp.zeros(self._num_states)
          .at[state.past_actions[1 - agent]]
          .set(1.0),
      )

    return {agent: get_obs_for_agent(agent) for agent in self.agents}

  def reset(self, rng: chex.PRNGKey):
    state = IMGState(
        step=0,
        past_actions={agent: 0 for agent in self.agents},
        done=False,
        payout_matrix=self.payout_matrix,
    )
    emission = base.TimeStep(
        observation=self._get_observation(state),
        reward={agent: 0.0 for agent in self.agents},
        discount={agent: 1.0 for agent in self.agents},
        infos={agent: {"step": state.step} for agent in self.agents},
    )
    return state, emission

  @functools.partial(jax.jit, static_argnums=(0,))
  def step(
      self,
      rng: chex.PRNGKey,
      state: IMGState,
      actions,
  ):

    actions = jax.tree.map(lambda x: x.squeeze(), actions)

    def _step(state):
      ac0, ac1 = (
          actions[self.agents[0]],
          actions[self.agents[1]],
      )
      step_count = state.step + 1

      done = step_count == self.episode_length

      state = state.replace(step=step_count, past_actions=actions, done=done)

      emissions = base.TimeStep(
          observation=self._get_observation(state),
          reward={
              agent: jnp.where(
                  done,
                  0.0,
                  state.payout_matrix[ac0, ac1, agent].squeeze(),
              )
              for agent in self.agents
          },
          discount={agent: 1.0 - done for agent in self.agents},
          infos={agent: {"step": step_count} for agent in self.agents},
      )
      return state, emissions

    def _empty_step(state):
      if self.automatic_reset:
        # Reset observation and state if done
        return self.reset(rng)
      else:
        return state, base.TimeStep(
            observation=self._get_observation(state),
            reward={agent: 0.0 for agent in self.agents},
            discount={agent: 0.0 for agent in self.agents},
            infos={agent: {"step": state.step} for agent in self.agents},
        )

    return jax.lax.cond(state.done, _empty_step, _step, state)


class MultiTaskIMG(IMG):
  """Iterated matrix games with changing payout matrix.

  This environment is a generalization of the iterated matrix games where the
  payout matrix is sampled from a list of matrices at the beginning of each
  episode.
  """

  def __init__(
      self,
      episode_length: int,
      payout_threshold: float = 2.0,
      stochastic_length: bool = False,
      automatic_reset: bool = False,
      asymmetric: bool = False,
      discrete_payout_sampling: bool = False,
  ):
    super().__init__(
        episode_length=episode_length,
        payout_matrix=jnp.zeros((2, 2, 2), dtype=jnp.float32),
        stochastic_length=stochastic_length,
        automatic_reset=automatic_reset,
        asymmetric=asymmetric,
    )
    self.payout_threshold = payout_threshold
    self.discrete_payout_sampling = discrete_payout_sampling

  @property
  def observation_spec(self):
    """Observation space for all agent."""
    return base.CompositeSpec((
        base.Spec("obs", self._num_states, "categorical"),
        base.Spec("payout", 4, "continuous"),
    ))

  def _get_observation(self, state: IMGState):
    obs = super()._get_observation(state)
    return {
        agent: jnp.concatenate(
            [obs[agent], state.payout_matrix[:, :, 0].flatten()], axis=-1
        )
        for agent in self.agents
    }

  def reset(self, rng: chex.PRNGKey):
    _, matrix_rng = jax.random.split(rng)

    # Sample initial payout matrix
    if self.discrete_payout_sampling:
      payout_matrix = jax.random.randint(
          matrix_rng, minval=0, maxval=6, shape=(2, 2)
      ).astype(jnp.float32)
    else:
      payout_matrix = jax.random.uniform(
          matrix_rng,
          (2, 2),
          minval=-self.payout_threshold,
          maxval=self.payout_threshold,
      )
    payout_matrix = jnp.stack(
        [payout_matrix.transpose(), payout_matrix], axis=2
    )

    state = IMGState(
        step=0,
        past_actions={agent: 0 for agent in self.agents},
        done=False,
        payout_matrix=payout_matrix,
    )

    obs = self._get_observation(state)

    emission = base.TimeStep(
        observation=obs,
        reward={agent: 0.0 for agent in self.agents},
        discount={agent: 1.0 for agent in self.agents},
        infos={agent: {"step": state.step} for agent in self.agents},
    )
    return state, emission

  @functools.partial(jax.jit, static_argnums=(0,))
  def step(
      self,
      rng: chex.PRNGKey,
      state: IMGState,
      actions,
  ):
    step_rng, matrix_rng = jax.random.split(rng)
    is_done = state.done

    new_state, emissions = super().step(step_rng, state, actions)

    def _update(state_to_update, emissions_to_update):
      # Sample next payout matrix
      if self.discrete_payout_sampling:
        payout_matrix = jax.random.randint(
            matrix_rng, minval=0, maxval=6, shape=(2, 2)
        ).astype(jnp.float32)
      else:
        payout_matrix = jax.random.uniform(
            matrix_rng,
            (2, 2),
            minval=-self.payout_threshold,
            maxval=self.payout_threshold,
        )
      payout_matrix = jnp.stack(
          [payout_matrix.transpose(), payout_matrix], axis=2
      )

      state_to_update = state_to_update.replace(payout_matrix=payout_matrix)
      emissions_to_update = emissions_to_update._replace(
          observation=self._get_observation(state_to_update)
      )
      return state_to_update, emissions_to_update

    return jax.lax.cond(
        is_done,
        lambda: (new_state, emissions),
        lambda: _update(new_state, emissions),
    )
