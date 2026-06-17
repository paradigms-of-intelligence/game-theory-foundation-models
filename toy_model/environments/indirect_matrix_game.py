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

"""Indirect Matrix Game environments."""

import functools
import typing

import chex
import flax
import jax
from jax import numpy as jnp
from toy_model.environments import base
from toy_model.utils import common as specs


@flax.struct.dataclass
class IndirectIMGState(base.EnvironmentState):
  step: int
  done: bool
  payout_matrix: chex.Array
  past_npc_ids: int
  past_main_actions: typing.Dict[int, typing.Dict[int, int]]
  past_npc_actions: typing.Dict[int, typing.Dict[int, int]]
  next_npc_id: int
  step_main_game: int
  npc_params: chex.Array


class IndirectIMG(base.MultiAgentEnv):
  """Indirect Matrix Game environment.

  Main agents play with different NPCs. The environment controls which NPC
  the main agents interact with at each step.
  """

  def __init__(
      self,
      episode_length: int,
      payout_matrix: chex.Array,
      num_npcs: int = 10,
      automatic_reset: bool = False,
      cyclic_npc_ordering: bool = False,
  ):
    self.BIG_NUMBER = 127
    self.asymmetric = False
    assert episode_length < self.BIG_NUMBER
    self.cyclic_npc_ordering = cyclic_npc_ordering
    self.automatic_reset = automatic_reset
    self._episode_length = episode_length
    if len(payout_matrix.shape) == 2:
      self.payout_matrix = jnp.stack(
          [payout_matrix.transpose(), payout_matrix], axis=2
      )
    else:
      self.payout_matrix = payout_matrix
    self._num_actions = payout_matrix.shape[0]
    self._num_states = self._num_actions**2 + 1
    self._num_npcs = num_npcs
    self._num_opponents = num_npcs + 1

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
  def num_npcs(self):
    return self._num_npcs

  @property
  def observation_spec(self):
    """Observation space for all agent."""
    return base.CompositeSpec((
        base.Spec(name="obs_game0", size=3, dtype="categorical"),
        base.Spec(
            name="obs_game1",
            size=self._num_states,
            dtype="categorical",
        ),
        base.Spec(
            name="next_npc_id", size=self._num_opponents, dtype="categorical"
        ),
    ))

  @property
  def action_spec(self):
    """Action space for a given agent."""
    return specs.DiscreteArray(self._num_actions)

  def _get_observation_single_game(
      self, state: IndirectIMGState, agent_id: int, action_only: bool = False
  ) -> jnp.ndarray:
    # Observation is always encoded from 1st person view.
    if action_only:
      return jax.lax.cond(
          state.step == 0,
          lambda: jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32),
          lambda: jnp.zeros(3).at[state.past_npc_actions[agent_id]].set(1.0),
      )
    else:
      return jax.lax.cond(
          state.step == 0,
          lambda: jnp.zeros(self._num_states).at[-1].set(1.0),
          lambda: (
              jnp.zeros(self._num_states)
              .at[
                  state.past_main_actions[agent_id] * self._num_actions
                  + state.past_npc_actions[agent_id]
              ]
              .set(1.0)
          ),
      )

  def _get_observation(
      self, state: IndirectIMGState
  ) -> typing.Dict[int, jnp.ndarray]:
    obs = {}
    for agent in self.agents:
      obs[agent] = jnp.concatenate(
          [
              self._get_observation_single_game(state, agent, action_only=True),
              self._get_observation_single_game(
                  state, 1 - agent, action_only=False
              ),
              jax.nn.one_hot(state.next_npc_id, self._num_opponents),
          ],
          axis=0,
      )
    return obs

  def reset(self, rng: chex.PRNGKey):
    npc_rng, step_rng, params_rng = jax.random.split(rng, 3)
    if self.cyclic_npc_ordering:
      next_npc_id_sampled = jnp.array(1, dtype=jnp.int32)
    else:
      next_npc_id_sampled = jax.random.randint(
          npc_rng, (), 1, self._num_npcs + 1
      )
    step_main_game = jax.random.randint(
        step_rng, (), 0, self.episode_length - 1
    )
    npc_params = (
        jax.random.uniform(params_rng, (self._num_npcs,)) > 0.5
    ).astype(jnp.float32)

    next_npc_id = jax.lax.cond(
        step_main_game == 0,
        lambda: jnp.array(0, dtype=jnp.int32),
        lambda: next_npc_id_sampled,
    )

    state = IndirectIMGState(
        step=0,
        past_main_actions={a: 0 for a in self.agents},
        past_npc_actions={a: 0 for a in self.agents},
        past_npc_ids=jnp.array(0, dtype=jnp.int32),
        next_npc_id=next_npc_id,
        done=False,
        payout_matrix=self.payout_matrix,
        step_main_game=step_main_game,
        npc_params=npc_params,
    )

    emission = base.TimeStep(
        observation=self._get_observation(state),
        reward={agent: 0.0 for agent in self.agents},
        discount={agent: 1.0 for agent in self.agents},
        infos={
            agent: {
                "step": state.step,
                "npc_id": state.past_npc_ids,
                "main_game_step": state.step_main_game,
            }
            for agent in self.agents
        },
    )
    return state, emission

  @functools.partial(jax.jit, static_argnums=(0,))
  def step(
      self,
      rng: chex.PRNGKey,
      state: IndirectIMGState,
      actions,
  ):

    actions = jax.tree.map(lambda x: x.squeeze(), actions)

    def _step(state):
      g0_a0, g1_a0 = (
          actions[0],
          actions[1],
      )  # Get the actions from the main agents.

      bern_rng, npc_rng = jax.random.split(rng)

      def get_npc_actions():
        actions = []
        rngs = jax.random.split(bern_rng, 2)
        for i, _ in enumerate(self.agents):
          npc_id = state.next_npc_id
          param = state.npc_params[npc_id - 1]
          action = jax.random.bernoulli(rngs[i], param).astype(int)
          actions.append(action)
        return tuple(actions)

      g0_a1, g1_a1 = jax.lax.cond(
          state.step == state.step_main_game,
          lambda: (actions[1], actions[0]),
          get_npc_actions,
      )

      step_count = state.step + 1
      done = step_count == self.episode_length

      def sample_npc_ids():
        if self.cyclic_npc_ordering:
          num_npcs_seen = jnp.where(
              step_count <= state.step_main_game,
              step_count,
              step_count - 1,
          )
          npc_id = (num_npcs_seen % self._num_npcs) + 1
          return npc_id
        else:
          next_npc_id_sampled = jax.random.randint(
              npc_rng, (), 1, self._num_npcs + 1
          )
          return next_npc_id_sampled

      def zero_npc_ids():
        return jnp.array(0, dtype=jnp.int32)

      next_npc_id = jax.lax.cond(
          step_count == state.step_main_game,
          zero_npc_ids,
          sample_npc_ids,
      )

      state = state.replace(
          step=step_count,
          past_main_actions={0: g0_a0, 1: g1_a0},
          past_npc_actions={0: g0_a1, 1: g1_a1},
          past_npc_ids=state.next_npc_id,
          next_npc_id=next_npc_id,
          done=done,
      )

      emissions = base.TimeStep(
          observation=self._get_observation(state),
          reward={
              0: jnp.where(
                  done,
                  0.0,
                  state.payout_matrix[g0_a0, g0_a1, 0],
              ),
              1: jnp.where(
                  done,
                  0.0,
                  state.payout_matrix[
                      g1_a0, g1_a1, 0
                  ],  # Agents 0 and 1 are both considered main agents, thus index 0.
              ),
          },
          discount={agent: 1.0 - done for agent in self.agents},
          infos={
              agent: {
                  "step": step_count,
                  "npc_id": state.past_npc_ids,
                  "main_game_step": state.step_main_game,
              }
              for agent in self.agents
          },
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
            infos={
                agent: {
                    "step": state.step,
                    "npc_id": state.past_npc_ids,
                    "main_game_step": state.step_main_game,
                }
                for agent in self.agents
            },
        )

    return jax.lax.cond(state.done, _empty_step, _step, state)


class MultiTaskIndirectIMG(IndirectIMG):
  """Iterated matrix games with changing payout matrix and NPCs.

  This environment is a generalization of the indirect matrix games where the
  payout matrix is sampled from a uniform distribution at the beginning of each
  episode.
  """

  def __init__(
      self,
      episode_length: int,
      payout_threshold: float = 2.0,
      num_npcs: int = 10,
      automatic_reset: bool = False,
      cyclic_npc_ordering: bool = False,
      discrete_payout_sampling: bool = False,
  ):
    super().__init__(
        episode_length=episode_length,
        payout_matrix=jnp.zeros((2, 2, 2), dtype=jnp.float32),
        num_npcs=num_npcs,
        automatic_reset=automatic_reset,
        cyclic_npc_ordering=cyclic_npc_ordering,
    )
    self.payout_threshold = payout_threshold
    self.discrete_payout_sampling = discrete_payout_sampling
    self.asymmetric = False

  @property
  def observation_spec(self):
    """Observation space for all agent."""
    obs_spec = super().observation_spec
    return base.CompositeSpec((
        *obs_spec.spaces,
        base.Spec("payout", 4, "continuous"),
    ))

  def _get_observation(self, state: IndirectIMGState):
    obs = super()._get_observation(state)
    return {
        agent: jnp.concatenate(
            [obs[agent], state.payout_matrix[:, :, 0].flatten()], axis=-1
        )
        for agent in self.agents
    }

  def reset(self, rng: chex.PRNGKey):
    rng, matrix_rng = jax.random.split(rng)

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

    state, emission = super().reset(rng)

    state = state.replace(payout_matrix=payout_matrix)

    emission = emission._replace(observation=self._get_observation(state))

    return state, emission

  @functools.partial(jax.jit, static_argnums=(0,))
  def step(
      self,
      rng: chex.PRNGKey,
      state: IndirectIMGState,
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
