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

import functools
from typing import Optional

import chex
import flax
import jax
import jax.numpy as jnp
from toy_model.agents import base


@flax.struct.dataclass
class StaticAgentState(base.AgentState):
  """State for a static agent."""
  actor_critic_params: chex.PyTreeDef


@flax.struct.dataclass
class StaticAgentContext(base.AgentContext):
  """Context for a static agent."""
  carry: chex.PyTreeDef


class StaticAgent(base.Agent):
  """Agent with static policies defined by an actor-critic network.

  This can represent standard strategies (like Tit-for-Tat, Cooperate, Defect)
  if the network is initialized with corresponding weights.
  """

  def __init__(
      self,
      actor_critic_network,
      deterministic: bool = False,
      random_action_prob: float = 0.0,
      d_action: Optional[int] = None,
  ):
    super().__init__()
    self.actor_critic_network = actor_critic_network
    self.deterministic = deterministic
    self.random_action_prob = random_action_prob
    self.d_action = d_action

  def reset(self, rng: chex.PRNGKey, empty_timestep):
    dummy_seq = {
        "obs": jax.tree.map(lambda x: x[:, None], empty_timestep.observation),
        "actions": jnp.zeros(
            (empty_timestep.observation.shape[0], 1, self.d_action),
            dtype=jnp.float32,
        ),
    }
    actor_critic_params = self.actor_critic_network.init(rng, dummy_seq)
    return StaticAgentState(
        actor_critic_params=actor_critic_params,
    )

  def reset_context(self, state, initial_timestep):

    def _apply_single(p, o):
      return self.actor_critic_network.initialize_carry(p, o)

    carry = jax.vmap(_apply_single, in_axes=(0, 0))(
        state.actor_critic_params,
        jax.tree.map(lambda x: x[:, None], initial_timestep.observation),
    )
    carry = jax.tree.map(
        lambda x: x.squeeze(axis=1), carry
    )  # _apply_single added an extra dimension
    return StaticAgentContext(
        carry=carry,
    )

  @functools.partial(jax.jit, static_argnames=("self",))
  def act(
      self,
      rng: chex.PRNGKey,
      state,
      context,
      timestep,
  ):
    """Returns the action and action distribution."""

    def _process_obs_single(p, o, c):
      logits, carry = self.actor_critic_network.process_observation(
          p,
          o[None, :],
          carry=jax.tree.map(lambda x: x[None, ...], c),
      )
      return logits.squeeze(0), jax.tree.map(lambda x: x.squeeze(0), carry)

    logits, carry = jax.vmap(_process_obs_single, in_axes=(0, 0, 0))(
        state.actor_critic_params,
        timestep.observation,
        context.carry,
    )

    distribution = jax.nn.log_softmax(logits)

    _, action_rng, eps_rng, random_rng = jax.random.split(rng, 4)

    if self.deterministic:
      action = jnp.argmax(distribution, axis=-1)
    else:
      action = jax.random.categorical(action_rng, distribution)

    should_overwrite = (
        jax.random.uniform(eps_rng, shape=action.shape)
        < self.random_action_prob
    )
    random_action = jax.random.randint(
        random_rng, shape=action.shape, minval=0, maxval=logits.shape[-1]
    )
    action = jnp.where(should_overwrite, random_action, action)

    def _process_act_single(p, a, c):
      _, next_carry = self.actor_critic_network.process_action(
          p,
          a[None, :],
          carry=jax.tree.map(lambda x: x[None, ...], c),
      )
      return jax.tree.map(lambda x: x.squeeze(0), next_carry)

    next_carry = jax.vmap(_process_act_single, in_axes=(0, 0, 0))(
        state.actor_critic_params,
        jax.nn.one_hot(action, logits.shape[-1]),
        carry,
    )

    return (
        action,
        context.replace(carry=next_carry),
        {"logits": distribution, "overwritten": should_overwrite},
    )
