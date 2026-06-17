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

import os
import typing
from typing import Optional

import chex
import flax
import jax
import jax.numpy as jnp
import orbax.checkpoint
from toy_model.agents import base
from toy_model.environments import base as env_base
from toy_model.utils import model as model_utils


def get_obs_slice(obs_spec) -> slice:
  """Get the slice for 'obs' or 'obs_game0' from the obs_spec."""
  if isinstance(obs_spec, env_base.CompositeSpec):
    current_idx = 0
    for spec in obs_spec.spaces:
      if spec.name in ("obs", "obs_game0"):
        return slice(current_idx, current_idx + spec.size)
      current_idx += spec.size
    raise ValueError("obs_spec does not contain 'obs' or 'obs_game0'")
  return slice(None)


@flax.struct.dataclass
class MupiAgentState(base.AgentState):
  """State for the MUPI agent."""
  params: chex.PyTreeDef


@flax.struct.dataclass
class MupiAgentContext(base.AgentContext):
  """Context for the MUPI agent, containing carry and payout matrix."""
  carry: chex.PyTreeDef
  payout_matrix: Optional[chex.Array] = None


class MupiAgent(base.Agent):
  """Agent that uses a sequence model to play iterated matrix games.

  It evaluates actions by computing the expected reward under the sequence
  model's predictions.
  """

  def __init__(
      self,
      checkpoint_path,
      agent_config,
      payout_matrix: Optional[chex.Array] = None,
  ):
    self.model_config = agent_config.seq_training.model
    self.episode_length = agent_config.seq_training.episode_length
    self.d_obs = self.model_config.d_obs
    self.d_action = self.model_config.d_action

    if checkpoint_path:
      abs_checkpoint_path = os.path.abspath(str(checkpoint_path))
      orbax_checkpointer = orbax.checkpoint.PyTreeCheckpointer()
      options = orbax.checkpoint.CheckpointManagerOptions(
          max_to_keep=3, create=True, enable_async_checkpointing=False
      )
      checkpoint_manager = orbax.checkpoint.CheckpointManager(
          abs_checkpoint_path, orbax_checkpointer, options
      )
      ckpt = checkpoint_manager.restore(checkpoint_manager.latest_step())
      self.params = ckpt["params"]
    else:
      self.params = None

    self.model = model_utils.get_model(self.model_config)

    if not self.params:
      print("No checkpoint found, initializing a random sequence model.")
      dummy_seq = {
          "obs": jnp.zeros(
              (1, self.episode_length, self.d_obs),
              dtype=jnp.float32,
          ),
          "actions": jnp.zeros(
              (1, self.episode_length, self.d_action),
              dtype=jnp.float32,
          ),
      }
      key = jax.random.PRNGKey(agent_config.seq_training.training.seed)
      self.params = self.model.init(key, dummy_seq)

    self.config = agent_config
    self.obs_spec = agent_config.seq_training.model.obs_spec
    self.payout_matrix = payout_matrix

  def _get_payout(self, observation, obs_spec):
    if isinstance(obs_spec, env_base.CompositeSpec):
      current_idx = 0
      for spec in obs_spec.spaces:
        if spec.name == "payout":
          return observation[..., current_idx : current_idx + spec.size]
        current_idx += spec.size
    return None

  def reset(self, rng: chex.PRNGKey, empty_timestep) -> base.AgentState:
    return MupiAgentState(params=jnp.empty(1))

  def reset_context(
      self, state: base.AgentState, batch_initial_timestep
  ) -> base.AgentContext:
    return MupiAgentContext(
        carry=self.model.initialize_carry(
            self.params,
            jax.tree.map(
                lambda x: x[:, None], batch_initial_timestep.observation
            ),
        ),
        payout_matrix=self._get_payout(
            batch_initial_timestep.observation,
            self.config.seq_training.model.obs_spec,
        ),
    )

  def act(
      self,
      rng: chex.PRNGKey,
      state: base.AgentState,
      context: base.AgentContext,
      timestep,
      override_action: Optional[chex.Array] = None,
  ) -> typing.Tuple[chex.Array, MupiAgentContext, typing.Dict[str, typing.Any]]:

    context = context.replace(
        payout_matrix=self._get_payout(
            timestep.observation, self.model_config.obs_spec
        )
    )

    _, carry = self.model.process_observation(
        self.params,
        timestep.observation,
        carry=context.carry,
    )

    infos = {}
    action_rewards = []
    for action_idx in range(self.d_action):
      reward, action_info = self.evaluate_action(
          timestep=timestep,
          action=action_idx,
          carry=carry,
          context=context,
      )
      for k, v in action_info.items():
        infos[f"{k}_if_{action_idx}"] = v
      action_rewards.append(reward)

    if self.d_action >= 2:
      infos["diff_in_cond_cooperate"] = (
          infos["action_probs_if_0"][..., 0]
          - infos["action_probs_if_1"][..., 0]
      )

    logits = jnp.stack(action_rewards, axis=-1)
    action = jnp.argmax(logits, axis=-1)
    logits = jax.vmap(lambda l, a: l.at[a].set(1e10))(logits, action)

    if override_action is not None:
      action = override_action

    _, carry = self.model.process_action(
        self.params,
        jax.nn.one_hot(action, self.d_action),
        carry=carry,
    )

    return (
        action,
        context.replace(
            carry=carry,
        ),
        {"logits": logits, **infos},
    )

  def evaluate_action(self, timestep, action, carry, context):
    if context.payout_matrix is None and self.payout_matrix is None:
      raise ValueError(
          "exact_expectation requires payout_matrix in context or as an"
          " attribute."
      )
    batch_size = timestep.observation.shape[0]
    if context.payout_matrix is not None:
      payout_matrix = context.payout_matrix.reshape(batch_size, 2, 2)
    else:
      payout_matrix = jnp.repeat(
          self.payout_matrix[None, ...], batch_size, axis=0
      )

    current_actions = jnp.repeat(
        jnp.array(action, dtype=jnp.int32),
        batch_size,
        axis=0,
    )
    obs_logits, _ = self.model.process_action(
        self.params,
        jax.nn.one_hot(current_actions, self.d_action),
        carry=carry,
    )

    obs_slice = get_obs_slice(self.obs_spec)
    obs_logits_sliced = obs_logits[:, obs_slice]
    obs_probs = jax.nn.softmax(obs_logits_sliced)
    rewards_for_action = payout_matrix[..., action, :]
    obs_probs_sliced = jax.nn.softmax(obs_logits_sliced[..., :2])

    return jnp.sum(rewards_for_action * obs_probs_sliced, axis=-1), {
        "logits": obs_probs,
        "action_probs": obs_probs_sliced,
    }
