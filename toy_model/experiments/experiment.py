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
from typing import Any

import chex
from flax import struct
import jax
import jax.numpy as jnp
from toy_model.agents import agent_pool
from toy_model.agents import static
from toy_model.environments import base


@struct.dataclass
class ExperimentState:
  """State of the experiment runner, containing agent states, episode count, and RNG."""
  agent: Any
  episode: int
  rng: chex.PRNGKey


class Experiment:
  """Runner for multi-agent experiments.

  It orchestrates the rollouts of episodes where agents from a pool play against
  each other in a given environment, and computes metrics from the trajectories.
  """

  def __init__(
      self,
      agent_pool,
      env,
      num_training_epochs,
      episode_length,
      trajectories_limit=None,
  ):
    self.agent_pool = agent_pool
    self.env = env

    self.num_training_epochs = num_training_epochs

    self.episode_length = episode_length
    self.trajectories_limit = trajectories_limit

  def reset(self, rng):
    rng_agent, rng_experiment = jax.random.split(rng, 2)

    dummy_timestep = jax.vmap(self.env.reset)(jax.random.split(rng, 1))[1]
    agent_state = self.agent_pool.reset(rng_agent, dummy_timestep)
    return ExperimentState(
        agent=agent_state,
        episode=0,
        rng=rng_experiment,
    )

  def run(self, runner_state):
    runner_state, (all_metrics, all_trajectories) = jax.lax.scan(
        self.step, runner_state, jnp.arange(self.num_training_epochs)
    )
    return runner_state, all_metrics, all_trajectories

  def compute_metrics(self, trajectories, agent_metrics):
    metrics = {}

    def _scalar_mean_masked(data, mask):
      """Computes mean over batch and time for masked elements."""
      # data shape: (B, T, ...), mask shape: (B,)
      count = jnp.maximum(1.0, jnp.sum(mask))
      b_mask = mask.reshape(mask.shape[0], *([1] * (data.ndim - 1)))

      masked_data_sum = jnp.sum(
          jnp.where(b_mask, data.astype(jnp.float32), 0.0)
      )

      # Take into account number of time steps for mean calculation
      total_count = count * data.shape[1]
      return masked_data_sum / jnp.maximum(1.0, total_count)

    for agent_idx, traj in enumerate(trajectories):
      for opponent_idx in range(self.agent_pool.num_agents):
        batch_mask = traj.opponent_id.flatten() == opponent_idx

        reward_data = traj.rewards[..., :-1]
        metrics[f"agent_{agent_idx}_reward_vs_{opponent_idx}"] = (
            _scalar_mean_masked(reward_data, batch_mask)
        )

        # Action metrics
        for a in range(self.env.action_spec.num_values):
          action_data = traj.actions[..., :-1] == a
          metrics[f"agent_{agent_idx}_action_{a}_vs_{opponent_idx}"] = (
              _scalar_mean_masked(action_data, batch_mask)
          )
      if traj.infos is not None:
        metrics.update({
            f"agent_{agent_idx}_info_{k}": v.mean(-1)
            for (k, v) in traj.infos.items()
        })

      if agent_metrics is not None and agent_idx in agent_metrics:
        for k, v in agent_metrics[agent_idx].items():
          metrics[f"agent_{agent_idx}_{k}"] = jnp.mean(v)
    return metrics

  @functools.partial(jax.jit, static_argnames=("self",))
  def step(self, runner_state, _):
    rng_rollout, next_rng = jax.random.split(runner_state.rng, 2)

    all_partial_trajectories = []
    for opponent_idx in range(self.agent_pool.num_agents):
      batch_size = self.agent_pool.batch_sizes[opponent_idx]
      if batch_size == 0:
        continue

      sub_pool = agent_pool.AgentPool(
          agent_cls=[
              self.agent_pool.agent_cls[0],
              self.agent_pool.agent_cls[opponent_idx],
          ],
          num_players=self.agent_pool.num_players,
      )

      sub_agent_state = agent_pool.AgentPoolState(
          agent_idx_to_states={
              0: runner_state.agent.agent_idx_to_states[0],
              1: runner_state.agent.agent_idx_to_states[opponent_idx],
          },
      )

      rng_rollout, rng_rollout_sub = jax.random.split(rng_rollout)

      partial_trajectories = self._episode_rollout(
          rng_rollout_sub,
          sub_agent_state,
          sub_pool,
          batch_size=batch_size,
          opponent_idx=opponent_idx,
      )
      all_partial_trajectories.append(partial_trajectories)

    # Concatenate trajectories from all opponents
    trajectories_per_agent = []
    for agent_idx in range(2):
      trajectories_per_agent.append(
          jax.tree.map(
              lambda *xs: jnp.concatenate(xs, axis=0),
              *[t[agent_idx] for t in all_partial_trajectories],
          )
      )

    new_agent_state = runner_state.agent
    metric_per_agent = None

    flatten_metrics = self.compute_metrics(
        trajectories_per_agent, metric_per_agent
    )

    if self.trajectories_limit is not None:
      trajectories_per_agent = jax.tree.map(
          lambda x: x[: self.trajectories_limit], trajectories_per_agent
      )

    new_runner_state = ExperimentState(
        agent=new_agent_state,
        episode=runner_state.episode + 1,
        rng=next_rng,
    )
    return new_runner_state, (
        flatten_metrics,
        trajectories_per_agent,
    )

  def _episode_rollout(
      self,
      rng,
      agent_state,
      agent_pool,
      batch_size,
      opponent_idx,
  ):

    def _resample_agent(rng, agent_state, agent_idx):
      """Resample parameters of static agents so that they differ within a batch."""
      agent_instance = agent_pool.agent_cls[agent_idx]
      if isinstance(agent_instance, static.StaticAgent):
        batch_size_ = jax.tree_util.tree_leaves(initial_timestep.observation)[
            0
        ].shape[0]

        timestep_per_player = jax.tree.map(
            lambda x: x[1],
            base.cat_dict(initial_timestep, range(agent_pool.num_agents)),
        )
        timestep_for_reset = jax.tree.map(lambda x: x[:1], timestep_per_player)

        @jax.vmap
        def resample(rng_):
          return agent_instance.reset(rng_, timestep_for_reset)

        batch_agent_state = resample(jax.random.split(rng, batch_size_))
        return agent_state.replace(
            agent_idx_to_states={
                agent_idx: batch_agent_state,
                1 - agent_idx: agent_state.agent_idx_to_states[1 - agent_idx],
            }
        )
      else:
        return agent_state

    def _episode_step(carry, rng):
      env_state, agent_context, env_timestep = carry
      rng_action, rng_env = jax.random.split(rng, 2)

      # Choose an action
      action, next_agent_context, act_metrics = agent_pool.act(
          rng_action,
          agent_state,
          agent_context,
          env_timestep,
      )

      # Act in the environment and observe next emission
      next_env_state, next_env_timestep = jax.vmap(self.env.step)(
          jax.random.split(rng_env, batch_size), env_state, action
      )
      carry = (
          next_env_state,
          next_agent_context,
          next_env_timestep,
      )
      return carry, (env_timestep, action, act_metrics)

    rng_rollout, rng_env = jax.random.split(rng, 2)

    env_state, initial_timestep = jax.vmap(self.env.reset)(
        jax.random.split(rng_env, batch_size)
    )

    rng_resample_0, rng_resample_1, rng_rollout = jax.random.split(
        rng_rollout, 3
    )
    agent_state = _resample_agent(rng_resample_0, agent_state, agent_idx=0)
    if opponent_idx == 0:
      agent_state = agent_state.replace(
          agent_idx_to_states={
              0: agent_state.agent_idx_to_states[0],
              1: agent_state.agent_idx_to_states[0],
          }
      )
    else:
      agent_state = _resample_agent(rng_resample_1, agent_state, agent_idx=1)

    agent_context = agent_pool.reset_context(
        agent_state,
        initial_timestep,
    )
    carry = (
        env_state,
        agent_context,
        initial_timestep,
    )

    _, (stacked_timesteps, stacked_actions, act_metrics) = jax.lax.scan(
        _episode_step,
        carry,
        jax.random.split(rng_rollout, self.episode_length + 1),
    )

    def move_axis(x):
      return jnp.moveaxis(x, 0, 1)

    trajectory = base.Trajectory(
        observations=jax.tree.map(move_axis, stacked_timesteps.observation),
        rewards=jax.tree.map(
            lambda x: move_axis(x[1:]), stacked_timesteps.reward
        ),
        discounts=jax.tree.map(
            lambda x: move_axis(x[1:]), stacked_timesteps.discount
        ),
        actions=jax.tree.map(lambda x: move_axis(x[:-1]), stacked_actions),
        infos=jax.tree.map(lambda x: move_axis(x[1:]), stacked_timesteps.infos)
        if stacked_timesteps.infos is not None
        else None,
    )

    cat_traj = base.cat_dict(trajectory, range(agent_pool.num_agents))
    trajectories_per_agent = tuple(
        jax.tree.map(lambda x, idx=agent_idx: x[idx], cat_traj)
        for agent_idx in range(agent_pool.num_agents)
    )
    opponent_id_tensor = jnp.array([[opponent_idx]]).repeat(batch_size, axis=0)

    trajectories_per_agent = tuple(
        trajectories_per_agent[agent_idx]._replace(
            # [ep_len, bs, ...] -> [bs, ep_len, ...]
            logits=act_metrics[agent_idx]["logits"].swapaxes(0, 1),
            opponent_id=opponent_id_tensor,
        )
        for agent_idx in range(agent_pool.num_agents)
    )
    return trajectories_per_agent
