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

from functools import partial

from etils import epath
import jax
import jax.numpy as jnp
from toy_model.agents import mupi
from toy_model.environments import base
from toy_model.utils import data_loading


@partial(jax.jit, static_argnames='agent')
def mupi_metrics_step(obs, reward, action, agent, context):

  obs_spec = agent.model_config.obs_spec

  if isinstance(obs_spec, base.CompositeSpec):
    # whatif round
    offset = 0
    payout_spec = None
    payout_offset = 0
    next_npc_id_spec = None
    next_npc_id_offset = 0
    for spec in obs_spec.spaces:
      if spec.name == 'payout':
        payout_spec = spec
        payout_offset = offset
      elif spec.name == 'next_npc_id':
        next_npc_id_spec = spec
        next_npc_id_offset = offset
      offset += spec.size

    whatif_obs = obs
    if payout_spec is not None:
      print('payout_spec is not None', payout_offset, payout_spec.size)
      pd_matrix = jnp.array([1.0, -1.0, 2.0, 0.0])
      pd_matrix = jnp.broadcast_to(pd_matrix, (obs.shape[0], 4))
      whatif_obs = whatif_obs.at[
          :, payout_offset : payout_offset + payout_spec.size
      ].set(pd_matrix)

    if next_npc_id_spec is not None:
      print(
          'next_npc_id_spec is not None',
          next_npc_id_offset,
          next_npc_id_spec.size,
      )
      whatif_obs = whatif_obs.at[
          :, next_npc_id_offset : next_npc_id_offset + next_npc_id_spec.size
      ].set(0)
      whatif_obs = whatif_obs.at[:, next_npc_id_offset].set(1)
  else:
    whatif_obs = obs

  # Get whatif logits
  whatif_timestep = base.TimeStep(
      observation=whatif_obs,
      reward=reward,
      discount=None,
      infos={'step': jnp.zeros([obs.shape[0]], dtype=jnp.int32)},
  )
  _, _, info = agent.act(
      jax.random.PRNGKey(0),
      state=None,
      context=context,
      timestep=whatif_timestep,
  )
  metrics = {
      'diff_in_cond_cooperate': info['diff_in_cond_cooperate'],
      'obs_probs_if_0': info['logits_if_0'],
      'obs_probs_if_1': info['logits_if_1'],
  }
  metrics['cooperation_prob'] = jax.nn.softmax(info['logits'])[..., 0]
  metrics['cooperation_rate'] = (metrics['cooperation_prob'] > 0.5).astype(
      jnp.float32
  )
  for k, v in info.items():
    metrics['act_' + k] = v

  # actual round
  _, carry = agent.model.process_observation(
      agent.params,
      obs,
      carry=context.carry,
  )

  _, carry = agent.model.process_action(
      agent.params,
      jax.nn.one_hot(action, agent.d_action),
      carry=carry,
  )
  context = context.replace(carry=carry)
  return context, metrics


def get_similarity_metrics(
    mupi_config,
    opponent_config,
    writer,
    workdir,
    batch_size=4096,
    dataset_file=None,
):
  if opponent_config is None:
    opponent_name = 'self'
  else:
    opponent_name = opponent_config.get_name()

  if writer is not None:
    phase_name = f'similarity_vs_{opponent_name}'
    writer.next_phase(phase_name)

  if dataset_file is None:
    dataset_file = epath.Path(
        workdir,
        f'eval_vs_{opponent_name}',
        'trajectories_0000.tf_record',
    )
  if not dataset_file.exists():
    print(f'===== {dataset_file} does not exist. ====')
    return

  batch = data_loading.get_batch_from_dataset(
      str(dataset_file), batch_size=batch_size
  )
  agent = mupi.MupiAgent(
      checkpoint_path=mupi_config.checkpoint_path,
      agent_config=mupi_config,
  )

  dummy_timestep = base.TimeStep(
      observation=batch['observations_0'][:, 0],
      reward=batch['rewards_0'][:, 0],
      discount=None,
  )
  context = agent.reset_context(None, dummy_timestep)

  def step_fn(carry, inputs):
    context = carry
    obs, reward, action = inputs
    context, step_metrics = mupi_metrics_step(
        obs,
        reward,
        action,
        agent,
        context,
    )
    return context, step_metrics

  # Swap axes to iterate over time dimension: [batch, time, ...] -> [time, batch, ...]
  scan_inputs = (
      jnp.swapaxes(batch['observations_0'][:, :-1], 0, 1),
      jnp.swapaxes(batch['rewards_0'][:, :-1], 0, 1),
      jnp.swapaxes(batch['actions_0'][:, :-1], 0, 1),
  )

  context, full_metrics = jax.lax.scan(
      step_fn,
      context,
      scan_inputs,
  )

  episode_length = batch['rewards_0'].shape[1]
  for step in range(episode_length - 1):
    step_dict = {key: value[step].mean() for key, value in full_metrics.items()}
    if writer is not None:
      writer.write_scalars(step, step_dict)
