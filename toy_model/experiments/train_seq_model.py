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
import os
from typing import Any, Callable, Dict, List, Optional, Union

from etils import epath
from flax.training import train_state
import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint
from toy_model.configs import config_seq as config_lib
from toy_model.environments import base
from toy_model.utils import csv_writer
from toy_model.utils import data_loading
from toy_model.utils import model as model_utils


def train_step(
    train_state_: train_state.TrainState,
    batch: Dict[str, jnp.ndarray],
    obs_spec: Union[base.Spec, base.CompositeSpec],
    d_action: int,
    compute_metrics: bool = False,
    obs_loss_components: Optional[tuple[str, ...]] = None,
):
  # Forward and backward passes
  (train_loss, aux), grads = jax.value_and_grad(fwd_and_loss_fn, has_aux=True)(
      train_state_.params,
      apply_fn=train_state_.apply_fn,
      batch=batch,
      obs_spec=obs_spec,
      d_action=d_action,
      compute_metrics=compute_metrics,
      obs_loss_components=obs_loss_components,
  )
  # Update the parameters
  updates, opt_state = train_state_.tx.update(
      updates=grads, state=train_state_.opt_state, params=train_state_.params
  )
  params = optax.apply_updates(train_state_.params, updates)
  train_state_ = train_state_.replace(
      params=params,
      opt_state=opt_state,
  )

  return train_loss, train_state_, aux


def fwd_and_loss_fn(
    params: Dict[str, Any],
    apply_fn: Callable,
    batch: Dict[str, jnp.ndarray],
    obs_spec: Union[base.Spec, base.CompositeSpec],
    d_action: int,
    compute_metrics: bool = False,
    obs_loss_components: Optional[tuple[str, ...]] = None,
):
  cur_obs = {
      # [B, 2 * T - 1, 2]
      'obs': batch['observations_0'].astype(jnp.float32),
      'actions': jax.nn.one_hot(batch['actions_0'], d_action),
  }

  # [B, T]
  pred_obs, pred_actions = apply_fn(params, x=cur_obs)

  # Remove last action for loss and accuracy computation.
  pred_actions = pred_actions[:, :-1]
  # The observation prediction we get for the last action input does not have
  # a target, so we drop it.
  pred_obs = pred_obs[:, :-1]

  acc_dict = {}
  target_obs = batch['observations_0'][:, 1:]

  modified_obs_spec = model_utils.get_modified_obs_spec(obs_spec)
  if isinstance(obs_spec, base.CompositeSpec):
    start_idx = 0
    sliced_parts = []
    for spec in obs_spec.spaces:
      part = target_obs[..., start_idx : start_idx + spec.size]
      if spec.name in ['obs', 'obs_game0', 'obs_game1']:
        # Do not predict the "start state"
        part = part[..., :-1]
      sliced_parts.append(part)
      start_idx += spec.size
    target_obs = jnp.concatenate(sliced_parts, axis=-1)
  else:
    target_obs = target_obs[..., :-1]

  obs_loss, obs_metrics = model_utils.compute_obs_loss(
      pred_obs, target_obs, modified_obs_spec, obs_loss_components
  )
  acc_dict.update(obs_metrics)

  target_actions = jax.nn.one_hot(batch['actions_0'], d_action)[:, :-1]
  action_loss = jnp.mean(
      optax.safe_softmax_cross_entropy(
          pred_actions,
          target_actions,
      )
  )
  acc_dict['action_acc'] = pred_actions.argmax(-1) == target_actions.argmax(-1)

  loss = obs_loss + action_loss

  if not compute_metrics:
    return loss, {}

  scalar_metrics = {}

  for key, val in acc_dict.items():
    scalar_metrics[key] = val.mean()

  scalar_metrics['action_loss'] = action_loss
  scalar_metrics['obs_loss'] = obs_loss
  scalar_metrics['model_acc'] = (
      scalar_metrics['obs_acc'] + scalar_metrics['action_acc']
  ) / 2

  return loss, scalar_metrics


compiled_train_step = jax.jit(
    train_step,
    static_argnames=(
        'obs_spec',
        'd_action',
        'compute_metrics',
        'obs_loss_components',
    ),
)


def train_seq_model(
    config: config_lib.Config,
    writer: csv_writer.CSVWriter,
    workdir: epath.Path,
    dataset_paths: List[str],
    rng_key,
):

  init_key, shuffle_key = jax.random.split(rng_key)
  seed_shuffle_buffer, seed_shuffle_file_list = jax.random.randint(
      shuffle_key, shape=(2,), minval=0, maxval=1_000_000_000
  )
  seed_shuffle_buffer = int(seed_shuffle_buffer)
  seed_shuffle_file_list = int(seed_shuffle_file_list)
  num_epochs = config.training.num_epochs

  dataset = data_loading.create_tf_dataset(
      dataset_dirs=dataset_paths,
      batch_size=config.training.batch_size,
      shuffle_buffer_size=config.training.shuffle_buffer_size,
      seed_shuffle_buffer=seed_shuffle_buffer,
      seed_shuffle_file_list=seed_shuffle_file_list,
      repeat_count=num_epochs,
  )

  model = model_utils.get_model(config.model)

  dummy_seq = {
      'obs': jnp.zeros(
          (1, config.episode_length, config.model.d_obs),
          dtype=jnp.float32,
      ),
      'actions': jnp.zeros(
          (1, config.episode_length, config.model.d_action),
          dtype=jnp.float32,
      ),
  }

  params = model.init(init_key, dummy_seq)

  optimizer = model_utils.get_optimizer(config.model.optimizer)

  orbax_checkpointer = orbax.checkpoint.PyTreeCheckpointer()
  options = orbax.checkpoint.CheckpointManagerOptions(
      max_to_keep=3, create=True, enable_async_checkpointing=False
  )

  abs_ckpt_path = os.path.abspath(f'{str(workdir)}/checkpoints/')
  print(f'Checkpoint path: {abs_ckpt_path}')
  checkpoint_manager = orbax.checkpoint.CheckpointManager(
      abs_ckpt_path, orbax_checkpointer, options
  )

  train_state_ = train_state.TrainState.create(
      apply_fn=model.apply,
      params=params,
      tx=optimizer,
  )

  num_updates = 0
  logging_steps = 0
  for batch in dataset:
    batch = data_loading.convert_batch_to_jnp(batch)
    compute_metrics = num_updates % config.training.log_every_n == 0
    loss, train_state_, scalar_metrics = compiled_train_step(
        train_state_,
        batch=batch,
        obs_spec=config.model.obs_spec,
        d_action=config.model.d_action,
        compute_metrics=compute_metrics,
        obs_loss_components=config.training.obs_loss_components,
    )

    if (num_updates + 1) % config.training.ckpt_every_n == 0:
      print('Checkpointing...')
      checkpoint_manager.save(
          num_updates,
          {'params': train_state_.params, 'config': dc.asdict(config)},
      )

    if compute_metrics:
      print(
          f'[{num_updates:05d}]:'
          f' Loss: {loss:.4f};  Model acc: {scalar_metrics["model_acc"]:.4f}; '
          f' Action loss: {scalar_metrics["action_loss"]:.4f};  Obs loss:'
          f' {scalar_metrics["obs_loss"]:.4f};  Obs acc:'
          f' {scalar_metrics["obs_acc"]:.4f};  Action acc:'
          f' {scalar_metrics["action_acc"]:.4f}; '
      )

      log_dict = {
          'train_loss': loss,
      }
      log_dict.update(scalar_metrics)

      if writer:
        writer.write_scalars(logging_steps, log_dict)
      logging_steps += 1

    num_updates += 1
    if (
        config.training.num_updates is not None
        and num_updates >= config.training.num_updates
    ):
      break

  checkpoint_manager.save(
      num_updates, {'params': train_state_.params, 'config': dc.asdict(config)}
  )

  checkpoint_manager.wait_until_finished()
