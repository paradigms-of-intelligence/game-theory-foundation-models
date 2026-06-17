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

import copy
import json
import math
import time
from typing import Dict, Optional

from etils import epath
import jax
import jax.numpy as jnp
import numpy as np
import tensorflow as tf
from toy_model.agents import agent_pool
from toy_model.configs import config_mupi
from toy_model.utils import prefix_writer
from toy_model.utils import train_utils

INT_MIN = -128
INT_MAX = 127


def _bytes_feature(value):
  """Returns a bytes_list from a string/byte."""
  return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def store_chunk(
    data: Dict[str, np.ndarray], save_path: str, start_idx: int, end_idx: int
):
  """Writes a chunk of trajectories to a TFRecord file."""
  options = tf.io.TFRecordOptions(compression_type="GZIP")
  writer = tf.io.TFRecordWriter(save_path, options=options)

  for i in range(start_idx, end_idx):
    features = {
        key: _bytes_feature(val[i].tobytes()) for key, val in data.items()
    }
    example = tf.train.Example(features=tf.train.Features(feature=features))
    writer.write(example.SerializeToString())
  writer.close()


def save_trajectories_in_chunks(
    trajectory_samples: Dict[str, np.ndarray],
    workdir: epath.Path,
):
  """Saves the trajectories in chunks of approximately 100MB."""
  max_file_size_bytes = 100 * 1024 * 1024  # 100 MB in bytes

  current_file_idx = len(list(workdir.glob("trajectories_*.tf_record")))

  # Get one sample to calculate size
  first_item_dict = {key: val[0] for key, val in trajectory_samples.items()}
  item_size_bytes = sum(val.nbytes for val in first_item_dict.values())

  total_items = len(next(iter(trajectory_samples.values())))
  items_per_file = max(1, max_file_size_bytes // item_size_bytes)
  current_item_start_idx = 0

  if current_file_idx == 0:
    # Save metadata of the dataset
    metadata = {}
    for key, value in trajectory_samples.items():
      metadata[key] = {"shape": value.shape[1:], "dtype": str(value.dtype)}
    metadata_path = workdir / "trajectories_metadata.json"
    with metadata_path.open("w") as f:
      json.dump(metadata, f)

  while current_item_start_idx < total_items:
    current_item_end_idx = min(
        current_item_start_idx + items_per_file, total_items
    )
    save_path = workdir / f"trajectories_{current_file_idx:04d}.tf_record"
    store_chunk(
        trajectory_samples,
        str(save_path),
        current_item_start_idx,
        current_item_end_idx,
    )
    current_file_idx += 1
    current_item_start_idx = current_item_end_idx

  return current_file_idx


def add_start_token(trajectory, start_token):
  # Add start token to each trajectory and remove last token.
  start_token = jnp.array(start_token).reshape([1] * trajectory.ndim)
  tiled_token = jnp.tile(start_token, (*trajectory.shape[:-1], 1))
  return jnp.concatenate([tiled_token, trajectory[..., :-1]], axis=-1)


def extract_trajectories(
    trajectories, suffix: str = ""
) -> Dict[str, jnp.ndarray]:
  """Extracts action and reward trajectories from the trajectories_matches.

  Args:
      trajectories_matches: A list of trajectory objects.
      main_cls: The main agent class key.

  Returns:
      Arrays of trajectories of shape (N, 3 * episode length).
  """
  batched_samples = {
      # Remove the last observation in each episode.
      f"observations_{suffix}": trajectories.observations[..., :-1, :],
      f"actions_{suffix}": trajectories.actions,
      f"rewards_{suffix}": trajectories.rewards,
  }

  if trajectories.opponent_id is not None:
    batched_samples["opponent_id"] = trajectories.opponent_id

  batched_samples = jax.tree.map(
      lambda x: jnp.swapaxes(x, 0, 1), batched_samples
  )
  for key, value in batched_samples.items():
    print(key, value.shape)
  return batched_samples


def can_cast_to_int8(value):
  INT_MIN = -128
  INT_MAX = 127
  return np.all(
      (value >= INT_MIN)
      & (value <= INT_MAX)
      & (value == np.floor(value))
      & (np.ceil(value) == value)
  )


def save_trajectories(
    trajectories_dict,
    workdir,
):

  if "env_states" in trajectories_dict:
    del trajectories_dict["env_states"]

  for key, value in trajectories_dict.items():
    # We need this if for gather_metrics, where there is no outer batch, i.e.
    # the dimension corresponding to num_parallel_batches is not there.

    # Observations starts from 0, rewards starts from 1, so we have to align.
    if key.startswith("rewards"):
      value = add_start_token(value, start_token=0)

    # Flatten the two dimensions [num_epochs, timesteps] into one.
    if value.ndim > 1:
      value = value.reshape(value.shape[0], -1, *value.shape[3:])

    value = np.array(value)
    if not key.startswith("rewards") and not key.startswith("obs"):
      assert can_cast_to_int8(value), f"Cannot cast {key} to int8"
      value = value.astype(np.int8)

    trajectories_dict[key] = value

  batch_size = next(iter(trajectories_dict.values())).shape[0]
  permutation = np.random.permutation(batch_size)
  for key in trajectories_dict:
    trajectories_dict[key] = trajectories_dict[key][permutation]

  save_trajectories_in_chunks(trajectories_dict, workdir)


def gather_dataset(
    config,
    writer,
    workdir,
    rng_key: jax.random.PRNGKey,
    pretrained_params=None,
    self_play=False,
):
  if workdir.exists():
    print(f"Cleaning up directory: {workdir}")
    for f in workdir.glob("trajectories_*.tf_record"):
      f.unlink()
    metadata_path = workdir / "trajectories_metadata.json"
    if metadata_path.exists():
      metadata_path.unlink()

  num_sampling_steps = math.ceil(config.dataset_size / config.batch_size)
  rng_keys = jax.random.split(rng_key, num_sampling_steps)

  runner, _ = train_utils.initialize_runner(config, rng_key=rng_key)

  def run_batch(rng_key):
    # Override the seed for each repetition.
    runner_state = runner.reset(rng_key)
    if pretrained_params is not None:
      # Only possible to override the agent states of agent class 0.
      runner_state.agent.agent_idx_to_states[0] = pretrained_params
      if self_play:
        runner_state.agent.agent_idx_to_states[1] = pretrained_params
    _, metrics, trajectories = runner.run(runner_state)
    trajectories_dict = {}
    for idx, trajectory in enumerate(trajectories):
      trajectories_dict.update(
          **extract_trajectories(trajectory, suffix=str(idx)),
      )
    return metrics, trajectories_dict

  run_batch = jax.jit(run_batch)

  all_metrics = []
  starting_idx = 0

  for batch_idx in range(starting_idx, num_sampling_steps):
    start_time = time.time()
    print(f"Sampling step: {batch_idx}")

    metrics, trajectories = run_batch(rng_keys[batch_idx])
    time_after_sampling = time.time()
    print(f"Sampling time: {time_after_sampling - start_time:.2f}s")

    all_metrics.append(metrics)

    save_trajectories(trajectories, workdir)
    print(f"Saving time: {time.time() - time_after_sampling:.2f}s")

  # Average over the sampling steps.
  all_metrics = jax.tree.map(
      lambda *arrays: jnp.mean(jnp.stack(arrays), axis=0), *all_metrics
  )

  # Reduce any remaining dimensions (like batch_size) to scalars per step.
  all_metrics = jax.tree.map(
      lambda x: x.mean(axis=tuple(range(1, x.ndim))) if x.ndim > 1 else x,
      all_metrics,
  )

  # Get the time dimension from the first metric.
  time_dim = next(iter(all_metrics.values())).shape[0]
  for step in range(time_dim):
    step_dict = {k: v[step] for k, v in all_metrics.items()}
    if writer:
      writer.write_scalars(step, step_dict)


def run_vs_phase(
    vs_config: config_mupi.InitialDataGatheringConfig,
    mupi_config: config_mupi.AgentConfig,
    opponent_config: Optional[config_mupi.AgentConfig],
    writer: prefix_writer.PrefixWriter,
    workdir: epath.Path,
    rng_key: jax.random.PRNGKey,
    pretrained_params: Optional[agent_pool.AgentPoolState] = None,
    save_dataset: bool = True,
):
  vs_config = copy.deepcopy(vs_config)
  vs_config.dataset_size = min(vs_config.dataset_size, 10_000)

  self_play = False
  if opponent_config is None:
    vs_config.self_play_ratio = 1.0
    phase_name = f"eval_vs_self"
    self_play = True
  else:
    phase_name = f"eval_vs_{opponent_config.get_name()}"

  phase_workdir = train_utils.setup_phase(workdir, writer, phase_name)
  vs_config.agent_cls_0 = mupi_config
  vs_config.agent_cls_1 = opponent_config
  if save_dataset:
    gather_dataset(
        vs_config,
        writer,
        phase_workdir,
        rng_key=rng_key,
        pretrained_params=pretrained_params,
        self_play=self_play,
    )

  # Return the path to the dataset.
  return str(phase_workdir)
