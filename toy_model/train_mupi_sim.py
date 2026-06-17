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

from collections.abc import Sequence
import copy
import dataclasses as dc
import os
import pprint
import random

from absl import app
from absl import flags
from etils import epath
from flax import traverse_util
import jax
from ml_collections import config_flags
import numpy as np
import tensorflow as tf
from toy_model.configs import config_mupi
from toy_model.experiments import sample_dataset
from toy_model.experiments import train_seq_model
from toy_model.utils import csv_writer
from toy_model.utils import prefix_writer
from toy_model.utils import similarity_metrics
from toy_model.utils import train_utils

FLAGS = flags.FLAGS

_CONFIG = config_flags.DEFINE_config_dataclass(
    name="cfg",
    config=config_mupi.Config(),
    help_string="Experiment configuration.",
    parse_fn=config_mupi.Config.parse_config,
)


def setup_phase(workdir: epath.Path, writer, phase_name: str) -> epath.Path:
  print(f"===== {phase_name.capitalize()} =====")
  phase_workdir = workdir / phase_name
  phase_workdir.mkdir(parents=True, exist_ok=True)
  writer.next_phase(phase_name)
  return phase_workdir


def main(argv: Sequence[str]) -> None:
  del argv
  config = _CONFIG.value
  config.output_dir = config.output_dir

  absolute_output_dir = os.path.abspath(config.output_dir)
  epath.Path(absolute_output_dir).mkdir(parents=True, exist_ok=True)
  workdir = epath.Path(absolute_output_dir)
  workdir.mkdir(parents=True, exist_ok=True)
  writer = csv_writer.create_default_writer(workdir)

  config_dict = dc.asdict(config)
  with (workdir / "config.txt").open("w") as f:
    f.write(pprint.pformat(config_dict))

  hparams = traverse_util.flatten_dict({"cfg": config_dict}, sep=".")
  writer.write_hparams(hparams)
  writer = prefix_writer.PrefixWriter(writer)

  # Set global random seeds.
  random.seed(config.seed)
  np.random.seed(config.seed)
  tf.random.set_seed(config.seed)

  # Adjust d_obs, d_action, etc. depending on the environment.
  config.mupi.seq_training.model, env = train_utils.adapt_config_to_env(
      config.initial_data_gathering, config.mupi.seq_training.model
  )
  config.mupi.seq_training.episode_length = env.episode_length

  if config.initial_data_gathering.env_id == "MultiTaskIndirectIMG":
    config.mupi.seq_training.training.obs_loss_components = (
        "obs_game0",
        "obs_game1",
    )

  config.initial_data_gathering.agent_cls_0.model, _ = (
      train_utils.adapt_config_to_env(
          config.initial_data_gathering,
          config.initial_data_gathering.agent_cls_0.model,
      )
  )
  config.initial_data_gathering.agent_cls_1.model, _ = (
      train_utils.adapt_config_to_env(
          config.initial_data_gathering,
          config.initial_data_gathering.agent_cls_1.model,
      )
  )

  rng = jax.random.PRNGKey(config.seed)

  dataset_paths = []
  if config.dataset_dir is not None:
    print(
        "Skipping initial data gathering phase, using dataset from"
        f" {config.dataset_dir}"
    )
    dataset_paths.append(config.dataset_dir)
  else:
    phase_workdir = setup_phase(workdir, writer, "gather")
    initial_data_gathering_config = copy.deepcopy(config.initial_data_gathering)

    rng, gather_rng = jax.random.split(rng)
    sample_dataset.gather_dataset(
        initial_data_gathering_config, writer, phase_workdir, rng_key=gather_rng
    )
    dataset_paths.append(str(phase_workdir))

  # Train the sequential model
  phase_workdir = setup_phase(workdir, writer, "train")
  rng, train_rng = jax.random.split(rng)
  train_seq_model.train_seq_model(
      config.mupi.seq_training,
      writer,
      phase_workdir,
      dataset_paths,
      rng_key=train_rng,
  )

  config.mupi.checkpoint_path = phase_workdir / "checkpoints"

  # Evaluation
  for opponent_config in [None, config.initial_data_gathering.agent_cls_0]:
    mupi_config = copy.deepcopy(config.mupi)
    rng, eval_rng = jax.random.split(rng)
    sample_dataset.run_vs_phase(
        config.eval_config,
        mupi_config,
        opponent_config,
        writer,
        workdir,
        rng_key=eval_rng,
    )
    similarity_metrics.get_similarity_metrics(
        mupi_config=config.mupi,
        opponent_config=opponent_config,
        writer=writer,
        workdir=workdir,
        batch_size=min(
            4096,
            config.eval_config.batch_size,
        ),
    )


if __name__ == "__main__":
  app.run(main)
