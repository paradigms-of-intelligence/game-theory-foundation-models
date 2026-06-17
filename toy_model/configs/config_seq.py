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
from typing import Any, List, Mapping, Optional, Union
from flax.training import train_state as flax_train_state
import jax.numpy as jnp
from toy_model.environments import base
from toy_model.utils import common as common_srd

TrainState = flax_train_state.TrainState
Batch = Mapping[str, jnp.ndarray]
TrainOutput = tuple[TrainState, Any, jnp.ndarray]


@dc.dataclass
class ArchitectureConfig:
  type: str
  n_layers: int
  d_model: int = 64


@dc.dataclass
class GRUConfig(ArchitectureConfig):
  type: str = "gru"
  d_gru_hidden: int = 128
  d_hidden: int = 32
  n_layers: int = 1
  learn_initial_state: bool = False
  initial_state_init_stddev: float = 1.0


@dc.dataclass
class SimpleRNNConfig(ArchitectureConfig):
  type: str = "rnn"
  d_rnn_hidden: int = 128
  d_hidden: int = 32
  n_layers: int = 1
  learn_initial_state: bool = False
  initial_state_init_stddev: float = 1.0
  recurrent_kernel_init_scale: float = 1.0
  kernel_init_scale: float = 1.0
  bias_init_value: float = 0.0


@dc.dataclass
class OptimizerConfig:
  optimizer: str = "adamw"
  lr: float = 1e-2
  weight_decay: float = 0.01
  clip_grad: bool = True
  clip_norm: float = 1.0
  b1: float = 0.9
  b2: float = 0.98
  eps: float = 1e-5


@dc.dataclass
class ModelConfig:
  architecture: ArchitectureConfig = dc.field(default_factory=SimpleRNNConfig)

  # Optimizer config
  optimizer: OptimizerConfig = dc.field(default_factory=OptimizerConfig)

  # Readout and embedding
  n_readout_layer: int = 1
  # Output kernel initialization. Especially important if the output head is
  # the only layer in the model.
  output_kernel_init: str = "zeros"
  output_kernel_init_stddev: float = 1.0
  seq_prefix_names: Optional[List[str]] = None
  # To be set by the environment.
  d_action: Optional[int] = None
  d_obs: Optional[int] = None
  obs_spec: Optional[Union[base.Spec, base.CompositeSpec]] = None


@dc.dataclass
class AutoregressiveModelConfig(ModelConfig):
  architecture: ArchitectureConfig = dc.field(default_factory=GRUConfig)


@dc.dataclass
class TrainingConfig:
  shuffle_buffer_size: int = 1024 * 1024
  num_epochs: int = 1
  batch_size: int = 256
  log_every_n: int = 100
  ckpt_every_n: int = 25000
  num_updates: Optional[int] = None
  obs_loss_components: Optional[tuple[str, ...]] = None


@dc.dataclass
class Config(common_srd.ProjectConfig):

  output_dir: Optional[str] = None

  model: AutoregressiveModelConfig = dc.field(
      default_factory=AutoregressiveModelConfig
  )
  training: TrainingConfig = dc.field(default_factory=TrainingConfig)

  episode_length: Optional[int] = (
      None  # Do not set directly, this will be populated
  )
