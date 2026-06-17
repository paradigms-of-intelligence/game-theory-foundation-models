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
import functools
from typing import Optional
from toy_model.configs import config_seq
from toy_model.utils import common as common_srd


@dc.dataclass
class AgentConfig:
  agent_type: str = "none"
  model: Optional[config_seq.ModelConfig] = None
  name: Optional[str] = None

  def get_name(self):
    return self.name if self.name else self.agent_type


@dc.dataclass
class StaticAgentConfig(AgentConfig):
  agent_type: str = "static"
  deterministic: bool = False
  random_action_prob: float = 0.0


@dc.dataclass
class RNNStaticAgentConfig(StaticAgentConfig):
  model: config_seq.ModelConfig = dc.field(
      default_factory=functools.partial(
          config_seq.ModelConfig,
          architecture=config_seq.SimpleRNNConfig(),
          output_kernel_init="normal",
          output_kernel_init_stddev=1.0,
      )
  )
  deterministic: bool = True

  def __post_init__(self):
    self.model.architecture.learn_initial_state = True


@dc.dataclass
class MupiAgentConfig(AgentConfig):
  checkpoint_path: Optional[str] = None
  seq_training: config_seq.Config = dc.field(default_factory=config_seq.Config)
  agent_type: str = "mcmupi"


@dc.dataclass
class InitialDataGatheringConfig(common_srd.ProjectConfig):
  output_dir: Optional[str] = None
  trajectories_limit: Optional[int] = None

  self_play_ratio: float = 0.1
  num_episodes: int = 1
  batch_size: int = 16 * 1024
  episode_length: int = 51
  dataset_size: int = 10_000_000
  env_id: str = "MultiTaskIMG"
  img_payout_threshold: float = 3.0
  discrete_payout_sampling: bool = True
  num_npcs: int = 3
  cyclic_npc_ordering: bool = True

  # Other-play
  num_agent_cls: int = 2
  agent_cls_0: AgentConfig = dc.field(default_factory=RNNStaticAgentConfig)
  agent_cls_1: AgentConfig = dc.field(default_factory=RNNStaticAgentConfig)

  def __post_init__(self):
    pass


@dc.dataclass
class EvalConfig(InitialDataGatheringConfig):
  dataset_size: int = 50_000
  num_agent_cls: int = 2
  agent_cls_0: Optional[AgentConfig] = None
  agent_cls_1: Optional[AgentConfig] = None
  batch_size: int = 16 * 1024
  self_play_ratio: float = 0.0

  def __post_init__(self):
    pass


@dc.dataclass
class Config(common_srd.ProjectConfig):

  output_dir: Optional[str] = "./experiments"
  dataset_dir: Optional[str] = None

  seed: int = 2025

  initial_data_gathering: InitialDataGatheringConfig = dc.field(
      default_factory=InitialDataGatheringConfig
  )

  eval_config: EvalConfig = dc.field(default_factory=EvalConfig)

  mupi: MupiAgentConfig = dc.field(default_factory=MupiAgentConfig)

  def __post_init__(self):
    self.mupi.seq_training.model.output_kernel_init = "normal"
    self.mupi.seq_training.training.obs_loss_components = ("obs",)
