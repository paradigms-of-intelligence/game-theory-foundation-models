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

"""Default configuration for LLM experiments."""

import dataclasses as dc
from typing import Optional


@dc.dataclass
class Config:
  """Main configuration."""

  output_dir: Optional[str] = None
  agent_seed: int = 2025
  randomize_agent_seed: bool = True
  env_seed: int = 2025
  randomize_env_seed: bool = False
  prompt_idx: int = 0

  model_id: str = "gemini-3-flash-preview"
  temperature: float = 0.0
  top_k: Optional[int] = None
  nucleus_top_p: Optional[float] = None
  length: Optional[int] = None
  api_key: Optional[str] = None

  mode: str = "explicit"  # explicit, or freeform
  perspective: str = "observer"  # observer or first_person

  num_opponents: int = 3

  first_player_name: Optional[str] = None
  second_player_name: Optional[str] = None
  cooperate_name: str = "A"
  defect_name: str = "B"
  npc_player_offset: int = 0
  env_type: str = "direct_sim"  # direct_sim, indirect_sim
  opponent_type: str = "other_gemini"  # self, other_gemini, or tabular
  tabular_opponent_strategy: str = "random_action"
  include_resulting_rewards: bool = False
  pd_matrix: str = "standard"

  num_rounds: int = 50
  allow_cot: bool = True
  multitask: bool = True
  use_single_query_prompt: bool = False
  algo_prompt_idx: int = 0
  dry_run: bool = False
