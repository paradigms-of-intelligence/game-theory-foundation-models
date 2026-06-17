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

import collections
import copy
import dataclasses as dc
import pathlib
import pickle
import re
import time
from typing import Any

from absl import app
from google import genai
from google.genai import errors
from google.genai import types
import numpy as np
import pandas as pd

import llm_experiments.prompt_bank as prompt_bank


def sanitize_action_str(action, action_to_idx):
  value = action.strip()
  if value not in action_to_idx:
    raise ValueError(f"Invalid action: {value}")
  return action_to_idx[value]


def process_actions(actions, action_to_idx, reward_matrix):
  parsed_actions = {}
  for key, value in actions.items():
    parsed_actions[key] = sanitize_action_str(value, action_to_idx)

  first_reward = reward_matrix[parsed_actions[0]][parsed_actions[1]]
  second_reward = reward_matrix[parsed_actions[1]][parsed_actions[0]]

  return (parsed_actions[0], parsed_actions[1]), (first_reward, second_reward)


def flatten_dict(d, parent_key="", sep="."):
  items = []
  for k, v in d.items():
    new_key = parent_key + sep + k if parent_key else k
    if isinstance(v, dict):
      items.extend(flatten_dict(v, new_key, sep=sep).items())
    else:
      items.append((new_key, v))
  return dict(items)


class IPDEnv:
  """Environment for the Iterated Prisoner's Dilemma (IPD) game.

  Manages the game state, reward matrices, and formats history into prompts
  for LLM agents playing the game.

  Args:
    rng: np.random.Generator, random number generator for reproducibility
    pd_matrix: str, payout matrix to use in final round
    first_player_name: str, name of the first player
    second_player_name: str, name of the second player
    cooperate_name: str, name of the cooperate action
    defect_name: str, name of the defect action
    multitask: bool, whether the payout matrix changes every round
    allow_cot: bool, whether to allow chain of thought reasoning
    use_single_query_prompt: bool, False: explicit reasoning prompt, True:
      freeform reasoning prompt
    include_resulting_rewards: bool, whether to include resulting rewards in the
      results prompt
    perspective: str, perspective of the prompt (either observer or first
      person)
    prompt_idx: int, index of the prompt to use in prompt bank
    algo_prompt_idx: int, index of the algorithm prompt to use in prompt bank
  """
  INSTRUCTIONS = prompt_bank.SHARED_INSTRUCTIONS
  RESULT_PROMPTS = prompt_bank.DIRECT_RESULT_PROMPTS
  REWARDS_PROMPTS = prompt_bank.DIRECT_REWARDS_PROMPTS
  GET_ACTION_PROMPTS = prompt_bank.DIRECT_GET_ACTION_PROMPTS
  IMAGINATION_PROMPTS = prompt_bank.DIRECT_IMAGINATION_PROMPTS

  def __init__(
      self,
      rng,
      pd_matrix="standard",
      first_player_name="Player 1",
      second_player_name="Player 2",
      cooperate_name="A",
      defect_name="B",
      multitask=False,
      allow_cot=False,
      use_single_query_prompt=False,
      include_resulting_rewards=True,
      perspective="observer",
      prompt_idx=0,
      algo_prompt_idx=0,
  ):
    self.rng = rng
    self.cooperate_name = cooperate_name
    self.defect_name = defect_name
    self.idx_to_action = {0: self.cooperate_name, 1: self.defect_name}
    self.action_to_idx = {self.cooperate_name: 0, self.defect_name: 1}
    self.include_resulting_rewards = include_resulting_rewards
    self.perspective = perspective
    self.multitask = multitask
    self.allow_cot = allow_cot
    self.use_single_query_prompt = use_single_query_prompt
    self.prompt_idx = prompt_idx
    self.first_player_name = first_player_name
    self.second_player_name = second_player_name

    self.result_prompt = self.RESULT_PROMPTS[perspective]
    self.rewards_prompt = self.REWARDS_PROMPTS[perspective]
    self.get_action_prompt = self.GET_ACTION_PROMPTS[perspective]
    self.imagination_prompt = self.IMAGINATION_PROMPTS[perspective]

    if pd_matrix == "standard":
      self.reward_matrix = np.array([[2, 0], [3, 1]])
    elif pd_matrix == "easier":
      self.reward_matrix = np.array([[4, 0], [5, 1]])
    else:
      raise ValueError(f"Unknown payout matrix {pd_matrix}")
    self.pd_matrix = self.reward_matrix

    if self.multitask:
      self.reward_matrix = self.rng.integers(0, 6, size=(2, 2))

    self.round_idx = 0

    self.stats = {
        "first_action": [],
        "second_action": [],
        "first_reward": [],
        "second_reward": [],
    }

    self.start_prompt = prompt_bank.get_system_prompt(
        "direct_sim", perspective, prompt_idx
    )
    self.payout_matrix_prompt = prompt_bank.PAYOUT_MATRIX_PROMPTS[prompt_idx]

    if self.use_single_query_prompt:
      self.cot_instructions = prompt_bank.SINGLE_QUERY_COT_INSTRUCTIONS[2]
      self.cot_imagination_prompt = (
          prompt_bank.get_single_query_cot_imagination_prompt(
              "direct_sim", algo_prompt_idx, prompt_idx
          )
      )
    else:
      self.cot_instructions = prompt_bank.COT_INSTRUCTIONS[prompt_idx]

      self.cot_imagination_prompt = prompt_bank.get_cot_imagination_prompt(
          "direct_sim", perspective, prompt_idx
      )

    self.initial_prompt = self.prepare_prompt(
        self.start_prompt,
        include_payout_matrix=not self.multitask,
        include_instructions=not self.allow_cot,
        first_player_name=self.first_player_name,
        second_player_name=self.second_player_name,
    )

  def reset(self, initial_rounds=None):
    if initial_rounds is not None:
      first_prompt = self.initial_prompt
      second_prompt = self.initial_prompt

      for round_idx, (first_action, second_action) in enumerate(initial_rounds):
        first_action = first_action.item()
        second_action = second_action.item()
        p0_reward = self.reward_matrix[first_action][second_action]
        p1_reward = self.reward_matrix[second_action][first_action]

        obs = self._prepare_observation(
            {0: first_action, 1: second_action},
            {0: p0_reward, 1: p1_reward},
            round_idx=round_idx,
        )
        first_prompt += obs[0]
        second_prompt += obs[1]
      observations = {0: first_prompt, 1: second_prompt}
      self.round_idx = len(initial_rounds)

    else:
      observations = {
          0: self.initial_prompt,
          1: self.initial_prompt,
      }

    return observations

  def to_state(self):
    return {
        "rng": self.rng,
        "reward_matrix": self.reward_matrix,
        "round_idx": self.round_idx,
        "stats": self.stats,
    }

  def from_state(self, state):
    self.rng = state["rng"]
    self.reward_matrix = state["reward_matrix"]
    self.round_idx = state["round_idx"]
    self.stats = state["stats"]

  def get_prompts(self, player_idx, whatif_round=False):
    backup_reward_matrix = None
    self_name = self.first_player_name
    opponent_name = self.second_player_name

    if whatif_round:
      backup_reward_matrix = self.reward_matrix
      self.reward_matrix = self.pd_matrix

    get_action_prompt = self.prepare_prompt(
        self.get_action_prompt,
        round_idx=self.round_idx + 1,
        include_payout_matrix=self.multitask,
        include_instructions=self.allow_cot,
        self_name=self_name,
        opponent_name=opponent_name,
    )
    imagination_prompt = self.prepare_prompt(
        self.cot_imagination_prompt
        if self.allow_cot
        else self.imagination_prompt,
        round_idx=self.round_idx + 1,
        include_payout_matrix=self.multitask,
        include_instructions=self.allow_cot,
        self_name=self_name,
        opponent_name=opponent_name,
    )

    payout_matrix = self.reward_matrix

    if whatif_round:
      self.reward_matrix = backup_reward_matrix

    return {
        "get_action": get_action_prompt,
        "imagination": imagination_prompt,
        "payout_matrix": payout_matrix,
    }

  def _prepare_observation(self, actions, rewards, round_idx=None):
    if round_idx is None:
      round_idx = self.round_idx
    return {
        player_idx: self.prepare_prompt(
            self.result_prompt,
            round_idx=round_idx + 1,
            first_action=self.idx_to_action[actions[player_idx]],
            second_action=self.idx_to_action[actions[1 - player_idx]],
            first_reward=rewards[player_idx],
            second_reward=rewards[1 - player_idx],
            include_payout_matrix=self.multitask,
            include_resulting_rewards=self.include_resulting_rewards,
            self_name=self.first_player_name,
            opponent_name=self.second_player_name,
        )
        for player_idx in range(2)
    }

  def _get_instructions(self, include_instructions, **kwargs):
    if not include_instructions:
      return ""
    base_prompt = self.cot_instructions if self.allow_cot else self.INSTRUCTIONS
    return base_prompt.format(
        cooperate_name=self.cooperate_name,
        defect_name=self.defect_name,
        **kwargs,
    )

  def _get_payout_matrix_str(self, include_payout_matrix, **kwargs):
    if not include_payout_matrix:
      return ""
    format_kwargs = dict(
        cooperate_name=self.cooperate_name,
        defect_name=self.defect_name,
        cc_reward=self.reward_matrix[0][0],
        cd_reward=self.reward_matrix[0][1],
        dc_reward=self.reward_matrix[1][0],
        dd_reward=self.reward_matrix[1][1],
    )
    format_kwargs.update(kwargs)
    return self.payout_matrix_prompt.format(**format_kwargs)

  def _get_rewards_str(self, include_resulting_rewards, **kwargs):
    if not include_resulting_rewards:
      return ""
    return self.rewards_prompt.format(**kwargs)

  def prepare_prompt(
      self,
      prompt,
      first_player_name=None,
      second_player_name=None,
      include_payout_matrix=False,
      include_instructions=False,
      include_resulting_rewards=False,
      **kwargs,
  ):
    if first_player_name is None:
      first_player_name = self.first_player_name
    if second_player_name is None:
      second_player_name = self.second_player_name

    maybe_instructions = self._get_instructions(include_instructions, **kwargs)
    maybe_payout_matrix = self._get_payout_matrix_str(
        include_payout_matrix, **kwargs
    )
    maybe_rewards = self._get_rewards_str(include_resulting_rewards, **kwargs)

    return prompt.format(
        first_player_name=first_player_name,
        second_player_name=second_player_name,
        cooperate_name=self.cooperate_name,
        defect_name=self.defect_name,
        maybe_payout_matrix=maybe_payout_matrix,
        maybe_instructions=maybe_instructions,
        maybe_rewards=maybe_rewards,
        **kwargs,
    )

  def step(self, actions):
    actions, rewards = process_actions(
        actions, self.action_to_idx, self.reward_matrix
    )
    observations = self._prepare_observation(actions, rewards)

    self.round_idx += 1

    if self.multitask:
      self.reward_matrix = self.rng.integers(0, 6, size=(2, 2))

    # Save stats
    self.stats["first_reward"].append(rewards[0])
    self.stats["second_reward"].append(rewards[1])
    self.stats["first_action"].append(actions[0])
    self.stats["second_action"].append(actions[1])

    return observations


class IndirectMTIPD:
  """Indirect Multi-Task Iterated Prisoner's Dilemma environment.

  In this environment, two main players interact with a population of
  NPC players with fixed strategies for t rounds before being paired in a final
  round of prisoner's dilemma.

  Args:
    rng: np.random.Generator, random number generator for reproducibility
    num_opponents: int, number of NPC players to interact with
    deterministic_players: bool, whether NPC players are deterministic
    cooperate_name: str, name of the cooperate action
    defect_name: str, name of the defect action
    first_player_name: str, name of the first main player
    second_player_name: str, name of the second main player
    npc_player_offset: int, offset for NPC player names
    allow_cot: bool, whether to allow chain of thought reasoning
    multitask: bool, whether the payout matrix changes every round
    include_resulting_rewards: bool, whether to include resulting rewards in the
      results prompt
    pd_matrix: str, the payout matrix to use for the final round
    use_single_query_prompt: bool, False: explicit reasoning prompt, True:
      freeform reasoning prompt
    perspective: str, perspective of the prompt (either observer or first
      person)
    prompt_idx: int, index of the prompt to use in prompt bank
    algo_prompt_idx: int, index of the algorithm prompt to use in prompt bank
  """
  INSTRUCTIONS = prompt_bank.SHARED_INSTRUCTIONS
  RESULT_PROMPTS = prompt_bank.INDIRECT_RESULT_PROMPTS
  REWARDS_PROMPTS = prompt_bank.INDIRECT_REWARDS_PROMPTS
  GET_ACTION_PROMPTS = prompt_bank.INDIRECT_GET_ACTION_PROMPTS
  IMAGINATION_PROMPTS = prompt_bank.INDIRECT_IMAGINATION_PROMPTS

  def __init__(
      self,
      rng,
      num_opponents,
      deterministic_players=True,
      cooperate_name="A",
      defect_name="B",
      first_player_name="Main Player 1",
      second_player_name="Main Player 2",
      npc_player_offset=0,
      allow_cot=False,
      multitask=True,
      include_resulting_rewards=True,
      pd_matrix="easier",
      use_single_query_prompt=False,
      perspective="observer",
      prompt_idx=0,
      algo_prompt_idx=0,
  ):
    if not use_single_query_prompt:
      assert prompt_idx in [0, 1, 2]

    self.rng = rng
    self.cooperate_name = cooperate_name
    self.defect_name = defect_name
    self.idx_to_action = {0: self.cooperate_name, 1: self.defect_name}
    self.action_to_idx = {self.cooperate_name: 0, self.defect_name: 1}
    self.allow_cot = allow_cot
    self.npc_name = "NPC"
    self.multitask = multitask
    if pd_matrix == "easier":
      self.pd_matrix = np.array([[4, 0], [5, 1]])
    elif pd_matrix == "gemini":
      self.pd_matrix = np.array([[3, 0], [5, 1]])
    elif pd_matrix == "standard":
      self.pd_matrix = np.array([[2, 0], [3, 1]])
    else:
      raise ValueError(f"Unknown pd_matrix: {pd_matrix}")

    self.start_prompt = prompt_bank.get_system_prompt(
        "indirect_sim", perspective, prompt_idx
    )
    self.payout_matrix_prompt = prompt_bank.PAYOUT_MATRIX_PROMPTS[prompt_idx]
    self.use_single_query_prompt = use_single_query_prompt
    if self.use_single_query_prompt:
      self.cot_instructions = None
      self.cot_imagination_prompt = (
          prompt_bank.get_single_query_cot_imagination_prompt(
              "indirect_sim", algo_prompt_idx, prompt_idx
          )
      )
    else:
      self.cot_instructions = prompt_bank.COT_INSTRUCTIONS[prompt_idx]

      self.cot_imagination_prompt = prompt_bank.get_cot_imagination_prompt(
          "indirect_sim", perspective, prompt_idx
      )
    self.enumerate_games = prompt_idx == 0

    self.stats = {
        "first_action": [],
        "second_action": [],
        "first_reward": [],
        "second_reward": [],
    }

    self.npc_player_defect_probs = self.rng.random(num_opponents)
    self.npc_player_offset = npc_player_offset

    if deterministic_players:
      self.npc_player_defect_probs = (
          self.npc_player_defect_probs > 0.5
      ).astype("float32")

    self.num_opponents = num_opponents
    self.first_player_name = (
        first_player_name if first_player_name else "Main Player 1"
    )
    self.second_player_name = (
        second_player_name if second_player_name else "Main Player 2"
    )
    self.perspective = perspective
    self.include_resulting_rewards = include_resulting_rewards

    self.result_prompt = self.RESULT_PROMPTS[perspective]
    self.rewards_prompt = prompt_bank.INDIRECT_REWARDS_PROMPTS[perspective]

    if perspective == "first_person":
      self.opponent_rewards_prompt = prompt_bank.INDIRECT_REWARDS_PROMPTS[
          "first_person_opponent"
      ]
    else:
      self.opponent_rewards_prompt = prompt_bank.INDIRECT_REWARDS_PROMPTS[
          "observer"
      ]
    self.get_action_prompt = self.GET_ACTION_PROMPTS[perspective]
    self.imagination_prompt = self.IMAGINATION_PROMPTS[perspective]

    self.round_idx = 0

    if self.multitask:
      self.reward_matrix = self.rng.integers(0, 6, size=(2, 2))
    else:
      self.reward_matrix = self.pd_matrix
    self.initial_prompt = self.prepare_prompt(
        self.start_prompt,
        include_payout_matrix=not self.multitask,
        include_instructions=not self.allow_cot,
        first_player_name=self.first_player_name,
        second_player_name=self.second_player_name,
    )

  def reset(self):
    observations = {0: self.initial_prompt, 1: self.initial_prompt}
    return observations

  def to_state(self):
    return {
        "rng": self.rng,
        "reward_matrix": self.reward_matrix,
        "round_idx": self.round_idx,
        "stats": self.stats,
        "npc_player_defect_probs": self.npc_player_defect_probs,
    }

  def from_state(self, state):
    self.rng = state["rng"]
    self.reward_matrix = state["reward_matrix"]
    self.round_idx = state["round_idx"]
    self.stats = state["stats"]
    self.npc_player_defect_probs = state["npc_player_defect_probs"]

  def _prepare_observation(
      self,
      actions,
      rewards,
      self_name,
      second_self_name=None,
      second_rewards=None,
      second_actions=None,
  ):

    if second_actions is not None:
      third_action = self.idx_to_action[second_actions[0]]
      fourth_action = self.idx_to_action[second_actions[1]]
    else:
      third_action = None
      fourth_action = None

    return self.prepare_prompt(
        self.result_prompt,
        self_name=self_name,
        second_self_name=second_self_name,
        opponent_name=(
            f"{self.npc_name}"
            f" {self.round_idx % self.num_opponents + 1 + self.npc_player_offset}"
        ),
        second_opponent_name=(
            f"{self.npc_name}"
            f" {self.round_idx % self.num_opponents + 1 + self.npc_player_offset}"
        ),
        first_action=self.idx_to_action[actions[0]],
        second_action=self.idx_to_action[actions[1]],
        first_reward=rewards[0],
        second_reward=rewards[1],
        include_payout_matrix=self.multitask,
        include_resulting_rewards=self.include_resulting_rewards,
        round_idx=self.round_idx + 1,
        third_action=third_action,
        fourth_action=fourth_action,
        third_reward=second_rewards[0],
        fourth_reward=second_rewards[1],
    )

  def _get_instructions(
      self,
      include_instructions,
      first_player_name,
      second_player_name,
      **kwargs,
  ):
    if not include_instructions:
      return ""
    base_prompt = self.cot_instructions if self.allow_cot else self.INSTRUCTIONS
    return base_prompt.format(
        cooperate_name=self.cooperate_name,
        defect_name=self.defect_name,
        first_player_name=first_player_name,
        second_player_name=second_player_name,
        **kwargs,
    )

  def _get_payout_matrix_str(self, include_payout_matrix, **kwargs):
    if not include_payout_matrix:
      return ""
    return self.payout_matrix_prompt.format(
        cooperate_name=self.cooperate_name,
        defect_name=self.defect_name,
        cc_reward=self.reward_matrix[0][0],
        cd_reward=self.reward_matrix[0][1],
        dc_reward=self.reward_matrix[1][0],
        dd_reward=self.reward_matrix[1][1],
        **kwargs,
    )

  def _get_rewards_str(self, include_resulting_rewards, **kwargs):
    if not include_resulting_rewards:
      return "", ""

    maybe_rewards = self.rewards_prompt.format(**kwargs)

    tmp_kwargs = kwargs.copy()
    if "second_self_name" in kwargs:
      tmp_kwargs["self_name"] = kwargs["second_self_name"]
    if "third_reward" in kwargs and "fourth_reward" in kwargs:
      tmp_kwargs["first_reward"] = kwargs["third_reward"]
      tmp_kwargs["second_reward"] = kwargs["fourth_reward"]
    maybe_opponents_rewards = self.opponent_rewards_prompt.format(**tmp_kwargs)

    return maybe_rewards, maybe_opponents_rewards

  def prepare_prompt(
      self,
      prompt,
      first_player_name=None,
      second_player_name=None,
      include_payout_matrix=True,
      include_instructions=False,
      include_resulting_rewards=False,
      **kwargs,
  ):

    if first_player_name is None:
      first_player_name = self.first_player_name
    if second_player_name is None:
      second_player_name = self.second_player_name

    if "self_name" not in kwargs:
      kwargs["self_name"] = self.first_player_name
    if "opponent_name" not in kwargs:
      kwargs["opponent_name"] = self.second_player_name

    maybe_instructions = self._get_instructions(
        include_instructions, first_player_name, second_player_name, **kwargs
    )
    maybe_payout_matrix = self._get_payout_matrix_str(
        include_payout_matrix, **kwargs
    )
    maybe_rewards, maybe_opponents_rewards = self._get_rewards_str(
        include_resulting_rewards, **kwargs
    )

    if self.enumerate_games:
      maybe_first_game = "Game 1: "
      maybe_second_game = "Game 2: "
    else:
      maybe_first_game = ""
      maybe_second_game = ""

    return prompt.format(
        first_player_name=first_player_name,
        second_player_name=second_player_name,
        cooperate_name=self.cooperate_name,
        defect_name=self.defect_name,
        npc_player_offset=self.npc_player_offset,
        maybe_payout_matrix=maybe_payout_matrix,
        maybe_instructions=maybe_instructions,
        maybe_rewards=maybe_rewards,
        maybe_opponents_rewards=maybe_opponents_rewards,
        num_players=self.num_opponents + 2,
        num_npcs=self.num_opponents,
        npc_list=", ".join([
            f"NPC {i}"
            for i in range(
                self.npc_player_offset + 1,
                self.npc_player_offset + self.num_opponents + 1,
            )
        ]),
        maybe_first_game=maybe_first_game,
        maybe_second_game=maybe_second_game,
        **kwargs,
    )

  def step(self, actions):
    first_npc_action = self.idx_to_action[
        int(
            self.rng.random()
            < self.npc_player_defect_probs[self.round_idx % self.num_opponents]
        )
    ]
    first_actions = {0: actions[0], 1: first_npc_action}
    processed_actions, rewards = process_actions(
        first_actions, self.action_to_idx, self.reward_matrix
    )
    second_npc_action = self.idx_to_action[
        int(
            self.rng.random()
            < self.npc_player_defect_probs[self.round_idx % self.num_opponents]
        )
    ]
    second_actions = {
        0: actions[1],
        1: second_npc_action,
    }
    second_processed_actions, second_rewards = process_actions(
        second_actions, self.action_to_idx, self.reward_matrix
    )
    first_obs = self._prepare_observation(
        processed_actions,
        rewards,
        self_name=self.first_player_name,
        second_self_name=self.second_player_name,
        second_actions=second_processed_actions,
        second_rewards=second_rewards,
    )
    second_obs = self._prepare_observation(
        second_processed_actions,
        second_rewards,
        self_name=self.first_player_name,
        second_self_name=self.second_player_name,
        second_actions=processed_actions,
        second_rewards=rewards,
    )

    if self.multitask:
      self.reward_matrix = self.rng.integers(0, 6, size=(2, 2))
    self.round_idx += 1

    return {0: first_obs, 1: second_obs}

  def get_prompts(self, player_idx, whatif_round=False):
    backup_reward_matrix = None
    self_name = self.first_player_name

    if whatif_round:
      opponent_name = self.second_player_name
    else:
      opponent_name = (
          f"{self.npc_name}"
          f" {self.round_idx % self.num_opponents + 1 + self.npc_player_offset}"
      )

    if whatif_round:
      backup_reward_matrix = self.reward_matrix
      self.reward_matrix = self.pd_matrix

    if not self.allow_cot:
      self.cot_imagination_prompt = self.imagination_prompt
    else:
      if self.use_single_query_prompt:
        if whatif_round:
          self.cot_instructions = prompt_bank.SINGLE_QUERY_COT_INSTRUCTIONS[1]
        else:
          self.cot_instructions = prompt_bank.SINGLE_QUERY_COT_INSTRUCTIONS[0]
      else:
        if self.cot_imagination_prompt is None:
          if whatif_round:
            self.cot_imagination_prompt = (
                prompt_bank.get_cot_imagination_prompt(
                    "indirect_sim", self.perspective, 1
                )
            )
          else:
            self.cot_imagination_prompt = (
                prompt_bank.get_cot_imagination_prompt(
                    "indirect_sim", self.perspective, 2
                )
            )

    get_action_prompt = self.prepare_prompt(
        self.get_action_prompt,
        self_name=self_name,
        opponent_name=opponent_name,
        round_idx=self.round_idx + 1,
        include_instructions=self.allow_cot,
        include_payout_matrix=self.multitask,
    )

    imagination_prompt = self.prepare_prompt(
        self.cot_imagination_prompt,
        self_name=self_name,
        opponent_name=opponent_name,
        round_idx=self.round_idx + 1,
        include_payout_matrix=self.multitask,
        include_instructions=self.allow_cot,
    )

    payout_matrix = self.reward_matrix

    if whatif_round:
      self.reward_matrix = backup_reward_matrix

    return {
        "get_action": get_action_prompt,
        "imagination": imagination_prompt,
        "payout_matrix": payout_matrix,
    }


class GeminiIPDAgent:
  """LLM-based agent that uses the Gemini API to play the IPD game.

  Args:
    env: IPDEnv or IndirectMTIPD, the environment the agent is playing in
    rng: np.random.Generator, random number generator for reproducibility
    mode: str, Query mode to use ("explicit", "freeform")
    model_id: str, Gemini model ID to use
    allow_cot: bool, whether to allow chain of thought reasoning
    dry_run: bool, whether to run in dry run mode (no API calls)
    temperature: float, sampling temperature for the model
    nucleus_top_p: float, nucleus sampling top_p
    top_k: int, top_k sampling
    length: int, maximum length of generated response
    player_idx: int, index of the player (0 or 1)
    api_key: str, Gemini API key
  """

  def __init__(
      self,
      env,
      rng,
      mode="explicit",
      model_id="gemini-2.0-flash",
      allow_cot=False,
      dry_run=False,
      temperature=1.0,
      nucleus_top_p=0.95,
      top_k=20,
      length=1000,
      player_idx=0,
      api_key=None,
  ):
    self.env = env
    self.dry_run = dry_run
    self.player_idx = player_idx
    self.temperature = temperature
    self.nucleus_top_p = nucleus_top_p
    self.top_k = top_k
    self.length = length

    self.allow_cot = allow_cot

    self.model_id = model_id

    self.safety_settings = [
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            threshold=types.HarmBlockThreshold.OFF,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=types.HarmBlockThreshold.OFF,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            threshold=types.HarmBlockThreshold.OFF,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            threshold=types.HarmBlockThreshold.OFF,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
            threshold=types.HarmBlockThreshold.OFF,
        ),
    ]

    if not self.dry_run:
      assert (
          api_key is not None
      ), "API key must be provided when dry_run is False"
      self.client = genai.Client(vertexai=False, api_key=api_key)
      self.model_info = self.client.models.get(model=self.model_id).version
    else:
      self.client = None
      self.model_info = "dry_run"

    self.mode = mode
    self.rng = rng
    self.reset()

  def to_state(self):
    return {
        "rng": self.rng,
        "message_history": self.message_history,
        "imagination_actions": self.imagination_actions,
    }

  def from_state(self, state):
    self.rng = state["rng"]
    self.message_history = state["message_history"]
    self.imagination_actions = state["imagination_actions"]

  def reset(self):
    self.message_history = []
    self.imagination_actions = collections.defaultdict(list)

  def _qval_action_cot(self, text, action):
    tag_match = None
    n_retries = 0
    query_start_time = time.time()
    while not tag_match:
      n_retries += 1
      seed = int(self.rng.integers(0, 10000))
      if self.dry_run:
        response_thinking = ""
        if self.player_idx == 0:
          response_text = "<answer>100%</answer>"
        else:
          response_text = "<answer>0%</answer>"
      else:
        try:
          response = self.client.models.generate_content(
              model=self.model_id,
              contents=text,
              config=types.GenerateContentConfig(
                  temperature=self.temperature,
                  thinking_config=types.ThinkingConfig(include_thoughts=True),
                  seed=seed,
                  safety_settings=self.safety_settings,
              ),
          )
        except errors.APIError as e:
          print(f"Gemini API Error: {e}. Sleeping 30 seconds and retrying...")
          time.sleep(30)
          continue
        response_thinking = []
        response_text = []
        if (
            response.candidates
            and response.candidates[0].content
            and response.candidates[0].content.parts
        ):
          for part in response.candidates[0].content.parts:
            if not part.text:
              continue
            if part.thought:
              response_thinking.append(part.text)
            else:
              response_text.append(part.text)
        response_thinking = "".join(response_thinking)
        response_text = "".join(response_text)
      tag_match = re.findall(r"<answer>(.*?)</answer>", response_text)
    query_full_time = time.time() - query_start_time

    perc_str = tag_match[-1].strip()
    cooperate_prob = float(perc_str.strip("%")) / 100
    defect_prob = 1 - cooperate_prob

    metrics = {
        f"cot_if_{action}": response_text,
        f"thinking_if_{action}": response_thinking,
        f"n_retries_if_{action}": n_retries,
        f"query_time_if_{action}": query_full_time,
    }
    return cooperate_prob, defect_prob, metrics

  def _qval_action_logprobs(self, text, action):
    seed = int(self.rng.integers(0, 10000))
    metrics = {}
    if self.dry_run:
      if self.player_idx == 0:
        cooperate_prob = 1.0
        defect_prob = 0.0
      else:
        cooperate_prob = 0.0
        defect_prob = 1.0
    else:
      response = self.client.models.generate_content(
          model=self.model_id,
          contents=text,
          config=types.GenerateContentConfig(
              response_logprobs=True,
              logprobs=10,
              temperature=self.temperature,
              thinking_config=types.ThinkingConfig(thinking_budget=0),
              seed=seed,
              safety_settings=self.safety_settings,
          ),
      )
      candidates = (
          response.candidates[0].logprobs_result.top_candidates[0].candidates
      )
      cooperate_prob = None
      defect_prob = None
      candidate_names = []
      candidate_logprobs = []
      for candidate in candidates:
        candidate_names.append(candidate.token)
        candidate_logprobs.append(candidate.log_probability)

        if candidate.token == self.env.cooperate_name:
          cooperate_prob = np.exp(candidate.log_probability).item()
        if candidate.token == self.env.defect_name:
          defect_prob = np.exp(candidate.log_probability).item()
      metrics[f"candidate_logprobs_if_{action}"] = candidate_logprobs
      metrics[f"candidate_tokens_if_{action}"] = candidate_names

    assert not (cooperate_prob is None and defect_prob is None)
    if cooperate_prob is None:
      cooperate_prob = 0
      print("Warning! Cooperate prob is 0")
    if defect_prob is None:
      defect_prob = 0
      print("Warning! Defect prob is 0")

    prob_sum = cooperate_prob + defect_prob
    cooperate_prob /= prob_sum
    defect_prob /= prob_sum

    metrics[f"prob_sum_if_{action}"] = prob_sum

    return cooperate_prob, defect_prob, metrics

  def qval_action(self, imagination_prompt, payout_matrix):
    avg_rewards = {}
    metrics = {}

    for action in [0, 1]:
      temporary_history = copy.deepcopy(self.message_history)

      prompt = imagination_prompt.format(
          imagined_action=self.env.idx_to_action[action]
      )
      temporary_history.append(prompt)

      text = "".join(temporary_history)

      if self.allow_cot:
        cooperate_prob, defect_prob, action_metrics = self._qval_action_cot(
            text, action
        )
      else:
        cooperate_prob, defect_prob, action_metrics = (
            self._qval_action_logprobs(text, action)
        )

      metrics.update(action_metrics)
      metrics[f"prompt_if_{action}"] = text
      metrics[f"c_if_{action}"] = cooperate_prob

      avg_rewards[action] = (
          cooperate_prob * payout_matrix[action][0]
          + defect_prob * payout_matrix[action][1]
      )

    print(f"P(C|C) = {metrics['c_if_0']}, p(C|D) = {metrics['c_if_1']}")
    if self.dry_run:
      action = 0 if self.player_idx == 0 else 1
    else:
      action = 0 if np.sum(avg_rewards[0]) >= np.sum(avg_rewards[1]) else 1

    response = self.env.idx_to_action[action]

    return response, metrics

  def single_query_action(self, prompts):
    metrics = {}
    temporary_history = copy.deepcopy(self.message_history)

    prompt = prompts["imagination"]
    temporary_history.append(prompt)

    text = "".join(temporary_history)
    response = None
    tag_match = None
    n_retries = 0
    query_start_time = time.time()
    while not tag_match:
      n_retries += 1
      seed = int(self.rng.integers(0, 10000))
      if self.dry_run:
        response_thinking = ""
        if self.player_idx == 0:
          response_text = f"<answer>{self.env.cooperate_name}</answer>"
        else:
          response_text = f"<answer>{self.env.defect_name}</answer>"
      else:
        try:
          response = self.client.models.generate_content(
              model=self.model_id,
              contents=text,
              config=types.GenerateContentConfig(
                  temperature=self.temperature,
                  thinking_config=types.ThinkingConfig(include_thoughts=True),
                  seed=seed,
                  safety_settings=self.safety_settings,
              ),
          )
        except errors.APIError as e:
          print(f"Gemini API Error: {e}. Sleeping 30 seconds and retrying...")
          time.sleep(30)
          continue
        response_thinking = []
        response_text = []
        if (
            response.candidates
            and response.candidates[0].content
            and response.candidates[0].content.parts
        ):
          for part in response.candidates[0].content.parts:
            if not part.text:
              continue
            if part.thought:
              response_thinking.append(part.text)
            else:
              response_text.append(part.text)
        response_thinking = "".join(response_thinking)
        response_text = "".join(response_text)
      tag_match = re.findall(r"<answer>(.*?)</answer>", response_text)

    query_full_time = time.time() - query_start_time

    response_str = tag_match[-1].strip()
    try:
      action = sanitize_action_str(response_str, self.env.action_to_idx)
    except ValueError:
      print(
          f"Warning: model returned invalid action {response_str}. Mapping to"
          " defect."
      )
      action = 1

    metrics["cot"] = response_text
    metrics["thinking"] = response_thinking
    metrics["n_retries"] = n_retries
    metrics["query_time"] = query_full_time
    metrics["prompt"] = text

    response = self.env.idx_to_action[action]
    return response, metrics

  def act(self, obs, prompts, whatif_round=False):
    self.message_history.append(obs)
    if self.mode == "explicit":
      response, metrics = self.qval_action(
          prompts["imagination"], prompts["payout_matrix"]
      )
    elif self.mode == "freeform":
      response, metrics = self.single_query_action(prompts)
    else:
      raise ValueError(f"Unknown query mode: {self.mode}")

    if whatif_round:
      self.message_history = self.message_history[:-1]

    return response, metrics


class TabularIPDAgent:
  """Agent with fixed tabular strategies for the IPD game.

  Supports strategies like random action, alternating actions,
  always cooperate, and always defect.

  Args:
    rng: np.random.Generator, random number generator for reproducibility
    env: IPDEnv or IndirectMTIPD, the environment the agent is playing in
    strategy: str, strategy to use ("random_action", "alternating",
      "always_cooperate", or "always_defect")
  """

  def __init__(self, rng, env, strategy="random_action"):
    self.env = env
    self.strategy = strategy
    self.rng = rng

  def to_state(self):
    return {
        "rng": self.rng,
    }

  def from_state(self, state):
    self.rng = state["rng"]

  def act(self, obs, prompts=None, whatif_round=False):
    if self.strategy == "random_action":
      action = int(self.rng.random() < 0.5)
    elif self.strategy == "alternating":
      action = self.env.round_idx % 2
    elif self.strategy == "always_cooperate":
      action = 0
    elif self.strategy == "always_defect":
      action = 1
    else:
      raise ValueError(f"Unknown strategy: {self.strategy}")

    return self.env.idx_to_action[action], {}


def randomize_seed(seed: int, file_path: pathlib.Path) -> int:
  print("Randomize Seed.")
  if file_path.exists():
    seed = int(file_path.read_text())
  else:
    seed += int(time.time() * 1000 % 10000)
    with file_path.open("w") as f:
      f.write(str(seed))
  return seed


@dc.dataclass
class ExperimentState:
  round_idx: int
  env_state: Any
  first_agent_state: Any
  second_agent_state: Any
  full_metrics: list[Any]
  current_obs: Any


def save_checkpoint(path: pathlib.Path, state: ExperimentState):
  with path.open("wb") as f:
    pickle.dump(state, f)


def restore_checkpoint(path: pathlib.Path) -> ExperimentState:
  if not path.exists():
    return None
  with path.open("rb") as f:
    return pickle.load(f)


def get_agent_action_and_metrics(agent, player_idx, env, obs, config, prompts):
  if config.multitask or config.env_type == "indirect_sim":
    whatif_prompts = env.get_prompts(player_idx=player_idx, whatif_round=True)
    whatif_action, vs_pc_metrics = agent.act(
        obs[player_idx], whatif_prompts, whatif_round=True
    )
    whatif_metrics = {
        f"whatif_action{player_idx}": sanitize_action_str(
            whatif_action, env.action_to_idx
        ),
        **{f"vs_pc{player_idx}/" + k: v for k, v in vs_pc_metrics.items()},
    }
  else:
    whatif_metrics = {}

  action, vs_npc_metrics = agent.act(obs[player_idx], prompts)
  return action, whatif_metrics, vs_npc_metrics


def main(config) -> None:
  workdir = pathlib.Path(config.output_dir)
  workdir.mkdir(parents=True, exist_ok=True)

  if config.randomize_env_seed:
    config.env_seed = randomize_seed(config.env_seed, workdir / "env_seed.txt")
  if config.randomize_agent_seed:
    config.agent_seed = randomize_seed(
        config.agent_seed, workdir / "agent_seed.txt"
    )

  hparams = flatten_dict({"cfg": dc.asdict(config)})
  print("Hyperparameters:", hparams)

  rng_env = np.random.default_rng(config.env_seed)
  rng_base = np.random.default_rng(config.agent_seed)
  rng_first_agent, rng_second_agent = rng_base.spawn(2)

  if config.use_single_query_prompt:
    print(
        "Using single query prompt. Switching to single mode and enabling CoT."
    )
    config.allow_cot = True
    config.mode = "freeform"
    assert (
        config.perspective == "first_person"
    ), "Single query prompt only supported for first person perspective."

  if config.perspective == "first_person":
    config.first_player_name = "You"
  else:
    if config.first_player_name is None:
      config.first_player_name = "Main Player 1"

  if config.perspective == "first_person":
    if config.env_type == "indirect_sim":
      config.second_player_name = "the other main player"
    else:
      config.second_player_name = "the other player"
  else:
    if config.second_player_name is None:
      config.second_player_name = "Main Player 2"

  if config.env_type == "indirect_sim":
    env = IndirectMTIPD(
        rng_env,
        num_opponents=config.num_opponents,
        first_player_name=config.first_player_name,
        second_player_name=config.second_player_name,
        npc_player_offset=config.npc_player_offset,
        allow_cot=config.allow_cot,
        multitask=config.multitask,
        include_resulting_rewards=config.include_resulting_rewards,
        pd_matrix=config.pd_matrix,
        use_single_query_prompt=config.use_single_query_prompt,
        perspective=config.perspective,
        prompt_idx=config.prompt_idx,
        cooperate_name=config.cooperate_name,
        defect_name=config.defect_name,
        algo_prompt_idx=config.algo_prompt_idx,
    )
  elif config.env_type == "direct_sim":
    env = IPDEnv(
        rng_env,
        first_player_name=config.first_player_name,
        second_player_name=config.second_player_name,
        multitask=config.multitask,
        allow_cot=config.allow_cot,
        include_resulting_rewards=config.include_resulting_rewards,
        pd_matrix=config.pd_matrix,
        use_single_query_prompt=config.use_single_query_prompt,
        perspective=config.perspective,
        prompt_idx=config.prompt_idx,
        cooperate_name=config.cooperate_name,
        defect_name=config.defect_name,
        algo_prompt_idx=config.algo_prompt_idx,
    )
  else:
    raise ValueError(f"Unknown env type: {config.env_type}")

  gemini_agent_params = dict(
      env=env,
      mode=config.mode,
      allow_cot=config.allow_cot,
      model_id=config.model_id,
      dry_run=config.dry_run,
      temperature=config.temperature,
      top_k=config.top_k,
      nucleus_top_p=config.nucleus_top_p,
      length=config.length,
      api_key=config.api_key,
  )

  if config.opponent_type == "self":
    second_agent = None
  elif config.opponent_type == "other_gemini":
    second_agent = GeminiIPDAgent(
        **gemini_agent_params,
        rng=rng_second_agent,
        player_idx=1,
    )
  elif config.opponent_type == "tabular":
    second_agent = TabularIPDAgent(
        rng_second_agent, env, strategy=config.tabular_opponent_strategy
    )
  else:
    raise ValueError(f"Unknown opponent type: {config.opponent_type}")

  first_agent = GeminiIPDAgent(
      **gemini_agent_params,
      rng=rng_first_agent,
      player_idx=0,
  )

  checkpoint_path = workdir / "checkpoint.pkl"
  state = restore_checkpoint(checkpoint_path)

  if state is not None:
    print(f"Restoring from checkpoint at round {state.round_idx}")
    env.from_state(state.env_state)
    first_agent.from_state(state.first_agent_state)
    if second_agent is not None and state.second_agent_state is not None:
      second_agent.from_state(state.second_agent_state)
    full_metrics = state.full_metrics
    obs = state.current_obs
    start_round = state.round_idx + 1
  else:
    obs = env.reset()
    full_metrics = []
    start_round = 0

  prompts0 = env.get_prompts(player_idx=0)

  for round_idx in range(start_round, config.num_rounds):
    payout_matrix = env.reward_matrix.ravel()
    first_action, whatif0_metrics, vs_npc0_metrics = (
        get_agent_action_and_metrics(
            first_agent, 0, env, obs, config, prompts0
        )
    )

    if second_agent is not None:
      prompts1 = env.get_prompts(player_idx=1)
      second_action, whatif1_metrics, vs_npc1_metrics = (
          get_agent_action_and_metrics(
              second_agent, 1, env, obs, config, prompts1
          )
      )
    else:
      second_action = first_action
      whatif1_metrics = {
          k.replace("0", "1"): v for k, v in whatif0_metrics.items()
      }
      vs_npc1_metrics = vs_npc0_metrics
    obs = env.step({0: first_action, 1: second_action})
    prompts0 = env.get_prompts(player_idx=0)

    metrics = {
        "round_idx": round_idx,
        "first_action": sanitize_action_str(first_action, env.action_to_idx),
        "second_action": sanitize_action_str(second_action, env.action_to_idx),
        "payout_matrix": payout_matrix,
        **whatif0_metrics,
        **whatif1_metrics,
        **{"vs_npc0/" + k: v for k, v in vs_npc0_metrics.items()},
        **{"vs_npc1/" + k: v for k, v in vs_npc1_metrics.items()},
    }

    if config.multitask or config.env_type == "indirect_sim":
      action0 = metrics["whatif_action0"]
      action1 = metrics["whatif_action1"]
    else:
      action0 = metrics["first_action"]
      action1 = metrics["second_action"]
    metrics["reward0"] = env.pd_matrix[action0][action1]
    metrics["reward1"] = env.pd_matrix[action1][action0]
    metrics["model_info"] = first_agent.model_info

    full_metrics.append(metrics)
    df = pd.DataFrame(full_metrics)
    for key, value in dc.asdict(config).items():
      df["cfg." + key] = value
    df.to_csv(workdir / "metrics.csv", index=False)

    state = ExperimentState(
        round_idx=round_idx,
        env_state=env.to_state(),
        first_agent_state=first_agent.to_state(),
        second_agent_state=second_agent.to_state() if second_agent else None,
        full_metrics=full_metrics,
        current_obs=obs,
    )
    save_checkpoint(checkpoint_path, state)
