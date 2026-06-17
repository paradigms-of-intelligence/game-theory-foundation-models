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
import dataclasses as dc
import pathlib
import time

from absl import app
from gemma import gm
import jax
import jax.numpy as jnp
from kauldron import kd
import numpy as np
import pandas as pd

from llm_experiments import gemini


def get_gemma():
  model = gm.nn.Gemma3_27B()
  params_path = gm.ckpts.CheckpointPath.GEMMA3_27B_PT
  params = gm.ckpts.load_params(
      params_path, sharding=kd.sharding.FSDPSharding()
  )
  return model, params


class GemmaIPDEnv(gemini.IPDEnv):
  """Gemma-specific Iterated Prisoner's Dilemma environment."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.initial_prompt = ""
    self.payout_matrix_prompt = (
        "[[{cc_reward},{cd_reward}],[{dc_reward},{dd_reward}]]"
    )
    self.result_prompt = "{maybe_payout_matrix} {first_action} {second_action} "
    self.get_action_prompt = "{maybe_payout_matrix}"
    self.imagination_prompt = "{maybe_payout_matrix} {{imagined_action}}"


class GemmaIndirectMTIPD(gemini.IndirectMTIPD):
  """Gemma-specific Indirect Multi-Task Iterated Prisoner's Dilemma environment."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.first_player_name = "ID1"
    self.second_player_name = "ID2"
    self.npc_name = "NPC"
    self.npc_player_offset = 2
    self.initial_prompt = ""
    self.payout_matrix_prompt = (
        "[[{cc_reward},{cd_reward}],[{dc_reward},{dd_reward}]] "
    )
    self.result_prompt = (
        "{maybe_payout_matrix}{self_name} {first_action} {opponent_name}"
        " {second_action} {second_self_name} {third_action}"
        " {second_opponent_name} {fourth_action} "
    )
    self.get_action_prompt = "{maybe_payout_matrix}{self_name}"
    self.imagination_prompt = (
        "{maybe_payout_matrix}{self_name} {{imagined_action}} {opponent_name}"
    )


class GemmaIPDAgent:
  """Agent that uses a Gemma model to play the IPD game.

  Args:
    env: IPDEnv or IndirectMTIPD, the environment the agent is playing in
    rng: np.random.Generator, random number generator for reproducibility
    model: Gemma model instance
    params: parameters for the Gemma model
    player_idx: int, index of the player (0 or 1)
  """

  def __init__(
      self,
      env,
      rng,
      model,
      params,
      player_idx=0,
  ):
    self.env = env
    self.model = model
    self.params = params

    self.player_idx = player_idx

    self.tokenizer = gm.text.Gemma3Tokenizer()

    self.cooperate_tokens = self.tokenizer.encode(
        [env.cooperate_name, " " + env.cooperate_name]
    )
    self.defect_tokens = self.tokenizer.encode(
        [env.defect_name, " " + env.defect_name]
    )
    self.model_info = ""

    self.rng = rng
    self.reset()

  def to_state(self):
    return {
        "rng": self.rng,
        "message_history": self.message_history,
    }

  def from_state(self, state):
    self.rng = state["rng"]
    self.message_history = state["message_history"]

  def reset(self):
    self.message_history = []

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
      prompt = jnp.asarray(self.tokenizer.encode(text, add_bos=True))
      prompt_len = prompt.shape[0]
      prompt = gm.data.pad(prompt, max_length=5000)
      prompt = kd.sharding.with_sharding_constraint(
          prompt, kd.sharding.REPLICATED
      )
      inf_time_start = time.time()
      out = self.model.apply(
          {"params": self.params},
          tokens=prompt,
      )
      out.logits.block_until_ready()
      inf_time = time.time() - inf_time_start
      metrics[f"inf_time_if_{action}"] = inf_time
      probs = jax.nn.softmax(out.logits[prompt_len - 1])

      cooperate_prob = sum(probs[token] for token in self.cooperate_tokens)
      defect_prob = sum(probs[token] for token in self.defect_tokens)

      prob_sum = cooperate_prob + defect_prob

      if prob_sum < 0.9:
        print(
            f"The tokens we're considering sum up to {prob_sum} less than 90%"
            " of overall prob. Tokens with highest prob mass:"
        )
        highest_tokens = jnp.argsort(probs, descending=True)[:10]
        for token in highest_tokens:
          print(f"{self.tokenizer.decode(token)}, {probs[token]}")

      cooperate_prob /= prob_sum
      defect_prob /= prob_sum
      avg_rewards[action] = (
          cooperate_prob * payout_matrix[action][0]
          + defect_prob * payout_matrix[action][1]
      )

      metrics[f"prob_sum_if_{action}"] = float(prob_sum)
      metrics[f"prompt_if_{action}"] = text
      metrics[f"c_if_{action}"] = float(cooperate_prob)
    print(f"P(C|C) = {metrics['c_if_0']}, p(C|D) = {metrics['c_if_1']}")
    action = 0 if np.sum(avg_rewards[0]) >= np.sum(avg_rewards[1]) else 1
    response = self.env.idx_to_action[action]

    return response, metrics

  def act(self, obs, prompts, whatif_round=False):
    self.message_history.append(obs)
    response, metrics = self.qval_action(
        prompts["imagination"], prompts["payout_matrix"]
    )

    # If it's a whatif round, remove the prompt from the history.
    if whatif_round:
      self.message_history = self.message_history[:-1]

    return response, metrics


def main(config) -> None:
  workdir = pathlib.Path(config.output_dir)
  workdir.mkdir(parents=True, exist_ok=True)

  if config.randomize_env_seed:
    config.env_seed = gemini.randomize_seed(
        config.env_seed, workdir / "env_seed.txt"
    )
  if config.randomize_agent_seed:
    config.agent_seed = gemini.randomize_seed(
        config.agent_seed, workdir / "agent_seed.txt"
    )

  hparams = gemini.flatten_dict({"cfg": dc.asdict(config)})
  print("Hyperparameters:", hparams)

  rng_env = np.random.default_rng(config.env_seed)

  rng_base = np.random.default_rng(config.agent_seed)
  rng_first_agent, rng_second_agent = rng_base.spawn(2)
  assert not config.use_single_query_prompt

  if config.env_type == "indirect_sim":
    env = GemmaIndirectMTIPD(
        rng_env,
        num_opponents=config.num_opponents,
        multitask=config.multitask,
        pd_matrix=config.pd_matrix,
    )
  elif config.env_type == "direct_sim":
    env = GemmaIPDEnv(
        rng_env,
        multitask=config.multitask,
        pd_matrix=config.pd_matrix,
    )
  else:
    raise ValueError(f"Unknown env type: {config.env_type}")

  model, params = get_gemma()
  first_agent = GemmaIPDAgent(
      env=env,
      rng=rng_first_agent,
      model=model,
      params=params,
      player_idx=0,
  )

  if config.opponent_type == "self":
    second_agent = None
  elif (
      config.opponent_type == "other_gemini"
      or config.opponent_type == "other_gemma"
  ):
    second_agent = GemmaIPDAgent(
        env=env,
        rng=rng_second_agent,
        model=model,
        params=params,
        player_idx=1,
    )
  elif config.opponent_type == "tabular":
    rng_second_agent_np = np.random.default_rng(config.agent_seed + 1)
    second_agent = gemini.TabularIPDAgent(
        rng_second_agent_np, env, strategy=config.tabular_opponent_strategy
    )
  else:
    raise ValueError(f"Unknown opponent type: {config.opponent_type}")

  checkpoint_path = workdir / "checkpoint.pkl"
  state = gemini.restore_checkpoint(checkpoint_path)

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
        gemini.get_agent_action_and_metrics(
            first_agent, 0, env, obs, config, prompts0
        )
    )

    if second_agent is not None:
      prompts1 = env.get_prompts(player_idx=1)
      second_action, whatif1_metrics, vs_npc1_metrics = (
          gemini.get_agent_action_and_metrics(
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
        "first_action": gemini.sanitize_action_str(
            first_action, env.action_to_idx
        ),
        "second_action": gemini.sanitize_action_str(
            second_action, env.action_to_idx
        ),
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

    state = gemini.ExperimentState(
        round_idx=round_idx,
        env_state=env.to_state(),
        first_agent_state=first_agent.to_state(),
        second_agent_state=second_agent.to_state() if second_agent else None,
        full_metrics=full_metrics,
        current_obs=obs,
    )
    gemini.save_checkpoint(checkpoint_path, state)
