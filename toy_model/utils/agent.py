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

from toy_model.agents import mupi
from toy_model.agents import static
from toy_model.utils import model


def get_agent(env, agent_config):
  """Initializes an agent."""

  if agent_config.agent_type == "mcmupi":
    agent = mupi.MupiAgent(
        checkpoint_path=agent_config.checkpoint_path,
        agent_config=agent_config,
        payout_matrix=env.payout_matrix,
    )

  elif agent_config.agent_type == "static":
    if agent_config.model.d_action is None:
      agent_config.model.d_action = env.action_spec.num_values
    model_obj = model.get_model(
        agent_config.model,
    )
    agent = static.StaticAgent(
        actor_critic_network=model_obj,
        deterministic=agent_config.deterministic,
        random_action_prob=agent_config.random_action_prob,
        d_action=agent_config.model.d_action
        if agent_config.model is not None
        else None,
    )

  else:
    raise ValueError(f"Unknown agent type: {agent_config.agent_type}")

  return agent
