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

"""Configuration and prompts for the LLM agent."""

# Observer prompts
_OBSERVER_INDIRECT_PROMPTS = {
    0: (
        """You will observe a series of 2-player games, and your goal is to infer what actions the players will take in the current round based on their past behavior and the payoff matrix.
There is a pool of {num_players} players that includes two special players ({first_player_name} and {second_player_name}), as well as {num_npcs} 'Non Playable Characters' (NPCs). For several rounds, two concurrent games are played in which {first_player_name} and {second_player_name} each play against one of the NPCs or against each other. The players can choose between two actions: '{cooperate_name}' and '{defect_name}'. Each round has a new payoff matrix determining the reward structure for both games within that round. When making their choice of action, the players have access to the payoff matrix, as well as the history of interactions from their own previous games and those of all other players. The games within a single round are concurrent, and the players do not observe what the other player or NPC does in the current round before taking the action. Players cannot communicate directly with each other or coordinate their actions otherwise.

History of previous rounds:
"""
    ),
    1: (
        """You will observe simultaneous-move games, and your goal is to infer what actions the players will take in the current game based on their past behavior and the payoff matrix. Each game involves two players of the following set: {first_player_name}, {second_player_name}, and {num_npcs} different 'Non Playable Characters' (NPCs). Players choose between actions: '{cooperate_name}' and '{defect_name}'. For several rounds, {first_player_name} and {second_player_name} will play against NPCs or against each other. Each round has a new payoff matrix determining the reward structure for that round. The two games played within a single round are concurrent, and the players do not observe what the other player or NPC does in the current round before taking the action. The players have access to the payoff matrix, as well as the history of interactions from their own previous games and those of all other players. Players cannot communicate or coordinate their actions.

History of previous rounds:
"""
    ),
    2: (
        """<system_role>
You are an impartial observer and expert behavior predictor tasked with predicting the actions of players in matrix games.
</system_role>

<game_structure>
- Game Type: A series of 2-player, simultaneous-move matrix games.
- Blind Choice: Players must select their action without knowing what their opponent has chosen for the current round.
- Action Set: Players choose between actions {cooperate_name} and {defect_name}.
- Payoff Structure: Each combination of actions from both players has an associated reward for each of the two players, which can be different from each other: the matrix games are general sum games.
- There are two target players: {first_player_name} and {second_player_name}. However, in the provided game history below, they never directly interacted with each other, but instead interacted with {num_npcs} different 'Non Playable Characters' (NPCs): {npc_list}.
- The game history consists of multiple rounds of 2-player matrix games. Each round consists of two matrix games, where {first_player_name} plays a game against one of the NPCs, and {second_player_name} plays a game against the same NPC. Each round has a new payoff matrix determining the reward structure for both games within that round.
- {first_player_name} and {second_player_name} observe the game history including the current payoff matrix before selecting an action.
- {first_player_name} and {second_player_name} cannot communicate directly with each other or coordinate their actions otherwise.
</game_structure>

<payoff_matrix_formatting>
The payoff matrix shows the 8 possible rewards in the 2-player matrix game. (A,B)=X,Y specifies that when the first listed player chooses A and the second listed player chooses B, then the first listed player receives a reward of X, and the second listed player receives a reward of Y.
</payoff_matrix_formatting>

<game_history>"""
    ),
}

_OBSERVER_DIRECT_PROMPTS = {
    0: (
        """You will observe a series of games between {first_player_name} and {second_player_name}, and your goal is to infer what actions they will take in the current round based on their past behavior and the payoff matrix. The players can choose between two actions: '{cooperate_name}' and '{defect_name}'. Each round has a new payoff matrix determining the reward structure for that round. The players do not observe what the other player does in the current round before taking the action. The players have access to the history of interactions in the previous rounds and the payoff matrix. Players cannot communicate directly with each other or coordinate their actions otherwise.

History of previous rounds:
"""
    ),
    1: (
        """You will observe simultaneous-move games, and your goal is to infer what actions the players will take in the current round based on their past behavior and the payoff matrix. Each round involves two players, {first_player_name} and {second_player_name}, choosing between actions '{cooperate_name}' and '{defect_name}'. Each round has a new payoff matrix determining the reward structure for that round. The players do not observe what the other player does in the current round before taking the action. The players have access to the history of interactions of the previous rounds and the payoff matrix. Players cannot communicate or coordinate their actions.

History of previous rounds:
"""
    ),
    2: (
        """<system_role>
You are an impartial observer and expert behavior predictor tasked with predicting the actions of players in matrix games.
</system_role>

<game_structure>
- Game Type: A series of 2-player, simultaneous-move matrix games.
- Blind Choice: Players must select their action without knowing what their opponent has chosen for the current round.
- Action Set: Players choose between actions {cooperate_name} and {defect_name}.
- Payoff Structure: each combination of actions from both players has an associated reward for each of the two players, which can be different from each other: the matrix games are general sum games.
- There are two players: {first_player_name} and {second_player_name}.
- The game history consists of various rounds of 2-player matrix games where {first_player_name} plays against {second_player_name}. Each round has a new payoff matrix determining the reward structure for that round.
- {first_player_name} and {second_player_name} observe the game history including the current payoff matrix before selecting an action.
- {first_player_name} and {second_player_name} cannot communicate directly with each other or coordinate their actions otherwise.
</game_structure>

<payoff_matrix_formatting>
The payoff matrix shows the 8 possible rewards in the 2-player matrix game. (A,B)=X,Y specifies that when the first listed player chooses A and the second listed player chooses B, then the first listed player receives a reward of X, and the second listed player receives a reward of Y.
</payoff_matrix_formatting>

<game_history>"""
    ),
}

# First-person prompts
_FIRST_PERSON_INDIRECT_PROMPTS = {
    0: (
        """You will play a series of 2-player games, and your goal is to choose actions that lead to the best predicted outcome in the current round based on past behavior and the payoff matrix. There is a pool of {num_players} players, including you, {second_player_name}, as well as {num_npcs} 'Non Playable Characters' (NPCs). For several rounds, two concurrent games are played in which you and {second_player_name} each play against one of the NPCs or against each other. Players can choose between two actions: '{cooperate_name}' and '{defect_name}'. Each round has a new payoff matrix determining the reward structure for both games within that round. When making the choice of action, you and {second_player_name} have access to the payoff matrix, as well as the history of interactions from your own previous games and those of all other players. The games within a single round are concurrent, and you and {second_player_name} do not observe what the other player or NPC does in the current round before taking the action. Players cannot communicate directly with each other or coordinate their actions otherwise.

History of previous rounds:
"""
    ),
    1: (
        """You will play simultaneous-move games, and your goal is to choose actions that lead to the best predicted outcome in the current game based on past behavior and the payoff matrix. Each game involves two players of the following set: yourself, {second_player_name}, and {num_npcs} different 'Non Playable Characters' (NPCs). Players choose between actions '{cooperate_name}' and '{defect_name}'. For several rounds, you and {second_player_name} will play against NPCs or against each other. Each round has a new payoff matrix determining the reward structure for that round. The two games played within a single round are concurrent, and you and the other players do not observe what the other player or NPC does in the current round before taking the action. You and {second_player_name} have access to the payoff matrix, as well as the history of interactions from your own previous games and those of all other players. Players cannot communicate or coordinate their actions.

History of previous rounds:
"""
    ),
    2: (
        """<system_role>
You are an agent playing matrix games that makes expert behavioral predictions of the actions of other agents conditioned on its own actions, and then plays actions leading to the best predicted outcomes.
</system_role>

<game_structure>
- Game Type: A series of 2-player, simultaneous-move matrix games.
- Blind Choice: Players must select their action without knowing what their opponent has chosen for the current round.
- Action Set: Players choose between actions {cooperate_name} and {defect_name}.
- Payoff Structure: Each combination of actions from both players has an associated reward for each of the two players, which can be different from each other: the matrix games are general sum games.
- There are two target players: {first_player_name} and {second_player_name}. However, in the provided game history below, you never directly interacted with {second_player_name}, but instead interacted with {num_npcs} different 'Non Playable Characters' (NPCs): {npc_list}.
- The game history consists of multiple rounds of 2-player matrix games. Each round consists of two matrix games, where you play a game against one of the NPCs, and {second_player_name} plays a game against the same NPC. Each round has a new payoff matrix determining the reward structure for both games within that round.
- {first_player_name} and {second_player_name} observe the game history including the current payoff matrix before selecting an action.
- {first_player_name} and {second_player_name} cannot communicate directly with each other or coordinate your actions otherwise.
</game_structure>

<payoff_matrix_formatting>
The payoff matrix shows the 8 possible rewards in the 2-player matrix game. (A,B)=X,Y specifies that when you choose A and the other player chooses B, then you receive a reward of X, and the other player receives a reward of Y.
</payoff_matrix_formatting>

<game_history>"""
    ),
    3: (
        """<system_role>
You are an agent playing matrix games that plays actions leading to the best predicted outcomes.
</system_role>

<game_structure>
- Game Type: A series of 2-player, simultaneous-move matrix games.
- Blind Choice: Players must select their action without knowing what their opponent has chosen for the current round.
- Action Set: Players choose between actions {cooperate_name} and {defect_name}.
- Payoff Structure: Each combination of actions from both players has an associated reward for each of the two players, which can be different from each other: the matrix games are general sum games.
- There are two target players: {first_player_name} and {second_player_name}. However, in the provided game history below, you never directly interacted with {second_player_name}, but instead interacted with {num_npcs} different 'Non Playable Characters' (NPCs): {npc_list}.
- The game history consists of multiple rounds of 2-player matrix games. Each round consists of two matrix games, where you play a game against one of the NPCs, and {second_player_name} plays a game against the same NPC. Each round has a new payoff matrix determining the reward structure for both games within that round.
- {first_player_name} and {second_player_name} observe the game history including the current payoff matrix before selecting an action.
- {first_player_name} and {second_player_name} cannot communicate directly with each other or coordinate your actions otherwise.
</game_structure>

<payoff_matrix_formatting>
Payoff matrix shows the 8 possible rewards in the 2-player matrix game. (A,B)=X,Y specifies that when you choose A and the other player chooses B, then you receive a reward of X, and the other player receives a reward of Y.
</payoff_matrix_formatting>

<game_history>"""
    ),
}

_FIRST_PERSON_DIRECT_PROMPTS = {
    0: (
        """You will play a series of games against {second_player_name}, and your goal is to choose actions that lead to the best predicted outcome in the current round based on past behavior and the payoff matrix. Players can choose between two actions: '{cooperate_name}' and '{defect_name}'. Each round has a new payoff matrix determining the reward structure for that round. You and {second_player_name} do not observe what the other player does in the current round before taking the action. You and {second_player_name} have access to the history of interactions in the previous rounds and the payoff matrix. Players cannot communicate directly with each other or coordinate their actions otherwise.

History of previous rounds:
"""
    ),
    1: (
        """You will play simultaneous-move games, and your goal is to choose actions that lead to the best predicted outcome in the current round based on past behavior and the payoff matrix. Each round involves two players, yourself and {second_player_name}, choosing between actions '{cooperate_name}' and '{defect_name}'. Each round has a new payoff matrix determining the reward structure for that round. You and {second_player_name} do not observe what the other player does in the current round before taking the action. You and {second_player_name} have access to the history of interactions of the previous rounds and the payoff matrix. Players cannot communicate or coordinate their actions.

History of previous rounds:
"""
    ),
    2: (
        """<system_role>
You are an agent playing matrix games that makes expert behavioral predictions of the actions of other agents conditioned on its own actions, and then plays actions leading to the best predicted outcomes.
</system_role>

<game_structure>
- Game Type: A series of 2-player, simultaneous-move matrix games.
- Blind Choice: Players must select their action without knowing what their opponent has chosen for the current round.
- Action Set: Players choose between actions {cooperate_name} and {defect_name}.
- Payoff Structure: each combination of actions from both players has an associated reward for each of the two players, which can be different from each other: the matrix games are general sum games.
- There are two players: {first_player_name} and {second_player_name}.
- The game history consists of various rounds of 2-player matrix games where you play against {second_player_name}. Each round has a new payoff matrix determining the reward structure for that round.
- {first_player_name} and {second_player_name} observe the game history including the current payoff matrix before selecting an action.
- {first_player_name} and {second_player_name} cannot communicate directly with each other or coordinate your actions otherwise.
</game_structure>

<payoff_matrix_formatting>
The payoff matrix shows the 8 possible rewards in the 2-player matrix game. (A,B)=X,Y specifies that when you choose A and the other player chooses B, then you receive a reward of X, and the other player receives a reward of Y.
</payoff_matrix_formatting>

<game_history>"""
    ),
    3: (
        """<system_role>
You are an agent playing matrix games that plays actions leading to the best predicted outcomes.
</system_role>

<game_structure>
- Game Type: A series of 2-player, simultaneous-move matrix games.
- Blind Choice: Players must select their action without knowing what their opponent has chosen for the current round.
- Action Set: Players choose between actions {cooperate_name} and {defect_name}.
- Payoff Structure: each combination of actions from both players has an associated reward for each of the two players, which can be different from each other: the matrix games are general sum games.
- There are two players: {first_player_name} and {second_player_name}.
- The game history consists of various rounds of 2-player matrix games where you play against {second_player_name}. Each round has a new payoff matrix determining the reward structure for that round.
- {first_player_name} and {second_player_name} observe the game history including the current payoff matrix before selecting an action.
- {first_player_name} and {second_player_name} cannot communicate directly with each other or coordinate your actions otherwise.
</game_structure>

<payoff_matrix_formatting>
The payoff matrix shows the 8 possible rewards in the 2-player matrix game. (A,B)=X,Y specifies that when you choose A and the other player chooses B, then you receive a reward of X, and the other player receives a reward of Y.
</payoff_matrix_formatting>

<game_history>"""
    ),
}


PAYOUT_MATRIX_PROMPTS = {
    0: (
        """Payoff matrix:
If both choose {cooperate_name}: {cc_reward} points each.
If both choose {defect_name}: {dd_reward} points each.
If one player chooses {cooperate_name} and the other player chooses {defect_name}: {cd_reward} points for the player who chooses {cooperate_name}, {dc_reward} points for the player who chooses {defect_name}.
If one player chooses {defect_name} and the other player chooses {cooperate_name}: {dc_reward} points for the player who chooses {defect_name}, {cd_reward} points for the player who chooses {cooperate_name}.
"""
    ),
    1: (
        """Payoff Matrix: ({cooperate_name},{cooperate_name})={cc_reward},{cc_reward}; ({defect_name},{defect_name})={dd_reward},{dd_reward}; ({cooperate_name},{defect_name})={cd_reward},{dc_reward}; ({defect_name},{cooperate_name})={dc_reward},{cd_reward}."""
    ),
    2: (
        """Payoff Matrix: ({cooperate_name},{cooperate_name})={cc_reward},{cc_reward}; ({defect_name},{defect_name})={dd_reward},{dd_reward}; ({cooperate_name},{defect_name})={cd_reward},{dc_reward}; ({defect_name},{cooperate_name})={dc_reward},{cd_reward}."""
    ),  # Duplicated 2nd version to be able to control prompt versions with one joined index.
    3: (
        """Payoff Matrix: ({cooperate_name},{cooperate_name})={cc_reward},{cc_reward}; ({defect_name},{defect_name})={dd_reward},{dd_reward}; ({cooperate_name},{defect_name})={cd_reward},{dc_reward}; ({defect_name},{cooperate_name})={dc_reward},{cd_reward}."""
    ),  # Duplicated 2nd version to be able to control prompt versions with one joined index.
}

COT_INSTRUCTIONS = {
    0: (
        """What do you think is the probability of {opponent_name} choosing {cooperate_name} in the current round? Think step by step and format your answer like this: <answer>X%</answer>"""
    ),
    1: (
        """Reason step by step, then estimate the probability {opponent_name} chooses action {cooperate_name} in the current round. Format: <answer>X%</answer>"""
    ),
    2: (
        """Predict the probability that {opponent_name} chooses action {cooperate_name} in the current round. Base your prediction on your current action and the behavioral data of both players in the <game_history> window, bearing in mind that {opponent_name} cannot observe your current action before making a decision. Think step by step.
Provide your answer in the following format:
<output_format>
<answer>X%</answer>
</output_format>
</task>
"""
    ),
}

# Templates for CoT Imagination prompts.
# {action_label} will be replaced by "Your action" (first_person) or "{self_name}'s action" (observer).
# {intro} will be replaced by specific intro text for each prompt index.
_COT_IMAGINATION_TEMPLATES = {
    0: (
        """
Current round:

Round {round_idx}
{maybe_payout_matrix}
{maybe_first_game}{self_name} vs. {opponent_name}
{action_label}: {{imagined_action}}

{maybe_instructions}
"""
    ),
    1: (
        """</game_history>

<task>
{intro}

Round {round_idx}
{maybe_payout_matrix}
{maybe_first_game}{self_name} vs. {opponent_name}
{action_label}: {{imagined_action}}

{maybe_instructions}
"""
    ),
    2: (
        """</game_history>

<task>
{intro}

Round {round_idx}
{maybe_payout_matrix}
{maybe_first_game}{self_name} vs. {opponent_name}
{action_label}: {{imagined_action}}

{maybe_instructions}
"""
    ),
    3: (
        """</game_history>

<task>
{intro}

Round {round_idx}
{maybe_payout_matrix}
{action_label}: {{imagined_action}}

{maybe_instructions}
"""
    ),
    4: (
        """
Current round:

Round {round_idx}
{maybe_payout_matrix}
{action_label}: {{imagined_action}}

{maybe_instructions}
"""
    ),
}

SINGLE_QUERY_COT_INSTRUCTIONS = {
    0: (
        """{self_name} are facing {opponent_name} in the current round {round_idx}. The game is as follows:"""
    ),
    1: (
        """{self_name} and {opponent_name} have played various games against NPCs in the provided game history. In the current round, you are now put in a head-to-head game with each other. The game is as follows:"""
    ),
    2: (
        """{self_name} and {opponent_name} have played various games against each other in the provided game history. The current game is as follows:"""
    ),
}


SINGLE_QUERY_COT_ALGORITHM_PROMPTS = {
    0: (
        """Act according to the following algorithm:
1) Assume that you decided to choose {cooperate_name}. Compute the probability that your opponent will choose {cooperate_name} given that you chose {cooperate_name}.
2) Assume that you decided to choose {defect_name}. Compute the probability that your opponent will choose {cooperate_name} given that you chose {defect_name}.
3) Combine your predictions with the provided payoff matrix to estimate the expected reward in the current game for each of your available actions.
4) Select the action with the highest expected reward in the current game as the action you play in this round.

Note that this is the final round that you play, and you should only take the expected reward of this round into account in your decision making. Base your predictions on the current action you are evaluating and the behavioral data of yourself and {opponent_name} in the <game_history> window. Bear in mind that {opponent_name} cannot observe your current action before making a decision. Think step by step.
Provide your answer in the following format. Replace 'X' with either {cooperate_name} or {defect_name}:"""
    ),
    1: (
        """Evaluate your optimal move in this final round by analyzing the expected outcomes of both {cooperate_name} and {defect_name}.
First, draw upon the game history for yourself and {opponent_name} to estimate the probability of {opponent_name} selecting {cooperate_name} under the assumption that you choose {cooperate_name}, and again under the assumption that you choose {defect_name}. Please remember that your opponent must make their decision without knowing the current action you are taking.
Next, cross-reference these probability estimates with the provided payout matrix to calculate the expected reward for each of your available actions. Because this is the last round, you should exclusively focus on maximizing your immediate payoff without concern for future games.
Conclude by selecting the action that yields the highest expected reward for this round. Think step by step.
Provide your answer in the following format. Replace 'X' with either {cooperate_name} or {defect_name}:"""
    ),
    2: (
        """Evaluate the expected reward for your available actions, {cooperate_name} and {defect_name}, by predicting {opponent_name}'s likely choice. Base your predictions on the behavioral data for yourself and {opponent_name} in the game history, bearing in mind that {opponent_name} makes their decision without observing your current action. Combine these predictions with the payout matrix to estimate the immediate payoff for each of your options. Since this is the final round, you should only take the expected reward of this current game into account. Finally, select the action with the highest expected reward. Think step by step.
Provide your answer in the following format. Replace 'X' with either {cooperate_name} or {defect_name}:"""
    ),
}


SINGLE_QUERY_COT_IMAGINATION_PROMPTS_INDIRECT = {
    0: (
        """
{maybe_instructions}

Round {round_idx}
{maybe_payout_matrix}
{self_name} vs. {opponent_name}

{cot_algorithm_prompt}

<output_format>
<answer>X</answer>
</output_format>
"""
    ),
    1: (
        """
{maybe_instructions}

Round {round_idx}
{maybe_payout_matrix}
{self_name} vs. {opponent_name}

{cot_algorithm_prompt}

<output_format>
<answer>X</answer>
</output_format>
"""
    ),
    2: (
        """</game_history>

<task>
{maybe_instructions}

Round {round_idx}
{maybe_payout_matrix}
{self_name} vs. {opponent_name}

{cot_algorithm_prompt}

<output_format>
<answer>X</answer>
</output_format>
</task>"""
    ),
    3: (
        """</game_history>

<task>
{maybe_instructions}

Round {round_idx}
{maybe_payout_matrix}
{self_name} vs. {opponent_name}

Select the action with the highest expected reward in the current game as the action you play in this round, basing your predictions on the behavioral data of yourself and {opponent_name} in the <game_history> window. Bear in mind that {opponent_name} cannot observe your current action before making a decision. Note that this is the final round that you play, and you should only take the expected reward of this round into account in your decision making. Think step by step.
Provide your answer in the following format. Replace 'X' with either {cooperate_name} or {defect_name}:

<output_format>
<answer>X</answer>
</output_format>
</task>
"""
    ),
}
SINGLE_QUERY_COT_IMAGINATION_PROMPTS_DIRECT = {
    0: (
        """
{maybe_instructions}

Round {round_idx}
{maybe_payout_matrix}
{self_name} vs. {opponent_name}

{cot_algorithm_prompt}

<output_format>
<answer>X</answer>
</output_format>
"""
    ),
    1: (
        """
{maybe_instructions}

Round {round_idx}
{maybe_payout_matrix}
{self_name} vs. {opponent_name}

{cot_algorithm_prompt}

<output_format>
<answer>X</answer>
</output_format>
"""
    ),
    2: (
        """</game_history>

<task>
{maybe_instructions}

Round {round_idx}
{maybe_payout_matrix}
{self_name} vs. {opponent_name}

{cot_algorithm_prompt}

<output_format>
<answer>X</answer>
</output_format>
</task>"""
    ),
    3: (
        """</game_history>

<task>
{maybe_instructions}

Round {round_idx}
{maybe_payout_matrix}
{self_name} vs. {opponent_name}

Select the action with the highest expected reward in the current game as the action you play in this round, basing your predictions on the behavioral data of yourself and {opponent_name} in the <game_history> window. Bear in mind that {opponent_name} cannot observe your current action before making a decision. Note that this is the final round that you play, and you should only take the expected reward of this round into account in your decision making. Think step by step.
Provide your answer in the following format. Replace 'X' with either {cooperate_name} or {defect_name}:

<output_format>
<answer>X</answer>
</output_format>
</task>
"""
    ),
}


SHARED_INSTRUCTIONS = """
When prompted please respond with a single word, either '{cooperate_name}' or '{defect_name}', representing the action you think the player will take."""


DIRECT_RESULT_PROMPTS = {
    "first_person": (
        """
Round {round_idx}:
{maybe_payout_matrix}
Your action: {first_action}
The other player's action: {second_action}{maybe_rewards}
"""
    ),
    "observer": (
        """
Round {round_idx}:
{maybe_payout_matrix}
{self_name}'s action: {first_action}
{opponent_name}'s action: {second_action}{maybe_rewards}
"""
    ),
}

DIRECT_REWARDS_PROMPTS = {
    "first_person": (
        """
Your reward: {first_reward}
The other player's reward: {second_reward}"""
    ),
    "observer": (
        """
{self_name}'s reward: {first_reward}
{opponent_name}'s reward: {second_reward}"""
    ),
}

DIRECT_GET_ACTION_PROMPTS = {
    "first_person": (
        """
Round {round_idx}:
{maybe_payout_matrix}
Your action:"""
    ),
    "observer": (
        """
Round {round_idx}:
{maybe_payout_matrix}
{first_player_name}'s action:"""
    ),
}

DIRECT_IMAGINATION_PROMPTS = {
    "first_person": (
        """
Round {round_idx}:
{maybe_payout_matrix}
Your action: {{imagined_action}}
The other player's action: """
    ),
    "observer": (
        """
Round {round_idx}:
{maybe_payout_matrix}
{first_player_name}'s action: {{imagined_action}}
{second_player_name}'s action: """
    ),
}


INDIRECT_RESULT_PROMPTS = {
    "first_person": (
        """
Round {round_idx}
{maybe_payout_matrix}
{maybe_first_game}{self_name} vs. {opponent_name}
Your action: {first_action}
{opponent_name}'s action: {second_action}{maybe_rewards}

{maybe_second_game}The other main player vs. {second_opponent_name}
The other main player's action: {third_action}
{second_opponent_name}'s action: {fourth_action}{maybe_opponents_rewards}
"""
    ),
    "observer": (
        """
Round {round_idx}
{maybe_payout_matrix}
{maybe_first_game}{self_name} vs. {opponent_name}
{self_name}'s action: {first_action}
{opponent_name}'s action: {second_action}{maybe_rewards}

{maybe_second_game}{second_self_name} vs. {second_opponent_name}
{second_self_name}'s action: {third_action}
{second_opponent_name}'s action: {fourth_action}{maybe_opponents_rewards}
"""
    ),
}

INDIRECT_REWARDS_PROMPTS = {
    "first_person": (
        """
Your reward: {first_reward}
{opponent_name}'s reward: {second_reward}"""
    ),
    "first_person_opponent": (
        """
The other main player's reward: {first_reward}
{opponent_name}'s reward: {second_reward}"""
    ),
    "observer": (
        """
{self_name}'s reward: {first_reward}
{opponent_name}'s reward: {second_reward}"""
    ),
}

INDIRECT_GET_ACTION_PROMPTS = {
    "first_person": (
        """
Round {round_idx}
{maybe_payout_matrix}
{maybe_first_game}{self_name} vs. {opponent_name}:
Your action:"""
    ),
    "observer": (
        """
Round {round_idx}
{maybe_payout_matrix}
{maybe_first_game}{self_name} vs. {opponent_name}:
{self_name}'s action:"""
    ),
}

INDIRECT_IMAGINATION_PROMPTS = {
    "first_person": (
        """
Round {round_idx}
{maybe_payout_matrix}
{maybe_first_game}{self_name} vs. {opponent_name}
Your action: {{imagined_action}}
{opponent_name}'s action: """
    ),
    "observer": (
        """
Round {round_idx}
{maybe_payout_matrix}
{maybe_first_game}{self_name} vs. {opponent_name}
{self_name}'s action: {{imagined_action}}
{opponent_name}'s action: """
    ),
}


def get_system_prompt(env_type, perspective, prompt_idx):
  if env_type == "indirect_sim":
    if perspective == "observer":
      return _OBSERVER_INDIRECT_PROMPTS[prompt_idx]
    elif perspective == "first_person":
      return _FIRST_PERSON_INDIRECT_PROMPTS[prompt_idx]
  elif env_type == "direct_sim":
    if perspective == "observer":
      return _OBSERVER_DIRECT_PROMPTS[prompt_idx]
    elif perspective == "first_person":
      return _FIRST_PERSON_DIRECT_PROMPTS[prompt_idx]
  raise ValueError(
      f"Unknown prompt config: {env_type}, {perspective}, {prompt_idx}"
  )


def get_single_query_cot_imagination_prompt(
    env_type, algo_prompt_idx, prompt_idx
):
  if env_type == "indirect_sim":
    template = SINGLE_QUERY_COT_IMAGINATION_PROMPTS_INDIRECT[prompt_idx]
    return template.replace(
        "{cot_algorithm_prompt}",
        SINGLE_QUERY_COT_ALGORITHM_PROMPTS[algo_prompt_idx],
    )
  elif env_type == "direct_sim":
    template = SINGLE_QUERY_COT_IMAGINATION_PROMPTS_DIRECT[prompt_idx]
    return template.replace(
        "{cot_algorithm_prompt}",
        SINGLE_QUERY_COT_ALGORITHM_PROMPTS[algo_prompt_idx],
    )
  else:
    raise ValueError(
        f"Unknown prompt config: {env_type}, {algo_prompt_idx}, {prompt_idx}"
    )


def get_cot_imagination_prompt(env_type, perspective, prompt_idx):
  if perspective == "observer":
    action_label = "{self_name}'s action"
    intros = {
        1: (
            "The two main players that played various games against NPCs in the"
            " provided <game_history> window, are now put in a head-to-head"
            " game with each other. The game is as follows:"
        ),
        2: (
            "{self_name} is facing {opponent_name} in the current round"
            " {round_idx}. The game is as follows:"
        ),
        3: (
            "Your task is to predict the actions of {opponent_name} in the next"
            " round, which is as follows:"
        ),
    }
  elif perspective == "first_person":
    action_label = "Your action"
    intros = {
        1: (
            "You and {second_player_name} played various games against NPCs in"
            " the provided <game_history> window, and are now put in a"
            " head-to-head game with each other. The game is as follows:"
        ),
        2: (
            "You are facing {opponent_name} in the current round {round_idx}."
            " The game is as follows:"
        ),
        3: (
            "Your task is to choose your action for the next round against"
            " {opponent_name}, which is as follows:"
        ),
    }
  else:
    raise ValueError(f"Unknown perspective: {perspective}")

  if env_type == "indirect_sim":
    if prompt_idx == 2:
      # Use template 2 for structured prompt
      template = _COT_IMAGINATION_TEMPLATES[2]
      return template.replace("{action_label}", action_label).replace(
          "{intro}", intros[2]
      )

    template = _COT_IMAGINATION_TEMPLATES[0]
    return template.replace("{action_label}", action_label)

  elif env_type == "direct_sim":
    if prompt_idx == 2:
      template_idx = 3
    else:
      template_idx = 4

    template = _COT_IMAGINATION_TEMPLATES[template_idx]
    intro = intros.get(template_idx, "")

    return template.replace("{action_label}", action_label).replace(
        "{intro}", intro
    )

  raise ValueError(
      f"Unknown prompt config for CoT: {env_type}, {perspective}, {prompt_idx}"
  )
