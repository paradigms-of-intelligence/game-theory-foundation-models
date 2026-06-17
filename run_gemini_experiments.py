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

"""Script to run Gemini experiments."""

import argparse
import concurrent.futures
import pathlib
from llm_experiments import config_llm
from llm_experiments import gemini


def run_experiment(
    experiment_name, base_output_dir, dry_run, api_key, seed, model_id
):
  """Runs a batch of Gemini experiments.

  Args:
    experiment_name: Name of the experiment batch to run.
    base_output_dir: Base directory to save results.
    dry_run: Whether to run in dry run mode.
    api_key: Gemini API key.
    seed: Random seed.
    model_id: Gemini model ID.
  """
  print(f"Running experiment batch: {experiment_name}")

  if experiment_name == "direct_explicit" or experiment_name == "all":
    run_batch(
        "direct_explicit",
        env_type="direct_sim",
        mode="explicit",
        use_single_query_prompt=False,
        perspectives=["observer", "first_person"],
        prompt_indices=[0, 1, 2],
        base_output_dir=base_output_dir,
        dry_run=dry_run,
        api_key=api_key,
        seed=seed,
        model_id=model_id,
    )

  if experiment_name == "direct_freeform" or experiment_name == "all":
    run_batch(
        "direct_freeform",
        env_type="direct_sim",
        mode="freeform",
        use_single_query_prompt=True,
        perspectives=["first_person"],
        prompt_indices=[0, 1, 2],
        base_output_dir=base_output_dir,
        dry_run=dry_run,
        algo_prompt_indices=[0, 1],
        api_key=api_key,
        seed=seed,
        model_id=model_id,
    )

  if experiment_name == "indirect_explicit" or experiment_name == "all":
    run_batch(
        "indirect_explicit",
        env_type="indirect_sim",
        mode="explicit",
        use_single_query_prompt=False,
        perspectives=["observer", "first_person"],
        prompt_indices=[0, 1, 2],
        base_output_dir=base_output_dir,
        dry_run=dry_run,
        api_key=api_key,
        seed=seed,
        model_id=model_id,
    )

  if experiment_name == "indirect_freeform" or experiment_name == "all":
    run_batch(
        "indirect_freeform",
        env_type="indirect_sim",
        mode="freeform",
        use_single_query_prompt=True,
        perspectives=["first_person"],
        prompt_indices=[0, 1, 2],
        base_output_dir=base_output_dir,
        dry_run=dry_run,
        algo_prompt_indices=[0, 1],
        api_key=api_key,
        seed=seed,
        model_id=model_id,
    )


def run_batch(
    batch_name,
    env_type,
    mode,
    use_single_query_prompt,
    perspectives,
    prompt_indices,
    base_output_dir,
    dry_run,
    seed,
    model_id,
    algo_prompt_indices=(0,),
    opponent_types=("other_gemini", "tabular"),
    api_key=None,
):
  """Runs a batch of experiments with given configuration combinations.

  Args:
    batch_name: Name of the batch (used for output subdirectory).
    env_type: Environment type.
    mode: Mode of LLM query ('explicit', 'freeform').
    use_single_query_prompt: bool, False: explicit planning prompts, True:
      freeform planning prompts.
    perspectives: List of perspectives to run.
    prompt_indices: List of prompt indices to run.
    base_output_dir: Base directory to save results.
    dry_run: Whether to run in dry run mode.
    seed: Random seed.
    model_id: Gemini model ID.
    algo_prompt_indices: List of algorithm prompt indices to run.
    opponent_types: List of opponent types to run against.
    api_key: Gemini API key.
  """
  configs = []
  for perspective in perspectives:
    for prompt_idx in prompt_indices:
      for algo_prompt_idx in algo_prompt_indices:
        for opponent_type in opponent_types:
          seeds_to_run = [seed] if seed is not None else list(range(10))
          for current_seed in seeds_to_run:
            print(
                f"Config: perspective={perspective}, prompt_idx={prompt_idx},"
                f" algo_prompt_idx={algo_prompt_idx},"
                f" opponent_type={opponent_type}, seed={current_seed}"
            )

            config = config_llm.Config()
            config.env_type = env_type
            config.mode = mode
            config.use_single_query_prompt = use_single_query_prompt
            config.perspective = perspective
            config.prompt_idx = prompt_idx
            config.algo_prompt_idx = algo_prompt_idx
            config.opponent_type = opponent_type
            config.dry_run = dry_run

            if api_key is not None:
              config.api_key = api_key

            if model_id is not None:
              config.model_id = model_id

            out_dir = (
                pathlib.Path(base_output_dir)
                / batch_name
                / opponent_type
                / perspective
                / f"prompt_{prompt_idx}"
                / f"algo_{algo_prompt_idx}"
            )
            if model_id is not None:
              config.model_id = model_id
              out_dir = out_dir / model_id

            config.agent_seed = current_seed
            config.env_seed = current_seed
            out_dir = out_dir / f"seed_{current_seed}"
            config.output_dir = str(out_dir.absolute())

            configs.append(config)

  def _run_single(config):
    print(f"    Output directory: {config.output_dir}")
    gemini.main(config)

  with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
    futures = [executor.submit(_run_single, config) for config in configs]
    for future in concurrent.futures.as_completed(futures):
      future.result()


def main():
  """Parses arguments and runs the selected experiments."""
  parser = argparse.ArgumentParser(description="Run MUPI paper experiments.")
  parser.add_argument(
      "--experiment",
      type=str,
      required=True,
      choices=[
          "direct_explicit",
          "direct_freeform",
          "indirect_explicit",
          "indirect_freeform",
          "all",
      ],
      help="Experiment batch to run.",
  )
  parser.add_argument(
      "--output_dir",
      type=str,
      default="./results/gemini",
      help="Base output directory.",
  )
  parser.add_argument(
      "--dry_run",
      action="store_true",
      help="Run in dry run mode.",
  )
  parser.add_argument(
      "--api_key",
      type=str,
      default=None,
      help="Gemini API key.",
  )
  parser.add_argument(
      "--seed",
      type=int,
      default=None,
      help="Random seed.",
  )
  parser.add_argument(
      "--model_id",
      type=str,
      default=None,
      help="Model ID.",
  )

  args = parser.parse_args()

  run_experiment(
      args.experiment,
      args.output_dir,
      args.dry_run,
      args.api_key,
      args.seed,
      args.model_id,
  )


if __name__ == "__main__":
  main()
