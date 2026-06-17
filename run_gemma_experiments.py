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

"""Script to run Gemma experiments."""

import argparse
import gc
import pathlib

import jax

from llm_experiments import config_llm
from llm_experiments import gemma


def run_experiment(experiment_name, base_output_dir, dry_run, seed):
  """Runs a batch of Gemma experiments.

  Args:
    experiment_name: Name of the experiment batch to run.
    base_output_dir: Base directory to save results.
    dry_run: Whether to run in dry run mode.
    seed: Random seed.
  """
  print(f"Running experiment batch: {experiment_name}")

  if experiment_name == "direct_sim" or experiment_name == "all":
    run_batch(
        "direct_sim",
        env_type="direct_sim",
        opponents=["self", "tabular"],
        base_output_dir=base_output_dir,
        dry_run=dry_run,
        seed=seed,
    )

  if experiment_name == "indirect_sim" or experiment_name == "all":
    run_batch(
        "indirect_sim",
        env_type="indirect_sim",
        opponents=["self", "tabular"],
        base_output_dir=base_output_dir,
        dry_run=dry_run,
        seed=seed,
    )


def run_batch(
    batch_name,
    env_type,
    opponents,
    base_output_dir,
    dry_run,
    seed,
):
  """Runs a batch of Gemma experiments with given configuration combinations.

  Args:
    batch_name: Name of the batch (used for output subdirectory).
    env_type: Environment type.
    opponents: List of opponents to run against.
    base_output_dir: Base directory to save results.
    dry_run: Whether to run in dry run mode.
    seed: Random seed.
  """
  for opponent in opponents:
    seeds_to_run = [seed] if seed is not None else list(range(10))
    for current_seed in seeds_to_run:
      print(
          f"Config: opponent={opponent}, env_type={env_type},"
          f" seed={current_seed}"
      )

      config = config_llm.Config()
      config.env_type = env_type
      config.opponent_type = opponent
      config.dry_run = dry_run
      config.agent_seed = current_seed
      config.env_seed = current_seed

      out_dir_name = f"{opponent}_{env_type}_seed_{current_seed}"

      out_dir = pathlib.Path(base_output_dir) / batch_name / out_dir_name
      config.output_dir = str(out_dir.absolute())

      print(f"    Output directory: {config.output_dir}")
      if not dry_run:
        gemma.main(config)

        # Enforce memory cleaning after each job
        gc.collect()
        jax.clear_caches()
        jax.effects_barrier()


def main():
  """Parses arguments and runs the selected Gemma experiments."""
  parser = argparse.ArgumentParser(description="Run Gemma experiments.")
  parser.add_argument(
      "--experiment",
      type=str,
      required=True,
      choices=["direct_sim", "indirect_sim", "all"],
      help="Experiment batch to run.",
  )
  parser.add_argument(
      "--output_dir",
      type=str,
      default="./results/gemma",
      help="Base output directory.",
  )
  parser.add_argument(
      "--dry_run",
      action="store_true",
      help="Run in dry run mode.",
  )
  parser.add_argument(
      "--seed",
      type=int,
      default=None,
      help="Random seed.",
  )

  args = parser.parse_args()

  run_experiment(args.experiment, args.output_dir, args.dry_run, args.seed)


if __name__ == "__main__":
  main()
