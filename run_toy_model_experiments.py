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

"""Script to run toy model experiments."""

import argparse
import concurrent.futures
import multiprocessing
import os
import subprocess
import time

gpu_queue = None


def init_worker(q):
  global gpu_queue
  gpu_queue = q


def run_experiment_process(params):
  dry_run = params.pop("dry_run", False)
  gpu_id = gpu_queue.get()
  try:
    cmd = ["python", "-m", "toy_model.train_mupi_sim"]
    for k, v in params.items():
      if v is not None:
        cmd.append(f"--{k}={v}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"Running on GPU {gpu_id}: {' '.join(cmd)}")
    if not dry_run:
      subprocess.run(cmd, env=env, check=True)
  finally:
    gpu_queue.put(gpu_id)


def run_experiment_batch(
    experiment_name, base_output_dir, dry_run, seed, num_gpus
):
  print(f"Running experiment batch: {experiment_name}")

  timestamp = time.strftime("%Y%m%d_%H%M%S")
  base_dir = (
      f"{base_output_dir}"
      if base_output_dir
      else f"./experiments_parallel_{timestamp}"
  )

  parameters = []
  seeds = [seed] if seed is not None else list(range(10))

  if experiment_name == "direct_sim" or experiment_name == "all":
    print("=== Preparing Direct Environment Experiments ===")
    for current_seed in seeds:
      parameters.append({
          "cfg.seed": current_seed,
          "cfg.output_dir": f"{base_dir}/direct_{current_seed}",
          "dry_run": dry_run,
      })

  if experiment_name == "indirect_sim" or experiment_name == "all":
    print("\n=== Preparing Indirect Environment Experiments ===")
    for current_seed in seeds:
      parameters.append({
          "cfg.seed": current_seed,
          "cfg.initial_data_gathering.env_id": "MultiTaskIndirectIMG",
          "cfg.eval_config.env_id": "MultiTaskIndirectIMG",
          "cfg.output_dir": f"{base_dir}/indirect_{current_seed}",
          "dry_run": dry_run,
      })

  if not parameters:
    print("No experiments to run.")
    return

  ctx = multiprocessing.get_context("spawn")
  q = ctx.Queue()
  for i in range(num_gpus):
    q.put(i)

  print(
      f"Running {len(parameters)} experiments in parallel across {num_gpus}"
      " GPUs..."
  )
  with concurrent.futures.ProcessPoolExecutor(
      max_workers=num_gpus,
      mp_context=ctx,
      initializer=init_worker,
      initargs=(q,),
  ) as executor:
    for _ in executor.map(run_experiment_process, parameters):
      pass


def main():
  parser = argparse.ArgumentParser(
      description="Run toy model experiments."
  )
  parser.add_argument(
      "--experiment",
      type=str,
      required=True,
      choices=[
          "direct_sim",
          "indirect_sim",
          "all",
      ],
      help="Experiment batch to run.",
  )
  parser.add_argument(
      "--output_dir",
      type=str,
      default="./results/toy_model/",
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
  parser.add_argument(
      "--num_gpus",
      type=int,
      default=8,
      help="Number of GPUs to use.",
  )

  args = parser.parse_args()

  run_experiment_batch(
      args.experiment, args.output_dir, args.dry_run, args.seed, args.num_gpus
  )


if __name__ == "__main__":
  main()
