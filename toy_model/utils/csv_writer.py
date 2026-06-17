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

"""CSV Writer utility for logging metrics."""

import csv
from typing import Any, Mapping

from etils import epath


class CSVWriter:
  """Writer to log metrics to a CSV file."""

  def __init__(self, workdir: str):
    self.workdir = workdir
    self.csv_path = epath.Path(workdir) / "metrics.csv"
    self.csv_path.parent.mkdir(parents=True, exist_ok=True)
    self.file = self.csv_path.open("a")
    self.writer = None
    self.headers_written = False
    self.hparams = {}

  def write_scalars(self, step: int, scalars: Mapping[str, Any]):
    """Writes scalar metrics for a given step.

    Args:
      step: The current step number.
      scalars: A dictionary of metric names and their values.
    """
    print(f"--- Step {step} Metrics ---")
    row = {"step": step}
    if self.hparams:
      row.update(self.hparams)
    for k, v in scalars.items():
      try:
        val = float(v)
      except (ValueError, TypeError):
        val = v
      print(f"  {k}: {val}")
      row[k] = val
    print("-" * 25)

    if self.writer is None:
      self.writer = csv.DictWriter(self.file, fieldnames=list(row.keys()))
      if self.file.tell() == 0:
        self.writer.writeheader()
        self.headers_written = True

    # Handle dynamically added keys
    missing_keys = set(row.keys()) - set(self.writer.fieldnames)
    if missing_keys:
      self.writer.fieldnames.extend(list(missing_keys))
      # Rewrite entire file to include new headers
      self.file.close()
      with self.csv_path.open("r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

      # Write back with new headers
      with self.csv_path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=self.writer.fieldnames)
        writer.writeheader()
        for r in rows:
          writer.writerow(r)

      # Reopen in append mode
      self.file = self.csv_path.open("a")
      self.writer = csv.DictWriter(self.file, fieldnames=self.writer.fieldnames)

    self.writer.writerow({k: row.get(k, "") for k in self.writer.fieldnames})
    self.file.flush()

  def write_hparams(self, hparams: Mapping[str, Any]):
    """Writes hyperparameters that will be prepended to each row."""
    self.hparams = hparams

  def add_hparams(
      self, hparams: Mapping[str, Any], _metrics_to_track: Mapping[str, Any]
  ):
    """Adds hyperparameters (legacy method)."""
    self.hparams = hparams

  def flush(self):
    """Flushes the file writer."""
    self.file.flush()

  def close(self):
    """Closes the file writer."""
    self.file.close()


def create_default_writer(workdir: str) -> CSVWriter:
  """Creates a default CSVWriter."""
  return CSVWriter(workdir)
