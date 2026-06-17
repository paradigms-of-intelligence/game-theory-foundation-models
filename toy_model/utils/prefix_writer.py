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

import time
from typing import Any
from typing import Any, Mapping, Optional

from toy_model.utils import csv_writer

Array = Any
Scalar = Any


class PrefixWriter:

  def __init__(self, writer):
    self._writer = writer
    self.prefix = ""
    self.initial_step = 0
    self.max_step = 0
    self.time = time.time()

  def _prefix_dict(self, d: Mapping[str, Any]) -> Mapping[str, Any]:
    return {f"{self.prefix}/{k}": v for k, v in d.items()}

  def write_scalars(self, step: int, scalars: Mapping[str, Scalar]):
    self._writer.write_scalars(step, self._prefix_dict(scalars))
    self.max_step = max(self.max_step, step)

  def write_hparams(self, hparams: Mapping[str, Any]):
    # Note: Using add_hparams since write_hparams might be implemented differently depending on writer
    if hasattr(self._writer, "add_hparams"):
      self._writer.add_hparams(hparams, {})
    else:
      self._writer.write_hparams(hparams)

  def next_phase(self, prefix: str):
    if self.prefix != "":
      self.write_scalars(0, {"time_elapsed": time.time() - self.time})
    self.prefix = prefix
    self.time = time.time()

  def flush(self):
    self._writer.flush()

  def close(self):
    self._writer.close()
