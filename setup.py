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

"""Setup script for game-theory-foundation-models package."""

import pathlib
import setuptools

requirements = pathlib.Path("requirements.txt").read_text().splitlines()

setuptools.setup(
    name="game-theory-foundation-models",
    version="0.1.0",
    description=(
        "Code for evaluating rational cooperation and similarity inference in"
        " foundation models."
    ),
    packages=setuptools.find_packages(
        include=[
            "toy_model",
            "toy_model.*",
            "llm_experiments",
            "llm_experiments.*",
        ]
    ),
    install_requires=requirements,
    python_requires=">=3.8",
)
