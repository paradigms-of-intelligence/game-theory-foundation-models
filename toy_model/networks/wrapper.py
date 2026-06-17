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

from functools import partial
from typing import Callable

from flax import linen as nn
import jax
import jax.numpy as jnp


class OutputHead(nn.Module):
  d_action: int
  d_obs: int
  n_hidden: int = 1
  d_hidden: int = 16
  kernel_init: Callable = nn.initializers.zeros

  def setup(self):
    self.action_layers = [
        nn.Dense(self.d_hidden, kernel_init=self.kernel_init)
        for _ in range(self.n_hidden - 1)
    ]

    self.action_head = nn.Dense(
        self.d_action, kernel_init=self.kernel_init, name="ActionHead"
    )
    self.obs_head = nn.Dense(
        self.d_obs, kernel_init=self.kernel_init, name="ObsHead"
    )

  def __call__(self, inputs: jnp.ndarray):
    a = inputs
    for layer_idx in range(self.n_hidden - 1):
      a = self.action_layers[layer_idx](a)
      a = nn.swish(a)

    action_logits = self.action_head(a[:, ::2])
    obs_logits = self.obs_head(a[:, 1::2])

    return obs_logits, action_logits

  def process_observation(self, x):
    return self.action_head(x)

  def process_action(self, x):
    return self.obs_head(x)


class Embedder(nn.Module):
  """Embedder module."""

  embed_dim: int

  def setup(self):
    self.obs_head = nn.Dense(
        features=(self.embed_dim),
        name="ObsEmbedder",
    )
    self.action_head = nn.Dense(
        features=(self.embed_dim),
        name="ActionEmbedder",
    )

  def __call__(self, x):
    encoded_obs = self.obs_head(x["obs"])
    encoded_actions = self.action_head(x["actions"])

    # [B, num_rounds, 2, embed_dim] -> [B, num_rounds * 2, embed_dim]
    trajectory = jnp.stack([encoded_obs, encoded_actions], axis=-2)
    trajectory = trajectory.reshape(
        trajectory.shape[0], -1, trajectory.shape[-1]
    )

    return trajectory

  def process_observation(self, x):
    return self.obs_head(x)

  def process_action(self, x):
    return self.action_head(x)


class InputOutputWrapper:

  def __init__(self, seq_model, embedder_config, head_config):
    self.seq_model = seq_model
    self.num_prefix_tokens = 0

    # Filter out seq_prefix_names if present
    embedder_kwargs = {
        k: v for k, v in embedder_config.items() if k != "seq_prefix_names"
    }
    self.embedder = Embedder(**embedder_kwargs)
    self.head_model = OutputHead(**head_config)

  def initialize_carry(self, params, x):
    x = jnp.zeros([
        x.shape[0],
        x.shape[1],
        self.embedder.embed_dim,
    ])
    return self.seq_model.apply(params["seq"], x, method="initialize_carry")

  def init(self, rng, x):
    rng_embed, rng_base, rng_head = jax.random.split(rng, 3)

    embed_params = self.embedder.init(rng_embed, x)
    x = self.embedder.apply(embed_params, x)

    # Seq model parameters
    seq_params = self.seq_model.init(rng_base, x)

    # Head parameters
    x = self.seq_model.apply(seq_params, x)[:, -1:]
    head_params = self.head_model.init(rng_head, x)

    params = {"emb": embed_params, "head": head_params, "seq": seq_params}
    return params

  @partial(jax.jit, static_argnames=("self", "unroll"))
  def apply(self, params, x, carry=None, unroll=False):
    x = self.embedder.apply(params["emb"], x)

    if unroll:
      x, carry = self.seq_model.apply(
          params["seq"], x, carry=carry, unroll=True
      )
    else:
      x = self.seq_model.apply(params["seq"], x, carry=carry, unroll=False)

    # Remove the tokens corresponding to the sequence prefix.
    x = x[:, self.num_prefix_tokens :]

    x = self.head_model.apply(params["head"], x)

    if unroll:
      return x, carry
    else:
      return x

  def process_observation(self, params, x, carry=None):
    # x is [B, obs_dim]
    x = self.embedder.apply(params["emb"], x, method="process_observation")
    x, carry = self.seq_model.apply(
        params["seq"], x[:, None], carry=carry, unroll=True
    )
    x = x.squeeze(1)
    x = self.head_model.apply(params["head"], x, method="process_observation")
    return x, carry

  def process_action(self, params, x, carry=None):
    # x is [B, action_dim]
    x = self.embedder.apply(params["emb"], x, method="process_action")
    x, carry = self.seq_model.apply(
        params["seq"], x[:, None], carry=carry, unroll=True
    )
    x = x.squeeze(1)
    x = self.head_model.apply(params["head"], x, method="process_action")
    return x, carry
