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

from typing import NamedTuple

from flax import linen as nn
import jax.numpy as jnp


class GRUConfig(NamedTuple):
  d_gru_hidden: int
  d_hidden: int
  n_layers: int
  type: str = "gru"
  d_model: int = 0
  learn_initial_state: bool = False
  initial_state_init_stddev: float = 0.0


class SimpleRNNConfig(NamedTuple):
  d_rnn_hidden: int
  d_hidden: int
  n_layers: int
  type: str = "simple_rnn"
  d_model: int = 0
  learn_initial_state: bool = False
  initial_state_init_stddev: float = 1.0
  recurrent_kernel_init_scale: float = 1.0
  kernel_init_scale: float = 0.0
  bias_init_value: float = 0.0


class RNNBase(nn.Module):

  def get_hidden_size(self):
    raise NotImplementedError

  def get_layers(self):
    raise NotImplementedError

  @nn.compact
  def __call__(
      self,
      inputs,
      carry=None,
      unroll=False,
  ):
    proj = nn.Dense(self.config.d_hidden)
    x = proj(inputs)

    if not unroll:
      carry = self.initialize_carry(inputs)

    layers = self.get_layers()

    next_carry = []
    for layer, c in zip(layers, carry):
      next_c, x = layer(c, x)
      next_carry.append(next_c)

    if unroll:
      return x, next_carry
    return x

  @nn.compact
  def initialize_carry(self, input):
    d_hidden = self.get_hidden_size()
    if not self.config.learn_initial_state:
      return [
          jnp.zeros((input.shape[0], d_hidden))
          for _ in range(self.config.n_layers)
      ]

    initial_states = []
    for i in range(self.config.n_layers):
      initial_state = self.param(
          f"initial_state_{i}",
          nn.initializers.normal(stddev=self.config.initial_state_init_stddev),
          (d_hidden,),
      )
      tiled_state = jnp.tile(
          jnp.expand_dims(initial_state, 0), (input.shape[0], 1)
      )
      initial_states.append(tiled_state)
    return initial_states


class GRU(RNNBase):

  config: GRUConfig

  def get_hidden_size(self):
    return self.config.d_gru_hidden

  def get_layers(self):
    return [
        nn.scan(
            nn.GRUCell,
            variable_broadcast="params",
            split_rngs={"params": False},
            in_axes=1,
            out_axes=1,
        )(
            features=self.config.d_gru_hidden,
            gate_fn=nn.sigmoid,
            activation_fn=nn.tanh,
            kernel_init=nn.initializers.orthogonal(jnp.sqrt(1)),
            recurrent_kernel_init=nn.initializers.orthogonal(jnp.sqrt(1)),
            bias_init=nn.initializers.zeros,
            name=f"GRUCell_{i}",
        )
        for i in range(self.config.n_layers)
    ]


class SimpleRNN(RNNBase):

  config: SimpleRNNConfig

  def get_hidden_size(self):
    return self.config.d_rnn_hidden

  def get_layers(self):
    return [
        nn.scan(
            nn.SimpleCell,
            variable_broadcast="params",
            split_rngs={"params": False},
            in_axes=1,
            out_axes=1,
        )(
            features=self.config.d_rnn_hidden,
            activation_fn=nn.tanh,
            kernel_init=(
                nn.initializers.orthogonal(
                    jnp.sqrt(self.config.kernel_init_scale)
                )
                if self.config.kernel_init_scale > 0.0
                else nn.initializers.zeros
            ),
            recurrent_kernel_init=nn.initializers.orthogonal(
                jnp.sqrt(self.config.recurrent_kernel_init_scale)
            ),
            bias_init=nn.initializers.constant(self.config.bias_init_value),
            name=f"SimpleCell_{i}",
        )
        for i in range(self.config.n_layers)
    ]
