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

from collections import defaultdict
import dataclasses as dc

from flax import linen as nn
import jax.numpy as jnp
import optax
from toy_model.environments.base import CompositeSpec, Spec
from toy_model.networks import rnn_cell
from toy_model.networks import wrapper


def compute_obs_loss(pred, target, obs_spec, loss_names=None):
  """Compute the observation loss and accuracy."""

  if isinstance(obs_spec, CompositeSpec):
    start_idx = 0
    metrics = {}
    avg_metrics = defaultdict(list)
    loss = 0.0

    # If we have a composite observation, compute the loss and accuracy for
    # each part separately.
    for sub_spec in obs_spec.spaces:
      sub_preds = pred[..., start_idx : start_idx + sub_spec.size]
      sub_targets = target[..., start_idx : start_idx + sub_spec.size]

      sub_loss, sub_metrics = compute_obs_loss(
          sub_preds, sub_targets, sub_spec, loss_names
      )
      if loss_names is None or sub_spec.name in loss_names:
        loss += sub_loss

      for metric_name, metric_val in sub_metrics.items():
        avg_metrics[metric_name] += [metric_val]
        metrics[f"{metric_name}_{sub_spec.name}"] = metric_val

      start_idx += sub_spec.size

    for key, item in avg_metrics.items():
      metrics[key] = sum(item) / len(item)

  elif obs_spec.dtype == "categorical":
    loss_unreduced = optax.safe_softmax_cross_entropy(
        pred,
        target.astype(jnp.float32),
    )
    loss = jnp.mean(loss_unreduced)
    metrics = {
        "obs_acc": pred.argmax(-1) == target.argmax(-1),
        "obs_loss": loss_unreduced,
    }
  elif obs_spec.dtype == "continuous":
    loss_unreduced = optax.l2_loss(
        pred,
        target.astype(jnp.float32),
    ).mean(-1)
    loss = jnp.mean(loss_unreduced)
    metrics = {
        "obs_acc": jnp.all(jnp.abs(pred - target) < 1e-1, -1),
        "obs_loss": loss_unreduced,
    }
  else:
    raise ValueError(f"Unknown observation representation: {obs_spec}")
  return loss, metrics


def get_modified_obs_spec(
    obs_spec: Spec | CompositeSpec,
) -> Spec | CompositeSpec:
  if isinstance(obs_spec, CompositeSpec):
    new_spaces = []
    for spec in obs_spec.spaces:
      if spec.name in ["obs", "obs_game0", "obs_game1"]:
        new_spaces.append(Spec(spec.name, spec.size - 1, spec.dtype))
      else:
        new_spaces.append(spec)
    return CompositeSpec(tuple(new_spaces))
  else:
    return Spec(obs_spec.name, obs_spec.size - 1, obs_spec.dtype)


def get_model(config):
  assert config.d_action is not None, "d_action must be set by the environment"

  if config.architecture.type == "gru":
    net = rnn_cell.GRU(
        rnn_cell.GRUConfig(
            **dc.asdict(config.architecture),
        )
    )
  elif config.architecture.type == "rnn":
    net = rnn_cell.SimpleRNN(
        rnn_cell.SimpleRNNConfig(
            **dc.asdict(config.architecture),
        )
    )
  else:
    raise ValueError(f"Unknown network type: {config.architecture.model_type}")

  embedder_config = dict(
      embed_dim=config.architecture.d_model,
      seq_prefix_names=config.seq_prefix_names,
  )

  if config.output_kernel_init == "zeros":
    output_kernel_init = nn.initializers.zeros
  elif config.output_kernel_init == "normal":
    output_kernel_init = nn.initializers.normal(
        stddev=config.output_kernel_init_stddev
    )
  else:
    raise ValueError(f"Unknown kernel init: {config.output_kernel_init}")
  d_obs = config.d_obs
  if d_obs is None and config.obs_spec is not None:
    if isinstance(config.obs_spec, CompositeSpec):
      d_obs = sum(s.size for s in config.obs_spec.spaces)
    else:
      d_obs = config.obs_spec.size

  if d_obs is None:
    raise ValueError("d_obs must be set or inferable from obs_spec")

  modified_obs_spec = get_modified_obs_spec(config.obs_spec)
  if isinstance(modified_obs_spec, CompositeSpec):
    d_obs_head = sum(s.size for s in modified_obs_spec.spaces)
  else:
    d_obs_head = modified_obs_spec.size

  head_config = dict(
      n_hidden=config.n_readout_layer,
      d_hidden=config.architecture.d_model,
      d_action=config.d_action,
      d_obs=d_obs_head,
      kernel_init=output_kernel_init,
  )

  return wrapper.InputOutputWrapper(
      net,
      embedder_config=embedder_config,
      head_config=head_config,
  )


def get_optimizer(config_optim):
  """Obtain optimizer."""
  lr = config_optim.lr

  if config_optim.optimizer == "sgd":
    optimizer = optax.sgd(learning_rate=lr)
  elif config_optim.optimizer == "adamw":
    optimizer = optax.adamw(
        learning_rate=lr,
        weight_decay=config_optim.weight_decay,
        b1=config_optim.b1,
        b2=config_optim.b2,
        eps=config_optim.eps,
    )
  else:
    raise ValueError(f"Unknown optimizer: {config_optim.optimizer}")

  if config_optim.clip_grad:
    optimizer = optax.chain(
        optax.clip_by_global_norm(config_optim.clip_norm),
        optimizer,
        optax.zero_nans(),
    )
  return optimizer
