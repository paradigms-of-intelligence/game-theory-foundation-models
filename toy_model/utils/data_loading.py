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

import functools
import json
import os

import jax.numpy as jnp
import numpy as np
import tensorflow as tf

################################################################
##               Helpers for Dataloading                      ##
################################################################


def process_feature(feature_raw, shape, dtype):
  """Process a feature."""
  feature = tf.io.decode_raw(feature_raw, dtype)
  feature = tf.reshape(feature, shape)
  return feature


def parse_example_with_metadata(
    example_proto,
    metadata,
):
  """Parses tf records to a dictionary of features for data that was directly stored to tfrecords."""
  feature_description = {
      key: tf.io.FixedLenFeature([], tf.string) for key in metadata.keys()
  }
  parsed_features = tf.io.parse_single_example(
      example_proto, feature_description
  )
  features = {
      key: process_feature(val, metadata[key]['shape'], metadata[key]['dtype'])
      for key, val in parsed_features.items()
  }

  return features


def _load_dataset_from_files(
    file_list, parse_tf_record, seed_shuffle_file_list=None
):
  """Loads a dataset from a list of files."""
  dataset = tf.data.Dataset.from_tensor_slices(file_list)
  if seed_shuffle_file_list is not None:
    dataset = dataset.shuffle(
        buffer_size=len(file_list),
        seed=seed_shuffle_file_list,
        reshuffle_each_iteration=True,
    )
  else:
    dataset = dataset.shuffle(
        buffer_size=len(file_list),
        reshuffle_each_iteration=True,
    )
  dataset = dataset.interleave(
      lambda filename: tf.data.TFRecordDataset(
          filename, compression_type='GZIP', num_parallel_reads=tf.data.AUTOTUNE
      ).map(parse_tf_record, num_parallel_calls=tf.data.AUTOTUNE),
      cycle_length=tf.data.AUTOTUNE,
  )

  return dataset


def get_batch_from_dataset(
    file,
    batch_size=128,
):
  """Creates a tensorflow dataset from the list of paths to tfrecords."""
  metadata_path = os.path.dirname(file) + '/trajectories_metadata.json'
  assert tf.io.gfile.exists(
      metadata_path
  ), f'Metadata file not found for file: {file}'

  with tf.io.gfile.GFile(metadata_path, 'r') as f:
    metadata = json.load(f)

  parse_tf_record = functools.partial(
      parse_example_with_metadata,
      metadata=metadata,
  )
  dataset = _load_dataset_from_files(
      [file], parse_tf_record, seed_shuffle_file_list=None
  )
  dataset = dataset.batch(batch_size, drop_remainder=True)
  batch = next(iter(dataset))
  batch = convert_batch_to_jnp(batch)

  return batch


def get_concatenated_dataset(
    dataset_dirs,
    parse_tf_record,
    seed_shuffle_file_list,
):
  file_list = []
  for directory in dataset_dirs:
    dir_files = tf.io.gfile.glob(f'{directory}/*.tf_record')
    np.random.shuffle(dir_files)  # in-place
    file_list.extend(dir_files)

  dataset = _load_dataset_from_files(
      file_list,
      parse_tf_record,
      seed_shuffle_file_list,
  )

  return dataset


def create_tf_dataset(
    dataset_dirs,
    batch_size,
    shuffle_buffer_size,
    seed_shuffle_file_list,
    seed_shuffle_buffer,
    repeat_count,
):
  """Creates a tensorflow dataset from the list of paths to tfrecords."""
  metadata_path = dataset_dirs[0] + '/trajectories_metadata.json'
  with tf.io.gfile.GFile(metadata_path, 'r') as f:
    metadata = json.load(f)
  parse_tf_record = functools.partial(
      parse_example_with_metadata,
      metadata=metadata,
  )

  dataset = get_concatenated_dataset(
      dataset_dirs=dataset_dirs,
      parse_tf_record=parse_tf_record,
      seed_shuffle_file_list=seed_shuffle_file_list,
  )

  if seed_shuffle_buffer is not None:
    dataset = dataset.shuffle(
        buffer_size=shuffle_buffer_size, seed=seed_shuffle_buffer
    )
  dataset = dataset.repeat(repeat_count)
  dataset = dataset.batch(batch_size, drop_remainder=True)
  dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

  return dataset


def convert_batch_to_jnp(batch):
  """Convert batch to jnp."""
  for key in batch:
    batch[key] = jnp.array(batch[key], dtype=batch[key].numpy().dtype)
  return batch
