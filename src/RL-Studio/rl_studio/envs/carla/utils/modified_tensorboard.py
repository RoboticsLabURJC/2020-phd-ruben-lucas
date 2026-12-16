import time

import numpy as np
import tensorflow as tf
from pydantic.typing import NoneType
from tensorflow.keras import Input, Model, layers
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Conv2D,
    MaxPooling2D,
    Activation,
    Flatten,
    Rescaling,
)
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam
from tabulate import tabulate
from tensorflow.keras.losses import MeanSquaredError, BinaryCrossentropy

# Sharing GPU
gpus = tf.config.experimental.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
if gpus:
    tf.config.set_visible_devices(gpus[0], 'GPU')
import pickle
from tensorboard.plugins.hparams import api as hp

import pprint
import inspect

def build_markdown_table(data_dict):
    markdown_table = "```\n"

    # Create the table header
    markdown_table += "| Key | Value |\n"
    markdown_table += "| --- | --- |\n"

    # Iterate over the dictionary and add rows to the table
    for key, value in data_dict.items():
        markdown_table += f"| {key} | {value} |\n"

    markdown_table += "```\n"

    return markdown_table


# Own Tensorboard class
class ModifiedTensorBoard(TensorBoard):

    # Overriding init to set initial step and writer (we want one log file for all .fit() calls)
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.step = 1
        self.fps_step = 1
        self.writer = tf.summary.create_file_writer(self.log_dir)

    def save_location_stats(self, stats):
        with open(f"{self.log_dir}/loc_stats.pkl", "wb") as f:
            pickle.dump(stats, f)

    # Overriding this method to stop creating default log writer
    def set_model(self, model):
        pass

    def on_epoch_end(self, epoch, logs=None):
        self.update_stats(**logs)

    # Overrided
    # We train for one batch only, no need to save anything at epoch end
    def on_batch_end(self, batch, logs=None):
        pass

    # Overrided, so won't close writer
    def on_train_end(self, _):
        pass

    def _write_logs(self, logs, index):
        with self.writer.as_default():
            for name, value in logs.items():
                if value is None:
                    continue
                tf.summary.scalar(name, value, step=index)
                self.writer.flush()

    def _write_fps(self, fps):
        with self.writer.as_default():
            for value in fps:
                tf.summary.scalar("fps", value, step=self.fps_step)
                self.fps_step += 1
                self.writer.flush()

    def update_text(self, tag, text, index=None):
        step = self.step if index is None else index
        with self.writer.as_default():
            tf.summary.text(tag, text, step=step)
            self.writer.flush()

    # Custom method for saving own metrics
    # Creates writer, writes custom metrics and closes writer
    def update_stats(self, **stats):
        self._write_logs(stats, self.step)
        self.step += 1

    def update_stats_same_step(self, **stats):
        self._write_logs(stats, self.step)


    def update_fps(self, fps):
        self._write_fps(fps)

    def update_actions(self, actions, index):
        with self.writer.as_default():
            tf.summary.histogram("actions_v", actions[0], step=index)
            tf.summary.histogram("actions_w", actions[1], step=index)

            if len(actions) > 2 :
                tf.summary.histogram("actions_b", actions[2], step=index)
            self.writer.flush()

    def update_weights(self, weights_paramaters, index):
        with self.writer.as_default():
            for name, param in weights_paramaters:
                # Convert PyTorch tensor to NumPy array
                param_numpy = param.cpu().detach().numpy() if param.device.type == 'cuda' else param.detach().numpy()
                tf.summary.histogram(name, param_numpy, step=index)
                self.writer.flush()

    def update_hyperparams(self, params):
        # Convert the dictionary to a list of (key, value) pairs
        table_data = [[key, value] for key, value in params.items()]
        # Create a nicely formatted table
        table = tabulate(table_data, headers=['Key', 'Value'], tablefmt='pipe')

        with self.writer.as_default():
            tf.summary.experimental.set_step(0)
            tf.summary.text("HyperParams", table)
            self.writer.flush()


    def update_hpparams(self, hparams, metrics=None):
        """
        Log hyperparameters as TensorBoard HParams with explicit values, along with optional metrics.

        Args:
            hparams: dict of hyperparameters to log
            metrics: dict of evaluation metrics, e.g., {"reward": 250, "success_rate": 0.87}
        """
        if metrics is None:
            metrics = {}

        # Dynamically build hparam objects from provided dict
        hparam_objects = {}
        for k, v in hparams.items():
            if isinstance(v, (int, float)):
                v_float = float(v)
                hparam_objects[k] = hp.HParam(k, hp.RealInterval(v_float, v_float))
            elif isinstance(v, str):
                hparam_objects[k] = hp.HParam(k, hp.Discrete([v]))
            elif isinstance(v, bool):
                hparam_objects[k] = hp.HParam(k, hp.Discrete([v]))
            else:
                print(f"⚠️ Warning: skipping non-serializable hparam {k}={v} ({type(v)})")

        with self.writer.as_default():
            # Log hyperparameters with their values
            hp.hparams(
                {hparam_objects[k]: v for k, v in hparams.items() if k in hparam_objects},
                trial_id=self.log_dir
            )

            # Log metrics (if any)
            for metric_name, metric_value in metrics.items():
                tf.summary.scalar(metric_name, metric_value, step=0)

            self.writer.flush()

    def combine_attributes(self, obj1, obj2, obj3):
        combined_dict = {}

        # Extract attributes from obj1
        obj1_dict = obj1.__dict__
        for key, value in obj1_dict.items():
            combined_dict[key] = value

        # Extract attributes from obj2
        obj2_dict = obj2.__dict__
        for key, value in obj2_dict.items():
            combined_dict[key] = value

        # Extract attributes from obj3
        obj3_dict = obj3.__dict__
        for key, value in obj3_dict.items():
            combined_dict[key] = value

        return combined_dict

    def get_hparams(self, obj1, obj2, obj3):
        hparams = {}

        # --- Exploration hyperparameters (obj1: LoadAlgorithmParams) ---
        algo_params = ["critic_lr", "epsilon", "batch_size", "buffer_capacity", "gamma", "model_name", "std_dev", "tau"]
        for k in algo_params:
            if hasattr(obj1, k):
                hparams[k] = getattr(obj1, k)

        # --- Appended states (obj2.environment or obj3.settings) ---
        if hasattr(obj2, "environment") and "appended_states" in obj2.environment:
            hparams["appended_states"] = obj2.environment["appended_states"]
        elif hasattr(obj3, "settings") and "appended_states" in obj3.settings:
            hparams["appended_states"] = obj3.settings["appended_states"]

        # --- Punish-related params (obj2.environment or obj3.settings["reward_params"]) ---
        punish_keys = ["deviation_importance", "punish_deviation", "punish_ineffective_vel", "punish_zig_zag_value"]

        if hasattr(obj2, "environment"):
            for pk in punish_keys:
                if pk in obj2.environment:
                    hparams[pk] = obj2.environment[pk]

        if hasattr(obj3, "settings") and "reward_params" in obj3.settings:
            for pk in punish_keys:
                if pk in obj3.settings["reward_params"]:
                    hparams[pk] = obj3.settings["reward_params"][pk]
        hparams["initial_std_w"] = obj3.settings["initial_std_w"]
        hparams["initial_std_v"] = obj3.settings["initial_std_v"]
        hparams["decrease_min"] = obj3.settings["decrease_min"]
        hparams["decrease_substraction"] = obj3.settings["decrease_substraction"]
        hparams["steps_to_decrease"] = obj3.settings["steps_to_decrease"]

        return hparams


import json

def debug_object(obj, name="obj"):
    print(f"\n🔎 Inspecting {name} ({type(obj).__name__}):")

    if hasattr(obj, "__dict__"):
        # Pretty-print all attributes
        pprint.pprint(obj.__dict__)
    else:
        # If it doesn’t have __dict__, try inspecting members
        attrs = inspect.getmembers(obj, lambda a: not (inspect.isroutine(a)))
        pprint.pprint({k: v for k, v in attrs if not k.startswith("__")})


def flatten_value(value, parent_key="", sep=":"):
    """Recursively flatten dicts and lists into namespaced keys."""
    items = {}
    if isinstance(value, dict):
        for k, v in value.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            items.update(flatten_value(v, new_key, sep=sep))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
            items.update(flatten_value(v, new_key, sep=sep))
    else:
        # base case: primitive
        items[parent_key] = value
    return items


def is_serializable(value):
    """Check if value can be JSON-serialized."""
    try:
        json.dumps(value)
        return value is not None
    except (TypeError, OverflowError):
        return False
