#!/usr/bin/env python
# coding: utf-8

# In[1]:


# utils/config_utils.py

import os
import torch 
from datasets.transforms import build_transform
from utils.datasets_utils import infer_model_input_channels_after_transform
import yaml
from utils.misc import (
    # deep_update,
    flatten_dict,
    ensure_dir,
    get_datasets_dir,
    get_project_path,
)


def load_config_with_inheritance(path, visited=None):
    """
    Recursively loads a YAML config with optional `_base_` inheritance.
    Values in the child override values in the base.
    """

    if visited is None:
        visited = set()

    abs_path = os.path.abspath(path)
    if abs_path in visited:
        raise ValueError(f"Circular config reference detected: {abs_path}")
    visited.add(abs_path)

    with open(path, 'r') as f:
        config = yaml.safe_load(f)

    base_file = config.pop("_base_", None)
    if base_file:
        base_path = os.path.join(os.path.dirname(path), base_file)
        base_config = load_config_with_inheritance(base_path, visited)
        deep_merge(base_config, config)
        return base_config

    return config


def prepare_config(config, args, overrides):
    deep_merge(config, overrides)

    # 1. Inject dataset & model first, because downstream steps might depend on input_channels
    _inject_dataset_and_model_config(config)

    # 2. Now safe to apply defaults (some may depend on injected info)
    _set_training_defaults(config)
    _set_scheduler_defaults(config)
    _set_loss_defaults(config)

    _normalize_quick_check_settings(config)
    _normalize_module_monitoring_config(config)

    validate_config(config)
    return config

def _set_training_defaults(config):
    training_cfg = config.setdefault("training", {})
    training_cfg.setdefault("batch_size", 128)
    training_cfg.setdefault("epochs", 10)
    training_cfg.setdefault("lr", 0.0005)
    config.setdefault("print_every_m_batches", 10)

    
def _set_scheduler_defaults(config):
    scheduler_cfg = config.setdefault("scheduler", {})
    scheduler_cfg.setdefault("step_size", 1)
    scheduler_cfg.setdefault("gamma", 0.5)


def _set_loss_defaults(config):
    selected_loss = config["loss"]["selected"]
    loss_settings = config["loss"]["options"].get(selected_loss, {})

    training_cfg = config.setdefault("training", {})
    training_cfg["vcreg_rep_section_size"] = loss_settings.get("vcreg_rep_section_size", "N/A")
    training_cfg["var_coeff"] = loss_settings.get("var_coeff", "N/A")
    training_cfg["cov_coeff"] = loss_settings.get("cov_coeff", "N/A")


def deep_merge(base, override):
    """
    Recursively merges `override` dict into `base` dict (in-place).
    """
    for k, v in override.items():
        # print(f"🔁 deep_merge key: {k}, value: {v}")
        if (
            k in base
            and isinstance(base[k], dict)
            and isinstance(v, dict)
        ):
            deep_merge(base[k], v)
        else:
            base[k] = v

def _inject_dataset_and_model_config(config):
    dataset_index = config.get("dataset_index", 0)

    model_name_abr = config.get("model_name_abr", None)
    if model_name_abr is None:
        raise ValueError("❌ 'model_name_abr' must be set in config when using dictionary-style 'models'.")

    models_dict = config.get("models", {})
    if model_name_abr not in models_dict:
        raise ValueError(f"❌ Model key '{model_name_abr}' not found in config['models']. Available: {list(models_dict.keys())}")

    selected_model = models_dict[model_name_abr]
    selected_dataset = config["datasets"][dataset_index]

    apply_transform = selected_model["args"].get("apply_data_transform", config.get("apply_data_transform", True))
    

    if apply_transform:
        transform = build_transform(selected_dataset)
        model_input_channels = infer_model_input_channels_after_transform(
            transform,
            input_channels=selected_dataset.get("input_channels", 3),
            image_size=selected_dataset.get("input_size", 224)
        )
        print(f"✅ Transform applied: dataset had input_channels={selected_dataset.get('input_channels')}, transformed to {model_input_channels} channels, which is used as model input_channels.")
    else:
        if "input_channels" not in selected_dataset:
            raise ValueError("❌ Config error: apply_data_transform=False but dataset.input_channels is not set.")
        model_input_channels = selected_dataset["input_channels"]
        print(f"✅ Transform NOT applied: dataset input_channels={model_input_channels} used directly as model input.")

    # Inject runtime metadata
    selected_model["args"]["input_channels"] = model_input_channels
    config["dataset"] = selected_dataset
    config["model_name_abr"] = model_name_abr  # used for logging, saving, etc.

    # Set dataset path
    dataset_dir = get_datasets_dir(config)
    config["dataset"]["path"] = os.path.join(dataset_dir, selected_dataset.get("dataset_subdir", ""))
    config["model"] = selected_model 

    # Inject target control flag
    config["model_gives_target"] = selected_model["args"].get("model_gives_target", False)
    config["dataset_has_labels"] = selected_dataset.get("has_labels", False)

def validate_config(config):
    errors = []
    suggestions = []

    if "loss" not in config or "selected" not in config["loss"]:
        errors.append("Missing 'loss.selected' in config.")
        suggestions.append("Specify a valid loss function in 'loss.selected', e.g., 'vicreg_loss'.")

    if "models" not in config or not config["models"]:
        errors.append("No models defined in config['models'].")
        suggestions.append("Add at least one model configuration under 'models'.")

    if "datasets" not in config or not config["datasets"]:
        errors.append("No datasets defined in config['datasets'].")
        suggestions.append("Add at least one dataset configuration under 'datasets'.")

    if "training" in config and config["training"].get("batch_size", 0) <= 0:
        errors.append("Batch size must be a positive integer.")
        suggestions.append("Set 'training.batch_size' to a positive number, e.g., 128.")

    if config.get("model_gives_target", False) is False:
        sample_dataset = config.get("dataset", {})
        if sample_dataset.get("has_labels", False) is False:
            suggestions.append("Model expects labels from dataset, but dataset might not provide any.")

    # Validate nested structures
    kernel_metrics = config.get("kernel_metrics", {})
    for scope in ["kernel_wise_metrics", "layer_wise_metrics"]:
        if scope in kernel_metrics and not isinstance(kernel_metrics[scope], dict):
            errors.append(f"'{scope}' must be a dictionary inside 'kernel_metrics'.")
            suggestions.append(f"Ensure '{scope}' is a mapping of metric names to 0 or 1 flags.")

    rep_metrics = config.get("rep_metrics", None)

    if rep_metrics and not isinstance(rep_metrics, dict):
        errors.append("'rep_metrics' should be a dictionary of metric names mapped to 1/0.")
        suggestions.append("Set 'rep_metrics' like: {'rep_sections_avg_entropy': 1, ...}.")    

    if errors:
        print("\n❌ Config validation failed with the following issues:")
        for e in errors:
            print(f" - {e}")

        if suggestions:
            print("\n💡 Suggestions:")
            for s in suggestions:
                print(f" - {s}")
        raise ValueError("Invalid config. Please fix the issues above.")
    else:
        print("✅ Config validation passed.")
        

def _normalize_quick_check_settings(config):
    qcs = config.setdefault("quick_check_settings", {})
    qcs.setdefault("do_quick_check", False)
    qcs.setdefault("quick_check_max_total_batches_per_epoch", 5)

def _normalize_module_monitoring_config(config):
    module_cfg = config.setdefault("module_metrics", {})

    allowed_metrics = {
        "weight_norm", "weight_mean", "weight_std",
        "weight_grad_norm", "weight_grad_mean", "weight_grad_std",
        "bias_mean", "bias_std", "bias_grad_norm", "sparsity", "track_module_change"
    }

    for module_name, metrics in module_cfg.items():
        module_cfg[module_name] = {
            k: int(bool(v)) for k, v in metrics.items() if k in allowed_metrics
        }
        
def setup_run_paths(config: dict) -> dict:
    """
    Adds absolute paths for logs, checkpoints, etc. to config["paths"]
    using the base project path.

    Returns the modified config (with added fields).
    """
    project_path = get_project_path(config)
    ensure_dir(project_path)

    paths = config.setdefault("paths", {})
    
    paths["project_path"] = project_path
    paths["log_dir"] = os.path.join(project_path, paths.get("logs_dir", "outputs/logs"))
    paths["checkpoint_dir"] = os.path.join(project_path, paths.get("checkpoint_dir", "outputs/checkpoints"))
    paths["weights_dir"] = os.path.join(project_path, paths.get("weights_dir", "outputs/checkpoints"))


    os.makedirs(paths["log_dir"], exist_ok=True)
    os.makedirs(paths["checkpoint_dir"], exist_ok=True)
    os.makedirs(paths["weights_dir"], exist_ok=True)
    return config


def save_config_copy(config, log_dir, log_prefix):
    config_path = os.path.join(log_dir, f"{log_prefix}_config.yaml")
    os.makedirs(log_dir, exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(config, f)
        
    config["paths"]["config_path"] = config_path
    config["paths"]["metrics_json"] = os.path.join(log_dir, f"{log_prefix}_metrics.json")
    config["paths"]["metrics_csv"] = os.path.join(log_dir, f"{log_prefix}_metrics.csv")  # ✅ ADD THIS LINE
    return config_path


# In[ ]:




