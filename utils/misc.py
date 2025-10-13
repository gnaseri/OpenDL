#!/usr/bin/env python
# coding: utf-8

# In[3]:


# utils.misc.py

import torch
import torch.nn as nn
import os
import argparse
import sys
from datetime import datetime
import numpy as np
import random
from torch import amp
from contextlib import nullcontext


# ------------------------------ ENVIRONMENT UTILS ------------------------------ #

def is_cuda_available():
    return torch.cuda.is_available()

def is_running_on_hpc():
    return 'SLURM_JOB_ID' in os.environ

def is_main_process(ddp: bool, local_rank: int) -> bool:
    """
    Returns True if this process is the main process (non-DDP or rank 0 in DDP).

    Args:
        ddp (bool): Whether DistributedDataParallel is used.
        local_rank (int): The local rank of the current process.

    Returns:
        bool: True if it's the main process.
    """
    return not ddp or local_rank == 0


# ------------------------------ PATH UTILS ------------------------------ #

def get_project_path(config):
    """Returns project directory path depending on HPC or local environment."""
    return config["paths"]["project_dir_hpc"] if is_running_on_hpc() else config["paths"]["project_dir_local"]

def get_datasets_dir(config):
    """Returns datasets directory path depending on environment."""
    return config["paths"]["datasets_dir_hpc"] if is_running_on_hpc() else config["paths"]["datasets_dir_local"]

def ensure_dir(path):
    """Creates the directory if it does not exist."""
    os.makedirs(path, exist_ok=True)

# ------------------------------ MODEL INIT ------------------------------ #

def initialize_weights(model, init_name="kaiming"):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if init_name == "kaiming":
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
            elif init_name == "xavier":
                nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
            print(f"Initialized {m.__class__.__name__} with {init_name}")
            
# ------------------------------ TIMING ------------------------------ #

def get_elapsed_time(start_time, end_time):
    elapsed = end_time - start_time
    days = int(elapsed // 86400)
    hours = int((elapsed % 86400) // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)
    return f"{days}d {hours}h {minutes}m {seconds}s"

# ------------------------------ DIAGNOSTIC TRACKERS ------------------------------ #

def get_diagnostic_trackers(config):
    model_index = config["model_index"]
    model_args = config["models"][model_index]["args"]
    diagnostic_keys = model_args.get("diagnostic_keys", [])
    return (
        diagnostic_keys,
        {k: 0.0 for k in diagnostic_keys},  # sums
        {k: 0 for k in diagnostic_keys},    # counts
    )

# ------------------------------ CLI PARSING UTILS ------------------------------ #

def parse_dynamic_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=os.environ.get("GPU_CONFIG", "config.yaml"))
    parser.add_argument("--ddp", action="store_true", default=os.environ.get("DDP", "false").lower() == "true")
    parser.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("GPU_EPOCHS", 100)))
    parser.add_argument("--batch_size", type=int, default=int(os.environ.get("GPU_BATCH", 64)))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("GPU_LR", 0.004)))
    parser.add_argument("--step_size", type=int, default=int(os.environ.get("GPU_STEP_SIZE", 30)))
    parser.add_argument("--gamma", type=float, default=float(os.environ.get("GPU_GAMMA", 0.1)))
    parser.add_argument("--override", nargs="+", default=[], help="Config overrides, e.g. training.num_workers=4")

    argv = argv if argv is not None else sys.argv[1:]
    args, _ = parser.parse_known_args(argv)
    overrides = parse_key_value_overrides(args.override)
    return vars(args), overrides

def parse_key_value_overrides(pairs):
    def set_nested(dic, keys, value):
        for k in keys[:-1]:
            dic = dic.setdefault(k, {})
        try:
            value = eval(value, {"__builtins__": {}}, {})
        except:
            value = value.strip('"').strip("'")
        dic[keys[-1]] = value

    overrides = {}
    for pair in pairs:
        if "=" not in pair:
            continue
        key_str, value = pair.split("=", 1)
        keys = key_str.split(".")
        set_nested(overrides, keys, value)
    return overrides

def flatten_dict(d, parent_key="", sep="."):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        items.extend(flatten_dict(v, new_key, sep=sep).items()) if isinstance(v, dict) else items.append((new_key, v))
    return dict(items)

def generate_run_name(model_name_abr, dataset_name, batch_size,
                      loss_type, loss_params, lr, use_warmup):
    """
    Dynamically generates a run name depending on the selected loss type and its relevant parameters.
    """
    base = f"{model_name_abr}_{loss_type}_lr{lr:.0e}_N{batch_size}_Wu{use_warmup}"

    if loss_type == "vicreg_loss":
        std_coeff = loss_params.get("var_coeff", "X")
        cov_coeff = loss_params.get("cov_coeff", "X")
        rep_section_size = loss_params.get("vcreg_rep_section_size", "X")
        base = f"{model_name_abr}_std{std_coeff}_cov{cov_coeff}_lr{lr:.0e}_N{batch_size}_Sec{rep_section_size}_Wu{use_warmup}"

    elif loss_type == "barlow_twins":
        lambda_bt = loss_params.get("lambda_bt", "X")
        base = f"{model_name_abr}_bt{lambda_bt}_lr{lr:.0e}_N{batch_size}_Wu{use_warmup}"

    run_name = base.replace("/", "-").replace(" ", "_")
    return run_name

def safe_round(value, digits=4):
    """Safely round a float value to a fixed number of digits, returning None if value is None."""
    if value is None:
        return None
    return round(value, digits)

def is_valid_metric(v):
    return v is not None and isinstance(v, (int, float))

def set_seed(seed: int = 42):
    # Python built-in RNG
    random.seed(seed)

    # NumPy RNG
    np.random.seed(seed)

    # PyTorch RNGs
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if using multi-GPU

    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_dotlist_to_nested_dict(dotlist: list[str]) -> dict:
    result = {}
    for item in dotlist:
        if "=" not in item:
            continue
        keys, value = item.split("=", 1)
        keys = keys.strip().split(".")
        value = parse_value(value.strip())
        d = result
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
    return result

def parse_value(val: str):
    # Try to convert to int, float, or bool
    if val.lower() == "true":
        return True
    elif val.lower() == "false":
        return False
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


# center_crop is used in getting the target from a model to calculate corresponding pathcwise mse
def center_crop(x: torch.Tensor, crop_height: int, crop_width: int) -> torch.Tensor:
    """
    Center-crop a 4D tensor [B, C, H, W] to the specified spatial size.

    Parameters:
    - x: Input tensor of shape [B, C, H, W]
    - crop_height: Height of the cropped output
    - crop_width: Width of the cropped output

    Returns:
    - Cropped tensor of shape [B, C, crop_height, crop_width]
    """
    _, _, h, w = x.size()
    top = (h - crop_height) // 2
    left = (w - crop_width) // 2
    return x[:, :, top:top + crop_height, left:left + crop_width]


def amp_ctx(use_amp: bool, device: torch.device):
    if not use_amp:
        return nullcontext()
    if device.type == 'cuda':
        return torch.amp.autocast('cuda', dtype=torch.float16)
    elif device.type == 'cpu':
        # autocast on CPU only supports bfloat16
        return torch.amp.autocast('cpu', dtype=torch.bfloat16)
    else:
        return nullcontext()  # e.g. 'mps'

