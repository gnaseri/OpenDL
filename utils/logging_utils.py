#!/usr/bin/env python
# coding: utf-8

# In[4]:


# utils/logging_utils.py

import os
import pandas as pd
import torch
import torch.nn as nn
from utils.kernels_utils import compute_kernel_metrics, kernels_to_grid
from utils.representations_utils import compute_rep_metrics
from utils.misc import is_running_on_hpc, is_main_process, safe_round
from utils.model_utils import compute_module_metrics, get_model_params, get_tracked_module_names, get_monitorable_module_types  
from typing import Optional, Dict, Any
import torch.distributed as dist
import math
from torchvision.utils import make_grid
from typing import Dict, Optional
import matplotlib.pyplot as plt
import torchvision.transforms.functional as F

from contextlib import nullcontext
from torch.cuda.amp import autocast as cuda_autocast
from utils.representations_utils import collect_activation_metrics

try:
    import wandb
except ImportError:
    wandb = None


os.environ["WANDB_SILENT"] = "true"


def _norm_params_from_config(config):
    norm_name = (config or {}).get("dataset", {}).get("normalization", "imagenet_gray")
    if "imagenet_gray" in norm_name:
        return 0.456, 0.221
    if "imagenet_rgb" in norm_name:
        return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    if "cifar10_gray" in norm_name:
        return 0.4822, 0.2009
    if "cifar10_rgb" in norm_name:
        return [0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]
    return 0.5, 0.5  # fallback

def _undo_norm(x, mean, std):
    # x: tensor [C,H,W], mean/std can be list (RGB) or float (gray)
    if isinstance(mean, list):
        out = x.clone()
        for c in range(len(mean)):
            out[c] = out[c] * std[c] + mean[c]
        return out
    else:
        return x * std + mean

def log_activation_metrics(
    model: torch.nn.Module,
    config: Dict[str, Any],
    epoch: int,
    first_batch: torch.Tensor,
    first_batch_labels: Optional[torch.Tensor] = None,
    log_wandb: bool = False,
    ddp: bool = False,
    prefix: str = "activation_metrics",
) -> None:

    # print(f"\n\n **** first_batch.shape, {first_batch.shape},\n first_batch_labels.shape: {first_batch_labels.shape}")
    """
    Collect and log activation metrics on a provided batch of inputs.

    Args:
        model: Model or DDP-wrapped model.
        config: Full run config dict.
        epoch: Current epoch.
        first_batch: Batch of inputs [B,C,H,W] to feed into the model.
        first_batch_labels: Optional labels for the batch (unused here, kept for API).
        log_wandb: Whether to log to W&B.
        ddp: Whether distributed training is enabled.
        prefix: Metrics prefix key.
    """
    # ---- rank0 guard ---------------------------------------------------------
    is_rank0 = True
    if ddp and dist.is_available() and dist.is_initialized():
        try:
            is_rank0 = (dist.get_rank() == 0)
        except Exception:
            is_rank0 = True
    if not is_rank0:
        return

    # ---- config gates --------------------------------------------------------
    act_cfg = config.get("activation_metrics", {})
    if not act_cfg.get("enabled", 0):
        return

    log_every = int(act_cfg.get("log_every_n_epochs", 5))
    if log_every <= 0:
        log_every = 1
    if (epoch % log_every) != 0:
        return

    # ---- validate batch ------------------------------------------------------
    if first_batch is None or not torch.is_tensor(first_batch):
        print(f"[activation] ⚠️ Invalid first_batch at epoch {epoch}, skipping.")
        return

    # ---- align to model device/dtype ----------------------------------------
    model_ref = model.module if (ddp and hasattr(model, "module")) else model
    p = next((p for p in model_ref.parameters() if p is not None), None)
    if p is not None:
        first_batch = first_batch.to(device=p.device, dtype=p.dtype)

    # ---- collect & log -------------------------------------------------------
    try:
        act_metrics = collect_activation_metrics(model_ref, first_batch, config)
    except Exception as e:
        print(f"[activation] ⚠️ Failed to collect activation metrics at epoch {epoch}: {e}")
        return

    if not act_metrics:
        return

    try:
        log_and_record_dict(
            log_dict=act_metrics,
            prefix=prefix,
            config=config,
            epoch=epoch,
            log_wandb=log_wandb,
        )
        print(f"[Epoch {epoch}] Logged {prefix}.")
    except Exception as e:
        print(f"[activation] ⚠️ Failed to log activation metrics at epoch {epoch}: {e}")

# not sure if this function is ever been used
def print_metrics_readable(metrics: dict[str, float], prefix: str = ""):
    """
    Print all metrics in a readable format, skipping None values.

    Args:
        metrics (dict): Dictionary of metric name-value pairs.
        prefix (str): Optional label (e.g., 'Train', 'Val') to prefix the output.
    """
    msg = []
    for key, val in metrics.items():
        if val is not None:
            try:
                msg.append(f"{key}: {val:.4f}")
            except Exception:
                msg.append(f"{key}: {val}")
    if msg:
        print(f"{prefix} Inspection - " + " | ".join(msg))


def log_to_wandb_if_activated(metrics: dict, step: int, prefix: str = ""):
    """
    Log metrics to Weights & Biases if W&B is available and initialized.

    Args:
        metrics (dict): Dictionary of metric name-value pairs.
        step (int): Training step or epoch.
        prefix (str): Optional prefix to apply to each metric name.
        epoch (int, optional): Current epoch to log explicitly.
    """

    if wandb and wandb.run:

        formatted = {f"{prefix}/{k}" if prefix else k: v for k, v in metrics.items()}
        wandb.log(formatted, step=step)

def save_metrics_csv(log_dict, csv_path):
    """
    Appends a dictionary of metrics to a CSV file.

    Args
    ----
    log_dict : dict
        Metric-name → value.
    csv_path : str
        Destination CSV path.  Intermediate directories will be
        created automatically.
    """
    # NEW: make sure the directory tree exists
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    file_exists = os.path.exists(csv_path)
    pd.DataFrame([log_dict]).to_csv(
        csv_path,
        mode="a",
        header=not file_exists,
        index=False,
    )
    
def log_and_record_dict(
    log_dict: dict,
    prefix: str,
    config: dict,
    epoch: int,
    # save_csv: bool = True,
    log_wandb: bool = False,
):
    """
    Log metrics to console, save them to a CSV file, and optionally log to Weights & Biases.

    Args:
        log_dict (dict): Dictionary of metrics to log.
        prefix (str): A prefix used for both display and file naming (e.g., "epoch", "kernel_batch").
        config (dict): The configuration dictionary containing logging paths.
        epoch (int, optional): Epoch number, if applicable, used to prefix CSV headers.
        save_csv (bool): Whether to write metrics to a CSV file.
        log_wandb (bool): Whether to log metrics to Weights & Biases.
    """
    log_cfg   = config.get("logging", {})
    log_console = bool(log_cfg["log_console"])
    save_csv   = bool(log_cfg["save_csv"])
    # log_wandb   = bool(log_cfg["log_wandb"])

    save_csv  = log_cfg.get("save_csv",  True)  if save_csv  is None else save_csv
    log_console = log_cfg.get("console", True)  if log_console is None else log_console

    log_dir = config["paths"]["log_dir"]
    log_prefix = config["log_prefix"]

    # Determine CSV path
    if save_csv:
        os.makedirs(log_dir, exist_ok=True)

        if prefix in ["01_losses", "kernel"]:
            csv_path = config["paths"]["metrics_csv"]

        elif prefix.startswith("module_metrics/"):
            module = prefix.split("/")[-1]
            csv_path = os.path.join(
                log_dir, f"{log_prefix}_metrics_{module}.csv"
            )
            
        elif prefix.startswith("module_grad_metrics/"):
            module = prefix.split("/")[-1]
            csv_path = os.path.join(
                log_dir, f"{log_prefix}_grad_metrics_{module}.csv"
            )

        else:  # everything else
            csv_path = os.path.join(log_dir, f"{log_prefix}_{prefix}.csv")

        save_metrics_csv(log_dict, csv_path)

    # === Console Logging ===
    if log_console:
        print(f"\n--- {prefix.upper()} @ Epoch {epoch} ---")
        for k, v in log_dict.items():
            print(f"{prefix}/{k}: {v}")

    # === WandB Logging ===
    if log_wandb:
        log_to_wandb_if_activated(log_dict, epoch, prefix=prefix)
        print(f"📤 Logged to W&B at step={epoch} with prefix='{prefix}'")


def initialize_wandb(config, run_name, model_name):
    log_wandb = bool(config.get("logging", {}).get("log_wandb", False))
    if not log_wandb:
        return  # Do nothing if wandb is disabled

    log_cfg      = config.get("logging", {})        
    project_name = log_cfg.get("wandb_project",     # <─ CHANGED
                               os.environ.get("WANDB_PROJECT", "SEPAMA"))
    entity_name  = log_cfg.get("wandb_entity",      # <─ CHANGED
                               os.environ.get("WANDB_ENTITY"))
    group_name   = log_cfg.get("wandb_group", model_name) 

    try:
        if not is_running_on_hpc():
            wandb_dir = os.environ.get("WANDB_DIR", "./wandb_local")
            print("🟢 Running locally — using local WandB settings")
        else:
            wandb_dir = os.environ.get("WANDB_DIR", "./wandb_hpc")
            print("🟡 Running on HPC — using HPC WandB settings")

        print(f"📁 wandb logs will be saved in: {wandb_dir}")

        wandb.init(
            project=project_name,
            entity=entity_name,
            save_code=True,
            dir=wandb_dir,
            config=config,
            name=run_name,
            group=group_name,
            settings=wandb.Settings(console="off", _disable_stats=False),
            
        )

    except Exception as e:
        print(f"⚠️ Failed to initialize WandB: {e}")

def finalize_wandb_if_activated(log_wandb: bool = False):
    if log_wandb and wandb and wandb.run:
        wandb.finish()

@torch.no_grad()
def log_detailed_weights(
    *,
    model,
    init_params: dict,          # snapshot from snapshot_epoch_weights()
    epoch: int,
    cfg: dict,
    raw_params=None, 
    ddp: bool = False,
):
    import math
    import torch
    import torch.distributed as dist
    import wandb
    from torchvision.utils import make_grid

    detail_cfg = cfg.get("log_detailed_weights", {})
    idx_list = detail_cfg.get("in_channels_to_plot", [0, -1])
    labels_and_idx = {f"ch{idx}": idx for idx in idx_list}

    if (
        not isinstance(detail_cfg, dict)
        or not detail_cfg.get("enabled", False)
        or epoch not in detail_cfg.get("detailed_weight_epochs", [])
        or (ddp and dist.is_available() and dist.is_initialized() and dist.get_rank() != 0)
    ):
        return

    do_change = bool(detail_cfg.get("log_weight_change_from_init", False))
    do_hist   = bool(detail_cfg.get("log_weight_distribution",     False))
    do_grid   = bool(detail_cfg.get("log_kernel_grid",             False))

    name_filters = detail_cfg.get("tracked_layers", get_tracked_module_names(cfg))

    # choose weight source
    if raw_params is not None:
        weight_source = {n: t for n, t in raw_params.items() if any(f in n for f in name_filters)}
    else:
        weight_source = get_model_params(
            model.module if ddp else model,
            name_filters=name_filters,
            config=cfg,
            clone=False,
        )
    if not weight_source:
        print("ℹ️ log_detailed_weights: no layers matched filters")
        return

    # Build a lookup to fetch the actual nn.Module by name
    modules_by_name = dict((n, m) for n, m in (model.module if ddp else model).named_modules())
    wb_payload = {}

    # 1) drift + 2) histograms
    for layer_name, tensors in weight_source.items():
        w_now = tensors["weight"]
        if w_now is None:
            continue

        if do_change and layer_name in init_params:
            w_init = init_params[layer_name]["weight"].to(w_now.device, dtype=w_now.dtype)
            delta = w_now - w_init
            _EPS = 1e-12
            l2  = delta.norm()
            n   = delta.numel()
            rms = l2 / (n ** 0.5) if n else l2.new_tensor(0.)
            z   = rms / (w_init.std() + _EPS)
            wb_payload[f"{layer_name}/weight_l2_from_init"]  = float(l2)
            wb_payload[f"{layer_name}/weight_rms_from_init"] = float(rms)
            wb_payload[f"{layer_name}/weight_drift_z"]       = float(z)

        if do_hist:
            try:
                wb_payload[f"{layer_name}/weight_hist"] = wandb.Histogram(
                    w_now.flatten().detach().cpu().numpy(), num_bins=64
                )
            except Exception as e:
                print(f"[hist] Skip {layer_name}: {e}")

    # 3) kernel grids (Conv2d + ConvTranspose2d only)
    if do_grid:
        for layer_name, tensors in weight_source.items():
            w = tensors["weight"]
            if w is None or w.ndim != 4:
                continue

            mod = modules_by_name.get(layer_name, None)
            if isinstance(mod, torch.nn.ConvTranspose2d):
                # Make layout consistent with Conv2d for visualization
                w = w.permute(1, 0, 2, 3).contiguous()

            # Now treat as [out_ch, in_ch, kH, kW]
            O, Cin, kH, kW = w.shape
            if O == 0 or kH == 0 or kW == 0:
                continue

            for label, idx in labels_and_idx.items():
                ch_idx = idx if idx >= 0 else Cin + idx
                if ch_idx < 0 or ch_idx >= Cin:
                    continue

                w_ch = w[:, ch_idx:ch_idx+1, :, :]  # [O,1,kH,kW]
                if w_ch.numel() == 0:
                    print(f"⚠️ Skipping {layer_name} channel {label} — empty slice.")
                    continue

                # limit number of kernels shown
                max_k = detail_cfg.get("max_plotted_kernels", None)
                if isinstance(max_k, int) and max_k > 0 and w_ch.size(0) > max_k:
                    w_ch = w_ch[:max_k]

                # normalize per-grid to [0,1]
                max_abs = w_ch.abs().amax()
                if float(max_abs) < 1e-8:
                    w_ch = w_ch * 0 + 0.5
                else:
                    w_ch = 0.5 * (w_ch / max_abs + 1.0)

                # make grid (CHW float in [0,1])
                k = w_ch.size(0)
                nrow = min(8, int(math.ceil(k ** 0.5)))
                grid = make_grid(w_ch.float(), nrow=nrow, padding=1)  # [1,H,W] or [C,H,W]

                # grayscale → RGB for W&B (PIL prefers H×W×C or H×W)
                if grid.dim() == 3 and grid.size(0) == 1:
                    grid = grid.repeat(3, 1, 1)  # [3,H,W]

                # convert to uint8 HWC
                grid_u8 = (grid.clamp(0, 1) * 255).to(torch.uint8)
                grid_np = grid_u8.permute(1, 2, 0).cpu().numpy()  # H×W×C

                key = f"{layer_name.replace('.', '_')}/kernels_grid_{label}"
                try:
                    wb_payload[key] = wandb.Image(grid_np)
                except Exception as e:
                    print(f"[kernels_grid] Skip {layer_name}: {e}")

    # push to W&B
    if wb_payload and wandb.run:
        wandb.log(wb_payload, step=epoch)
        print(f"📤 W&B detailed-weight logs uploaded for epoch {epoch}")

@torch.no_grad()
def log_detailed_weights_old(
    *,
    model,
    init_params: dict,          # snapshot from snapshot_epoch_weights()
    epoch: int,
    cfg: dict,
    raw_params=None, 
    ddp: bool = False,
):
    """
    Logs (1) L2 drift from init, (2) weight histogram, (3) kernel grid —
    but only if cfg['log_detailed_weights'] is enabled *and* this epoch
    is in cfg['log_detailed_weights']['detailed_weight_epochs'].
    """
    detail_cfg = cfg.get("log_detailed_weights", {})
    idx_list = detail_cfg.get("in_channels_to_plot", [0, -1])
    labels_and_idx = {f"ch{idx}": idx for idx in idx_list}

    if (
        not isinstance(detail_cfg, dict)
        or not detail_cfg.get("enabled", False)
        or epoch not in detail_cfg.get("detailed_weight_epochs", [])
        or (ddp and dist.is_available() and dist.is_initialized() and dist.get_rank() != 0)
    ):
        return

    # ---------- which sub-features are on? ----------------------------------
    do_change = bool(detail_cfg.get("log_weight_change_from_init", False))
    do_hist   = bool(detail_cfg.get("log_weight_distribution",     False))
    do_grid   = bool(detail_cfg.get("log_kernel_grid",             False))


    # ---------- decide which layers to monitor ------------------------------
    name_filters = detail_cfg.get(
        "tracked_layers",
        get_tracked_module_names(cfg),
    )
    
    # ---- choose which params drive the visualisation ----
    if raw_params is not None:
        # raw_params is expected to have the same
        # {layer_name: {"weight": T, "bias": T|None}} layout
        weight_source = {
            n: t for n, t in raw_params.items()
            if any(f in n for f in name_filters)
        }
    else:                                    # fall back to CURRENT (masked) model
        weight_source = get_model_params(
            model.module if ddp else model,
            name_filters=name_filters,
            config=cfg,
            clone=False,
        )
    
    # short-circuit if nothing matched
    if not weight_source:
        print("ℹ️ log_detailed_weights: no layers matched filters")
        return

    wb_payload = {}

    # ---------- 1 & 2  drift + histogram -------------------------------
    for layer_name, tensors in weight_source.items():
        w_now = tensors["weight"]          # current (maybe un-masked) weights
    
        # 1) relative drift — only if that layer exists in the baseline
        if do_change and layer_name in init_params:

            w_init = init_params[layer_name]["weight"].to(w_now.device, dtype=w_now.dtype)

            # compute raw L2, RMS-normalized, and scale-normalized (z) drift
            delta = w_now - w_init
            
            _EPS = 1e-12
            l2  = delta.norm()
            n   = delta.numel()
            rms = l2 / (n ** 0.5) if n else l2.new_tensor(0.)
            z   = rms / (w_init.std() + _EPS)
            
            wb_payload[f"{layer_name}/weight_l2_from_init"]  = float(l2)
            wb_payload[f"{layer_name}/weight_rms_from_init"] = float(rms)
            wb_payload[f"{layer_name}/weight_drift_z"]       = float(z)
    
        # 2) full histogram (always safe)
        if do_hist:
            wb_payload[f"{layer_name}/weight_hist"] = wandb.Histogram(
                w_now.flatten().cpu().numpy(), num_bins=64
            )

    # ---------- 3: kernel grids for tracked conv layers --------------------
    if do_grid:
        for layer_name, tensors in weight_source.items():
            w = tensors["weight"]          # Shape: [out_channels, in_channels, H, W]

            # 🔄  Fix the (in,out) ordering of ConvTranspose2d
            mod = dict(model.named_modules()).get(layer_name, None)
            if isinstance(mod, torch.nn.ConvTranspose2d):
                w = w.permute(1, 0, 2, 3).contiguous()  # [out_ch, in_ch, H, W]
    

            if w.ndim != 4:                # Skip non-convolutional layers like Linear
                continue

            # ---- 1. loop over those channels to visualize ------------------------------------------
            for label, idx in labels_and_idx.items():
                # convert negative index so it also works for small in_ch
                channel_index = idx if idx >= 0 else w.shape[1] + idx
                if channel_index >= w.shape[1]:
                    continue          # skip if layer has fewer input channels

                # Select kernels corresponding to the specified input channel
                w_ch = w[:, channel_index : channel_index + 1, ...]  # [O,1,H,W]
                if w_ch.numel() == 0: # This guards against Layers with 1 input channels
                    print(f"⚠️ Skipping {layer_name} channel {label} — tensor is empty.")
                    continue


                # ── LIMIT HOW MANY KERNELS WE VISUALISE ─────────────────────────────
                max_k = detail_cfg.get("max_plotted_kernels")        # could be None
                if isinstance(max_k, int) and max_k > 0 and w_ch.size(0) > max_k:
                    w_ch = w_ch[:max_k]                              # keep first `max_k`
                
                # ---- Step 2: Normalize to [0, 1] ------------------------------------------------
                max_abs = w_ch.abs().amax()
                if max_abs < 1e-8:                                   # degenerate: all‑zero slice
                    w_ch = w_ch * 0 + 0.5                            # flat mid‑gray
                else:
                    w_ch = 0.5 * (w_ch / max_abs + 1.0)              # [-1,1] → [0,1]
                
                # ---- Step 3: Convert to visual grid -------------------------------------------
                k = w_ch.size(0)                                     # number of kernels kept
                nrow = min(8, math.ceil(k ** 0.5))                   # ≈ square grid, hard‑cap 8
                grid = make_grid(w_ch.float(), nrow=nrow, padding=1)
                
                # ---- Step 4: Grayscale → RGB if needed ----------------------------------------
                if grid.shape[0] == 1:                               # [1, H, W] → [3, H, W]
                    grid = grid.repeat(3, 1, 1)
                
                # ---- Step 5: Log to WandB ------------------------------------------------------
                key = f"{layer_name.replace('.', '_')}/kernels_grid_{label}"
                try:
                    grid_np = kernels_to_grid(layer_module)
                    wb_payload[key] = wandb.Image(grid_np)
                except Exception as e:
                    print(f"[kernels_grid] Skip {layer_name}: {e}")

                # wb_payload[key] = wandb.Image(grid.cpu())

    
    # ---------- push to WandB -----------------------------------------------
    if wb_payload and wandb.run:
        wandb.log(wb_payload, step=epoch)
        print(f"📤 W&B detailed-weight logs uploaded for epoch {epoch}")



@torch.no_grad()
def log_rep_metrics(
    rep_sections,
    model_args,
    config,
    epoch,
    prefix="rep_metrics",
    log_wandb=False,
):

    """
    Logs representation inspection metrics (e.g., std, entropy) from rep_sections.

    Args:
        rep_sections (List[Tensor]): Sections of representation to analyze.
        model_args (dict): Model arguments with keys like 'inspection_keys'.
        config (dict): Full training config.
        # global_step (int): Current global step.
        epoch (int): Current epoch.
        log_wandb (bool): Whether to log to Weights & Biases.
    """


    rep_metrics_cfg = config.get("rep_metrics", model_args.get("rep_metrics", {}))
    rep_keys = [k for k, v in rep_metrics_cfg.items() if v]

    if not rep_keys:
        print("ℹ️ Skipping representation metrics (no keys specified)")
        return

    # ---- turn AMP off just for metric math ----
    amp_off = cuda_autocast(enabled=False) if torch.is_autocast_enabled() else nullcontext()
    with amp_off:
        # (optional but safe) ensure float32 for CPU ops like eigvalsh
        rep_sections = [sec.float() for sec in rep_sections]

        rep_metrics_dict = compute_rep_metrics(
            rep_sections,
            inspection_keys=rep_keys,
        )

    known_rep_keys = set(rep_metrics_dict.keys())
    unknown_keys = [k for k in rep_keys if k not in known_rep_keys]
    if unknown_keys:
        print(f"⚠️ Warning: Unknown representation metric keys: {unknown_keys}")
        print("ℹ️ Tip: Check spelling or whether these metrics are implemented in compute_rep_metrics().")

    print(f"📊 Logging rep metrics: {', '.join(rep_keys)}")
    log_and_record_dict(
        log_dict=rep_metrics_dict,
        config=config,
        prefix=prefix,
        epoch=epoch,
        log_wandb=log_wandb,
    )

def has_monitorable_modules(model, config):
    module_types = tuple(get_monitorable_module_types(config))
    return any(isinstance(m, module_types) for m in model.modules())

    
# def has_convolutional_kernels(model):
#     return any(isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) for m in model.modules())


def log_kernel_metrics(
    model,
    config,
    epoch: int,
    ddp: bool = False,
    log_wandb: bool = False,
    return_df: bool = False,
):
    """
    Compute and log kernel / layer metrics for convolutional layers,
    splitting them into two W&B panels:
      - kernel_metrics   (per-output-channel stats)
      - layer_metrics    (per-layer aggregate / spectral stats)
    """
    model_to_inspect = model.module if ddp else model

    if not has_monitorable_modules(model_to_inspect, config):
        print("ℹ️ Skipping kernel metrics (no monitorable modules found)")
        return (None, None) if return_df else None

    if hasattr(model_to_inspect, "apply_weight_mask"):
        model_to_inspect.apply_weight_mask()

    kernel_metrics_dict, kernel_stats_df = compute_kernel_metrics(
        model_to_inspect, ddp=ddp, cfg=config
    )


    print([c for c in kernel_stats_df.columns if c.startswith("fft_")])
    if not kernel_metrics_dict:
        print("ℹ️ No kernel metrics produced.")
        return (kernel_metrics_dict, kernel_stats_df) if return_df else None

    # ------------------ Separate kernel-wise vs layer-wise ------------------
    # Heuristic:
    #  - Kernel-wise keys: have three path components: layer / kernel_id / metric
    #  - Layer-wise  keys: have exactly two components: layer / metric
    kernel_wise = {}
    layer_wise  = {}

    for full_key, val in kernel_metrics_dict.items():
        parts = full_key.split("/")
        if len(parts) == 3:
            kernel_wise[full_key] = val
        elif len(parts) == 2:
            layer_wise[full_key] = val
        else:
            # Fallback: treat as layer-wise
            layer_wise[full_key] = val

    # ------------------ Optional: exact-match filtering ---------------------
    km_cfg = config.get("kernel_metrics", {})
    enabled_tokens = {
        name
        for scope in ["kernel_wise_metrics", "layer_wise_metrics"]
        if scope in km_cfg
        for name, flag in km_cfg[scope].items() if flag
    }

    def keep_kernel_key(k: str) -> bool:
        # metric token is after last slash
        return k.rsplit("/", 1)[-1] in enabled_tokens if enabled_tokens else True

    def keep_layer_key(k: str) -> bool:
        return k.rsplit("/", 1)[-1] in enabled_tokens if enabled_tokens else True

    if enabled_tokens:
        kernel_wise = {k: v for k, v in kernel_wise.items() if keep_kernel_key(k)}
        layer_wise  = {k: v for k, v in layer_wise.items()  if keep_layer_key(k)}

    # ------------------ Log to two separate panels -------------------------
    if kernel_wise:
        log_and_record_dict(
            log_dict=kernel_wise,
            prefix="kernel_metrics",
            config=config,
            epoch=epoch,
            log_wandb=log_wandb,
        )

    if layer_wise:
        log_and_record_dict(
            log_dict=layer_wise,
            prefix="layer_metrics",
            config=config,
            epoch=epoch,
            log_wandb=log_wandb,
        )

    if return_df:
        return (kernel_metrics_dict, kernel_stats_df)

def log_model_metrics(
    model,
    config,
    epoch,
    log_wandb,
    want_grad: Optional[bool] = None, 
):
    """
    Log weight / bias / grad statistics for the modules listed in
    config['module_metrics'].

    Parameters
    ----------
    want_grad :  True   → log only metrics that start with 'grad_'
                 False  → log only NON-grad metrics
                 None   → log everything (back-compat)
    """

    module_cfg = config.get("module_metrics", {})

    if not module_cfg:
        return {}

    combined = {}
    for name_contains, metric_flags in module_cfg.items():
        
        # -------- filter keys by the flag ----------
        metrics_to_compute = [
            m for m, enabled in metric_flags.items() if enabled
            and (
                want_grad is None or
                ("grad_" in m) == want_grad
                # (m.startswith("grad_") == want_grad)
            )
        ]
        if not metrics_to_compute:
            continue

        metric_dict = compute_module_metrics(
            model,
            name_contains=name_contains,
            metrics=metrics_to_compute,
            config=config,  
        )
        if not metric_dict:         # nothing to log
            continue

        prefix_root = (
            "module_grad_metrics" if want_grad is True
            else "module_metrics"   # weights / bias
        )
        # wandb_step = global_total_batches if want_grad else epoch

        # Does this overwrite the previous batches on wandb?
        log_and_record_dict(
            log_dict=metric_dict,
            prefix=f"{prefix_root}/{name_contains}",
            config=config,
            epoch = epoch, # wandb_step,          # epoch param doubles as "step" here
            log_wandb=log_wandb,
            # save_csv=save_csv, 
        )
        
        combined.update(metric_dict)

    return combined     # one return, after the loop


def log_model_param_change(
    model,
    initial_params: dict,
    name_contains: str,
    config: dict,
    # global_total_batches: int,
    epoch: int,
    log_wandb: bool,
    prefix: str = "param_change",
):


    log_dict = {}
    module_types = tuple(get_monitorable_module_types(config))

    for name, module in model.named_modules():
        if name_contains in name and isinstance(module, module_types):
            ref = initial_params.get(name)
            if ref is None:
                continue

            current_w = module.weight.detach()
            ref_w = ref.get("weight")
            if ref_w is not None:
                weight_diff = (current_w - ref_w).abs().mean().item()
                log_dict[f"{name}_weight_change"] = safe_round(weight_diff, 6)

            if module.bias is not None:
                current_b = module.bias.detach()
                ref_b = ref.get("bias")
                if ref_b is not None:
                    bias_diff = (current_b - ref_b).abs().mean().item()
                    log_dict[f"{name}_bias_change"] = safe_round(bias_diff, 6)

    if log_dict:
        log_and_record_dict(
            log_dict=log_dict,
            prefix=prefix,
            config=config,
            epoch=epoch,
            log_wandb=log_wandb,
        )


def imshow_auto(ax, img):
    """Show PIL or tensor; grayscale as gray, RGB as RGB."""
    import torchvision.transforms.functional as F
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu()
        if img.ndim == 3 and img.shape[0] in (1, 3):
            img = F.to_pil_image(img)
    cmap = 'gray' if hasattr(img, "mode") and img.mode == 'L' else None
    ax.imshow(img, cmap=cmap)
    ax.axis("off")
    return ax


@torch.no_grad()
def plot_outputs_and_targets(
        outputs: torch.Tensor,
        targets: torch.Tensor,
        images: Optional[Dict] = None,
        epoch: int = 0,
        log_wandb: bool = False,
        prefix: str = "",
        config: Optional[Dict] = None,
):
    """
    Show: original | fully_transformed (denorm) | out ch* | tgt ch*
    outputs/targets: [B, C, H, W]
    """
    import torchvision.transforms.functional as F

    vis_cfg      = (config or {}).get("samples_and_reps_visualizer", {})
    num_show     = int(vis_cfg.get("num_samples", 4))
    max_channels = int(vis_cfg.get("max_channles_to_show", 4))
    heatmap_cmap = vis_cfg.get("reps_colormap", "gray")  # only for out/tgt heatmaps

    B = outputs.shape[0]
    num_samples = min(B, num_show)

    for i in range(num_samples):
        out_i = outputs[i].detach().cpu()  # [C,H,W]
        tgt_i = targets[i].detach().cpu()  # [C,H,W]

        assert out_i.ndim == 3 and tgt_i.ndim == 3, "Expected [C,H,W] for outputs/targets"

        ch_to_plot = list(range(min(max_channels, out_i.shape[0])))

        # columns: original + fully_transformed + 2*#channels
        ncols = (2 if images is not None else 0) + 2 * len(ch_to_plot)
        fig, axs = plt.subplots(1, ncols, figsize=(3.5 * ncols, 4))
        if ncols == 1:
            axs = [axs]
        col = 0

        if images is not None:
            # --- original ---
            orig = images["original"][i]
            if isinstance(orig, torch.Tensor):
                orig = F.to_pil_image(orig.detach().cpu())
            imshow_auto(axs[col], orig).set_title("original")
            col += 1

            # --- fully_transformed (denorm) ---
            ft = images["fully_transformed"][i]
            if isinstance(ft, torch.Tensor):
                mean, std = _norm_params_from_config(config)
                ft = _undo_norm(ft.detach().cpu(), mean, std)
                ft = torch.clamp(ft, 0, 1)
                ft = F.to_pil_image(ft)  # -> 'L' or 'RGB'
            imshow_auto(axs[col], ft).set_title("fully_transformed (denorm)")
            col += 1

        # --- model maps: use heatmap colormap ---
        for ch in ch_to_plot:
            axs[col].imshow(out_i[ch], cmap=heatmap_cmap); axs[col].set_title(f"out ch{ch}"); axs[col].axis("off"); col += 1
            axs[col].imshow(tgt_i[ch], cmap=heatmap_cmap); axs[col].set_title(f"tgt ch{ch}"); axs[col].axis("off"); col += 1

        plt.tight_layout()
        if log_wandb:
            wandb.log({f"{prefix}/sample_{i}_epoch_{epoch}": wandb.Image(fig)}, step=epoch)
        plt.close(fig)

@torch.no_grad()
def plot_sample_images_and_reps(
    images_dict: Dict,
    reps_tensor: torch.Tensor,
    epoch: int,
    log_wandb: bool = False,
    prefix: str = "",
    config: Optional[Dict] = None,
    max_channels_to_show: Optional[int] = 8,
):
    """
    Show input images (original & fully_transformed denorm) next to a few rep channels.
    images_dict keys expected: "original", "fully_transformed" (others are ignored here).
    reps_tensor: [B, D, H, W] or [B, D, T]
    """

    vis_cfg = (config or {}).get("samples_and_reps_visualizer", {})
    # Respect explicit arg; otherwise fall back to config, then default 4
    if max_channels_to_show is None:
        max_channels_to_show = int(vis_cfg.get("max_channles_to_show", 4))
    reps_colormap = vis_cfg.get("reps_colormap", "viridis")

    mean, std = _norm_params_from_config(config)

    B = reps_tensor.shape[0]
    num_show = int(vis_cfg.get("num_samples", 4))
    num_samples = min(B, num_show)

    show_original = images_dict is not None and "original" in images_dict
    show_ft = images_dict is not None and "fully_transformed" in images_dict
    keys = [k for k in ["original", "fully_transformed"] if (k == "original" and show_original) or (k == "fully_transformed" and show_ft)]

    for i in range(num_samples):
        rep = reps_tensor[i].detach().cpu()
        if rep.dim() == 3:
            channels = [rep[c] for c in range(min(max_channels_to_show, rep.shape[0]))]
        elif rep.dim() == 2:
            channels = [rep]
        else:
            raise ValueError(f"Unexpected rep shape: {rep.shape}")

        ncols = len(keys) + len(channels)
        fig, axs = plt.subplots(1, ncols, figsize=(3.5 * ncols, 4))
        if ncols == 1:
            axs = [axs]  # normalize

        col = 0
        for key in keys:
            img = images_dict[key][i]
            if isinstance(img, torch.Tensor):
                t = img.detach().cpu()
                if key == "fully_transformed":
                    t = _undo_norm(t, mean, std)
                img = F.to_pil_image(t)
            axs[col].imshow(img, cmap=(reps_colormap if hasattr(img, "mode") and img.mode == "L" else None))
            axs[col].set_title(f"{key}{' (denorm)' if key == 'fully_transformed' else ''}")
            axs[col].axis("off")
            col += 1

        for k, ch in enumerate(channels):
            axs[col + k].imshow(ch, cmap=reps_colormap, aspect="auto")
            axs[col + k].set_title(f"Rep channel {k}")
            axs[col + k].axis("off")

        plt.tight_layout()
        if log_wandb:
            wandb.log({f"{prefix}/sample_{i}_epoch_{epoch}": wandb.Image(fig)}, step=epoch)
        plt.close(fig)

def plot_input_sample_0_in_wandb(
    input_sample_0,
    epoch,
    prefix="06_input_sample_0",
    log_wandb=False,
):
    if not log_wandb or input_sample_0 is None or not wandb or not wandb.run:
        return

    # Expected shape: [C, H, W]
    # Normalize to [0, 1] for visualization
    normalized = (input_sample_0 - input_sample_0.min()) / (input_sample_0.max() - input_sample_0.min() + 1e-8)

    # Log differently depending on number of channels
    if normalized.shape[0] == 1:
        # Grayscale image
        wandb.log({f"{prefix}/image_ch1": wandb.Image(normalized)}, step=epoch)
    elif normalized.shape[0] == 3:
        # RGB image
        wandb.log({f"{prefix}/image_rgb": wandb.Image(normalized)}, step=epoch)
    else:
        # More than 3 channels — log each one in a grid
        from torchvision.utils import make_grid

        grid = make_grid(normalized.unsqueeze(1), nrow=8, padding=1)  # Shape: [C, 1, H, W] → [C', H, W]
        if grid.shape[0] == 1:
            grid = grid.repeat(3, 1, 1)  # Convert to RGB for compatibility
        wandb.log({f"{prefix}/image_grid": wandb.Image(grid)}, step=epoch)


def plot_rep_in_wandb(
    main_rep,
    epoch,
    prefix="05_main_rep",
    log_wandb=False,
):
    if not log_wandb or main_rep is None or not wandb or not wandb.run:
        return

    # Expected shape: [B, D, H, W] — batch of representations
    sample_0 = main_rep[0].detach().cpu()  # Shape: [D, H, W] — one sample from batch

    # Normalize to [0, 1] for visualization
    normalized = (sample_0 - sample_0.min()) / (sample_0.max() - sample_0.min() + 1e-8)

    # If D == 1 (grayscale) or D == 3 (RGB), log directly as image
    if normalized.shape[0] == 1:
        wandb.log({f"{prefix}/rep_image_ch1": wandb.Image(normalized)}, step=epoch)
    elif normalized.shape[0] == 3:
        wandb.log({f"{prefix}/rep_image_rgb": wandb.Image(normalized)}, step=epoch)
    else:
        # For D > 3: treat each channel as an individual image and arrange them in a grid
        # Convert [D, H, W] → [D, 1, H, W] to make a grid of D grayscale images
        grid = make_grid(normalized.unsqueeze(1), nrow=8, padding=1)

        # make_grid outputs shape [1, H, W] — repeat to get RGB for logging
        if grid.shape[0] == 1:
            grid = grid.repeat(3, 1, 1)  # Convert grayscale to RGB
        wandb.log({f"{prefix}/rep_grid": wandb.Image(grid)}, step=epoch)

def should_plot_samples(epoch: int, config: dict, kind: str = "inputs_and_reps") -> bool:
    """
    Decide whether to plot at this epoch.
    kind: "inputs_and_reps" or "outputs_and_targets"
    """
    vis = config.get("samples_and_reps_visualizer", {})

    enabled_map = {
        "inputs_and_reps":   bool(vis.get("plot_inputs_and_reps", False)),
        "outputs_and_targets": bool(vis.get("plot_outputs_and_targets", False)),
    }
    if not enabled_map.get(kind, False):
        return False

    log_every = int(vis.get("log_every_n_epochs", 10))
    if epoch is None or log_every <= 0:
        return False

    return (epoch % log_every) == 0

def log_epoch_results(
    model,
    model_initial_params,
    model_args,
    config,
    input_sample_0=None,
    first_batch = None, 
    first_batch_labels = None,
    main_rep=None,  # ← raw tensor [B, D, H, W]
    main_rep_sections=None,
    regularizer_rep_sections=None,
    epoch=None,
    log_wandb=False,
    ddp=False,
    grad_metrics=None,
    train_sample_images =None,
    train_sample_reps =None, 
    train_sample_outputs   = None,   
    train_sample_targets   = None, 
    val_sample_images =None,
    val_sample_reps =None, 
    val_sample_outputs   = None,   
    val_sample_targets   = None,   
):

    is_rank0 = True
    if ddp and dist.is_available() and dist.is_initialized():
        is_rank0 = (dist.get_rank() == 0)
    if not is_rank0:
        return


    vis_cfg = config.get("samples_and_reps_visualizer", {})
    plot_ir_enabled = bool(vis_cfg.get("plot_inputs_and_reps", False))
    plot_ot_enabled = bool(vis_cfg.get("plot_outputs_and_targets", False))
    
    # --- small thumbnails for “sample 0” and the rep ---
    if plot_ir_enabled:
        plot_input_sample_0_in_wandb(
            input_sample_0=input_sample_0,
            epoch=epoch,
            prefix="06_input_sample_0",
            log_wandb=log_wandb,
        )
        plot_rep_in_wandb(
            main_rep=main_rep,
            epoch=epoch,
            prefix="05_main_rep",
            log_wandb=log_wandb,
        )
    
    # --- full “inputs & reps” panel ---
    if plot_ir_enabled and should_plot_samples(epoch, config, kind="inputs_and_reps"):
        
        if train_sample_images is not None and train_sample_reps is not None:
            plot_sample_images_and_reps(
                images_dict=train_sample_images,
                reps_tensor=train_sample_reps,
                epoch=epoch,
                log_wandb=log_wandb,
                prefix="04_1_train_inputs_and_reps",
                config=config,
            )

        if val_sample_images is not None and val_sample_reps is not None:
            plot_sample_images_and_reps(
                images_dict=val_sample_images,
                reps_tensor=val_sample_reps,
                epoch=epoch,
                log_wandb=log_wandb,
                prefix="04_2_val_inputs_and_reps",
                config=config,
            )
            
    # --- outputs vs targets panel ---
    if plot_ot_enabled and should_plot_samples(epoch, config, kind="outputs_and_targets"):
        
        if train_sample_outputs is not None and train_sample_targets is not None:
            plot_outputs_and_targets(
                outputs=train_sample_outputs,
                targets=train_sample_targets,
                images=train_sample_images,
                epoch=epoch,
                log_wandb=log_wandb,
                prefix="03_1_train_outputs_and_targets",
                config=config,
            )


        if val_sample_outputs is not None and val_sample_targets is not None:
            plot_outputs_and_targets(
                outputs=val_sample_outputs,
                targets=val_sample_targets,
                images=val_sample_images,
                epoch=epoch,
                log_wandb=log_wandb,
                prefix="03_2_val_outputs_and_targets",
                config=config,
            )
            
    log_rep_metrics(
        rep_sections=main_rep_sections,
        model_args=model_args,
        config=config,
        epoch=epoch,
        prefix="main_rep_metrics",
        log_wandb=log_wandb,
    )

    if regularizer_rep_sections and len(regularizer_rep_sections) > 0:
        
        log_rep_metrics(
            rep_sections=regularizer_rep_sections,
            model_args=model_args,
            config=config,
            epoch=epoch,
            prefix="02_regularizer_rep_metrics",
            log_wandb=log_wandb,
        )

    log_kernel_metrics(
        model=model,
        config=config,
        epoch=epoch,
        ddp=ddp,
        log_wandb=log_wandb,
    )

    for module_name, initial_params in model_initial_params.items():
        log_model_param_change(
            model=model,
            initial_params=initial_params,
            name_contains=module_name,
            config=config,
            epoch=epoch,
            log_wandb=log_wandb,

         )

    if grad_metrics:

        log_and_record_dict(
            grad_metrics,
            prefix="module_grad_metrics",
            config=config,
            epoch=epoch,
            log_wandb=log_wandb,
        )
        

    log_model_metrics(
        model=model,
        config=config,
        epoch=epoch,
        log_wandb=log_wandb,
        want_grad = False
    )

    log_activation_metrics(
        model=model,
        config=config,
        epoch=epoch,
        first_batch = first_batch, 
        first_batch_labels = first_batch_labels,
        log_wandb=log_wandb,
        ddp=ddp,
        prefix="activation_metrics",  
    )
    

def build_epoch_loss_log(
    train_loss_dict: dict,
    val_loss_dict: dict,
    lr: float = None,
):
    
    """
    Builds a unified loss log dictionary for epoch-level logging.

    Args:
        train_loss_dict (dict): Dict of averaged training losses.
        val_loss_dict (dict): Dict of averaged validation losses.
        lr (float, optional): Learning rate.

    Returns:
        dict: Merged and filtered loss dictionary.
    """
    
    from utils.misc import is_valid_metric

    log_dict = {}

    # train losses
    if train_loss_dict:
        log_dict.update({
            f"train_{k}": v for k, v in train_loss_dict.items()
            if is_valid_metric(v)
        })

    # ✅ include val losses
    if val_loss_dict:
        log_dict.update({
            f"val_{k}": v for k, v in val_loss_dict.items()
            if is_valid_metric(v)
        })

    if lr is not None and is_valid_metric(lr):
        log_dict["lr"] = lr

    return log_dict


