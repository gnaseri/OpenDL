#!/usr/bin/env python
# coding: utf-8

# In[1]:


# train_helpers.py

import os
import json
import time 
import torch
from utils.misc import safe_round, get_elapsed_time
from datetime import datetime
from losses import unpack_loss
from utils.misc import is_main_process,is_valid_metric, amp_ctx
from utils.model_utils import (
    get_model_params,
    get_tracked_module_names,
    compute_module_metrics,
)
from utils.representations_utils import unroll_rep, split_rep_into_sections, prepare_rep_sections
from utils.logging_utils import (
    log_and_record_dict,
    finalize_wandb_if_activated,
    log_epoch_results,
    build_epoch_loss_log,
    log_model_metrics,
    log_model_param_change,
    log_detailed_weights,
)

# from utils.kernels_utils import check_center_mask
from utils.checkpoints_utils import (
    checkpoint_epoch,
    snapshot_epoch_weights,      
)

from contextlib import nullcontext


def get_sample_based_outputs(model, sample_loader, config, device):
    sample_images  = None
    sample_reps    = None
    sample_outputs = None
    sample_targets = None
    
    if config.get("samples_and_reps_visualizer", {}).get("plot_inputs_and_reps", False) and sample_loader is not None:
        sample_images = next(iter(sample_loader))  # dict of tensors

        # Normalize the CPU copy for plotting (no noise)
        if isinstance(sample_images.get("fully_transformed"), torch.Tensor):
            x_cpu = sample_images["fully_transformed"]
            x_cpu = _maybe_preprocess_inputs(x_cpu, config, training=False)
            sample_images["fully_transformed"] = x_cpu

        # Device copy for running the model
        sample_images_on_device = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in sample_images.items()
        }

        with torch.no_grad():
            model.eval()
            model_input = sample_images_on_device["fully_transformed"]
            sample_outputs, sample_targets, sample_reps = model(model_input)

            # bring results back to CPU for logging/plotting
            sample_reps    = sample_reps.detach().cpu()
            sample_outputs = sample_outputs.detach().cpu()
            sample_targets = sample_targets.detach().cpu()
        
    return sample_images, sample_reps, sample_outputs, sample_targets




# ---- device-side preprocessing (CPU/GPU safe) ----
def _device_normalize_inplace(x: torch.Tensor, norm_name: str):
    if norm_name == "imagenet_gray":
        mean, std = [0.456], [0.221]
    elif norm_name == "imagenet_rgb":
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    elif norm_name == "cifar10_gray":
        mean, std = [0.4822], [0.2009]
    elif norm_name == "cifar10_rgb":
        mean, std = [0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]
        # fallthrough if unknown/none
    else:
        return
    mean = torch.as_tensor(mean, device=x.device, dtype=x.dtype)[..., None, None]
    std  = torch.as_tensor(std,  device=x.device, dtype=x.dtype)[..., None, None]
    x.sub_(mean).div_(std)


def _maybe_preprocess_inputs(inputs: torch.Tensor, config: dict, training: bool):
    """
    Runs after inputs are moved to device. Works on CPU or GPU.
    - converts uint8 [0..255] → float [0..1] if needed
    - optional noise on TRAIN only
    - normalization behavior:
        * Default (legacy): apply dataset normalization (keeps past models identical).
        * Exception (AE demo): if loss is reconstruction-style AND recon_target_mode=="raw01",
          then skip standardization and keep inputs in [0,1].
    """
    # uint8 → float32 [0,1] if using PILToTensor()
    if inputs.dtype == torch.uint8:
        inputs = inputs.float().div_(255.0)

    # Optional noise (TRAIN only), applied in the [0,1] space
    ds_cfg = config.get("dataset", {})  # set in get_dataloaders
    noise_cfg = ds_cfg.get("noise", {}) or {}
    if training and noise_cfg.get("add_noise", False):
        std = float(noise_cfg.get("noise_std", 0.0))
        if std > 0:
            inputs.add_(torch.randn_like(inputs) * std).clamp_(0.0, 1.0)

    # --- Legacy-default normalization (keeps old models unchanged) ---
    # Only bypass this when we're clearly in a reconstruction AE mode AND explicitly asked to keep raw [0,1].
    loss_type = (config.get("loss", {}).get("selected", "") or "").lower()
    recon_mode = (config.get("training", {}).get("recon_target_mode", "standardized") or "standardized").lower()
    is_recon_loss = loss_type in {"mse", "patchwise_mse"}

    if is_recon_loss and recon_mode == "raw01":
        # AE example path: keep [0,1], do NOT standardize here.
        return inputs

    # Otherwise: old behavior → standardize according to dataset normalization
    _device_normalize_inplace(inputs, ds_cfg.get("normalization", "none"))
    return inputs




def _maybe_preprocess_inputs_old(inputs: torch.Tensor, config: dict, training: bool):
    """
    Runs after inputs are moved to device. Works on CPU or GPU.
    - converts uint8 [0..255] → float [0..1] if needed
    - optional noise on TRAIN only
    - normalization based on config['dataset']['normalization']
    """
    # uint8 → float32 [0,1] if using PILToTensor()
    if inputs.dtype == torch.uint8:
        inputs = inputs.float().div_(255.0)

    # Optional noise (TRAIN only) from dataset noise cfg (if present)
    ds_cfg = config.get("dataset", {})  # set in get_dataloaders
    noise_cfg = ds_cfg.get("noise", {}) or {}
    if training and noise_cfg.get("add_noise", False):
        std = float(noise_cfg.get("noise_std", 0.0))
        if std > 0:
            inputs.add_(torch.randn_like(inputs) * std).clamp_(0.0, 1.0)

    # Normalization on device
    _device_normalize_inplace(inputs, ds_cfg.get("normalization", "none"))
    return inputs


def _init_amp(use_amp: bool, device: torch.device):
    """Return (use_amp_effective, scaler) compatible with old/new PyTorch."""
    use_amp_eff = bool(use_amp and device.type == "cuda")
    scaler = None
    if use_amp_eff:
        try:
            from torch.cuda.amp import GradScaler  # works across 1.7+ and 2.x
            scaler = GradScaler(enabled=True)
        except Exception:
            # No GradScaler available → disable AMP gracefully
            use_amp_eff = False
            scaler = None
    return use_amp_eff, scaler



            
def train_one_epoch(model, train_loader, optimizer, loss_fn, loss_type, has_mask, log_wandb, do_quick_check, quick_check_max_total_batches_per_epoch, model_gives_target, dataset_has_labels, model_args,  config, epoch, device, scaler, ddp=False, local_rank=0, use_amp=False):
    """
    Runs one training epoch over the given train_loader.

    Args:
        model (nn.Module): The model to train.
        train_loader (DataLoader): DataLoader for training data.
        optimizer (Optimizer): Optimizer used for training.
        loss_fn (callable): Loss function.
        loss_type (str): Type of loss used.
        has_mask (bool): Whether the model uses masked kernels.
        log_wandb (bool): Whether to log to Weights & Biases.
        # global_total_batches (int): Current global training step.
        do_quick_check (bool): Whether to run a shortened epoch.
        quick_check_max_total_batches_per_epoch (int): Max batches per epoch in quick check mode.
        model_args (dict): Model arguments from config.
        config (dict): Full config.
        epoch (int): Current epoch.
        device (torch.device): Device to run on.
        ddp (bool): If using distributed data parallel.
        local_rank (int): Local GPU index for DDP.

    Returns:
        Tuple:
        - avg_total_loss (float)
        - avg_loss_dict (dict)
        - rep_sections_to_inspect (Any)
        # - global_total_batches (int)
    """    
    model.train()

    # timers
    # epoch_t_dl = epoch_t_fw = epoch_t_loss = epoch_t_bw = epoch_t_opt = epoch_t_log = 0.0
    cuda = (device.type == "cuda")
    def _sync():
        if cuda:
            torch.cuda.synchronize()


    grad_metric_sums   = {}       # key → running sum
    grad_metric_counts = {}       # key → how many batches contributed

    loss_items_sums = {}
    loss_items_counts = {}
    running_update_ratios = {}

    
    total_loss = torch.tensor(0., device=device)
    total_batches  = 0
    epoch_input_sample_0 = None
    first_batch = None
    first_batch_labels = None

    # These two are used ever?

    weights_dir = config["paths"]["weights_dir"]
    # main_rep_unroll_method = config["main_rep_unroll_method"]
    # main_rep_section_size = config["main_rep_section_size"]
    main_rep_to_inspect = None
    regularizer_rep_sections_to_inspect = None
    main_rep_sections_to_inspect_cpu        = []
    regularizer_rep_sections_to_inspect_cpu = []


    get_model_metrics_every_n_batches = int(config.get("logging", {}).get("get_model_metrics_every_n_batches", 1))
    if get_model_metrics_every_n_batches <= 0:
        get_model_metrics_every_n_batches = None  # disables the logging block
    
    
    if ddp and hasattr(train_loader, "sampler") \
       and isinstance(train_loader.sampler, torch.utils.data.distributed.DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

    
    for batch in train_loader: 
                
        if do_quick_check and total_batches >= quick_check_max_total_batches_per_epoch:
            break
            
        optimizer.zero_grad()    

        # timers
        # _sync()
        # t0 = time.time()


                # --- Load inputs and optional labels ---
        if isinstance(batch, (tuple, list)):
            inputs = batch[0].to(device, non_blocking=True)
            labels = batch[1].to(device, non_blocking=True) if len(batch) > 1 else None
        else:
            inputs = batch.to(device, non_blocking=True)
            labels = None
        
        # NEW: device-side preprocess (CPU/GPU safe)
        inputs = _maybe_preprocess_inputs(inputs, config, training=True)

        # timer
        # _sync(); t1 = time.time(); epoch_t_dl += (t1 - t0)

        total_batches += 1
        if total_batches == 1:
            first_batch = inputs.detach().cpu()
            first_batch_labels = labels.detach().cpu() if labels is not None else None
            
        # Save first input of last batch for logging later
        epoch_input_sample_0 = inputs[0].detach().cpu()

        # --- Forward pass and target selection ---
        # print(f"\n\n **************\n epoch: {epoch} \n")
        # check_center_mask(model, tag="Before_model_output")
        
        # ==== mixed‑precision forward ====
        with amp_ctx(use_amp, device):
            if model_gives_target:           
                output, target, rep_to_monitor = model(inputs)
      
            else:    
                output, _, rep_to_monitor = model(inputs)
                target = labels  # <- dataset-provided target
        
                if target is None:
                    raise ValueError("❌ Expected target from dataset, but none provided. Check your dataloader or config.")
       
        # timer
        # _sync(); t2 = time.time(); epoch_t_fw += (t2 - t1)
        
        
        # check_center_mask(model, tag="After_model_output")
        rep_to_regulate = rep_to_monitor if loss_type=="vicreg_loss" else None
        
        # _sync(); tl0 = time.time()
        
        with amp_ctx(use_amp, device):


            loss_result = loss_fn(output, target, rep_to_regulate, epoch=epoch)
    #?????? Question:keeping this with graidents for all batches except last being hurtful? regularizer_rep_sections_to_inspect
            loss_dict, regularizer_rep_sections_to_inspect = unpack_loss(loss_result, loss_type)             
            loss = loss_dict["full_loss"]
            
        # _sync(); epoch_t_loss += (time.time() - tl0)
        
        if regularizer_rep_sections_to_inspect is not None:
            regularizer_rep_sections_to_inspect = [s.detach() for s in regularizer_rep_sections_to_inspect]
        main_rep_to_inspect = rep_to_monitor.clone().detach()
        # check_center_mask(model, tag="Before_loss_backward")

        # _sync(); tb0 = time.time()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()

        # _sync(); tb1 = time.time(); epoch_t_bw += (tb1 - tb0)
        
        # timer
        # _sync(); t3 = time.time(); epoch_t_bw += (t3 - t2)


    
                # inside train_one_epoch, per batch, right after loss.backward() and BEFORE optimizer.step()
        name_filters = get_tracked_module_names(config)   # e.g. ["encoder", "predictor"]
        prev_params = get_model_params(
            model,
            name_filters=name_filters,
            config=config,
            clone=True,               # important: we need a copy to diff against
        )


        
        if get_model_metrics_every_n_batches and (total_batches % get_model_metrics_every_n_batches == 0):

            # timer
            # _sync(); tlog0 = time.time()


             # save gradients for inspections
            batch_grad_dict = log_model_metrics(
                model=model,
                config=config,
                # global_total_batches=global_total_batches,
                epoch=epoch,
                log_wandb=False,        # ← disables WandB & console
                want_grad=True,
            )


            # timer
            # _sync(); epoch_t_log += (time.time() - tlog0)  # single measured add

            
            for k, v in batch_grad_dict.items():
                grad_metric_sums[k]   = grad_metric_sums.get(k, 0.0) + v
                grad_metric_counts[k] = grad_metric_counts.get(k, 0) + 1


        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step() # ← optimiser sees masked grads (Y said it is correct, do mask after optimizer step, and that't all you need to do,

        if has_mask:
            model.apply_mask()   # ← re-zero centre weights

        # timer
        # _sync(); t4 = time.time(); epoch_t_opt += (t4 - tb1)
        
        # check_center_mask(model, tag="End_of_batch_After_apply_mask")
        total_loss += loss.detach()


        # ---- compute ratios after the step
        ratio_metrics = {}
        for scope in name_filters:  # e.g. "encoder", "predictor"
            scope_metrics = compute_module_metrics(
                model,
                name_contains=scope,
                metrics=["weight_update_ratio"],  
                config=config,
                prev_params=prev_params,
                eps=1e-12,
            )
            ratio_metrics.update(scope_metrics)
    
        # accumulate (simple running mean)
        for k, v in ratio_metrics.items():
            running_update_ratios[k] = running_update_ratios.get(k, 0.0) + v

        
        
        # === End of standard forward pass ===

        # Accumulate loss_dict  # rep_batch_avg_sim_loss, rep_batch_avg_std_loss, rep_batch_avg_cov_loss
        for key, val in loss_dict.items():
            if val is not None:
                if key not in loss_items_sums:
                    loss_items_sums[key] = 0.0
                    loss_items_counts[key] = 0
                loss_items_sums[key] += val.item() if hasattr(val, "item") else val
                loss_items_counts[key] += 1

    # --- at end of epoch (after loop), print breakdown ---
    # if total_batches > 0 and (not ddp or local_rank == 0):
    #     per = 1.0 / total_batches
    #     print(
    #       f"[epoch {epoch}] per-batch avg  "
    #       f"data:{epoch_t_dl*per:.4f}s  fwd:{epoch_t_fw*per:.4f}s  "
    #       f"loss:{epoch_t_loss*per:.4f}s  bwd:{epoch_t_bw*per:.4f}s  "
    #       f"opt:{epoch_t_opt*per:.4f}s  log:{epoch_t_log*per:.4f}s  "
    #       f"TOTAL:{(epoch_t_dl+epoch_t_fw+epoch_t_loss+epoch_t_bw+epoch_t_opt+epoch_t_log)*per:.4f}s"
    #     )


    if total_batches > 0:
        print(f"epoch: {epoch}, trained {total_batches} batches in epoch, "
              f"Last Batch Loss: {safe_round(loss.item(), 4)}")

    avg_total_loss = (total_loss / total_batches).item()  if total_batches  > 0 else None 
    avg_loss_dict = {k: (loss_items_sums[k] / loss_items_counts[k] if loss_items_counts[k] else None)
                       for k in loss_items_sums}

    epoch_grad_metrics = {
    k: grad_metric_sums[k] / grad_metric_counts[k]
    for k in grad_metric_sums if grad_metric_counts[k] > 0
    }

    main_rep_to_inspect_cpu = main_rep_to_inspect.detach().cpu() if main_rep_to_inspect is not None else None


   # at end of epoch, divide by number of steps
    num_steps = max(1, total_batches)   
    epoch_update_ratios = {k: v / num_steps for k, v in running_update_ratios.items()}

    
    # log like your other dicts
    log_and_record_dict(
        log_dict=epoch_update_ratios,
        prefix="01_2module_update_ratio",
        config=config,
        epoch=epoch,
        log_wandb=log_wandb,
    )



    return (
        avg_total_loss,                   # float
        avg_loss_dict,                   # dict of loss components
        main_rep_to_inspect_cpu,            # torch.Tensor
        regularizer_rep_sections_to_inspect,  # list of section tensors
        epoch_grad_metrics,              # dict of gradient stats
        epoch_input_sample_0, 
        first_batch, 
        first_batch_labels,
    )    


@torch.no_grad()
def validate_one_epoch(
    model,
    val_loader,
    loss_fn,
    loss_type,
    has_mask,
    do_quick_check,
    quick_check_max_total_batches_per_epoch,
    model_gives_target,
    dataset_has_labels,
    config,
    epoch,
    device,
    use_amp=False,
):
    """
    Runs one validation epoch over the given val_loader.

    Returns:
        avg_total_loss (float)  : Average total loss over the epoch.
        avg_loss_dict (dict)    : Dictionary of average component losses.
    """
    model.eval()

    # --- running accumulators (match train_one_epoch naming) ---
    loss_items_sums   = {}
    loss_items_counts = {}
    total_loss        = torch.tensor(0.0, device=device)
    total_batches     = 0

    # If you use masked kernels, make sure weights are masked before eval fwd
    if has_mask:
        # be permissive about the method name (train path uses .apply_mask())
        if hasattr(model, "apply_mask"):
            model.apply_mask()
        elif hasattr(model, "apply_weight_mask"):
            model.apply_weight_mask()

    for batch in val_loader:
        total_batches += 1
        if do_quick_check and total_batches > quick_check_max_total_batches_per_epoch:
            break

        # --- Load inputs (+ optional labels) ---
        if isinstance(batch, (tuple, list)):
            inputs = batch[0].to(device, non_blocking=True)
            labels = batch[1].to(device, non_blocking=True) if len(batch) > 1 else None
        else:
            inputs = batch.to(device, non_blocking=True)
            labels = None
        
        # NEW: device-side preprocess (no noise during eval)
        inputs = _maybe_preprocess_inputs(inputs, config, training=False)
    
        # --- Forward pass and target selection (mirrors train_one_epoch) ---
        with amp_ctx(use_amp, device):
            if model_gives_target:
                output, target, rep_to_monitor = model(inputs)
            else:
                output, _, rep_to_monitor = model(inputs)
                target = labels  # dataset-provided target
                if target is None:
                    raise ValueError(
                        "❌ Validation: expected target from dataset, but none provided. "
                        "Check your dataloader or config."
                    )

        # For VICReg-style losses, pass the rep; otherwise keep None (same as train)
        rep_to_regulate = rep_to_monitor if loss_type == "vicreg_loss" else None

        # --- Compute loss (same unpack pattern) ---
        with amp_ctx(use_amp, device):
            loss_result = loss_fn(output, target, rep_to_regulate, epoch=epoch)
            loss_dict, _ = unpack_loss(loss_result, loss_type)
            loss = loss_dict["full_loss"]

        # --- Accumulate totals ---
        total_loss += loss.detach()

        # Component-wise averages (sim/std/cov etc.)
        for key, val in loss_dict.items():
            if val is None:
                continue
            v = val.item() if hasattr(val, "item") else float(val)
            loss_items_sums[key]   = loss_items_sums.get(key, 0.0) + v
            loss_items_counts[key] = loss_items_counts.get(key, 0)   + 1

    # --- Final averages ---
    if total_batches == 0:
        # Edge case: empty val loader (keep behavior explicit)
        return None, {}

    avg_total_loss = (total_loss / total_batches).item()
    avg_loss_dict  = {
        k: (loss_items_sums[k] / loss_items_counts[k]) if loss_items_counts[k] > 0 else None
        for k in loss_items_sums
    }

    return avg_total_loss, avg_loss_dict



def validate_one_epoch_old2(
    model,
    val_loader,
    loss_fn,
    loss_type,
    do_quick_check,
    quick_check_max_total_batches_per_epoch,
    model_gives_target,
    dataset_has_labels,
    config,
    epoch,
    device,
    use_amp: bool = False,        # ← add for AMP parity
    ddp: bool = False,
    local_rank: int = 0,
):
    """
    Runs one validation epoch over val_loader, mirroring train-time numerics.
    Returns:
        avg_total_loss (float)
        avg_loss_dict  (dict[str,float])
    """
    model.eval()

    # --- apply optional weight mask once (consistent with training) ---
    apply_mask_fn = getattr(model, "apply_mask", None)
    if callable(apply_mask_fn):
        apply_mask_fn()

    # Running totals (sample-weighted)
    total_examples = 0
    total_loss_sum = 0.0
    loss_items_sums   = {}
    loss_items_counts = {}

    batches_seen = 0

    # Inference mode is faster than no_grad and truly disables autograd bookkeeping
    with torch.inference_mode():
        for batch in val_loader:
            batches_seen += 1
            if do_quick_check and batches_seen > quick_check_max_total_batches_per_epoch:
                break

            # ---- inputs / labels to device (non_blocking for parity) ----
            # if isinstance(batch, (tuple, list)):
            #     inputs = batch[0].to(device, non_blocking=True)
            #     labels = batch[1].to(device, non_blocking=True) if len(batch) > 1 else None
            # else:
            #     inputs = batch.to(device, non_blocking=True)
            #     labels = None

            # --- Load inputs (+ optional labels) ---
            if isinstance(batch, (tuple, list)):
                inputs = batch[0].to(device, non_blocking=True)
                labels = batch[1].to(device, non_blocking=True) if len(batch) > 1 else None
            else:
                inputs = batch.to(device, non_blocking=True)
                labels = None
            
            # NEW: device-side preprocess (no noise during eval)
            inputs = _maybe_preprocess_inputs(inputs, config, training=False)

            # ---- target source parity with training ----
            # (model_gives_target True → model returns target; else use dataset labels)
            with amp_ctx(use_amp, device):
                if model_gives_target:
                    output, target, rep_to_monitor = model(inputs)
                else:
                    output, _, rep_to_monitor = model(inputs)
                    target = labels
                    if target is None:
                        raise ValueError("❌ Validation: expected target from dataset, but none provided.")

                rep_for_loss = rep_to_monitor if loss_type == "vicreg_loss" else None
                loss_result  = loss_fn(output, target, rep_for_loss, epoch=epoch)

            loss_dict, _ = unpack_loss(loss_result, loss_type)
            loss = loss_dict["full_loss"]

            # ---- sample-weighted accumulation ----
            bs = inputs.shape[0] if hasattr(inputs, "shape") and inputs.ndim >= 1 else 1
            total_examples += bs

            # make it a float now; guard NaN/Inf
            loss_val = float(loss) if hasattr(loss, "item") else loss
            if not (loss_val == loss_val) or loss_val == float("inf") or loss_val == float("-inf"):
                # skip pathological batch
                continue
            total_loss_sum += loss_val * bs

            # ---- per-component averages (also sample-weighted) ----
            for k, v in loss_dict.items():
                if v is None:
                    continue
                v_val = float(v) if hasattr(v, "item") else v
                if not (v_val == v_val) or v_val in (float("inf"), float("-inf")):
                    continue
                # accumulate weighted sum + count of samples
                loss_items_sums[k]   = loss_items_sums.get(k, 0.0) + v_val * bs
                loss_items_counts[k] = loss_items_counts.get(k, 0)   + bs

    # --- finalize (avoid div-by-zero) ---
    avg_total_loss = (total_loss_sum / max(1, total_examples)) if total_examples > 0 else None
    avg_loss_dict = {
        k: (loss_items_sums[k] / max(1, loss_items_counts[k])) for k in loss_items_sums
    }

    # Optional: only rank0 prints in DDP
    if (not ddp) or (ddp and local_rank == 0):
        if avg_total_loss is not None:
            print(f"[VAL] epoch {epoch} | avg_loss={avg_total_loss:.4f} | batches={batches_seen} | samples={total_examples}")

    return avg_total_loss, avg_loss_dict


def validate_one_epoch_old(model, val_loader, loss_fn, loss_type,
                       do_quick_check, quick_check_max_total_batches_per_epoch,
                       model_gives_target, dataset_has_labels,
                       config, epoch, device):
    """
    Runs one validation epoch over the given val_loader.

    Returns:
        avg_total_loss (float): Average total loss over the epoch.
        avg_loss_dict (dict): Dictionary of average component losses.
    """
    model.eval()
    total_loss = 0.0
    loss_items_sums = {}
    loss_items_counts = {}

    if hasattr(model, "apply_mask"):
        model.apply_mask()

    total_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            total_batches += 1
            if do_quick_check and total_batches > quick_check_max_total_batches_per_epoch:
                break

            # --- Load inputs and optional labels ---
            if isinstance(batch, (tuple, list)):
                inputs = batch[0].to(device)
                labels = batch[1].to(device) if len(batch) > 1 else None
            else:
                inputs = batch.to(device)
                labels = None

            # --- Forward pass and target selection ---
            if model_gives_target:
                output, target, rep_to_monitor = model(inputs)
            else:
                output, _, rep_to_monitor = model(inputs)
                target = labels

                if target is None:
                    raise ValueError("❌ Validation: expected target from dataset, but none provided. Check dataset or config.")

            # --- Compute loss ---
            loss_result = loss_fn(output, target, rep_to_monitor, epoch=epoch)
            loss_dict, _ = unpack_loss(loss_result, loss_type)
            loss = loss_dict["full_loss"]
            total_loss += loss.detach() if hasattr(loss, "item") else loss

            # --- Accumulate loss items ---
            for key, val in loss_dict.items():
                if val is not None:
                    val_item = val.item() if hasattr(val, "item") else val
                    loss_items_sums[key] = loss_items_sums.get(key, 0.0) + val_item
                    loss_items_counts[key] = loss_items_counts.get(key, 0) + 1

    # --- Final average losses ---
    avg_total_loss = total_loss.item() / total_batches if total_batches > 0 else None
    avg_loss_dict = {
        k: (loss_items_sums[k] / loss_items_counts[k] if loss_items_counts[k] > 0 else None)
        for k in loss_items_sums
    }

    return avg_total_loss, avg_loss_dict


# start from here, after passing sample_loader and sample_dataset,
def run_training_epochs(
    model,
    train_loader,
    val_loader,
    train_sample_loader,
    val_sample_loader,
    optimizer,
    scheduler,
    loss_fn,
    loss_type,
    model_args,
    config,
    device,
    set_weight_decay_for_epoch=None,
    ddp=False,
    local_rank=0,
    has_mask=False,
    start_epoch=0,
    use_amp=False,
):

    """
    Orchestrates the full training loop over all epochs, including training, validation, checkpointing, and logging.

    Args:
        model (nn.Module): The model to train.
        train_loader (DataLoader): Training data loader.
        val_loader (DataLoader): Validation data loader.
        optimizer (Optimizer): Optimizer used for training.
        scheduler (Scheduler): Learning rate scheduler.
        loss_fn (callable): Loss function.
        loss_type (str): Type of loss used.
        model_args (dict): Model-specific arguments.
        config (dict): Full experiment configuration.
        device (torch.device): Training device.
        ddp (bool): Whether using DistributedDataParallel.
        local_rank (int): Rank index for DDP.
        has_mask (bool): Whether the model uses masked convolution.
        start_epoch (int): Epoch to resume from.
        # global_total_batches (int): Global step counter.

    Returns:
        # Updated global_total_batches after training.
    """

    rep_metrics = model_args.get("rep_metrics", {})
    print("Enabled Rep Metrics:", list(rep_metrics.keys()))

    log_prefix = config["log_prefix"]
    checkpoint_dir = config["paths"]["checkpoint_dir"]
    log_wandb = bool(config["logging"]["log_wandb"])  
    epochs = config["training"].get("epochs", 10)

    qcs = config["quick_check_settings"]
    do_quick_check = qcs["do_quick_check"]
    quick_check_max_total_batches_per_epoch = qcs["quick_check_max_total_batches_per_epoch"]


    model_gives_target  = config.get("model_gives_target", False)
    dataset_has_labels  = config.get("dataset_has_labels", False)
    print(f"model_gives_target: {model_gives_target}, dataset_has_labels: {dataset_has_labels}")
 
    if not model_gives_target and not dataset_has_labels:
        raise ValueError("❌ Neither the model provides targets nor the dataset has labels. Cannot compute loss.")

    epoch_loss_history = []
    epoch_main_rep_to_inspect = None
    epoch_regularizer_rep_sections_to_inspect = None


    # --------------------------------------------------------------------------
    # right after you declare  epoch_loss_history, epoch_main_rep_sections_to_inspect
    baseline_weights = None
    drift_cfg = config.get("log_detailed_weights", {}).get("drift_metrics", {})
    want_abs  = bool(drift_cfg.get("absolute",   False))
    want_inc  = bool(drift_cfg.get("per_epoch",  True))   # keep old behaviour
    # --------------------------------------------------------------------------
    # scaler = torch.amp.GradScaler('cuda') if (use_amp and device.type=='cuda') else None
    # scaler = torch.amp.GradScaler(enabled=(use_amp and device.type == 'cuda'))
    use_amp_eff, scaler = _init_amp(use_amp, device)

    total_start_time = time.time()
    for epoch in range(start_epoch, epochs):
     
        if set_weight_decay_for_epoch is not None:
            set_weight_decay_for_epoch(epoch)
        
        print(f"Epoch {epoch+1}/{epochs}")

            # Debug: print group-wise WD values
        wd_vals = [g["weight_decay"] for g in optimizer.param_groups if g.get("apply_wd", False)]
        print(f"Epoch {epoch:03d} → weight_decay={wd_vals[0]:.6g}" if wd_vals else "No WD groups")

    
        # Process representations after train_one_epoch
        epoch_main_rep_sections_to_inspect_cpu = []
        epoch_regularizer_rep_sections_to_inspect_cpu = []


        # ---------------------------------------------------------------- baseline
        if want_abs and baseline_weights is None:                                         # epoch 0
            baseline_weights = snapshot_epoch_weights(
                model=model,
                epoch=0,                       # label file with 0000 for clarity
                weights_dir=config["paths"]["weights_dir"],
                log_prefix=config["log_prefix"],
                config=config,
                ddp=ddp,
            )
        # else: we already have a baseline → reuse it for absolute drift
        # --------------------------------------------------------------------------


        # Capture encoder weights before training
        module_monitoring_cfg = config.get("module_monitoring", {})
        tracked_modules = [name for name, flags in module_monitoring_cfg.items()
                           if flags.get("track_module_change", 0)]


        # --- per-epoch init params (only if we still want incremental drift) --
        model_initial_params = (
            get_model_params(                     # old behaviour
                model,
                name_filters=get_tracked_module_names(config),
                clone=True,
            ) if want_inc else baseline_weights   # re-use baseline if not wanted
        )



        # ---------- detailed weight logging AT START of epoch ---------------
      
        log_detailed_weights(                #   CALL HERE
            model=model,
            init_params=baseline_weights if want_abs else model_initial_params,
            epoch=epoch,
            cfg=config,
            ddp=ddp,
        )
        
        # --------------------------------------------------------------------

        train_epoch_avg_total_loss, train_epoch_avg_loss_dict, epoch_main_rep_to_inspect_cpu, epoch_regularizer_rep_sections_to_inspect, epoch_grad_metrics, epoch_input_sample_0, epoch_first_batch, epoch_first_batch_labels = train_one_epoch(
        model,
        train_loader,
        optimizer,
        loss_fn,
        loss_type,
        has_mask,
        log_wandb,
        do_quick_check,
        quick_check_max_total_batches_per_epoch,
        model_gives_target,
        dataset_has_labels,
        model_args,
        config,
        epoch,
        device,
        scaler,
        ddp,
        local_rank,
        use_amp_eff,
        )

        # ----------------------------------------------------------
        

        # if epoch_main_rep_to_inspect is not None:
        #     N, D, H, W =  epoch_main_rep_to_inspect.shape
        #     print(f"\n\n *** [rep] batch={N}, Dim={D}, HxW={H}x{W}, H*W={H*W}")


        
        epoch_main_rep_sections_to_inspect_cpu, epoch_regularizer_rep_sections_to_inspect_cpu = prepare_rep_sections(
        epoch_main_rep_to_inspect_cpu,
        epoch_regularizer_rep_sections_to_inspect,
        config,
    )
        
        # ----------------------------------------------------------

        if scheduler:
            scheduler.step()

       

        train_sample_images, train_sample_reps, train_sample_outputs,train_sample_targets = get_sample_based_outputs(model, train_sample_loader, config, device)
        val_sample_images, val_sample_reps, val_sample_outputs, val_sample_targets = get_sample_based_outputs(model, val_sample_loader, config, device)    



        val_epoch_avg_loss, val_epoch_avg_loss_dict = validate_one_epoch(
            model,
            val_loader,
            loss_fn,
            loss_type,
            has_mask,                                  
            do_quick_check,
            quick_check_max_total_batches_per_epoch,
            model_gives_target,
            dataset_has_labels,    
            config,
            epoch,
            device,
            use_amp=use_amp,                                  
        )

        loss_dict = build_epoch_loss_log(
            train_loss_dict=train_epoch_avg_loss_dict,
            val_loss_dict=val_epoch_avg_loss_dict,
            lr=scheduler.get_last_lr()[0] if scheduler else None,
        )

        log_and_record_dict(
        log_dict=loss_dict,
        prefix="01_1_losses",
        config=config,
        epoch=epoch,
        log_wandb=log_wandb,
        )
        epoch_loss_history.append({k: safe_round(v, 4) for k, v in loss_dict.items()})

        
        if is_main_process(ddp, local_rank):
   
            log_epoch_results(
                model=model,
                model_initial_params=model_initial_params,
                model_args=model_args,
                config=config,
                input_sample_0 = epoch_input_sample_0,
                first_batch = epoch_first_batch, 
                first_batch_labels = epoch_first_batch_labels,
                main_rep=epoch_main_rep_to_inspect_cpu,
                main_rep_sections=epoch_main_rep_sections_to_inspect_cpu, # make this a flexible dict of reps to inspect, it can be one type of reps or more
                regularizer_rep_sections=epoch_regularizer_rep_sections_to_inspect_cpu,
                epoch=epoch,
                log_wandb=log_wandb,
                ddp=ddp,
                grad_metrics=epoch_grad_metrics, 
                train_sample_images = train_sample_images,         
                train_sample_reps = train_sample_reps,  
                train_sample_outputs = train_sample_outputs,
                train_sample_targets = train_sample_targets,
                val_sample_images = val_sample_images,         
                val_sample_reps = val_sample_reps,  
                val_sample_outputs = val_sample_outputs,
                val_sample_targets = val_sample_targets,
            )

            if want_abs and baseline_weights:
                for module_name, init_tensors in baseline_weights.items():
                    log_model_param_change(
                        model=model,
                        initial_params=init_tensors,
                        name_contains=module_name,
                        config=config,
                        epoch=epoch,
                        log_wandb=log_wandb,
                        prefix="param_change_abs",    # distinguish in W&B
                    )

            checkpoint_epoch(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                checkpoint_dir=checkpoint_dir,
                log_prefix=log_prefix,
            )
  
    # Save metrics as JSON
    metrics_json_path = config["paths"]["metrics_json"]
    with open(metrics_json_path, "w") as f:
        json.dump(epoch_loss_history, f, indent=2)

    finalize_wandb_if_activated(log_wandb)
    total_elapsed = get_elapsed_time(total_start_time, time.time())
    print(f"🏁 Training completed in {total_elapsed} (for {epochs - start_epoch} epochs)")

    


# In[ ]:




