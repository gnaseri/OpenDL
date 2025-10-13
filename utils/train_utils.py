#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import math
import torch
import torch.nn as nn
from torch.optim import AdamW, Adam, SGD, RMSprop, Adagrad, Adadelta
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

# ---- helpers ---------------------------------------------------------------

_NORM_TYPES = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
    nn.LayerNorm, nn.LocalResponseNorm
)

def _wants_no_decay(module_name: str, mod: nn.Module, pname: str, p: torch.Tensor) -> bool:
    """Biases and all normalization weights are no_decay."""
    if pname.endswith(".bias"):
        return True
    # If parameter belongs to a norm layer, don't decay it
    return isinstance(mod, _NORM_TYPES)

def _is_encoder_param(param_name: str) -> bool:
    """Treat anything starting with 'encoder' after stripping DDP prefix as encoder."""
    n = param_name.lower()
    if n.startswith("module."):
        n = n[len("module."):]
    first = n.split(".", 1)[0]
    return first.startswith("encoder")

def make_param_groups(model: nn.Module, base_lr: float, enc_mult: float, wd_target: float):
    """
    Four groups:
      - other_decay, other_no_decay
      - encoder_decay, encoder_no_decay  (encoder gets LR * enc_mult)
    """
    other_decay, other_no_decay, enc_decay, enc_no_decay = [], [], [], []

    # Walk modules to decide no_decay (norms) robustly
    for mod_name, mod in model.named_modules():
        for pname, p in getattr(mod, 'named_parameters', lambda **kw: [])(recurse=False):
            if not p.requires_grad:
                continue
            full_name = f"{mod_name}.{pname}" if mod_name else pname
            is_no_decay = _wants_no_decay(mod_name, mod, full_name, p)
            is_enc = _is_encoder_param(full_name)

            if is_enc:
                (enc_no_decay if is_no_decay else enc_decay).append(p)
            else:
                (other_no_decay if is_no_decay else other_decay).append(p)

    groups = []
    if other_decay:
        groups.append({"params": other_decay, "lr": base_lr,          "weight_decay": wd_target, "apply_wd": True,  "name": "other_decay"})
    if other_no_decay:
        groups.append({"params": other_no_decay, "lr": base_lr,       "weight_decay": 0.0,       "apply_wd": False, "name": "other_no_decay"})
    if enc_decay:
        groups.append({"params": enc_decay, "lr": base_lr*enc_mult,   "weight_decay": wd_target, "apply_wd": True,  "name": "enc_decay"})
    if enc_no_decay:
        groups.append({"params": enc_no_decay, "lr": base_lr*enc_mult,"weight_decay": 0.0,       "apply_wd": False, "name": "enc_no_decay"})

    if not groups:  # extreme edge case
        groups = [{"params": [p for p in model.parameters() if p.requires_grad],
                   "lr": base_lr, "weight_decay": wd_target, "apply_wd": True, "name": "all_decay"}]

    return groups

def setup_optimizer_scheduler(model, config, batch_size, epochs):
    opt_cfg = config.get("optimizer", {})
    sch_cfg = config.get("scheduler", {})

    # --- LR scaling ---
    base_lr = float(opt_cfg.get("base_lr", 4e-4))
    if bool(opt_cfg.get("scale_lr_with_batch_size", True)):
        lr_base = float(opt_cfg.get("lr_scaling_base_batch_size", 256))
        lr = base_lr * batch_size / lr_base
    else:
        lr = base_lr

    enc_mult = float(opt_cfg.get("enc_lr_multiplied_by", 1.0))

    # --- WD schedule config ---
    wd_start = float(opt_cfg.get("weight_decay", 0.0))      # initial WD (often 0.0)
    wd_max   = float(opt_cfg.get("wd_max", 1e-4))           # target WD
    wd_sched = (opt_cfg.get("wd_schedule", "cosine") or "cosine").lower()
    wd_warm_frac = float(opt_cfg.get("wd_warmup_frac", 0.3))
    warm_epochs = max(1, int(wd_warm_frac * epochs))

    # --- Build param groups with WD placeholder ---
    param_groups = make_param_groups(model, lr, enc_mult, wd_start)

    # --- Select optimizer (pass through known hyperparams) ---
    opt_type = (opt_cfg.get("type", "adamw") or "adamw").lower()
    betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
    eps   = float(opt_cfg.get("eps", 1e-8))
    momentum = float(opt_cfg.get("momentum", 0.9))
    nesterov = bool(opt_cfg.get("nesterov", False))
    alpha = float(opt_cfg.get("alpha", 0.99))          # for RMSprop
    centered = bool(opt_cfg.get("centered", False))    # for RMSprop
    lr_decay = float(opt_cfg.get("lr_decay", 0.0))     # for Adagrad
    rho = float(opt_cfg.get("rho", 0.9))               # for Adadelta

    if opt_type == "adamw":
        optimizer = AdamW(param_groups, lr=lr, betas=betas, eps=eps)
    elif opt_type == "adam":
        optimizer = Adam(param_groups, lr=lr, betas=betas, eps=eps)
    elif opt_type == "sgd":
        optimizer = SGD(param_groups, lr=lr, momentum=momentum, nesterov=nesterov)
    elif opt_type == "rmsprop":
        optimizer = RMSprop(param_groups, lr=lr, alpha=alpha, momentum=momentum, centered=centered, eps=eps)
    elif opt_type == "adagrad":
        optimizer = Adagrad(param_groups, lr=lr, lr_decay=lr_decay, eps=eps)
    elif opt_type == "adadelta":
        optimizer = Adadelta(param_groups, lr=lr, rho=rho, eps=eps)
    else:
        raise ValueError(f"Unsupported optimizer type: {opt_type}")

    # --- LR scheduler (kept as-is, but returns use_warmup) ---
    scheduler_type = (sch_cfg.get("type", "cosine") or "cosine").lower()
    use_warmup = bool(config.get("training", {}).get("use_warmup", True))
    warmup_epochs = max(0, int(0.1 * epochs))
    scheduler = None

    if scheduler_type != "none":
        if scheduler_type == "cosine":
            if use_warmup and warmup_epochs > 0:
                warmup = LinearLR(optimizer, start_factor=1e-4, end_factor=1.0, total_iters=warmup_epochs)
                cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
                scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
            else:
                scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        elif scheduler_type == "steplr":
            step_size = int(sch_cfg.get("step_size", 1))
            gamma = float(sch_cfg.get("gamma", 0.9))
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

    # --- WD ramp (0→wd_max over first warm fraction) ---
    def wd_at_epoch(ep: int) -> float:
        t = min(max(ep, 0), warm_epochs) / warm_epochs
        if wd_sched == "linear":
            return wd_start + t * (wd_max - wd_start)
        # cosine
        return wd_start + (wd_max - wd_start) * 0.5 * (1.0 - math.cos(math.pi * t))

    def set_weight_decay_for_epoch(epoch: int):
        wd = wd_at_epoch(epoch)
        for g in optimizer.param_groups:
            if g.get("apply_wd", False):
                g["weight_decay"] = wd

    return optimizer, scheduler, lr, set_weight_decay_for_epoch, use_warmup


# In[ ]:




