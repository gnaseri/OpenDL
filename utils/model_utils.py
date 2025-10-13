#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# utils/model_utils.py

import torch
import torch.nn as nn        
from models.model_builder import build_model
from utils.misc import safe_round
import os
from collections import OrderedDict
from typing import Iterable, Tuple, Optional, Union, Type

_ModuleT = Type[nn.Module]

# central map with a few handy aliases
_NAME2CLS = {
    "conv1d": nn.Conv1d,
    "conv2d": nn.Conv2d,
    "conv3d": nn.Conv3d,
    "convtranspose1d": nn.ConvTranspose1d,
    "convtranspose2d": nn.ConvTranspose2d,
    "convtranspose3d": nn.ConvTranspose3d,
    "linear": nn.Linear,
    # aliases
    "nn.conv1d": nn.Conv1d,
    "nn.conv2d": nn.Conv2d,
    "nn.conv3d": nn.Conv3d,
    "nn.convtranspose1d": nn.ConvTranspose1d,
    "nn.convtranspose2d": nn.ConvTranspose2d,
    "nn.convtranspose3d": nn.ConvTranspose3d,
    "nn.linear": nn.Linear,
}

def _coerce_to_class(x: Union[str, _ModuleT]) -> Optional[_ModuleT]:
    """Return an nn.Module subclass or None if x is unrecognized."""
    if isinstance(x, type) and issubclass(x, nn.Module):
        return x
    if isinstance(x, str):
        key = x.replace(".", "").lower() if x.startswith("nn.") else x.lower()
        return _NAME2CLS.get(key)
    return None

def get_monitorable_module_types(config: Optional[dict]) -> Tuple[_ModuleT, ...]:
    default = ["Conv1d", "Conv2d", "Conv3d", "ConvTranspose2d", "Linear"]
    items: Iterable[Union[str, _ModuleT]] = (config or {}).get("monitorable_module_types", default)

    seen = OrderedDict()  # preserves order, dedup keys
    unknown = []

    for it in items:
        cls = _coerce_to_class(it)
        if cls is None:
            unknown.append(str(it))
            continue
        seen[cls] = True

    if unknown:
        print(f"⚠️ Unknown monitorable module types ignored: {', '.join(unknown)}")

    return tuple(seen.keys())



def setup_model(model_cfg, dataset_cfg, device):
    model = build_model(model_cfg, dataset_cfg).to(device)
    has_mask = False

    # Ensures no masked kernel reactivates due to reinitialization
    if hasattr(model, "apply_mask"):
        model.apply_mask()
        has_mask = True

    print(f"🧠 Model class used: {model.__class__.__name__}")
    print(f"Model uses masked kernels: {has_mask}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters: {total_params:,}")
    return model, has_mask


def get_tracked_module_names(config):
    module_metrics_cfg = config.get("module_metrics", {})
    return [name for name, flags in module_metrics_cfg.items() if flags.get("track_module_change", 0)]


def get_model_params(model, name_filters, config=None, clone=False):
    config = config or {}
    if isinstance(name_filters, str):
        name_filters = [name_filters]

    module_types = tuple(get_monitorable_module_types(config))
    module_params = {}
    for name, module in model.named_modules():
        if any(f in name for f in name_filters) and isinstance(module, module_types):
            module_params[name] = {
                "weight": module.weight.detach().clone() if clone else module.weight.detach(),
                "bias": module.bias.detach().clone() if module.bias is not None and clone else module.bias.detach() if module.bias is not None else None,
            }
    return module_params


def compute_module_metrics(model, name_contains: str, metrics: list, config: dict = None, prev_params: dict = None, eps: float = 1e-12):

    """
    Collects weight / grad statistics from any module whose name *contains*
    `name_contains`. If that match is an nn.Sequential container, the helper
    descends one level to its children so you pick up the actual Conv/Linear
    layers.
    """

    import re
    from fnmatch import fnmatch
    
    def _name_matches(name: str, pattern) -> bool:
        # pattern can be: str substring, glob, regex, or list/tuple of any of those
        if pattern in (None, "", "*"): 
            return True
        if isinstance(pattern, (list, tuple)):
            return any(_name_matches(name, p) for p in pattern)
        if isinstance(pattern, re.Pattern):
            return bool(pattern.search(name))
        # try glob first, then substring
        return fnmatch(name, str(pattern)) or (str(pattern) in name)
    
    def _iter_target_modules_any_depth(model, name_contains, module_types):
        for full_name, mod in model.named_modules():
            if isinstance(mod, module_types) and _name_matches(full_name, name_contains):
                yield full_name, mod
    
   
    results = {}
    seen = set()
    module_types = tuple(get_monitorable_module_types(config))  
    # _iter_target_modules already filters by type, so the next isinstance check
    # is redundant—but harmless if you keep it.
    for name, module in _iter_target_modules_any_depth(model, name_contains, module_types):
        if id(module) in seen:
            continue
        seen.add(id(module))
        
        for metric in metrics:
            try:
                if metric == "weight_grad_norm" and module.weight.grad is not None:
                    results[f"{name}/weight_grad_norm"] = module.weight.grad.norm().item()

                elif metric == "bias_grad_norm" and module.bias is not None and module.bias.grad is not None:
                    results[f"{name}/bias_grad_norm"] = module.bias.grad.norm().item()

                elif metric == "weight_norm":
                    results[f"{name}/weight_norm"] = module.weight.norm().item()

                elif metric == "bias_norm" and module.bias is not None:
                    results[f"{name}/bias_norm"] = module.bias.norm().item()

                elif metric == "weight_mean":
                    results[f"{name}/weight_mean"] = module.weight.mean().item()

                elif metric == "bias_mean" and module.bias is not None:
                    results[f"{name}/bias_mean"] = module.bias.mean().item()

                elif metric == "weight_std":
                    results[f"{name}/weight_std"] = module.weight.std().item()

                elif metric == "bias_std" and module.bias is not None:
                    results[f"{name}/bias_std"] = module.bias.std().item()

                elif metric == "weight_grad_mean" and module.weight.grad is not None:
                    results[f"{name}/weight_grad_mean"] = module.weight.grad.mean().item()

                elif metric == "weight_grad_std" and module.weight.grad is not None:
                    results[f"{name}/weight_grad_std"] = module.weight.grad.std().item()

                elif metric == "num_parameters":
                    total = module.weight.numel() + (module.bias.numel() if module.bias is not None else 0)
                    results[f"{name}/num_parameters"] = total

                elif metric == "sparsity":
                    sparsity = (module.weight == 0).float().mean().item()
                    results[f"{name}/sparsity"] = sparsity

                
                elif metric == "weight_update_ratio" and prev_params is not None:
                    if name in prev_params and hasattr(module, "weight") and module.weight is not None:
                        w_now  = module.weight.detach()
                        w_prev = prev_params[name]["weight"]
                        # ||ΔW|| / (||W|| + eps)
                        ratio = (w_now - w_prev).norm().div(w_now.norm() + eps).item()
                        results[f"{name}/weight_update_ratio"] = ratio

                elif metric == "bias_update_ratio" and prev_params is not None:
                    if name in prev_params and module.bias is not None:
                        b_now  = module.bias.detach()
                        b_prev = prev_params[name]["bias"]
                        ratio = (b_now - b_prev).norm().div(b_now.norm() + eps).item()
                        results[f"{name}/bias_update_ratio"] = ratio
            

            except Exception:            # silently skip layers that lack an attribute
                continue

    return results



