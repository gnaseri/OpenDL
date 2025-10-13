# representations_utils.py

"""
Utilities for reshaping and analyzing learned representations,
including unrolling, sectioning, covariance computation, and metrics
like participation ratio and entropy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from contextlib import contextmanager
from typing import Optional

@contextmanager
def eval_no_grad(model):
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)

def _layer_ok(name, track_filters):
    if not track_filters: 
        return True
    return any(f in name for f in track_filters)

def _sat_rate(x, kind="relu", sat_eps=0.05):
    if kind == "relu":
        return (x <= 0).float().mean().item()
    if kind == "sigmoid":
        return ((x <= sat_eps) | (x >= 1 - sat_eps)).float().mean().item()
    if kind == "tanh":
        return ((x <= -1 + sat_eps) | (x >= 1 - sat_eps)).float().mean().item()
    # generic: near-constant?
    return (x.abs() < 1e-6).float().mean().item()

def infer_act_kind(module):
    if isinstance(module, nn.ReLU):    return "relu"
    if isinstance(module, nn.Sigmoid): return "sigmoid"
    if isinstance(module, nn.Tanh):    return "tanh"
    # GELU/SiLU: treat as ReLU-like for “deadness” proxy = near-zero
    if isinstance(module, (nn.GELU, nn.SiLU, nn.Mish)): return "relu"
    return "generic"

def collect_activation_metrics(model, batch, cfg):
    act_cfg = (cfg or {}).get("activation_metrics", {})
    if not act_cfg or not act_cfg.get("enabled", 0):
        return {}

    track_filters = act_cfg.get("track_layers", [])
    sat_eps = float(act_cfg.get("sat_eps", 0.05))

    acts = {}
    handles = []

    def hook(name):
        def _fn(_, __, out):
            x = out.detach()
            if x.numel() == 0: return
            # flatten batch and spatial dims
            dims = list(range(x.ndim))
            if x.ndim >= 2:
                reduce_dims = [d for d in dims if d != 1]  # keep channel dim
                x_flat = x.mean(dim=reduce_dims, keepdim=False)  # [C]
            else:
                x_flat = x.view(-1)
            acts[name] = {
                "mean":  x_flat.mean().item(),
                "std":   x_flat.std(unbiased=False).item(),
                # saturation/deadness proxy at activation module granularity
            }
        return _fn

    # register on activation modules and also after conv/linear outputs
    for name, module in model.named_modules():
        if not _layer_ok(name, track_filters): 
            continue
        if isinstance(module, (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.GELU, nn.SiLU, nn.Mish)):
            handles.append(module.register_forward_hook(hook(f"{name}/act")))
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d, nn.Linear)):
            handles.append(module.register_forward_hook(hook(f"{name}/preact")))

    # run one forward pass on a small batch (images)
    with eval_no_grad(model):
        _ = model(batch)

    # add saturation metrics for activations (if present)
    for key in list(acts.keys()):
        if key.endswith("/act"):
            name = key
            # best-effort kind from module name suffix
            kind = "relu" if "relu" in name.lower() else ("sigmoid" if "sigmoid" in name.lower() else ("tanh" if "tanh" in name.lower() else "relu"))
            # we did not keep raw tensors, so we can’t recompute saturated exactly here.
            # If you want exact rates, store a tiny sample inside the hook or add a second hook variant.
            # As a lightweight proxy, report mean/std already captured.
            # (Optional) extend: keep a small running buffer per key to compute dead/sat rate precisely.
        # else: preact entries already captured mean/std

    for h in handles:
        h.remove()

    # flatten keys for wandb
    flat = {}
    for k, v in acts.items():
        for m, val in v.items():
            flat[f"{k}/{m}"] = val
    return flat


def _infer_section_size(rep_4d: torch.Tensor, mode: str, fixed_size: Optional[int]):# only for image inputs
    assert rep_4d.ndim == 4, f"Expected [N,D,H,W], got {tuple(rep_4d.shape)}"
    N, D, H, W = rep_4d.shape
    if mode == "per_sample":
        return H * W
    if mode == "per_position":
        return N
    if mode == "whole_batch":
        return N * H * W
    if mode == "fixed":
        if fixed_size is None:
            raise ValueError("main_rep_section_mode='fixed' but main_rep_section_size is None")
        return int(fixed_size)
    # default fallback
    return H * W



def prepare_rep_sections(main_rep_tensor, reg_sections_list, config):
    main_sections_cpu = []
    reg_sections_cpu  = []

    with torch.no_grad():
        # regularizer sections already come split from vicreg_loss → just detach+cpu
        if reg_sections_list is not None:
            reg_sections_cpu = [s.detach().cpu() for s in reg_sections_list]

        if main_rep_tensor is not None:
            rep = main_rep_tensor.detach()  # [N,D,H,W]

            unroll_method = config.get("main_rep_unroll_method", "all_random")
            section_mode  = config.get("main_rep_section_mode", "per_sample")
            fixed_main_rep_section_size    = config.get("main_rep_section_size", None)

            # compute section size from actual tensor
            section_size = _infer_section_size(rep, section_mode, fixed_main_rep_section_size)

            rep_unrolled = unroll_rep(rep, unroll_method)  # [N*H*W, D]

            num_rows = rep_unrolled.shape[0]
            if num_rows % section_size != 0:
                # smart fallback: snap to the nearest valid choice
                N, D, H, W = rep.shape
                candidates = [H*W, N, N*H*W]
                best = next((c for c in candidates if num_rows % c == 0), None)
                msg = (f"[rep] section_size={section_size} doesn't divide {num_rows}. "
                       f"Falling back to {best} (from candidates H*W={H*W}, N={N}, N*H*W={N*H*W}).")
                print(msg)
                section_size = best if best is not None else num_rows  # last resort

            split = split_rep_into_sections(rep_unrolled, section_size)
            main_sections_cpu = [sec.detach().cpu() for sec in split]

    return main_sections_cpu, reg_sections_cpu


def prepare_rep_sections_old(main_rep_tensor, reg_sections_list, config):
    main_sections_cpu = []
    reg_sections_cpu  = []

    with torch.no_grad():
        # regularizer sections already come split from vicreg_loss → just detach+cpu
        if reg_sections_list is not None:
            reg_sections_cpu = [s.detach().cpu() for s in reg_sections_list]

        if main_rep_tensor is not None:
            rep = main_rep_tensor.detach()                # break graph
            unroll_method = config["main_rep_unroll_method"]
            section_size  = config["main_rep_section_size"]
            unrolled = unroll_rep(rep, unroll_method)
            split    = split_rep_into_sections(unrolled, section_size)
            main_sections_cpu = [sec.detach().cpu() for sec in split]

    return main_sections_cpu, reg_sections_cpu

def unroll_rep(rep: torch.Tensor, rep_unroll_method: str) -> torch.Tensor:
    """
    Unrolls a 4D representation tensor [N, D, H, W] to [N*H*W, D] using the specified method.

    Args:
        rep (Tensor): Representation of shape [N, D, H, W]
        rep_unroll_method (str): Method for unrolling ("position_based", "all_random", or "sample_based")

    Returns:
        Tensor: Unrolled representation of shape [N*H*W, D]
    """
    assert rep.ndim == 4, "Expected 4D tensor [N, D, H, W]"
    N, D, H, W = rep.shape
    
    if rep_unroll_method == "position_based":
        # Unroll by spatial position: across (h, w), then stack [N, D] blocks
        rep_blocks = []
        for h in range(H):
            for w in range(W):
                block = rep[:, :, h, w]  # shape: [N, D]
                rep_blocks.append(block)
        rep_unrolled = torch.cat(rep_blocks, dim=0)  # shape: [N*H*W, D]
        return rep_unrolled

    elif rep_unroll_method == "all_random":
        # Same as position_based, but shuffle the final [N*H*W, D] tensor
        rep_blocks = []
        for h in range(H):
            for w in range(W):
                block = rep[:, :, h, w]  # shape: [N, D]
                rep_blocks.append(block)
        rep_unrolled = torch.cat(rep_blocks, dim=0)  # shape: [N*H*W, D]
        return rep_unrolled[torch.randperm(rep_unrolled.size(0))]

    elif rep_unroll_method == "sample_based":
        # Unroll each sample independently: [D, H, W] -> [H*W, D] per sample
        rep_blocks = []
        for n in range(N):
            block = rep[n]  # shape: [D, H, W]
            block = block.permute(1, 2, 0).reshape(H * W, D)  # [H, W, D] → [H*W, D]
            rep_blocks.append(block)
        rep_unrolled = torch.cat(rep_blocks, dim=0)  # shape: [N*H*W, D]

        return rep_unrolled

    else:
        raise ValueError(f"Unsupported rep_unroll_method: {rep_unroll_method}")
     

def split_rep_into_sections(rep_unrolled: torch.Tensor, rep_section_size: int) -> list[torch.Tensor]:
    """
    Splits rep_unrolled into a list of non-overlapping rep_sections.

    Args:
        rep_unrolled: Tensor of shape [N, D]
        rep_section_size: Number of rows per rep_section

    Returns:
        List of Tensors, each of shape [rep_section_size, D]
    """
    num_rows = rep_unrolled.shape[0]
    assert num_rows % rep_section_size == 0, f"rep_unrolled.shape[0]={num_rows} is not divisible by rep_section_size={rep_section_size}"

    return [rep_unrolled[i * rep_section_size : (i + 1) * rep_section_size, :] 
            for i in range(num_rows // rep_section_size)]


def compute_rep_sections_stds(rep_sections: list[torch.Tensor], eps: float = 1e-12) -> list[torch.Tensor]:
    """
    Computes per-dimension std for each rep_section.

    Args:
        rep_sections: List of Tensors of shape [rep_section_size, D]

    Returns:
        List of Tensors of shape [D] — std per dimension per rep_section
    """
    return [torch.sqrt(rep_section.var(dim=0, unbiased=False) + eps) for rep_section in rep_sections]


def compute_rep_sections_covs(rep_sections: list[torch.Tensor]) -> list[torch.Tensor]:
    """
    Computes covariance matrix for each rep_section.

    Args:
        rep_sections: List of Tensors of shape [rep_section_size, D]

    Returns:
        List of Tensors of shape [D, D] — covariance matrix per rep_section
    """
    rep_section_covs = []
    for rep_section in rep_sections:
        rep_section_centered = rep_section - rep_section.mean(dim=0)
        cov = (rep_section_centered.T @ rep_section_centered) / (rep_section.shape[0] - 1)
        rep_section_covs.append(cov)
    return rep_section_covs

def compute_participation_ratio_from_cov(cov: torch.Tensor, eps: float = 1e-12) -> float:
    # An estimate of the effective dimensionality of your representations. 
    # Tells you how many dimensions effectively contribute to variance.
    # Ranges from 1 (fully collapsed) to D (full usage)
    eigvals = torch.linalg.eigvalsh(cov)
    eigvals = torch.clamp(eigvals, min=0)

    num = eigvals.sum().pow(2)
    denom = eigvals.pow(2).sum() + eps
    return (num / denom).item()


def compute_rep_sections_avg_raw_and_norm_std(rep_sections: list[torch.Tensor], eps: float = 1e-12) -> tuple[float, float]:
    """
    Computes the mean of std across feature dimensions before and after normalization,
    averaged across all representation sections.

    Args:
        rep_sections: List of Tensors of shape [section_size, D]
        eps: Numerical stability term

    Returns:
        Tuple of floats:
            - Average raw mean std per section
            - Average normalized mean std per section
    """
    raw_std_means = []
    norm_std_means = []

    for section in rep_sections:
        # Raw std: mean over feature dims
        raw_std = torch.sqrt(section.var(dim=0, unbiased=False) + eps)
        raw_std_means.append(raw_std.mean().item())

        # Normalize each row in the section
        section_normed = torch.nn.functional.normalize(section, dim=1)
        norm_std = section_normed.std(dim=0)
        norm_std_means.append(norm_std.mean().item())

    avg_raw_std = sum(raw_std_means) / len(raw_std_means)
    avg_norm_std = sum(norm_std_means) / len(norm_std_means)

    return avg_raw_std, avg_norm_std

def compute_rep_sections_avg_std_ratio(rep_section_stds: list[torch.Tensor], eps: float = 1e-12) -> float:
    ratios = [(std.max() / (std.min() + eps)).item() for std in rep_section_stds]
    return sum(ratios) / len(ratios)

def compute_rep_sections_avg_participation_ratio(rep_section_covs: list[torch.Tensor], eps: float = 1e-12) -> float:
    prs = [compute_participation_ratio_from_cov(cov, eps) for cov in rep_section_covs]
    return sum(prs) / len(prs)

def compute_rep_sections_avg_entropy(rep_section_covs: list[torch.Tensor], eps: float = 1e-12) -> float:
    entropies = [compute_entropy_of_eigenvalues_from_cov(cov, eps) for cov in rep_section_covs]
    return sum(entropies) / len(entropies)


def compute_rep_metrics(rep_sections: list[torch.Tensor], inspection_keys: list[str]) -> dict[str, float]:
    """
    Computes inspection metrics based on the requested keys using functions defined in this file.

    Args:
        rep_sections: List of Tensors of shape [section_size, D]
        inspection_keys: List of metric names to compute (e.g., from config["models"][...]["args"]["inspection_keys"])

    Returns:
        Dictionary mapping each requested key to its computed float value
    """
    
    if not rep_sections:
        raise ValueError("rep_sections is empty. Cannot compute inspection metrics.")
        
    # # 🔧 make sure we're in float32
    # rep_sections = [sec.to(torch.float32) for sec in rep_sections]
    results = {}
    rep_num_features = rep_sections[0].shape[1] if len(rep_sections) > 0 else None


    if any(key in inspection_keys for key in (
        "rep_sections_avg_raw_std", 
        "rep_sections_avg_norm_std", 
        "rep_sections_avg_collapse_score"
    )):
        avg_raw_std, avg_norm_std = compute_rep_sections_avg_raw_and_norm_std(rep_sections)
        if "rep_sections_avg_raw_std" in inspection_keys:
            results["rep_sections_avg_raw_std"] = avg_raw_std
        if "rep_sections_avg_norm_std" in inspection_keys:
            results["rep_sections_avg_norm_std"] = avg_norm_std
        if "rep_sections_avg_collapse_score" in inspection_keys and rep_num_features:
            collapse_score = max(0.0, 1 - math.sqrt(rep_num_features) * avg_norm_std)
            results["rep_sections_avg_collapse_score"] = collapse_score

    if any(key in inspection_keys for key in (
        "rep_sections_avg_std_ratio",
    )):
        rep_section_stds = compute_rep_sections_stds(rep_sections)
        if "rep_sections_avg_std_ratio" in inspection_keys:
            std_ratio = compute_rep_sections_avg_std_ratio(rep_section_stds)
            results["rep_sections_avg_std_ratio"] = std_ratio

    if any(key in inspection_keys for key in (
        "rep_sections_avg_entropy",
        "rep_sections_avg_participation_ratio"
    )):
        rep_section_covs = compute_rep_sections_covs(rep_sections)
        if "rep_sections_avg_entropy" in inspection_keys:
            entropy = compute_rep_sections_avg_entropy(rep_section_covs)
            results["rep_sections_avg_entropy"] = entropy
        if "rep_sections_avg_participation_ratio" in inspection_keys:
            pr = compute_rep_sections_avg_participation_ratio(rep_section_covs)
            results["rep_sections_avg_participation_ratio"] = pr

    return results

    
def compute_entropy_of_eigenvalues_from_cov(cov: torch.Tensor, eps: float = 1e-12) -> float:
    eigvals = torch.linalg.eigvalsh(cov)
    eigvals = torch.clamp(eigvals, min=0)

    total = eigvals.sum()
    if total < eps:
        return 0.0

    probs = eigvals / total
    entropy = -torch.sum(probs * torch.log(probs + eps))
    return entropy.item()






