#!/usr/bin/env python
# coding: utf-8

# utils/kernels_utils.py

import torch
import torch.nn as nn
import pandas as pd
from typing import Optional, Tuple, Dict
from typing import Union
import math
from utils.model_utils import get_monitorable_module_types  
from torchvision.utils import make_grid

def kernels_to_grid(module: nn.Module):
    with torch.no_grad():
        w = module.weight.detach().clone()  # [*, *, kH, kW]
        # Handle ConvTranspose2d layout difference
        if isinstance(module, nn.ConvTranspose2d):
            # make it look like Conv2d: [out_ch_equiv, in_ch_equiv, kH, kW]
            w = w.permute(1, 0, 2, 3).contiguous()

        # Now w is [K, C_in, kH, kW] conceptually (K = number of “filters” we’ll tile)
        K, Cin, kH, kW = w.shape

        # Choose one input channel for visualization (or average)
        if Cin > 1:
            w = w[:, 0:1, :, :]  # [K, 1, kH, kW]
        else:
            w = w  # already [K, 1, kH, kW]

        # Build a roughly square grid
        nrow = int(math.ceil(math.sqrt(K)))
        grid = make_grid(w, nrow=nrow, padding=1, normalize=True, scale_each=True)  # [1, H, W] float [0,1]

        # Convert to uint8 image buffer for PIL
        grid = (grid * 255).clamp(0, 255).to(torch.uint8)  # [1, H, W] uint8

        # Return as H×W or H×W×C
        if grid.shape[0] == 1:
            grid_np = grid[0].cpu().numpy()  # H×W (grayscale)
        else:
            grid_np = grid.permute(1, 2, 0).cpu().numpy()  # H×W×C
        return grid_np

def _randmat_cond_baseline(m: int, n: int, eps: float = 1e-12) -> float:
    """Marchenko–Pastur bound for i.i.d. Gaussian m×n: (√m+√n)/(√|m−n|+eps)."""
    a, b = math.sqrt(max(1, m)), math.sqrt(max(1, n))
    return (a + b) / (abs(a - b) + eps)


def _fft_amp_shift(x):
    # x: [..., H, W]
    X = torch.fft.fft2(x, norm="ortho")
    X = torch.fft.fftshift(X, dim=(-2, -1))
    return X.abs()

def _make_polar_grids(H, W, device):
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device),
        torch.linspace(-1, 1, W, device=device),
        indexing="ij"
    )
    r = torch.sqrt(xx**2 + yy**2)
    r = r / (r.max() + 1e-12)         # normalize radius to [0,1]
    theta = torch.atan2(yy, xx)       # [-pi, pi]
    return r, theta

@torch.no_grad()
def check_center_mask(model: torch.nn.Module,
                      verbose: bool = True,
                      tag: str = "") -> Union[bool, None]:
    """
    Quick sanity‑check that the centre‑hole mask on `predictor_layer_1`
    is still **exactly zero** while the rim keeps non‑zero weights.

    Returns
    -------
    bool
        • True  – mask appears correct  
        • False – non‑zero weights found inside the hole  
        • None  – model has no mask / predictor_layer_1
    """
    pfx = f"{tag}: " if tag else ""          # --- new line ---

    # ---------- early‑exit tests ------------------------------------------------
    if not (hasattr(model, "predictor_layer_1") and hasattr(model, "weight_mask")):
        if verbose:
            print(f"{pfx}ℹ️  No predictor_layer_1 or weight_mask found – nothing to check.")
        return None

    W = model.predictor_layer_1.weight.detach().cpu()
    M = model.weight_mask.detach().cpu()
    k = W.shape[-1]
    msz = getattr(model, "mask_size", "?")

    hole_vals = W[M == 0]
    rim_vals  = W[M == 1]

    hole_abs_mean = hole_vals.abs().mean().item() if hole_vals.numel() else 0.0
    rim_abs_mean  = rim_vals .abs().mean().item() if rim_vals .numel() else 0.0

    if verbose:
        print(f"{pfx}[mask‑check] kernel {k}×{k} | hole {msz}×{msz}")
        print(f"{pfx}  mean |hole| = {hole_abs_mean:.6e}")
        print(f"{pfx}  mean |rim|  = {rim_abs_mean :.6e}")

    ok = hole_abs_mean < 1e-6
    if verbose:
        print(f"{pfx}  ✅  Mask is intact." if ok else f"{pfx}  ❌  Mask leaked – investigate!")

    return ok


def compute_kernel_metrics(model, ddp: bool = False, cfg: Optional[dict] = None) -> Tuple[Dict, pd.DataFrame]:
    inspection_dict = {}
    kernel_stats_df = get_kernel_stats(model.module if ddp else model, cfg=cfg)
    # kernel_stats_df = get_kernel_stats(model.module if ddp else model)
    if "layer" not in kernel_stats_df.columns:
        return {}, kernel_stats_df

    km_cfg   = (cfg or {}).get("kernel_metrics", {})
    kw_flags = km_cfg.get("kernel_wise_metrics", {})     # e.g. l2_norm, variance, energy, mean_abs
    lw_flags = km_cfg.get("layer_wise_metrics", {})      # e.g. rank, effective_rank, normalized_effective_rank, ...

    # -------- Kernel-wise (per output channel) --------
    for _, row in kernel_stats_df.iterrows():
        layer  = row["layer"]
        kernel = row["kernel"]
        kernel_suffix = kernel[len(layer)+1:] if kernel.startswith(layer + "_") else kernel

        if kw_flags.get("variance", 0) and "variance" in row:
            inspection_dict[f"{layer}/{kernel_suffix}/variance"] = row["variance"]
        if kw_flags.get("l2_norm", 0) and "l2_norm" in row:
            inspection_dict[f"{layer}/{kernel_suffix}/l2_norm"] = row["l2_norm"]
        if kw_flags.get("energy", 0) and "energy" in row:
            inspection_dict[f"{layer}/{kernel_suffix}/energy"] = row["energy"]
        if kw_flags.get("mean_abs", 0) and "mean_abs" in row:
            inspection_dict[f"{layer}/{kernel_suffix}/mean_abs"] = row["mean_abs"]

        if kw_flags.get("fft_lowfreq_frac", 0) and "fft_lowfreq_frac" in row:
            inspection_dict[f"{layer}/{kernel_suffix}/fft_lowfreq_frac"] = row["fft_lowfreq_frac"]
        if kw_flags.get("fft_centroid_r", 0) and "fft_centroid_r" in row:
            inspection_dict[f"{layer}/{kernel_suffix}/fft_centroid_r"] = row["fft_centroid_r"]
        if kw_flags.get("fft_orient_max_frac", 0) and "fft_orient_max_frac" in row:
            inspection_dict[f"{layer}/{kernel_suffix}/fft_orient_max_frac"] = row["fft_orient_max_frac"]
        if kw_flags.get("fft_orient_peak_deg", 0) and "fft_orient_peak_deg" in row:
            inspection_dict[f"{layer}/{kernel_suffix}/fft_orient_peak_deg"] = row["fft_orient_peak_deg"]

    # -------- Layer-wise (deduplicate on layer) --------
    layer_df = kernel_stats_df.drop_duplicates(subset="layer")
    for _, row in layer_df.iterrows():
        lname = row["layer"]
        if lw_flags.get("rank", 0) and "rank" in row:
            inspection_dict[f"{lname}/rank"] = row["rank"]
        if lw_flags.get("effective_rank", 0) and "effective_rank" in row:
            # NOTE: if your get_kernel_stats stores the raw value under "effective_rank"
            inspection_dict[f"{lname}/effective_rank"] = row["effective_rank"]
        if lw_flags.get("normalized_effective_rank", 0) and "normalized_effective_rank" in row:
            inspection_dict[f"{lname}/normalized_effective_rank"] = row["normalized_effective_rank"]
        if lw_flags.get("thr_rank", 0) and "thr_rank" in row:
            inspection_dict[f"{lname}/thr_rank"] = row["thr_rank"]
        if lw_flags.get("cond_num", 0) and "cond_num" in row:
            inspection_dict[f"{lname}/cond_num"] = row["cond_num"]
        if lw_flags.get("cond_norm", 0) and "cond_norm" in row:
            inspection_dict[f"{lname}/cond_norm"] = row["cond_norm"]
        if lw_flags.get("log10_cond", 0) and "log10_cond" in row:
            inspection_dict[f"{lname}/log10_cond"] = row["log10_cond"]
        if lw_flags.get("cond_baseline", 0) and "cond_baseline" in row:
            inspection_dict[f"{lname}/cond_baseline"] = row["cond_baseline"]


        if lw_flags.get("mean_cos_sim", 0) and "mean_cos_sim" in row:
            inspection_dict[f"{lname}/mean_cos_sim"] = row["mean_cos_sim"]
        if lw_flags.get("max_cos_sim", 0) and "max_cos_sim" in row:
            inspection_dict[f"{lname}/max_cos_sim"] = row["max_cos_sim"]
        if lw_flags.get("std_cos_sim", 0) and "std_cos_sim" in row:
            inspection_dict[f"{lname}/std_cos_sim"] = row["std_cos_sim"]

        if lw_flags.get("mean_cos_zscore", 0) and "mean_cos_zscore" in row:
            inspection_dict[f"{lname}/mean_cos_zscore"] = row["mean_cos_zscore"]
        if lw_flags.get("std_cos_ratio", 0) and "std_cos_ratio" in row:
            inspection_dict[f"{lname}/std_cos_ratio"]   = row["std_cos_ratio"]
        if lw_flags.get("max_cos_ratio", 0) and "max_cos_ratio" in row:
            inspection_dict[f"{lname}/max_cos_ratio"]   = row["max_cos_ratio"]

        if lw_flags.get("fft_lowfreq_frac_mean", 0) and "fft_lowfreq_frac_mean" in row:
            inspection_dict[f"{lname}/fft_lowfreq_frac_mean"] = row["fft_lowfreq_frac_mean"]
        if lw_flags.get("fft_centroid_r_mean", 0) and "fft_centroid_r_mean" in row:
            inspection_dict[f"{lname}/fft_centroid_r_mean"] = row["fft_centroid_r_mean"]
        if lw_flags.get("fft_orient_max_frac_mean", 0) and "fft_orient_max_frac_mean" in row:
            inspection_dict[f"{lname}/fft_orient_max_frac_mean"] = row["fft_orient_max_frac_mean"]

    return inspection_dict, kernel_stats_df

def get_kernel_stats(model: nn.Module,
                     tol: float = 1e-3,
                     eps: float = 1e-12,
                     cfg: Optional[dict] = None) -> pd.DataFrame:
    
    """
    Collect per-kernel & layer spectral / similarity statistics.
    """
    rows = []
    layerwise = []
    
    km_cfg = (cfg or {}).get("kernel_metrics", {})
    co     = km_cfg.get("cosine_options", {})
    fisher_z   = bool(co.get("fisher_z", False))
    eps = float(co.get("eps", eps))
    tol = float(km_cfg.get("tol", tol))


    module_types = tuple(get_monitorable_module_types(cfg))
    for name, module in model.named_modules():
        if not isinstance(module, module_types):
            continue

        w_orig = module.weight.detach().cpu()

        # --- unify layout so out_ch is first dim for ALL conv/linear types ---
        if isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            # ConvTranspose: [in_c, out_c, ...] -> [out_c, in_c, ...]
            dims = list(range(w_orig.ndim))
            w = w_orig.permute(1, 0, *dims[2:]).contiguous()
        else:
            w = w_orig

        if w.ndim < 2:
            continue

        # ---- generic flattening for spectral/cond/cos metrics ----
        out_ch = w.shape[0]
        feat_dim = int(w[0].numel())         # in_ch * k1 * k2 * k3 (or just in_features)
        flat = w.view(out_ch, feat_dim)      # works for Linear and any Conv{1,2,3}d / ConvTranspose*

        # For convenience, derive in_ch,H,W for FFT (only if 2D)
        in_ch = w.shape[1] if w.ndim >= 2 else 1
        H = w.shape[-2] if w.ndim == 4 else 1
        W = w.shape[-1] if w.ndim == 4 else 1

        # Vector dimension d and number of kernels K (for random-baseline cosine)
        d = max(1, feat_dim)
        K = max(1, out_ch)
        sigma0 = math.sqrt(2.0 / math.pi) / math.sqrt(d)
        m0 = math.sqrt(max(1e-12, 2.0 * math.log(max(2, K)) / d))

        # ---- per-output-kernel summaries (average over input dimensions) ----
        # reshape for a consistent [O, I, ...] view when possible; otherwise fallback
        if w.ndim >= 3:
            flat_ic = w.view(out_ch, in_ch, -1)   # [O, I, HW*{k3?}]
        else:
            flat_ic = flat.view(out_ch, 1, -1)    # Linear/etc → treat as single "input channel"

        energy_avg   = flat_ic.pow(2).sum(-1).mean(1)
        variance_avg = flat_ic.var(-1, unbiased=False).mean(1)
        mean_abs_avg = flat_ic.abs().mean(-1).mean(1)
        l2_avg       = flat_ic.norm(p=2, dim=2).mean(1)

        for i in range(out_ch):
            rows.append({
                "layer":    name,
                "kernel":   f"{name}_K{i}",
                "energy":   float(energy_avg[i]),
                "variance": float(variance_avg[i]),
                "mean_abs": float(mean_abs_avg[i]),
                "l2_norm":  float(l2_avg[i]),
            })

        # ---- spectral stats on flat [out_ch, feat_dim] ----
        s = torch.linalg.svdvals(flat)
        sv_probs = s / (s.sum() + eps)
        effective_rank = torch.exp(-(sv_probs * (sv_probs + eps).log()).sum()).item()
        norm_effective_rank = effective_rank / out_ch
        thr_rank = int((s > tol * s[0]).sum())
        layer_rank = thr_rank
        cond_num = float(s[0] / (s[-1] + eps))

        # shape-aware random-matrix baseline + normalized variants
        m, n = out_ch, feat_dim
        cond_baseline = _randmat_cond_baseline(m, n, eps)
        cond_norm = cond_num / (cond_baseline + eps)
        log10_cond = math.log10(max(cond_num, 1.0 + 1e-12))

        if out_ch > 1:
            norm_flat = torch.nn.functional.normalize(flat, dim=1)
            cos_mat = norm_flat @ norm_flat.T
            mask = ~torch.eye(out_ch, dtype=bool, device=cos_mat.device)
            cos_vals = cos_mat[mask].clamp(-1 + 1e-6, 1 - 1e-6)
            if fisher_z:
                z = 0.5 * torch.log((1 + cos_vals) / (1 - cos_vals))
                mean_cos_sim = torch.tanh(z.mean()).item()
            else:
                mean_cos_sim = cos_vals.mean().item()
            max_cos_sim  = cos_vals.abs().max().item()
            std_cos_sim  = cos_vals.std(unbiased=False).item()
            mean_cos_zscore = mean_cos_sim / (sigma0 + eps)
            std_cos_ratio   = std_cos_sim  / (sigma0 + eps)
            max_cos_ratio   = max_cos_sim  / (m0 + eps)
        else:
            mean_cos_sim = max_cos_sim = std_cos_sim = float('nan')
            mean_cos_zscore = std_cos_ratio = max_cos_ratio = float('nan')

        layer_row = {
            "layer": name,
            "rank": int(layer_rank),
            "effective_rank": effective_rank,
            "normalized_effective_rank": norm_effective_rank,
            "thr_rank": thr_rank,
            "cond_num": cond_num,
            "cond_norm": cond_norm,
            "log10_cond": log10_cond,
            "cond_baseline": cond_baseline,
            "mean_cos_sim": mean_cos_sim,
            "max_cos_sim": max_cos_sim,
            "std_cos_sim": std_cos_sim,
            "mean_cos_zscore": mean_cos_zscore,
            "std_cos_ratio": std_cos_ratio,
            "max_cos_ratio": max_cos_ratio,
        }

        # ---- FFT metrics ONLY for 2D kernels (w.ndim == 4) ----
        if w.ndim == 4 and (cfg or {}).get("kernel_metrics", {}).get("fft", {}).get("enabled", 0):
            fft_cfg = (cfg or {})["kernel_metrics"]["fft"]
            r_cut   = float(fft_cfg.get("lowfreq_radius_frac", 0.25))
            nbins   = int(fft_cfg.get("orient_bins", 18))
            r_lo, r_hi = map(float, fft_cfg.get("radial_band", [0.15, 0.85]))

            r_grid, th_grid = _make_polar_grids(H, W, device=w.device)
            A = _fft_amp_shift(w)                  # [O, I, H, W]
            Aoi = A.mean(dim=1)                    # [O, H, W]
            Aoi_sum = Aoi.sum(dim=(-2, -1), keepdim=True) + 1e-12
            Aoi_norm = Aoi / Aoi_sum

            low_mask = (r_grid <= r_cut).to(Aoi.dtype)
            low_frac = (Aoi_norm * low_mask).sum(dim=(-2, -1))         # [O]

            spec_centroid = (Aoi_norm * r_grid).sum(dim=(-2, -1))      # [O]

            band_mask = ((r_grid >= r_lo) & (r_grid <= r_hi)).to(Aoi.dtype)
            A_band = (Aoi * band_mask).reshape(out_ch, -1)
            th_band = th_grid[None].expand(out_ch, -1, -1).reshape(out_ch, -1)

            edges = torch.linspace(-math.pi, math.pi, nbins + 1, device=w.device)
            orient_hist = []
            for b in range(nbins):
                msk = (th_band >= edges[b]) & (th_band < edges[b+1])
                orient_hist.append((A_band * msk).sum(dim=1))
            orient_hist = torch.stack(orient_hist, dim=1)              # [O, nbins]
            hist_sum = orient_hist.sum(dim=1, keepdim=True) + 1e-12
            oh = orient_hist / hist_sum

            max_frac, max_idx = oh.max(dim=1)
            peak_deg = ((max_idx.float() + 0.5) * (360.0 / nbins) - 180.0).tolist()

            for i in range(out_ch):
                rows[-out_ch + i].update({
                    "fft_lowfreq_frac": float(low_frac[i]),
                    "fft_centroid_r":  float(spec_centroid[i]),
                    "fft_orient_max_frac": float(max_frac[i]),
                    "fft_orient_peak_deg": peak_deg[i],
                })

            layer_row.update({
                "fft_lowfreq_frac_mean": float(low_frac.mean()),
                "fft_centroid_r_mean":  float(spec_centroid.mean()),
                "fft_orient_max_frac_mean": float(max_frac.mean()),
            })

        layerwise.append(layer_row)

    df = pd.DataFrame(rows)
    if layerwise:
        df = df.merge(pd.DataFrame(layerwise), on="layer", how="left")
    return df



