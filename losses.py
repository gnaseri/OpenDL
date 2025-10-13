# losses.py

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from utils.representations_utils import unroll_rep, split_rep_into_sections, compute_rep_sections_stds, compute_rep_sections_covs
from typing import Tuple, Dict, Optional, List

def get_loss_function(loss_config):
    if isinstance(loss_config, str):
        name = loss_config.lower()
        loss_settings = {}
    elif isinstance(loss_config, dict):
        name = loss_config["type"].lower()
        loss_settings = loss_config.get("loss_settings", {})
    else:
        raise ValueError(f"Unrecognized loss config format: {loss_config}")

    
    if name == "mse":
        def _wrapped_mse(output, target, *args, **kwargs):
            return F.mse_loss(output, target)
        return _wrapped_mse
        
    elif name == "cross_entropy":
        def _wrapped_ce(output, target, *args, **kwargs):
            return nn.CrossEntropyLoss()(output, target)
        return _wrapped_ce
        

    elif name == "barlow_twins":
        def _wrapped_bt(output, target, *args, **kwargs):
            return barlow_twins_loss(output, target)
        return _wrapped_bt

    elif name == "vicreg_loss":
        switch_epoch = loss_settings.get("change_coeffs_at_epoch", 0)
    
        # --- parse var / cov coeffs -------------------------------------------------
        var_coeffs_raw = loss_settings["var_coeff"]
        cov_coeffs_raw = loss_settings["cov_coeff"]
        
        print(f"var_coeffs_raw: {var_coeffs_raw}")
        
        # WandB can deliver them as JSON strings → turn them into Python lists
        if isinstance(var_coeffs_raw, str):
            import ast
            var_coeffs_raw = ast.literal_eval(var_coeffs_raw)
        if isinstance(cov_coeffs_raw, str):
            import ast
            cov_coeffs_raw = ast.literal_eval(cov_coeffs_raw)
    
        # Accept “single scalar” or “two-element list”
        if isinstance(var_coeffs_raw, (int, float)):
            var_coeffs = [var_coeffs_raw, var_coeffs_raw]
        else:
            var_coeffs = list(var_coeffs_raw)         # make mutable copy
    
        if isinstance(cov_coeffs_raw, (int, float)):
            cov_coeffs = [cov_coeffs_raw, cov_coeffs_raw]
        else:
            cov_coeffs = list(cov_coeffs_raw)
       
        print(f"var_coeffs: {var_coeffs}")

        def _wrapped_vicreg(predictor_output, target, rep, epoch: int):
            # choose the active weights
            idx        = 0 if epoch < switch_epoch else 1
            var_coeff  = var_coeffs[idx]
            cov_coeff  = cov_coeffs[idx]
            
            return vicreg_loss(
                predictor_output,        # predictor output
                target,                  # target representation
                rep,                     # encoder output to regularize
                vcreg_rep_unroll_method=loss_settings["vcreg_rep_unroll_method"],
                vcreg_rep_section_size=loss_settings["vcreg_rep_section_size"],
                vcreg_max_sections = loss_settings["vcreg_max_sections"], 
                sim_coeff=loss_settings["sim_coeff"],
                std_coeff = var_coeff,
                cov_coeff = cov_coeff,
                eps=loss_settings["eps"],
                sim_loss_type=loss_settings.get("sim_loss_type", "mse"), 
            )
        return _wrapped_vicreg

    else:
        raise ValueError(f"Unsupported loss function: {name}")


def unpack_loss(loss_result, loss_type: str) -> Tuple[Dict, Optional[List]]:
    """
    Unpacks a loss result from a loss function into a dictionary and returns
    the regularizer_rep_section separately (if available).
    
    Args:
        loss_result: Output returned from a loss function.
        loss_type (str): The type of loss function used ("vicreg_loss", "mse", etc.)

    Returns:
        - loss_dict (dict): Dictionary of loss components.
        - regularizer_rep_sections (list or None): List of tensors (or None if not applicable).
    """
    loss_dict = {}
    regularizer_rep_sections = None


    # If your loss function returned a tuple (e.g., (total_loss, sim, std, cov, sections)), the first element is treated as the overall loss and stored under "full_loss".
    if isinstance(loss_result, tuple):
        loss = loss_result[0]
        loss_dict["full_loss"] = loss

        # Decide which additional keys to look for, based on loss_type:
        if loss_type == "vicreg_loss":
            keys = ["sim_loss", "std_loss", "cov_loss", "regularizer_rep_sections"]
        elif loss_type == "barlow_twins":
            keys = ["bt_diag"]
        elif loss_type == "cross_entropy":
            keys = ["ce_diag"]
        elif loss_type == "mse":
            keys = []
        else:
            keys = []
        
        """
        For each expected key:

        If the returned tuple had that many elements, pull the value out.

        If it’s "regularizer_rep_sections" (only for VICReg), stash it separately instead of putting it in loss_dict.

        """
        for i, key in enumerate(keys, start=1):
            if i < len(loss_result):
                if key == "regularizer_rep_sections":
                    regularizer_rep_sections = loss_result[i]
                else:
                    loss_dict[key] = loss_result[i]
    else:
        # If not a tuple, assume scalar loss
        loss_dict["full_loss"] = loss_result

    return loss_dict, regularizer_rep_sections


def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    """
    Returns a flattened view of the off-diagonal elements of a square matrix.
    """
    n, m = x.shape
    assert n == m, "Input to off_diagonal must be square"
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

def compute_section_based_std_loss(section_stds: list[torch.Tensor]) -> torch.Tensor:
    std_losses = [torch.mean(F.relu(1 - std)) for std in section_stds]
    return torch.stack(std_losses).mean()

def compute_section_based_cov_loss(section_covs: list[torch.Tensor]) -> torch.Tensor:
    cov_losses = [off_diagonal(cov).pow(2).sum() / cov.shape[0] for cov in section_covs]
    return torch.stack(cov_losses).mean()

def vicreg_loss(
    predictor_output: torch.Tensor,
    target: torch.Tensor,
    rep: torch.Tensor,
    vcreg_rep_unroll_method: str,
    vcreg_rep_section_size: int,
    vcreg_max_sections: int,
    sim_coeff: float,
    std_coeff: float,
    cov_coeff: float,
    eps: float,
    sim_loss_type: str = "mse",  
) -> Tuple[Tensor, Tensor, Tensor, Tensor, List[Tensor]]:
    """
    VICReg-style loss with configurable similarity loss (MSE or patchwise).
    """

    # if sim_loss_type == "patchwise_mse":
    #     rep_batch_avg_sim_loss = patchwise_mse(predictor_output, target, patch_size)
    if sim_loss_type == "mse":
        rep_batch_avg_sim_loss = F.mse_loss(predictor_output, target)
    else:
        raise ValueError(f"Unknown sim_loss_type: {sim_loss_type}")

        # If both regularizers are OFF, do not build their graph at all
    if (std_coeff == 0.0) and (cov_coeff == 0.0):
        rep_batch_avg_std_loss = rep.new_zeros(())
        rep_batch_avg_cov_loss = rep.new_zeros(())
        rep_batch_avg_full_loss = sim_coeff * rep_batch_avg_sim_loss
        # Do not compute/return sections (skip heavy work entirely)
        return (rep_batch_avg_full_loss,
                rep_batch_avg_sim_loss,
                rep_batch_avg_std_loss,
                rep_batch_avg_cov_loss,
                [])
        
    # --- Compute rep regularization ---
    # print(f"vcreg_rep_unroll_method :{vcreg_rep_unroll_method}, vcreg_rep_section_size: {vcreg_rep_section_size}")
    rep_unrolled = unroll_rep(rep, vcreg_rep_unroll_method)
    rep_sections = split_rep_into_sections(rep_unrolled, vcreg_rep_section_size)


    # New section: To reduce the computation time
    # --- Subsample sections uniformly without replacement (unbiased mean estimator) ---

    N = len(rep_sections)
    if N > vcreg_max_sections:
        # choose on the same device as rep to avoid sync
        idx = torch.randperm(N, device=rep.device)[:vcreg_max_sections]
        rep_sections = [rep_sections[i] for i in idx.tolist()]
    
    #####


    # print(f"len(rep_sections): {len(rep_sections)},rep_sections[0].shape, {rep_sections[0].shape}")#  14400 & [vcreg_rep_section_size, 4]
    # section_stds = compute_rep_sections_stds(rep_sections)
    # section_covs = compute_rep_sections_covs(rep_sections)

    # rep_batch_avg_std_loss = compute_section_based_std_loss(section_stds)
    # rep_batch_avg_cov_loss = compute_section_based_cov_loss(section_covs)

    ######

    ## Instead of the section above, we use the following section to make the computations faster

    def _std_loss_from_sections(sections, eps):
        losses = []
        for z in sections:                     # z: [S, D]
            var = z.var(dim=0, unbiased=False) # stable + cheaper than std
            std = torch.sqrt(var + eps)
            losses.append(torch.relu(1 - std).mean())
        return torch.stack(losses).mean()

    def _cov_loss_from_sections(sections, chunk_D=None):
        losses = []
        for z in sections:                     # z: [S, D]
            z = z - z.mean(dim=0, keepdim=True)
            S, D = z.shape
            if chunk_D is None or D <= chunk_D:
                cov = (z.T @ z) / max(S - 1, 1)    # [D, D]
                off = cov.flatten()[:-1].view(D - 1, D + 1)[:, 1:]
                losses.append(off.pow(2).sum() / D)
            else:
                # block along feature dim to cap memory
                step = chunk_D
                acc = z.new_zeros(())
                for s in range(0, D, step):
                    e = min(D, s + step)
                    cov_blk = (z[:, s:e].T @ z[:, s:e]) / max(S - 1, 1)
                    db = e - s
                    off_blk = cov_blk.flatten()[:-1].view(db - 1, db + 1)[:, 1:]
                    acc = acc + (off_blk.pow(2).sum() / db)
                losses.append(acc)
        return torch.stack(losses).mean()
    
    rep_batch_avg_std_loss = _std_loss_from_sections(rep_sections, eps)
    rep_batch_avg_cov_loss = _cov_loss_from_sections(rep_sections, chunk_D=None)  # or chunk_D=256


    rep_batch_avg_full_loss = (
        sim_coeff * rep_batch_avg_sim_loss
        + std_coeff * rep_batch_avg_std_loss
        + cov_coeff * rep_batch_avg_cov_loss
    )

    return rep_batch_avg_full_loss, rep_batch_avg_sim_loss, rep_batch_avg_std_loss, rep_batch_avg_cov_loss, rep_sections

