# utils/checkpoints_utils.py

import os
import torch
from utils.model_utils import (
    get_model_params,
    get_tracked_module_names,
)

def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint.get("epoch", 0)


def save_training_checkpoint(model, optimizer, scheduler, epoch, checkpoint_dir, log_prefix):
    """
    Prepares and saves a checkpoint containing model, optimizer, and scheduler states.

    Args:
        model (nn.Module): The model being trained.
        optimizer (Optimizer): The optimizer used during training.
        scheduler (Scheduler or None): The LR scheduler, if any.
        epoch (int): The current epoch number.
        checkpoint_dir (str): Directory to save the checkpoints.
        log_prefix (str): Prefix for naming the checkpoint files.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "model_class": model.__class__.__name__,
    }

    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"{log_prefix}_epoch_{epoch}.pt")
    latest_path = os.path.join(checkpoint_dir, f"{log_prefix}_latest.pt")

    try:
        torch.save(checkpoint, checkpoint_path)
        torch.save(checkpoint, latest_path)
        print(f"✅ Checkpoint saved to:\n  - {checkpoint_path}\n  - {latest_path}")
    except Exception as e:
        print(f"❌ Failed to save checkpoint to {checkpoint_path}: {e}")


def checkpoint_epoch(model, optimizer, scheduler, epoch, checkpoint_dir, log_prefix):
    save_training_checkpoint(model, optimizer, scheduler, epoch, checkpoint_dir, log_prefix)


@torch.no_grad()
def snapshot_epoch_weights(
    *,
    model,
    epoch: int,
    weights_dir: str,
    log_prefix: str,
    config: dict,
    name_filters=None,        # optional manual override
    ddp: bool = False,
):
    """
    Deep-copies weight & bias tensors for the selected sub-modules,
    saves them to disk *once*, and returns the dict so the training loop
    can use it for absolute-drift metrics.

    Returns
    -------
    dict
        {layer_name: {"weight": Tensor, "bias": Tensor | None}}
    """

    # ------------------------------------------------ layer selection ------
    if name_filters is None:                       # default: YAML-driven list
        name_filters = get_tracked_module_names(config)

    params_to_save = get_model_params(
        model.module if ddp else model,
        name_filters=name_filters,
        config=config,    # honours monitorable_module_types
        clone=True,       # freeze snapshot; future training won't mutate
    )

    if not params_to_save:
        print(f"ℹ️ snapshot_epoch_weights: no matching modules (epoch {epoch})")
        return {}

    # ------------------------------------------------ rank-0 file write ----
    if not ddp or torch.distributed.get_rank() == 0:
        os.makedirs(weights_dir, exist_ok=True)
        fname = f"{log_prefix}_epoch{epoch:04d}_init_weights.pt"
        fpath = os.path.join(weights_dir, fname)
        torch.save(params_to_save, fpath)
        print(f"💾 Saved weight snapshot → {fpath}")

    return params_to_save
