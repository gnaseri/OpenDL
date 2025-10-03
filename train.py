#!/usr/bin/env python
# coding: utf-8

# In[2]:


# import os
# os.getcwd()


# In[1]:


# train.py

import torch
import os
import json
from datetime import datetime
import yaml
from datasets.dataloader import get_dataloaders
from losses import get_loss_function
from train_helpers import run_training_epochs
from utils.config_utils import setup_run_paths, save_config_copy
from utils.logging_utils import log_and_record_dict, initialize_wandb
from utils.misc import generate_run_name, safe_round
from utils.model_utils import setup_model
from utils.train_utils import setup_optimizer_scheduler


def train(config, device, ddp=False, local_rank=0, use_amp=False):

    # ----- [1] Paths and Run Names -----
    config = setup_run_paths(config)
    log_dir = config["paths"]["log_dir"]
    checkpoint_dir = config["paths"]["checkpoint_dir"]

    model_cfg = config["model"]             
    dataset_cfg = config["dataset"]
    model_name = model_cfg["name"]
    model_name_abr = config.get("model_name_abr", "unknown_model")

    print(f"model name {model_name}, model_name_abr {model_name_abr}")


    # ----- [2] Inject Diagnostic Settings -----
    model_args = model_cfg["args"]
    model_args["rep_metrics"]   = config.get("rep_metrics", {})
    model_args["kernel_metrics"] = config.get("kernel_metrics", {})
    model_args["module_metrics"] = config.get("module_metrics", {})
    
    # --- Resolve non-linearity name from the global list ---
    non_liniarity_list = config.get("non_liniarity_list", ["relu"])
    idx = int(model_args.get("non_lin_idx", 0))
    if not (0 <= idx < len(non_liniarity_list)):
        print(f"[warn] non_lin_idx={idx} out of range, defaulting to 0")
        idx = 0
    model_args["non_lin_name"] = non_liniarity_list[idx]
 
    print("📊 Rep Metrics:", list(model_args["rep_metrics"].keys()) or "None")
    print("🧩 Kernel Metrics:", list(model_args["kernel_metrics"].keys()) or "None")
    print("🧱 Module Metrics:", list(model_args["module_metrics"].keys()) or "None")
    print(f"⚙️  Nonlinearity: {model_args.get('non_lin_name', 'relu')}")


    # ----- [3] Dataset -----
    
    # train_loader, val_loader, _ = get_dataloaders(config, ddp)
    train_loader, val_loader, train_sample_loader, train_sample_dataset, val_sample_loader,   val_sample_dataset, _ = get_dataloaders(config, ddp)


    # ----- [4] Model Setup -----
    model, has_mask = setup_model(model_cfg, dataset_cfg, device)
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)


    
    # ----- [4.1] Align AE output activation with recon_target_mode (only if model supports it) -----
    recon_mode = (config.get("training", {}).get("recon_target_mode", "standardized") or "standardized").lower()

    # If wrapped in DDP, unwrap first
    _m = model.module if hasattr(model, "module") else model

    # Only touch models that actually define `out_activation_name`
    if hasattr(_m, "out_activation_name"):
        if recon_mode == "raw01":
            _m.out_activation_name = "sigmoid"   # outputs in [0,1]
        elif recon_mode == "standardized":
            _m.out_activation_name = ""          # identity
        else:
            raise ValueError(f"Unknown recon_target_mode: {recon_mode}")

    
    # ----- [5] Training Config -----
    train_cfg = config["training"]
    epochs = train_cfg.get("epochs", 2)
    batch_size = train_cfg.get("batch_size", "N/A")

    # print(f"🧪 batch_size = {batch_size} | 📐 rep_section_size = {rep_section_size} | σ coeff = {std_coeff} | Σ coeff = {cov_coeff}")

    # ----- [6] Loss Function -----
    loss_type = config["loss"]["selected"]
    loss_settings = config["loss"]["options"].get(loss_type, {}) 
    loss_fn = get_loss_function({"type": loss_type, "loss_settings": loss_settings})
    print("loss settings:", loss_settings)

    # ----- [7] Optimizer / Scheduler -----
    # optimizer, scheduler, lr, use_warmup = setup_optimizer_scheduler(model, config, batch_size, epochs)

    optimizer, scheduler, lr, set_wd, use_warmup = setup_optimizer_scheduler(model, config, batch_size, epochs)

    # ----- [8] Logging / WandB / Resume -----
    resume = config.get("resume", False)

    loss_settings = config["loss"]["options"].get(loss_type, {})
    
    run_name = generate_run_name(
        model_name_abr,
        dataset_cfg["name"],
        batch_size,
        loss_type,
        loss_settings,
        lr,
        use_warmup
    )

    print("run_name", run_name)
    log_prefix = run_name
    config["log_prefix"] = log_prefix
    save_config_copy(config, log_dir, log_prefix)
    initialize_wandb(config, run_name, model_name)


    # ----- [9] Epoch Tracking -----
    start_epoch = 0

    if resume:
        checkpoint_path = config.get("checkpoint_path", os.path.join(checkpoint_dir, f"{log_prefix}latest.pt"))
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if scheduler and 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"Resumed from checkpoint: {checkpoint_path} at epoch {start_epoch}")


    run_training_epochs(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        train_sample_loader =  train_sample_loader , 
        val_sample_loader =  val_sample_loader , 
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        loss_type=loss_type,
        model_args=model_args,
        config=config,
        device=device,
        set_weight_decay_for_epoch=set_wd,
        ddp=ddp,
        local_rank=local_rank,
        has_mask=has_mask,
        start_epoch=start_epoch,
        use_amp=use_amp,
    )


# In[ ]:




