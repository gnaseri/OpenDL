#!/usr/bin/env python
# coding: utf-8

# In[1]:


# main.py
import os
import torch
import argparse
import yaml
import sys
import time
from utils.misc import set_seed,parse_dotlist_to_nested_dict
import traceback
from train import train
from utils.ddp_utils import setup_ddp, cleanup_ddp
from datetime import datetime
from utils.config_utils import prepare_config, load_config_with_inheritance
import torch.backends.cudnn as cudnn

from utils.misc import (
    get_elapsed_time,
    parse_dynamic_args,
    parse_key_value_overrides,
    flatten_dict,
    is_cuda_available,
    is_running_on_hpc,
    get_datasets_dir,
    get_project_path
)


def main():
    cudnn.benchmark = True
    start_time = time.time()
    config = None  # So it's accessible in finally block
    device_type = "cuda" if is_cuda_available() else "cpu"      
    ddp_enabled = False                                       

    try:

        print(f"🚀 Using device: {device_type}")
        args, dotlist = parse_dynamic_args()  # returns flat + nested
        
        print("💥 Raw CLI override dotlist passed in:")
        print("💡 CLI dotlist:", args.get("override", []))
        print("CLI dotlist Type:", type(args.get("override", [])))
    
        print("✅ Parsed overrides from dotlist:", dotlist)
        print("overrides Type:", type(dotlist))
    
        ddp_enabled = args.get("ddp", False)
        local_rank = args.get("local_rank", 0)
        config_path = args.get("config", None)
        if not config_path:
            raise ValueError("Missing required argument: --config")
    
        config = load_config_with_inheritance(config_path)
        config = prepare_config(config, args, dotlist)
        print("📢 FINAL var_coeff before training:", config["loss"]["options"]["vicreg_loss"]["var_coeff"])

        # Decide AMP once, up in main
        use_amp = bool(config.get("training", {}).get("amp", False)) and is_cuda_available()
        print(f"⚡️  Mixed precision (AMP) enabled: {use_amp}")

        set_seed(config.get("manual_seed", 42))

        
        log_wandb = bool(config.get("logging", {}).get("log_wandb", False))
        print("log_wandb", log_wandb)
        do_quick_check_print = config.get("quick_check_settings", {}).get("do_quick_check", False)
        print("do_quick_check_print", do_quick_check_print)


        flat_overrides = flatten_dict(dotlist)
        if flat_overrides:
            print("🛠️  CLI-overridden config values:")
            for k, v in flat_overrides.items():
                print(f"  • {k} = {v}")
        else:
            print("✅ No CLI config overrides.")

        print("Selected Dataset Config:")
        print(config.get("dataset", {}))
        model_name_abr = config.get("model_name_abr", None)
        models_dict = config.get("models", {})
        
        if model_name_abr and model_name_abr in models_dict:
            print(models_dict[model_name_abr].get("args", {}))
        else:
            print("❌ Could not find model_name_abr or matching model config.")

        if device_type == "cuda" and ddp_enabled:
            setup_ddp(local_rank)

        
        # --- 2) Pick the device object ---------------------------------------------
        device = torch.device("cuda", local_rank) if device_type == "cuda" else torch.device("cpu")
        train(config, device, ddp=ddp_enabled, local_rank=local_rank, use_amp=use_amp)
        print("✅ Training run completed.")


    finally:
        if device_type == "cuda" and ddp_enabled:
            cleanup_ddp()
            
        end_time = time.time()
        print(get_elapsed_time(start_time, end_time))
        try:
            if config is not None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                final_config_path = os.path.join(get_project_path(config), "logs", f"final_config_{timestamp}.yaml")
                os.makedirs(os.path.dirname(final_config_path), exist_ok=True)
                with open(final_config_path, "w") as f:
                    yaml.dump(config, f, sort_keys=False)
                print(f"📜 Final merged config saved to: {final_config_path}")
        except Exception as e:
            print("⚠️ Failed to save final config:")
            traceback.print_exc()
        
    
if __name__ == "__main__":
    main()


# Extra safeguards:
# 
# Early-epoch monitor
# If you see cov-loss < 0.05 while std-loss > 0.3 by epoch 5 → cov_coeff is too high or std_coeff too low.
# 
# BatchNorm or LayerNorm after encoder
# Guarantees per-channel σ≈1, forcing the network to work on meaningful directions instead of chasing the variance term.
# 
# Predictor-side variance penalty
# Prevents it from collapsing to a single active channel once cov-loss is easy.

# In[ ]:


# Start from rep_sections_tmp .shape torch.Size([32, 84])? What is this? Is it correct?
# is rep unrolled?
# what should be rep_section_size in config?


# In[ ]:


'''
DO:
1. Best logs to see kernel training trends per model
2. Best plots to compare kernel settings
3. Best autoatic hyperparamaeter tuning
'''

