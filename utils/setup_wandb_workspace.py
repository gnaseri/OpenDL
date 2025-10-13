#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# utils/setup_wandb_workspace.py
"""
Create **or re-order** the canonical W&B workspace layout.

Run with:
    python utils/setup_wandb_workspace.py            # reorder in place
    python utils/setup_wandb_workspace.py --force    # delete then recreate
"""

import argparse, os, sys, yaml, wandb
import wandb_workspaces.workspaces as ws
from wandb.errors import CommError, UsageError

# ——— Desired section order ————————————————————————————————
SECTION_NAMES = [
    "01_epoch_loss",
    "02_epoch_main_rep",
    "03_outputs_and_targets",
    "04_samples_and_reps",
    "05_epoch_main_rep_plot",
    "06_epoch_layer_metrics",
    "07_epoch_kernel_metrics",
    "08_epoch_input_sample_0",
    "09_predictor_layer_2",
    "10_predictor_layer_1",
    "11_encoder_layer_2",
    "12_encoder_layer_1",
    "13_epoch_regularizer_rep",
    "14_module_grad_metrics",
    "20_System",
]

# ——— Helpers ————————————————————————————————————————————————
def load_cfg(path):
    with open(path, "r") as fh:
        return yaml.safe_load(fh)

def ensure_logged_in():
    try:
        wandb.ensure_configured()
    except UsageError:
        wandb.login()

def make_stub(entity, project, name):
    """Return a lightweight Workspace object that points at the server."""
    return ws.Workspace(name=name, entity=entity, project=project)

def delete_if_exists(entity, project, name):
    stub = make_stub(entity, project, name)
    try:
        stub.delete()                      # 204 if existed, 404 if not
        print(f"🗑️  Deleted existing workspace “{name}”.")
    except CommError as e:
        if "404" not in str(e):            # ignore not-found
            raise

def reorder_sections(entity, project, name, desired):
    stub = make_stub(entity, project, name)
    try:
        stub.refresh()                     # pulls current layout
    except CommError as e:
        if "404" in str(e):
            print("ℹ️  Workspace didn’t exist yet; nothing to reorder.")
            return
        raise

    order = {s: i for i, s in enumerate(desired)}
    stub.sections.sort(key=lambda s: order.get(s.name, 10_000))
    stub.save()
    print(f"✅ Re-ordered sections for “{name}”.")

# ——— Main ————————————————————————————————————————————————
def main():
    argp = argparse.ArgumentParser()
    argp.add_argument("--config", default="config.yaml")
    argp.add_argument("--workspace", default="Default")
    argp.add_argument("--force", action="store_true",
                      help="Delete workspace first, then recreate")
    args = argp.parse_args()

    cfg     = load_cfg(args.config)
    log_cfg = cfg.get("logging", {})
    entity  = log_cfg.get("wandb_entity")  or os.getenv("WANDB_ENTITY")
    project = log_cfg.get("wandb_project") or os.getenv("WANDB_PROJECT",
                                                        "SEPAMA")
    if not entity:
        sys.exit("❌ Set logging.wandb_entity or $WANDB_ENTITY first.")

    ensure_logged_in()

    # Optionally wipe it
    if args.force:
        delete_if_exists(entity, project, args.workspace)

    layout = ws.Workspace(
        name     = args.workspace,
        entity   = entity,
        project  = project,
        sections = [ws.Section(name=s) for s in SECTION_NAMES],
    )
    layout.save()                       # ← pushes the ordered layout
    print(f"✅ Workspace “{args.workspace}” saved for {entity}/{project}")

if __name__ == "__main__":
    main()

