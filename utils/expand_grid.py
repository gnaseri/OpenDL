#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# utils/expand_grid.py

"""
This script expands a YAML sweep specification into all combinations of hyperparameter overrides,
formatted as CLI dotlists (e.g., key.subkey=value), suitable for passing to training scripts.

Example sweep_spec.yaml:
-------------------------
config: configs/config.yaml
sweep:
  training.batch_size: [32, 64]
  model.args.enc_channels_1: [16, 32]

Output (for 2×2=4 combinations):
-------------------------------
configs/config.yaml --override training.batch_size=32 model.args.enc_channels_1=16
configs/config.yaml --override training.batch_size=32 model.args.enc_channels_1=32
configs/config.yaml --override training.batch_size=64 model.args.enc_channels_1=16
configs/config.yaml --override training.batch_size=64 model.args.enc_channels_1=32
"""

import yaml
import itertools
import argparse

def expand_grid(spec_path):
    """
    Given a sweep spec file path, return a list of CLI lines
    each containing the base config path and override dotlist for one hyperparameter combination.
    """
    # Load the sweep spec YAML file
    with open(spec_path, 'r') as f:
        spec = yaml.safe_load(f)

    # Get the base config path and the sweep space
    config_path = spec['config']
    sweep_space = spec['sweep']

    # Make sure all sweep values are lists
    for k, v in sweep_space.items():
        if not isinstance(v, list):
            sweep_space[k] = [v]
        
    # Extract the parameter keys (dot-separated) and their value lists
    keys = list(sweep_space.keys())
    values = list(sweep_space.values())

    # Cartesian product of all values: full grid of hyperparameter combinations
    combos = list(itertools.product(*values))

    lines = []
    for combo in combos:
        # Create a dotlist override like: training.batch_size=32 model.args.enc_channels_1=16
        dotlist = [f"{k}={v}" for k, v in zip(keys, combo)]

        # Combine into a single line for CLI usage with --override
        overrides = f"--override {' '.join(dotlist)}"
        line = f"{config_path} {overrides}"
        lines.append(line)

    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Expand a sweep_spec.yaml into override dotlist combinations.")
    parser.add_argument("--spec", type=str, required=True, help="Path to sweep_spec.yaml")

    args = parser.parse_args()

    # Print each expanded config line (can redirect this to a file or use in shell loop)
    for line in expand_grid(args.spec):
        print(line)

