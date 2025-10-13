#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import torch
import torch.distributed as dist


def setup_ddp(local_rank): # Initializes the DDP environment using NCCL backend.
    """
    Initializes the DistributedDataParallel (DDP) environment.
    """
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)


def cleanup_ddp(): # Cleans up the DDP process group after training.
    """
    Cleans up the DDP process group after training.
    """
    dist.destroy_process_group()

