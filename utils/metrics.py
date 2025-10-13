#!/usr/bin/env python
# coding: utf-8

# In[3]:


import torch
from utils.representations_utils import unroll_rep
import torch.nn as nn
import pandas as pd

def accuracy(outputs, targets):
    """
    Computes the top-1 accuracy for classification tasks.
    Assumes outputs are raw logits or probabilities and targets are class indices.
    """
    preds = outputs.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return correct / targets.size(0)


def top_k_accuracy(outputs, targets, k=5):
    """
    Computes the top-k accuracy.
    """
    _, top_k_preds = outputs.topk(k, dim=1)
    correct = top_k_preds.eq(targets.view(-1, 1).expand_as(top_k_preds))
    return correct.any(dim=1).float().mean().item()


def mean_squared_error(outputs, targets):
    """
    Computes mean squared error for regression tasks.
    """
    return ((outputs - targets) ** 2).mean().item()

