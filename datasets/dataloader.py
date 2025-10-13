#!/usr/bin/env python
# coding: utf-8

# In[2]:


# dataloader.py

import os
import sys
import torch
import multiprocessing
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import has_file_allowed_extension, IMG_EXTENSIONS
from datasets.transforms import build_transform
from utils.misc import get_datasets_dir, is_cuda_available
from typing import Optional, List, Tuple, Dict, Any
import hashlib
import json
import math
from collections import defaultdict
from torch.utils.data import Subset


def _rows_to_dataset_indices(subset_indices, rows, limit=None):
    if rows is None:
        return []
    chosen, seen = [], set()
    for r in rows:
        if isinstance(r, int) and 0 <= r < len(subset_indices) and r not in seen:
            chosen.append(subset_indices[r])
            seen.add(r)
    if limit is not None:
        chosen = chosen[: int(limit)]
    return chosen



class _PathsSubset(torch.utils.data.Dataset):
    def __init__(self, base_folder_ds, indices, transform):
        # base_folder_ds is an ImageFolder/CustomImageFolder with transform=None
        self.samples = [base_folder_ds.samples[i] for i in indices]  # list[(path, class_idx)]
        self.loader = base_folder_ds.loader
        self.transform = transform
        self.target_transform = getattr(base_folder_ds, "target_transform", None)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, target = self.samples[i]
        img = self.loader(path)                 # PIL.Image
        if self.transform is not None:
            img = self.transform(img)           # -> torch.Tensor
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target



def make_worker_init_fn(base_seed: int):
    def _init_fn(worker_id: int):
        import random, numpy as np, torch
        seed = base_seed + worker_id
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
    return _init_fn

def _stratified_stable_split_indices(dataset, train_ratio=0.8, seed=42, salt="v1"):
    """
    Returns (train_indices, val_indices) for a CustomImageFolder/ImageFolder dataset.
    - Stratified per class
    - Deterministic: uses a hash of (salt, seed, relative_path)
    - No filename overlap
    """
    # Build per-class buckets of indices
    class_to_indices = defaultdict(list)
    # dataset.samples: List[(path, class_idx)]
    for idx, (_, y) in enumerate(dataset.samples):
        class_to_indices[y].append(idx)

    train_idx, val_idx = [], []
    for y, idxs in class_to_indices.items():
        # Stable sort by hash of path (so split is reproducible across machines)
        def key_fn(i):
            p = dataset.samples[i][0]
            k = f"{salt}|{seed}|{p}"
            return hashlib.sha1(k.encode("utf-8")).hexdigest()
        idxs_sorted = sorted(idxs, key=key_fn)

        n = len(idxs_sorted)
        n_train = int(math.floor(train_ratio * n))
        train_idx.extend(idxs_sorted[:n_train])
        val_idx.extend(idxs_sorted[n_train:])

    # Keep a stable overall order (optional)
    train_idx.sort()
    val_idx.sort()
    return train_idx, val_idx


def _maybe_save_split(indices, out_path):
    with open(out_path, "w") as f:
        json.dump(indices, f)


def _maybe_load_split(in_path):
    try:
        with open(in_path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return None



# ---------------------------------------------------------------------
# ImageFolder with explicit extension control
# ---------------------------------------------------------------------

class CustomImageFolder(ImageFolder):
    def __init__(self, root, transform=None, extensions=None):
        exts = tuple(extensions or IMG_EXTENSIONS)
        self.extensions = exts
        super().__init__(
            root=root,
            transform=transform,
            is_valid_file=lambda p: has_file_allowed_extension(p, exts),
        )

    def find_classes(self, directory: str):
        # standard discovery
        classes = [d.name for d in os.scandir(directory) if d.is_dir()]
        # ignore utility/meta directories
        classes = [c for c in classes if not c.startswith("_") and not c.startswith(".")]
        classes.sort()
        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        return classes, class_to_idx


# ---------------------------------------------------------------------
# Sample wrapper returning multiple transformed versions of the same image
# ---------------------------------------------------------------------
class SampleWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, tf_original, tf_resized, tf_resized_and_cropped, tf_full):
        self.dataset = dataset
        self.indices = indices
        self.tf_original = tf_original
        self.tf_resized = tf_resized
        self.tf_resized_and_cropped = tf_resized_and_cropped
        self.tf_full = tf_full

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        raw_img, _ = self.dataset[self.indices[idx]]  # raw_img is PIL.Image
        return {
            "original": self.tf_original(raw_img),
            "resized": self.tf_resized(raw_img),
            "resized_and_cropped": self.tf_resized_and_cropped(raw_img),
            "fully_transformed": self.tf_full(raw_img),
        }


# Make sure project root (one level up) is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


# =====================================================================
# Helpers to eliminate duplication between train/val
# =====================================================================
def _norm_extensions():
    return ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']


def _make_base_dataset(dataset_name, full_dataset_path, dataset_cfg, *, train: bool, transform):
    """
    Create the main dataset for a given split with the provided transform.
    For ImageNet-like folders, we split outside, so 'train' is ignored here.
    """
    if dataset_name in ["cifar10_rgb", "cifar10_gray"]:
        return datasets.CIFAR10(root=full_dataset_path, train=train, download=False, transform=transform)
    if dataset_name in ["cifar100_rgb", "cifar100_gray"]:
        return datasets.CIFAR100(root=full_dataset_path, train=train, download=False, transform=transform)
    if dataset_name == "mnist":
        return datasets.MNIST(root=full_dataset_path, train=train, download=False, transform=transform)

    if dataset_name in ["imagenet_224_std_gray", "imagenet_224_std_rgb"]:
        return CustomImageFolder(root=full_dataset_path, transform=transform, extensions=_norm_extensions())
        
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _make_untransformed_dataset(dataset_name, full_dataset_path, dataset_cfg, *, train: bool):
    """
    Clone the raw/‘no transform’ dataset for sampling visualizations.
    """
    if dataset_name in ["cifar10_rgb", "cifar10_gray"]:
        return datasets.CIFAR10(root=full_dataset_path, train=train, download=False, transform=None)
    if dataset_name in ["cifar100_rgb", "cifar100_gray"]:
        return datasets.CIFAR100(root=full_dataset_path, train=train, download=False, transform=None)
    if dataset_name == "mnist":
        return datasets.MNIST(root=full_dataset_path, train=train, download=False, transform=None)
    if dataset_name in ["imagenet_224_std_gray", "imagenet_224_std_rgb"]:
        return CustomImageFolder(root=full_dataset_path, transform=None, extensions=_norm_extensions())
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _choose_indices(n, k, *, generator):
    k = min(k, n)
    return torch.randperm(n, generator=generator)[:k].tolist()


def _build_sample_wrapper(untransformed_ds, dataset_cfg):
    """
    Build SampleWrapper using transform comLponents (center-crop for stability).
    """
    tf_dict = build_transform(dataset_cfg, return_components=True, use_center_crop=True)
    return SampleWrapper(
        dataset=untransformed_ds,
        indices=[],  # will be filled by caller (we want this function to only assemble transforms)
        tf_original=tf_dict["original"],
        tf_resized=tf_dict["resized"],
        tf_resized_and_cropped=tf_dict["resized_and_cropped"],
        tf_full=tf_dict["full"],
    )


def build_split_loaders(
    *,
    split: str,
    base_dataset,
    batch_size: int,
    drop_last: bool,
    sampler,
    loader_kwargs: dict,
    sample_cfg: dict,
    dataset_name: str,
    full_dataset_path: str,
    dataset_cfg: dict,
    subset_indices: Optional[List[int]] = None,
    worker_init_fn=None,                 # << add
    generator: Optional[torch.Generator] = None,  # << add
):

    """
    Returns (main_loader, sample_loader, sample_dataset) for the given split.
    - sample_loader/sample_dataset may be None if sample_cfg is falsy.
    """
    # ---- main dataloader ----
    shuffle = (sampler is None) and (split == "train")
    main_loader = DataLoader(
        base_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        drop_last=drop_last,
        worker_init_fn=worker_init_fn,   
        generator=generator,             # (affects shuffle order)
        **loader_kwargs,
    )


    # ---- sample dataloader (optional) ----
    sample_loader = None
    sample_dataset = None
    
    if sample_cfg:
        # Per-split config keys (rows override seed)
        rows_key = f"{split}_sample_rows"
        num_key  = f"{split}_num_samples"
        rows        = sample_cfg.get(rows_key, sample_cfg.get("sample_rows", None))
        num_samples = sample_cfg.get(num_key,  sample_cfg.get("num_samples", 4))
    
        # Untransformed dataset so SampleWrapper sees PIL images
        untransformed_ds = _make_untransformed_dataset(
            dataset_name, full_dataset_path, dataset_cfg, train=True
        )
    
        # Get the split indices to honor (prefer the ones passed in; else load from _splits)
        effective_subset_indices = subset_indices
        if effective_subset_indices is None:
            split_dir = os.path.join(full_dataset_path, "_splits")
            idx_file  = "train_indices.json" if split == "train" else "val_indices.json"
            indices_from_file = _maybe_load_split(os.path.join(split_dir, idx_file))
            if indices_from_file is not None:
                effective_subset_indices = indices_from_file
            else:
                # last-resort: use the whole dataset order
                effective_subset_indices = list(range(len(untransformed_ds)))
    
        # ❶ If rows were provided, select deterministically by row positions
        if rows is not None:
            chosen_indices = _rows_to_dataset_indices(
                effective_subset_indices, rows, limit=num_samples
            )
            if len(chosen_indices) == 0:
                print(f"⚠️ {split}: no valid rows {rows}; falling back to seed selection.")
                rows = None
    
        # ❷ Otherwise, deterministic seeded selection within the split
        if rows is None:
            seed = sample_cfg.get("sample_seed", sample_cfg.get(f"{split}_sample_seed", 42))
            rng  = torch.Generator().manual_seed(seed)
            pool = list(range(len(effective_subset_indices)))
            if num_samples >= len(pool):
                take = pool[:num_samples]
            else:
                perm = torch.randperm(len(pool), generator=rng).tolist()
                take = [pool[i] for i in perm[:num_samples]]
            chosen_indices = [effective_subset_indices[j] for j in take]
    
        # Assemble the sample dataset/loader
        sw = _build_sample_wrapper(untransformed_ds, dataset_cfg)
        sw.indices = chosen_indices
        sample_dataset = sw
        sample_loader = DataLoader(
            sample_dataset,
            batch_size=len(chosen_indices),
            shuffle=False,
            num_workers=0,
        )


    return main_loader, sample_loader, sample_dataset



# =====================================================================
# Public entry point
# =====================================================================
def get_dataloaders(config, ddp=False):
    # -------- num_workers resolution (notebook/CPU/SLURM/auto/manual) ----------
    def is_notebook():
        try:
            shell = get_ipython().__class__.__name__  # type: ignore
            return shell == 'ZMQInteractiveShell'
        except NameError:
            return False

    def resolve_num_workers(_config):
        # Notebook or CPU-only mode
        if is_notebook() or not torch.cuda.is_available():
            print("🧪 Notebook or CPU-only mode detected → forcing num_workers=0")
            return 0

        # SLURM setting
        slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
        if slurm_cpus:
            try:
                resolved = max(1, int(slurm_cpus))
                print(f"🔧 Using SLURM_CPUS_PER_TASK={resolved} for num_workers")
                return resolved
            except ValueError:
                print(f"⚠️ SLURM_CPUS_PER_TASK is not an int: {slurm_cpus}")

        # Auto mode
        total_cores = multiprocessing.cpu_count()
        use_auto = _config["data_loader"].get("use_auto_num_workers", True)
        if use_auto:
            resolved = max(1, total_cores // 2)
            print(f"🧠 Auto mode: {resolved} workers (half of {total_cores} cores)")
            return resolved

        # Manual fallback
        manual = int(_config["data_loader"].get("num_workers", 4))
        print(f"⚙️ Manual mode: using num_workers={manual}")
        return manual

    num_workers = resolve_num_workers(config)
    print(f"🧵 DataLoader using num_workers={num_workers}")

    dl_cfg = config.get("data_loader", {})
    pin_memory = bool(dl_cfg.get("pin_memory", True))
    prefetch_fac = dl_cfg.get("prefetch_factor", None)
    print(f"🔌 pin_memory={pin_memory}, prefetch_factor={prefetch_fac}")


    # before building loader_kwargs
    is_cuda = torch.cuda.is_available()
    
    # compute prefetch only if multiprocessing is enabled
    if prefetch_fac is not None:
        prefetch = int(prefetch_fac)
    else:
        prefetch = 4 if num_workers > 0 else None
    
    loader_kwargs = {
        "num_workers": num_workers,
        "persistent_workers": num_workers > 0,
        "pin_memory": is_cuda,
        "pin_memory_device": "cuda" if is_cuda else "",
    }
    
    # ONLY set prefetch_factor when num_workers > 0
    if num_workers > 0 and prefetch is not None:
        loader_kwargs["prefetch_factor"] = prefetch


    # ---- Seed and dataset config ----
    manual_seed = config.get("training", {}).get("manual_seed", 42)
    generator = torch.Generator().manual_seed(manual_seed)

    dataset_cfg = config["datasets"][config["dataset_index"]]
    config["dataset"] = dataset_cfg  # make it easy to access later
    
    dataset_name = dataset_cfg["name"].lower()
    
    # --- NEW: select dataset subdir dynamically ---
    # Get mode list and chosen index from config
    subdir_modes = config.get("dataset_subdir_modes", [])
    subdir_idx = config.get("dataset_subdir_idx", 0)
    
    if not subdir_modes:
        raise ValueError("`dataset_subdir_modes` must be defined in config.yaml")
    
    if subdir_idx < 0 or subdir_idx >= len(subdir_modes):
        raise IndexError(
            f"dataset_subdir_idx {subdir_idx} is out of range for modes {subdir_modes}"
        )
    
    # Pick the mode string, e.g. "small_ds"
    chosen_mode = subdir_modes[subdir_idx]
    
    # Build the key name, e.g. "small_dataset_subdir"
    chosen_key = f"{chosen_mode}_dataset_subdir"
    
    # print(f"\n\n *** chosen_key {chosen_key}")
    
    if chosen_key not in dataset_cfg:
        raise KeyError(
            f"Config for dataset {dataset_name} does not define key `{chosen_key}`"
        )
    
    # Use the selected subdir
    dataset_subdir = dataset_cfg[chosen_key]
    full_dataset_path = os.path.join(get_datasets_dir(config), dataset_subdir)
    

    def ensure_dataset_exists(path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"❌ Dataset not found at: {path}")

    ensure_dataset_exists(full_dataset_path)

    # Build the full training transform (used by the main datasets)
    train_tf_dict = build_transform(dataset_cfg, return_components=True)
    transform_full = train_tf_dict["full"]

    # ---- Dataset loading logic (main datasets) ----

    if dataset_name == "imagenet_224_std_gray" or dataset_name == "imagenet_224_std_rgb":


        all_dataset = CustomImageFolder(root=full_dataset_path, transform=None, extensions=_norm_extensions())
        
        split_dir = os.path.join(full_dataset_path, "_splits")
        os.makedirs(split_dir, exist_ok=True)
        train_split_path = os.path.join(split_dir, "train_indices.json")
        val_split_path   = os.path.join(split_dir, "val_indices.json")
        
        train_indices = _maybe_load_split(train_split_path)
        val_indices   = _maybe_load_split(val_split_path)
        
        if train_indices is None or val_indices is None:
            train_indices, val_indices = _stratified_stable_split_indices(
                all_dataset, train_ratio=0.8, seed=manual_seed, salt="imagenet224gray"
            )
            _maybe_save_split(train_indices, train_split_path)
            _maybe_save_split(val_indices,   val_split_path)
        
        # assert AFTER they exist
        assert set(train_indices).isdisjoint(set(val_indices)), "Leakage: index appears in both splits!"

        tf_dict  = build_transform(dataset_cfg, return_components=True)
        train_tf = tf_dict["train"]
        val_tf   = tf_dict["eval"]

                
        train_dataset = _PathsSubset(all_dataset, train_indices, train_tf)
        val_dataset   = _PathsSubset(all_dataset, val_indices,   val_tf)


        """    
        # # Folder dataset → split into 80/20
        # all_dataset = CustomImageFolder(
        #     root=full_dataset_path,
        #     transform=transform_full,
        #     extensions=_norm_extensions(),
        # )
        # train_len = int(0.8 * len(all_dataset))
        # val_len = len(all_dataset) - train_len
        # train_dataset, val_dataset = random_split(all_dataset, [train_len, val_len], generator=generator)


        """
    else:
        # CIFAR / MNIST style with native train=True/False
        train_dataset = _make_base_dataset(dataset_name, full_dataset_path, dataset_cfg, train=True, transform=transform_full)
        val_dataset = _make_base_dataset(dataset_name, full_dataset_path, dataset_cfg, train=False, transform=transform_full)


    # Keep the subset index lists around
    train_subset_indices = getattr(train_dataset, "indices", None)
    val_subset_indices   = getattr(val_dataset, "indices", None)


    # ---- Optional Sample Loader Setup (per split) ----
    vis_cfg = config.get("samples_and_reps_visualizer", {})
    train_sample_cfg = vis_cfg.get("train_sample_loader", {})
    val_sample_cfg = vis_cfg.get("val_sample_loader", {})

    # ---- Batch size / drop_last ----
    batch_size = config["training"].get("batch_size", 32)
    drop_last_train = config["training"].get("train_dataloader_drop_last", False)
    drop_last_val = config["training"].get("validation_dataloader_drop_last", False)

    print(f"📦 Train DataLoader will drop_last={drop_last_train}")
    print(f"📦 Validation DataLoader will drop_last={drop_last_val}")

    
    if ddp:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset, shuffle=True, drop_last=drop_last_train
        )
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_dataset, shuffle=False, drop_last=drop_last_val
        )
    else:
        train_sampler = None
        val_sampler = None
        
    # base seeds for reproducibility
    # rank is added to the base seed, so if it is run DDP and want each rank’s worker RNG streams to be different (yet reproducible)
    rank = int(os.environ.get("RANK", "0"))
    train_worker_seed = int(manual_seed) + 0 + 100_000 * rank
    val_worker_seed   = int(manual_seed) + 10_000 + 100_000 * rank
    
    train_gen = torch.Generator().manual_seed(manual_seed + 12345)  # reproducible train shuffling
    val_gen   = torch.Generator().manual_seed(manual_seed + 54321)  # not used unless you shuffle val


    # When num_workers == 0, seed the main process so RandomCrop is reproducible.
    if num_workers == 0:
        import random, numpy as np
        base = int(manual_seed) + 0          # train base
        torch.manual_seed(base)
        random.seed(base)
        np.random.seed(base % (2**32 - 1))
    

    # ---- Build loaders via the unified helper ----
    train_loader, train_sample_loader, train_sample_dataset = build_split_loaders(
        split="train",
        base_dataset=train_dataset,
        batch_size=batch_size,
        drop_last=drop_last_train,
        sampler=train_sampler,
        loader_kwargs=loader_kwargs,
        sample_cfg=train_sample_cfg,
        dataset_name=dataset_name,
        full_dataset_path=full_dataset_path,
        dataset_cfg=dataset_cfg,
        subset_indices=train_subset_indices,
        worker_init_fn=make_worker_init_fn(train_worker_seed),  
        generator=train_gen,                                    
    )

    # Re-seed with a different base for VAL so it’s reproducible and distinct from train.
    if num_workers == 0:
        import random, numpy as np
        base = int(manual_seed) + 10_000     # val base (distinct)
        torch.manual_seed(base)
        random.seed(base)
        np.random.seed(base % (2**32 - 1))
    
    val_loader, val_sample_loader, val_sample_dataset = build_split_loaders(
        split="val",
        base_dataset=val_dataset,
        batch_size=batch_size,
        drop_last=drop_last_val,
        sampler=val_sampler,
        loader_kwargs=loader_kwargs,
        sample_cfg=val_sample_cfg,
        dataset_name=dataset_name,
        full_dataset_path=full_dataset_path,
        dataset_cfg=dataset_cfg,
        subset_indices=val_subset_indices,
        worker_init_fn=make_worker_init_fn(val_worker_seed),    
        generator=val_gen,                                      
    )
    
        # ---- Debug / verification step ----
    def peek_first_batch(loader, name):
        if loader is None:
            print(f"{name}: None")
            return
    
        try:
            batch = next(iter(loader))
    
            if isinstance(batch, dict):
                # sample loaders (dict of tensors)
                shapes = {k: getattr(v, "shape", None) for k, v in batch.items()}
                dtypes = {k: getattr(v, "dtype", None) for k, v in batch.items()}
                print(f"{name} first batch (dict):")
                print("  shapes:", shapes)
                print("  dtypes:", dtypes)
            elif isinstance(batch, (list, tuple)):
                x = batch[0]
                y = batch[1] if len(batch) > 1 else None
                print(f"{name} first batch (tuple/list): x.shape={getattr(x,'shape',None)}, y.shape={getattr(y,'shape',None)}")
            else:
                print(f"{name} first batch: type={type(batch)}")
        except Exception as e:
            print(f"Could not fetch from {name}: {e}")

    
    peek_first_batch(train_sample_loader, "train_sample_loader")
    peek_first_batch(val_sample_loader,   "val_sample_loader")
    
    def first_original_fingerprint(loader):
        if loader is None:
            return None
        batch = next(iter(loader))
        if not isinstance(batch, dict) or "original" not in batch:
            return None
        x0 = batch["original"][0]  # [C,H,W] tensor
        # lightweight numeric fingerprint
        return (
            float(x0.float().mean()), 
            float(x0.float().std()), 
            x0.shape, 
            str(x0.dtype)
        )
    
    return (
        train_loader, val_loader,
        train_sample_loader, train_sample_dataset,
        val_sample_loader,   val_sample_dataset,
        num_workers,
    )


# In[ ]:




