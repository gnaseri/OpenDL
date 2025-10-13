# transforms.py

import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

def build_transform(dataset_cfg, return_components=False, use_center_crop=False):
    input_size    = dataset_cfg.get("input_size", 32)
    crop_size     = dataset_cfg.get("crop_size", 44)
    normalization = dataset_cfg.get("normalization", "none")

    # Keep PIL ops on CPU (fast path)
    resize_op      = transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BILINEAR, antialias=None)
    crop_op_random = transforms.RandomCrop(crop_size)
    crop_op_center = transforms.CenterCrop(crop_size)
    grayscale_op   = transforms.Grayscale(num_output_channels=1)

    flip_op        = transforms.RandomHorizontalFlip(p=0.5)   # 👈 added
    
    apply_gray = normalization in ["imagenet_gray", "cifar10_gray"]
    apply_crop = normalization in ["imagenet_gray", "imagenet_rgb", "cifar10_gray", "cifar10_rgb"]

    spatial_ops_random = [resize_op]
    spatial_ops_center = [resize_op]
    if apply_crop:
        spatial_ops_random.append(crop_op_random)
        spatial_ops_center.append(crop_op_center)
    if apply_gray:
        spatial_ops_random.append(grayscale_op)
        spatial_ops_center.append(grayscale_op)

        # 👇 Add horizontal flip before tensor conversion
    spatial_ops_random.append(flip_op)

    
    # IMPORTANT: keep CPU pipeline light → use PILToTensor (uint8) on CPU.
    # We'll convert to float + normalize on GPU in the train loop.
    to_tensor_uint8 = transforms.PILToTensor()

    # No CPU-side noise or normalize; both will be on GPU
    train_tf = transforms.Compose(spatial_ops_random + [to_tensor_uint8])
    eval_tf  = transforms.Compose(spatial_ops_random + [to_tensor_uint8])
    full_center_tf = transforms.Compose(spatial_ops_center + [to_tensor_uint8])

    if not return_components:
        return full_center_tf if use_center_crop else train_tf

    spatial_ops_center_nogray = [resize_op]
    if apply_crop:
        spatial_ops_center_nogray.append(crop_op_center)

    tf_dict = {
        "train": train_tf,
        "eval":  eval_tf,
        "original": transforms.Compose([to_tensor_uint8]),
        "resized": transforms.Compose([resize_op, to_tensor_uint8]),
        "resized_and_cropped": transforms.Compose(spatial_ops_center_nogray + [to_tensor_uint8]),
        "full": full_center_tf if use_center_crop else train_tf,
    }
    return tf_dict


def build_transform_old(dataset_cfg, return_components=False, use_center_crop=False):
    input_size     = dataset_cfg.get("input_size", 32)
    crop_size     = dataset_cfg.get("crop_size", 44)
    normalization  = dataset_cfg.get("normalization", "none")
    noise_cfg      = dataset_cfg.get("noise", {})
    add_noise      = noise_cfg.get("add_noise", False)
    noise_std      = noise_cfg.get("noise_std", 0.0)

    # === 1) Spatial Transform Components ===
    resize_op = transforms.Resize((input_size, input_size))
    crop_op_random = transforms.RandomCrop(crop_size) #    crop_op_random = transforms.RandomCrop(44)
    crop_op_center = transforms.CenterCrop(crop_size)
    grayscale_op = transforms.Grayscale(num_output_channels=1)

    apply_gray = normalization in ["imagenet_gray", "cifar10_gray"]
    apply_crop = normalization in ["imagenet_gray", "imagenet_rgb"]

    # --- Build the spatial ops depending on use case ---
    spatial_ops_random = [resize_op]
    spatial_ops_center = [resize_op]
    if apply_crop:
        spatial_ops_random.append(crop_op_random)
        spatial_ops_center.append(crop_op_center)
    if apply_gray:
        spatial_ops_random.append(grayscale_op)
        spatial_ops_center.append(grayscale_op)

    # === 2) Noise (Optional) ===
    noise_ops_train = []
    if add_noise:
        noise_ops_train += [
            transforms.Lambda(lambda x: x + torch.randn_like(x) * noise_std),
            transforms.Lambda(lambda x: x.clamp(0.0, 1.0)),
        ]
    noise_ops_eval = []  # keep eval stable; random crop is enough
    
    # noise_ops = []
    # if add_noise:
    #     noise_ops += [
    #         transforms.Lambda(lambda x: x + torch.randn_like(x) * noise_std),
    #         transforms.Lambda(lambda x: x.clamp(0.0, 1.0)),
    #     ]

    # === 3) Normalization (Optional) ===
    normalize_ops = []
    if normalization == "imagenet_gray":
        normalize_ops.append(transforms.Normalize(mean=[0.456], std=[0.221]))
    elif normalization == "imagenet_rgb":
        normalize_ops.append(transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ))
    elif normalization == "cifar10_gray":
        normalize_ops.append(transforms.Normalize(mean=[0.4822], std=[0.2009]))
    elif normalization == "cifar10_rgb":
        normalize_ops.append(transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010],
        ))

    to_tensor = transforms.ToTensor()
      
    # train → random path; eval → random path too (your requirement)
    train_tf = transforms.Compose(spatial_ops_random + [to_tensor] + noise_ops_train + normalize_ops)
    eval_tf  = transforms.Compose(spatial_ops_random + [to_tensor] + noise_ops_eval  + normalize_ops)

   # a deterministic "center" pipeline for the visualizer
    full_center_tf = transforms.Compose(spatial_ops_center + [to_tensor] + noise_ops_eval + normalize_ops)

    
    if not return_components:
        return eval_tf if use_center_crop else train_tf

    # components for visualizer (unchanged)
    spatial_ops_center_nogray = [resize_op]
    if apply_crop:
        spatial_ops_center_nogray.append(crop_op_center)

    tf_dict = {
        "train": train_tf,
        "eval":  eval_tf,
        "original": transforms.Compose([to_tensor]),
        "resized": transforms.Compose([resize_op, to_tensor]),
        "resized_and_cropped": transforms.Compose(spatial_ops_center_nogray + [to_tensor]),
    }

    # keep "full" for back-compat (random unless use_center_crop=True)
    tf_dict["full"] = full_center_tf if use_center_crop else train_tf
    return tf_dict
