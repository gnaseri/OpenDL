#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ****  model_builder.py  *****

# Acts as a single entry point for constructing (instantiating) models based on the config.

import torch
import torch.nn as nn
import torch.nn.init as init
from utils.misc import initialize_weights
import torch.nn.functional as F
import sys
import inspect
from collections import OrderedDict
from utils.misc import center_crop
from typing import Optional, Tuple
import torch
import torch.nn as nn
from typing import Optional, List, Dict, Any

# --------------------------- helpers ---------------------------

def build_nonlin(name: str) -> nn.Module:
    name = (name or "relu").lower()
    if name == "relu":        return nn.ReLU(inplace=True)
    if name == "tanh":        return nn.Tanh()
    if name == "gelu":        return nn.GELU()
    if name == "silu":        return nn.SiLU(inplace=True)
    if name == "leaky_relu":  return nn.LeakyReLU(0.01, inplace=True)
    return nn.ReLU(inplace=True)

def build_norm2d(name: Optional[str], num_channels: int) -> nn.Module:
    """
    Normalization for NCHW tensors without fixing H×W at init time.
    - "batch_norm" -> BatchNorm2d(C)
    - "layer_norm" -> GroupNorm(1, C)  (LN-like across channels per location)
    """
    if not name:
        return nn.Identity()
    name = name.lower()
    if name == "batch_norm":
        return nn.BatchNorm2d(num_channels)
    if name == "layer_norm":
        return nn.GroupNorm(1, num_channels)
    return nn.Identity()

def _resolve_from_list_by_idx(items: List[str], idx: int, default: str) -> str:
    if not items:
        return default
    idx = int(idx) % len(items)
    return items[idx]



# --------------------------- models -----------------------------
# assumes build_nonlin, build_norm2d, _resolve_from_list_by_idx already exist in your model_builder.py

class SimAutoencoder(nn.Module):
    """
    AE-style model compatible with your ModelTemplate_* conventions.

    Encoder (stride-2 downsamples by default):
      encoder_layer_1 -> (norm?) -> nonlin
      encoder_layer_2 -> (norm?) -> nonlin
      encoder_layer_3                      # ← last encoder layer has NO norm/nonlin

    Decoder (stride-2 upsamples by default):
      decoder_layer_1 -> (norm?) -> nonlin
      decoder_layer_2 -> (norm?) -> nonlin
      decoder_layer_3                      # ← final decoder layer has NO norm/nonlin
                                           #    optional output activation afterward

    Returns:
      if model_gives_target:
          (x_recon, target, x_encoded)  where target = input x (detached)
      else:
          x_recon
    """

    def __init__(self,
                 # ---- core IO ----
                 input_channels: int,
                 output_channels: Optional[int],  # ignored if None → defaults to input_channels
                 # ---- encoder channels ----
                 enc_channels_1: int,
                 enc_channels_2: int,
                 enc_channels_3: int,
                 # ---- decoder channels ----
                 dec_channels_1: int,
                 dec_channels_2: int,
                 dec_channels_3: int,
                 # ---- kernel sizes ----
                 encoder_layer_1_kernel_size: int,
                 encoder_layer_2_kernel_size: int,
                 encoder_layer_3_kernel_size: int,
                 decoder_layer_1_kernel_size: int,
                 decoder_layer_2_kernel_size: int,
                 decoder_layer_3_kernel_size: int,
                 # ---- (optional) strides (default: [2,2,2] down / [2,2,2] up) ----
                 enc_strides: Optional[List[int]] = None,
                 dec_strides: Optional[List[int]] = None,
                 # ---- nonlinearity / normalization (same pattern as your P-class) ----
                 non_lin_name: Optional[str] = None,
                 non_lin_idx: Optional[int] = None,
                 non_liniarity_list: Optional[List[str]] = None,
                 add_noramlization: bool = False,           # keep original spelling
                 normalization_type_idx: int = 0,
                 normalization_list: Optional[List[str]] = None,
                 # ---- output activation for reconstruction ----
                 out_activation_name: Optional[str] = None, # "sigmoid" | "tanh" | None
                 # ---- misc ----
                 input_patch_size: int = 56,
                 init_name: Optional[str] = None,
                 model_gives_target: bool = True,
                 # ---- latent bottleneck (optional) ----
                 use_latent_bottleneck: bool = True,
                 latent_dim: int = 256,
                 **kwargs: Dict[str, Any]):
        super().__init__()

    
        # --- conv shape helper (assumes square kernels & padding=k//2 like we use) ---
        def _conv2d_out(h, k, s, p):  # p = k//2 in our setup
            return (h + 2*p - k) // s + 1


        # ------------- resolve nonlinearity -------------
        if non_lin_name is None:
            nl_list = non_liniarity_list or kwargs.get("non_liniarity_list") \
                      or ["relu", "tanh", "gelu", "silu", "leaky_relu"]
            idx = int(0 if non_lin_idx is None else non_lin_idx)
            non_lin_name = _resolve_from_list_by_idx(nl_list, idx, default="relu")
        self.nonlin_name = non_lin_name.lower()

        # ------------- resolve normalization ------------
        add_norm_flag = kwargs.get("add_normalization", add_noramlization)
        norm_list = normalization_list or kwargs.get("normalization_list") \
                    or ["layer_norm", "batch_norm"]
        self.norm_name = None
        if add_norm_flag:
            self.norm_name = _resolve_from_list_by_idx(norm_list, normalization_type_idx, default=None)

        # ------------- strides (defaults) ----------------
        self.enc_strides = list(enc_strides) if enc_strides is not None else [2, 2, 2]
        self.dec_strides = list(dec_strides) if dec_strides is not None else [2, 2, 2]
        assert len(self.enc_strides) == 3 and len(self.dec_strides) == 3, "enc_strides/dec_strides must have length 3."

        # ------------- channels --------------------------
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels) if output_channels is not None else int(input_channels)

        # ------------- output activation -----------------
        self.out_activation_name = (out_activation_name or "").lower()
        if self.out_activation_name not in ("", "sigmoid", "tanh"):
            # fallback silently to identity if an unknown name is passed
            self.out_activation_name = ""

            
        # ================== Encoder ==================
        # norm follows → disable bias unless norm is disabled
        self.encoder_layer_1 = nn.Conv2d(
            in_channels=self.input_channels,
            out_channels=enc_channels_1,
            kernel_size=encoder_layer_1_kernel_size,
            stride=self.enc_strides[0],
            padding=encoder_layer_1_kernel_size // 2,  # keep shapes nicer
            bias=(self.norm_name is None),
        )
        self.encoder_norm_1   = build_norm2d(self.norm_name, enc_channels_1)
        self.encoder_nonlin_1 = build_nonlin(self.nonlin_name)

        self.encoder_layer_2 = nn.Conv2d(
            in_channels=enc_channels_1,
            out_channels=enc_channels_2,
            kernel_size=encoder_layer_2_kernel_size,
            stride=self.enc_strides[1],
            padding=encoder_layer_2_kernel_size // 2,
            bias=(self.norm_name is None),
        )
        self.encoder_norm_2   = build_norm2d(self.norm_name, enc_channels_2)
        self.encoder_nonlin_2 = build_nonlin(self.nonlin_name)

        # last encoder layer → NO norm/nonlin after
        self.encoder_layer_3 = nn.Conv2d(
            in_channels=enc_channels_2,
            out_channels=enc_channels_3,
            kernel_size=encoder_layer_3_kernel_size,
            stride=self.enc_strides[2],
            padding=encoder_layer_3_kernel_size // 2,
            bias=True,
        )

        # --------- latent bottleneck (optional) ----------
        self.use_latent_bottleneck = bool(use_latent_bottleneck)
        self.latent_dim = int(latent_dim)

        # compute encoder output H=W from input_patch_size and encoder strides/kernels
        h = int(input_patch_size)
        k1, k2, k3 = int(encoder_layer_1_kernel_size), int(encoder_layer_2_kernel_size), int(encoder_layer_3_kernel_size)
        s1, s2, s3 = self.enc_strides
        p1, p2, p3 = k1 // 2, k2 // 2, k3 // 2

        h1 = _conv2d_out(h, k1, s1, p1)
        h2 = _conv2d_out(h1, k2, s2, p2)
        h3 = _conv2d_out(h2, k3, s3, p3)
        # keep for unflattening later
        self.enc_H = self.enc_W = int(h3)
        self.enc_C = int(enc_channels_3)

        if self.use_latent_bottleneck:
            in_feats = self.enc_C * self.enc_H * self.enc_W
            out_feats = in_feats
            self.flatten = nn.Flatten()
            self.fc_latent = nn.Linear(in_feats, self.latent_dim)
            self.fc_unflatten = nn.Linear(self.latent_dim, out_feats)
        else:
            # dummies for checkpoint/state_dict consistency
            self.flatten = nn.Identity()
            self.fc_latent = nn.Identity()
            self.fc_unflatten = nn.Identity()
            
        # ================== Decoder ==================
        # deconv 1 (norm follows)
        self.decoder_layer_1 = nn.ConvTranspose2d(
            in_channels=enc_channels_3,
            out_channels=dec_channels_1,
            kernel_size=decoder_layer_1_kernel_size,
            stride=self.dec_strides[0],
            padding=decoder_layer_1_kernel_size // 2,
            output_padding=(self.dec_strides[0] - 1),
            bias=(self.norm_name is None),
        )
        self.decoder_norm_1   = build_norm2d(self.norm_name, dec_channels_1)
        self.decoder_nonlin_1 = build_nonlin(self.nonlin_name)

        # deconv 2 (norm follows)
        self.decoder_layer_2 = nn.ConvTranspose2d(
            in_channels=dec_channels_1,
            out_channels=dec_channels_2,
            kernel_size=decoder_layer_2_kernel_size,
            stride=self.dec_strides[1],
            padding=decoder_layer_2_kernel_size // 2,
            output_padding=(self.dec_strides[1] - 1),
            bias=(self.norm_name is None),
        )
        self.decoder_norm_2   = build_norm2d(self.norm_name, dec_channels_2)
        self.decoder_nonlin_2 = build_nonlin(self.nonlin_name)

        # final deconv — NO norm/nonlin after
        self.decoder_layer_3 = nn.ConvTranspose2d(
            in_channels=dec_channels_2,
            out_channels=dec_channels_3,
            kernel_size=decoder_layer_3_kernel_size,
            stride=self.dec_strides[2],
            padding=decoder_layer_3_kernel_size // 2,
            output_padding=(self.dec_strides[2] - 1),
            bias=True,
        )

        # final 1×1 to map channels to output (kept separate for clarity)
        self.decoder_out = nn.Conv2d(
            in_channels=dec_channels_3,
            out_channels=self.output_channels,
            kernel_size=1,
            bias=True,
        )

        # handy to know what spatial size we *intend* to hit (not enforced here;
        # your data pipeline should pass the actual patch size).
        self.input_patch_size = int(input_patch_size)

        self.model_gives_target = bool(model_gives_target)
        # init_name is handled by your external initialize_weights()

    # ---------------- forward ------------------

    def forward(self, x: torch.Tensor):
        x0 = x  # keep original (already preprocessed by the loader helpers)

        # ----- Encoder -----
        x = self.encoder_layer_1(x)
        x = self.encoder_norm_1(x)
        x = self.encoder_nonlin_1(x)

        x = self.encoder_layer_2(x)
        x = self.encoder_norm_2(x)
        x = self.encoder_nonlin_2(x)

        x = self.encoder_layer_3(x)     # NO norm/nonlin
        x_encoded = x                   # latent feature map [B, enc_C, enc_H, enc_W]

        # ----- Latent bottleneck (flatten → fc → fc → unflatten) -----
        if self.use_latent_bottleneck:
            b = x_encoded.size(0)
            z = self.flatten(x_encoded)             # [B, enc_C*enc_H*enc_W]
            z = self.fc_latent(z)                   # [B, latent_dim]
            z = self.fc_unflatten(z)                # [B, enc_C*enc_H*enc_W]
            x_encoded = z.view(b, self.enc_C, self.enc_H, self.enc_W)



        # ----- Decoder -----
        p = self.decoder_layer_1(x_encoded)
        p = self.decoder_norm_1(p)
        p = self.decoder_nonlin_1(p)

        p = self.decoder_layer_2(p)
        p = self.decoder_norm_2(p)
        p = self.decoder_nonlin_2(p)

        p = self.decoder_layer_3(p)     # NO norm/nonlin
        p = self.decoder_out(p)

        # optional output activation
        if self.out_activation_name == "sigmoid":
            p = torch.sigmoid(p)
        elif self.out_activation_name == "tanh":
            p = torch.tanh(p)

        if not self.model_gives_target:
            return p

        target = x0.detach()  # AE target = input (after preprocessing)
        return p, target, x_encoded



def build_model(model_cfg: dict, dataset_cfg: dict) -> nn.Module:
    import torch
    import inspect
    import sys

    # Extract model name and args
    name = model_cfg["name"].lower()
    args = model_cfg.get("args", {}).copy()

    # Check input channels presence
    if "input_channels" not in args:
        raise ValueError("Model config must provide 'input_channels'. Make sure _inject_dataset_and_model_config() runs before build_model().")

    # Get model class
    class_name = model_cfg.get("class", None)
    if class_name is None:
        raise ValueError("Model config must specify a 'class' field.")

    try:
        model_cls = getattr(sys.modules[__name__], class_name)
    except Exception as e:
        raise ValueError(f"Model class '{class_name}' is not defined: {e}")

    # Filter args using the constructor's signature
    valid_keys = inspect.signature(model_cls.__init__).parameters
    filtered_args = {k: v for k, v in args.items() if k in valid_keys}
    unused_args = {k: v for k, v in args.items() if k not in valid_keys}
    if unused_args:
        print(f"[build_model] Warning: These model args are ignored: {unused_args}")
    print(f"[build_model] Final model args: {filtered_args}")

    # Instantiate model
    model = model_cls(**filtered_args)

    # --- Lazy FC Layer Initialization (if needed) ---
    try:
        shape_str = args.get("dummy_input_shape_to_init_model", f"1, {args['input_channels']}, 32, 32")
        dummy_shape = [int(dim.strip()) for dim in shape_str.split(",")]
        dummy_input = torch.randn(*dummy_shape)
        print("dummy_input.shape", dummy_input.shape)
        model(dummy_input)  # trigger forward once
    except Exception as e:
        print(f"⚠️ Warning: Dummy forward pass failed (could affect FC layer init): {e}")

    # --- Weight Initialization ---
    initialize_weights(model, init_name=filtered_args.get("init_name", "kaiming"))

    # --- Optional Post-processing ---
    if hasattr(model, "apply_mask"):
        model.apply_mask()

    print("\nFinal model:\n", model)
    return model

