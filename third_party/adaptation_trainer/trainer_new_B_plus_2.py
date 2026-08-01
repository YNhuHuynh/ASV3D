import argparse
import datetime
import logging
import inspect
import math
import os
import shutil
from einops import rearrange

from typing import Dict, Optional, Tuple, List
from omegaconf import OmegaConf
from PIL import Image
import cv2
import numpy as np
from dataclasses import dataclass
from packaging import version
import shutil
from collections import defaultdict

import torch
import torch.nn.functional as F
import torch.nn as nn

import torch.utils.checkpoint
import torchvision.transforms.functional as TF
from torchvision.utils import make_grid, save_image
from torchvision.transforms import InterpolationMode
from torchvision.utils import save_image

import transformers

import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed

import diffusers
from diffusers import AutoencoderKL, DDPMScheduler, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from diffusers.utils import check_min_version, deprecate, is_wandb_available
from diffusers.utils.import_utils import is_xformers_available

from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from mvdiffusion.models.unet_mv2d_condition import UNetMV2DConditionModel
from mvdiffusion.data.multi_image_dataset import SingleImageDataset as MVDiffusionDataset
# from mvdiffusion.pipelines.pipeline_mvdiffusion_image import MVDiffusionImagePipeline
from mvdiffusion.pipelines.pipeline_mvdiffusion_image_true_joint_2 import MVDiffusionImagePipeline

from scripts.contrastive_weight import load_fixed_poses, compute_weights

from einops import rearrange
from rembg import remove
import pdb

import lpips
import pandas as pd
import numpy as np

import warnings
warnings.filterwarnings(
    "ignore",
    message=".*Accessing config attribute `in_channels`.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*Accessing config attribute `num_train_timesteps`.*",
    category=FutureWarning,
)


# =========================
# Config
# =========================
@dataclass
class TestConfig:
    # Required
    pretrained_model_name_or_path: str
    revision: Optional[str]
    validation_dataset: Dict
    save_dir: str
    local_rank: int
    seed: Optional[int]
    train_batch_size: int
    validation_batch_size: int
    dataloader_num_workers: int
    output_dir: str
    vis_dir_0: str
    vis_dir: str
    report_to: str
    logging_dir: str
    gradient_accumulation_steps: int
    learning_rate: float
    max_train_steps: int
    use_ema: bool
    tracker_project_name: str
    checkpointing_steps: int
    validation_steps: int
    validation_sanity_check: bool
    lpips_weight: float
    lpips_front_weight: float

    # Optional
    pretrained_unet_path: Optional[str] = None   # Stage-1 finetuned UNet to load before Stage-2 training
    trainable_modules: Optional[List[str]] = None
    mixed_precision: Optional[str] = None
    pipe_kwargs: Optional[Dict] = None
    pipe_validation_kwargs: Optional[Dict] = None
    unet_from_pretrained_kwargs: Optional[Dict] = None
    validation_guidance_scales: Optional[List[float]] = None
    validation_grid_nrow: int = 12
    camera_embedding_lr_mult: float = 1.0
    max_grad_norm: Optional[float] = None
    snr_gamma: Optional[float] = None

    # NEW: sched/EMA & extra losses
    lr_scheduler: Optional[str] = None          # e.g., "cosine", "constant"
    warmup_steps: int = 0
    ema_decay: float = 0.9999

    # NEW: loss blocks from YAML
    cycle_loss: Optional[Dict] = None           # {enable: bool, weight: float, type: "l1"|"lpips", target_bins: [int]}
    contrastive: Optional[Dict] = None          # {enable: bool, weight: float, temperature: float}

    # Misc
    num_views: int = 6
    camera_embedding_type: str = 'e_de_da_sincos'
    pred_type: str = 'mix'
    enable_xformers_memory_efficient_attention: bool = False
    cond_on_normals: bool = False
    cond_on_colors: bool = False


def save_image_numpy(ndarr, fp):
    im = Image.fromarray(ndarr)
    im.save(fp)

def save_image_tensor(tensor, fp):
    ndarr = tensor.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
    im = Image.fromarray(ndarr)
    im.save(fp)
    return ndarr

def log_validation(dataloader, pipeline, cfg: TestConfig, weight_dtype, name, save_dir):
    pipeline.set_progress_bar_config(disable=True)
    generator = None if cfg.seed is None else torch.Generator(device=pipeline.device).manual_seed(cfg.seed)

    images_cond, images_pred = [], defaultdict(list)
    for i, batch in tqdm(enumerate(dataloader)):
        imgs_in = batch['imgs_in']
        alphas = batch['alphas']
        camera_embeddings = batch['camera_embeddings']
        filename = batch['filename']

        bsz, num_views = imgs_in.shape[0], imgs_in.shape[1]

        imgs_in = rearrange(imgs_in, "B Nv C H W -> (B Nv) C H W")
        alphas = rearrange(alphas, "B Nv C H W -> (B Nv) C H W")
        camera_embeddings = rearrange(camera_embeddings, "B Nv Nce -> (B Nv) Nce")
        images_cond.append(imgs_in)

        with torch.inference_mode(), torch.autocast("cuda", dtype=weight_dtype):
        # with torch.autocast("cuda"):
            for guidance_scale in cfg.validation_guidance_scales:
                out = pipeline(
                    imgs_in, camera_embeddings, generator=generator, guidance_scale=guidance_scale,
                    output_type='pt', num_images_per_prompt=1, **cfg.pipe_validation_kwargs
                ).images
                cur_dir = os.path.join(save_dir)

                for i in range(bsz):
                    scene = ""
                    scene_dir = os.path.join(cur_dir, scene)
                    outs_dir = os.path.join(scene_dir, "outs")
                    masked_outs_dir = os.path.join(scene_dir, "masked_outs")
                    os.makedirs(outs_dir, exist_ok=True)
                    os.makedirs(masked_outs_dir, exist_ok=True)

                    for j in range(num_views):
                        idx = i * num_views + j
                        img_in = imgs_in[idx]
                        alpha = alphas[idx]
                        img_in = torch.cat([img_in, alpha], dim=0)
                        cond_view = cfg.validation_dataset.input_view_pattern[j] if j < len(cfg.validation_dataset.input_view_pattern) else f"view{j}"
                        save_image_tensor(img_in, os.path.join(scene_dir, f"input_{j}_{cond_view}.png"))

                    for j in range(num_views):
                        view = VIEWS[j]
                        idx = i*num_views + j
                        pred = out[idx]
                        out_filename = f"{cfg.pred_type}_000_{view}.png"
                        pred_np = save_image_tensor(pred, os.path.join(outs_dir, out_filename))
                        rm_pred = remove(pred_np)
                        save_image_numpy(rm_pred, os.path.join(scene_dir, out_filename))
    torch.cuda.empty_cache()

def log_validation_joint(dataloader, pipeline, cfg: TestConfig, weight_dtype, name, save_dir):
    # pipeline.set_progress_bar_config(disable=True)
    generator = None if cfg.seed is None else torch.Generator(device=pipeline.device).manual_seed(cfg.seed)
    # weight_dtype = torch.float16 #add for OOM
    images_cond, normals_pred, images_pred = [], defaultdict(list), defaultdict(list)
    for i, batch in tqdm(enumerate(dataloader)):
        imgs_in = torch.cat([batch['imgs_in']]*2, dim=0)
        filename = batch['filename']
        camera_embeddings = torch.cat([batch['camera_embeddings']]*2, dim=0)
        task_embeddings = torch.cat([batch['normal_task_embeddings'], batch['color_task_embeddings']], dim=0)
        camera_embeddings = torch.cat([camera_embeddings, task_embeddings], dim=-1)

        imgs_in = rearrange(imgs_in, "B Nv C H W -> (B Nv) C H W")
        camera_embeddings = rearrange(camera_embeddings, "B Nv Nce -> (B Nv) Nce")

        images_cond.append(imgs_in)
        num_views = len(VIEWS)
        with torch.inference_mode(), torch.autocast("cuda", dtype=weight_dtype):
        # with torch.autocast("cuda"):
            for guidance_scale in cfg.validation_guidance_scales:
                out = pipeline(
                    imgs_in, camera_embeddings, generator=generator, guidance_scale=guidance_scale,
                    output_type='pt', num_images_per_prompt=1, **cfg.pipe_validation_kwargs
                ).images
                bsz = out.shape[0] // 2
                normals_pred = out[:bsz]
                images_pred = out[bsz:]

                cur_dir = os.path.join(save_dir)
                for i in range(bsz//num_views):
                    scene = ""
                    scene_dir = os.path.join(cur_dir, scene)
                    normal_dir = os.path.join(scene_dir, "normals")
                    masked_colors_dir = os.path.join(scene_dir, "masked_colors")
                    os.makedirs(normal_dir, exist_ok=True)
                    os.makedirs(masked_colors_dir, exist_ok=True)
                    for j in range(num_views):
                        view = VIEWS[j]
                        idx = i*num_views + j
                        normal = normals_pred[idx]
                        color = images_pred[idx]
                        normal_filename = f"normals_000_{view}.png"
                        rgb_filename = f"rgb_000_{view}.png"
                        normal_np = save_image_tensor(normal, os.path.join(normal_dir, normal_filename))
                        color_np = save_image_tensor(color, os.path.join(scene_dir, rgb_filename))
                        rm_normal = remove(normal_np)
                        rm_color = remove(color_np)
                        save_image_numpy(rm_normal, os.path.join(scene_dir, normal_filename))
                        save_image_numpy(rm_color, os.path.join(masked_colors_dir, rgb_filename))
    torch.cuda.empty_cache()

def load_wonder3d_pipeline(cfg, weight_dtype, device):
    pipeline = MVDiffusionImagePipeline.from_pretrained(
        cfg.pretrained_model_name_or_path,
        torch_dtype=weight_dtype
    )
    pipeline.unet = UNetMV2DConditionModel.from_pretrained_2d(
        cfg.pretrained_model_name_or_path,
        subfolder="unet",
        revision=cfg.revision,
        **cfg.unet_from_pretrained_kwargs
    )
    # Stage-2: load Stage-1 finetuned UNet weights on top of base architecture.
    # Without this, stage-2 starts from the pretrained baseline and is NOT progressive.
    unet_path = getattr(cfg, "pretrained_unet_path", None)
    if unet_path and os.path.exists(str(unet_path)):
        print(f"[Stage-2] Loading Stage-1 UNet from: {unet_path}")
        safe_p = os.path.join(str(unet_path), "diffusion_pytorch_model.safetensors")
        bin_p  = os.path.join(str(unet_path), "diffusion_pytorch_model.bin")
        if os.path.exists(safe_p):
            from safetensors.torch import load_file as _st_load
            s1_state = _st_load(safe_p, device="cpu")
        elif os.path.exists(bin_p):
            s1_state = torch.load(bin_p, map_location="cpu")
        else:
            raise FileNotFoundError(f"[Stage-2] No UNet weights found in {unet_path}")
        missing, unexpected = pipeline.unet.load_state_dict(s1_state, strict=False)
        if missing:    print(f"  [Stage-2 warn] missing keys    ({len(missing)}): {missing[:3]}")
        if unexpected: print(f"  [Stage-2 warn] unexpected keys ({len(unexpected)}): {unexpected[:3]}")
        print("[Stage-2] Stage-1 UNet loaded successfully.")
    else:
        print("[Stage-2] WARNING: pretrained_unet_path not set or not found — "
              "starting from base model (NOT progressive!).")
    pipeline.unet.enable_xformers_memory_efficient_attention()
    if torch.cuda.is_available():
        pipeline.to(device)
    return pipeline

### Visualization ###
# --- 2D viz for (anchor, pos, neg) with FIXED PCA basis over time ------------
import os, csv, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict

_PCA_STATE: Dict[str, dict] = {}

@torch.no_grad()
def _l2norm(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0: return x
    return torch.nn.functional.normalize(x.float(), dim=-1, eps=1e-8)

@torch.no_grad()
def _fit_pca_basis(x: torch.Tensor):
    x = x.float()
    mu = x.mean(dim=0, keepdim=True)
    xc = x - mu
    U, S, V = torch.svd_lowrank(xc, q=2)
    return mu, V[:, :2]

@torch.no_grad()
def _project_pca(x: torch.Tensor, mu: torch.Tensor, V2: torch.Tensor):
    if x.numel() == 0: return x.new_zeros((0, 2), device="cpu")
    return ((x.float() - mu) @ V2).cpu()

@torch.no_grad()
def _mean_cos_pairs(X: torch.Tensor, Y: torch.Tensor) -> float:
    if X.numel() == 0 or Y.numel() == 0: return float('nan')
    return float((X @ Y.t()).mean().detach().cpu())

@torch.no_grad()
def _hardest_neg_mean(X: torch.Tensor, Y: torch.Tensor) -> float:
    if X.numel() == 0 or Y.numel() == 0: return float('nan')
    neg_sims = X @ Y.t()                     # (n_anchor, n_neg)
    return float(neg_sims.max(dim=1).values.mean().detach().cpu())

@torch.no_grad()
def viz_three_sets_2d_step(global_step:int,
                           out_root:str,
                           anchor_vec:torch.Tensor,   # (Ba, D)
                           pos_vec:torch.Tensor,      # (Bp, D)
                           neg_vec:torch.Tensor,      # (Bn, D)
                           tag:str="",
                           *,
                           fit_basis:bool=False,      # set True on first call
                           basis_key:str="default",
                           log_csv:bool=True):
    out_dir = os.path.join(out_root, "images")
    os.makedirs(out_dir, exist_ok=True)

    # ensure unit vectors (if already normalized this is a no-op)
    A = _l2norm(anchor_vec.detach())
    P = _l2norm(pos_vec.detach())
    N = _l2norm(neg_vec.detach())

    # tiny jitter for plotting only
    def j(t): return t + (torch.randn_like(t) * 1e-3) if t.numel() else t
    Aj, Pj, Nj = j(A), j(P), j(N)

    # ---- cosine stats (basis-free truth)
    pos_sim   = _mean_cos_pairs(A, P)
    mean_neg  = _mean_cos_pairs(A, N)
    hard_neg  = _hardest_neg_mean(A, N)
    margin    = (pos_sim - mean_neg) if (pos_sim==pos_sim and mean_neg==mean_neg) else float('nan')
    # if global_step % 5 == 0:
    #     print(f"[viz] step={global_step} {tag} | A:{len(A)} P:{len(P)} N:{len(N)} "
    #           f"| pos_sim={pos_sim:.3f} mean_neg_sims={mean_neg:.3f} "
    #           f"hardest_neg={hard_neg:.3f} margin={margin:.3f}")

    # optional CSV log
    if log_csv and (global_step % 5 == 0):
        stats_dir = os.path.join(out_root, "stats"); os.makedirs(stats_dir, exist_ok=True)
        csv_path = os.path.join(stats_dir, f"{basis_key}.csv")
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["step","tag","A","P","N","pos_sim","mean_neg_sims","hardest_neg","margin"])
            w.writerow([global_step, tag, len(A), len(P), len(N),
                        f"{pos_sim:.6f}", f"{mean_neg:.6f}", f"{hard_neg:.6f}", f"{margin:.6f}"])

    # ---- fit/reuse PCA basis
    ALL = torch.cat([Aj, Pj, Nj], dim=0) if Nj.numel() else torch.cat([Aj, Pj], dim=0)
    state = _PCA_STATE.get(basis_key)
    if fit_basis or state is None:
        if ALL.numel() == 0: return ""
        mu, V2 = _fit_pca_basis(ALL)
        ALL2 = _project_pca(ALL, mu, V2)
        def pad(lim):
            lo, hi = float(ALL2[:,0].min()), float(ALL2[:,0].max())
            if lim == "y":
                lo, hi = float(ALL2[:,1].min()), float(ALL2[:,1].max())
            if hi == lo: return (lo-1.0, hi+1.0)
            w = (hi-lo)*0.10; return (lo-w, hi+w)
        state = {"mu": mu, "V2": V2, "xlim": pad("x"), "ylim": pad("y")}
        _PCA_STATE[basis_key] = state
    mu, V2 = state["mu"], state["V2"]

    # ---- project & plot with fixed limits
    A2 = _project_pca(Aj, mu, V2)
    P2 = _project_pca(Pj, mu, V2)
    N2 = _project_pca(Nj, mu, V2)

    # ---- per-point CSV dump (single file accumulating all steps)
    if log_csv:
        pts_dir = os.path.join(out_root, "stats"); os.makedirs(pts_dir, exist_ok=True)
        pts_path = os.path.join(pts_dir, f"points_{basis_key}.csv")
        write_header = not os.path.exists(pts_path)

        with open(pts_path, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["step","tag","basis","set","idx","x","y"])

            for name, T in (("A", A2), ("P", P2), ("N", N2)):
                if T.numel():
                    xy = T.detach().cpu().numpy()
                    for i, (x,y) in enumerate(xy):
                        w.writerow([global_step, tag, basis_key, name, i, f"{x:.8f}", f"{y:.8f}"])


    plt.figure(figsize=(5.5, 4.8), dpi=160)
    if N2.shape[0]: plt.scatter(N2[:,0], N2[:,1], marker='v', s=36, alpha=0.85, label="Negatives")
    if P2.shape[0]: plt.scatter(P2[:,0], P2[:,1], marker='o', s=32, alpha=0.85, label="Positives")
    if A2.shape[0]: plt.scatter(A2[:,0], A2[:,1], marker='s', s=55, alpha=1.0,  label="Anchor")
    plt.legend(framealpha=0.9, fontsize=9)
    ttl = f"Contrastive space (PCA 2D) · step {global_step}";  ttl += f" · {tag}" if tag else ""
    plt.title(ttl); plt.xticks([]); plt.yticks([])
    plt.xlim(*state["xlim"]); plt.ylim(*state["ylim"]); plt.tight_layout()

    out_path = os.path.join(out_root, "images", f"step{global_step:08d}_{tag or 'viz'}.png")
    plt.savefig(out_path, bbox_inches="tight"); plt.close()
    return out_path




###



def main(cfg: TestConfig):
    vis_dir_0 = os.path.join(cfg.output_dir, cfg.vis_dir_0)
    logging_dir = os.path.join(cfg.output_dir, cfg.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=cfg.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        mixed_precision=cfg.mixed_precision,
        log_with=cfg.report_to,
        project_config=accelerator_project_config,
    )
    device = accelerator.device

    weight_dtype = torch.float32

    # if accelerator.mixed_precision == "fp16":
    #     weight_dtype = torch.float16
    #     cfg.mixed_precision = accelerator.mixed_precision
    # elif accelerator.mixed_precision == "bf16":
    #     weight_dtype = torch.bfloat16
    #     cfg.mixed_precision = accelerator.mixed_precision

    if cfg.seed is not None:
        set_seed(cfg.seed)

    pipeline = load_wonder3d_pipeline(cfg, weight_dtype, device)
    noise_scheduler = DDPMScheduler.from_pretrained(cfg.pretrained_model_name_or_path, subfolder="scheduler")

    ig_selected_bins_cache = {}   # obj -> list[int] (bin_id)
    fixed_neg_vec = None          # persistent fixed negatives

    if cfg.use_ema:
        ema_unet = EMAModel(pipeline.unet.parameters(), model_cls=UNetMV2DConditionModel, model_config=pipeline.unet.config)
        if hasattr(ema_unet, "decay"):
            ema_unet.decay = cfg.ema_decay

    train_scheduler = DDPMScheduler.from_pretrained(cfg.pretrained_model_name_or_path, subfolder="scheduler")

    def compute_snr(timesteps):
        alphas_cumprod = noise_scheduler.alphas_cumprod
        sqrt_alphas_cumprod = alphas_cumprod**0.5
        sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod) ** 0.5
        sqrt_alphas_cumprod = sqrt_alphas_cumprod.to(device=timesteps.device)[timesteps].float()
        while len(sqrt_alphas_cumprod.shape) < len(timesteps.shape):
            sqrt_alphas_cumprod = sqrt_alphas_cumprod[..., None]
        alpha = sqrt_alphas_cumprod.expand(timesteps.shape)
        sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.to(device=timesteps.device)[timesteps].float()
        while len(sqrt_one_minus_alphas_cumprod.shape) < len(timesteps.shape):
            sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod[..., None]
        sigma = sqrt_one_minus_alphas_cumprod.expand(timesteps.shape)
        snr = (alpha / sigma) ** 2
        return snr

    # Freeze
    pipeline.vae.requires_grad_(False)
    pipeline.image_encoder.requires_grad_(False)

    # Train only cross-attention (attn2)
    for name, param in pipeline.unet.named_parameters():
        if 'attn2' in name or 'attn1' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    if cfg.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers
            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                print("xFormers 0.0.16 cannot be used for training on some GPUs.")
            pipeline.unet.enable_xformers_memory_efficient_attention()
            print("use xformers.")
        else:
            raise ValueError("xformers is not available.")

    # Dataset & loaders
    validation_dataset = MVDiffusionDataset(**cfg.validation_dataset)
    train_dataloader = torch.utils.data.DataLoader(validation_dataset, batch_size=cfg.validation_batch_size, shuffle=False, num_workers=cfg.dataloader_num_workers)
    validation_dataloader = torch.utils.data.DataLoader(validation_dataset, batch_size=cfg.validation_batch_size, shuffle=False, num_workers=cfg.dataloader_num_workers)

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(pipeline.unet.parameters(), lr=cfg.learning_rate)
    if cfg.lr_scheduler and cfg.lr_scheduler.lower() != "constant":
        lr_scheduler = get_scheduler(
            name=cfg.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=cfg.warmup_steps,
            num_training_steps=cfg.max_train_steps,
        )
    else:
        lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

    pipeline.unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        pipeline.unet, optimizer, train_dataloader, lr_scheduler
    )

    pipeline.unet.to(accelerator.device, dtype=weight_dtype)
    pipeline.image_encoder.to(accelerator.device, dtype=weight_dtype)
    pipeline.vae.to(accelerator.device, dtype=weight_dtype)


    clip_image_mean = torch.as_tensor(pipeline.feature_extractor.image_mean)[:,None,None].to(accelerator.device, dtype=torch.float32)
    clip_image_std = torch.as_tensor(pipeline.feature_extractor.image_std)[:,None,None].to(accelerator.device, dtype=torch.float32)

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / cfg.gradient_accumulation_steps)
    num_train_epochs = math.ceil(cfg.max_train_steps / num_update_steps_per_epoch)
    if accelerator.is_main_process:
        tracker_config = {}
        accelerator.init_trackers(cfg.tracker_project_name, tracker_config)
    global_step = 0

    progress_bar = tqdm(range(global_step, cfg.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")
    first_epoch = 0

    # Loss helpers
    lpips_loss_fn = lpips.LPIPS(net='vgg').to(device)
    shutil.rmtree("/tmp/asv3d_val_outputs", ignore_errors=True)
    os.makedirs("/tmp/asv3d_val_outputs", exist_ok=True)

    # Learnable camera embedding row (optional)
    class LearnableCameraEmbedding(nn.Module):
        def __init__(self, full_camera_embeddings: torch.Tensor, learn_idx: int):
            super().__init__()
            self.learn_idx = learn_idx
            init_value = full_camera_embeddings[learn_idx].detach().clone()
            self.learnable_row = nn.Parameter(init_value)
            fixed_rows = full_camera_embeddings.detach().clone()
            self.register_buffer("fixed_rows", fixed_rows)
        def forward(self):
            out = self.fixed_rows.clone()
            out[self.learn_idx] = self.learnable_row
            return out

    dummy_embeds = torch.zeros((12, 10))
    embedding_module = LearnableCameraEmbedding(dummy_embeds, 9).to(device)

    # YAML-driven loss flags
    cycle_cfg = cfg.cycle_loss or {}
    contrast_cfg = cfg.contrastive or {}

    enable_cycle = bool(cycle_cfg.get("enable", False))
    lambda_cycle = float(cycle_cfg.get("weight", 0.2))
    cycle_type = str(cycle_cfg.get("type", "l1")).lower()
    target_bins = list(cycle_cfg.get("target_bins", [2]))

    enable_contrastive = bool(contrast_cfg.get("enable", False))
    lambda_contrastive = float(contrast_cfg.get("weight", 0.05))
    contrast_tau = float(contrast_cfg.get("temperature", 0.07))

    def noise_loss(model_pred, target, timesteps):
        if cfg.snr_gamma is None:
            return F.mse_loss(model_pred.float(), target.float(), reduction="mean")
        snr = compute_snr(timesteps)
        mse_loss_weights = (
            torch.stack([snr, cfg.snr_gamma * torch.ones_like(timesteps)], dim=1).min(dim=1)[0] / snr
        )
        loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
        loss = loss.mean(dim=list(range(1, len(loss.shape)))) * mse_loss_weights
        return loss.mean()

    def to_m1p1(x): return x * 2.0 - 1.0

    def weights_from_csv_scores_0(csv_path, target_bins, gate=False, eps=1e-8, device="cuda"):
        df = pd.read_csv(csv_path)

        # column names (adjust if your CSV differs)
        bin_col  = [c for c in df.columns if c.lower() in {"bin_id"}][0]
        score_c  = [c for c in df.columns if c.lower() in {"score"}][0]
        front_c  = [c for c in df.columns if c.lower() in {"unc_front"}][0]
        cand_c   = [c for c in df.columns if c.lower() in {"unc_cand"}][0]

        d = df.set_index(bin_col).loc[target_bins]

        s  = np.maximum(0.0, d[score_c].to_numpy(np.float32))  # s_b ≥ 0
        Uf = d[front_c].to_numpy(np.float32)
        Ub = d[cand_c].to_numpy(np.float32)

        # log-ratio improvement, clipped at 0
        r = np.maximum(0.0, (Uf - Ub) / (Uf + Ub))

        # logits: log(r + eps) 
        logits = np.log(r + eps)

        if gate:
            bad = Ub >= Uf
            logits[bad] = -1e9  # ≈ -inf

        # softmax
        w = np.exp(logits)
        if w.sum() <= 0:
            w = np.ones_like(w) / max(1, len(w))
        else:
            w = w / (w.sum() + eps)

        return torch.tensor(w, device=device, dtype=torch.float32)

    def weights_from_csv_scores(
        csv_path,
        target_bins,
        *,
        mode="ratio",     # 'ratio' | 'delta' | 'rel'
        gate=True,
        tau=0.5,          # softmax temperature (↓ = sharper)
        eps=1e-8,
        device="cuda"
    ):
        """
        Build softmax weights over target_bins using Uf (unc_front) and Ub (unc_cand).

        - ratio: log((Uf+eps)/(Ub+eps))                  → multiplicative drop
        - delta: log(clamp(Uf-Ub, 0)+eps)                → absolute drop
        - rel  : log(clamp((Uf-Ub)/(Uf+Ub+eps), 0)+eps)  → bounded [0,1)
        """
        df = pd.read_csv(csv_path)

        # column names (adjust if needed)
        bin_col  = [c for c in df.columns if c.lower() == "bin_id"][0]
        front_c  = [c for c in df.columns if c.lower() == "unc_front"][0]
        cand_c   = [c for c in df.columns if c.lower() == "unc_cand"][0]

        # preserve order of target_bins
        d = df.set_index(bin_col).loc[target_bins]

        Uf = torch.tensor(d[front_c].to_numpy(np.float32), device=device)
        Ub = torch.tensor(d[cand_c].to_numpy(np.float32), device=device)

        if mode == "ratio":
            logits = torch.log((Uf + eps) / (Ub + eps))
        elif mode == "delta":
            logits = torch.log(torch.clamp(Uf - Ub, min=0.0) + eps)
        elif mode == "rel":
            rel = torch.clamp((Uf - Ub) / (Uf + Ub + eps), min=0.0)
            logits = torch.log(rel + eps)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # optionally zero-out bins where no improvement (Ub >= Uf)
        if gate:
            logits = logits.masked_fill(Ub >= Uf, float(-1e9))

        # temperature softmax
        w = F.softmax(logits / max(tau, eps), dim=0)

        # fallback to uniform if degenerate
        if not torch.isfinite(w).any() or w.sum() <= 0:
            w = torch.full_like(w, 1.0 / max(1, w.numel()))

        return w



    for epoch in range(num_train_epochs):
        pipeline.unet.train()
        train_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(pipeline.unet):
                imgs_in= batch['imgs_in']
                colors_out= batch['imgs_out']
                normals_out= batch['normals_out']

                # Progressive two-stage IG routing:
                # stage 1 selects the first additional image state;
                # stage 2 refines that state with the second additional image.
                obj = os.environ.get("OBJ", None)
                if obj:
                    project_root = os.path.dirname(os.path.abspath(__file__))
                    pipeline.use_ig_routing = False
                    pipeline.ig_use_progressive_2stage = True
                    pipeline.ig_margin_thr = 0.0

                    selected_stage1_csv = os.path.join(
                        project_root,
                        "uncertainty",
                        "proxy_ranks_dir_noisevar_selected",
                        f"rank_{obj}.csv",
                    )
                    selected_stage2_csv = os.path.join(
                        project_root,
                        "uncertainty",
                        "proxy_ranks_dir_noisevar_stage2_selected",
                        f"rank_{obj}.csv",
                    )
                    local_stage1_csv = os.path.join(
                        project_root,
                        "uncertainty",
                        "proxy_ranks_dir_noisevar",
                        f"rank_{obj}.csv",
                    )
                    shared_stage1_csv = f"<repo>/data/routing/{obj}/routing.csv"
                    local_stage2_csv = os.path.join(
                        project_root,
                        "uncertainty",
                        "proxy_ranks_dir_noisevar_stage2",
                        f"rank_{obj}.csv",
                    )
                    shared_stage2_csv = f"<repo>/data/routing/{obj}/routing_stage2.csv"

                    pipeline.ig_rank_csv_stage1_path = (
                        selected_stage1_csv if os.path.exists(selected_stage1_csv)
                        else local_stage1_csv if os.path.exists(local_stage1_csv)
                        else shared_stage1_csv
                    )
                    pipeline.ig_rank_csv_stage2_path = (
                        selected_stage2_csv if os.path.exists(selected_stage2_csv)
                        else local_stage2_csv if os.path.exists(local_stage2_csv)
                        else shared_stage2_csv
                    )

                    # Kept for any code paths that still inspect the old one-stage attribute.
                    pipeline.ig_rank_csv_path = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        "uncertainty",
                        "proxy_ranks_dir_noisevar",
                        f"rank_{obj}.csv",
                    )


                both_tasks = True
                if both_tasks:
                    imgs_in = torch.cat([imgs_in]*2, dim=0)
                    imgs_out = torch.cat([normals_out, colors_out], dim=0)
                    bnm, Nv = imgs_in.shape[0], imgs_in.shape[1]
                    camera_embeddings = torch.cat([batch['camera_embeddings']]*2, dim=0)
                    task_embeddings = torch.cat(
                        [batch['normal_task_embeddings'], batch['color_task_embeddings']], dim=0
                    )
                    camera_task_embeddings = torch.cat([camera_embeddings, task_embeddings], dim=-1)
                else:
                    imgs_out = colors_out
                    bnm, Nv = imgs_in.shape[0], imgs_in.shape[1]
                    camera_embeddings = batch['camera_embeddings']
                    task_embeddings = batch['color_task_embeddings']
                    camera_task_embeddings = torch.cat([camera_embeddings, task_embeddings], dim=-1)

                imgs_in  = rearrange(imgs_in,  "B Nv C H W -> (B Nv) C H W")
                imgs_out = rearrange(imgs_out, "B Nv C H W -> (B Nv) C H W")
                camera_task_embeddings = rearrange(camera_task_embeddings, "B Nv Nce -> (B Nv) Nce")

                if cfg.camera_embedding_type == 'e_de_da_sincos':
                    camera_embeddings = torch.cat([
                        torch.sin(camera_task_embeddings), torch.cos(camera_task_embeddings)
                    ], dim=-1)
                else:
                    raise NotImplementedError

                imgs_in  = imgs_in.to(weight_dtype)
                imgs_out = imgs_out.to(weight_dtype)
                camera_embeddings = camera_embeddings.to(weight_dtype)

                # Conditioning latents
                cond_vae_embeddings = pipeline.vae.encode(imgs_in * 2.0 - 1.0).latent_dist.mode()
                cond_vae_embeddings = cond_vae_embeddings * pipeline.vae.config.scaling_factor

                latents = torch.randn(
                    (imgs_in.shape[0], pipeline.unet.in_channels // 2, 32, 32),
                    device=imgs_in.device, dtype=imgs_in.dtype
                )
                latents = latents * train_scheduler.init_noise_sigma

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.num_train_timesteps, 
                    (bsz // cfg.num_views,), device=latents.device
                ).repeat_interleave(cfg.num_views).long()
                noisy_latents = train_scheduler.add_noise(latents, noise, timesteps)
                latent_model_input = torch.cat([noisy_latents, cond_vae_embeddings], dim=1)

                imgs_in_proc = TF.resize(
                    imgs_in, 
                    (pipeline.feature_extractor.crop_size['height'], pipeline.feature_extractor.crop_size['width']),
                    interpolation=InterpolationMode.BICUBIC, antialias = True
                )
                imgs_in_proc = ((imgs_in_proc.float() - clip_image_mean) / clip_image_std).to(weight_dtype)
                image_embeddings = pipeline.image_encoder(imgs_in_proc).image_embeds.unsqueeze(1)

                generator = None if cfg.seed is None else torch.Generator(device=pipeline.device).manual_seed(cfg.seed)
                pipeline.set_progress_bar_config(disable=True)

                # --------- Diffusion 1: decode only (no grad, 10 steps)
                with torch.no_grad(), torch.autocast("cuda", dtype=weight_dtype):
                    bins_out = pipeline(
                        imgs_in, camera_task_embeddings,
                        generator=generator,
                        guidance_scale=2.0,
                        num_images_per_prompt=1,
                        output_type="pt",
                        num_inference_steps=50,
                    ).images.detach().clamp(0,1)
                    

                    # os.makedirs("tmp/check_bins", exist_ok=True)
                    # bins = bins_out.detach().clamp(0,1)
                    # N, nv = bins.shape[0], cfg.num_views
                    # for i in range(N):
                    #     view = VIEWS[i % nv] if 'VIEWS' in globals() else f"view{i % nv}"
                    #     fn = f"tmp/check_bins/{epoch}-{i}_{view}.png"
                    #     save_image(bins[i], fn)
                with torch.no_grad():
                    latents_d1 = noisy_latents.clone()
                    train_scheduler.set_timesteps(50)
                    for t in train_scheduler.timesteps:
                        noise_pred = pipeline.unet(torch.cat([latents_d1, cond_vae_embeddings], dim=1), t, encoder_hidden_states=image_embeddings, class_labels=camera_embeddings).sample
                        latents_d1 = train_scheduler.step(noise_pred, t, latents_d1).prev_sample
                bins_out = pipeline.vae.decode((latents_d1 / pipeline.vae.config.scaling_factor).to(pipeline.vae.dtype)).sample
                
                bins_out = (bins_out / 2 + 0.5).clamp(0, 1)


                # --------- Diffusion 2: noise prediction loss
                noise_prediction_loss_2 = torch.tensor(0.0, device = imgs_in.device)
                latents_2 = pipeline.vae.encode(bins_out * 2.0 - 1.0).latent_dist.sample()
                latents_2 = latents_2 * pipeline.vae.config.scaling_factor
                if global_step >= 0:
                    noise_2 = torch.randn_like(latents_2)
                    noisy_latents_2 = train_scheduler.add_noise(latents_2, noise_2, timesteps)
                    latent_input_2 = torch.cat([noisy_latents_2, cond_vae_embeddings], dim=1)

                    with torch.autocast("cuda", dtype=weight_dtype):
                        noise_pred_2 = pipeline.unet(
                            latent_input_2, timesteps,
                            encoder_hidden_states=image_embeddings, class_labels=camera_embeddings
                        ).sample
                        noise_prediction_loss_2 = noise_loss(noise_pred_2, noise_2, timesteps)


                # --------- LPadaptation-trainer (optional, no_grad)
                n_total = bins_out.shape[0]     # hoặc bins_out.shape[0] trước khi xóa
                Nv = cfg.num_views
                repeats = n_total // Nv
                view_ids = torch.arange(Nv, device=bins_out.device).repeat(repeats)
                half = n_total // 2
                color_mask = torch.arange(n_total, device=bins_out.device) >= half
                front_mask = (view_ids == 0) & color_mask

                lpips_all = torch.tensor(0.0, device=imgs_in.device)
                lpips_front = torch.tensor(0.0, device=imgs_in.device)

                del bins_out; torch.cuda.empty_cache()

                # --------- Diffusion 3: contrastive branch (3 steps)
                # ----- masks -----
                pattern = cfg.validation_dataset.input_view_pattern
                target_bins = [i for i, tag in enumerate(pattern) if str(tag).lower() != "front"]
                # print(f"[contrastive] target_bins from input_view_pattern: {target_bins}")

                lambda_noise = 0.0
                contrastive_loss_val = torch.tensor(0.0, device=imgs_in.device)
                noise_loss_val        = torch.tensor(0.0, device=imgs_in.device)
                front_loss        = torch.tensor(0.0, device=imgs_in.device)


                if global_step >= 0 and enable_contrastive and lambda_contrastive > 0:
                    K, T = 5, 50
                    train_scheduler.set_timesteps(T)
                    timesteps = train_scheduler.timesteps
                    t_no_grad = timesteps[:-K]
                    t_last_k  = timesteps[-K:]
                    t_noise   = t_last_k[-1]  # we’ll use this later

                    # 1) no-grad prefix
                    with torch.no_grad(), torch.autocast("cuda", dtype=weight_dtype):
                        x = noisy_latents.clone()
                        for t in t_no_grad:
                            eps = pipeline.unet(
                                torch.cat([x, cond_vae_embeddings], dim=1),
                                t,
                                encoder_hidden_states=image_embeddings,
                                class_labels=camera_embeddings
                            ).sample
                            x = train_scheduler.step(eps, t, x).prev_sample

                    # 2) last-K with grad (also capture x at t_noise)
                    x_t_noise_base = None
                    with torch.autocast("cuda", dtype=weight_dtype):
                        for t in t_last_k:
                            if t == t_noise:
                                x_t_noise_base = x.clone()  # latent at exactly t_noise
                            eps = pipeline.unet(
                                torch.cat([x, cond_vae_embeddings], dim=1),
                                t,
                                encoder_hidden_states=image_embeddings,
                                class_labels=camera_embeddings
                            ).sample
                            x = train_scheduler.step(eps, t, x).prev_sample
                            # x = x.detach()

                        bins_out_grad = pipeline.vae.decode(
                            (x / pipeline.vae.config.scaling_factor).to(pipeline.vae.dtype)
                        ).sample
                        bins_out_grad = (bins_out_grad / 2 + 0.5).clamp(0, 1)

                    # ----- Stage-2 progressive contrastive strategy -----
                    # Stage-1 CSV selects bins where aux1 reduces uncertainty (positive = aux1 latent).
                    # Stage-2 CSV selects bins where aux2 gives further benefit on top of stage-1
                    #   (positive = aux2 latent for those bins; aux1 for stage-1-only bins).
                    # Aux view IDs are derived from input_view_pattern (not hardcoded).
                    # Negatives: other COLOR views only + persistent fixed random unit vectors.
                    import pandas as pd
                    import numpy as np

                    def get_selected_bins_from_csv(csv_path: str, margin: float = 0.0, eps: float = 1e-8, device="cuda", use_weights: bool = True,):
                        """
                        Return (bins, weights) for bins where Var_auxonly < Var_ctrl - margin.

                        weight formula:
                            rel    = clamp((Var_ctrl-Var_aux)/(Var_ctrl+Var_aux+eps), min=0)
                            logits = log(rel + eps)
                            w      = softmax(logits)
                        """
                        df = pd.read_csv(csv_path)

                        for col in ["Var_ctrl", "Var_auxonly", "bin_id"]:
                            df[col] = pd.to_numeric(df[col], errors="coerce")
                        df = df[df["bin_id"].notna() & df["Var_ctrl"].notna() & df["Var_auxonly"].notna()]

                        m_sel = df["Var_auxonly"] < (df["Var_ctrl"] - margin)
                        m_sel = (
                                    (df["Var_auxonly"] < (df["Var_ctrl"] - margin)) &
                                    (df["best_mode"].astype(str).str.strip().str.lower() == "auxonly")
                                )
                        
                        df = df[m_sel].copy()

                        if len(df) == 0:
                            return [], torch.empty((0,), device=device, dtype=torch.float32)

                        # unique bins (keep first) + stable ordering
                        df = df.drop_duplicates(subset=["bin_id"], keep="first").sort_values("bin_id")

                        bins = df["bin_id"].astype(int).tolist()
                        n = len(bins)

                        if not use_weights:
                            # uniform weights (keep trainer logic unchanged)
                            w = torch.full((n,), 1.0 / max(n, 1), device=device, dtype=torch.float32)
                            return bins, w

                        # softmax weights (your original formula)
                        var_ctrl = torch.tensor(df["Var_ctrl"].to_numpy(np.float32), device=device)
                        var_aux  = torch.tensor(df["Var_auxonly"].to_numpy(np.float32), device=device)

                        rel = torch.clamp((var_ctrl - var_aux) / (var_ctrl + var_aux + eps), min=0.0)
                        logits = torch.log(rel + eps)
                        w = F.softmax(logits, dim=0).to(torch.float32)

                        return bins, w

                    def get_selected_bins_from_stage2_csv(csv_path, margin=0.0, eps=1e-8, device="cuda", use_weights=True):
                        """
                        Stage-2: select bins where gate OR auxonly beats ctrl in stage-2 CSV.
                        Both modes indicate aux2 provides additional benefit over the stage-1 state:
                          gate    -> [aux1, aux2] combination helps
                          auxonly -> replacing aux1 with aux2 helps
                        Weights by relative improvement of best_var over Var_ctrl.
                        """
                        df = pd.read_csv(csv_path)
                        for col in ["Var_ctrl", "Var_gate", "Var_auxonly", "bin_id", "best_var"]:
                            df[col] = pd.to_numeric(df[col], errors="coerce")
                        df = df[df["bin_id"].notna() & df["Var_ctrl"].notna()]
                        # Keep best row per bin (lowest best_var across all aux2 candidates)
                        df = df.loc[df.groupby("bin_id")["best_var"].idxmin()].copy()
                        # Select bins where gate or auxonly beats ctrl
                        m_gate = df["Var_gate"].fillna(float("inf"))    < (df["Var_ctrl"] - margin)
                        m_aux  = df["Var_auxonly"].fillna(float("inf")) < (df["Var_ctrl"] - margin)
                        m_mode = df["best_mode"].astype(str).str.strip().str.lower().isin(["gate", "auxonly"])
                        df = df[( m_gate | m_aux) & m_mode].sort_values("bin_id")
                        if len(df) == 0:
                            return [], torch.empty((0,), device=device, dtype=torch.float32)
                        bins = df["bin_id"].astype(int).tolist()
                        if not use_weights:
                            return bins, torch.full((len(bins),), 1.0 / max(len(bins), 1), device=device, dtype=torch.float32)
                        var_ctrl = torch.tensor(df["Var_ctrl"].to_numpy(np.float32), device=device)
                        var_best = torch.tensor(df["best_var"].to_numpy(np.float32), device=device)
                        rel = torch.clamp((var_ctrl - var_best) / (var_ctrl + var_best + eps), min=0.0)
                        w = F.softmax(torch.log(rel + eps), dim=0).to(torch.float32)
                        return bins, w

                    # ----- CSV paths: stage-1 CSV for aux1 bins, stage-2 CSV for aux2 bins -----
                    s1_csv = (getattr(pipeline, "ig_rank_csv_stage1_path", None)
                              or getattr(pipeline, "ig_rank_csv_path", None))
                    s2_csv = getattr(pipeline, "ig_rank_csv_stage2_path", None)
                    if s1_csv is None:
                        raise ValueError("pipeline.ig_rank_csv_path or ig_rank_csv_stage1_path must be set")

                    # Use OBJ env var as cache key (consistent with CSV path setup above)
                    cache_obj = os.environ.get("OBJ", "unknown")

                    if f"s1_{cache_obj}" not in ig_selected_bins_cache:
                        ig_selected_bins_cache[f"s1_{cache_obj}"] = get_selected_bins_from_csv(
                            s1_csv, margin=1e-4, device=imgs_in.device, use_weights=False
                        )
                    s1_bins, s1_w = ig_selected_bins_cache[f"s1_{cache_obj}"]

                    if f"s2_{cache_obj}" not in ig_selected_bins_cache:
                        if s2_csv and os.path.exists(s2_csv):
                            ig_selected_bins_cache[f"s2_{cache_obj}"] = get_selected_bins_from_stage2_csv(
                                s2_csv, margin=1e-4, device=imgs_in.device, use_weights=False
                            )
                        else:
                            ig_selected_bins_cache[f"s2_{cache_obj}"] = ([], torch.empty(0, device=imgs_in.device))
                    s2_bins, s2_w = ig_selected_bins_cache[f"s2_{cache_obj}"]

                    # Union of s1 and s2 bins; s2 overrides s1 for positive selection on shared bins
                    all_bins_map = {}  # bin_id -> ("s1"|"s2", weight_tensor)
                    for i, b in enumerate(s1_bins):
                        w_b = s1_w[i] if i < len(s1_w) else torch.tensor(1.0, device=imgs_in.device)
                        all_bins_map[b] = ("s1", w_b)
                    for i, b in enumerate(s2_bins):
                        w_b = s2_w[i] if i < len(s2_w) else torch.tensor(1.0, device=imgs_in.device)
                        all_bins_map[b] = ("s2", w_b)  # s2 takes priority
                    selected_bins_all = sorted(all_bins_map.keys())

                    # ----- Derive aux view IDs from input_view_pattern (not hardcoded) -----
                    pattern = cfg.validation_dataset.input_view_pattern
                    aux1_view_ids = [i for i, tag in enumerate(pattern) if str(tag).lower() == "extra1"]
                    aux2_view_ids = [i for i, tag in enumerate(pattern) if str(tag).lower() == "extra2"]

                    aux1_mask_color = torch.zeros(n_total, dtype=torch.bool, device=imgs_in.device)
                    for vid in aux1_view_ids:
                        aux1_mask_color |= ((view_ids == vid) & color_mask)

                    aux2_mask_color = torch.zeros(n_total, dtype=torch.bool, device=imgs_in.device)
                    for vid in aux2_view_ids:
                        aux2_mask_color |= ((view_ids == vid) & color_mask)

                    pos1_vec = None
                    if aux1_mask_color.any():
                        pos1_lat = cond_vae_embeddings[aux1_mask_color]
                        pos1_vec = F.normalize(pos1_lat.detach().mean(dim=(2, 3)), dim=-1).mean(dim=0, keepdim=True)

                    pos2_vec = None
                    if aux2_mask_color.any():
                        pos2_lat = cond_vae_embeddings[aux2_mask_color]
                        pos2_vec = F.normalize(pos2_lat.detach().mean(dim=(2, 3)), dim=-1).mean(dim=0, keepdim=True)

                    if not selected_bins_all or (pos1_vec is None and pos2_vec is None):
                        contrastive_loss_val = torch.tensor(0.0, device=imgs_in.device)
                    else:
                        per_bin_losses = []
                        per_bin_weights = []
                        valid_bins = []

                        for b in selected_bins_all:
                            stage_tag, w_b = all_bins_map[b]

                            # Stage-2 selected bins pull anchor toward aux2; stage-1-only toward aux1
                            if stage_tag == "s2" and pos2_vec is not None:
                                pos_vec = pos2_vec
                            elif pos1_vec is not None:
                                pos_vec = pos1_vec
                            else:
                                continue  # no valid positive for this bin

                            bins_mask = (view_ids == b) & color_mask
                            if bins_mask.sum() == 0:
                                continue

                            with torch.autocast("cuda", dtype=weight_dtype):
                                anchor_lat = pipeline.vae.encode(
                                    (bins_out_grad[bins_mask] * 2.0 - 1.0)
                                ).latent_dist.mode() * pipeline.vae.config.scaling_factor

                            anchor_vec = F.normalize(anchor_lat.mean(dim=(2, 3)), dim=-1)  # (Na, D)

                            # Negatives: other COLOR views only (fixed: no normal-map views)
                            neg_mask = color_mask & (~bins_mask)
                            neg_lat_base = latents_2[neg_mask]
                            neg_vec = (F.normalize(neg_lat_base.detach().mean(dim=(2, 3)), dim=-1)
                                       if neg_lat_base.numel() > 0 else None)

                            # Persistent fixed negatives
                            if fixed_neg_vec is None:
                                K_FIXED_NEG = 11
                                D = anchor_vec.shape[1]
                                fixed_neg_vec = F.normalize(
                                    torch.randn(K_FIXED_NEG, D, device=anchor_vec.device, dtype=anchor_vec.dtype),
                                    dim=-1
                                )

                            if neg_vec is None:
                                neg_all = fixed_neg_vec
                            else:
                                neg_all = torch.cat([neg_vec, fixed_neg_vec.to(neg_vec.device, dtype=neg_vec.dtype)], dim=0)

                            # InfoNCE
                            tau = max(float(contrast_tau), 1e-8)
                            pos_sim  = (anchor_vec * pos_vec).sum(dim=-1, keepdim=True) / tau
                            neg_sims = (anchor_vec @ neg_all.t()) / tau
                            logits   = torch.cat([pos_sim, neg_sims], dim=1)
                            labels   = torch.zeros(anchor_vec.shape[0], dtype=torch.long, device=logits.device)

                            L_b = F.cross_entropy(logits, labels)
                            L_b = L_b / math.log(1 + neg_all.shape[0])

                            per_bin_losses.append(L_b)
                            per_bin_weights.append(
                                w_b if torch.is_tensor(w_b) else torch.tensor(float(w_b), device=imgs_in.device)
                            )
                            valid_bins.append(b)

                        if per_bin_losses:
                            L = torch.stack(per_bin_losses)
                            W = torch.stack(per_bin_weights).to(L.device, dtype=L.dtype)
                            contrastive_loss_val = (W * L).sum() / (W.sum() + 1e-8)
                        else:
                            contrastive_loss_val = torch.tensor(0.0, device=imgs_in.device)



                    # ----- noise prediction loss on real FRONT & Z -----
                    tb = torch.tensor([x + 6 for x in target_bins], device=view_ids.device, dtype=torch.long)
                    bins_mask = torch.zeros_like(view_ids, dtype=torch.bool)
                    bins_mask[tb] = True
                    supervise_mask = front_mask | bins_mask
                    if supervise_mask.any() and lambda_noise > 0:
                        alpha_bar_t = train_scheduler.alphas_cumprod[t_noise].to(cond_vae_embeddings.dtype).to(cond_vae_embeddings.device)
                        sqrt_ab = alpha_bar_t.sqrt()
                        sqrt_one_minus_ab = (1.0 - alpha_bar_t).sqrt()

                        eps_true_all = torch.zeros_like(cond_vae_embeddings)
                        eps_true_all[supervise_mask] = torch.randn_like(cond_vae_embeddings[supervise_mask])

                        # base latent at t_noise for ALL views
                        x_input = x_t_noise_base.clone()
                        z_star_all = cond_vae_embeddings

                        x_input[supervise_mask] = (
                            sqrt_ab * z_star_all[supervise_mask] +
                            sqrt_one_minus_ab * eps_true_all[supervise_mask]
                        )

                        # sanity checks
                        N = cond_vae_embeddings.shape[0]
                        assert x_input.shape[0] == N
                        assert z_star_all.shape[0] == N
                        assert eps_true_all.shape[0] == N
                        assert supervise_mask.shape[0] == N

                        with torch.autocast("cuda", dtype=weight_dtype):
                            eps_pred_all = pipeline.unet(
                                torch.cat([x_input, cond_vae_embeddings], dim=1),
                                t_noise,
                                encoder_hidden_states=image_embeddings,
                                class_labels=camera_embeddings
                            ).sample

                        # total (or split)
                        if front_mask.any() and bins_mask.any():
                            loss_front = F.mse_loss(eps_pred_all[front_mask],    eps_true_all[front_mask])
                            loss_Z     = F.mse_loss(eps_pred_all[bins_mask],     eps_true_all[bins_mask])
                            noise_loss_val = 1.0 * loss_front + 0.0 * loss_Z
                        else:
                            noise_loss_val = F.mse_loss(eps_pred_all[supervise_mask], eps_true_all[supervise_mask])


                    # --- Front loss --- #
                    pred_f = to_m1p1(bins_out_grad[front_mask])
                    gt_f   = to_m1p1(imgs_in[front_mask])
                    front_l1 = F.l1_loss(pred_f, gt_f) #L1: ~0.02 → 0.30
                    front_lpips = lpips_loss_fn(pred_f, gt_f).mean()

                    with torch.autocast("cuda", dtype=weight_dtype):
                        lat_pred = pipeline.vae.encode(pred_f).latent_dist.mode()
                        lat_pred = lat_pred * pipeline.vae.config.scaling_factor
                        lat_gt   = pipeline.vae.encode(gt_f).latent_dist.mode()
                        lat_gt   = lat_gt * pipeline.vae.config.scaling_factor
                    front_latent = F.mse_loss(lat_pred, lat_gt)
                    front_loss = front_l1 + 0.5 * front_lpips + 0.1 * front_latent

                    # del bins_out_grad, anchor_lat, neg_lat_base; torch.cuda.empty_cache()
                    del bins_out_grad; torch.cuda.empty_cache()


                # --------- Total loss
                total_loss = noise_prediction_loss_2 * 1.0
                # if cfg.lpips_weight > 0: total_loss = total_loss + cfg.lpips_weight * lpips_all
                # if cfg.lpips_front_weight > 0: total_loss = total_loss +  cfg.lpips_front_weight * lpips_front
                # lambda_contrastive = 0.1
                # print(f"lambda_contrastive: {lambda_contrastive}")
                if enable_contrastive and lambda_contrastive > 0:
                    total_loss = total_loss + lambda_contrastive * contrastive_loss_val #+ lambda_noise * noise_loss_val #+ 0.5 * front_loss
                if enable_contrastive and lambda_noise > 0:
                    total_loss = total_loss + lambda_noise * noise_loss_val


                accelerator.backward(total_loss)
                if accelerator.sync_gradients and cfg.max_grad_norm is not None:
                    accelerator.clip_grad_norm_(pipeline.unet.parameters(), cfg.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()


                # print("done4")

                print(
                    f"Epoch {epoch} Step {step} | "
                    f"Total: {total_loss.item():.4f} | "
                    f"N2: {float(noise_prediction_loss_2):.4f} | "
                    # f"LPIPS: {float(lpips_all):.4f} | "
                    # f"LPIPS_front: {float(lpips_front):.4f} | "
                    f"NCE: {float(contrastive_loss_val):.4f} | "
                    f"Noise_loss: {float(noise_loss_val):.4f} | "
                    f"Front: {float(front_loss):.4f} | "
                    f"LR: {lr_scheduler.get_last_lr()[0]:.2e}")

                # sync/ckpt/valid
                if accelerator.sync_gradients:
                    if cfg.use_ema:
                        ema_unet.step(pipeline.unet.parameters())
                    progress_bar.update(1)
                    global_step += 1
                    accelerator.log({"train_loss": total_loss.detach().item()}, step=global_step)

                    if global_step % cfg.checkpointing_steps == 0 and accelerator.is_main_process:
                        save_path = os.path.join(cfg.output_dir, f"checkpoint")
                        accelerator.save_state(save_path)
                        try:
                            pipeline.unet.module.save_pretrained(os.path.join(cfg.output_dir, f"unet-{global_step}"))
                        except:
                            pipeline.unet.save_pretrained(os.path.join(cfg.output_dir, f"unet-{global_step}"))
                        print(f"[CKPT] Saved state to {save_path}")

                    if global_step % cfg.validation_steps == 0 or (cfg.validation_sanity_check and global_step == 1):
                        vis_dir = os.path.join(cfg.output_dir, "vis_finetune", str(global_step))
                        if accelerator.is_main_process:
                            if cfg.use_ema:
                                ema_unet.store(pipeline.unet.parameters())
                                ema_unet.copy_to(pipeline.unet.parameters())
                            log_validation_joint(validation_dataloader, pipeline, cfg, weight_dtype, 'validation', vis_dir)
                            print(f"Exported in: {vis_dir}!!!")
                            if cfg.use_ema:
                                ema_unet.restore(pipeline.unet.parameters())

                if global_step >= cfg.max_train_steps:
                    break

    if accelerator.is_main_process:
        output_path = os.path.join(cfg.output_dir, "finetuned_pipeline")
        pipeline.save_pretrained(output_path)
        print(f"Pipeline saved at {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument("--object_name", type=str, default=None)

    args, extras = parser.parse_known_args()

    from utils.misc import load_config
    cfg = load_config(args.config, cli_args=extras)
    print(cfg)
    schema = OmegaConf.structured(TestConfig)
    cfg = OmegaConf.merge(schema, cfg)

    if cfg.num_views == 6:
        VIEWS = ['front', 'front_right', 'right', 'back', 'left', 'front_left']
    elif cfg.num_views == 4:
        VIEWS = ['front', 'right', 'back', 'left']
    else:
        VIEWS = [f'view{i}' for i in range(cfg.num_views)]
    main(cfg)
