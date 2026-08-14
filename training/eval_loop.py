# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import gc
import json
import logging
import os
from argparse import Namespace
from pathlib import Path
from typing import Iterable
# import ot
import random
import PIL.Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from training.dataloader import CellDataLoader
import torch
import torch.nn.functional as F
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.solver.ode_solver import ODESolver
from flow_matching.utils import ModelWrapper
from models.discrete_unet import DiscreteUNetModel
from models.ema import EMA
from torch.nn.modules import Module
from torch.nn.parallel import DistributedDataParallel
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision.utils import save_image
from training import distributed_mode
from training.edm_time_discretization import get_time_discretization
from training.train_loop import MASK_TOKEN
from training.data_utils import convert_6ch_to_3ch, convert_5ch_to_3ch
# from IMPA.eval.gan_metrics.fid import *
logger = logging.getLogger(__name__)

PRINT_FREQUENCY = 50


def low_frequency_component(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return x
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    x_float = x.float()
    x_pad = F.pad(x_float, (pad, pad, pad, pad), mode="reflect")
    low = F.avg_pool2d(x_pad, kernel_size=kernel_size, stride=1)
    return low.to(dtype=x.dtype)


def apply_frequency_guidance(
    velocity: torch.Tensor,
    t: torch.Tensor,
    scale: float = 0.0,
    start_t: float = 0.5,
    kernel_size: int = 9,
) -> torch.Tensor:
    if scale <= 0.0:
        return velocity
    if t.float().mean().item() < float(start_t):
        return velocity
    low = low_frequency_component(velocity, kernel_size=kernel_size)
    high = velocity - low
    return velocity + float(scale) * high


class CFGScaledModel(ModelWrapper):
    def __init__(
        self,
        model: Module,
        cfg_zero_steps: int = 0,
        cfg_ramp_steps: int = 0,
        cfg_star_scale: float = 1.0,
        freq_guidance_scale: float = 0.0,
        freq_guidance_start: float = 0.5,
        freq_guidance_kernel_size: int = 9,
    ):
        super().__init__(model)
        self.nfe_counter = 0
        self.cfg_zero_steps = max(int(cfg_zero_steps), 0)
        self.cfg_ramp_steps = max(int(cfg_ramp_steps), 0)
        self.cfg_star_scale = float(cfg_star_scale)
        self.freq_guidance_scale = float(freq_guidance_scale)
        self.freq_guidance_start = float(freq_guidance_start)
        self.freq_guidance_kernel_size = int(freq_guidance_kernel_size)

    def _effective_cfg_scale(self, cfg_scale: float) -> float:
        if self.nfe_counter < self.cfg_zero_steps:
            return 0.0
        scale = float(cfg_scale) * self.cfg_star_scale
        if self.cfg_ramp_steps > 0:
            ramp_idx = self.nfe_counter - self.cfg_zero_steps + 1
            scale *= min(max(ramp_idx / self.cfg_ramp_steps, 0.0), 1.0)
        return scale

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cfg_scale: float, extra: dict
    ):
        module = (
            self.model.module
            if isinstance(self.model, DistributedDataParallel)
            else self.model
        )
        is_discrete = isinstance(module, DiscreteUNetModel) or (
            isinstance(module, EMA) and isinstance(module.model, DiscreteUNetModel)
        )
        assert (
            cfg_scale == 0.0 or not is_discrete
        ), f"Cfg scaling does not work for the logit outputs of discrete models. Got cfg weight={cfg_scale} and model {type(self.model)}."
        t = torch.zeros(x.shape[0], device=x.device) + t

        effective_cfg_scale = self._effective_cfg_scale(cfg_scale)
        if effective_cfg_scale != 0.0:
            with torch.cuda.amp.autocast(), torch.no_grad():
                conditional = select_velocity_output(self.model(x, t, extra=extra))
                condition_free_extra = {}
                if "control_conditioning" in extra:
                    condition_free_extra["control_conditioning"] = extra["control_conditioning"]
                condition_free = select_velocity_output(self.model(x, t, extra=condition_free_extra))
            result = (1.0 + effective_cfg_scale) * conditional - effective_cfg_scale * condition_free
        else:
            # Model is fully conditional, no cfg weighting needed
            with torch.cuda.amp.autocast(), torch.no_grad():
                result = select_velocity_output(self.model(x, t, extra=extra))

        self.nfe_counter += 1
        if is_discrete:
            return torch.softmax(result.to(dtype=torch.float32), dim=-1)
        else:
            result = apply_frequency_guidance(
                result,
                t,
                scale=self.freq_guidance_scale,
                start_t=self.freq_guidance_start,
                kernel_size=self.freq_guidance_kernel_size,
            )
            return result.to(dtype=torch.float32)

    def reset_nfe_counter(self) -> None:
        self.nfe_counter = 0

    def get_nfe(self) -> int:
        return self.nfe_counter


def select_velocity_output(model_output):
    if isinstance(model_output, tuple):
        first = model_output[0]
        if isinstance(first, tuple):
            return first[0]
        if len(model_output) == 2 and torch.is_tensor(model_output[1]) and model_output[1].dim() == first.dim():
            return first
    return model_output


def eval_model(
    model: DistributedDataParallel,
    data_loader: Iterable,
    device: torch.device,
    epoch: int,
    fid_samples: int,
    args: Namespace,
    datamodule: CellDataLoader,
    use_initial: int = 0,
    interpolate: bool = False,
):
    gc.collect()
    cfg_scaled_model = CFGScaledModel(
        model=model,
        cfg_zero_steps=getattr(args, "cfg_zero_steps", 0),
        cfg_ramp_steps=getattr(args, "cfg_ramp_steps", 0),
        cfg_star_scale=getattr(args, "cfg_star_scale", 1.0),
        freq_guidance_scale=getattr(args, "freq_guidance_scale", 0.0),
        freq_guidance_start=getattr(args, "freq_guidance_start", 0.5),
        freq_guidance_kernel_size=getattr(args, "freq_guidance_kernel_size", 9),
    )
    cfg_scaled_model.train(False)
    if getattr(args, "cfg_zero_steps", 0) > 0 or getattr(args, "cfg_ramp_steps", 0) > 0:
        logger.info(
            "Using CFG-Zero schedule: zero_steps=%s, ramp_steps=%s, star_scale=%s",
            getattr(args, "cfg_zero_steps", 0),
            getattr(args, "cfg_ramp_steps", 0),
            getattr(args, "cfg_star_scale", 1.0),
        )

    if getattr(args, "freq_guidance_scale", 0.0) > 0.0:
        logger.info(
            "Using frequency-aware sampling guidance: scale=%s, start_t=%s, kernel=%s",
            getattr(args, "freq_guidance_scale", 0.0),
            getattr(args, "freq_guidance_start", 0.5),
            getattr(args, "freq_guidance_kernel_size", 9),
        )

    if args.discrete_flow_matching:
        scheduler = PolynomialConvexScheduler(n=3.0)
        path = MixtureDiscreteProbPath(scheduler=scheduler)
        p = torch.zeros(size=[257], dtype=torch.float32, device=device)
        p[256] = 1.0
        solver = MixtureDiscreteEulerSolver(
            model=cfg_scaled_model,
            path=path,
            vocabulary_size=257,
            source_distribution_p=p,
        )
    else:
        solver = ODESolver(velocity_model=cfg_scaled_model)
        ode_opts = args.ode_options

    fid_metric = FrechetInceptionDistance(normalize=True).to(
        device=device, non_blocking=True
    )

    num_synthetic = 0
    snapshots_saved = False
    if args.output_dir:
        (Path(args.output_dir) / "snapshots").mkdir(parents=True, exist_ok=True)

    trt2ctrl_idx = {}
    id2mol = {v: k for k, v in datamodule.mol2id.items()}
    progress_bar = tqdm(
        enumerate(data_loader),
        total=len(data_loader),
        desc=f"eval epoch {epoch}",
        dynamic_ncols=True,
        leave=False,
    )
    for data_iter_step, batch in progress_bar:

        x_real, y_trg, y_mod = batch['X'], batch['mols'], batch['y_id']
        x_real_ctrl, x_real_trt = x_real
        x_real_ctrl, x_real_trt = x_real_ctrl.to(device), x_real_trt.to(device)
        x_ctrl_set = batch.get('X_ctrl_set', x_real_ctrl)
        x_ctrl_set = x_ctrl_set.to(device) if torch.is_tensor(x_ctrl_set) else x_real_ctrl
        y_trg = y_trg.long().to(device)            
        y_org = None 
        z_emb_trg = datamodule.embedding_matrix(y_trg).to(device)
        samples = None
        labels = None


        if num_synthetic < fid_samples:
            cfg_scaled_model.reset_nfe_counter()
            if args.discrete_flow_matching:
                # Discrete sampling
                x_0 = (
                    torch.zeros(samples.shape, dtype=torch.long, device=device)
                    + MASK_TOKEN
                )
                if args.sym_func:
                    sym = lambda t: 12.0 * torch.pow(t, 2.0) * torch.pow(1.0 - t, 0.25)
                else:
                    sym = args.sym
                if args.sampling_dtype == "float32":
                    dtype = torch.float32
                elif args.sampling_dtype == "float64":
                    dtype = torch.float64

                synthetic_samples = solver.sample(
                    x_init=x_0,
                    step_size=1.0 / args.discrete_fm_steps,
                    verbose=False,
                    div_free=sym,
                    dtype_categorical=dtype,
                    label=labels,
                    cfg_scale=args.cfg_scale,
                )
            else:
                # Continuous sampling
                if use_initial == 1:
                    x_0 = x_real_ctrl
                elif use_initial == 2:
                    x_0 = x_real_ctrl + torch.randn(x_real_ctrl.shape, dtype=torch.float32, device=device) * args.noise_level
                else:
                    x_0 = torch.randn(x_real_ctrl.shape, dtype=torch.float32, device=device)
                    
                
                if args.edm_schedule:
                    time_grid = get_time_discretization(nfes=ode_opts["nfe"])
                else:
                    time_grid = torch.tensor([0.0, 1.0], device=device)

                sample_extra = {"concat_conditioning": z_emb_trg}
                if getattr(args, "control_injection", False):
                    sample_extra["control_conditioning"] = x_ctrl_set

                synthetic_samples = solver.sample(
                    time_grid=time_grid,
                    x_init=x_0, # x_real_ctrl
                    method=args.ode_method,
                    return_intermediates=interpolate,
                    atol=ode_opts["atol"] if "atol" in ode_opts else 1e-5,
                    rtol=ode_opts["rtol"] if "atol" in ode_opts else 1e-5,
                    step_size=ode_opts["step_size"]
                    if "step_size" in ode_opts
                    else None,
                    cfg_scale=args.cfg_scale,
                    extra=sample_extra,
                )
                if interpolate:
                    # Save the intermediate images
                    save_interpolation_grid(
                        synthetic_samples,
                        y_trg,
                        x_real_ctrl,
                        x_real_trt,
                        time_grid,
                        save_dir=Path(args.output_dir) / "interpolation",
                        title="Interpolation Visualization",
                    )
                    return {}
                # import pdb; pdb.set_trace()
                if args.dataset_name == 'rxrx1':
                    x_real_trt = convert_6ch_to_3ch(x_real_trt)
                    synthetic_samples = convert_6ch_to_3ch(synthetic_samples)
                elif args.dataset_name == 'cpg0000':
                    x_real_trt = convert_5ch_to_3ch(x_real_trt)
                    synthetic_samples = convert_5ch_to_3ch(synthetic_samples)
                # Scaling to [0, 1] from [-1, 1]
                synthetic_samples = torch.clamp(
                    synthetic_samples * 0.5 + 0.5, min=0.0, max=1.0
                )
                synthetic_samples = torch.floor(synthetic_samples * 255)



            synthetic_samples = synthetic_samples.to(torch.float32) / 255.0
            if num_synthetic + synthetic_samples.shape[0] > fid_samples:
                synthetic_samples = synthetic_samples[: fid_samples - num_synthetic]
            
            real_samples = torch.clamp(x_real_trt * 0.5 + 0.5, min=0.0, max=1.0)
            real_samples = torch.floor(real_samples * 255)
            real_samples = real_samples.to(torch.float32) / 255.0
            
            
            fid_metric.update(real_samples, real=True)
            fid_metric.update(synthetic_samples, real=False)
            num_synthetic += synthetic_samples.shape[0]
            progress_bar.set_postfix(
                samples=f"{num_synthetic}/{fid_samples}",
                nfe=cfg_scaled_model.get_nfe(),
            )
            if not snapshots_saved and args.output_dir:
                save_image(
                    synthetic_samples,
                    fp=Path(args.output_dir)
                    / "snapshots"
                    / f"{epoch}_{data_iter_step}.png",
                )
                snapshots_saved = True
            target_class_labels = y_trg.cpu().numpy()
            img_file_ctrl, img_file_trt = batch['file_names']
            if args.save_fid_samples and args.output_dir:
                images_np = (
                    (synthetic_samples * 255.0)
                    .clip(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
                for batch_index, image_np in enumerate(images_np):
                    image_dir = Path(args.output_dir) / "fid_samples" / f"epoch-{epoch}"
                    target_class_name = id2mol[target_class_labels[batch_index]]
                    save_dir = image_dir / target_class_name
                    os.makedirs(save_dir, exist_ok=True)
                    image_path = (
                        save_dir
                        / f"{img_file_trt[batch_index]}.png"
                    )
                    PIL.Image.fromarray(image_np, "RGB").save(image_path)
                    trt2ctrl_idx[img_file_trt[batch_index]] = img_file_ctrl[batch_index]

        if not args.compute_fid:
            return {}

        if args.test_run:
            break
    image_dir = Path(args.output_dir) / "fid_samples"
    os.makedirs(image_dir, exist_ok=True)
    logger.info(f"Saving generated images to {image_dir}")
    with open(f'{image_dir}/trt2ctrl_idx.json', 'w') as f:
        json.dump(trt2ctrl_idx, f, indent=4)
        f.flush()
    return {"fid": float(fid_metric.compute().detach().cpu())}


def save_interpolation_grid(
    intermediate_images: torch.Tensor,
    y_trg: torch.Tensor,
    real_ctrl: torch.Tensor,
    real_trt: torch.Tensor,
    time_grid: torch.Tensor,
    save_dir: Path,
    title: str = "Interpolation Visualization",
):
    """
    Save grids of images for a batch, showing intermediate steps, along with real ctrl and trt images.

    Args:
        intermediate_images (torch.Tensor): Tensor of intermediate images with shape (T, B, C, H, W).
        real_ctrl (torch.Tensor): Tensor of the real control images with shape (B, C, H, W).
        real_trt (torch.Tensor): Tensor of the real treatment images with shape (B, C, H, W).
        time_grid (torch.Tensor): Tensor of time steps corresponding to intermediate images.
        save_dir (Path): Directory to save the output images.
        title (str): Title for the grid of images.
    """
    # Ensure save_dir exists
    save_dir.mkdir(parents=True, exist_ok=True)
    print("Interpolation Image saved to: ", save_dir)
    # Convert images from [C, H, W] to [H, W, C] for visualization
    def to_numpy(image_tensor):
        img = torch.clamp(image_tensor * 0.5 + 0.5, min=0.0, max=1.0)
        img = torch.floor(img * 255)
        return (img.permute(1, 2, 0).cpu().numpy()).astype("uint8")

    # Loop over batch
    batch_size = real_ctrl.shape[0]
    for b in range(batch_size):
        # Prepare images for the current sample in the batch
        real_ctrl_img = to_numpy(real_ctrl[b])
        real_trt_img = to_numpy(real_trt[b])
        intermediate_imgs = [to_numpy(intermediate_images[t, b]) for t in range(intermediate_images.shape[0])]

        # Add real_ctrl and real_trt to the image list
        images = [real_ctrl_img] + intermediate_imgs + [real_trt_img]
        labels = ["Real Ctrl"] + [f"t={t:.2f}" for t in time_grid] + ["Real Trt"]

        # Create a grid for visualization
        
        # Determine grid size
        num_images = len(images)
        num_cols = (num_images + 4) // 5  # Auto-calculated columns

        # Create a grid for visualization
        fig, axes = plt.subplots(5, num_cols, figsize=(2 * num_cols, 10))
        fig.suptitle(f"{title} - Sample {b} - Target {y_trg[b].cpu().numpy()}", fontsize=16)

        # Fill the grid with images and labels
        for i in range(5 * num_cols):
            row, col = divmod(i, num_cols)
            if i < num_images:
                axes[row, col].imshow(images[i])
                axes[row, col].set_title(labels[i], fontsize=8)
            axes[row, col].axis("off")  # Turn off axis for empty cells

        # Save the resulting grid image for the current batch sample
        sample_save_path = save_dir / f"sample_{b}_interpolation_grid.png"
        plt.tight_layout()
        plt.savefig(sample_save_path, dpi=300)
        plt.close()