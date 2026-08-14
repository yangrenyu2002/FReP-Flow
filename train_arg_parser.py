# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import json
import logging

from models.model_configs import MODEL_CONFIGS
from torchdiffeq._impl.odeint import SOLVERS

logger = logging.getLogger(__name__)


def get_args_parser():
    parser = argparse.ArgumentParser("Image dataset training", add_help=False)
    parser.add_argument(
        "--batch_size",
        default=32,
        type=int,
        help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus",
    )
    parser.add_argument("--epochs", default=921, type=int)
    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)",
    )

    # Optimizer parameters
    parser.add_argument(
        "--lr",
        type=float,
        default=0.0001,
        help="learning rate (absolute lr)",
    )
    parser.add_argument(
        "--optimizer_betas",
        nargs="+",
        type=float,
        default=[0.9, 0.95],
        help="learning rate (absolute lr)",
    )
    parser.add_argument(
        "--decay_lr",
        action="store_true",
        help="Adds a linear decay to the lr during training.",
    )
    parser.add_argument(
        "--class_drop_prob",
        type=float,
        default=0.2,
        help="Probability to drop conditioning during training",
    )
    parser.add_argument(
        "--skewed_timesteps",
        action="store_true",
        help="Use skewed timestep sampling proposed in the EDM paper: https://arxiv.org/abs/2206.00364.",
    )
    parser.add_argument(
        "--edm_schedule",
        action="store_true",
        help="Use the alternative time discretization during sampling proposed in the EDM paper: https://arxiv.org/abs/2206.00364.",
    )
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="When evaluating, use the model Exponential Moving Average weights.",
    )
    parser.add_argument(
        "--control_injection",
        action="store_true",
        help="Inject the same-batch control image into the U-Net encoder with gated multi-scale fusion.",
    )
    parser.add_argument(
        "--control_injection_weight",
        type=float,
        default=1.0,
        help="Strength of gated control feature injection. 0 disables its effect while keeping the module present.",
    )
    parser.add_argument(
        "--control_set_size",
        type=int,
        default=1,
        help="Number of same-batch control images sampled for control-set conditioning.",
    )
    parser.add_argument(
        "--use_casi",
        action="store_true",
        help="Use lightweight control-aware skip injection after gated control fusion.",
    )
    parser.add_argument(
        "--use_lrca",
        action="store_true",
        help="Use lightweight residual control adapters instead of strong control feature fusion.",
    )
    parser.add_argument(
        "--lrca_init_scale",
        type=float,
        default=0.05,
        help="Initial residual scale for lightweight residual control adapters.",
    )
    parser.add_argument(
        "--use_mamba",
        action="store_true",
        help="Use a lightweight Mamba-style state mixer at the U-Net bottleneck.",
    )
    parser.add_argument(
        "--mamba_expand",
        type=int,
        default=1,
        help="Expansion ratio for the lightweight Mamba bottleneck block.",
    )
    parser.add_argument(
        "--mamba_kernel_size",
        type=int,
        default=5,
        help="Depthwise sequence convolution kernel size in the Mamba bottleneck block.",
    )
    parser.add_argument(
        "--mamba_init_scale",
        type=float,
        default=0.01,
        help="Initial residual scale for the Mamba bottleneck block.",
    )
    parser.add_argument(
        "--use_multiscale_mamba",
        action="store_true",
        help="Use lightweight Mamba blocks on low-resolution U-Net encoder features.",
    )
    parser.add_argument(
        "--multiscale_mamba_min_ds",
        type=int,
        default=4,
        help="Minimum encoder downsample rate where multi-scale Mamba is applied.",
    )
    parser.add_argument(
        "--multiscale_mamba_init_scale",
        type=float,
        default=0.005,
        help="Initial residual scale for multi-scale encoder Mamba blocks.",
    )
    parser.add_argument(
        "--use_kan",
        action="store_true",
        help="Use a residual RBF-KAN adapter on perturbation conditioning embeddings.",
    )
    parser.add_argument(
        "--kan_grid_size",
        type=int,
        default=8,
        help="Number of RBF grid points for the KAN condition adapter.",
    )
    parser.add_argument(
        "--kan_init_scale",
        type=float,
        default=0.01,
        help="Initial residual scale and weight std for the KAN condition adapter.",
    )

    parser.add_argument(
        "--use_vit_bottleneck",
        action="store_true",
        help="Use a lightweight ViT-style transformer block at the U-Net bottleneck.",
    )
    parser.add_argument(
        "--vit_heads",
        type=int,
        default=4,
        help="Number of attention heads in the ViT bottleneck block.",
    )
    parser.add_argument(
        "--vit_depth",
        type=int,
        default=1,
        help="Number of transformer layers in the ViT bottleneck block.",
    )
    parser.add_argument(
        "--vit_mlp_ratio",
        type=float,
        default=2.0,
        help="MLP expansion ratio in the ViT bottleneck block.",
    )
    parser.add_argument(
        "--vit_init_scale",
        type=float,
        default=0.01,
        help="Initial residual scale for the ViT bottleneck block.",
    )

    parser.add_argument(
        "--use_ua_flow",
        action="store_true",
        help="Use uncertainty-aware flow matching with velocity and log-variance prediction.",
    )
    parser.add_argument(
        "--ua_logvar_min",
        type=float,
        default=-6.0,
        help="Minimum clamped log-variance for UA-Flow.",
    )
    parser.add_argument(
        "--ua_logvar_max",
        type=float,
        default=3.0,
        help="Maximum clamped log-variance for UA-Flow.",
    )
    parser.add_argument(
        "--ua_nll_weight",
        type=float,
        default=1.0,
        help="Weight for the heteroscedastic UA-Flow loss term.",
    )
    parser.add_argument(
        "--ua_mse_weight",
        type=float,
        default=0.0,
        help="Optional plain MSE anchor mixed with the UA-Flow loss.",
    )

    parser.add_argument(
        "--use_repa",
        action="store_true",
        help="Use REPA-style bottleneck representation alignment during training.",
    )
    parser.add_argument(
        "--repa_weight",
        type=float,
        default=0.0,
        help="Weight for REPA-style phenotype representation alignment loss.",
    )
    parser.add_argument(
        "--repa_dim",
        type=int,
        default=198,
        help="Target phenotype proxy dimension for REPA alignment.",
    )
    parser.add_argument(
        "--repa_hidden_dim",
        type=int,
        default=512,
        help="Hidden dimension of the REPA bottleneck projector.",
    )
    parser.add_argument(
        "--mta_repa_weight",
        type=float,
        default=0.0,
        help="Weight for multi-timestep REPA-style phenotype aggregation loss.",
    )
    parser.add_argument(
        "--mta_timesteps",
        nargs="+",
        type=float,
        default=[0.25, 0.5, 0.75],
        help="Extra timesteps used by multi-timestep phenotype aggregation.",
    )

    parser.add_argument(
        "--freq_flow_weight",
        type=float,
        default=0.0,
        help="Weight for frequency/residual velocity alignment loss.",
    )
    parser.add_argument(
        "--freq_low_weight",
        type=float,
        default=0.25,
        help="Low-frequency component weight inside frequency/residual flow loss.",
    )
    parser.add_argument(
        "--freq_high_weight",
        type=float,
        default=1.0,
        help="High-frequency residual component weight inside frequency/residual flow loss.",
    )
    parser.add_argument(
        "--freq_kernel_size",
        type=int,
        default=9,
        help="Average-pooling kernel size used for low-frequency decomposition.",
    )

    parser.add_argument(
        "--phenotype_delta_weight",
        type=float,
        default=0.0,
        help="Weight for phenotype-delta guidance loss.",
    )
    parser.add_argument(
        "--delta_contrast_weight",
        type=float,
        default=0.0,
        help="Weight for supervised cross-sample phenotype-delta contrastive loss.",
    )
    parser.add_argument(
        "--delta_temperature",
        type=float,
        default=0.2,
        help="Temperature for phenotype-delta contrastive loss.",
    )

    # Dataset parameters
    parser.add_argument(
        "--dataset",
        default=list(MODEL_CONFIGS.keys())[0],
        type=str,
        choices=list(MODEL_CONFIGS.keys()),
        help="Dataset to use.",
    )
    parser.add_argument(
        "--data_path",
        default="./data/image_generation",
        type=str,
        help="imagenet root folder with train, val and test subfolders",
    )

    parser.add_argument(
        "--output_dir",
        default="./output_dir",
        help="path where to save, empty for no saving",
    )
    parser.add_argument(
        "--ode_method",
        default="midpoint",
        choices=list(SOLVERS.keys()) + ["edm_heun"],
        help="ODE solver used to generate samples.",
    )
    parser.add_argument(
        "--ode_options",
        default='{"step_size": 0.01}',
        type=json.loads,
        help="ODE solver options. Eg. the midpoint solver requires step-size, dopri5 has no options to set.",
    )
    parser.add_argument(
        "--sym",
        default=0.0,
        type=float,
        help="Symmetric term for sampling the discrete flow.",
    )
    parser.add_argument(
        "--temp",
        default=1.0,
        type=float,
        help="Temperature for sampling the discrete flow.",
    )
    parser.add_argument(
        "--sym_func",
        action="store_true",
        help="Use a fixed function for the symmetric term in the discrete flow.",
    )
    parser.add_argument(
        "--sampling_dtype",
        default="float32",
        choices=["float32", "float64"],
        help="Solver dtype for sampling the discrete flow.",
    )
    parser.add_argument(
        "--cfg_scale",
        default=0.2,
        type=float,
        help="Classifier-free guidance scale for generating samples.",
    )
    parser.add_argument(
        "--cfg_zero_steps",
        default=0,
        type=int,
        help="Number of initial ODE function evaluations that disable classifier-free guidance during sampling.",
    )
    parser.add_argument(
        "--cfg_ramp_steps",
        default=0,
        type=int,
        help="Number of ODE function evaluations used to linearly ramp CFG after cfg_zero_steps.",
    )
    parser.add_argument(
        "--cfg_star_scale",
        default=1.0,
        type=float,
        help="Multiplier applied to the CFG correction term during sampling.",
    )
    parser.add_argument(
        "--freq_guidance_scale",
        default=0.0,
        type=float,
        help="Sampling-time high-frequency velocity guidance scale.",
    )
    parser.add_argument(
        "--freq_guidance_start",
        default=0.5,
        type=float,
        help="Start timestep for frequency-aware sampling guidance.",
    )
    parser.add_argument(
        "--freq_guidance_kernel_size",
        default=9,
        type=int,
        help="Average-pooling kernel size for frequency-aware sampling guidance.",
    )
    parser.add_argument(
        "--fid_samples",
        default=50000,
        type=int,
        help="number of synthetic samples for FID evaluations",
    )
    parser.add_argument(
        "--device", default="cuda", help="device to use for training / testing"
    )
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", default="", help="resume from checkpoint")

    parser.add_argument(
        "--start_epoch",
        default=0,
        type=int,
        metavar="N",
        help="start epoch (used when resumed from checkpoint)",
    )
    parser.add_argument(
        "--eval_only", action="store_true", help="No training, only run evaluation"
    )
    parser.add_argument(
        "--eval_frequency",
        default=50,
        type=int,
        help="Frequency (in number of epochs) for running FID evaluation. -1 to never run evaluation.",
    )
    parser.add_argument(
        "--compute_fid",
        action="store_true",
        help="Whether to compute FID in the evaluation loop. When disabled, the evaluation loop still runs and saves snapshots, but skips the FID computation.",
    )
    parser.add_argument(
        "--save_fid_samples",
        action="store_true",
        help="Save all samples generated for FID computation.",
    )
    parser.add_argument("--num_workers", default=10, type=int)
    parser.add_argument(
        "--pin_mem",
        action="store_true",
        help="Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.",
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)
    # distributed training parameters
    parser.add_argument(
        "--world_size", default=1, type=int, help="number of distributed processes"
    )
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument(
        "--dist_url", default="env://", help="url used to set up distributed training"
    )
    parser.add_argument(
        "--test_run",
        action="store_true",
        help="Only run one batch of training and evaluation.",
    )
    parser.add_argument(
        "--discrete_flow_matching",
        action="store_true",
        help="Train discrete flow matching model.",
    )
    parser.add_argument(
        "--discrete_fm_steps",
        default=1024,
        type=int,
        help="Number of sampling steps for discrete FM.",
    )
    parser.add_argument(
        "--config",
        default="bbbc021_all",
        type=str,
        help="Path to a configuration file with additional arguments.",
    )
    parser.add_argument(
        "--use_initial",
        default=0,
        type=int,
        help="Use the initial state as input to the ODE (0 no use, 1 use, 2 use w/ noise).",
    )
    parser.add_argument(
        "--interpolate",
        action="store_true",
        help="Save the interpolate image between initial and target",
    )
    parser.add_argument(
        "--iter_ctrl",
        action="store_true",
        help="Iterate over control samples or target image",
    )
    parser.add_argument(
        "--noise_level",
        type=float,
        default=0.2,
        help="Noise level for the control image.",
    )
    parser.add_argument(
        "--noise_prob",
        type=float,
        default=0.5,
    )
    return parser
