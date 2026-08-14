# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import gc
import logging
import math
import random
import time
from typing import Iterable
from training.dataloader import CellDataLoader
import torch
import torch.nn.functional as F
from flow_matching.path import CondOTProbPath, MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from models.ema import EMA
from torch.nn.parallel import DistributedDataParallel
from torchmetrics.aggregation import MeanMetric
from tqdm import tqdm
from training.grad_scaler import NativeScalerWithGradNormCount

logger = logging.getLogger(__name__)

MASK_TOKEN = 256
PRINT_FREQUENCY = 50



def phenotype_features(x: torch.Tensor) -> torch.Tensor:
    """Cheap differentiable phenotype proxy for quick ablations.

    For the final paper this can be replaced by a frozen Cell Painting encoder.
    """
    pooled = F.adaptive_avg_pool2d(x, output_size=(8, 8)).flatten(1)
    mean = x.mean(dim=(2, 3))
    std = x.std(dim=(2, 3), unbiased=False)
    return torch.cat([pooled, mean, std], dim=1)


def get_control_reference(control_images: torch.Tensor) -> torch.Tensor:
    if control_images.dim() == 5:
        return control_images.mean(dim=1)
    return control_images


def phenotype_delta_loss(x_hat, x_real_trt, control_images):
    control_ref = get_control_reference(control_images)
    phi_ctrl = phenotype_features(control_ref)
    delta_gen = phenotype_features(x_hat) - phi_ctrl
    delta_real = phenotype_features(x_real_trt) - phi_ctrl
    return 1.0 - F.cosine_similarity(delta_gen, delta_real, dim=1).mean(), delta_gen, delta_real



def repa_alignment_loss(repa_pred, x_real_trt):
    target = phenotype_features(x_real_trt).detach().to(repa_pred.dtype)
    repa_pred = F.normalize(repa_pred, dim=1)
    target = F.normalize(target, dim=1)
    return 1.0 - F.cosine_similarity(repa_pred, target, dim=1).mean()


def normalize_mta_timesteps(mta_timesteps):
    if isinstance(mta_timesteps, str):
        mta_timesteps = [v.strip() for v in mta_timesteps.split(",") if v.strip()]
    values = []
    for value in mta_timesteps:
        value = float(value)
        value = min(max(value, 0.0001), 1.0)
        values.append(value)
    return values


def multi_timestep_repa_loss(
    model,
    path,
    x_0,
    x_real_trt,
    conditioning,
    mta_timesteps,
    initial_repa_pred=None,
):
    repa_predictions = []
    if initial_repa_pred is not None:
        repa_predictions.append(initial_repa_pred)

    mta_conditioning = dict(conditioning)
    mta_conditioning["return_repa"] = True
    for timestep in normalize_mta_timesteps(mta_timesteps):
        t_aux = torch.full(
            (x_0.shape[0],),
            fill_value=timestep,
            device=x_0.device,
            dtype=torch.float32,
        )
        path_sample = path.sample(t=t_aux, x_0=x_0, x_1=x_real_trt)
        aux_output = model(path_sample.x_t, t_aux, extra=mta_conditioning)
        _, _, aux_repa_pred = unpack_model_output(aux_output)
        if aux_repa_pred is not None:
            repa_predictions.append(aux_repa_pred)

    if not repa_predictions:
        return x_real_trt.sum() * 0.0
    aggregated_repa = torch.stack(repa_predictions, dim=0).mean(dim=0)
    return repa_alignment_loss(aggregated_repa, x_real_trt)

def delta_contrastive_loss(delta_gen, delta_real, labels, temperature=0.2):
    labels = labels.view(-1)
    logits = F.normalize(delta_gen, dim=1) @ F.normalize(delta_real, dim=1).t()
    logits = logits / max(float(temperature), 1e-6)
    positive = labels[:, None].eq(labels[None, :])
    positive.fill_diagonal_(False)
    if not positive.any():
        return logits.sum() * 0.0
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    per_sample = -(log_prob * positive.float()).sum(dim=1) / positive.float().sum(dim=1).clamp_min(1.0)
    valid = positive.any(dim=1)
    return per_sample[valid].mean()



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


def frequency_residual_flow_loss(
    pred_velocity,
    target_velocity,
    kernel_size=9,
    low_weight=0.25,
    high_weight=1.0,
):
    pred_low = low_frequency_component(pred_velocity, kernel_size=kernel_size)
    target_low = low_frequency_component(target_velocity, kernel_size=kernel_size)
    pred_high = pred_velocity - pred_low
    target_high = target_velocity - target_low
    low_loss = torch.pow(pred_low - target_low, 2).mean()
    high_loss = torch.pow(pred_high - target_high, 2).mean()
    return float(low_weight) * low_loss + float(high_weight) * high_loss

def unpack_model_output(model_output):
    repa_pred = None
    logvar = None
    if isinstance(model_output, tuple):
        first = model_output[0]
        if isinstance(first, tuple):
            pred_velocity, logvar = first
            if len(model_output) > 1:
                repa_pred = model_output[1]
        elif len(model_output) == 2 and torch.is_tensor(model_output[1]) and model_output[1].dim() == first.dim():
            pred_velocity, logvar = model_output
        else:
            pred_velocity, repa_pred = model_output
    else:
        pred_velocity = model_output
    return pred_velocity, logvar, repa_pred


def ua_flow_loss(pred_velocity, target_velocity, logvar, nll_weight=1.0, mse_weight=0.0):
    squared_error = torch.pow(pred_velocity - target_velocity, 2)
    ua_loss = 0.5 * (torch.exp(-logvar) * squared_error + logvar).mean()
    if mse_weight > 0.0:
        ua_loss = nll_weight * ua_loss + mse_weight * squared_error.mean()
    else:
        ua_loss = nll_weight * ua_loss
    return ua_loss

def skewed_timestep_sample(num_samples: int, device: torch.device) -> torch.Tensor:
    P_mean = -1.2
    P_std = 1.2
    rnd_normal = torch.randn((num_samples,), device=device)
    sigma = (rnd_normal * P_std + P_mean).exp()
    time = 1 / (1 + sigma)
    time = torch.clip(time, min=0.0001, max=1.0)
    return time


def my_train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    lr_schedule: torch.torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
    loss_scaler: NativeScalerWithGradNormCount,
    args: argparse.Namespace,
    datamodule: CellDataLoader,
    use_initial: int,
):
    gc.collect()
    model.train(True)
    batch_loss = MeanMetric().to(device, non_blocking=True)
    epoch_loss = MeanMetric().to(device, non_blocking=True)

    accum_iter = args.accum_iter
    if args.discrete_flow_matching:
        scheduler = PolynomialConvexScheduler(n=3.0)
        path = MixtureDiscreteProbPath(scheduler=scheduler)
    else:
        path = CondOTProbPath()

    progress_bar = tqdm(
        enumerate(data_loader),
        total=len(data_loader),
        desc=f"train epoch {epoch}",
        dynamic_ncols=True,
        leave=False,
    )
    for data_iter_step, batch in progress_bar:
        if data_iter_step % accum_iter == 0:
            optimizer.zero_grad()
            batch_loss.reset()
            if data_iter_step > 0 and args.test_run:
                break
        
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
        conditioning = {}
        if getattr(args, "control_injection", False):
            conditioning["control_conditioning"] = x_ctrl_set
        if getattr(args, "repa_weight", 0.0) > 0.0 or getattr(args, "mta_repa_weight", 0.0) > 0.0:
            conditioning["return_repa"] = True
        if torch.rand(1) >= args.class_drop_prob:
            conditioning["concat_conditioning"] = z_emb_trg
        
        if args.discrete_flow_matching:
            samples = (samples * 255.0).to(torch.long)
            t = torch.torch.rand(samples.shape[0]).to(device)
            x_0 = (
                torch.zeros(samples.shape, dtype=torch.long, device=device) + MASK_TOKEN
            )
            path_sample = path.sample(t=t, x_0=x_0, x_1=samples)

            logits = model(path_sample.x_t, t=t, extra=conditioning)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape([-1, 257]), samples.reshape([-1])
            ).mean()
        else:
            if args.skewed_timesteps:
                t = skewed_timestep_sample(x_real_ctrl.shape[0], device=device)
            else:
                t = torch.torch.rand(x_real_ctrl.shape[0]).to(device)
            if use_initial == 1:
                x_0 = x_real_ctrl
            elif use_initial == 2:
                p_r = random.random()
                if p_r > args.noise_prob:
                    x_0 = x_real_ctrl
                else:
                    x_0 = x_real_ctrl + torch.randn(x_real_ctrl.shape, dtype=torch.float32, device=device) * args.noise_level
            else:
                x_0 = torch.randn(x_real_ctrl.shape, dtype=torch.float32, device=device)
            
            path_sample = path.sample(t=t, x_0=x_0, x_1=x_real_trt)
            x_t = path_sample.x_t
            u_t = path_sample.dx_t

            with torch.cuda.amp.autocast():
                model_output = model(x_t, t, extra=conditioning)
                pred_velocity, logvar, repa_pred = unpack_model_output(model_output)
                mse_loss = torch.pow(pred_velocity - u_t, 2).mean()
                if getattr(args, "use_ua_flow", False) and logvar is not None:
                    flow_loss = ua_flow_loss(
                        pred_velocity,
                        u_t,
                        logvar,
                        nll_weight=getattr(args, "ua_nll_weight", 1.0),
                        mse_weight=getattr(args, "ua_mse_weight", 0.0),
                    )
                else:
                    flow_loss = mse_loss
                loss = flow_loss
                freq_weight = getattr(args, "freq_flow_weight", 0.0)
                if freq_weight > 0.0:
                    freq_loss = frequency_residual_flow_loss(
                        pred_velocity,
                        u_t,
                        kernel_size=getattr(args, "freq_kernel_size", 9),
                        low_weight=getattr(args, "freq_low_weight", 0.25),
                        high_weight=getattr(args, "freq_high_weight", 1.0),
                    )
                    loss = loss + freq_weight * freq_loss
                repa_weight = getattr(args, "repa_weight", 0.0)
                if repa_weight > 0.0 and repa_pred is not None:
                    loss = loss + repa_weight * repa_alignment_loss(repa_pred, x_real_trt)
                mta_repa_weight = getattr(args, "mta_repa_weight", 0.0)
                if mta_repa_weight > 0.0:
                    mta_loss = multi_timestep_repa_loss(
                        model,
                        path,
                        x_0,
                        x_real_trt,
                        conditioning,
                        getattr(args, "mta_timesteps", [0.25, 0.5, 0.75]),
                        initial_repa_pred=repa_pred,
                    )
                    loss = loss + mta_repa_weight * mta_loss
                delta_weight = getattr(args, "phenotype_delta_weight", 0.0)
                contrast_weight = getattr(args, "delta_contrast_weight", 0.0)
                if delta_weight > 0.0 or contrast_weight > 0.0:
                    x_hat = x_0 + pred_velocity
                    delta_loss, delta_gen, delta_real = phenotype_delta_loss(
                        x_hat,
                        x_real_trt,
                        x_ctrl_set,
                    )
                    loss = loss + delta_weight * delta_loss
                    if contrast_weight > 0.0:
                        contrast_loss = delta_contrastive_loss(
                            delta_gen,
                            delta_real,
                            y_trg,
                            temperature=getattr(args, "delta_temperature", 0.2),
                        )
                        loss = loss + contrast_weight * contrast_loss

        loss_value = loss.item()
        batch_loss.update(loss)
        epoch_loss.update(loss)

        if not math.isfinite(loss_value):
            raise ValueError(f"Loss is {loss_value}, stopping training")

        loss /= accum_iter

        apply_update = (data_iter_step + 1) % accum_iter == 0
        loss_scaler(
            loss,
            optimizer,
            parameters=model.parameters(),
            update_grad=apply_update,
        )
        if apply_update and isinstance(model, EMA):
            model.update_ema()
        elif (
            apply_update
            and isinstance(model, DistributedDataParallel)
            and isinstance(model.module, EMA)
        ):
            model.module.update_ema()

        lr = optimizer.param_groups[0]["lr"]
        if data_iter_step % PRINT_FREQUENCY == 0:
            progress_bar.set_postfix(
                loss=f"{float(batch_loss.compute().detach().cpu()):.4f}",
                lr=f"{lr:.2e}",
            )

    lr_schedule.step()
    return {"loss": float(epoch_loss.compute().detach().cpu())}
