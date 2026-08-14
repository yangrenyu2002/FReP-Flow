# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
"""
Modified from https://github.com/openai/guided-diffusion/blob/main/guided_diffusion/unet.py
"""
import pdb
import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.nn import (
    avg_pool_nd,
    checkpoint,
    conv_nd,
    linear,
    normalization,
    timestep_embedding,
    zero_module,
)


class ConstantEmbedding(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.embedding_table = nn.Parameter(torch.empty((1, out_channels)))
        nn.init.uniform_(
            self.embedding_table, -(in_channels**0.5), in_channels**0.5
        )

    def forward(self, emb):
        return self.embedding_table.repeat(emb.shape[0], 1)


class AttentionPool2d(nn.Module):
    """
    Adapted from CLIP: https://github.com/openai/CLIP/blob/main/clip/model.py
    """

    def __init__(
        self,
        spacial_dim: int,
        embed_dim: int,
        num_heads_channels: int,
        output_dim: int = None,
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(
            torch.randn(embed_dim, spacial_dim**2 + 1) / embed_dim**0.5
        )
        self.qkv_proj = conv_nd(1, embed_dim, 3 * embed_dim, 1)
        self.c_proj = conv_nd(1, embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads)

    def forward(self, x):
        b, c, *_spatial = x.shape
        x = x.reshape(b, c, -1)  # NC(HW)
        x = torch.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)  # NC(HW+1)
        x = x + self.positional_embedding[None, :, :].to(x.dtype)  # NC(HW+1)
        x = self.qkv_proj(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x[:, :, 0]


class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=1
            )
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
        emb_off=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        if emb_off:
            self.emb_layers = ConstantEmbedding(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            )
        else:
            self.emb_layers = nn.Sequential(
                nn.SiLU(),
                linear(
                    emb_channels,
                    2 * self.out_channels
                    if use_scale_shift_norm
                    else self.out_channels,
                ),
            )

        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.
        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward,
            (x, emb),
            self.parameters(),
            self.use_checkpoint and self.training,
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h


class ControlSetAttentionPool(nn.Module):
    """Attention-pool K same-batch control features into one source feature map."""

    def __init__(self, channels):
        super().__init__()
        mid = max(channels // 4, 16)
        self.score = nn.Sequential(
            linear(channels, mid),
            nn.SiLU(),
            linear(mid, 1),
        )

    def forward(self, control_features):
        if control_features.dim() == 4:
            return control_features
        b, k, c, h, w = control_features.shape
        stats = control_features.mean(dim=(-1, -2))
        weights = torch.softmax(self.score(stats).squeeze(-1), dim=1)
        return (control_features * weights[:, :, None, None, None]).sum(dim=1)


class ControlAwareSkipInjection(nn.Module):
    """Lightweight CASI: control-to-skip injection with local spatial gating."""

    def __init__(self, channels, dims=2):
        super().__init__()
        self.channels = channels
        self.q = conv_nd(dims, channels, channels, 1)
        self.k = conv_nd(dims, channels, channels, 1)
        self.v = conv_nd(dims, channels, channels, 1)
        self.proj = zero_module(conv_nd(dims, channels, channels, 1))

    def forward(self, skip, control, weight=1.0):
        q = F.normalize(self.q(skip), dim=1)
        k = F.normalize(self.k(control), dim=1)
        attn = torch.sigmoid((q * k).sum(dim=1, keepdim=True) / math.sqrt(self.channels))
        injected = self.proj(self.v(control) * attn)
        return skip + weight * injected


class LightweightResidualControlAdapter(nn.Module):
    """Residual control adapter that preserves the original U-Net feature path."""

    def __init__(self, channels, reduction=4, dims=2, init_scale=0.05):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.reduce = conv_nd(dims, 2 * channels, hidden, 1)
        self.depthwise = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.SiLU()
        self.expand = zero_module(conv_nd(dims, hidden, channels, 1))
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, main, control):
        residual = torch.cat([main, control], dim=1)
        residual = self.reduce(residual)
        residual = self.depthwise(residual)
        residual = self.act(residual)
        residual = self.expand(residual)
        return main + self.res_scale * residual


class RBFKANLinear(nn.Module):
    """Small RBF-KAN linear layer for conditioning adapters."""

    def __init__(self, in_features, out_features, grid_size=8, init_scale=0.01):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.base = linear(in_features, out_features)
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size)
        )
        grid = torch.linspace(-2.0, 2.0, grid_size)
        self.register_buffer("grid", grid)
        self.gamma = 1.0 / max((grid[1] - grid[0]).item() ** 2, 1e-6)
        nn.init.normal_(self.base.weight, mean=0.0, std=init_scale)
        nn.init.zeros_(self.base.bias)
        nn.init.normal_(self.spline_weight, mean=0.0, std=init_scale)

    def forward(self, x):
        base = self.base(x)
        basis = torch.exp(-self.gamma * (x.unsqueeze(-1) - self.grid) ** 2)
        spline = torch.einsum("...ig,oig->...o", basis, self.spline_weight)
        return base + spline


class KANConditionAdapter(nn.Module):
    """Residual KAN adapter for perturbation/time conditioning embeddings."""

    def __init__(self, channels, grid_size=8, init_scale=0.01):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.kan = RBFKANLinear(
            channels,
            channels,
            grid_size=grid_size,
            init_scale=init_scale,
        )
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, emb):
        return emb + self.res_scale * self.kan(self.norm(emb))


class SpatialMambaBlock(nn.Module):
    """Lightweight Mamba-style bidirectional state mixer for bottleneck features."""

    def __init__(
        self,
        channels,
        expand=1,
        conv_kernel=5,
        init_scale=0.01,
    ):
        super().__init__()
        inner = int(channels * expand)
        self.norm = nn.LayerNorm(channels)
        self.in_proj = linear(channels, inner * 2)
        self.dwconv = nn.Conv1d(
            inner,
            inner,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=inner,
        )
        self.alpha_proj = linear(inner, inner)
        self.out_proj = zero_module(linear(inner, channels))
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def _scan(self, x, alpha):
        weighted = alpha * x
        denom = torch.cumsum(alpha, dim=1).clamp_min(1e-4)
        return torch.cumsum(weighted, dim=1) / denom

    def forward(self, x):
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)
        u, gate = self.in_proj(self.norm(seq)).chunk(2, dim=-1)
        u = self.dwconv(u.transpose(1, 2)).transpose(1, 2)
        u = F.silu(u)
        alpha = torch.sigmoid(self.alpha_proj(u))
        forward_state = self._scan(u, alpha)
        backward_state = torch.flip(
            self._scan(torch.flip(u, dims=[1]), torch.flip(alpha, dims=[1])),
            dims=[1],
        )
        mixed = 0.5 * (forward_state + backward_state)
        mixed = mixed * torch.sigmoid(gate)
        mixed = self.out_proj(mixed).transpose(1, 2).reshape(b, c, h, w)
        return x + self.res_scale * mixed


class BottleneckViTBlock(nn.Module):
    """Small ViT-style transformer block for low-resolution U-Net bottleneck maps."""

    def __init__(
        self,
        channels,
        num_heads=4,
        depth=1,
        mlp_ratio=2.0,
        init_scale=0.01,
    ):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.blocks = nn.ModuleList()
        hidden = int(channels * mlp_ratio)
        for _ in range(depth):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "norm1": nn.LayerNorm(channels),
                        "attn": nn.MultiheadAttention(
                            channels,
                            num_heads,
                            batch_first=True,
                        ),
                        "norm2": nn.LayerNorm(channels),
                        "mlp": nn.Sequential(
                            linear(channels, hidden),
                            nn.GELU(),
                            zero_module(linear(hidden, channels)),
                        ),
                    }
                )
            )
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x):
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)
        for block in self.blocks:
            attn_in = block["norm1"](seq)
            attn_out = block["attn"](attn_in, attn_in, attn_in, need_weights=False)[0]
            seq = seq + self.res_scale * attn_out
            seq = seq + self.res_scale * block["mlp"](block["norm2"](seq))
        return seq.transpose(1, 2).reshape(b, c, h, w)


class BottleneckREPAProjector(nn.Module):
    """Project low-resolution U-Net bottleneck features to phenotype space."""

    def __init__(self, channels, out_dim=198, hidden_dim=512):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.net = nn.Sequential(
            nn.LayerNorm(channels),
            linear(channels, hidden_dim),
            nn.SiLU(),
            linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        x = self.pool(x).flatten(1)
        return self.net(x)


class ControlGate(nn.Module):
    """Gate main U-Net features with features extracted from the source control image."""

    def __init__(self, channels, reduction=4, dims=2):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.net = nn.Sequential(
            conv_nd(dims, 2 * channels, mid, 1),
            nn.SiLU(),
            conv_nd(dims, mid, channels, 1),
        )

    def forward(self, main, control, weight=1.0):
        logits = self.net(torch.cat([main, control], dim=1))
        gate = torch.sigmoid(logits)
        fused = gate * main + (1.0 - gate) * control
        if weight == 1.0:
            return fused
        return main + weight * (fused - main)


class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.
    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
        self,
        channels,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        use_new_attention_order=False,
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        if use_new_attention_order:
            # split qkv before split heads
            self.attention = QKVAttention(self.num_heads)
        else:
            # split heads before split qkv
            self.attention = QKVAttentionLegacy(self.num_heads)

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        return checkpoint(
            self._forward,
            (x,),
            self.parameters(),
            self.use_checkpoint and self.training,
        )

    def _forward(self, x):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x))
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)


def count_flops_attn(model, _x, y):
    """
    A counter for the `thop` package to count the operations in an
    attention operation.
    Meant to be used like:
        macs, params = thop.profile(
            model,
            inputs=(inputs, timestamps),
            custom_ops={QKVAttention: QKVAttention.count_flops},
        )
    """
    b, c, *spatial = y[0].shape
    num_spatial = int(np.prod(spatial))
    # We perform two matmuls with the same number of ops.
    # The first computes the weight matrix, the second computes
    # the combination of the value vectors.
    matmul_ops = 2 * b * (num_spatial**2) * c
    model.total_ops += torch.DoubleTensor([matmul_ops])


class QKVAttentionLegacy(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum(
            "bct,bcs->bts", q * scale, k * scale
        )  # More stable with f16 than dividing afterwards
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = torch.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention and splits in a different order.
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (3 * H * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )  # More stable with f16 than dividing afterwards
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = torch.einsum(
            "bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length)
        )
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


@dataclass(eq=False)
class UNetModel(nn.Module):
    """
    The full UNet model with attention and timestep embedding.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param num_res_blocks: number of residual blocks per downsample.
    :param attention_resolutions: a collection of downsample rates at which
        attention will take place. May be a set, list, or tuple.
        For example, if this contains 4, then at 4x downsampling, attention
        will be used.
    :param dropout: the dropout probability.
    :param channel_mult: channel multiplier for each level of the UNet.
    :param conv_resample: if True, use learned convolutions for upsampling and
        downsampling.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param num_classes: if specified (as an int), then this model will be
        class-conditional with `num_classes` classes.
    :param use_checkpoint: use gradient checkpointing to reduce memory usage.
    :param num_heads: the number of attention heads in each attention layer.
    :param num_heads_channels: if specified, ignore num_heads and instead use
                               a fixed channel width per attention head.
    :param num_heads_upsample: works with num_heads to set a different number
                               of heads for upsampling. Deprecated.
    :param use_scale_shift_norm: use a FiLM-like conditioning mechanism.
    :param resblock_updown: use residual blocks for up/downsampling.
    :param use_new_attention_order: use a different attention pattern for potentially
                                    increased efficiency.
    """

    in_channels: int
    model_channels: int = 128
    out_channels: int = 3
    num_res_blocks: int = 2
    attention_resolutions: Tuple[int] = (1, 2, 2, 2)
    dropout: float = 0.0
    channel_mult: Tuple[int] = (1, 2, 4, 8)
    conv_resample: bool = True
    dims: int = 2
    num_classes: Optional[int] = None
    use_checkpoint: bool = False
    num_heads: int = 1
    num_head_channels: int = -1
    num_heads_upsample: int = -1
    use_scale_shift_norm: bool = False
    resblock_updown: bool = False
    use_new_attention_order: bool = False
    with_fourier_features: bool = False
    ignore_time: bool = False
    input_projection: bool = True
    use_control_injection: bool = False
    control_injection_weight: float = 1.0
    use_casi: bool = False
    use_lrca: bool = False
    lrca_init_scale: float = 0.05
    use_mamba: bool = False
    mamba_expand: int = 1
    mamba_kernel_size: int = 5
    mamba_init_scale: float = 0.01
    use_multiscale_mamba: bool = False
    multiscale_mamba_min_ds: int = 4
    multiscale_mamba_init_scale: float = 0.005
    use_kan: bool = False
    kan_grid_size: int = 8
    kan_init_scale: float = 0.01
    use_vit_bottleneck: bool = False
    vit_heads: int = 4
    vit_depth: int = 1
    vit_mlp_ratio: float = 2.0
    vit_init_scale: float = 0.01
    use_repa: bool = False
    repa_dim: int = 198
    repa_hidden_dim: int = 512
    use_ua_flow: bool = False
    ua_logvar_min: float = -6.0
    ua_logvar_max: float = 3.0
    condition_dim: int = 1224 # 1225 for cpg000, 1024 for bbbc021, 200 for rxrx1

    image_size: int = -1  # not used...
    _target_: str = "lib.models.gd_unet.UNetModel"

    def __post_init__(self):
        super().__init__()

        control_in_channels = self.in_channels
        if self.with_fourier_features:
            self.in_channels += 12

        if self.num_heads_upsample == -1:
            self.num_heads_upsample = self.num_heads

        self.time_embed_dim = self.model_channels * 4
        
        self.mol_embed_transform = nn.Linear(self.condition_dim, self.time_embed_dim)
        self.kan_condition_adapter = (
            KANConditionAdapter(
                self.time_embed_dim,
                grid_size=self.kan_grid_size,
                init_scale=self.kan_init_scale,
            )
            if self.use_kan
            else None
        )
        if self.ignore_time:
            self.time_embed = lambda x: torch.zeros(
                x.shape[0], self.time_embed_dim, device=x.device, dtype=x.dtype
            )
        else:
            self.time_embed = nn.Sequential(
                linear(self.model_channels, self.time_embed_dim),
                nn.SiLU(),
                linear(self.time_embed_dim, self.time_embed_dim),
            )

        if self.num_classes is not None:
            self.label_emb = nn.Embedding(
                self.num_classes + 1, self.time_embed_dim, padding_idx=self.num_classes
            )

        ch = input_ch = int(self.channel_mult[0] * self.model_channels)
        if self.input_projection:
            self.input_blocks = nn.ModuleList(
                [
                    TimestepEmbedSequential(
                        conv_nd(self.dims, self.in_channels, ch, 3, padding=1)
                    )
                ]
            )
        else:
            self.input_blocks = nn.ModuleList(
                [TimestepEmbedSequential(torch.nn.Identity())]
            )
        self._feature_size = ch
        input_block_chans = [ch]
        input_block_output_chans = [ch]
        input_block_downsample_rates = [1]
        ds = 1
        for level, mult in enumerate(self.channel_mult):
            for _ in range(self.num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        self.time_embed_dim,
                        self.dropout,
                        out_channels=int(mult * self.model_channels),
                        dims=self.dims,
                        use_checkpoint=self.use_checkpoint,
                        use_scale_shift_norm=self.use_scale_shift_norm,
                        emb_off=self.ignore_time and self.num_classes is None,
                    )
                ]
                ch = int(mult * self.model_channels)
                if ds in self.attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=self.use_checkpoint,
                            num_heads=self.num_heads,
                            num_head_channels=self.num_head_channels,
                            use_new_attention_order=self.use_new_attention_order,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
                input_block_output_chans.append(ch)
                input_block_downsample_rates.append(ds)
            if level != len(self.channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            self.time_embed_dim,
                            self.dropout,
                            out_channels=out_ch,
                            dims=self.dims,
                            use_checkpoint=self.use_checkpoint,
                            use_scale_shift_norm=self.use_scale_shift_norm,
                            down=True,
                            emb_off=self.ignore_time and self.num_classes is None,
                        )
                        if self.resblock_updown
                        else Downsample(
                            ch, self.conv_resample, dims=self.dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                input_block_output_chans.append(ch)
                input_block_downsample_rates.append(ds * 2)
                ds *= 2
                self._feature_size += ch

        self.input_mamba_blocks = nn.ModuleList(
            [
                SpatialMambaBlock(
                    block_ch,
                    expand=self.mamba_expand,
                    conv_kernel=self.mamba_kernel_size,
                    init_scale=self.multiscale_mamba_init_scale,
                )
                if self.use_multiscale_mamba
                and block_ds >= self.multiscale_mamba_min_ds
                else nn.Identity()
                for block_ch, block_ds in zip(
                    input_block_output_chans, input_block_downsample_rates
                )
            ]
        )

        if self.use_control_injection:
            self.control_stem = conv_nd(self.dims, control_in_channels, input_ch, 3, padding=1)
            self.control_set_pool = ControlSetAttentionPool(input_ch)
            self.control_adapters = nn.ModuleList(
                [conv_nd(self.dims, input_ch, block_ch, 1) for block_ch in input_block_output_chans]
            )
            self.control_gates = nn.ModuleList(
                [ControlGate(block_ch, dims=self.dims) for block_ch in input_block_output_chans]
            )
            self.control_skip_injectors = nn.ModuleList(
                [ControlAwareSkipInjection(block_ch, dims=self.dims) for block_ch in input_block_output_chans]
            )
            self.control_residual_adapters = nn.ModuleList(
                [
                    LightweightResidualControlAdapter(
                        block_ch,
                        dims=self.dims,
                        init_scale=self.lrca_init_scale,
                    )
                    for block_ch in input_block_output_chans
                ]
            )
        else:
            self.control_stem = None
            self.control_set_pool = None
            self.control_adapters = nn.ModuleList()
            self.control_gates = nn.ModuleList()
            self.control_skip_injectors = nn.ModuleList()
            self.control_residual_adapters = nn.ModuleList()

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                self.time_embed_dim,
                self.dropout,
                dims=self.dims,
                use_checkpoint=self.use_checkpoint,
                use_scale_shift_norm=self.use_scale_shift_norm,
                emb_off=self.ignore_time and self.num_classes is None,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=self.use_checkpoint,
                num_heads=self.num_heads,
                num_head_channels=self.num_head_channels,
                use_new_attention_order=self.use_new_attention_order,
            ),
            ResBlock(
                ch,
                self.time_embed_dim,
                self.dropout,
                dims=self.dims,
                use_checkpoint=self.use_checkpoint,
                use_scale_shift_norm=self.use_scale_shift_norm,
                emb_off=self.ignore_time and self.num_classes is None,
            ),
        )
        self.vit_bottleneck = (
            BottleneckViTBlock(
                ch,
                num_heads=self.vit_heads,
                depth=self.vit_depth,
                mlp_ratio=self.vit_mlp_ratio,
                init_scale=self.vit_init_scale,
            )
            if self.use_vit_bottleneck
            else nn.Identity()
        )
        self.mamba_bottleneck = (
            SpatialMambaBlock(
                ch,
                expand=self.mamba_expand,
                conv_kernel=self.mamba_kernel_size,
                init_scale=self.mamba_init_scale,
            )
            if self.use_mamba
            else nn.Identity()
        )
        self.repa_projector = (
            BottleneckREPAProjector(
                ch,
                out_dim=self.repa_dim,
                hidden_dim=self.repa_hidden_dim,
            )
            if self.use_repa
            else None
        )
        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(self.channel_mult))[::-1]:
            for i in range(self.num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        self.time_embed_dim,
                        self.dropout,
                        out_channels=int(self.model_channels * mult),
                        dims=self.dims,
                        use_checkpoint=self.use_checkpoint,
                        use_scale_shift_norm=self.use_scale_shift_norm,
                        emb_off=self.ignore_time and self.num_classes is None,
                    )
                ]
                ch = int(self.model_channels * mult)
                if ds in self.attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=self.use_checkpoint,
                            num_heads=self.num_heads_upsample,
                            num_head_channels=self.num_head_channels,
                            use_new_attention_order=self.use_new_attention_order,
                        )
                    )
                if level and i == self.num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            self.time_embed_dim,
                            self.dropout,
                            out_channels=out_ch,
                            dims=self.dims,
                            use_checkpoint=self.use_checkpoint,
                            use_scale_shift_norm=self.use_scale_shift_norm,
                            up=True,
                            emb_off=self.ignore_time and self.num_classes is None,
                        )
                        if self.resblock_updown
                        else Upsample(
                            ch, self.conv_resample, dims=self.dims, out_channels=out_ch
                        )
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        model_out_channels = self.out_channels * 2 if self.use_ua_flow else self.out_channels
        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(self.dims, input_ch, model_out_channels, 3, padding=1)),
        )

    def forward(self, x, timesteps, extra):
        """
        Apply the model to an input batch.
        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param y: an [N] Tensor of labels, if class-conditional.
        :return: an [N x C x ...] Tensor of outputs.
        """
        if self.with_fourier_features:
            z_f = base2_fourier_features(x, start=6, stop=8, step=1)
            x = torch.cat([x, z_f], dim=1)

        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels).to(x))

        if self.ignore_time:
            emb = emb * 0.0

        if self.num_classes and "label" not in extra:
            # Hack to deal with ddp find_unused_parameters not working with activation checkpointing...
            # self.num_classes corresponds to the pad index of the embedding table
            extra["label"] = torch.full(
                (x.size(0),), self.num_classes, dtype=torch.long, device=x.device
            )

        if self.num_classes is not None and "label" in extra:
            y = extra["label"]
            assert (
                y.shape == x.shape[:1]
            ), f"Labels have shape {y.shape}, which does not match the batch dimension of the input {x.shape}"
            emb = emb + self.label_emb(y)

        h = x
        control_h = None
        if self.use_control_injection and "control_conditioning" in extra:
            control_raw = extra["control_conditioning"].type(x.dtype)
            if control_raw.dim() == 5:
                b, k, c, h_ctrl, w_ctrl = control_raw.shape
                control_flat = control_raw.reshape(b * k, c, h_ctrl, w_ctrl)
                control_h = self.control_stem(control_flat)
                _, ch_ctrl, h_feat, w_feat = control_h.shape
                control_h = control_h.reshape(b, k, ch_ctrl, h_feat, w_feat)
                control_h = self.control_set_pool(control_h)
            else:
                control_h = self.control_set_pool(self.control_stem(control_raw))
        # import pdb; pdb.set_trace()
        if "concat_conditioning" in extra:
            # h = torch.cat([x, extra["concat_conditioning"]], dim=1)
            mol_embedding = self.mol_embed_transform(extra["concat_conditioning"])
            if self.kan_condition_adapter is not None:
                mol_embedding = self.kan_condition_adapter(mol_embedding)
            emb = emb + mol_embedding

        for block_idx, module in enumerate(self.input_blocks):
            h = module(h, emb)
            if control_h is not None:
                control_feat = control_h
                if control_feat.shape[2:] != h.shape[2:]:
                    control_feat = F.interpolate(control_feat, size=h.shape[2:], mode="nearest")
                control_feat = self.control_adapters[block_idx](control_feat)
                if self.use_lrca:
                    h = self.control_residual_adapters[block_idx](h, control_feat)
                else:
                    h = self.control_gates[block_idx](
                        h,
                        control_feat,
                        weight=self.control_injection_weight,
                    )
                    if self.use_casi:
                        h = self.control_skip_injectors[block_idx](
                            h,
                            control_feat,
                            weight=self.control_injection_weight,
                        )
            h = self.input_mamba_blocks[block_idx](h)
            hs.append(h)
        h = self.middle_block(h, emb)
        h = self.vit_bottleneck(h)
        h = self.mamba_bottleneck(h)
        repa_pred = None
        if extra.get("return_repa", False) and self.repa_projector is not None:
            repa_pred = self.repa_projector(h)
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, emb)
        h = h.type(x.dtype)
        result = self.out(h)
        if self.use_ua_flow:
            velocity, logvar = torch.chunk(result, 2, dim=1)
            logvar = torch.clamp(logvar, min=self.ua_logvar_min, max=self.ua_logvar_max)
            result = (velocity, logvar)
        if repa_pred is not None:
            return result, repa_pred
        return result


# Based on https://github.com/google-research/vdm/blob/main/model_vdm.py
def base2_fourier_features(
    inputs: torch.Tensor, start: int = 0, stop: int = 8, step: int = 1
) -> torch.Tensor:
    freqs = torch.arange(start, stop, step, device=inputs.device, dtype=inputs.dtype)

    # Create Base 2 Fourier features
    w = 2.0**freqs * 2 * np.pi
    w = torch.tile(w[None, :], (1, inputs.size(1)))

    # Compute features
    h = torch.repeat_interleave(inputs, len(freqs), dim=1)
    h = w[:, :, None, None] * h
    h = torch.cat([torch.sin(h), torch.cos(h)], dim=1)
    return h
