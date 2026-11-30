"""The U-Net: given a noisy image and a timestep, output an image-shaped tensor.

DDPM uses that output as the predicted noise. Flow matching will reuse this same
network to predict a velocity, which keeps the comparison between methods fair.

Shape of the network, for an image of 64x64:

    64 -> 32 -> 16 -> 8 (bottleneck) -> 16 -> 32 -> 64

Skip connections hand fine detail straight across from the left side to the right.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def timestep_embedding(t, dim):
    """Encode the timestep t as a vector of sines and cosines, so the network can tell steps apart.

    DDPM passes whole steps 0-999. Flow matching passes its time 0-1 times 1000, so the range is the same.
    """
    half = dim // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    angles = t[:, None].float() * frequencies[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class ResBlock(nn.Module):
    """Two convolutions plus a shortcut. This is where the timestep enters the network."""

    def __init__(self, in_channels, out_channels, time_dim, dropout):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(time))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.shortcut(x)


class Attention(nn.Module):
    """Self-attention lets distant parts of the image coordinate, e.g. the two ears."""

    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, channels)
        self.to_qkv = nn.Conv2d(channels, channels * 3, 1)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, height, width = x.shape
        qkv = self.to_qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, height * width)
        q, k, v = (part.transpose(-1, -2) for part in qkv.unbind(1))
        h = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(h.transpose(-1, -2).reshape(b, c, height, width))


class Block(nn.Module):
    """A ResBlock, followed by attention at low resolutions."""

    def __init__(self, in_channels, out_channels, time_dim, dropout, attention):
        super().__init__()
        self.res = ResBlock(in_channels, out_channels, time_dim, dropout)
        self.attention = Attention(out_channels) if attention else nn.Identity()

    def forward(self, x, time):
        return self.attention(self.res(x, time))


class UNet(nn.Module):
    def __init__(self, base_channels=64, multipliers=(1, 2, 2, 4), blocks_per_level=2,
                 attention_levels=(2, 3), dropout=0.1):
        super().__init__()
        self.base_channels = base_channels
        time_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim)
        )
        self.input = nn.Conv2d(3, base_channels, 3, padding=1)

        # Left side: shrink the image while adding channels. Remember every output for the skips.
        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        skip_channels = [base_channels]
        channels = base_channels
        for level, multiplier in enumerate(multipliers):
            blocks = nn.ModuleList()
            for _ in range(blocks_per_level):
                blocks.append(Block(channels, base_channels * multiplier, time_dim, dropout,
                                    level in attention_levels))
                channels = base_channels * multiplier
                skip_channels.append(channels)
            self.down.append(blocks)
            if level < len(multipliers) - 1:
                self.downsample.append(nn.Conv2d(channels, channels, 3, stride=2, padding=1))
                skip_channels.append(channels)

        self.middle1 = Block(channels, channels, time_dim, dropout, attention=True)
        self.middle2 = Block(channels, channels, time_dim, dropout, attention=False)

        # Right side: grow back, concatenating the matching output from the left side.
        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for level, multiplier in reversed(list(enumerate(multipliers))):
            blocks = nn.ModuleList()
            for _ in range(blocks_per_level + 1):
                blocks.append(Block(channels + skip_channels.pop(), base_channels * multiplier,
                                    time_dim, dropout, level in attention_levels))
                channels = base_channels * multiplier
            self.up.append(blocks)
            if level > 0:
                self.upsample.append(nn.Conv2d(channels, channels, 3, padding=1))

        self.output = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, 3, 3, padding=1)
        )

    def forward(self, x, t):
        time = self.time_mlp(timestep_embedding(t, self.base_channels))

        h = self.input(x)
        skips = [h]
        for level, blocks in enumerate(self.down):
            for block in blocks:
                h = block(h, time)
                skips.append(h)
            if level < len(self.downsample):
                h = self.downsample[level](h)
                skips.append(h)

        h = self.middle2(self.middle1(h, time), time)

        for level, blocks in enumerate(self.up):
            for block in blocks:
                h = block(torch.cat([h, skips.pop()], dim=1), time)
            if level < len(self.upsample):
                h = self.upsample[level](F.interpolate(h, scale_factor=2, mode="nearest"))

        return self.output(h)
