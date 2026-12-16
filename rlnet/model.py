"""RLNet, extracted from the RI/TSCB variant of OpenSTL's SimVP (Apache-2.0).

The spatial blocks and state-dict names follow the source project. Only the
10-to-10, single-channel IncepU variant is used here.
"""

import math

import torch
from torch import nn


class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, *, down=False, up=False):
        super().__init__()
        if up:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, 4 * out_channels, 3, padding=1),
                nn.PixelShuffle(2),
            )
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, 3,
                                  stride=2 if down else 1, padding=1)
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.SiLU()
        for layer in self.conv.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ConvSC(nn.Module):
    """Keep the original spatial block's parameter names for existing weights."""

    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        self.conv = BasicConv2d(in_channels, out_channels, **kwargs)

    def forward(self, x):
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc = nn.Sequential(ConvSC(1, width), ConvSC(width, width, down=True))

    def forward(self, x):
        skip = self.enc[0](x)
        return self.enc[1](skip), skip


class Decoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dec = nn.Sequential(ConvSC(width, width, up=True), ConvSC(width, width))
        self.readout = nn.Conv2d(width, 1, 1)

    def forward(self, x, skip):
        return self.readout(self.dec[1](self.dec[0](x) + skip))


class GroupConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, groups=8):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel,
                              padding=kernel // 2, groups=groups)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.activate = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.activate(self.norm(self.conv(x)))


class TemporalChannelBottleneck(nn.Module):
    """Group the first projection by time, then mix all temporal channels."""

    def __init__(self, in_channels, hidden, frames):
        super().__init__()
        target = max(hidden // 2, frames * 4)
        mid = frames * math.ceil(target / frames)
        # The original GroupNorm uses the largest divisor <= 8 (7 for 70).
        groups = max(g for g in range(1, 9) if mid % g == 0)
        self.local_mix = nn.Sequential(
            nn.Conv2d(in_channels, mid, 1, groups=frames, bias=False),
            nn.GroupNorm(groups, mid),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.global_mix = nn.Conv2d(mid, hidden, 1)

    def forward(self, x):
        return self.global_mix(self.local_mix(x))


class RadarInception(nn.Module):
    """RI: keep branch identity through concatenation and learned fusion."""

    def __init__(self, in_channels, hidden, out_channels, frames=None):
        super().__init__()
        self.conv1 = (TemporalChannelBottleneck(in_channels, hidden, frames)
                      if frames is not None else nn.Conv2d(in_channels, hidden, 1))
        self.layers = nn.ModuleList(
            GroupConv2d(hidden, out_channels // 4, k) for k in (3, 5, 7, 11)
        )
        self.fuse = nn.Conv2d(out_channels, out_channels, 1)
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        shortcut = self.shortcut(x)
        x = self.conv1(x)
        return self.fuse(torch.cat([layer(x) for layer in self.layers], dim=1)) + shortcut


class Translator(nn.Module):
    def __init__(self, channels, frames, width=256, depth=6):
        super().__init__()
        hidden = width // 2
        self.enc = nn.Sequential(
            RadarInception(channels, hidden, width, frames=frames),
            *(RadarInception(width, hidden, width) for _ in range(depth - 1)),
        )
        self.dec = nn.Sequential(
            RadarInception(width, hidden, width),
            *(RadarInception(2 * width, hidden, width) for _ in range(depth - 2)),
            RadarInception(2 * width, hidden, channels),
        )

    def forward(self, x):
        skips = []
        for layer in self.enc:
            x = layer(x)
            skips.append(x)
        x = self.dec[0](skips.pop())
        for i in range(1, len(self.dec)):
            x = self.dec[i](torch.cat([x, skips.pop()], dim=1))
        return x


class RLNet(nn.Module):
    """Input/output: [batch, 10, 1, height, width], even spatial dimensions."""

    def __init__(self):
        super().__init__()
        self.enc = Encoder(64)
        self.dec = Decoder(64)
        self.hid = Translator(10 * 64, frames=10)

    def forward(self, x):
        if x.ndim != 5 or x.shape[1:3] != (10, 1) or x.shape[3] % 2 or x.shape[4] % 2:
            raise ValueError(f"Expected [B, 10, 1, even H, even W], got {tuple(x.shape)}")
        z, skip = self.enc(x.flatten(0, 1))
        z = self.hid(z.reshape(x.shape[0], 10 * 64, *z.shape[-2:]))
        return self.dec(z.reshape(-1, 64, *z.shape[-2:]), skip).reshape_as(x)
