"""Small learned adapter between the SoulX mel grid and the vocoder input grid.

Why this exists
---------------
SoulX mel is 50 fps (24 kHz / hop 480); PC-NSF-HiFiGAN expects 86.1328 fps
(44.1 kHz / hop 512).  The time axis therefore has to be resampled by the exact
ratio 441:256.  Linear interpolation is the zero-parameter baseline; this module
learns a better one.

It also fixes a second, less obvious mismatch: the two 128-bin mel bases are not
the same filterbank (SoulX: 0-12 kHz, vocoder: 40-16 kHz).  The 1x1 ``in_proj``
is a full 128 -> 128 frequency mixing, so it can learn the filterbank remap and
the extrapolation of the 9 bins above 12 kHz *before* the vocoder sees them.

Shape contract
--------------
Input : ``[B, 128, T]`` mel in the SoulX-derived natural-log domain.
Output: ``[B, 128, T]`` mel at the 44.1 kHz frame grid (86.1328 fps).

If the input is already on the 86.1328 fps grid (the preprocessed ``mel``), the
adapter first goes back to the native 50 fps grid with an area downsample, runs
the convolutions there (wider context in seconds, cheaper), then interpolates
back to the requested frame count.  If the input is a native 50 fps mel (e.g. a
future inference path that feeds the DiT output directly), it is used as-is and
only the final interpolation is applied.

Initialization is deliberately close to identity: ``in_proj`` is the identity,
the pre/post convs are delta kernels and the residual blocks are scaled by zero.
At step 0 the adapter therefore does not shock the pretrained vocoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SoulxMelAdapter"]


class _ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, slope: float = 0.1):
        super().__init__()
        self.slope = slope
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size, padding=kernel_size // 2
        )
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size, padding=kernel_size // 2
        )
        # Layer-scale starts at 0 -> the block is exactly identity at step 0.
        self.gamma = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.conv1.weight, std=0.01)
        nn.init.normal_(self.conv2.weight, std=0.01)
        nn.init.zeros_(self.conv1.bias)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(x, self.slope)
        h = self.conv1(h)
        h = F.leaky_relu(h, self.slope)
        h = self.conv2(h)
        return x + self.gamma * h


class SoulxMelAdapter(nn.Module):
    """Conv + interpolation adapter from SoulX 50 fps mel to 86.13 fps mel."""

    def __init__(self, config: dict):
        super().__init__()
        cfg = config or {}
        self.channels = int(cfg.get("audio_num_mel_bins", 128))
        self.hidden = int(cfg.get("soulx_adapter_hidden", self.channels))
        self.kernel_size = int(cfg.get("soulx_adapter_kernel_size", 5))
        self.num_blocks = int(cfg.get("soulx_adapter_num_blocks", 2))
        self.internal_resample = bool(
            cfg.get("soulx_adapter_internal_resample", True)
        )
        self.slope = float(cfg.get("soulx_adapter_leaky_slope", 0.1))
        if self.kernel_size % 2 == 0:
            raise ValueError("soulx_adapter_kernel_size must be odd")
        if self.hidden <= 0 or self.num_blocks < 0:
            raise ValueError("invalid SoulX adapter dimensions")

        self.in_proj = nn.Conv1d(self.channels, self.hidden, 1)
        self.pre = nn.Conv1d(
            self.hidden, self.hidden, self.kernel_size, padding=self.kernel_size // 2
        )
        self.blocks = nn.ModuleList(
            [
                _ResidualConvBlock(self.hidden, self.kernel_size, self.slope)
                for _ in range(self.num_blocks)
            ]
        )
        self.post = nn.Conv1d(
            self.hidden, self.channels, self.kernel_size, padding=self.kernel_size // 2
        )
        # Residual gate: the adapter starts as the fixed interpolation path and
        # learns a correction, so the pretrained vocoder sees its usual input
        # distribution at step 0.
        self.residual_scale = nn.Parameter(torch.zeros(1))
        self._init_identity()

    def _init_identity(self) -> None:
        with torch.no_grad():
            self.in_proj.weight.zero_()
            self.in_proj.bias.zero_()
            if self.hidden == self.channels:
                eye = torch.eye(self.channels, dtype=self.in_proj.weight.dtype)
                self.in_proj.weight[:, :, 0] = eye
            else:
                # Best effort: a rectangular identity on the diagonal.
                n = min(self.hidden, self.channels)
                self.in_proj.weight[:n, :n, 0] = torch.eye(
                    n, dtype=self.in_proj.weight.dtype
                )

            for conv in (self.pre, self.post):
                conv.weight.zero_()
                conv.bias.zero_()
                n = min(conv.in_channels, conv.out_channels)
                idx = torch.arange(n)
                conv.weight[idx, idx, self.kernel_size // 2] = 1.0

    def forward(
        self, mel: torch.Tensor, target_frames: int | None = None
    ) -> torch.Tensor:
        """Adapt ``[B, 128, T]`` mel to ``[B, 128, target_frames]``.

        Args:
            mel: natural-log mel in the SoulX domain.
            target_frames: output frame count.  Defaults to ``mel.shape[-1]``.
        """
        if mel.dim() != 3:
            raise ValueError(f"SoulxMelAdapter expects [B, C, T], got {tuple(mel.shape)}")
        if target_frames is None:
            target_frames = mel.shape[-1]
        if target_frames <= 0:
            raise ValueError("target_frames must be positive")

        # Base path: the fixed linear interpolation already used by
        # process_soulx.py / SoulxMelFrontend.  The learned branch is a residual.
        if mel.shape[-1] == target_frames:
            base = mel
        else:
            base = F.interpolate(
                mel, size=target_frames, mode="linear", align_corners=False
            )

        x = mel
        if self.internal_resample and x.shape[-1] == target_frames:
            # Stored 86.13 fps mel -> native 50 fps grid for the convolutions.
            native_frames = max(1, int(round(target_frames * 256.0 / 441.0)))
            x = F.interpolate(x, size=native_frames, mode="area")

        x = self.in_proj(x)
        x = F.leaky_relu(x, self.slope)
        x = self.pre(x)
        x = F.leaky_relu(x, self.slope)
        for block in self.blocks:
            x = block(x)

        if x.shape[-1] != target_frames:
            x = F.interpolate(
                x, size=target_frames, mode="linear", align_corners=False
            )
        x = self.post(x)
        return base + self.residual_scale * x
