"""SoulX-Singer mel frontend, ported as a standalone module.

This is a *faithful* port of the mel extraction used by SoulX-Singer
(https://github.com/Soul-AILab/SoulX-Singer, Apache-2.0):

    soulxsinger/models/modules/mel_transform.py::MelSpectrogram
    soulxsinger/models/modules/mel_transform.py::MelSpectrogramEncoder

It is intentionally independent from ``utils/wav2mel.py`` (the 44.1 kHz
SingingVocoders mel frontend).  The vocoder fine-tune needs two different
mel domains at the same time:

* input  : SoulX 24 kHz mel (128 bins, 0-12 kHz, 20 ms hop), standardized
* target : 44.1 kHz waveform / 44.1 kHz loss mel (owned by HiFiloss)

Do not "fix" SoulX parameters to look like the 44.1 kHz ones: the whole point
is that the vocoder is adapted to the SoulX domain.
"""

from __future__ import annotations

import math
from typing import Optional

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "SoulxMelSpectrogram",
    "SoulxMelEncoder",
    "SoulxMelFrontend",
    "soulx_standardized_to_ln",
    "soulx_ln_to_standardized",
    "mel_frames_for_samples",
]

# Defaults copied from soulxsinger/config/soulxsinger.yaml.
SOULX_SAMPLE_RATE = 24000
SOULX_HOP_SIZE = 480
SOULX_N_FFT = 1920
SOULX_WIN_SIZE = 1920
SOULX_NUM_MELS = 128
SOULX_FMIN = 0
SOULX_FMAX = 12000
SOULX_MEL_MEAN = -4.92
SOULX_MEL_VAR = 8.14
SOULX_CLIP_VAL = 1.0e-5


def mel_frames_for_samples(n_samples: int, hop_size: int, n_fft: int) -> int:
    """Number of frames produced by a center=False STFT with the same padding.

    Mirrors ``PitchAdjustableMelSpectrogram`` (and therefore the 44.1 kHz
    training pipeline) with ``key_shift=0``::

        pad = (n_fft - hop) // 2
        frames = 1 + (n_samples + 2 * pad - n_fft) // hop

    For the 2048/512 configuration this is simply ``n_samples // 512``.
    """
    if n_samples <= 0:
        return 0
    pad = (n_fft - hop_size) // 2
    frames = 1 + (n_samples + 2 * pad - n_fft) // hop_size
    return max(int(frames), 1)


def soulx_standardized_to_ln(
    mel: torch.Tensor,
    mel_mean: float = SOULX_MEL_MEAN,
    mel_var: float = SOULX_MEL_VAR,
) -> torch.Tensor:
    """Undo the ``(x - mean) / sqrt(var)`` standardization of SoulX.

    The result is the natural-log magnitude mel that the 44.1 kHz
    PC-NSF-HiFiGAN vocoder expects (same ``ln(clamp(., 1e-5))`` floor).
    """
    return mel * math.sqrt(mel_var) + mel_mean


def soulx_ln_to_standardized(
    mel: torch.Tensor,
    mel_mean: float = SOULX_MEL_MEAN,
    mel_var: float = SOULX_MEL_VAR,
) -> torch.Tensor:
    """Inverse of :func:`soulx_standardized_to_ln` (used by tests)."""
    return (mel - mel_mean) / math.sqrt(mel_var)


class SoulxMelSpectrogram(nn.Module):
    """Exact port of ``soulxsinger...mel_transform.MelSpectrogram``.

    Args:
        n_fft / num_mels / sampling_rate / hop_size / win_size / fmin / fmax:
            SoulX audio config.  Keep the defaults for SoulX checkpoints.
        clip_val: ``torch.clamp`` floor before ``log`` (SoulX uses ``1e-5``).
        center: SoulX uses ``center=False`` and pads manually.
    """

    def __init__(
        self,
        n_fft: int = SOULX_N_FFT,
        num_mels: int = SOULX_NUM_MELS,
        sampling_rate: int = SOULX_SAMPLE_RATE,
        hop_size: int = SOULX_HOP_SIZE,
        win_size: int = SOULX_WIN_SIZE,
        fmin: float = SOULX_FMIN,
        fmax: float = SOULX_FMAX,
        clip_val: float = SOULX_CLIP_VAL,
        center: bool = False,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.num_mels = int(num_mels)
        self.sampling_rate = int(sampling_rate)
        self.hop_size = int(hop_size)
        self.win_size = int(win_size)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.clip_val = float(clip_val)
        self.center = bool(center)
        if self.n_fft <= 0 or self.hop_size <= 0 or self.win_size <= 0:
            raise ValueError("SoulX mel expects positive n_fft/hop_size/win_size")
        if self.hop_size > self.n_fft:
            raise ValueError("SoulX mel hop_size cannot exceed n_fft")

        mel_basis = librosa.filters.mel(
            sr=self.sampling_rate,
            n_fft=self.n_fft,
            n_mels=self.num_mels,
            fmin=self.fmin,
            fmax=self.fmax,
        )
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis).float())
        self.register_buffer("hann_window", torch.hann_window(self.win_size))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Compute ``ln(clamp(mel_magnitude, clip_val))``.

        Args:
            y: waveform ``[B, T]`` (or ``[T]``) at ``sampling_rate``.

        Returns:
            ``[B, num_mels, frames]`` natural-log magnitude mel.
        """
        if y.dim() == 1:
            y = y.unsqueeze(0)
        if y.dim() != 2:
            raise ValueError(f"SoulX mel expects [B, T] waveform, got {tuple(y.shape)}")

        if self.center:
            # Kept for API completeness; SoulX checkpoints use center=False.
            pass
        else:
            pad = (self.n_fft - self.hop_size) // 2
            if y.shape[-1] <= pad:
                raise ValueError(
                    f"SoulX mel needs more than {pad} samples, got {y.shape[-1]}"
                )
            y = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)

        spec = torch.stft(
            y,
            self.n_fft,
            hop_length=self.hop_size,
            win_length=self.win_size,
            window=self.hann_window,
            center=self.center,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        spec = torch.view_as_real(spec)
        spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
        spec = torch.matmul(self.mel_basis, spec)
        spec = torch.log(torch.clamp(spec, min=self.clip_val))
        return spec


class SoulxMelEncoder(nn.Module):
    """Exact port of ``MelSpectrogramEncoder``: mel + standardization.

    Returns ``[B, T, num_mels]`` (time-major), matching SoulX inference.
    """

    def __init__(
        self,
        n_fft: int = SOULX_N_FFT,
        num_mels: int = SOULX_NUM_MELS,
        sampling_rate: int = SOULX_SAMPLE_RATE,
        hop_size: int = SOULX_HOP_SIZE,
        win_size: int = SOULX_WIN_SIZE,
        fmin: float = SOULX_FMIN,
        fmax: float = SOULX_FMAX,
        mel_mean: float = SOULX_MEL_MEAN,
        mel_var: float = SOULX_MEL_VAR,
        clip_val: float = SOULX_CLIP_VAL,
    ) -> None:
        super().__init__()
        self.mel = SoulxMelSpectrogram(
            n_fft=n_fft,
            num_mels=num_mels,
            sampling_rate=sampling_rate,
            hop_size=hop_size,
            win_size=win_size,
            fmin=fmin,
            fmax=fmax,
            clip_val=clip_val,
        )
        self.mel_mean = float(mel_mean)
        self.mel_var = float(mel_var)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        x = self.mel(y).transpose(1, 2)
        return (x - self.mel_mean) / math.sqrt(self.mel_var)


class SoulxMelFrontend(nn.Module):
    """44.1 kHz waveform -> SoulX 24 kHz mel -> 86.13 fps vocoder mel.

    Pipeline (all steps are part of the training/inference contract):

    1. 44.1 kHz waveform -> 24 kHz, torchaudio sinc-Hann resampler
       (``lowpass_filter_width=6``, ``rolloff=0.99``, matching the C++ runtime).
    2. SoulX mel: 1920/480/128, 0-12 kHz, magnitude, ``ln(clamp(1e-5))``,
       standardized by ``(x + 4.92) / sqrt(8.14)``.
    3. Un-standardize to the natural-log mel expected by the 44.1 kHz
       PC-NSF-HiFiGAN: ``ln = std * sqrt(8.14) - 4.92``.
    4. Nearest-neighbor (replicate) time interpolation from 50 fps to the
       44.1 kHz frame grid (``n_samples // 512`` frames) so the vocoder sees
       86.13 fps.  ``soulx_time_upsample: linear`` is available as an
       alternative, but nearest matches the reference UpsampleLayer.

    Step 3 is a no-op for silence: SoulX's floor ``ln(1e-5) = -11.5129`` is
    exactly the floor used by the SingingVocoders collater
    (``torch.clamp(..., min=np.log(1e-5))``), so no extra floor remap is needed.
    """

    def __init__(self, config: dict, device: Optional[torch.device] = None) -> None:
        super().__init__()
        cfg = config or {}
        self.source_sample_rate = int(cfg.get("audio_sample_rate", 44100))
        self.source_hop_size = int(cfg.get("hop_size", 512))
        self.source_fft_size = int(cfg.get("fft_size", 2048))
        self.soulx_sample_rate = int(cfg.get("soulx_sample_rate", SOULX_SAMPLE_RATE))
        self.soulx_hop_size = int(cfg.get("soulx_hop_size", SOULX_HOP_SIZE))
        self.lowpass_filter_width = int(cfg.get("soulx_lowpass_filter_width", 6))
        self.rolloff = float(cfg.get("soulx_rolloff", 0.99))
        self.mel_mean = float(cfg.get("soulx_mel_mean", SOULX_MEL_MEAN))
        self.mel_var = float(cfg.get("soulx_mel_var", SOULX_MEL_VAR))
        self.time_upsample = str(cfg.get("soulx_time_upsample", "nearest")).lower()
        if self.time_upsample not in {"linear", "nearest"}:
            raise ValueError(
                f"Unsupported soulx_time_upsample={self.time_upsample!r}; "
                "use 'nearest' (default) or 'linear'."
            )

        self.encoder = SoulxMelEncoder(
            n_fft=int(cfg.get("soulx_n_fft", SOULX_N_FFT)),
            num_mels=int(cfg.get("soulx_num_mels", SOULX_NUM_MELS)),
            sampling_rate=self.soulx_sample_rate,
            hop_size=self.soulx_hop_size,
            win_size=int(cfg.get("soulx_win_size", SOULX_WIN_SIZE)),
            fmin=float(cfg.get("soulx_fmin", SOULX_FMIN)),
            fmax=float(cfg.get("soulx_fmax", SOULX_FMAX)),
            mel_mean=self.mel_mean,
            mel_var=self.mel_var,
            clip_val=float(cfg.get("soulx_mel_clip", SOULX_CLIP_VAL)),
        )

        # Build the resampler eagerly so its buffers are part of the module
        # state_dict from the start.  Otherwise a checkpoint saved after the
        # first pc_aug would contain `_resampler.kernel`, and resuming would
        # fail with "unexpected key" until the lazy resampler is created.
        self._resampler: Optional[nn.Module] = None
        try:
            self._resampler = self._build_resampler()
        except ImportError:
            # Keep the module importable without torchaudio; the training
            # environment has it.
            self._resampler = None
        if device is not None:
            self.to(device)

    # ------------------------------------------------------------------
    # resampling
    # ------------------------------------------------------------------
    def _build_resampler(self) -> nn.Module:
        import torchaudio  # local import: keeps the module importable without it

        return torchaudio.transforms.Resample(
            orig_freq=self.source_sample_rate,
            new_freq=self.soulx_sample_rate,
            lowpass_filter_width=self.lowpass_filter_width,
            rolloff=self.rolloff,
            resampling_method="sinc_interp_hann",
        )

    def _get_resampler(self) -> nn.Module:
        if self._resampler is None:
            self._resampler = self._build_resampler()
        return self._resampler

    def resample_44k_to_24k(self, wav: torch.Tensor) -> torch.Tensor:
        """Resample ``[B, T]`` 44.1 kHz audio to 24 kHz (sinc-Hann)."""
        if self.source_sample_rate == self.soulx_sample_rate:
            return wav
        resampler = self._get_resampler()
        resampler = resampler.to(device=wav.device, dtype=wav.dtype)
        return resampler(wav)

    # ------------------------------------------------------------------
    # mel
    # ------------------------------------------------------------------
    def mel_from_24k(
        self,
        wav_24k: torch.Tensor,
        frames: Optional[int] = None,
        standardized: bool = False,
        layout: str = "bct",
    ) -> torch.Tensor:
        """SoulX mel of a 24 kHz waveform.

        Args:
            wav_24k: ``[B, T]`` or ``[T]`` at 24 kHz.
            frames: optional target frame count (86.13 fps grid); if given the
                mel is linearly interpolated along time to this many frames.
            standardized: keep SoulX standardization (default: return the
                natural-log mel expected by the 44.1 kHz vocoder).
            layout: ``"bct"`` -> ``[B, C, T]`` (generator input) or ``"btc"``
                -> ``[B, T, C]`` (SoulX native layout / storage).
        """
        if wav_24k.dim() == 1:
            wav_24k = wav_24k.unsqueeze(0)
        if wav_24k.dim() != 2:
            raise ValueError(f"mel_from_24k expects [B, T], got {tuple(wav_24k.shape)}")

        mel = self.encoder(wav_24k)  # [B, T, C] standardized
        if not standardized:
            mel = soulx_standardized_to_ln(mel, self.mel_mean, self.mel_var)
        if frames is not None and frames > 0:
            mel = self._upsample_time(mel, frames)
        if layout == "bct":
            return mel.transpose(1, 2)
        if layout == "btc":
            return mel
        raise ValueError(f"Unsupported layout={layout!r}")

    def mel_from_44k(
        self,
        wav_44k: torch.Tensor,
        frames: Optional[int] = None,
        standardized: bool = False,
        layout: str = "bct",
    ) -> torch.Tensor:
        """SoulX mel of a 44.1 kHz waveform (resample -> mel -> vocoder domain)."""
        if wav_44k.dim() == 1:
            wav_44k = wav_44k.unsqueeze(0)
        if wav_44k.dim() == 3:
            if wav_44k.shape[1] != 1:
                raise ValueError(
                    f"mel_from_44k expects mono audio, got {wav_44k.shape[1]} channels"
                )
            wav_44k = wav_44k.squeeze(1)
        if wav_44k.dim() != 2:
            raise ValueError(f"mel_from_44k expects [B, T], got {tuple(wav_44k.shape)}")

        wav_24k = self.resample_44k_to_24k(wav_44k)
        if frames is None:
            frames = mel_frames_for_samples(
                wav_44k.shape[-1], self.source_hop_size, self.source_fft_size
            )
        return self.mel_from_24k(
            wav_24k,
            frames=frames,
            standardized=standardized,
            layout=layout,
        )

    def forward(
        self,
        wav_44k: torch.Tensor,
        frames: Optional[int] = None,
        standardized: bool = False,
        layout: str = "bct",
    ) -> torch.Tensor:
        """``nn.Module`` entry point; equivalent to :meth:`mel_from_44k`."""
        return self.mel_from_44k(
            wav_44k, frames=frames, standardized=standardized, layout=layout
        )

    def _upsample_time(self, mel_btc: torch.Tensor, frames: int) -> torch.Tensor:
        """Resample ``[B, T, C]`` mel along time to ``frames`` (nearest default)."""
        if mel_btc.shape[1] == frames:
            return mel_btc
        x = mel_btc.transpose(1, 2)  # [B, C, T]
        if self.time_upsample == "nearest":
            x = F.interpolate(x, size=frames, mode="nearest")
        else:
            x = F.interpolate(x, size=frames, mode="linear", align_corners=False)
        return x.transpose(1, 2)
