"""Small waveform quality metrics used during validation.

Ported from ``resemble-ai/Perth`` (MIT), ``perth/utils.py::calculate_audio_metrics``,
which is what openvpi/SingingVocoders PR #17 wires into ``_validation_step``.

We vendor the function instead of importing ``perth`` so that training does not
need the watermark model / checkpoint just to log validation metrics.  The
watermark loss from that PR is intentionally not ported here.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

__all__ = ["calculate_audio_metrics"]


def calculate_audio_metrics(
    original: np.ndarray, generated: np.ndarray
) -> Dict[str, float]:
    """SNR / MSE / PSNR between two equal-length waveforms.

    Args:
        original: reference waveform (float, any scale).
        generated: generated waveform, same length.

    Returns:
        ``{"snr": dB, "mse": float, "psnr": dB}``.  ``snr``/``psnr`` are
        ``inf`` when the error is exactly zero.
    """
    original = np.asarray(original, dtype=np.float64).reshape(-1)
    generated = np.asarray(generated, dtype=np.float64).reshape(-1)
    if original.shape[0] != generated.shape[0]:
        raise ValueError(
            "Original and generated audio must have the same length "
            f"({original.shape[0]} != {generated.shape[0]})"
        )
    if original.shape[0] == 0:
        raise ValueError("Cannot compute audio metrics on empty audio")

    mse = float(np.mean((original - generated) ** 2))
    signal_power = float(np.mean(original**2))
    if mse > 0:
        snr = float(10.0 * np.log10(signal_power / mse)) if signal_power > 0 else float("-inf")
    else:
        snr = float("inf")

    max_value = float(max(np.max(np.abs(original)), np.max(np.abs(generated))))
    psnr = float(20.0 * np.log10(max_value / np.sqrt(mse))) if mse > 0 and max_value > 0 else float("inf")
    return {"snr": snr, "mse": mse, "psnr": psnr}
