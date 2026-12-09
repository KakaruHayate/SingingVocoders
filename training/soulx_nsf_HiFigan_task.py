"""PC-NSF-HiFiGAN fine-tuning task for the SoulX-Singer mel domain.

The stock ``training/nsf_HiFigan_task.py`` assumes the vocoder input mel is the
44.1 kHz/2048/512/40-16k mel.  This task keeps the stock loss, generator and
discriminators, but changes *only* the conditioning mel:

* dataset  : ``.npz`` already stores the SoulX 24 kHz mel, converted to the
             natural-log domain and upsampled to the 44.1 kHz frame grid
             (see ``process_soulx.py``).
* key_aug  : re-extracts the SoulX mel from the speed-augmented 44.1 kHz audio
             instead of the 44.1 kHz mel.
* pc_aug   : re-extracts the SoulX mel from the generated 44.1 kHz audio
             instead of the 44.1 kHz mel.
* transition: a tiny ``Conv2d(1, 1, (1, k), bias=False)`` after the fixed
             nearest-neighbor interpolation, following the UpsampleLayer style.
             It is a 5-tap temporal FIR (no bias), starts as identity and has
             only ``k`` parameters.
* metric   : validation SNR/MSE/PSNR, ported from openvpi/SingingVocoders
             PR #17 (the watermark part of that PR is not included).

Everything else (44.1 kHz loss mel, MSD/MPD, feature matching, f32) is inherited.
"""

from __future__ import annotations

import pathlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from training.nsf_HiFigan_task import (
    nsf_HiFigan,
    nsf_HiFigan_dataset,
    wav_aug,
)
from utils.audio_metrics import calculate_audio_metrics
from utils.soulx_mel import SoulxMelFrontend, mel_frames_for_samples
from utils.wav2F0 import PITCH_EXTRACTORS_ID_TO_NAME, get_pitch


class soulx_nsf_HiFigan_dataset(nsf_HiFigan_dataset):
    """Dataset whose stored ``mel`` is already in the SoulX vocoder domain."""

    def __init__(self, config: dict, data_dir, infer=False):
        super().__init__(config=config, data_dir=data_dir, infer=infer)
        # Only needed for key_aug; the stored mel is used otherwise.
        self.soulx_frontend = SoulxMelFrontend(config) if self.key_aug else None
        if self.key_aug and self.soulx_frontend is None:
            raise RuntimeError("key_aug requires the SoulX mel frontend")

    def _soulx_mel_from_44k(self, audio: torch.Tensor, frames: int) -> np.ndarray:
        if self.soulx_frontend is None:
            raise RuntimeError("SoulX mel frontend is not initialized")
        mel = self.soulx_frontend.mel_from_44k(
            audio.unsqueeze(0), frames=frames, standardized=False, layout="btc"
        )
        return mel[0].numpy()

    def get_data(self, index):
        data_path = pathlib.Path(self.data_index[index])
        data = np.load(data_path)
        pe_name = PITCH_EXTRACTORS_ID_TO_NAME[int(data["pe"])]
        if self.infer or not self.key_aug or random.random() > self.key_aug_prob:
            return {
                "f0": data["f0"],
                "spectrogram": data["mel"],
                "audio": data["audio"],
            }

        speed = random.uniform(self.config["aug_min"], self.config["aug_max"])
        crop_mel_frames = int(
            np.ceil((self.config["crop_mel_frames"] + 4) * speed)
        )
        samples_per_frame = self.config["hop_size"]
        crop_wav_samples = crop_mel_frames * samples_per_frame
        if crop_wav_samples >= data["audio"].shape[0]:
            return {
                "f0": data["f0"],
                "spectrogram": data["mel"],
                "audio": data["audio"],
            }

        start = random.randint(0, data["audio"].shape[0] - 1 - crop_wav_samples)
        end = start + crop_wav_samples
        audio = data["audio"][start:end]
        audio_aug = wav_aug(
            torch.from_numpy(audio), self.config["hop_size"], speed=speed
        )

        # The stock code derives the frame count from the 44.1 kHz mel.  Do the
        # same analytically so the SoulX mel is upsampled to the exact same grid.
        frames_aug = mel_frames_for_samples(
            audio_aug.shape[-1],
            self.config["hop_size"],
            self.config["fft_size"],
        )
        mel_aug = self._soulx_mel_from_44k(audio_aug, frames_aug)  # [T, 128]

        f0, uv = get_pitch(
            pe_name,
            audio,
            length=frames_aug,
            hparams=self.config,
            speed=speed,
            interp_uv=True,
        )
        if f0 is None or mel_aug.shape[0] < 4:
            return {
                "f0": data["f0"],
                "spectrogram": data["mel"],
                "audio": data["audio"],
            }

        audio_aug = audio_aug[2 * samples_per_frame : -2 * samples_per_frame].numpy()
        mel_aug = mel_aug[2:-2]
        f0_aug = f0[2:-2] * speed
        return {"f0": f0_aug, "spectrogram": mel_aug, "audio": audio_aug}


class soulx_nsf_HiFigan(nsf_HiFigan):
    """Fine-tune PC-NSF-HiFiGAN on the SoulX 24 kHz mel domain."""

    def __init__(self, config):
        super().__init__(config)
        self.soulx_frontend = SoulxMelFrontend(config)
        self.metrics_enabled = bool(config.get("metrics_enabled", True))
        self.time_upsample = str(config.get("soulx_time_upsample", "nearest")).lower()
        if self.time_upsample not in {"nearest", "linear"}:
            raise ValueError(
                f"Unsupported soulx_time_upsample={self.time_upsample!r}; "
                "use 'nearest' (default) or 'linear'."
            )
        # Strict f32 is a configuration choice (pl_trainer_precision='32-true').
        # TF32 is left at the PyTorch default; uncomment to force IEEE f32
        # matmuls/convs at a speed cost.
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False

    def build_dataset(self):
        self.train_dataset = soulx_nsf_HiFigan_dataset(
            config=self.config,
            data_dir=pathlib.Path(self.config["DataIndexPath"])
            / self.config["train_set_name"],
        )
        self.valid_dataset = soulx_nsf_HiFigan_dataset(
            config=self.config,
            data_dir=pathlib.Path(self.config["DataIndexPath"])
            / self.config["valid_set_name"],
            infer=True,
        )

    def build_model(self):
        super().build_model()
        if self.config.get("soulx_transition_enabled", True):
            kernel = int(self.config.get("soulx_transition_kernel", 5))
            if kernel <= 0 or kernel % 2 == 0:
                raise ValueError("soulx_transition_kernel must be a positive odd integer")
            # Follow the reference UpsampleLayer: Conv2d(1, 1, (1, k)),
            # time-only kernel, same padding, no bias.
            self.mel_transition = nn.Conv2d(
                1,
                1,
                kernel_size=(1, kernel),
                padding=(0, kernel // 2),
                bias=False,
            )
            with torch.no_grad():
                self.mel_transition.weight.zero_()
                self.mel_transition.weight[0, 0, 0, kernel // 2] = 1.0
        else:
            self.mel_transition = None

    def load_pre_train_model(self):
        """Load the OpenVPI release checkpoint.

        The release zip ships a ``model.ckpt`` shaped as
        ``{"generator": {...}}`` (no ``state_dict`` wrapper, no discriminator).
        Training checkpoints from this repo use ``{"state_dict": {...}}``.
        Accept both, and add the ``generator.``/``discriminator.`` prefixes
        expected by the task's ``state_dict``.
        """
        ckpt_path = self.config.get("finetune_ckpt_path")
        if ckpt_path is None:
            raise RuntimeError("finetune_ckpt_path is required")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise RuntimeError(f"Unsupported checkpoint type: {type(ckpt)}")

        if "state_dict" in ckpt:
            state_dict = dict(ckpt["state_dict"])
        elif "generator" in ckpt:
            state_dict = {}
            for module_name in ("generator", "discriminator"):
                module_state = ckpt.get(module_name)
                if module_state is None:
                    continue
                for key, value in module_state.items():
                    full_key = (
                        key if key.startswith(f"{module_name}.") else f"{module_name}.{key}"
                    )
                    state_dict[full_key] = value
        else:
            # Raw state dict (already prefixed or a generator-only export).
            state_dict = dict(ckpt)

        blacklist = self.config.get("finetune_ignored_params") or []
        return {
            key: value
            for key, value in state_dict.items()
            if not any(key.startswith(prefix) for prefix in blacklist)
        }

    def _prepare_mel(
        self, mel: torch.Tensor, target_frames: int | None = None
    ) -> torch.Tensor:
        """Fixed time resampling + optional Conv2d(1,1,(1,k)) transition."""
        if target_frames is not None and mel.shape[-1] != target_frames:
            mode = "nearest" if self.time_upsample == "nearest" else "linear"
            mel = F.interpolate(mel, size=target_frames, mode=mode)
        if self.mel_transition is not None:
            mel = self.mel_transition(mel.unsqueeze(1)).squeeze(1)
        return mel

    def Gforward(self, sample):
        """Generator forward with the mel transition in front."""
        mel = self._prepare_mel(sample["mel"], target_frames=sample["f0"].shape[-1])
        wav = self.generator(x=mel, f0=sample["f0"])
        return {"audio": wav}

    def configure_optimizers(self):
        """Generator + transition share one optimizer; transition uses its own LR."""
        g_args = dict(self.config["generater_optimizer_args"])
        d_args = dict(self.config["discriminate_optimizer_args"])
        g_cls = g_args.pop("optimizer_cls", "torch.optim.AdamW")
        d_cls = d_args.pop("optimizer_cls", "torch.optim.AdamW")
        if not g_cls.endswith("AdamW") or not d_cls.endswith("AdamW"):
            raise ValueError(
                "The SoulX task expects AdamW for both optimizer configs"
            )

        g_betas = (float(g_args.pop("beta1", 0.8)), float(g_args.pop("beta2", 0.99)))
        d_betas = (float(d_args.pop("beta1", 0.8)), float(d_args.pop("beta2", 0.99)))
        g_lr = float(g_args.pop("lr", 1e-5))
        d_lr = float(d_args.pop("lr", 1e-5))
        transition_lr = float(self.config.get("soulx_transition_lr", 1e-4))

        g_params = [{"params": list(self.generator.parameters()), "lr": g_lr}]
        if self.mel_transition is not None:
            g_params.append(
                {"params": list(self.mel_transition.parameters()), "lr": transition_lr}
            )
        opt_g = torch.optim.AdamW(g_params, betas=g_betas, lr=g_lr, **g_args)
        opt_d = torch.optim.AdamW(
            self.discriminator.parameters(), betas=d_betas, lr=d_lr, **d_args
        )
        return [opt_g, opt_d]

    def _soulx_mel_from_generated(self, audio_44k: torch.Tensor, frames: int) -> torch.Tensor:
        """SoulX mel of a generated 44.1 kHz waveform, [B, 1, T] -> [B, 128, T]."""
        return self.soulx_frontend.mel_from_44k(
            audio_44k.squeeze(1),
            frames=frames,
            standardized=False,
            layout="bct",
        )

    def G2forward(self, sample, pc_aug_num):
        """Pitch-consistency augmentation with SoulX mel re-extraction."""
        if pc_aug_num <= 0:
            raise ValueError("pc_aug_num should be greater than 0")
        f0 = sample["f0"]
        frames = sample["mel"].shape[-1]
        mel_in = self._prepare_mel(sample["mel"], target_frames=frames)

        key_c = (2 * torch.rand(pc_aug_num, device=f0.device).unsqueeze(-1) - 1) * self.pc_aug_key
        # (1) c + (-c) = 0
        f0_shift_c = torch.clip(f0[:pc_aug_num] * 2 ** (key_c / 12), max=self.max_f0)
        wav_mixed = self.generator(
            x=mel_in, f0=torch.cat((f0_shift_c, f0[pc_aug_num:]), dim=0)
        )
        wav_shift_c, wav_shift_0 = wav_mixed[:pc_aug_num], wav_mixed[pc_aug_num:]
        mel_shift_c = self._prepare_mel(
            self._soulx_mel_from_generated(wav_shift_c, frames), target_frames=frames
        )
        wav_shift_back = self.generator(x=mel_shift_c, f0=f0[:pc_aug_num])
        wav_ret = torch.cat((wav_shift_back, wav_shift_0), dim=0)

        # (2) a + b = c
        key_a_max = self.pc_aug_key + key_c.clamp(max=0)
        key_a_min = -self.pc_aug_key + key_c.clamp(min=0)
        key_a = (key_a_max - key_a_min) * torch.rand(
            pc_aug_num, device=f0.device
        ).unsqueeze(-1) + key_a_min
        f0_shift_a = torch.clip(f0[:pc_aug_num] * 2 ** (key_a / 12), max=self.max_f0)
        wav_shift_a = self.generator(x=mel_in[:pc_aug_num], f0=f0_shift_a)
        mel_shift_a = self._prepare_mel(
            self._soulx_mel_from_generated(wav_shift_a, frames), target_frames=frames
        )
        wav_shift_ab = self.generator(x=mel_shift_a, f0=f0_shift_c)

        return {
            "audio": wav_ret,
            "audio_shift_c": wav_shift_c,
            "audio_shift_a": wav_shift_a,
            "audio_shift_ab": wav_shift_ab,
        }

    @staticmethod
    def _first_track(x: torch.Tensor) -> np.ndarray:
        arr = x.detach().float().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0, 0]
        elif arr.ndim == 2:
            arr = arr[0]
        return arr.reshape(-1)

    def _validation_step(self, sample, batch_idx):
        wav = self.Gforward(sample)["audio"]

        with torch.no_grad():
            stfts = self.stft.exc(wav.squeeze(0).cpu().float())
            Gstfts = self.stft.exc(sample["audio"].squeeze(0).cpu().float())

            stfts_log10 = torch.log10(torch.clamp(stfts, min=1e-7))
            Gstfts_log10 = torch.log10(torch.clamp(Gstfts, min=1e-7))

            quality_metrics = {}
            if self.metrics_enabled:
                original_np = self._first_track(sample["audio"])
                generated_np = self._first_track(wav)
                min_len = min(original_np.shape[0], generated_np.shape[0])
                if min_len > 0:
                    quality_metrics = calculate_audio_metrics(
                        original_np[:min_len], generated_np[:min_len]
                    )

            if self.global_rank == 0:
                self.plot_mel(
                    batch_idx,
                    Gstfts_log10.transpose(1, 2),
                    stfts_log10.transpose(1, 2),
                    name=f"log10stft_{batch_idx}",
                )
                self.logger.experiment.add_audio(
                    f"HIFI_{batch_idx}_",
                    wav,
                    sample_rate=self.config["audio_sample_rate"],
                    global_step=self.global_step,
                )
                if batch_idx not in self.logged_gt_wav:
                    self.logger.experiment.add_audio(
                        f"gt_{batch_idx}_",
                        sample["audio"],
                        sample_rate=self.config["audio_sample_rate"],
                        global_step=self.global_step,
                    )
                    self.logged_gt_wav.add(batch_idx)

        val_outputs = {"stft_loss": nn.L1Loss()(Gstfts_log10, stfts_log10)}
        if quality_metrics:
            # PR #17 adds these to the returned loss dict, which makes
            # `total_loss` include SNR/MSE/PSNR.  Log them separately instead:
            # they are metrics, not losses.
            self.log_dict(
                {
                    f"val_{name}": torch.tensor(value, dtype=torch.float32)
                    for name, value in quality_metrics.items()
                },
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
            )
        return val_outputs, 1
