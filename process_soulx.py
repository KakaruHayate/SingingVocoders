"""Preprocess a 44.1 kHz singing dataset for SoulX-mel vocoder fine-tuning.

The output ``.npz`` keeps the same contract as ``process.py`` so the existing
dataset/collater can read it:

    audio : float32 [N]       44.1 kHz target waveform
    mel   : float32 [T, 128]  SoulX 24 kHz mel, converted to the natural-log
                              domain expected by the PC-NSF-HiFiGAN vocoder and
                              linearly upsampled to the 44.1 kHz frame grid
    f0    : float32 [T]       F0 on the 44.1 kHz grid (hop 512 -> 86.13 fps)
    uv    : bool    [T]       unvoiced mask
    pe    : int               pitch extractor id

The important difference from ``process.py`` is the mel source:

    process.py       : 44.1 kHz audio -> 44.1 kHz mel (2048/512, 40-16 kHz)
    process_soulx.py : 44.1 kHz audio -> 24 kHz -> SoulX mel (1920/480, 0-12 kHz)
                       -> un-standardize -> upsample to the 44.1 kHz grid

Run:
    python process_soulx.py --config configs/ft_hifigan_soulx_5090.yaml --num_cpu 8
"""

from __future__ import annotations

import itertools
import multiprocessing
import pathlib
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Tuple, Union

import click
import librosa
import numpy as np
import torch
import torchaudio
from tqdm import tqdm

from utils.config_utils import read_full_config
from utils.soulx_mel import SoulxMelFrontend, mel_frames_for_samples
from utils.wav2F0 import PITCH_EXTRACTORS_NAME_TO_ID, get_pitch

_FRONTEND_CACHE: dict = {}


def _frontend_key(config: dict) -> tuple:
    keys = (
        "audio_sample_rate",
        "hop_size",
        "fft_size",
        "soulx_sample_rate",
        "soulx_n_fft",
        "soulx_hop_size",
        "soulx_win_size",
        "soulx_num_mels",
        "soulx_fmin",
        "soulx_fmax",
        "soulx_mel_mean",
        "soulx_mel_var",
        "soulx_mel_clip",
        "soulx_lowpass_filter_width",
        "soulx_rolloff",
        "soulx_time_upsample",
    )
    return tuple(config.get(k) for k in keys)


def get_frontend(config: dict) -> SoulxMelFrontend:
    key = _frontend_key(config)
    if key not in _FRONTEND_CACHE:
        _FRONTEND_CACHE[key] = SoulxMelFrontend(config, device=torch.device("cpu"))
    return _FRONTEND_CACHE[key]


def wav2spec_soulx(
    config: dict, source: pathlib.Path, save_path: pathlib.Path
) -> Tuple[bool, Union[pathlib.Path, str]]:
    try:
        # Keep worker CPU usage predictable; STFT with many workers otherwise
        # oversubscribes the machine.
        torch.set_num_threads(1)

        audio_np, sr = librosa.load(source, sr=None, mono=True)
        audio = torch.from_numpy(audio_np).float().unsqueeze(0)
        if sr > config["audio_sample_rate"]:
            audio = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=config["audio_sample_rate"],
                lowpass_filter_width=128,
                resampling_method="sinc_interp_hann",
            )(audio)
        elif sr < config["audio_sample_rate"]:
            return False, (
                f"Error: sample rate mismatching in '{source}' "
                f"({sr} != {config['audio_sample_rate']})."
            )

        audio = audio[0].contiguous()
        frames_44 = mel_frames_for_samples(
            audio.shape[-1], config["hop_size"], config["fft_size"]
        )
        if frames_44 <= 0:
            return False, f"Error: audio too short in '{source}'"

        frontend = get_frontend(config)
        mel = frontend.mel_from_44k(
            audio.unsqueeze(0),
            frames=frames_44,
            standardized=False,
            layout="btc",
        )[0]  # [T, 128] natural-log mel
        if mel.shape[0] != frames_44:
            return False, (
                f"Error: SoulX mel frames ({mel.shape[0]}) != expected "
                f"({frames_44}) in '{source}'"
            )

        pe_name = config["pe"]
        pe_id = PITCH_EXTRACTORS_NAME_TO_ID[pe_name]
        f0, uv = get_pitch(
            pe_name,
            audio.numpy(),
            length=frames_44,
            hparams=config,
            interp_uv=True,
        )
        if f0 is None:
            return False, f"Error: failed to get pitch from '{source}'"
        if f0.shape[0] < frames_44:
            f0 = np.pad(f0, (0, frames_44 - f0.shape[0]))
            uv = np.pad(uv, (0, frames_44 - uv.shape[0]))
        f0 = f0[:frames_44]
        uv = uv[:frames_44]

        np.savez(
            save_path,
            audio=audio.numpy(),
            mel=mel.numpy().astype(np.float32),
            f0=f0,
            uv=uv,
            pe=pe_id,
        )
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return False, f"Error: {e.__class__.__name__}: {e}"
    return True, save_path


def preprocess(config, input_path, output_path, num_cpu, st_path):
    if st_path:
        input_path = pathlib.Path(input_path).resolve()
        output_path = pathlib.Path(output_path).resolve()
    else:
        input_path = pathlib.Path(input_path)
        output_path = pathlib.Path(output_path)

    assert not output_path.exists() or output_path.is_dir(), (
        f"Path '{output_path}' is not a directory."
    )
    output_path.mkdir(parents=True, exist_ok=True)

    if num_cpu is None:
        num_cpu = 5
    else:
        num_cpu = int(num_cpu)

    args = []
    for wav_file in itertools.chain(
        input_path.rglob("*.wav"), input_path.rglob("*.flac")
    ):
        save_path = output_path / wav_file.relative_to(input_path).with_suffix(".npz")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        args.append((config, wav_file, save_path))

    filenames = []
    completed = 0
    failed = 0
    try:
        with ProcessPoolExecutor(max_workers=num_cpu) as executor:
            tasks = [executor.submit(wav2spec_soulx, *a) for a in args]
            for task in tqdm(as_completed(tasks), total=len(tasks), desc="Preprocessing"):
                succeeded, result = task.result()
                if succeeded:
                    filenames.append(pathlib.Path(result).as_posix())
                    completed += 1
                else:
                    tqdm.write(str(result))
                    failed += 1
    except KeyboardInterrupt:
        exit(-1)

    tqdm.write(f"Preprocessing done: {completed} ok, {failed} failed")
    return filenames


@click.command(help="")
@click.option("--config", required=True, metavar="FILE")
@click.option("--num_cpu", required=False, metavar="N")
@click.option("--strx", required=False, metavar="0|1")
def runx(config, num_cpu, strx):
    try:
        multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass
    config = pathlib.Path(config)
    config = read_full_config(config)
    if strx is None:
        strx = 1
    else:
        strx = int(strx)
    st_path = bool(strx)

    in_path_list = config["data_input_path"]
    out_path_list = config["data_out_path"]
    assert len(in_path_list) == len(out_path_list), "path list can not match"

    data_filename_set = set()
    for inpath, outpath in tqdm(zip(in_path_list, out_path_list)):
        outlist = preprocess(
            config=config,
            input_path=inpath,
            output_path=outpath,
            num_cpu=num_cpu,
            st_path=st_path,
        )
        data_filename_set.update(outlist)

    outp = pathlib.Path(config["DataIndexPath"])
    assert not outp.exists() or outp.is_dir(), f"Path '{outp}' is not a directory."
    outp.mkdir(parents=True, exist_ok=True)

    train_name = config["train_set_name"]
    val_name = config["valid_set_name"]
    val_num = config["val_num"]

    val_set = set(random.sample(tuple(data_filename_set), min(val_num, len(data_filename_set))))
    train_set = data_filename_set - val_set
    with open(outp / train_name, "w", encoding="utf8") as f:
        [print(p, file=f) for p in sorted(train_set)]
    with open(outp / val_name, "w", encoding="utf8") as f:
        [print(p, file=f) for p in sorted(val_set)]

    tqdm.write(f"Wrote {len(train_set)} train / {len(val_set)} valid entries to {outp}")


if __name__ == "__main__":
    runx()
