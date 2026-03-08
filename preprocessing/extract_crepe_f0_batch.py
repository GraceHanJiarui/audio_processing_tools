#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np

import torch
import torchcrepe

import soundfile as sf
import librosa


SUPPORTED_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg"}


def load_audio_mono(path: Path, sr: int) -> Tuple[np.ndarray, int]:
    """
    Load audio as mono float32 at target sample rate.
    - Prefer soundfile for wav/flac, fallback to librosa for mp3, etc.
    """
    suffix = path.suffix.lower()

    # soundfile works well for wav/flac; mp3 depends on system libs, so we default to librosa for mp3-like
    if suffix in {".wav", ".flac", ".ogg"}:
        try:
            y, in_sr = sf.read(str(path), always_2d=False)
            if y.ndim == 2:
                y = np.mean(y, axis=1, dtype=np.float32)
            else:
                y = y.astype(np.float32)
            if in_sr != sr:
                y = librosa.resample(y, orig_sr=in_sr, target_sr=sr).astype(np.float32)
            return y, sr
        except Exception:
            pass

    # librosa path (robust for mp3/m4a if ffmpeg/audioread backend exists)
    y, in_sr = librosa.load(str(path), sr=sr, mono=True)
    y = y.astype(np.float32)
    return y, sr


def crepe_extract_f0_conf(
    y_mono: np.ndarray,
    sr: int = 16000,
    hop_ms: float = 10.0,
    fmin: float = 50.0,
    fmax: float = 550.0,
    model: str = "tiny",
    device: str = "cpu",
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      f0_hz:  [T] float32
      conf:   [T] float32
      times:  [T] float32 (seconds)
    """
    hop_length = int(round(sr * (hop_ms / 1000.0)))
    hop_length = max(1, hop_length)

    audio = torch.from_numpy(y_mono).unsqueeze(0).to(device)

    with torch.no_grad():
        pitch, periodicity = torchcrepe.predict(
            audio,
            sr,
            hop_length,
            fmin,
            fmax,
            model=model,
            batch_size=batch_size,
            device=device,
            return_periodicity=True,
        )

    f0 = pitch.squeeze(0).detach().cpu().numpy().astype(np.float32)
    conf = periodicity.squeeze(0).detach().cpu().numpy().astype(np.float32)

    T = len(f0)
    frame_sec = hop_length / float(sr)
    times = (np.arange(T, dtype=np.float32) * frame_sec).astype(np.float32)

    return f0, conf, times


def list_audio_files(root: Path, recursive: bool) -> List[Path]:
    pattern = "**/*" if recursive else "*"
    files: List[Path] = []
    for p in root.glob(pattern):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
    return sorted(files)


def main():
    ap = argparse.ArgumentParser(
        description="Batch extract CREPE F0 (Hz) + confidence from audio files under a directory."
    )
    ap.add_argument("--root_dir", type=str, required=True, help="Directory containing audio files.")
    ap.add_argument("--recursive", action="store_true", help="Search subfolders under root_dir.")
    ap.add_argument("--out_subdir", type=str, default="f0", help="Output folder name under root_dir (default: f0).")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    ap.add_argument("--sr", type=int, default=16000, help="Target sample rate (default: 16000).")
    ap.add_argument("--hop_ms", type=float, default=10.0, help="Hop in ms (default: 10).")
    ap.add_argument("--fmin", type=float, default=50.0)
    ap.add_argument("--fmax", type=float, default=550.0)
    ap.add_argument("--model", type=str, default="tiny", choices=["tiny", "small", "full"], help="torchcrepe model size.")
    ap.add_argument("--device", type=str, default="cuda", help="cpu or cuda (if available).")
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--save_times", action="store_true", help="Also save times.npy")
    args = ap.parse_args()

    root = Path(args.root_dir).expanduser().resolve()
    wav_dir = root / "wav"
    if not root.exists() or not root.is_dir():
        raise ValueError(f"root_dir not found or not a directory: {root}")
    
    out_dir = root / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available; falling back to CPU.")
        device = "cpu"

    audio_files = list_audio_files(wav_dir, recursive=args.recursive)
    if not audio_files:
        print(f"[INFO] No audio files found under: {wav_dir}")
        return

    ok, skipped, failed = 0, 0, 0
    for apath in audio_files:
        stem = apath.stem
        f0_path = out_dir / f"{stem}_f0.npy"
        conf_path = out_dir / f"{stem}_conf.npy"
        times_path = out_dir / f"{stem}_times.npy"

        if (not args.overwrite) and f0_path.exists() and conf_path.exists() and (not args.save_times or times_path.exists()):
            skipped += 1
            continue

        try:
            y, _ = load_audio_mono(apath, sr=args.sr)
            if y.size < args.sr * 0.05:
                raise ValueError("audio too short (<50ms)")

            f0, conf, times = crepe_extract_f0_conf(
                y_mono=y,
                sr=args.sr,
                hop_ms=args.hop_ms,
                fmin=args.fmin,
                fmax=args.fmax,
                model=args.model,
                device=device,
                batch_size=args.batch_size,
            )

            np.save(f0_path, f0)
            np.save(conf_path, conf)
            if args.save_times:
                np.save(times_path, times)

            ok += 1
            print(f"[OK] {apath.name} -> {f0_path.name}, {conf_path.name}  frames={len(f0)}")

        except Exception as e:
            failed += 1
            print(f"[FAIL] {apath}  reason={e}")

    print("\n=== Summary ===")
    print(f"Root      : {root}")
    print(f"Output dir: {out_dir}")
    print(f"Converted : {ok}")
    print(f"Skipped   : {skipped}")
    print(f"Failed    : {failed}")


if __name__ == "__main__":
    main()
