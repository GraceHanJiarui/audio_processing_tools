#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
f0/conf (NPY) -> synthesized audio (WAV)

Usage examples:
  python f0_to_audio.py --f0 群青_f0.npy --conf 群青_conf.npy --out 群青_f0.wav
  python f0_to_audio.py --f0 abc_f0.npy --conf abc_conf.npy --out abc_f0.wav --sr 44100 --hop 0.01

Notes:
- Assumes hop size matches your f0 extraction (default 10ms -> 0.01s).
- Uses conf to gate amplitude. You can tune --conf_thr and --gate_soft.
- Generates sine + a couple harmonics (sounds more "voice-like" than pure sine).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def hz_to_phase_inc(f_hz: np.ndarray, sr: int) -> np.ndarray:
    """Convert frequency in Hz to per-sample phase increment (radians/sample)."""
    return 2.0 * np.pi * (f_hz / float(sr))


def interp_per_sample(x_frame: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Linear interpolate a frame-rate signal (len = n_frames) to per-sample (len = n_samples).
    Frame i corresponds to time i * hop. We assume evenly spaced frames.
    """
    n_frames = len(x_frame)
    if n_frames == 0:
        return np.zeros((n_samples,), dtype=np.float64)

    # Map sample indices -> fractional frame index
    # sample time t = k/sr; frame time = i*hop; but we don't know hop here.
    # We'll interpolate by assuming frames evenly cover the full duration.
    # Better: caller should pass hop and we compute exact mapping.
    raise RuntimeError("Use interp_per_sample_with_hop instead.")


def interp_per_sample_with_hop(x_frame: np.ndarray, sr: int, hop_s: float, n_samples: int) -> np.ndarray:
    """Interpolate frame-rate signal to per-sample with an explicit output length."""
    x_frame = np.asarray(x_frame, dtype=np.float64)
    n_frames = len(x_frame)
    if n_frames == 0 or n_samples <= 0:
        return np.zeros((max(0, n_samples),), dtype=np.float64)

    t_samples = np.arange(n_samples, dtype=np.float64) / sr
    idx = t_samples / hop_s  # fractional frame index
    idx = np.clip(idx, 0.0, n_frames - 1.0)

    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_frames - 1)
    w = idx - i0

    x0 = x_frame[i0]
    x1 = x_frame[i1]
    return (1.0 - w) * x0 + w * x1


def smooth(x: np.ndarray, win: int) -> np.ndarray:
    """Simple moving-average smoothing."""
    if win <= 1:
        return x
    win = int(win)
    kernel = np.ones(win, dtype=np.float64) / win
    # pad edges to avoid shrink
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, kernel, mode="valid")


def synth_from_f0(
    f0_hz_frame: np.ndarray,
    conf_frame: np.ndarray,
    sr: int,
    hop_s: float,
    conf_thr: float,
    gate_soft: float,
    amp: float,
    add_harmonics: bool,
    vibrato_depth: float,
    vibrato_rate: float,
) -> np.ndarray:
    f0_hz_frame = np.asarray(f0_hz_frame, dtype=np.float64)
    conf_frame = np.asarray(conf_frame, dtype=np.float64)

    f0_hz_frame = np.where(np.isfinite(f0_hz_frame) & (f0_hz_frame > 0.0), f0_hz_frame, 0.0)
    conf_frame = np.where(np.isfinite(conf_frame), conf_frame, 0.0)

    # --- FIX: decide ONE n_samples and force everything to match it ---
    n_frames = len(f0_hz_frame)
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float32)

    # duration uses (n_frames-1)*hop, but we make sample count deterministic
    duration_s = max(0.0, (n_frames - 1) * hop_s)
    n_samples = int(np.floor(duration_s * sr)) + 1  # floor is deterministic
    n_samples = max(1, n_samples)

    f0_hz = interp_per_sample_with_hop(f0_hz_frame, sr=sr, hop_s=hop_s, n_samples=n_samples)
    conf = interp_per_sample_with_hop(conf_frame, sr=sr, hop_s=hop_s, n_samples=n_samples)

    # Optional vibrato (tiny)
    if vibrato_depth > 0:
        t = np.arange(n_samples, dtype=np.float64) / sr
        f0_hz = f0_hz * (1.0 + vibrato_depth * np.sin(2.0 * np.pi * vibrato_rate * t))

    # Gate / envelope from conf
    if gate_soft <= 0:
        env = (conf >= conf_thr).astype(np.float64)
    else:
        z = (conf - conf_thr) / gate_soft
        env = 1.0 / (1.0 + np.exp(-z))

    env *= (f0_hz > 0.0).astype(np.float64)

    # Smooth env (5ms)
    win = max(1, int(0.005 * sr))
    if win > 1:
        kernel = np.ones(win, dtype=np.float64) / win
        pad = win // 2
        envp = np.pad(env, (pad, pad), mode="edge")
        env = np.convolve(envp, kernel, mode="valid")

    # Phase accumulate
    phase_inc = 2.0 * np.pi * (f0_hz / float(sr))
    phase = np.cumsum(phase_inc)
    y = np.sin(phase)

    if add_harmonics:
        y += 0.35 * np.sin(2.0 * phase)
        y += 0.18 * np.sin(3.0 * phase)
        y *= 0.7

    # Safety: ensure same length (belt & suspenders)
    L = min(len(y), len(env))
    y = y[:L]
    env = env[:L]

    y = (amp * env) * y

    peak = float(np.max(np.abs(y))) if len(y) else 1.0
    if peak > 0.99:
        y = y / peak * 0.99

    return y.astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f0", type=str, required=True, help="Path to *_f0.npy")
    ap.add_argument("--conf", type=str, required=True, help="Path to *_conf.npy")
    ap.add_argument("--out", type=str, required=True, help="Output wav path")

    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--hop", type=float, default=0.01, help="Hop size in seconds (default 0.01 = 10ms)")
    ap.add_argument("--conf_thr", type=float, default=0.45)
    ap.add_argument("--gate_soft", type=float, default=0.06, help="0 for hard gate; >0 for soft gate width")
    ap.add_argument("--amp", type=float, default=0.25, help="Output amplitude (before safety normalize)")

    ap.add_argument("--no_harmonics", action="store_true", default=False, help="Disable harmonics (pure sine)")
    ap.add_argument("--vibrato_depth", type=float, default=0.0, help="Small vibrato depth (e.g., 0.002)")
    ap.add_argument("--vibrato_rate", type=float, default=5.5, help="Vibrato rate in Hz")

    args = ap.parse_args()

    f0 = np.load(args.f0)
    conf = np.load(args.conf)

    y = synth_from_f0(
        f0_hz_frame=f0,
        conf_frame=conf,
        sr=args.sr,
        hop_s=args.hop,
        conf_thr=args.conf_thr,
        gate_soft=args.gate_soft,
        amp=args.amp,
        add_harmonics=(not args.no_harmonics),
        vibrato_depth=args.vibrato_depth,
        vibrato_rate=args.vibrato_rate,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), y, args.sr)
    print(f"Wrote: {out_path}  (samples={len(y)}, sr={args.sr})")


if __name__ == "__main__":
    main()
