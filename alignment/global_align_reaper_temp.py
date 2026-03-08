#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Robust GLOBAL alignment (t_audio ≈ a * t_midi + b) using precomputed CREPE f0/conf.

Key idea:
- DO NOT assume audio_pitch and MIDI_pitch are in the same octave.
- We DO NOT transpose output MIDI.
- We ONLY use shift-invariant scoring internally to estimate (a,b).

Inputs (per stem) under --input_dir (a folder you pass in):
  - <stem>.mid
  - <stem>.wav/.mp3/.flac/.m4a/.ogg
  - <stem>_f0.npy
  - <stem>_conf.npy

Outputs under --output_dir:
  - output/midi/<stem>.mid                 (aligned MIDI: timing adjusted by a,b; pitch unchanged)
  - output/midi/<stem>_align.json          (alignment report)
  - output/audio/<stem>.wav                (cropped audio, ONLY if accepted)

Notes:
- Does NOT modify f0/conf NPY.
- Does NOT merge adjacent notes.
- No DTW / local warping: GLOBAL only.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import mido
import soundfile as sf

# ---------- Pitch helpers ----------

def hz_to_midi(hz: np.ndarray) -> np.ndarray:
    """Hz -> MIDI pitch float. hz<=0 -> nan."""
    hz = np.asarray(hz, dtype=np.float64)
    out = np.full_like(hz, np.nan, dtype=np.float64)
    mask = hz > 0
    out[mask] = 69.0 + 12.0 * np.log2(hz[mask] / 440.0)
    return out

def pc_distance(a_pc: np.ndarray, b_pc: np.ndarray) -> np.ndarray:
    """Pitch-class circular distance in semitones, range [0..6]."""
    d = (a_pc - b_pc) % 12
    return np.minimum(d, 12 - d)

# ---------- MIDI parsing (seconds) ----------

@dataclass
class NoteEvent:
    pitch: int
    onset: float
    offset: float
    channel: int = 0
    velocity: int = 64

def extract_notes_seconds(mid_path: Path) -> List[NoteEvent]:
    mf = mido.MidiFile(str(mid_path))
    tpb = mf.ticks_per_beat
    tempo = 500000  # default 120bpm
    cur = 0.0

    active: Dict[Tuple[int, int], List[Tuple[float, int]]] = {}
    notes: List[NoteEvent] = []

    merged = []
    for tr_i, track in enumerate(mf.tracks):
        abs_ticks = 0
        for msg in track:
            abs_ticks += msg.time
            merged.append((abs_ticks, tr_i, msg))
    merged.sort(key=lambda x: (x[0], x[1]))

    last_ticks = 0
    for abs_ticks, _tr_i, msg in merged:
        dt = abs_ticks - last_ticks
        last_ticks = abs_ticks
        cur += float(mido.tick2second(dt, tpb, tempo))

        if msg.type == "set_tempo":
            tempo = msg.tempo
            continue

        if msg.type == "note_on":
            ch = getattr(msg, "channel", 0)
            p = int(msg.note)
            v = int(msg.velocity)
            if v > 0:
                active.setdefault((ch, p), []).append((cur, v))
            else:
                key = (ch, p)
                if active.get(key):
                    s, sv = active[key].pop(0)
                    if cur > s + 1e-4:
                        notes.append(NoteEvent(pitch=p, onset=s, offset=cur, channel=ch, velocity=sv))

        elif msg.type == "note_off":
            ch = getattr(msg, "channel", 0)
            p = int(msg.note)
            key = (ch, p)
            if active.get(key):
                s, sv = active[key].pop(0)
                if cur > s + 1e-4:
                    notes.append(NoteEvent(pitch=p, onset=s, offset=cur, channel=ch, velocity=sv))

    # close any hanging notes at end
    end_time = cur
    for (ch, p), stack in active.items():
        for s, sv in stack:
            if end_time > s + 1e-4:
                notes.append(NoteEvent(pitch=p, onset=s, offset=end_time, channel=ch, velocity=sv))

    notes.sort(key=lambda n: (n.onset, n.offset, n.pitch, n.channel))
    return notes

def notes_to_frame_pitch(notes: List[NoteEvent], hop_s: float, t_end: Optional[float] = None) -> np.ndarray:
    if not notes:
        n = 0 if t_end is None else int(math.ceil(t_end / hop_s))
        return np.full((n,), np.nan, dtype=np.float64)
    if t_end is None:
        t_end = max(n.offset for n in notes)
    n_frames = int(math.ceil(t_end / hop_s))
    pitch = np.full((n_frames,), np.nan, dtype=np.float64)
    for n in notes:
        s = max(0, int(math.floor(n.onset / hop_s)))
        e = max(0, int(math.ceil(n.offset / hop_s)))
        e = min(e, n_frames)
        if e > s:
            pitch[s:e] = float(n.pitch)
    return pitch

# ---------- Resampling MIDI frames to audio frames given (a,b) ----------

def resample_midi_to_audio(
    midi_pitch: np.ndarray,
    hop_s: float,
    a: float,
    b: float,
    n_audio: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each audio frame t_audio, sample midi_pitch at t_midi = (t_audio - b)/a.
    Returns (resampled_pitch, valid_mask where resampled_pitch is finite).
    """
    t_audio = np.arange(n_audio, dtype=np.float64) * hop_s
    t_midi = (t_audio - b) / a
    idx = t_midi / hop_s

    within = (idx >= 0) & (idx <= (len(midi_pitch) - 1))
    res = np.full((n_audio,), np.nan, dtype=np.float64)
    if within.any():
        i0 = np.floor(idx[within]).astype(np.int64)
        i1 = np.minimum(i0 + 1, len(midi_pitch) - 1)
        w = idx[within] - i0
        p0 = midi_pitch[i0]
        p1 = midi_pitch[i1]
        good = np.isfinite(p0) & np.isfinite(p1)
        out = np.full((good.shape[0],), np.nan, dtype=np.float64)
        out[good] = (1.0 - w[good]) * p0[good] + w[good] * p1[good]
        res[within] = out

    valid = np.isfinite(res)
    return res, valid

# ---------- Scoring ----------

@dataclass
class ScoreResult:
    mae: float
    overlap: int
    est_shift: int  # semitones (internal only)

def score_pitchclass(audio_pitch: np.ndarray, audio_valid: np.ndarray,
                     midi_res: np.ndarray, midi_valid: np.ndarray) -> Tuple[float, int]:
    """
    Pitch-class MAE (0..6), higher score is better: score = -pc_mae.
    """
    mask = audio_valid & midi_valid & np.isfinite(audio_pitch) & np.isfinite(midi_res)
    n = int(mask.sum())
    if n <= 0:
        return (-1e9, 0)
    apc = (np.round(audio_pitch[mask]).astype(np.int64) % 12)
    mpc = (np.round(midi_res[mask]).astype(np.int64) % 12)
    pc_mae = float(np.mean(pc_distance(apc, mpc)))
    return (-pc_mae, n)

def score_shift_invariant(audio_pitch: np.ndarray, audio_valid: np.ndarray,
                          midi_res: np.ndarray, midi_valid: np.ndarray) -> ScoreResult:
    """
    Shift-invariant MAE on absolute pitch:
      est_shift = round(median(audio_pitch - midi_res))
      mae = mean(|audio_pitch - (midi_res + est_shift)|)

    NOTE: est_shift is ONLY for scoring/diagnosis. We DO NOT transpose output MIDI.
    """
    mask = audio_valid & midi_valid & np.isfinite(audio_pitch) & np.isfinite(midi_res)
    n = int(mask.sum())
    if n <= 0:
        return ScoreResult(mae=1e9, overlap=0, est_shift=0)
    diff = audio_pitch[mask] - midi_res[mask]
    est_shift = int(np.round(np.median(diff)))
    mae = float(np.mean(np.abs(audio_pitch[mask] - (midi_res[mask] + est_shift))))
    return ScoreResult(mae=mae, overlap=n, est_shift=est_shift)

# ---------- Alignment search (two-stage) ----------

@dataclass
class AlignResult:
    a: float
    b: float
    mae: float
    overlap_frames: int
    overlap_ratio_audio: float
    est_shift: int
    objective: float
    crop_start: float
    crop_end: float

def estimate_ab_two_stage(
    f0_hz: np.ndarray,
    conf: np.ndarray,
    midi_notes: List[NoteEvent],
    hop_s: float,
    conf_thr: float,
    a_min: float,
    a_max: float,
    a_step: float,
    b_step: float,
    min_overlap_sec: float,
    overlap_reward_w: float,
    # ---- NEW hard priors ----
    b_min_prior: float = -10.0,   # allow up to 10s early
    b_max_prior: float = 60.0,    # do NOT allow later than 1 min
    tail_margin: float = 5.0,     # allow MIDI end slightly beyond audio end
    min_overlap_ratio_midi: float = 0.35,  # require overlap covers >=35% of MIDI (dynamic)
    min_overlap_floor_sec: float = 30.0,   # at least 30s overlap
) -> AlignResult:
    audio_pitch = hz_to_midi(f0_hz)
    n_audio = len(audio_pitch)
    audio_valid = np.isfinite(audio_pitch) & (conf >= conf_thr)

    t_midi_end = max((n.offset for n in midi_notes), default=0.0)
    midi_pitch = notes_to_frame_pitch(midi_notes, hop_s=hop_s, t_end=t_midi_end)

    T_audio = (n_audio - 1) * hop_s if n_audio > 1 else 0.0
    T_midi = (len(midi_pitch) - 1) * hop_s if len(midi_pitch) > 1 else 0.0

    a_vals = np.arange(a_min, a_max + 1e-9, a_step, dtype=np.float64)
    denom_audio = int(max(1, audio_valid.sum()))

    # ---- NEW: dynamic minimum overlap ----
    # ---- NEW: dynamic minimum overlap (adaptive to short clips) ----
    # For long material, keep the floor prior (min_overlap_floor_sec). For short clips, cap it to a fraction of audio length.
    floor_sec = min_overlap_floor_sec
    if T_audio > 0.0:
        floor_sec = min(floor_sec, 0.6 * T_audio)
    min_overlap_sec_dynamic = max(min_overlap_sec, 2.0, floor_sec, min_overlap_ratio_midi * T_midi)
    if T_audio > 0.0:
        min_overlap_sec_dynamic = min(min_overlap_sec_dynamic, 0.6 * T_audio)
    min_overlap_frames_dynamic = int(math.ceil(min_overlap_sec_dynamic / hop_s))

    # ---------- Stage 1 (COARSE): pitch-class objective to get a0,b0 ----------
    coarse_b_step = max(1.0, b_step * 20.0)

    best1 = None  # (objective, a, b, overlap)
    for a in a_vals:
        # Theoretical bounds
        b_min_theory = -a * T_midi
        b_max_theory = T_audio

        # ---- NEW: apply hard prior + feasibility (avoid mapping MIDI far beyond audio end) ----
        b_min = max(b_min_theory, b_min_prior)
        b_max_feasible = min(b_max_theory, T_audio - a * T_midi + tail_margin)
        b_max = min(b_max_prior, b_max_feasible)

        if b_max <= b_min:
            continue

        for b in np.arange(b_min, b_max + 1e-9, coarse_b_step, dtype=np.float64):
            midi_res, midi_valid = resample_midi_to_audio(midi_pitch, hop_s, float(a), float(b), n_audio)
            s_pc, overlap = score_pitchclass(audio_pitch, audio_valid, midi_res, midi_valid)

            # ---- NEW: require long enough overlap (kills 12s coincidence) ----
            if overlap < min_overlap_frames_dynamic:
                continue

            obj = s_pc + overlap_reward_w * math.log1p(overlap)
            if best1 is None or obj > best1[0]:
                best1 = (obj, float(a), float(b), int(overlap))

    if best1 is None:
        return AlignResult(
            a=1.0, b=0.0, mae=1e9, overlap_frames=0, overlap_ratio_audio=0.0,
            est_shift=0, objective=-1e9, crop_start=0.0, crop_end=0.0
        )

    _, a0, b0, _ = best1

    # ---------- Stage 2 (FINE): shift-invariant MAE objective around b0 ----------
    fine_window = max(10.0, min(90.0, 0.25 * max(1.0, T_midi)))  # seconds
    b_fine_min = b0 - fine_window
    b_fine_max = b0 + fine_window

    best = None  # (objective, a, b, mae, overlap, est_shift)
    for a in a_vals:
        # ---- NEW: clamp fine search window to hard prior + feasibility ----
        b_min_theory = -a * T_midi
        b_max_theory = T_audio
        b_min_allowed = max(b_min_theory, b_min_prior)
        b_max_feasible = min(b_max_theory, T_audio - a * T_midi + tail_margin)
        b_max_allowed = min(b_max_prior, b_max_feasible)

        b_lo = max(b_fine_min, b_min_allowed)
        b_hi = min(b_fine_max, b_max_allowed)
        if b_hi <= b_lo:
            continue

        for b in np.arange(b_lo, b_hi + 1e-9, b_step, dtype=np.float64):
            midi_res, midi_valid = resample_midi_to_audio(midi_pitch, hop_s, float(a), float(b), n_audio)
            sr = score_shift_invariant(audio_pitch, audio_valid, midi_res, midi_valid)

            # ---- NEW: require long enough overlap ----
            if sr.overlap < min_overlap_frames_dynamic:
                continue

            obj = (-sr.mae) + overlap_reward_w * math.log1p(sr.overlap)
            if best is None or obj > best[0]:
                best = (obj, float(a), float(b), float(sr.mae), int(sr.overlap), int(sr.est_shift))

    if best is None:
        # fallback to coarse result; compute mae for report
        midi_res, midi_valid = resample_midi_to_audio(midi_pitch, hop_s, a0, b0, n_audio)
        sr = score_shift_invariant(audio_pitch, audio_valid, midi_res, midi_valid)
        best = (-sr.mae, a0, b0, sr.mae, sr.overlap, sr.est_shift)
    
    obj, a_best, b_best, mae, overlap, est_shift = best

    # ---- Micro refine around best (a0,b0) ----
    a0 = a_best
    b0 = b_best

    a_micro_step = 0.001   # <- 关键：千分级
    b_micro_step = 0.01
    a_micro_radius = 0.02
    b_micro_radius = 1.0

    best_micro = None  # (objective, a, b, mae, overlap, est_shift)

    for a in np.arange(a0 - a_micro_radius, a0 + a_micro_radius + 1e-12, a_micro_step):
        if a < a_min or a > a_max:
            continue

        # 如果你用了 b prior，也要 clamp（按你之前的 [-10,60] 逻辑）
        b_lo = b0 - b_micro_radius
        b_hi = b0 + b_micro_radius

        for b in np.arange(b_lo, b_hi + 1e-12, b_micro_step):
            midi_res, midi_valid = resample_midi_to_audio(midi_pitch, hop_s, float(a), float(b), n_audio)
            sr = score_shift_invariant(audio_pitch, audio_valid, midi_res, midi_valid)
            if sr.overlap < min_overlap_frames_dynamic:
                continue
            obj = (-sr.mae) + overlap_reward_w * math.log1p(sr.overlap)
            if best_micro is None or obj > best_micro[0]:
                best_micro = (obj, float(a), float(b), float(sr.mae), int(sr.overlap), int(sr.est_shift))

    if best_micro is not None:
        best = best_micro

    obj, a_best, b_best, mae, overlap, est_shift = best
    
    overlap_ratio_audio = float(overlap / denom_audio)

    crop_start = max(0.0, b_best)
    crop_end = min(T_audio, b_best + a_best * T_midi)

    return AlignResult(
        a=a_best,
        b=b_best,
        mae=mae,
        overlap_frames=overlap,
        overlap_ratio_audio=overlap_ratio_audio,
        est_shift=est_shift,
        objective=float(obj),
        crop_start=float(crop_start),
        crop_end=float(crop_end),
    )

# ---------- Write aligned MIDI (timing only; pitch unchanged) ----------

def write_aligned_midi(
    out_mid_path: Path,
    midi_notes: List[NoteEvent],
    a: float,
    b: float,
    tempo_us_per_beat: int,
    ticks_per_beat: int,
    crop_start: float = 0.0,
) -> None:
    transformed: List[NoteEvent] = []
    for n in midi_notes:
        on = a * n.onset + b - crop_start
        off = a * n.offset + b - crop_start
        if off <= 0:
            continue
        on = max(0.0, on)
        off = max(0.0, off)
        if off > on + 1e-4:
            transformed.append(NoteEvent(n.pitch, on, off, n.channel, n.velocity))

    events = []
    for n in transformed:
        events.append((n.onset, 1, mido.Message("note_on", note=int(n.pitch), velocity=int(n.velocity), channel=int(n.channel), time=0)))
        events.append((n.offset, 0, mido.Message("note_off", note=int(n.pitch), velocity=0, channel=int(n.channel), time=0)))
    events.sort(key=lambda x: (x[0], x[1]))

    mf = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)

    tr.append(mido.MetaMessage("set_tempo", tempo=tempo_us_per_beat, time=0))
    ticks_per_second = ticks_per_beat * (1_000_000.0 / tempo_us_per_beat)

    last_time = 0.0
    for t, _order, msg in events:
        dt = float(t - last_time)
        if dt < 0:
            dt = 0.0
        msg.time = max(0, int(round(dt * ticks_per_second)))
        tr.append(msg)
        last_time = float(t)

    tr.append(mido.MetaMessage("end_of_track", time=0))
    out_mid_path.parent.mkdir(parents=True, exist_ok=True)
    mf.save(str(out_mid_path))

# ---------- Audio crop (ONLY if accepted) ----------

def crop_audio_to_region(
    audio_path: Path,
    out_wav_path: Path,
    start_s: float,
    end_s: float,
) -> None:
    data, sr = sf.read(str(audio_path), always_2d=False)
    if data is None or len(data) == 0:
        return
    if data.ndim > 1:
        data = data.mean(axis=1)
    s = int(max(0.0, start_s) * sr)
    e = int(min((len(data) - 1) / sr, end_s) * sr)
    if e <= s + int(0.3 * sr):
        return
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), data[s:e], sr)

def find_audio_for_stem(folder: Path, stem: str) -> Optional[Path]:
    for ext in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
        p = folder / f"{stem}{ext}"
        if p.exists():
            return p
    return None

# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default="input")
    ap.add_argument("--output_dir", type=str, default="output")

    ap.add_argument("--hop_s", type=float, default=0.01)
    ap.add_argument("--conf_thr", type=float, default=0.45)

    ap.add_argument("--a_min", type=float, default=0.7)
    ap.add_argument("--a_max", type=float, default=1.4)
    ap.add_argument("--a_step", type=float, default=0.02)

    ap.add_argument("--b_step", type=float, default=0.05)
    ap.add_argument("--min_overlap_sec", type=float, default=10.0)
    ap.add_argument("--no-trim_midi_leading", action="store_false", dest="trim_midi_leading", default=True,
                    help="Do not trim leading silence from MIDI (default: trim) before alignment")

    # accept gates
    ap.add_argument("--mae_max", type=float, default=5.0)  # shift-invariant MAE threshold
    ap.add_argument("--min_overlap_ratio_audio", type=float, default=0.25)

    # objective: overlap reward (tune if needed)
    ap.add_argument("--overlap_reward_w", type=float, default=0.02)

    # MIDI writing
    ap.add_argument("--tempo_us_per_beat", type=int, default=500000)
    ap.add_argument("--ticks_per_beat", type=int, default=480)

    args = ap.parse_args()

    inp = Path(args.input_dir)
    out = Path(args.output_dir)

    # Support two possible layouts:
    # 1) flat folder: inp/*.mid, inp/<stem>.wav, inp/<stem>_f0.npy, inp/<stem>_conf.npy
    # 2) subfolders: inp/midi/*.mid, inp/wav/*.wav, inp/f0/*_f0.npy, inp/f0/*_conf.npy
    if (inp / "midi").exists():
        midi_dir = inp / "midi"
        audio_dir = inp / "wav"
        f0_dir = inp / "f0"
    else:
        midi_dir = inp
        audio_dir = inp
        f0_dir = inp

    out_midi_dir = out / "midi"
    out_audio_dir = out / "wav"
    out_f0_dir = out / "f0"
    out_json_dir = out / "log"

    mids = sorted(midi_dir.glob("*.mid"))
    if not mids:
        print(f"[WARN] No .mid found in {midi_dir}")
        return

    for mid_path in mids:
        stem = mid_path.stem
        f0_path = f0_dir / f"{stem}_f0.npy"
        conf_path = f0_dir / f"{stem}_conf.npy"
        audio_path = find_audio_for_stem(audio_dir, stem)

        if not f0_path.exists() or not conf_path.exists():
            print(f"[SKIP] {stem}: missing f0/conf npy")
            continue
        if audio_path is None:
            print(f"[SKIP] {stem}: missing audio")
            continue

        f0 = np.load(str(f0_path))
        conf = np.load(str(conf_path))

        midi_notes = extract_notes_seconds(mid_path)
        if not midi_notes:
            print(f"[WARN] {stem}: no notes extracted; skip outputs")
            continue

        # Optional: trim leading silence in MIDI by shifting first note to t=0
        if getattr(args, "trim_midi_leading", False):
            first_onset = min((n.onset for n in midi_notes), default=0.0)
            if first_onset > 1e-9:
                for n in midi_notes:
                    n.onset = float(n.onset - first_onset)
                    n.offset = float(n.offset - first_onset)

        res = estimate_ab_two_stage(
            f0_hz=f0,
            conf=conf,
            midi_notes=midi_notes,
            hop_s=args.hop_s,
            conf_thr=args.conf_thr,
            a_min=args.a_min,
            a_max=args.a_max,
            a_step=args.a_step,
            b_step=args.b_step,
            min_overlap_sec=args.min_overlap_sec,
            overlap_reward_w=args.overlap_reward_w,
        )

        # ---- Acceptance gates (adaptive to short clips) ----
        T_audio = (len(f0) - 1) * args.hop_s if len(f0) > 1 else 0.0
        min_overlap_sec_accept = args.min_overlap_sec
        if T_audio > 0.0:
            min_overlap_sec_accept = min(min_overlap_sec_accept, 0.6 * T_audio)
            min_overlap_sec_accept = max(1.5, min_overlap_sec_accept)
            min_overlap_sec_accept = min(min_overlap_sec_accept, T_audio)
        min_overlap_frames = int(math.ceil(min_overlap_sec_accept / args.hop_s)) if min_overlap_sec_accept > 0.0 else 0
        ok_overlap = res.overlap_frames >= min_overlap_frames
        ok_ratio = res.overlap_ratio_audio >= args.min_overlap_ratio_audio
        mae_max_use = min(args.mae_max, 2.5) if (T_audio > 0.0 and T_audio < 20.0) else args.mae_max
        ok_mae = res.mae <= mae_max_use
        accepted = bool(ok_overlap and ok_ratio and ok_mae)

        if accepted:
            a_use, b_use = res.a, res.b
            print(f"[OK] {stem}: a={a_use:.3f} b={b_use:.3f} "
                  f"MAE(si)={res.mae:.2f} overlap={res.overlap_frames} "
                  f"ratio={res.overlap_ratio_audio:.3f} est_shift={res.est_shift:+d}st")
        else:
            print(f"[FAIL] {stem}: best a={res.a:.3f} b={res.b:.3f} "
                  f"MAE(si)={res.mae:.2f} overlap={res.overlap_frames} "
                  f"ratio={res.overlap_ratio_audio:.3f} est_shift={res.est_shift:+d}st "
                  f"=> skip outputs")
            continue

        # write MIDI (aligned timing only if accepted)
        write_aligned_midi(
            out_mid_path=out_midi_dir / f"{stem}.mid",
            midi_notes=midi_notes,
            a=a_use,
            b=b_use,
            tempo_us_per_beat=args.tempo_us_per_beat,
            ticks_per_beat=args.ticks_per_beat,
            crop_start=res.crop_start,
        )

        # crop audio ONLY if accepted
        if accepted:
            try:
                crop_audio_to_region(
                    audio_path=audio_path,
                    out_wav_path=out_audio_dir / f"{stem}.wav",
                    start_s=res.crop_start,
                    end_s=res.crop_end,
                )
            except Exception as e:
                print(f"[WARN] {stem}: audio crop failed: {e}")

            # Also trim and save f0/conf arrays to output/f0 (match cropped audio window)
            try:
                out_f0_dir.mkdir(parents=True, exist_ok=True)
                hop = float(args.hop_s)
                n = len(f0)
                if n > 0 and hop > 0:
                    i0 = int(math.floor(res.crop_start / hop))
                    i1 = int(math.ceil(res.crop_end / hop))
                    i0 = max(0, min(n, i0))
                    i1 = max(0, min(n, i1))
                    f0_t = f0[i0:i1]
                    conf_t = conf[i0:i1]
                    np.save(out_f0_dir / f"{stem}_f0.npy", f0_t)
                    np.save(out_f0_dir / f"{stem}_conf.npy", conf_t)
            except Exception as e:
                print(f"[WARN] {stem}: f0/conf save failed: {e}")

        # report
        rep = {
            "stem": stem,
            "input": {
                "midi": str(mid_path),
                "audio": str(audio_path),
                "f0_npy": str(f0_path),
                "conf_npy": str(conf_path),
            },
            "params": {
                "hop_s": args.hop_s,
                "conf_thr": args.conf_thr,
                "a_min": args.a_min,
                "a_max": args.a_max,
                "a_step": args.a_step,
                "b_step": args.b_step,
                "min_overlap_sec": args.min_overlap_sec,
                "mae_max": args.mae_max,
                "min_overlap_ratio_audio": args.min_overlap_ratio_audio,
                "overlap_reward_w": args.overlap_reward_w,
                "trim_midi_leading": bool(getattr(args, "trim_midi_leading", False)),
            },
            "best": {
                "a": res.a,
                "b": res.b,
                "mae_shift_invariant": res.mae,
                "overlap_frames": res.overlap_frames,
                "overlap_ratio_audio": res.overlap_ratio_audio,
                "estimated_pitch_shift_semitones": res.est_shift,
                "objective": res.objective,
                "crop_start": res.crop_start,
                "crop_end": res.crop_end,
            },
            "accepted": {
                "accepted": accepted,
                "a_used": a_use,
                "b_used": b_use,
            },
        }
        out_json_dir.mkdir(parents=True, exist_ok=True)
        with open(out_json_dir / f"{stem}_align.json", "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
