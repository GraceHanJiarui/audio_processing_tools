#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Estimate and apply OCTAVE transposition to MIDI before alignment.

We only try k in {-24, -12, 0, +12, +24} semitones (octave steps),
based on matching audio pitch (from f0/conf NPY) with MIDI pitch frames.

Input (flat folder OR subfolders):
  - <stem>.mid
  - <stem>_f0.npy
  - <stem>_conf.npy

Output:
  - output/midi/<stem>.mid                 (transposed MIDI; timing unchanged)
  - output/midi/<stem>_transpose.json      (report)

This is intended to run BEFORE your global_align script.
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


# -------------------------
# Hz -> MIDI float
# -------------------------
def hz_to_midi(hz: np.ndarray) -> np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    out = np.full_like(hz, np.nan, dtype=np.float64)
    m = hz > 0
    out[m] = 69.0 + 12.0 * np.log2(hz[m] / 440.0)
    return out


def pc_distance(a_pc: np.ndarray, b_pc: np.ndarray) -> np.ndarray:
    d = (a_pc - b_pc) % 12
    return np.minimum(d, 12 - d)


# -------------------------
# MIDI note events in seconds
# -------------------------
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
    tempo = 500000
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
                        notes.append(NoteEvent(p, s, cur, ch, sv))

        elif msg.type == "note_off":
            ch = getattr(msg, "channel", 0)
            p = int(msg.note)
            key = (ch, p)
            if active.get(key):
                s, sv = active[key].pop(0)
                if cur > s + 1e-4:
                    notes.append(NoteEvent(p, s, cur, ch, sv))

    end_time = cur
    for (ch, p), stack in active.items():
        for s, sv in stack:
            if end_time > s + 1e-4:
                notes.append(NoteEvent(p, s, end_time, ch, sv))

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


# -------------------------
# Resample MIDI frames to audio frames for candidate (a,b)
# -------------------------
def resample_midi_to_audio(midi_pitch: np.ndarray, hop_s: float, a: float, b: float, n_audio: int) -> Tuple[np.ndarray, np.ndarray]:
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


def score_for_k(
    audio_pitch: np.ndarray,
    audio_valid: np.ndarray,
    midi_pitch: np.ndarray,
    hop_s: float,
    k: int,
    a_vals: np.ndarray,
    b_step: float,
    min_overlap_frames: int,
    overlap_reward_w: float,
) -> Tuple[float, float, float, int, float]:
    """
    Returns best tuple for this k:
      (objective, a, b, overlap, pc_mae)
    objective = -pc_mae + overlap_reward_w * log1p(overlap)
    """
    n_audio = len(audio_pitch)
    T_audio = (n_audio - 1) * hop_s if n_audio > 1 else 0.0
    T_midi = (len(midi_pitch) - 1) * hop_s if len(midi_pitch) > 1 else 0.0

    best = None  # (objective, a, b, overlap, pc_mae)

    # coarse b for speed (you can tighten if needed)
    coarse_b_step = max(1.0, b_step * 20.0)

    for a in a_vals:
        b_min = -a * T_midi
        b_max = T_audio
        for b in np.arange(b_min, b_max + 1e-9, coarse_b_step, dtype=np.float64):
            midi_res, midi_valid = resample_midi_to_audio(midi_pitch + k, hop_s, float(a), float(b), n_audio)

            mask = audio_valid & midi_valid & np.isfinite(audio_pitch) & np.isfinite(midi_res)
            overlap = int(mask.sum())
            if overlap < min_overlap_frames:
                continue

            apc = (np.round(audio_pitch[mask]).astype(np.int64) % 12)
            mpc = (np.round(midi_res[mask]).astype(np.int64) % 12)
            pc_mae = float(np.mean(pc_distance(apc, mpc)))

            obj = (-pc_mae) + overlap_reward_w * math.log1p(overlap)

            if best is None or obj > best[0]:
                best = (obj, float(a), float(b), overlap, pc_mae)

    if best is None:
        return (-1e9, 1.0, 0.0, 0, 1e9)
    return best


# -------------------------
# Apply transposition to MIDI (pitch only; timing unchanged)
# -------------------------
def transpose_midi_pitch_only(in_mid: Path, out_mid: Path, k: int) -> None:
    mf = mido.MidiFile(str(in_mid))
    out = mido.MidiFile(ticks_per_beat=mf.ticks_per_beat)

    for track in mf.tracks:
        new_tr = mido.MidiTrack()
        for msg in track:
            if msg.type in ("note_on", "note_off"):
                p = int(msg.note) + int(k)
                p = max(0, min(127, p))
                new_tr.append(msg.copy(note=p))
            else:
                new_tr.append(msg.copy())
        out.tracks.append(new_tr)

    out_mid.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(out_mid))


def find_layout(inp: Path) -> Tuple[Path, Path]:
    """
    Returns (midi_dir, f0_dir). Supports:
      flat: inp/*.mid and inp/*_f0.npy
      sub:  inp/midi/*.mid and inp/f0/*_f0.npy
    """
    if (inp / "midi").exists():
        return inp / "midi", inp / "f0"
    return inp, inp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default="input")
    ap.add_argument("--output_dir", type=str, default="output")

    ap.add_argument("--hop_s", type=float, default=0.01)
    ap.add_argument("--conf_thr", type=float, default=0.45)

    ap.add_argument("--a_min", type=float, default=0.7)
    ap.add_argument("--a_max", type=float, default=1.4)
    ap.add_argument("--a_step", type=float, default=0.05)

    ap.add_argument("--b_step", type=float, default=0.1)
    ap.add_argument("--min_overlap_sec", type=float, default=8.0)

    ap.add_argument("--overlap_reward_w", type=float, default=0.02)

    # octave candidates only
    ap.add_argument("--k_candidates", type=str, default="-24,-12,0,12,24")

    args = ap.parse_args()

    inp = Path(args.input_dir)
    out = Path(args.output_dir)
    out_midi_dir = out / "midi"

    midi_dir, f0_dir = find_layout(inp)
    mids = sorted(midi_dir.glob("*.mid"))
    if not mids:
        print(f"[WARN] No .mid found in {midi_dir}")
        return

    a_vals = np.arange(args.a_min, args.a_max + 1e-9, args.a_step, dtype=np.float64)
    min_overlap_frames = int(math.ceil(args.min_overlap_sec / args.hop_s))
    k_list = [int(x.strip()) for x in args.k_candidates.split(",") if x.strip()]

    for mid_path in mids:
        stem = mid_path.stem
        f0_path = f0_dir / f"{stem}_f0.npy"
        conf_path = f0_dir / f"{stem}_conf.npy"

        if not f0_path.exists() or not conf_path.exists():
            print(f"[SKIP] {stem}: missing f0/conf")
            continue

        f0 = np.load(str(f0_path))
        conf = np.load(str(conf_path))

        notes = extract_notes_seconds(mid_path)
        if not notes:
            print(f"[SKIP] {stem}: no notes extracted")
            continue

        audio_pitch = hz_to_midi(f0)
        audio_valid = np.isfinite(audio_pitch) & (conf >= args.conf_thr)

        t_end = max(n.offset for n in notes)
        midi_pitch = notes_to_frame_pitch(notes, hop_s=args.hop_s, t_end=t_end)

        best_all = None  # (objective, k, a, b, overlap, pc_mae)
        for k in k_list:
            obj, a, b, overlap, pc_mae = score_for_k(
                audio_pitch=audio_pitch,
                audio_valid=audio_valid,
                midi_pitch=midi_pitch,
                hop_s=args.hop_s,
                k=k,
                a_vals=a_vals,
                b_step=args.b_step,
                min_overlap_frames=min_overlap_frames,
                overlap_reward_w=args.overlap_reward_w,
            )
            if best_all is None or obj > best_all[0]:
                best_all = (obj, int(k), float(a), float(b), int(overlap), float(pc_mae))

        if best_all is None:
            print(f"[FAIL] {stem}: cannot score any k")
            continue

        obj, k_best, a_best, b_best, overlap, pc_mae = best_all
        print(f"[OK] {stem}: choose k={k_best:+d} st (octave) | coarse a={a_best:.3f} b={b_best:.3f} "
              f"overlap={overlap} pc_mae={pc_mae:.2f} obj={obj:.3f}")

        # Write transposed MIDI (pitch only; keep timing)
        out_mid = out_midi_dir / f"{stem}.mid"
        transpose_midi_pitch_only(mid_path, out_mid, k_best)

        # Report
        rep = {
            "stem": stem,
            "input_midi": str(mid_path),
            "output_midi": str(out_mid),
            "chosen_k_semitones": k_best,
            "coarse_alignment_hint": {
                "a": a_best,
                "b": b_best,
                "overlap_frames": overlap,
                "pitchclass_mae": pc_mae,
                "objective": obj,
            },
            "params": {
                "hop_s": args.hop_s,
                "conf_thr": args.conf_thr,
                "a_min": args.a_min,
                "a_max": args.a_max,
                "a_step": args.a_step,
                "b_step": args.b_step,
                "min_overlap_sec": args.min_overlap_sec,
                "overlap_reward_w": args.overlap_reward_w,
                "k_candidates": k_list,
            },
        }
        with open(out_midi_dir / f"{stem}_transpose.json", "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
