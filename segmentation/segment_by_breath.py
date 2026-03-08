#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
segment_by_breath.py

Slice aligned vocal audio + corresponding MIDI into phrase-like segments using breath gaps
(long unvoiced regions in f0/conf). Designed for imperfect global alignment:
- Boundaries are derived ONLY from audio (f0/conf), not from MIDI.
- MIDI is cut with a safety pad (default 0.5s) and clipped at window edges.
- No merging of adjacent notes.

Input layout:
  input/wav/*.wav|*.mp3
  input/midi/*.mid
  input/f0/*_f0.npy
  input/f0/*_conf.npy

Output layout (overwritten by default):
  output/wav/<stem>__segXXX.wav
  output/midi/<stem>__segXXX.mid
  output/segments/<stem>_segments.json

Options:
  --skip_existing : if output segment files already exist, skip writing them.

Notes:
- Audio output is WAV (even if input is MP3).
- MIDI writing assumes constant tempo (uses first tempo event if present, else 120 BPM).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import mido
except Exception:
    mido = None


# ----------------------------
# Audio I/O (wav/mp3)
# ----------------------------
def load_audio_any(path: Path) -> Tuple[np.ndarray, int]:
    """
    Load wav/mp3 to mono float32.
    Tries soundfile first; falls back to librosa (often handles mp3 via audioread).
    """
    try:
        import soundfile as sf  # type: ignore
        y, sr = sf.read(str(path), always_2d=True)
        y = y.astype(np.float32)
        y = np.mean(y, axis=1)
        return y, int(sr)
    except Exception:
        pass

    try:
        import librosa  # type: ignore
        y, sr = librosa.load(str(path), sr=None, mono=True)
        return y.astype(np.float32), int(sr)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load audio: {path}. Install soundfile or librosa; mp3 requires a decoder. Last error: {e}"
        )


def write_wav(path: Path, y: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import soundfile as sf  # type: ignore
    sf.write(str(path), np.asarray(y, dtype=np.float32), int(sr))




def median_filter_1d(x: np.ndarray, k: int) -> np.ndarray:
    """Simple median filter (odd k). Falls back to x if k<=1."""
    x = np.asarray(x)
    if k <= 1:
        return x
    if k % 2 == 0:
        k += 1
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    out = np.empty_like(xp[pad:-pad])
    for i in range(len(out)):
        out[i] = np.median(xp[i:i+k])
    return out


def frame_rms(
    y: np.ndarray,
    sr: int,
    n_frames: int,
    hop_s: float,
    win_s: float = 0.03,
) -> np.ndarray:
    """Compute RMS per frame centered at i*hop_s using a window of win_s."""
    y = np.asarray(y, dtype=np.float64)
    N = len(y)
    win_n = max(16, int(round(win_s * sr)))
    half = win_n // 2
    y2 = y * y
    c = np.concatenate([[0.0], np.cumsum(y2)])
    rms = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        center = int(round(i * hop_s * sr))
        l = max(0, center - half)
        r = min(N, center + half)
        if r <= l:
            rms[i] = 0.0
        else:
            rms[i] = math.sqrt((c[r] - c[l]) / (r - l))
    return rms

# ----------------------------
# Breath gap detection
# ----------------------------
@dataclass
class Gap:
    start_sec: float
    end_sec: float

    @property
    def dur_sec(self) -> float:
        return self.end_sec - self.start_sec

    @property
    def center_sec(self) -> float:
        return 0.5 * (self.start_sec + self.end_sec)


def find_unvoiced_gaps(
    f0: np.ndarray,
    conf: np.ndarray,
    rms: Optional[np.ndarray],
    hop_s: float,
    conf_thr_gap: float,
    gap_sec: float,
    ctx_sec: float = 0.20,
    rms_thr: Optional[float] = None,
) -> List[Gap]:
    f0 = np.asarray(f0, dtype=np.float64)
    conf = np.asarray(conf, dtype=np.float64)
    n = min(len(f0), len(conf))
    if n <= 0:
        return []

    base_unv = (conf[:n] < conf_thr_gap) | (f0[:n] <= 0) | ~np.isfinite(f0[:n]) | ~np.isfinite(conf[:n])
    if rms is not None and rms_thr is not None:
        rr = np.asarray(rms[:n], dtype=np.float64)
        base_unv = base_unv & (rr < float(rms_thr))
    unv = base_unv
    min_frames = int(math.ceil(gap_sec / hop_s))

    gaps: List[Gap] = []
    i = 0
    while i < n:
        if not unv[i]:
            i += 1
            continue
        j = i + 1
        while j < n and unv[j]:
            j += 1
        if (j - i) >= min_frames:
            # Require voiced context on both sides to avoid cutting on consonants/conf dips.
            ctx_frames = int(math.ceil(ctx_sec / hop_s))
            left0 = max(0, i - ctx_frames)
            left1 = i
            right0 = j
            right1 = min(n, j + ctx_frames)
            # voiced if not unv and f0 finite
            left_voiced = (~unv[left0:left1]).sum() if left1 > left0 else 0
            right_voiced = (~unv[right0:right1]).sum() if right1 > right0 else 0
            if left_voiced == 0 or right_voiced == 0:
                i = j
                continue
            gaps.append(Gap(start_sec=i * hop_s, end_sec=j * hop_s))
        i = j
    return gaps


def build_segments_from_strong_gaps(T_audio: float, strong_gaps: List[Gap], min_cut_spacing: float = 1.2) -> List[Tuple[float, float]]:
    cut_times_raw = sorted({g.center_sec for g in strong_gaps if 0.0 < g.center_sec < T_audio})
    # prune cuts that are too close (prevents tiny segments when gaps cluster)
    cut_times = []
    last = None
    for t in cut_times_raw:
        if last is None or (t - last) >= float(min_cut_spacing):
            cut_times.append(t)
            last = t
    segs: List[Tuple[float, float]] = []
    t0 = 0.0
    for t in cut_times:
        if t > t0 + 1e-3:
            segs.append((t0, t))
        t0 = t
    if T_audio > t0 + 1e-3:
        segs.append((t0, T_audio))
    return segs


def refine_long_segments_with_weak_gaps(
    segs: List[Tuple[float, float]],
    weak_gaps: List[Gap],
    target_max: float,
) -> List[Tuple[float, float]]:
    """
    Soft max length: if segment > target_max, try to split using weak gap centers inside.
    If no weak gap exists inside, keep it long (no hard time cut).
    """
    if target_max <= 0:
        return segs

    weak_centers = sorted({g.center_sec for g in weak_gaps})

    out: List[Tuple[float, float]] = []
    for (a, b) in segs:
        stack = [(a, b)]
        while stack:
            s0, s1 = stack.pop()
            if (s1 - s0) <= target_max:
                out.append((s0, s1))
                continue

            mids = 0.5 * (s0 + s1)
            cands = [t for t in weak_centers if s0 < t < s1]
            if not cands:
                out.append((s0, s1))
                continue

            cut = min(cands, key=lambda t: abs(t - mids))
            # avoid silly tiny pieces
            if (cut - s0) < 1.0 or (s1 - cut) < 1.0:
                cands_sorted = sorted(cands, key=lambda t: abs(t - mids))
                ok = None
                for t in cands_sorted:
                    if (t - s0) >= 1.0 and (s1 - t) >= 1.0:
                        ok = t
                        break
                if ok is None:
                    out.append((s0, s1))
                    continue
                cut = ok

            stack.append((cut, s1))
            stack.append((s0, cut))

    out.sort(key=lambda x: x[0])
    return out




def merge_short_segments(
    segs: List[Tuple[float, float]],
    min_len: float,
) -> List[Tuple[float, float]]:
    """Merge segments shorter than min_len with a neighbor (preferring the smaller boundary gap)."""
    if min_len <= 0 or len(segs) <= 1:
        return segs

    segs = [(float(a), float(b)) for (a, b) in segs if b > a + 1e-6]
    if len(segs) <= 1:
        return segs

    changed = True
    while changed and len(segs) > 1:
        changed = False
        # find shortest segment below threshold
        lens = [b - a for a, b in segs]
        k = int(np.argmin(lens))
        if lens[k] >= min_len:
            break

        a, b = segs[k]
        # choose merge direction
        if k == 0:
            # merge into next
            segs[1] = (a, segs[1][1])
            segs.pop(0)
        elif k == len(segs) - 1:
            # merge into prev
            segs[-2] = (segs[-2][0], b)
            segs.pop()
        else:
            # compare adjacent boundary gaps: gap_left = a - prev_end, gap_right = next_start - b (should be ~0)
            prev_a, prev_b = segs[k - 1]
            next_a, next_b = segs[k + 1]
            # prefer merging across the "weaker" separator (smaller time discontinuity; usually 0)
            # if equal, merge with the shorter neighbor to keep balance
            left_neighbor_len = prev_b - prev_a
            right_neighbor_len = next_b - next_a
            # default: merge with the neighbor that yields a segment closer to min_len and not absurdly long
            merge_left_len = (b - prev_a)
            merge_right_len = (next_b - a)
            # choose the merge that minimizes |len - 8s| (rough target) but respects min_len
            target = 8.0
            score_left = abs(merge_left_len - target)
            score_right = abs(merge_right_len - target)
            if score_left <= score_right:
                segs[k - 1] = (prev_a, b)
                segs.pop(k)
            else:
                segs[k + 1] = (a, next_b)
                segs.pop(k)
        changed = True

    # ensure sorted and contiguous-ish
    segs.sort(key=lambda x: x[0])
    return segs


# ----------------------------
# MIDI parsing and slicing
# ----------------------------
@dataclass
class NoteEvent:
    pitch: int
    start_sec: float
    end_sec: float
    velocity: int = 64


def _first_tempo_us_per_beat(mid: "mido.MidiFile") -> int:
    tempo = mido.bpm2tempo(120)
    for tr in mid.tracks:
        for msg in tr:
            if msg.type == "set_tempo":
                return int(msg.tempo)
    return int(tempo)


def midi_to_note_events_seconds(midi_path: Path) -> Tuple[List[NoteEvent], int, int]:
    if mido is None:
        raise RuntimeError("Missing dependency: mido. Run: pip install mido")

    mid = mido.MidiFile(str(midi_path))
    tpq = int(mid.ticks_per_beat)
    tempo = _first_tempo_us_per_beat(mid)
    s_per_tick = (tempo / 1e6) / tpq

    open_notes: Dict[Tuple[int, int], Tuple[float, int]] = {}
    events: List[NoteEvent] = []

    for tr in mid.tracks:
        t = 0.0
        for msg in tr:
            t += float(msg.time) * s_per_tick
            if msg.type == "note_on" and msg.velocity > 0:
                key = (getattr(msg, "channel", 0), int(msg.note))
                if key in open_notes:
                    st, vel = open_notes.pop(key)
                    if t > st + 1e-4:
                        events.append(NoteEvent(pitch=key[1], start_sec=st, end_sec=t, velocity=vel))
                open_notes[key] = (t, int(msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (getattr(msg, "channel", 0), int(msg.note))
                if key in open_notes:
                    st, vel = open_notes.pop(key)
                    if t > st + 1e-4:
                        events.append(NoteEvent(pitch=key[1], start_sec=st, end_sec=t, velocity=vel))

    events.sort(key=lambda x: (x.start_sec, x.end_sec, x.pitch))
    return events, tpq, tempo


def slice_note_events(events: List[NoteEvent], win_start: float, win_end: float) -> List[NoteEvent]:
    out: List[NoteEvent] = []
    for ev in events:
        if ev.end_sec <= win_start or ev.start_sec >= win_end:
            continue
        s = max(ev.start_sec, win_start)
        e = min(ev.end_sec, win_end)
        if e <= s + 1e-4:
            continue
        # shift to window-local time
        out.append(NoteEvent(pitch=ev.pitch, start_sec=s - win_start, end_sec=e - win_start, velocity=ev.velocity))
    return out


def note_events_to_midi(
    events: List[NoteEvent],
    out_path: Path,
    ticks_per_beat: int,
    tempo_us_per_beat: int,
) -> None:
    if mido is None:
        raise RuntimeError("Missing dependency: mido. Run: pip install mido")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(ticks_per_beat=int(ticks_per_beat))
    tr = mido.MidiTrack()
    mid.tracks.append(tr)

    tr.append(mido.MetaMessage("set_tempo", tempo=int(tempo_us_per_beat), time=0))

    s_per_tick = (tempo_us_per_beat / 1e6) / ticks_per_beat

    msgs = []
    for ev in events:
        on_t = max(0.0, float(ev.start_sec))
        off_t = max(on_t + 1e-4, float(ev.end_sec))
        on_tick = int(round(on_t / s_per_tick))
        off_tick = int(round(off_t / s_per_tick))
        if off_tick <= on_tick:
            off_tick = on_tick + 1
        msgs.append((on_tick, 1, ev.pitch, int(ev.velocity)))  # 1 means on
        msgs.append((off_tick, 0, ev.pitch, 0))                 # 0 means off

    # order: note_off before note_on if same tick
    msgs.sort(key=lambda x: (x[0], x[1], x[2]))

    last_tick = 0
    for tick, is_on, pitch, vel in msgs:
        delta = tick - last_tick
        last_tick = tick
        if is_on:
            tr.append(mido.Message("note_on", note=int(pitch), velocity=int(vel), time=int(delta), channel=0))
        else:
            tr.append(mido.Message("note_off", note=int(pitch), velocity=0, time=int(delta), channel=0))

    mid.save(str(out_path))


# ----------------------------
# CLI + driver
# ----------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_root", type=str, default="input")
    ap.add_argument("--output_root", type=str, default="output")

    ap.add_argument("--hop_s", type=float, default=0.01)
    ap.add_argument("--conf_thr", type=float, default=0.75)
    ap.add_argument("--conf_thr_gap", type=float, default=0.35, help="Stricter conf threshold for gap detection (default: 0.35)")
    ap.add_argument("--ctx_sec", type=float, default=0.20, help="Require voiced context seconds on both sides of a gap (default: 0.20)")
    ap.add_argument("--min_seg_sec", type=float, default=5.0, help="Hard minimum segment length; shorter segments are merged (default: 2.0)")
    ap.add_argument("--no_rms_gate", action="store_true", help="Disable RMS gate (RMS gate is ON by default)")
    ap.add_argument("--rms_gate", action="store_true", help="(Deprecated) Enable RMS gate; kept for compatibility. RMS gate is ON by default.")
    ap.add_argument("--rms_win_sec", type=float, default=0.03, help="RMS window seconds (default: 0.03)")
    ap.add_argument("--rms_ratio", type=float, default=0.40, help="Gap requires rms < voiced_median * rms_ratio (default: 0.40)")
    ap.add_argument("--rms_abs", type=float, default=1e-4, help="Absolute RMS floor for gap detection (default: 1e-4)")
    ap.add_argument("--smooth_frames", type=int, default=5, help="Median smoothing frames for conf/rms (default: 5)")


    ap.add_argument("--gap_strong", type=float, default=0.25)
    ap.add_argument("--gap_weak", type=float, default=0.15)

    ap.add_argument("--min_cut_spacing", type=float, default=3.0, help="Minimum spacing between cut points in seconds (default: 1.2)")

    ap.add_argument("--target_min", type=float, default=6.0)  # currently informational
    ap.add_argument("--target_max", type=float, default=10.0)

    ap.add_argument("--pad_sec", type=float, default=0.50)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--min_rms", type=float, default=1e-3, help="Minimum RMS energy for a segment to be kept; quieter segments are dropped")
    ap.add_argument("--min_rms_factor", type=float, default=0.2, help="Per-file voiced-median multiplier to compute adaptive min_rms (min_rms_file = max(min_rms, voiced_med * min_rms_factor))")

    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    ns = parse_args()

    in_root = Path(ns.input_root)
    out_root = Path(ns.output_root)

    in_wav = in_root / "wav"
    in_midi = in_root / "midi"
    in_f0 = in_root / "f0"

    out_audio = out_root / "wav"
    out_midi = out_root / "midi"
    out_meta = out_root / "segments"
    out_audio.mkdir(parents=True, exist_ok=True)
    out_midi.mkdir(parents=True, exist_ok=True)
    out_meta.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(list(in_wav.glob("*.wav")) + list(in_wav.glob("*.mp3")) + list(in_wav.glob("*.WAV")) + list(in_wav.glob("*.MP3")))
    if ns.limit and ns.limit > 0:
        audio_files = audio_files[:ns.limit]

    if not audio_files:
        print(f"[WARN] No audio files found under {in_wav}")
        return

    print(f"[INFO] Found {len(audio_files)} audio files under {in_wav}")

    for apath in audio_files:
        stem = apath.stem
        midi_path = in_midi / f"{stem}.mid"
        f0_path = in_f0 / f"{stem}_f0.npy"
        conf_path = in_f0 / f"{stem}_conf.npy"

        if not midi_path.exists():
            print(f"[SKIP] {stem}: missing MIDI {midi_path}")
            continue
        if not f0_path.exists() or not conf_path.exists():
            print(f"[SKIP] {stem}: missing f0/conf {f0_path} / {conf_path}")
            continue

        f0 = np.load(str(f0_path)).astype(np.float64)
        conf = np.load(str(conf_path)).astype(np.float64)
        n = min(len(f0), len(conf))
        if n < 5:
            print(f"[SKIP] {stem}: f0/conf too short")
            continue
        f0 = f0[:n]
        conf = conf[:n]
        T_f0 = (n - 1) * float(ns.hop_s)

        
        # Load audio early to compute RMS gate (helps when separation has residual background music)
        try:
            y, sr = load_audio_any(apath)
        except Exception as e:
            print(f"[SKIP] {stem}: audio load failed: {e}")
            continue
        T_wav = len(y) / sr

        # Smooth conf to reduce short dips; compute RMS frames aligned to f0/conf
        conf_s = median_filter_1d(conf, int(ns.smooth_frames))
        # Compute RMS frames (same number of frames as f0/conf)
        rms = frame_rms(y, sr, n_frames=n, hop_s=float(ns.hop_s), win_s=float(ns.rms_win_sec))
        rms = median_filter_1d(rms, int(ns.smooth_frames))

        # RMS threshold: relative to typical voiced RMS (use frames where conf is reasonably high)
        voiced_mask = np.isfinite(conf_s) & (conf_s >= float(ns.conf_thr))
        if voiced_mask.sum() < 10:
            voiced_med = float(np.median(rms[np.isfinite(rms)])) if np.isfinite(rms).any() else 0.0
        else:
            voiced_med = float(np.median(rms[voiced_mask]))

        rms_thr = None
        use_rms_gate = (not bool(getattr(ns, 'no_rms_gate', False))) or bool(getattr(ns, 'rms_gate', False))
        if use_rms_gate:
            rms_thr = max(float(ns.rms_abs), voiced_med * float(ns.rms_ratio))

        # Per-file adaptive minimum RMS for dropping silent segments
        min_rms_file = max(float(getattr(ns, "min_rms", 0.0)), float(voiced_med) * float(getattr(ns, "min_rms_factor", 0.02)))

        # Use smoothed conf for gap detection (but do not modify saved f0/conf files)
        conf_use_for_gaps = conf_s
        strong_gaps = find_unvoiced_gaps(f0, conf_use_for_gaps, rms, ns.hop_s, ns.conf_thr_gap, ns.gap_strong, ctx_sec=ns.ctx_sec, rms_thr=rms_thr)
        weak_gaps = find_unvoiced_gaps(f0, conf_use_for_gaps, rms, ns.hop_s, ns.conf_thr_gap, ns.gap_weak, ctx_sec=ns.ctx_sec, rms_thr=rms_thr)

        segs = build_segments_from_strong_gaps(T_f0, strong_gaps, min_cut_spacing=float(ns.min_cut_spacing))
        segs = refine_long_segments_with_weak_gaps(segs, weak_gaps, float(ns.target_max))
        segs = merge_short_segments(segs, min_len=float(ns.min_seg_sec))

        # audio already loaded above
        # clamp to waveform length if needed
        T = min(T_f0, T_wav)
        segs = [(a, min(b, T)) for (a, b) in segs if a < T - 1e-3 and b > a + 1e-3]
        if not segs:
            print(f"[SKIP] {stem}: no segments after clamp")
            continue

        # parse midi notes
        try:
            note_events, tpq, tempo = midi_to_note_events_seconds(midi_path)
        except Exception as e:
            print(f"[SKIP] {stem}: MIDI parse failed: {e}")
            continue

        meta = {
            "stem": stem,
            "audio_in": str(apath),
            "midi_in": str(midi_path),
            "f0_in": str(f0_path),
            "conf_in": str(conf_path),
            "params": {
                "hop_s": float(ns.hop_s),
                "conf_thr": float(ns.conf_thr),
                "conf_thr_gap": float(ns.conf_thr_gap),
                "ctx_sec": float(ns.ctx_sec),
                "min_seg_sec": float(ns.min_seg_sec),
                "gap_strong": float(ns.gap_strong),
                "gap_weak": float(ns.gap_weak),
                "min_cut_spacing": float(ns.min_cut_spacing),
                "no_rms_gate": bool(getattr(ns, "no_rms_gate", False)),
                "target_min": float(ns.target_min),
                "target_max": float(ns.target_max),
                "pad_sec": float(ns.pad_sec),
                "rms_gate": bool(use_rms_gate),
                "rms_win_sec": float(ns.rms_win_sec),
                "rms_ratio": float(ns.rms_ratio),
                "rms_abs": float(ns.rms_abs),
                "smooth_frames": int(ns.smooth_frames),
            },
            "segments": [],
            "strong_gaps": [{"start": g.start_sec, "end": g.end_sec, "dur": g.dur_sec} for g in strong_gaps],
            "weak_gaps": [{"start": g.start_sec, "end": g.end_sec, "dur": g.dur_sec} for g in weak_gaps],
        }

        written = 0
        for i, (t0, t1) in enumerate(segs):
            seg_id = f"{stem}__seg{i:03d}"
            out_wav = out_audio / f"{seg_id}.wav"
            out_mid = out_midi / f"{seg_id}.mid"

            if ns.skip_existing and out_wav.exists() and out_mid.exists():
                meta["segments"].append({
                    "id": seg_id, "t0": float(t0), "t1": float(t1), "dur": float(t1 - t0),
                    "audio_out": str(out_wav), "midi_out": str(out_mid),
                    "skipped_existing": True,
                })
                continue

            # audio slice
            s0 = int(max(0, math.floor(t0 * sr)))
            s1 = int(min(len(y), math.ceil(t1 * sr)))

            # Drop segments that are effectively silent (no useful audio content)
            seg_y = y[s0:s1]
            seg_rms = float(np.sqrt(np.mean(np.square(seg_y)))) if seg_y.size > 0 else 0.0
            if seg_rms < float(min_rms_file):
                print(f"[SKIP] {stem} {seg_id}: silent segment (rms={seg_rms:.6f} < min_rms_file={min_rms_file:.6f}) -> not written")
                continue


            # --- Save f0/conf segment ---
            hop = float(ns.hop_s)

            frame0 = int(math.floor(t0 / hop))
            frame1 = int(math.ceil(t1 / hop))

            frame0 = max(0, min(frame0, n))
            frame1 = max(0, min(frame1, n))

            # 如果太短导致空片段：要么跳过，要么强制补 1 帧
            if frame1 <= frame0:
                frame1 = min(n, frame0 + 1)

            seg_f0 = f0[frame0:frame1]
            seg_conf = conf[frame0:frame1]
            out_f0_dir = out_root / "f0"
            out_f0_dir.mkdir(parents=True, exist_ok=True)
            out_f0 = out_f0_dir / f"{seg_id}_f0.npy"
            out_conf = out_f0_dir / f"{seg_id}_conf.npy"
            np.save(str(out_f0), seg_f0)
            np.save(str(out_conf), seg_conf)

            write_wav(out_wav, seg_y, sr)

            # midi slice with pad
            win_start = max(0.0, t0 - float(ns.pad_sec))
            win_end = min(T, t1 + float(ns.pad_sec))
            seg_notes = slice_note_events(note_events, win_start, win_end)
            note_events_to_midi(seg_notes, out_mid, tpq, tempo)

            meta["segments"].append({
                "id": seg_id,
                "t0": float(t0),
                "t1": float(t1),
                "dur": float(t1 - t0),
                "pad_sec": float(ns.pad_sec),
                "rms_gate": bool(use_rms_gate),
                "rms_win_sec": float(ns.rms_win_sec),
                "rms_ratio": float(ns.rms_ratio),
                "rms_abs": float(ns.rms_abs),
                "smooth_frames": int(ns.smooth_frames),
                "midi_win_start": float(win_start),
                "midi_win_end": float(win_end),
                "audio_out": str(out_wav),
                "midi_out": str(out_mid),
                "note_count": int(len(seg_notes)),
                "skipped_existing": False,
            })
            written += 1

        meta_path = out_meta / f"{stem}_segments.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"[OK] {stem}: segments={len(segs)} written={written} meta={meta_path}")

    print("[DONE]")


if __name__ == "__main__":
    main()
