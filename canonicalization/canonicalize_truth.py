#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
canonicalize_truth.py (hard-default split + choose_pitch_from_center + always report)

Your requirements implemented:
1) Split is ON by default (no enable flag).
2) Split pitch uses choose_pitch_from_center (octave correction +/-12 + max deviation guard).
3) Do NOT merge adjacent same-pitch notes (NO merge_gap).
4) Always print report to console by default (no flag).
5) Keep only minimal hygiene: hop snapping + overlap fix.
6) Minimal CLI: input/output paths + f0/conf paths (single) or dirs (batch) + optional report file output.

Naming (batch):
truth: xxx.json
f0:    xxx_f0.npy
conf:  xxx_conf.npy
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import mido
from pathlib import Path
import shutil
import wave

# reuse midi->ticks helpers from midi_to_json.py
from midi_to_json import build_tempo_segments, extract_notes_merged, tick_to_sec
import midi_to_json
import tempfile


# =============================
# Hard defaults (NOT CLI)
# =============================
HOP_SEC = 0.01  # 10ms grid

# Overlap hygiene (safe)
MAX_OVERLAP_MS = 10.0

# Split pitch override policy (safe)
ALLOW_PITCH_OVERRIDE = True          # default: use choose_pitch_from_center output
MAX_DEV_SEMITONES = 5                # if corrected pitch deviates from truth note more than this -> keep truth pitch
OCTAVE_CORRECT = True                # consider cand +/- 12 semitones

# Split evidence thresholds (conservative)
CONF_THRESHOLD = 0.60
STABLE_WINDOW_MS = 140.0
PITCH_CHANGE_THRESHOLD_CENTS = 110.0
PLATEAU_VAR_CENTS = 25.0
MIN_VOICED_RATIO = 0.60
MEDIAN_FILTER_FRAMES = 5

# Conservative guard to avoid creating tiny segments
PRACTICAL_MIN_SEG_MS = 80.0


# =============================
# Data model
# =============================
@dataclass
class Note:
    pitch: int
    onset: float
    offset: float

    @property
    def dur(self) -> float:
        return self.offset - self.onset


# =============================
# JSON IO
# =============================
def load_notes_json(path: str) -> List[Note]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: List[Note] = []
    if not isinstance(data, list):
        return out
    for obj in data:
        if not isinstance(obj, dict):
            continue
        if "pitch" not in obj or "onset_sec" not in obj or "offset_sec" not in obj:
            continue
        try:
            p = int(obj["pitch"])
            on = float(obj["onset_sec"])
            off = float(obj["offset_sec"])
        except Exception:
            continue
        out.append(Note(pitch=p, onset=on, offset=off))
    return out


def save_notes_json(notes: List[Note], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = [
        {"pitch": int(n.pitch), "onset_sec": float(n.onset), "offset_sec": float(n.offset)}
        for n in notes
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_notes_to_midi(
    notes: List[Note],
    out_mid_path: str,
    tempo_us_per_beat: int = 500000,
    ticks_per_beat: int = 480,
    max_duration: Optional[float] = None,
) -> None:
    """Write a simple MIDI file from notes (seconds).

    If `max_duration` is provided, notes that start at or after this time are dropped,
    and notes that extend beyond it are clipped to `max_duration`.
    """
    events = []
    for n in notes:
        on = float(n.onset)
        off = float(n.offset)
        if max_duration is not None:
            if on >= max_duration:
                continue
            if off > max_duration:
                off = max_duration

        events.append((on, 1, mido.Message("note_on", note=int(n.pitch), velocity=64, time=0)))
        events.append((off, 0, mido.Message("note_off", note=int(n.pitch), velocity=0, time=0)))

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
    outp = Path(out_mid_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    mf.save(str(outp))


# =============================
# Report helpers
# =============================
def note_to_dict(n: Note) -> Dict[str, Any]:
    return {"pitch": int(n.pitch), "onset_sec": float(n.onset), "offset_sec": float(n.offset)}


def write_report(report: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def print_report_human(report: Dict[str, Any]) -> None:
    src = report.get("source_json", "")
    print(f"\n=== Report: {src} ===")
    if report.get("source_f0") is None or report.get("source_conf") is None:
        print("NOTE: f0/conf missing -> no split performed for this file.")

    changes = report.get("changes", [])
    if not changes:
        print("(no changes)")
        return

    for ch in changes:
        t = ch.get("type")
        if t == "split":
            b = ch["before"]
            a0, a1 = ch["after"]
            ev = ch.get("evidence", {})
            print(f"[split] note#{ch.get('note_index')} pitch={b['pitch']} [{b['onset_sec']:.3f}, {b['offset_sec']:.3f}]")
            print(f"    -> left  pitch={a0['pitch']} [{a0['onset_sec']:.3f}, {a0['offset_sec']:.3f}]")
            print(f"    -> right pitch={a1['pitch']} [{a1['onset_sec']:.3f}, {a1['offset_sec']:.3f}]")
            print(
                f"    evidence: Δ={ev.get('delta_cents', float('nan')):.1f} cents, "
                f"centers=({ev.get('left_center_cents', float('nan')):.1f},{ev.get('right_center_cents', float('nan')):.1f}) "
                f"override_used=({ev.get('left_override_used')},{ev.get('right_override_used')})"
            )
        elif t == "overlap_fix":
            print(
                f"[hygiene] overlap_fix note#{ch.get('note_index')} "
                f"onset {ch['before_onset']:.3f} -> {ch['after_onset']:.3f} "
                f"(overlap={ch['overlap_sec']:.3f}s)"
            )
        else:
            print(f"[{t}] {ch}")


# =============================
# Math helpers
# =============================
def round_to_hop(t: float) -> float:
    frame = int(round(t / HOP_SEC))
    return frame * HOP_SEC


def clamp_int(x: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, x))


def hz_to_midi(hz: np.ndarray) -> np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    out = np.full_like(hz, np.nan, dtype=np.float64)
    mask = hz > 0
    out[mask] = 69.0 + 12.0 * np.log2(hz[mask] / 440.0)
    return out


def midi_to_cents(midi: np.ndarray) -> np.ndarray:
    return np.asarray(midi, dtype=np.float64) * 100.0


def median_filter_1d(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x.astype(np.float64)
    k = int(k)
    if k % 2 == 0:
        k += 1
    pad = k // 2
    xp = np.pad(x.astype(np.float64), (pad, pad), mode="edge")
    out = np.empty_like(x, dtype=np.float64)
    for i in range(len(x)):
        out[i] = np.median(xp[i : i + k])
    return out


# =============================
# choose_pitch_from_center (your requirement)
# =============================
def correct_octave_to_ref(cand_pitch: int, ref_pitch: int) -> int:
    if not OCTAVE_CORRECT:
        return cand_pitch
    choices = [cand_pitch - 12, cand_pitch, cand_pitch + 12]
    return min(choices, key=lambda x: abs(x - ref_pitch))


def choose_pitch_from_center(center_cents: float, ref_pitch: int) -> Tuple[int, bool]:
    """
    Returns (chosen_pitch, override_used)
    Default behavior: allow override, but only if (after octave correction) within MAX_DEV_SEMITONES.
    Otherwise keep ref_pitch.
    """
    cand = int(round(center_cents / 100.0))
    cand_corr = correct_octave_to_ref(cand, ref_pitch)

    if not ALLOW_PITCH_OVERRIDE:
        return ref_pitch, False

    if abs(cand_corr - ref_pitch) <= MAX_DEV_SEMITONES:
        if cand_corr != ref_pitch:
            return cand_corr, True
        return ref_pitch, False

    return ref_pitch, False


# =============================
# Hygiene: hop snap + overlap fix (NO merge)
# =============================
def sort_and_sanitize(notes: List[Note], changes: Optional[List[Dict[str, Any]]] = None) -> List[Note]:
    out: List[Note] = []

    for n in notes:
        on = round_to_hop(n.onset)
        off = round_to_hop(n.offset)
        if not (math.isfinite(on) and math.isfinite(off)):
            continue
        if off <= on:
            continue
        out.append(Note(pitch=int(n.pitch), onset=float(on), offset=float(off)))

    out.sort(key=lambda x: (x.onset, x.offset, x.pitch))

    max_ov = MAX_OVERLAP_MS / 1000.0
    for i in range(1, len(out)):
        prev = out[i - 1]
        cur = out[i]
        if cur.onset < prev.offset:
            overlap = prev.offset - cur.onset
            before_on = cur.onset
            cur.onset = prev.offset
            if cur.offset <= cur.onset:
                cur.offset = cur.onset + HOP_SEC

            if changes is not None and overlap <= max_ov:
                changes.append(
                    {
                        "type": "overlap_fix",
                        "note_index": i,
                        "before_onset": float(before_on),
                        "after_onset": float(cur.onset),
                        "prev_offset": float(prev.offset),
                        "overlap_sec": float(overlap),
                    }
                )

    return [n for n in out if n.offset > n.onset]


# =============================
# Split detection within one note window
# =============================
def propose_one_split_within_window(
    f0_hz: np.ndarray,
    conf: np.ndarray,
    t0: float,
    t1: float,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Returns (split_time_sec, left_center_cents, right_center_cents, delta_cents) or None
    """
    if t1 <= t0:
        return None

    i0 = int(round(t0 / HOP_SEC))
    i1 = int(round(t1 / HOP_SEC))
    i0 = clamp_int(i0, 0, len(f0_hz) - 1)
    i1 = clamp_int(i1, 0, len(f0_hz))

    if i1 - i0 < 10:
        return None

    f0_seg = f0_hz[i0:i1].astype(np.float64)
    c_seg = conf[i0:i1].astype(np.float64)

    voiced = (c_seg >= CONF_THRESHOLD) & (f0_seg > 0)
    if voiced.mean() < MIN_VOICED_RATIO:
        return None

    midi = hz_to_midi(f0_seg)
    midi[~voiced] = np.nan

    idx = np.arange(len(midi))
    good = np.isfinite(midi)
    if good.sum() < max(10, int(MIN_VOICED_RATIO * len(midi))):
        return None

    midi_filled = midi.copy()
    midi_filled[~good] = np.interp(idx[~good], idx[good], midi[good])

    midi_smooth = median_filter_1d(midi_filled, MEDIAN_FILTER_FRAMES)
    cents = midi_to_cents(midi_smooth)

    win = max(5, int(round((STABLE_WINDOW_MS / 1000.0) / HOP_SEC)))
    if win * 2 >= len(cents):
        return None

    half = win // 2
    var = np.full_like(cents, np.inf, dtype=np.float64)
    for i in range(len(cents)):
        a = max(0, i - half)
        b = min(len(cents), i + half + 1)
        seg = cents[a:b]
        var[i] = np.var(seg)

    stable = var <= (PLATEAU_VAR_CENTS ** 2)
    if stable.sum() < 2 * win:
        return None

    min_plateau = win
    thr = PITCH_CHANGE_THRESHOLD_CENTS

    best = None  # (score, s_idx, left_center, right_center, delta)
    for s in range(min_plateau, len(cents) - min_plateau):
        left_stable = stable[:s]
        right_stable = stable[s:]
        if left_stable.sum() < min_plateau or right_stable.sum() < min_plateau:
            continue

        left_center = float(np.median(cents[:s][left_stable]))
        right_center = float(np.median(cents[s:][right_stable]))
        delta = abs(right_center - left_center)
        if delta < thr:
            continue

        # Require early stability on right side
        r0 = s
        r1 = min(len(cents), s + win)
        if stable[r0:r1].mean() < 0.70:
            continue

        score = (-delta, float(np.mean(var[:s]) + np.mean(var[s:])), abs(s - len(cents) // 2))
        if best is None or score < best[0]:
            best = (score, s, left_center, right_center, delta)

    if best is None:
        return None

    _, s_idx, left_c, right_c, delta = best

    # --- refine split point: midpoint crossing (fix "left too long" bias) ---
    mid = 0.5 * (left_c + right_c)

    # decide direction (rising or falling)
    rising = right_c > left_c

    win_ref = max(5, int(round((STABLE_WINDOW_MS / 1000.0) / HOP_SEC)))
    a = max(1, s_idx - win_ref)                 # start from 1 to allow i-1
    b = min(len(cents) - 1, s_idx + win_ref)    # end at len-1 to allow i

    refined = None
    if rising:
        # find first crossing from below to above midpoint
        for i in range(a, b + 1):
            if cents[i - 1] <= mid and cents[i] > mid:
                refined = i
                break
    else:
        # falling: find first crossing from above to below midpoint
        for i in range(a, b + 1):
            if cents[i - 1] >= mid and cents[i] < mid:
                refined = i
                break

    if refined is None:
        refined = s_idx

    split_t = (i0 + refined) * HOP_SEC
    return (float(split_t), float(left_c), float(right_c), float(delta))



def split_notes_using_f0(
    notes: List[Note],
    f0_hz: np.ndarray,
    conf: np.ndarray,
    changes: Optional[List[Dict[str, Any]]] = None,
) -> List[Note]:
    if not notes:
        return []

    out: List[Note] = []
    practical_min = max(PRACTICAL_MIN_SEG_MS / 1000.0, HOP_SEC * 2)

    for idx_note, n in enumerate(notes):
        # Only consider sufficiently long notes
        if n.dur < (STABLE_WINDOW_MS / 1000.0) * 2:
            out.append(n)
            continue

        proposal = propose_one_split_within_window(f0_hz, conf, n.onset, n.offset)
        if proposal is None:
            out.append(n)
            continue

        split_t, left_center_cents, right_center_cents, delta_cents = proposal

        # Clamp split inside note
        split_t = max(n.onset + HOP_SEC, min(split_t, n.offset - HOP_SEC))

        left_pitch, left_over = choose_pitch_from_center(left_center_cents, n.pitch)
        right_pitch, right_over = choose_pitch_from_center(right_center_cents, n.pitch)

        left = Note(pitch=left_pitch, onset=n.onset, offset=split_t)
        right = Note(pitch=right_pitch, onset=split_t, offset=n.offset)

        # Guard against tiny segments
        if left.dur < practical_min or right.dur < practical_min:
            out.append(n)
            continue

        out.extend([left, right])

        if changes is not None:
            changes.append(
                {
                    "type": "split",
                    "note_index": idx_note,
                    "before": note_to_dict(n),
                    "after": [note_to_dict(left), note_to_dict(right)],
                    "evidence": {
                        "delta_cents": float(delta_cents),
                        "left_center_cents": float(left_center_cents),
                        "right_center_cents": float(right_center_cents),
                        "left_override_used": bool(left_over),
                        "right_override_used": bool(right_over),
                        "policy": {
                            "allow_pitch_override": bool(ALLOW_PITCH_OVERRIDE),
                            "octave_correct": bool(OCTAVE_CORRECT),
                            "max_dev_semitones": int(MAX_DEV_SEMITONES),
                            "practical_min_seg_ms": float(PRACTICAL_MIN_SEG_MS),
                        },
                        "thresholds": {
                            "conf_threshold": float(CONF_THRESHOLD),
                            "stable_window_ms": float(STABLE_WINDOW_MS),
                            "pitch_change_threshold_cents": float(PITCH_CHANGE_THRESHOLD_CENTS),
                            "plateau_var_cents": float(PLATEAU_VAR_CENTS),
                            "min_voiced_ratio": float(MIN_VOICED_RATIO),
                            "median_filter_frames": int(MEDIAN_FILTER_FRAMES),
                        },
                    },
                }
            )

    return out


# =============================
# Main canonicalize
# =============================
def canonicalize_truth(
    notes: List[Note],
    f0_hz: Optional[np.ndarray],
    conf: Optional[np.ndarray],
    changes: Optional[List[Dict[str, Any]]] = None,
) -> List[Note]:
    # hygiene
    notes = sort_and_sanitize(notes, changes=changes)

    # split (default)
    if f0_hz is not None and conf is not None:
        notes = split_notes_using_f0(notes, f0_hz, conf, changes=changes)
        # hygiene again
        notes = sort_and_sanitize(notes, changes=changes)

    return notes


# =============================
# F0/conf IO
# =============================
def load_f0_conf(f0_path: str, conf_path: str) -> Tuple[np.ndarray, np.ndarray]:
    f0 = np.load(f0_path).astype(np.float64)
    conf = np.load(conf_path).astype(np.float64)
    if f0.ndim != 1 or conf.ndim != 1:
        raise ValueError("f0/conf must be 1D arrays")
    if len(f0) != len(conf):
        raise ValueError(f"f0/conf length mismatch: {len(f0)} vs {len(conf)}")
    return f0, conf


def stem_no_ext(filename: str) -> str:
    base = os.path.basename(filename)
    if base.lower().endswith(".json"):
        base = base[:-5]
    return base


# =============================
# CLI
# =============================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()

    # single file or directory (auto-detect .mid vs .json)
    g_in = ap.add_mutually_exclusive_group(required=True)
    g_in.add_argument("--in_file", type=str, help="Input file (.json or .mid)")
    g_in.add_argument("--in_dir", type=str, help="Input directory containing .json or .mid files")

    g_out = ap.add_mutually_exclusive_group(required=True)
    g_out.add_argument("--out_json", type=str, help="Output canonicalized JSON file (single-file)")
    g_out.add_argument("--out_dir", type=str, help="Output directory for canonicalized JSON files (batch)")

    # Single-file f0/conf
    ap.add_argument("--f0_npy", type=str, default=None, help="xxx_f0.npy (single-file)")
    ap.add_argument("--conf_npy", type=str, default=None, help="xxx_conf.npy (single-file)")

    # Batch f0/conf dirs
    ap.add_argument("--f0_dir", type=str, default=None, help="Directory containing xxx_f0.npy (batch)")
    ap.add_argument("--conf_dir", type=str, default=None, help="Directory containing xxx_conf.npy (batch)")

    # Optional report output to file (printing is always ON)
    ap.add_argument("--report_json", type=str, default=None, help="Write report JSON (single-file)")
    ap.add_argument("--report_dir", type=str, default=None, help="Write per-file reports (batch)")

    # MIDI->JSON conversion parity options (used when input is MIDI)
    ap.add_argument("--min_dur_ms", type=float, default=30.0, help="min note duration ms for midi->json conversion")
    ap.add_argument("--velocity_min", type=int, default=1, help="min velocity for midi->json conversion")
    ap.add_argument("--q_ms", type=int, default=10, help="quantize ms for midi->json conversion (10 recommended)")

    return ap.parse_args()


def make_report_header(source_json: str, source_f0: Optional[str], source_conf: Optional[str]) -> Dict[str, Any]:
    return {
        "source_json": source_json,
        "source_f0": source_f0,
        "source_conf": source_conf,
        "hard_defaults": {
            "hop_sec": HOP_SEC,
            "max_overlap_ms": MAX_OVERLAP_MS,
            "split_pitch_policy": {
                "allow_pitch_override": ALLOW_PITCH_OVERRIDE,
                "octave_correct": OCTAVE_CORRECT,
                "max_dev_semitones": MAX_DEV_SEMITONES,
                "practical_min_seg_ms": PRACTICAL_MIN_SEG_MS,
            },
            "split_thresholds": {
                "conf_threshold": CONF_THRESHOLD,
                "stable_window_ms": STABLE_WINDOW_MS,
                "pitch_change_threshold_cents": PITCH_CHANGE_THRESHOLD_CENTS,
                "plateau_var_cents": PLATEAU_VAR_CENTS,
                "min_voiced_ratio": MIN_VOICED_RATIO,
                "median_filter_frames": MEDIAN_FILTER_FRAMES,
            },
        },
        "changes": [],
    }


def main() -> None:
    ns = parse_args()

    # Single-file
    if ns.in_file:
        p = ns.in_file
        low = p.lower()
        if low.endswith('.json'):
            notes = load_notes_json(p)
            src = p
        elif low.endswith('.mid') or low.endswith('.midi'):
            # convert MIDI -> JSON using midi_to_json.midi_to_json_one to preserve parity
            with tempfile.TemporaryDirectory() as td:
                tmp_json = os.path.join(td, 'tmp.json')
                midi_to_json.midi_to_json_one(
                    midi_path=Path(p),
                    out_json_path=Path(tmp_json),
                    min_dur_ms=float(ns.min_dur_ms),
                    velocity_min=int(ns.velocity_min),
                    q_ms=int(ns.q_ms),
                )
                notes = load_notes_json(tmp_json)
            src = p
        else:
            raise SystemExit('ERROR: unsupported input file type; expected .json or .mid')

        # Split is default -> require f0/conf in single mode (otherwise you aren't really running split)
        if not ns.f0_npy or not ns.conf_npy:
            raise SystemExit("ERROR: single-file mode requires --f0_npy and --conf_npy (split is default).")

        f0, conf = load_f0_conf(ns.f0_npy, ns.conf_npy)

        report = make_report_header(src, ns.f0_npy, ns.conf_npy)
        changes = report["changes"]

        out_notes = canonicalize_truth(notes, f0_hz=f0, conf=conf, changes=changes)
        save_notes_json(out_notes, ns.out_json)

        # Always print
        print_report_human(report)

        # Optional save report
        if ns.report_json:
            write_report(report, ns.report_json)

        return

    # Batch: directory input (auto-detect .mid vs .json files)
    if ns.in_dir:
        base_in = Path(ns.in_dir)

        # prefer structured layout under in_dir: midi/, f0/, wav/
        midi_in_dir = base_in / "midi"
        if not midi_in_dir.exists():
            midi_in_dir = base_in

        if ns.f0_dir:
            f0_in_dir = Path(ns.f0_dir)
        else:
            f0_in_dir = base_in / "f0"
            if not f0_in_dir.exists():
                f0_in_dir = None

        if ns.conf_dir:
            conf_in_dir = Path(ns.conf_dir)
        else:
            conf_in_dir = base_in / "f0"
            if not conf_in_dir.exists():
                conf_in_dir = None

        wav_in_dir = base_in / "wav"
        if not wav_in_dir.exists():
            wav_in_dir = None

        out_base = Path(ns.out_dir)
        out_mid_dir = out_base / "midi"
        out_wav_dir = out_base / "wav"
        out_f0_dir = out_base / "f0"
        out_log_dir = out_base / "log"
        out_json_dir = out_base / "json"
        out_mid_dir.mkdir(parents=True, exist_ok=True)
        out_wav_dir.mkdir(parents=True, exist_ok=True)
        out_f0_dir.mkdir(parents=True, exist_ok=True)
        out_log_dir.mkdir(parents=True, exist_ok=True)
        out_json_dir.mkdir(parents=True, exist_ok=True)

        candidates = sorted([p for p in midi_in_dir.iterdir() if p.suffix.lower() in (".mid", ".midi", ".json")])

        with tempfile.TemporaryDirectory() as td:
            for p in candidates:
                name = p.name
                stem = p.stem
                print("Processing", name)

                # Load notes (either directly from json or via midi->json conversion)
                if p.suffix.lower() == ".json":
                    notes = load_notes_json(str(p))
                else:
                    out_conv = out_json_dir / (stem + '.json')
                    try:
                        midi_to_json.midi_to_json_one(
                            midi_path=Path(p),
                            out_json_path=out_conv,
                            min_dur_ms=float(ns.min_dur_ms),
                            velocity_min=int(ns.velocity_min),
                            q_ms=int(ns.q_ms),
                        )
                    except Exception as e:
                        print(f"[FAIL] {name}: midi->json conversion failed: {e}")
                        continue
                    notes = load_notes_json(str(out_conv))

                # find f0/conf
                f0_path = None
                conf_path = None
                if f0_in_dir is not None:
                    cand = f0_in_dir / (stem + "_f0.npy")
                    if cand.exists():
                        f0_path = str(cand)
                if conf_in_dir is not None:
                    cand = conf_in_dir / (stem + "_conf.npy")
                    if cand.exists():
                        conf_path = str(cand)

                f0 = conf = None
                if f0_path and conf_path:
                    f0, conf = load_f0_conf(f0_path, conf_path)

                report = make_report_header(str(p), f0_path, conf_path)
                changes = report["changes"]

                out_notes = canonicalize_truth(notes, f0_hz=f0, conf=conf, changes=changes)

                out_json = out_json_dir / (stem + ".json")
                save_notes_json(out_notes, str(out_json))

                out_mid = out_mid_dir / (stem + ".mid")

                # Try to find matching WAV to determine audio duration for trimming MIDI
                audio_dur: Optional[float] = None
                if wav_in_dir is not None:
                    wav_cand = wav_in_dir / (stem + ".wav")
                    if wav_cand.exists():
                        try:
                            with wave.open(str(wav_cand), "rb") as wf:
                                frames = wf.getnframes()
                                rate = wf.getframerate()
                                if rate > 0:
                                    audio_dur = float(frames) / float(rate)
                        except Exception:
                            audio_dur = None

                save_notes_to_midi(out_notes, str(out_mid), max_duration=audio_dur)

                # copy wav if present
                if wav_in_dir is not None:
                    for ext in (".wav", ".mp3", ".flac"):
                        cand = wav_in_dir / (stem + ext)
                        if cand.exists():
                            shutil.copy2(str(cand), str(out_wav_dir / cand.name))
                            break

                # copy f0/conf
                if f0_path:
                    shutil.copy2(f0_path, str(out_f0_dir / os.path.basename(f0_path)))
                if conf_path:
                    shutil.copy2(conf_path, str(out_f0_dir / os.path.basename(conf_path)))

                # Always print
                print_report_human(report)

                # Optional save per-file report
                rep_path = out_log_dir / (stem + "_report.json")
                write_report(report, str(rep_path))
            # end for
        # end with


if __name__ == "__main__":
    main()
