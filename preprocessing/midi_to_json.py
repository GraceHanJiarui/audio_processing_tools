#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mido


@dataclass
class NoteEvent:
    pitch: int
    onset_tick: int
    offset_tick: int
    velocity: int


def collect_tempo_events(mid: mido.MidiFile) -> List[Tuple[int, int]]:
    events: List[Tuple[int, int]] = []
    for tr in mid.tracks:
        abs_tick = 0
        for msg in tr:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                events.append((abs_tick, msg.tempo))
    events.sort(key=lambda x: x[0])

    if not events or events[0][0] != 0:
        events.insert(0, (0, 500000))  # default 120 BPM
    return events


def build_tempo_segments(mid: mido.MidiFile) -> List[Tuple[int, float, int]]:
    tpq = mid.ticks_per_beat
    tempo_events = collect_tempo_events(mid)

    segments: List[Tuple[int, float, int]] = []
    cur_tick, cur_tempo = tempo_events[0]
    cur_sec = 0.0
    segments.append((cur_tick, cur_sec, cur_tempo))

    for tick, tempo in tempo_events[1:]:
        if tick < cur_tick:
            continue
        dt_ticks = tick - cur_tick
        us_per_tick = cur_tempo / tpq
        cur_sec += (dt_ticks * us_per_tick) / 1_000_000.0
        cur_tick = tick
        cur_tempo = tempo
        segments.append((cur_tick, cur_sec, cur_tempo))

    return segments


def tick_to_sec(tick: int, segments: List[Tuple[int, float, int]], tpq: int) -> float:
    lo, hi = 0, len(segments) - 1
    idx = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if segments[mid][0] <= tick:
            idx = mid
            lo = mid + 1
        else:
            hi = mid - 1

    start_tick, start_sec, tempo = segments[idx]
    dt_ticks = tick - start_tick
    us_per_tick = tempo / tpq
    return start_sec + (dt_ticks * us_per_tick) / 1_000_000.0


def extract_notes_merged(mid: mido.MidiFile) -> List[NoteEvent]:
    merged = mido.merge_tracks(mid.tracks)
    abs_tick = 0
    active: Dict[int, List[Tuple[int, int]]] = {}
    notes: List[NoteEvent] = []

    for msg in merged:
        abs_tick += msg.time

        if msg.type == "note_on" and msg.velocity > 0:
            active.setdefault(msg.note, []).append((abs_tick, msg.velocity))

        elif msg.type in ("note_off", "note_on") and (msg.type == "note_off" or msg.velocity == 0):
            pitch = msg.note
            if pitch in active and active[pitch]:
                onset_tick, vel = active[pitch].pop()
                if abs_tick > onset_tick:
                    notes.append(NoteEvent(pitch=pitch, onset_tick=onset_tick, offset_tick=abs_tick, velocity=vel))

    return notes


def quantize_and_format_sec(sec: float, q_ms: int) -> float:
    """
    Quantize to q_ms and format to fixed decimals so JSON won't show float tails.
    q_ms=10 -> 2 decimals; q_ms=1 -> 3 decimals.
    """
    q = q_ms / 1000.0
    v = round(sec / q) * q
    decimals = 2 if q_ms == 10 else 3 if q_ms == 1 else int(max(0, round(-math.log10(q))))
    return float(f"{v:.{decimals}f}")


def midi_to_json_one(
    midi_path: Path,
    out_json_path: Path,
    min_dur_ms: float = 30.0,
    velocity_min: int = 1,
    q_ms: int = 10,
) -> int:
    mid = mido.MidiFile(str(midi_path))
    tpq = mid.ticks_per_beat
    segments = build_tempo_segments(mid)
    notes = extract_notes_merged(mid)

    min_dur = min_dur_ms / 1000.0
    out = []

    for n in notes:
        if n.velocity < velocity_min:
            continue

        onset = tick_to_sec(n.onset_tick, segments, tpq)
        offset = tick_to_sec(n.offset_tick, segments, tpq)
        if offset <= onset:
            continue
        if (offset - onset) < min_dur:
            continue

        onset = quantize_and_format_sec(onset, q_ms=q_ms)
        offset = quantize_and_format_sec(offset, q_ms=q_ms)

        out.append({"pitch": int(n.pitch), "onset_sec": onset, "offset_sec": offset})

    out.sort(key=lambda x: (x["onset_sec"], x["pitch"], x["offset_sec"]))

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with out_json_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    return len(out)


def main():
    ap = argparse.ArgumentParser(
        description="Convert all MIDI files in <root_dir>/mid to JSON in <root_dir>/json."
    )
    ap.add_argument("--root_dir", type=str, required=True, help="Root directory containing 'mid/' folder.")
    ap.add_argument("--recursive", action="store_true", help="Also search subfolders under mid/.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing json files.")
    ap.add_argument("--min_dur_ms", type=float, default=30.0)
    ap.add_argument("--velocity_min", type=int, default=1)
    ap.add_argument("--q_ms", type=int, default=10, help="Quantize ms (10 recommended for 10ms hop).")
    args = ap.parse_args()

    root = Path(args.root_dir).expanduser().resolve()
    mid_dir = root / "mid"
    json_dir = root / "json"

    if not mid_dir.exists() or not mid_dir.is_dir():
        raise ValueError(f"Missing folder: {mid_dir} (expected <root_dir>/mid)")

    pattern = "**/*" if args.recursive else "*"
    midi_files = []
    for ext in ("*.mid", "*.midi", "*.MID", "*.MIDI"):
        midi_files.extend(mid_dir.glob(f"{pattern}/{ext}" if args.recursive else ext))

    midi_files = sorted(set(midi_files))
    if not midi_files:
        print(f"[INFO] No MIDI files found in: {mid_dir}")
        return

    ok, skipped, failed = 0, 0, 0
    for mp in midi_files:
        rel = mp.relative_to(mid_dir)  # keep subfolder structure if recursive
        outp = (json_dir / rel).with_suffix(".json")

        if outp.exists() and not args.overwrite:
            skipped += 1
            continue

        try:
            n_notes = midi_to_json_one(
                midi_path=mp,
                out_json_path=outp,
                min_dur_ms=args.min_dur_ms,
                velocity_min=args.velocity_min,
                q_ms=args.q_ms,
            )
            ok += 1
            print(f"[OK] {rel.as_posix()} -> {(json_dir / rel).with_suffix('.json').as_posix()}  notes={n_notes}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {mp}  reason={e}")

    print("\n=== Summary ===")
    print(f"Root     : {root}")
    print(f"Input    : {mid_dir}")
    print(f"Output   : {json_dir}")
    print(f"Converted: {ok}")
    print(f"Skipped  : {skipped} (exists, no --overwrite)")
    print(f"Failed   : {failed}")


if __name__ == "__main__":
    main()
