import json, os, argparse
import mido

def sec_to_ticks(sec, ticks_per_beat, bpm):
    beats = sec * bpm / 60.0
    return int(round(beats * ticks_per_beat))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_json", required=True)
    ap.add_argument("--out_mid", required=True)
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--program", type=int, default=0, help="GM program 0=piano")
    ap.add_argument("--velocity", type=int, default=90)
    ap.add_argument("--ticks_per_beat", type=int, default=480)
    ap.add_argument("--min_dur_ms", type=float, default=1.0)
    args = ap.parse_args()

    notes = json.load(open(args.in_json, "r", encoding="utf-8"))
    notes = sorted(notes, key=lambda x: (x["onset_sec"], x["offset_sec"]))

    mid = mido.MidiFile(ticks_per_beat=args.ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    tempo = mido.bpm2tempo(args.bpm)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    track.append(mido.Message("program_change", program=args.program, time=0))

    events = []
    min_dur = args.min_dur_ms / 1000.0
    for n in notes:
        p = int(n["pitch"])
        on = float(n["onset_sec"])
        off = float(n["offset_sec"])
        if off - on < min_dur:
            continue
        events.append((on, 1, p))   # 1 = note_on
        events.append((off, 0, p))  # 0 = note_off (sort earlier if same time)

    # Sort: time asc, note_off before note_on at same time
    events.sort(key=lambda e: (e[0], e[1]))

    last_t = 0.0
    for t, is_on, pitch in events:
        dt_ticks = sec_to_ticks(t - last_t, args.ticks_per_beat, args.bpm)
        last_t = t
        if is_on == 1:
            track.append(mido.Message("note_on", note=pitch, velocity=args.velocity, time=dt_ticks))
        else:
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=dt_ticks))

    mid.save(args.out_mid)
    print("Wrote", args.out_mid)

if __name__ == "__main__":
    main()
