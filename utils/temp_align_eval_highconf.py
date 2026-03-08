
import json, math
from pathlib import Path
import numpy as np
import mido
import soundfile as sf

# ---- Copy of alignment logic with overlap based on high-conf frames ----

def hz_to_midi(hz):
    hz = np.asarray(hz, dtype=np.float64)
    out = np.full_like(hz, np.nan, dtype=np.float64)
    mask = hz > 0
    out[mask] = 69.0 + 12.0 * np.log2(hz[mask] / 440.0)
    return out

def pc_distance(a_pc, b_pc):
    d = (a_pc - b_pc) % 12
    return np.minimum(d, 12 - d)

class NoteEvent:
    def __init__(self, pitch, onset, offset, channel=0, velocity=64):
        self.pitch = pitch; self.onset = onset; self.offset = offset
        self.channel = channel; self.velocity = velocity


def extract_notes_seconds(mid_path):
    mf = mido.MidiFile(str(mid_path))
    tpb = mf.ticks_per_beat
    tempo = 500000
    cur = 0.0
    active = {}
    notes = []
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
    end_time = cur
    for (ch, p), stack in active.items():
        for s, sv in stack:
            if end_time > s + 1e-4:
                notes.append(NoteEvent(pitch=p, onset=s, offset=end_time, channel=ch, velocity=sv))
    notes.sort(key=lambda n: (n.onset, n.offset, n.pitch, n.channel))
    return notes


def notes_to_frame_pitch(notes, hop_s, t_end=None):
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


def resample_midi_to_audio(midi_pitch, hop_s, a, b, n_audio):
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


def score_pitchclass(audio_pitch, audio_valid, midi_res, midi_valid):
    mask = audio_valid & midi_valid & np.isfinite(audio_pitch) & np.isfinite(midi_res)
    n = int(mask.sum())
    if n <= 0:
        return (-1e9, 0)
    apc = (np.round(audio_pitch[mask]).astype(np.int64) % 12)
    mpc = (np.round(midi_res[mask]).astype(np.int64) % 12)
    pc_mae = float(np.mean(pc_distance(apc, mpc)))
    return (-pc_mae, n)

class ScoreResult:
    def __init__(self, mae, overlap, est_shift):
        self.mae = mae; self.overlap = overlap; self.est_shift = est_shift


def score_shift_invariant(audio_pitch, audio_valid, midi_res, midi_valid):
    mask = audio_valid & midi_valid & np.isfinite(audio_pitch) & np.isfinite(midi_res)
    n = int(mask.sum())
    if n <= 0:
        return ScoreResult(mae=1e9, overlap=0, est_shift=0)
    diff = audio_pitch[mask] - midi_res[mask]
    est_shift = int(np.round(np.median(diff)))
    mae = float(np.mean(np.abs(audio_pitch[mask] - (midi_res[mask] + est_shift))))
    return ScoreResult(mae=mae, overlap=n, est_shift=est_shift)

class AlignResult:
    def __init__(self, a, b, mae, overlap_frames, overlap_ratio_audio, est_shift, objective, crop_start, crop_end):
        self.a=a; self.b=b; self.mae=mae; self.overlap_frames=overlap_frames
        self.overlap_ratio_audio=overlap_ratio_audio; self.est_shift=est_shift
        self.objective=objective; self.crop_start=crop_start; self.crop_end=crop_end


def estimate_ab_two_stage(
    f0_hz, conf, midi_notes, hop_s, conf_thr,
    a_min, a_max, a_step, b_step, min_overlap_sec, overlap_reward_w,
    b_min_prior=-10.0, b_max_prior=60.0, tail_margin=5.0,
    min_overlap_ratio_midi=0.35, min_overlap_floor_sec=30.0,
    min_overlap_ratio_highconf=0.2, min_overlap_floor_frames=120,
):
    audio_pitch = hz_to_midi(f0_hz)
    n_audio = len(audio_pitch)
    audio_valid = np.isfinite(audio_pitch) & (conf >= conf_thr)

    t_midi_end = max((n.offset for n in midi_notes), default=0.0)
    midi_pitch = notes_to_frame_pitch(midi_notes, hop_s=hop_s, t_end=t_midi_end)

    T_audio = (n_audio - 1) * hop_s if n_audio > 1 else 0.0
    T_midi = (len(midi_pitch) - 1) * hop_s if len(midi_pitch) > 1 else 0.0

    a_vals = np.arange(a_min, a_max + 1e-9, a_step, dtype=np.float64)
    denom_audio = int(max(1, audio_valid.sum()))

    # --- new: overlap threshold based on high-conf frames ---
    highconf_frames = int(audio_valid.sum())
    min_overlap_frames_dynamic = max(
        int(math.ceil(min_overlap_sec / hop_s)) if min_overlap_sec > 0 else 0,
        int(math.ceil(min_overlap_ratio_midi * T_midi / hop_s)) if T_midi > 0 else 0,
        int(math.ceil(min_overlap_ratio_highconf * highconf_frames)),
        int(min_overlap_floor_frames),
    )
    # If very short audio, cap by 0.8*highconf_frames to avoid impossible gate
    min_overlap_frames_dynamic = min(min_overlap_frames_dynamic, int(0.8 * max(1, highconf_frames)))

    # Stage 1 (coarse)
    coarse_b_step = max(1.0, b_step * 20.0)
    best1 = None
    for a in a_vals:
        b_min_theory = -a * T_midi
        b_max_theory = T_audio
        b_min = max(b_min_theory, b_min_prior)
        b_max_feasible = min(b_max_theory, T_audio - a * T_midi + tail_margin)
        b_max = min(b_max_prior, b_max_feasible)
        if b_max <= b_min:
            continue
        for b in np.arange(b_min, b_max + 1e-9, coarse_b_step, dtype=np.float64):
            midi_res, midi_valid = resample_midi_to_audio(midi_pitch, hop_s, float(a), float(b), n_audio)
            s_pc, overlap = score_pitchclass(audio_pitch, audio_valid, midi_res, midi_valid)
            if overlap < min_overlap_frames_dynamic:
                continue
            obj = s_pc + overlap_reward_w * math.log1p(overlap)
            if best1 is None or obj > best1[0]:
                best1 = (obj, float(a), float(b), int(overlap))
    if best1 is None:
        return AlignResult(1.0, 0.0, 1e9, 0, 0.0, 0, -1e9, 0.0, 0.0)
    _, a0, b0, _ = best1

    # Stage 2 (fine)
    fine_window = max(10.0, min(90.0, 0.25 * max(1.0, T_midi)))
    b_fine_min = b0 - fine_window
    b_fine_max = b0 + fine_window
    best = None
    for a in a_vals:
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
            if sr.overlap < min_overlap_frames_dynamic:
                continue
            obj = (-sr.mae) + overlap_reward_w * math.log1p(sr.overlap)
            if best is None or obj > best[0]:
                best = (obj, float(a), float(b), float(sr.mae), int(sr.overlap), int(sr.est_shift))
    if best is None:
        midi_res, midi_valid = resample_midi_to_audio(midi_pitch, hop_s, a0, b0, n_audio)
        sr = score_shift_invariant(audio_pitch, audio_valid, midi_res, midi_valid)
        best = (-sr.mae, a0, b0, sr.mae, sr.overlap, sr.est_shift)

    obj, a_best, b_best, mae, overlap, est_shift = best
    overlap_ratio_audio = float(overlap / denom_audio)
    crop_start = max(0.0, b_best)
    crop_end = min(T_audio, b_best + a_best * T_midi)
    return AlignResult(a_best, b_best, mae, overlap, overlap_ratio_audio, est_shift, float(obj), float(crop_start), float(crop_end))


def run(input_dir='audio_segmented_3', output_dir='audio_seg_aligned_4_temp_eval'):
    inp = Path(input_dir)
    out = Path(output_dir)
    if (inp / 'midi').exists():
        midi_dir = inp / 'midi'
        audio_dir = inp / 'wav'
        f0_dir = inp / 'f0'
    else:
        midi_dir = inp; audio_dir = inp; f0_dir = inp

    mids = sorted(midi_dir.glob('*.mid'))
    if not mids:
        print('[WARN] no midi')
        return

    # params match your run
    hop_s = 0.01
    conf_thr = 0.45
    a_min, a_max, a_step = 0.7, 1.4, 0.02
    b_step = 0.05
    min_overlap_sec = 10.0
    mae_max = 5.0
    min_overlap_ratio_audio = 0.25
    overlap_reward_w = 0.02

    results = []
    for mid_path in mids:
        stem = mid_path.stem
        f0_path = f0_dir / f"{stem}_f0.npy"
        conf_path = f0_dir / f"{stem}_conf.npy"
        audio_path = None
        for ext in ('.wav','.mp3','.flac','.m4a','.ogg'):
            p = audio_dir / f"{stem}{ext}"
            if p.exists():
                audio_path = p; break
        if not f0_path.exists() or not conf_path.exists() or audio_path is None:
            continue
        f0 = np.load(str(f0_path))
        conf = np.load(str(conf_path))
        midi_notes = extract_notes_seconds(mid_path)
        if not midi_notes:
            continue
        res = estimate_ab_two_stage(
            f0_hz=f0, conf=conf, midi_notes=midi_notes, hop_s=hop_s, conf_thr=conf_thr,
            a_min=a_min, a_max=a_max, a_step=a_step, b_step=b_step,
            min_overlap_sec=min_overlap_sec, overlap_reward_w=overlap_reward_w,
        )
        T_audio = (len(f0) - 1) * hop_s if len(f0) > 1 else 0.0
        min_overlap_sec_accept = min_overlap_sec
        if T_audio > 0.0:
            min_overlap_sec_accept = min(min_overlap_sec_accept, 0.6 * T_audio)
            min_overlap_sec_accept = max(1.5, min_overlap_sec_accept)
            min_overlap_sec_accept = min(min_overlap_sec_accept, T_audio)
        min_overlap_frames = int(math.ceil(min_overlap_sec_accept / hop_s)) if min_overlap_sec_accept > 0.0 else 0
        ok_overlap = res.overlap_frames >= min_overlap_frames
        ok_ratio = res.overlap_ratio_audio >= min_overlap_ratio_audio
        mae_max_use = min(mae_max, 2.5) if (T_audio > 0.0 and T_audio < 20.0) else mae_max
        ok_mae = res.mae <= mae_max_use
        accepted = bool(ok_overlap and ok_ratio and ok_mae)
        results.append((stem, accepted, res, int(np.isfinite(f0).sum()), int(((conf>=conf_thr)&np.isfinite(f0)).sum())))

    # report summary
    total = len(results)
    fail = [r for r in results if not r[1]]
    print('total', total, 'fail', len(fail))
    for stem, accepted, res, valid, highconf in fail[:10]:
        print(stem, 'mae', res.mae, 'overlap', res.overlap_frames, 'ratio', res.overlap_ratio_audio, 'highconf', highconf, 'a', res.a, 'b', res.b)

if __name__ == '__main__':
    run()
