import os
import re
import sys
import json
import math
import wave
import contextlib
import numpy as np
import argparse
from collections import defaultdict

root = os.path.abspath(os.path.dirname(__file__))
out_audio_dir = os.path.join(root, 'output', 'audio_segments')
# try to load per-file meta (if present) from output/<stem>_meta.json or output/meta.json

def rms_from_wav(path):
    try:
        import soundfile as sf
        x, sr = sf.read(path)
        x = np.asarray(x, dtype=float)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return math.sqrt(float((x**2).mean()))
    except Exception:
        # fallback to wave
        with contextlib.closing(wave.open(path,'rb')) as wf:
            n = wf.getnframes()
            frames = wf.readframes(n)
            import struct
            fmt = '<' + ('h'*(n*wf.getnchannels()))
            try:
                samples = np.array(struct.unpack(fmt, frames), dtype=float)
            except Exception:
                return 0.0
            if wf.getnchannels() > 1:
                samples = samples.reshape(-1, wf.getnchannels()).mean(axis=1)
            samples /= float(2**15)
            return math.sqrt(float((samples**2).mean()))

# try to gather voiced_med per stem from output meta files
voiced_med_map = {}
# search for any *_meta.json files in output
for fname in os.listdir(os.path.join(root, 'output')):
    if fname.endswith('_meta.json'):
        try:
            data = json.load(open(os.path.join(root,'output',fname),'r',encoding='utf8'))
            stem = fname[:-len('_meta.json')]
            vm = data.get('voiced_med')
            if vm is not None:
                voiced_med_map[stem] = float(vm)
        except Exception:
            pass
# fallback: compute voiced_med from original input f0 files if present (input/f0/<stem>_conf.npy and _f0.npy)
input_f0_dir = os.path.join(root,'input','f0')
if os.path.isdir(input_f0_dir):
    for f in os.listdir(input_f0_dir):
        if f.endswith('_f0.npy'):
            stem = f[:-len('_f0.npy')]
            try:
                f0 = np.load(os.path.join(input_f0_dir,f))
                conf_path = os.path.join(input_f0_dir, stem + '_conf.npy')
                conf = None
                if os.path.exists(conf_path):
                    conf = np.load(conf_path)
                if conf is None:
                    # assume voiced where f0>0
                    voiced = f0 > 0
                else:
                    voiced = conf > 0.5
                if voiced.any():
                    voiced_med_map[stem] = float(np.median(f0[voiced]))
            except Exception:
                pass

# collect per-segment RMS and map to stem
seg_info = defaultdict(list)
if not os.path.isdir(out_audio_dir):
    print('No output/audio_segments directory found at', out_audio_dir)
    sys.exit(1)
for fname in sorted(os.listdir(out_audio_dir)):
    if not fname.lower().endswith('.wav'):
        continue
    path = os.path.join(out_audio_dir, fname)
    rms = rms_from_wav(path)
    # stem is part before __seg
    m = re.match(r'(.+?)__seg', fname)
    if m:
        stem = m.group(1)
    else:
        stem = os.path.splitext(fname)[0]
    seg_info[stem].append((fname, rms))

ap = argparse.ArgumentParser()
ap.add_argument("--factors", nargs="+", type=float, default=[0.01,0.02,0.05,0.1])
ns = ap.parse_args()
factors = ns.factors
report = {}
for fac in factors:
    dropped = []
    kept = []
    for stem, segs in seg_info.items():
        voiced_med = voiced_med_map.get(stem, None)
        # if voiced_med missing, approximate from segment RMS median
        if voiced_med is None:
            vals = [r for (_,r) in segs]
            if len(vals)>0:
                voiced_med = float(np.median(vals))
            else:
                voiced_med = 0.0
        min_rms_file = max(0.0, voiced_med * fac)
        for fname, rms in segs:
            if rms < min_rms_file:
                dropped.append((stem, fname, rms, voiced_med, min_rms_file))
            else:
                kept.append((stem, fname, rms, voiced_med, min_rms_file))
    report[fac] = {
        'dropped_count': len(dropped),
        'total_segments': sum(len(v) for v in seg_info.values()),
        'dropped_examples': dropped[:10]
    }

print(json.dumps(report, ensure_ascii=False, indent=2))

# also print per-factor summary lines
for fac in factors:
    r = report[fac]
    print(f"factor={fac}: dropped {r['dropped_count']} / {r['total_segments']}")

# print a few dropped examples for highest factor
maxfac = max(factors)
print('\nExamples dropped at factor', maxfac)
for item in report[maxfac]['dropped_examples']:
    stem,fname,rms,vm,mrf = item
    print(f"{fname}: rms={rms:.6f}, voiced_med={vm:.6f}, min_rms_file={mrf:.6f}")
