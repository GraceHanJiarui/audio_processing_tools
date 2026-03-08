#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

def run(cmd, cwd=None):
    print("\n>>", " ".join(map(str, cmd)))
    p = subprocess.run(cmd, cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {p.returncode}: {' '.join(map(str, cmd))}")

def which_or_die(name, hint):
    if shutil.which(name) is None:
        raise RuntimeError(f"Missing dependency: {name}\n{hint}")

def safe_name(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[\\/:*?\"<>|]+", "_", s)
    s = re.sub(r"\s+", " ", s)
    return s[:180] if len(s) > 180 else s

def read_urls(url: str | None, url_file: str | None):
    """Return list of (name, url) pairs.

    `--url` yields (None, url).
    `--url_file` accepts lines either with just a url or with "name url" (name before url).
    """
    pairs = []
    if url:
        pairs.append((None, url.strip()))
    if url_file:
        p = Path(url_file)
        if not p.exists():
            raise FileNotFoundError(f"url_file not found: {url_file}")
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                name, u = parts[0].strip(), parts[1].strip()
            else:
                name, u = None, parts[0].strip()
            pairs.append((name if name else None, u))
    if not pairs:
        raise ValueError("No URL provided. Use --url or --url_file.")
    return pairs

def pipeline_one(name: str | None, url: str, out_dir: Path, vocals_dir: Path, keep_intermediate: bool,
                 demucs_model: str, demucs_two_stems: bool, device: str, overwrite: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    vocals_dir.mkdir(parents=True, exist_ok=True)

    # 1) Download best audio (no need to keep video)
    # Output template: downloads/<title>_<id>.%(ext)s
    dl_dir = out_dir / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)

    # Determine output base name. If caller provided `name`, use it.
    if name:
        base = safe_name(name)
    else:
        # Ask yt-dlp for the title+id first so we can predict names nicely
        # (Fallback: yt-dlp naming anyway)
        try:
            # title and id
            r = subprocess.check_output(["yt-dlp", "--print", "%(title)s|||%(id)s", url], text=True).strip()
            title, vid = r.split("|||", 1)
            base = safe_name(f"{title}_{vid}")
        except Exception:
            base = safe_name("bili_audio")

    # If final vocals already exist and we are not overwriting, skip processing early.
    final_vocals = vocals_dir / f"{base}.wav"
    if final_vocals.exists() and not overwrite:
        print(f"⏭️  Skipping '{base}': output already exists at {final_vocals} (use --overwrite to replace)")
        return

    # Download as audio only, prefer m4a/webm; yt-dlp will pick bestaudio
    dl_tmpl = str(dl_dir / f"{base}.%(ext)s")
    run(["yt-dlp", "-f", "bestaudio/best", "-o", dl_tmpl, "--no-playlist", url])

    # Find the downloaded file (match base.* in downloads)
    candidates = sorted(dl_dir.glob(base + ".*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise RuntimeError(f"Download succeeded but cannot find file with base: {base}")
    downloaded = candidates[0]

    # 2) Convert to wav (demucs works with many formats, but wav is predictable)
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    wav_path = wav_dir / f"{base}.wav"
    run(["ffmpeg", "-y", "-i", str(downloaded), "-vn", "-ac", "2", "-ar", "44100", str(wav_path)])

    # 3) Vocal separation with demucs
    sep_dir = out_dir / "separated"
    sep_dir.mkdir(parents=True, exist_ok=True)

    demucs_cmd = ["python", "-m", "demucs", "-n", demucs_model, "-o", str(sep_dir)]
    if demucs_two_stems:
        # “vocals” + “no_vocals”
        demucs_cmd += ["--two-stems", "vocals"]
    # device hints: demucs uses torch; on mac MPS may work; otherwise cpu/cuda
    # demucs CLI has --device in newer versions; if not supported it will error.
    demucs_cmd += ["--device", device]
    demucs_cmd += [str(wav_path)]
    run(demucs_cmd)

    # 4) Locate vocals.wav and copy to final folder
    # demucs output structure: separated/<model>/<trackname>/vocals.wav
    # track folder name is the wav stem
    track_folder = sep_dir / demucs_model / wav_path.stem
    vocals_wav = track_folder / "vocals.wav"
    if not vocals_wav.exists():
        # Some demucs versions put files differently; try recursive search
        hits = list(sep_dir.rglob("vocals.wav"))
        if not hits:
            raise RuntimeError("Cannot find vocals.wav in demucs output.")
        vocals_wav = hits[0]

    final_vocals = vocals_dir / f"{wav_path.stem}.wav"
    shutil.copy2(vocals_wav, final_vocals)
    print(f"\n✅ Vocals saved to: {final_vocals}")

    if not keep_intermediate:
        # keep only final vocals + minimal logs
        # you can adjust what to delete
        try:
            shutil.rmtree(dl_dir, ignore_errors=True)
            shutil.rmtree(wav_dir, ignore_errors=True)
            shutil.rmtree(sep_dir, ignore_errors=True)
        except Exception:
            pass

def main():
    which_or_die("yt-dlp", "Install: python -m pip install -U yt-dlp")
    which_or_die("ffmpeg", "Install: macOS: brew install ffmpeg | Windows: winget install Gyan.FFmpeg")

    ap = argparse.ArgumentParser(description="Bilibili URL -> download -> audio -> demucs vocals -> save vocals")
    ap.add_argument("--url", type=str, default=None, help="Single bilibili video URL")
    ap.add_argument("--url_file", type=str, default=None, help="Text file with one URL per line")
    ap.add_argument("--work_dir", type=str, required=True, help="Working directory for intermediates (downloads/wav/separated)")
    ap.add_argument("--vocals_out", type=str, required=True, help="Output directory to store final vocals")
    ap.add_argument("--keep", action="store_true", help="Keep intermediate files (downloads/wav/separated)")
    ap.add_argument("--model", type=str, default="htdemucs", help="Demucs model name (default: htdemucs)")
    ap.add_argument("--two_stems", action="store_true", help="Use two-stems (vocals/no_vocals), faster & smaller outputs")
    ap.add_argument("--device", type=str, default="cuda", help="cpu/cuda/mps (depends on your torch build). Default cpu.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output files in `vocals_out`")
    args = ap.parse_args()

    urls = read_urls(args.url, args.url_file)
    work_dir = Path(args.work_dir).expanduser().resolve()
    vocals_out = Path(args.vocals_out).expanduser().resolve()

    print(f"Work dir: {work_dir}")
    print(f"Vocals out: {vocals_out}")
    print(f"URLs: {len(urls)}")

    for i, (name, u) in enumerate(urls, 1):
        disp = name if name else u
        print(f"\n========== [{i}/{len(urls)}] {disp} ==========")
        pipeline_one(
            name=name,
            url=u,
            out_dir=work_dir,
            vocals_dir=vocals_out,
            keep_intermediate=args.keep,
            demucs_model=args.model,
            demucs_two_stems=args.two_stems,
            device=args.device,
            overwrite=args.overwrite,
        )

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n❌ ERROR:", e)
        sys.exit(1)
