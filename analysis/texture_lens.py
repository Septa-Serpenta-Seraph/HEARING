#!/usr/bin/env python3
"""Texture lenses: envelope behaviour and formant prominence.

Two questions a single "is the vowel right" metric cannot answer, both written after a session in
which the ear reported a texture defect that six acoustic checks declared clean:

  ENVELOPE — is the voice flatter or choppier than speech? Report the spread of a 50 ms RMS
  sweep and where its modulation energy sits. WINDOW RULE: a 5 ms window at F0 190 Hz counts the
  glottal pulses (5.26 ms apart) and invents a tremolo; smooth over >=3 periods. REFERENCE: a
  sample of this synth's sentences spread 6-8 dB where a human woman's hVd word spreads ~12 dB,
  i.e. the synth is FLATTER than speech, not choppier.

  PROMINENCE — how far do the formant peaks stand above the gaps between them? Broad, shallow
  peaks color a vowel weakly even when their center frequencies measure correctly. Reference on
  the loudest 40 ms frame: synth 4-21 dB over the nearest gap, human women 1.7-18 dB — no defect.

Usage:
    python texture_lens.py --envelope clip.wav [clip2.wav ...]
    python texture_lens.py --prominence clip.wav --formants 450,1500,2700
"""
import argparse

import librosa
import numpy as np
import soundfile as sf
from scipy.fft import dct, idct

SR = 16000


def load16(path):
    y, sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(1)
    y = librosa.resample(y.astype(np.float64), orig_sr=sr, target_sr=SR)
    return y / (np.max(np.abs(y)) + 1e-12)


def envelope_report(path, win_ms=50, hop_ms=5):
    y = load16(path)
    win, hop = int(win_ms * SR / 1000), int(hop_ms * SR / 1000)
    n = 1 + (len(y) - win) // hop
    env = np.array([np.sqrt(np.mean(y[i * hop:i * hop + win] ** 2)) for i in range(n)])
    db = 20 * np.log10(env + 1e-9)
    rel = db - np.median(db)
    spec = np.abs(np.fft.rfft(rel - rel.mean()))
    fq = np.fft.rfftfreq(len(rel), hop_ms / 1000)
    band = lambda lo, hi: float(np.sum(spec[(fq >= lo) & (fq < hi)] ** 2))
    tot = band(0.5, 25) + 1e-12
    holes, i = [], 0
    while i < len(rel):
        if rel[i] < -15:
            j = i
            while j < len(rel) and rel[j] < -15:
                j += 1
            holes.append(round((j - i) * hop_ms / 1000, 3))
            i = j
        else:
            i += 1
    print(f"{path.split('/')[-1]:<40} dur {len(y)/SR:5.2f}s  spread "
          f"{np.percentile(db, 90) - np.percentile(db, 10):5.2f} dB  "
          f"mod 1-4 {band(1,4)/tot:.2f}  4-10 {band(4,10)/tot:.2f}  10-20 {band(10,20)/tot:.2f}  "
          f"holes>{15}dB {len(holes)} ({100*sum(holes)/(len(y)/SR):.1f}% of the clip)")
    print(f"{'':<40} NOTE: min clip length for a meaningful envelope spectrum is ~1 s "
          f"(resolution 1/length); shorter clips report their own window length as a peak.")


def prominence_report(path, formants):
    y = load16(path)
    win = int(0.04 * SR)
    best, best_rms = None, -1.0
    for i in range(max(1, len(y) // win)):
        seg = y[i * win:(i + 1) * win]
        r = float(np.sqrt(np.mean(seg ** 2)))
        if r > best_rms:
            best, best_rms = seg, r
    if best is None:
        print(f"{path.split('/')[-1]}: clip too short")
        return
    n = len(best) * 4
    S = np.abs(np.fft.rfft(best * np.hanning(len(best)), n=n))
    logS = np.log(S + 1e-12)
    c = dct(logS)
    c[30:] = 0
    env = np.exp(idct(c))
    f = np.fft.rfftfreq(n, 1 / SR)
    out = []
    for target in formants:
        near = np.abs(f - target) < 0.12 * target
        if not near.any():
            out.append("  n/a")
            continue
        pk = 20 * np.log10(env[np.argmax(np.where(near, env, -1))] + 1e-12)
        lo = (f > target * 0.55) & (f < target * 0.85)
        hi = (f > target * 1.15) & (f < target * 1.45)
        gaps = []
        for m in (lo, hi):
            if m.any():
                gaps.append(20 * np.log10(env[m].min() + 1e-12))
        out.append(f"{pk - max(gaps):6.1f}" if gaps else "  n/a")
    print(f"{path.split('/')[-1]:<40} prominence over nearest gap (dB): " + " ".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envelope", nargs="*", default=[])
    ap.add_argument("--prominence", nargs="*", default=[])
    ap.add_argument("--formants", default="450,1500,2700")
    args = ap.parse_args()
    fmts = tuple(float(x) for x in args.formants.split(","))
    if args.envelope:
        print("=== envelope ===")
        for p in args.envelope:
            envelope_report(p)
    if args.prominence:
        print("=== formant prominence ===")
        for p in args.prominence:
            prominence_report(p, fmts)


if __name__ == "__main__":
    main()
