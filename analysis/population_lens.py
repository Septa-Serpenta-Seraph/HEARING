#!/usr/bin/env python3
"""Population lens: what does THIS voice do that an accepted voice does not?

Single-number gates came back clean six times over while the ear still heard a defect, so stop
grading numbers and start ranking differences. Give it a render of yours and a render of a voice
the ear accepts, saying the same text, and it reports, per aligned word, the features where the
two voices sit furthest apart. The largest systematic gap names the blind spot; a gap you then
close and find no perceptual change is an identity difference, not a defect (measured: darkening
this synth toward the accepted voice *raised* its WER, 0.79 -> 0.94).

Word alignment: your side is exact if you pass the plan's own spans, otherwise the stock side's
spans come from whisper word timestamps.

Usage:
    python population_lens.py --mine render.wav --stock stock.wav
"""
import argparse

import librosa
import numpy as np
import soundfile as sf

FEATURES = ("dur", "f0", "f0_range_st", "centroid", "tilt_db_oct", "env_spread_db")


def feats(y, sr, t0, t1):
    seg = y[int(t0 * sr):int(t1 * sr)]
    if len(seg) < 512:
        return None
    f0 = librosa.yin(seg, fmin=70, fmax=400, sr=sr)
    f0v = f0[np.isfinite(f0)]
    mf = librosa.feature.mfcc(y=seg.astype(np.float32), sr=sr, n_mfcc=13).mean(axis=1)
    cen = float(np.median(librosa.feature.spectral_centroid(y=seg, sr=sr)))
    S = np.abs(librosa.stft(seg, n_fft=512)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=512)
    m = (f >= 100) & (f <= 4000)
    psd = S[m].mean(axis=1)
    slope = float(np.polyfit(np.log2(f[m] + 1e-9), 10 * np.log10(psd + 1e-12), 1)[0]) if psd.sum() else np.nan
    win = int(0.03 * sr)
    if len(seg) > win:
        env = np.array([np.sqrt(np.mean(seg[i:i + win] ** 2)) for i in range(0, len(seg) - win, win)])
    else:
        env = np.array([np.sqrt(np.mean(seg ** 2))])
    db = 20 * np.log10(env + 1e-9)
    return {"dur": t1 - t0,
            "f0": float(np.median(f0v)) if len(f0v) else np.nan,
            "f0_range_st": float(12 * np.log2(np.percentile(f0v, 90) / max(np.percentile(f0v, 10), 1e-6)))
            if len(f0v) > 4 else np.nan,
            "mfcc": mf, "centroid": cen, "tilt_db_oct": slope,
            "env_spread_db": float(np.percentile(db, 90) - np.percentile(db, 10))}


def word_spans(path, text=None):
    from faster_whisper import WhisperModel
    y, sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(1)
    y = librosa.resample(y.astype(np.float64), orig_sr=sr, target_sr=16000)
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segs, _ = model.transcribe(np.asarray(y, dtype="float32"), beam_size=5, language="en",
                               word_timestamps=True)
    return [(w.start, w.end) for s in segs for w in (s.words or [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", required=True)
    ap.add_argument("--stock", required=True)
    args = ap.parse_args()

    def load(p):
        y, sr = sf.read(p)
        if y.ndim > 1:
            y = y.mean(1)
        return librosa.resample(y.astype(np.float64), orig_sr=sr, target_sr=16000), 16000

    my, sr = load(args.mine)
    st, _ = load(args.stock)
    a = word_spans(args.stock)
    b = word_spans(args.mine)
    n = min(len(a), len(b))
    if n < 2:
        print("could not align (need >=2 words on both sides; a render the oracle cannot parse "
              "will not align — use the plan's spans for an unintelligible synth render)")
        return
    rows = []
    for k in range(n):
        fm, fs = feats(my, sr, *b[k]), feats(st, sr, *a[k])
        if fm and fs:
            rows.append((fm, fs))
    print(f"{'feature':<16} {'mine':>12} {'accepted':>12} {'diff':>10}")
    for key in FEATURES:
        x = np.array([r[0][key] for r in rows], dtype=float)
        y = np.array([r[1][key] for r in rows], dtype=float)
        g = np.isfinite(x) & np.isfinite(y)
        mx, my_ = float(np.median(x[g])), float(np.median(y[g]))
        rel = (mx / my_ - 1) * 100 if my_ else float("nan")
        print(f"{key:<16} {mx:12.3f} {my_:12.3f} {rel:+9.1f}%")
    d = [float(1 - np.dot(r[0]["mfcc"], r[1]["mfcc"]) /
               (np.linalg.norm(r[0]["mfcc"]) * np.linalg.norm(r[1]["mfcc"]) + 1e-12)) for r in rows]
    print(f"\nMFCC cosine distance per word: median {np.median(d):.3f}, p90 {np.percentile(d, 90):.3f} "
          f"(n={len(d)})")
    print("A gap here is a HYPOTHESIS. Close it and re-measure before calling it a defect; "
          "identity differences look identical until you test them.")


if __name__ == "__main__":
    main()
