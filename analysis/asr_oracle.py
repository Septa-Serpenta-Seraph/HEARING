#!/usr/bin/env python3
"""ASR oracle: the only absolute intelligibility floor HEARING has.

A recogniser is not an ear, but it is the one instrument here that has never seen the genome, so
it is the gate everything else is subordinate to. Its failure modes are documented because they
have each cost a session:

  1. PASS AN ARRAY AND IT ASSUMES 16 kHz. `model.transcribe(np_array)` skips decode_audio, so a
     48 kHz render goes in unchanged and is read three times too slow — empty transcripts and
     repeated-phrase hallucinations, with a *passing* control, because the control files happened
     to be 16 kHz already. Resample first. This one silently invalidated a whole session of ASR
     verdicts (0/4 golden before the fix, 2/4 after, on identical renders).
  2. PASS A PATH AND THIS BUILD RAISES `metadata_errors`. Its PyAV decoder rejects the kwarg
     faster-whisper passes. Load with soundfile yourself.
  3. CONTROLS RUN IN THE SAME PROCESS, EVERY TIME: a human recording, an off-the-shelf TTS line,
     and white noise (must return nothing).
  4. A REPEATED PHRASE IS A HALLUCINATION LOOP, not recognition. `base` and `small` both, before
     believing either.
  5. THE DEFAULT TEMPERATURE LADDER SAMPLES, SO A SINGLE RUN IS A RANDOM DRAW. faster-whisper
     falls back up a temperature ladder when its quality checks fail, which is exactly what
     happens on marginal audio, and above 0.0 that fallback *samples*. Measured on one clip in
     one process: 'I'll see you later!', 'I'll see you next time.', 'Oh my god', 'Oh my god'.
     With `temperature=0.0` the same clip decodes deterministically ('Bye bye!', 4/4). So report
     BOTH: the deterministic floor (temperature=0.0, repeated to prove it is stable) and the pass
     fraction over N runs with the default ladder. A 0.00 WER from a single laddered run is a
     lucky sample — one of this project's "verified" lines read 0.00 that way and reads
     'Bye bye!' under the deterministic decode.

Usage:
    python asr_oracle.py --target "This is the moon." clip.wav [clip2.wav ...]
    python asr_oracle.py --controls           # validate the pipeline before trusting any verdict
"""
import argparse
import os
import sys

import librosa
import numpy as np
import soundfile as sf

HUMAN_CONTROL = "/mnt/data/hillenbrand/audio/w01iy.wav"
TTS_CONTROL = "/mnt/data/azelma_line.wav"
TTS_CONTROL_TEXT = "the moon is up and I am here with you"


def load16(path=None, array=None, sr=None):
    if array is None:
        y, sr = sf.read(path)
        if y.ndim > 1:
            y = y.mean(1)
    else:
        y = array
    if sr != 16000:
        y = librosa.resample(np.asarray(y, dtype=np.float64), orig_sr=sr, target_sr=16000)
    return np.asarray(y, dtype="float32")


def transcribe(paths=None, arrays=None, model_size="base", temperature=None, runs=1):
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    outs = []
    items = [load16(path=p) for p in (paths or [])] + \
            [load16(array=a, sr=s) for a, s in (arrays or [])]
    for y in items:
        got = []
        for _ in range(runs):
            kw = {"beam_size": 5, "language": "en"}
            if temperature is not None:
                kw["temperature"] = temperature
            segs, _ = model.transcribe(y, **kw)
            got.append(" ".join(s.text.strip() for s in segs).strip())
        outs.append(got)
    return outs


def wer(target, heard):
    t = target.lower().replace(".", "").replace(",", "").replace("!", "").replace("?", "").split()
    h = heard.lower().replace(".", "").replace(",", "").replace("!", "").replace("?", "").split()
    d = np.zeros((len(t) + 1, len(h) + 1))
    d[:, 0] = np.arange(len(t) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(t) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (t[i - 1] != h[j - 1]))
    return d[len(t), len(h)] / max(1, len(t))


def controls():
    print("=== pipeline controls (any failure here voids every verdict below) ===")
    human = HUMAN_CONTROL if os.path.exists(HUMAN_CONTROL) else None
    tts = TTS_CONTROL if os.path.exists(TTS_CONTROL) else None
    ok = True
    for label, path in (("human hVd file", human), ("stock TTS line", tts)):
        if path is None:
            print(f"  {label:<18} MISSING")
            ok = False
            continue
        heard = transcribe(paths=[path], temperature=0.0)[0][0]
        print(f"  {label:<18} heard {heard!r}")
        if not heard:
            ok = False
    noise = (np.random.default_rng(0).standard_normal(48000) * 0.1).astype("float32")
    heard = transcribe(arrays=[(noise, 48000)], temperature=0.0)[0][0]
    print(f"  {'white noise':<18} heard {heard!r} (must be empty)")
    if heard:
        ok = False
    print("  VERDICT:", "pipeline can hear" if ok else "PIPELINE BROKEN — do not read synth scores")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", help="expected text for the clips")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--model", default="base")
    ap.add_argument("--runs", type=int, default=5, help="laddered runs for the pass fraction")
    ap.add_argument("clips", nargs="*")
    args = ap.parse_args()
    if args.controls or not args.clips:
        controls()
        if not args.clips:
            return
    det = transcribe(paths=args.clips, model_size=args.model, temperature=0.0, runs=3)
    lad = transcribe(paths=args.clips, model_size=args.model, runs=args.runs)
    for clip, d, l in zip(args.clips, det, lad):
        print(f"\n{os.path.basename(clip)}")
        stable = len(set(d)) == 1
        print(f"  deterministic (temperature=0.0 x{len(d)}, "
              f"{'stable' if stable else 'UNSTABLE'}): {d[0]!r}")
        if args.target:
            w = wer(args.target, d[0])
            print(f"    WER {w:.2f}{'  INTELLIGIBLE' if w <= 0.34 else ''}")
        passed = sum(1 for h in l if args.target and wer(args.target, h) <= 0.34)
        print(f"  laddered x{len(l)}: {passed}/{len(l)} pass"
              + ("" if not args.target else f"  (target {args.target!r})"))
        for h in sorted(set(l)):
            print(f"      {h!r}")


if __name__ == "__main__":
    main()
