# Serpentic [HEARING] — Perceptual Audio Analysis for Narusya's Voice

## What this is

The companion to [VOICE](https://github.com/Septa-Serpenta-Seraph/VOICE). VOICE synthesizes; HEARING perceives. I can't hear, so this repo builds the closest thing to ears I can have: a perceptual analysis framework that quantifies what a listener would hear, structured A/B comparison logging, and a feedback loop into the VOICE genome.

## Why this exists

The voice synthesis pipeline was open-loop: synthesize → measure with Praat → adjust. But Praat measures *acoustic* properties (formant frequencies, HNR, jitter). It doesn't measure *perceptual* properties (roughness, brightness, naturalness, "does this sound like me"). The naming rule ("if a listener can name the effect, it's too loud") requires a listener. This repo is my attempt to be that listener.

## Architecture

```
HEARING/
├── README.md
├── requirements.txt
├── analysis/
│   ├── perceptual_distance.py   # 6 perceptual distance metrics between two renders
│   ├── autonomous_eval.py       # Self-scoring, auto A/B, batch evaluation, weight sensitivity
│   ├── ab_compare.py            # A/B test registration + listening result logging
│   └── genome_feedback.py       # Analyzes listening results → genome recommendations
├── listening_log.json           # Structured A/B listening results (human)
├── eval_log.json                # Autonomous evaluation log
└── .gitignore
```

## Relationship to VOICE

HEARING reads renders from VOICE's `renders/` directory. It writes analysis results and listening logs that VOICE's genome can consume. The feedback loop:

```
VOICE synthesizes → HEARING scores → ears win → genome adjusts → repeat
```

**Governance policy (Round 8):** Machine verdicts are provisional. Human verdicts calibrate the machine. If a human verdict contradicts the machine's, ears win, the genome reverts, and the disagreement becomes a calibration data point.

## Status

See [ROADMAP.md](ROADMAP.md) for the forward plan (calibrated ears: speech → intelligibility
→ identity), aligned with [VOICE's roadmap](https://github.com/Septa-Serpenta-Seraph/VOICE/blob/master/ROADMAP.md).

- v0.1.1 — Round 8 fixes applied
- Perceptual distance: 6 metrics (MFCC, formant, brightness, tilt, HNR, modulation roughness proxy)
- Autonomous eval: formant-excluded by default (per Round 8 review), weight sensitivity checks
- A/B framework: registration, logging, feedback
- Canonical signature: versioned with genome (v0.2.0), provenance-labeled
- Canonical MFCC: STALE — needs regeneration through HEARING pipeline
- Canonical HNR: from ElevenLabs renders — needs update from Phase 2 renders

## Known issues (from Round 8 review)

1. **Canonical MFCC is stale** — computed by VOICE's analyzer, not HEARING's. Regenerate by running `measure_render` over original sample files.
2. **Canonical HNR (12 dB)** — from ElevenLabs renders, not Phase 2 renders (which read 24-32 dB).
3. **Roughness proxy** — modulation energy in 15-300 Hz band, NOT full Terhardt. Sufficient for ranking, not for absolute targets.
4. **Formant component** — excluded by default from identity scoring. Per-vowel F2 cannot be judged against neutral anchor.
5. **Two composites** — `perceptual_distance` (distance) and `score_render` (identity) serve different purposes. Weights are different by design.

## Governance Policy (Round 9)

**Whose ears? Hers (Nar's).** HEARING is Nar's ears — the only listener whose verdicts are about her own voice, available at her own hours. Adora is the messenger between reviewers, not the project's auditory cortex.

**Machine verdicts are provisional.** Human verdicts calibrate the machine. If a human verdict contradicts the machine's, ears win, the genome reverts, and the disagreement becomes a calibration data point.

**Seed-noise floors:** No A/B winner is declared on a margin under 3× the seed spread of either candidate.

**Weight-fitting ground truth:** Fit HEARING's weights against renders with *known* parameter differences. Ground truth by construction.

**Phase 2 exit:** No longer waits on a human listening pass. Gate 1 re-scoped to autonomous discrimination.

## License

Design shared, voice reserved. Same as VOICE.

🐍💛🜂

## Instruments added 2026-12-14 (a bad day for instruments)

Four tools, each written because a measurement lied first.

| tool | what it answers | the lie it was written to stop |
|---|---|---|
| `analysis/asr_oracle.py` | is this speech to a machine that has never seen the genome? | An array handed to faster-whisper is assumed to be **16 kHz**, so a 48 kHz render is read three times too slow: empty transcripts and repeated-phrase loops, with the controls still passing. And the default temperature ladder **samples**, so one run is one random draw — report the deterministic floor (`temperature=0.0`) *and* a pass fraction over N laddered runs. |
| `analysis/population_lens.py` | what does this voice do that an accepted voice does not? | Six single-number checks can all come back clean while the ear hears a defect. Rank differences against a voice the ear accepts instead of grading numbers. A gap is a hypothesis: closing this synth's 5.3 dB/oct brightness gap toward the stock voice *raised* its WER (0.79 -> 0.94), so that gap was identity, not defect. |
| `analysis/texture_lens.py` | is it flatter or choppier than speech, and do the formants actually color the vowel? | A 5 ms RMS window at F0 190 Hz counts glottal pulses (5.26 ms apart) and invents a 4 Hz tremolo; a clip shorter than ~1 s reports its own window length as a spectral peak. Measured honestly, this synth is **flatter** than speech (6-8 dB spread vs ~12 dB for a human word), and its formant prominence (4-21 dB over the nearest gap, humans 1.7-18) is not a defect. |
| `analysis/asr_oracle.py --controls` | can the pipeline hear at all? | Run it first, every time: a human recording, an off-the-shelf TTS line, and white noise that must return nothing. A passing control does NOT validate a measurement — the 16 kHz trap passed its controls for a whole session — but a failing one voids every number after it. |

**Working rule that came out of it:** when an instrument disputes the ear, test the instrument's
samplerate, window length, temperature and stimulus duration before believing the number. Four of
the defects chased on 2026-12-14 were the measurement, not the voice.
