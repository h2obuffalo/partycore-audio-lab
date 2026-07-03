# Arrangement Analysis

Corpus arrangement analysis for breakcore/jungle/gabber tracks.
Measures six metrics that directly inform Partycore tunable values
(TASK-150, 151, 152).

## Usage

```bash
cd partycore-audio-lab/arrangement_analysis

python analyze.py ~/Music/breakcore/ --output output/
```

- `<corpus_dir>` — folder containing `.wav`, `.flac`, `.mp3`, `.ogg`,
  `.aiff`, `.aif`, or `.m4a` files (searched recursively).
- `--output` — where to write results (defaults to
  `arrangement_analysis_output/`).

## What it does

For each track it:
1. Loads a mono 22050 Hz mixdown.
2. Estimates tempo and builds a bar grid (4/4 assumed); falls back to
   2-second fixed windows if tempo estimation is unreliable.
3. Extracts per-bar features: RMS energy, onset rate, onset strength,
   spectral centroid/flatness, kick-band energy, high-frequency energy,
   kick-band spectral centroid/flatness, novelty.
4. Computes six arrangement metrics.
5. Writes per-track bars CSV and a corpus summary CSV + REPORT.md.

## Metrics

| # | Metric | Informs | Task |
|---|--------|---------|------|
| 1 | Fill/turnaround rate | `break.resolve_phrases` | TASK-150 |
| 2 | Phrase-end resolution share | cadence split | TASK-150 |
| 3 | Kick-tone dwell | kick dwell contract | TASK-151 |
| 4 | Heavy-section duration | `arrange.drop_bars` | TASK-151 |
| 5 | Glitch/mutation fills:sections | event duration cap | TASK-152 |
| 6 | Tension/release cycle length | section `min_bars` | sections.py |

## Output files

```
output/
  per_track_bars/       # one CSV per track (per-bar features)
  corpus_summary.csv    # one row per track (metric values)
  skipped_tracks.csv    # files that failed to load/analyze
  REPORT.md             # distribution tables + recommended values
```

## Dependencies

See `partycore-audio-lab/pyproject.toml` — requires librosa, numpy, scipy,
pandas.

## Platform notes

Developed and tested on macOS. The corpus lives on Ran's disk — no
copyrighted audio is committed to the repo.

For NUC-32 (Ubuntu with larger corpus), copy this directory and run the
same command, or clone the repo and run from the same path with a
different `<corpus_dir>` pointing at the NUC's album folders.
