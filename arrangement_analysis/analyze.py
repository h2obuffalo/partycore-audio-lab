#!/usr/bin/env python3
"""Corpus arrangement analysis for breakcore/jungle/gabber.

Usage:
  python analyze.py <corpus_dir> [--output OUTPUT_DIR]

Measures six arrangement metrics per track to inform Partycore tunables.
See TASK-153 for the full spec.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import correlate

warnings.filterwarnings("ignore")

SR = 22050
HOP_LENGTH = 512
N_FFT = 2048
KICK_BAND = (20.0, 150.0)
SNARE_BAND = (150.0, 2500.0)
HIGH_BAND = (4000.0, 11025.0)
BEATS_PER_BAR = 4
WINDOW_BARS = 8
WINDOW_FALLBACK_SEC = 2.0
MIN_TRACK_DURATION_SEC = 15.0
SUPPORTED_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".aif", ".m4a"}


def iter_audio_files(root: Path) -> list[Path]:
    if root.is_file():
        if root.suffix.lower() in SUPPORTED_EXTS:
            return [root]
        return []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_EXTS)


def _load_track(path: Path) -> tuple[np.ndarray, int, float] | None:
    import librosa

    try:
        y, sr = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    duration = float(len(y)) / sr
    if duration < MIN_TRACK_DURATION_SEC:
        return None
    if np.max(np.abs(y)) < 1e-10:
        return None
    return y, sr, duration


def _estimate_tempo(y: np.ndarray, sr: int) -> float | None:
    import librosa

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
    tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
    if tempo is None or len(tempo) == 0:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    if tempo is None or (hasattr(tempo, "__len__") and len(tempo) == 0):
        return None
    if hasattr(tempo, "__len__"):
        tempo = float(tempo[0])
    tempo = float(tempo)
    if not (40.0 <= tempo <= 300.0):
        return None
    return tempo


def _build_bar_grid(
    y: np.ndarray, sr: int, duration: float
) -> tuple[np.ndarray, float, bool]:
    import librosa

    tempo = _estimate_tempo(y, sr)
    if tempo is None:
        starts = np.arange(0.0, duration, WINDOW_FALLBACK_SEC)
        return starts, WINDOW_FALLBACK_SEC, True

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
    _, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, bpm=tempo)
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP_LENGTH)

    if len(beat_times) < BEATS_PER_BAR * 2:
        starts = np.arange(0.0, duration, WINDOW_FALLBACK_SEC)
        return starts, WINDOW_FALLBACK_SEC, True

    bar_starts = beat_times[::BEATS_PER_BAR]
    bar_duration = 60.0 / tempo * BEATS_PER_BAR
    if len(bar_starts) < 4:
        starts = np.arange(0.0, duration, WINDOW_FALLBACK_SEC)
        return starts, WINDOW_FALLBACK_SEC, True

    return bar_starts, bar_duration, False


def _stft_features(
    y: np.ndarray, sr: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import librosa

    D = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, center=True)
    magnitude = np.abs(D)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    kick_mask = (freqs >= KICK_BAND[0]) & (freqs < KICK_BAND[1])
    snare_mask = (freqs >= SNARE_BAND[0]) & (freqs < SNARE_BAND[1])
    high_mask = (freqs >= HIGH_BAND[0]) & (freqs < min(HIGH_BAND[1], sr / 2))

    frames = magnitude.shape[1]
    kick_energy = np.zeros(frames, dtype=float)
    snare_energy = np.zeros(frames, dtype=float)
    high_energy = np.zeros(frames, dtype=float)

    if np.any(kick_mask):
        kick_energy = np.log1p(magnitude[kick_mask].mean(axis=0))
    if np.any(snare_mask):
        snare_energy = np.log1p(magnitude[snare_mask].mean(axis=0))
    if np.any(high_mask):
        high_energy = np.log1p(magnitude[high_mask].mean(axis=0))

    return kick_energy, snare_energy, high_energy, magnitude, freqs


def _onset_features(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=HOP_LENGTH, backtrack=False
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=HOP_LENGTH)
    return onset_env, onset_times


def _rms_features(y: np.ndarray) -> np.ndarray:
    import librosa

    return librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]


def _spectral_features(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )[0]
    flatness = librosa.feature.spectral_flatness(
        y=y, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    return centroid, flatness


def _kick_band_spectral(magnitude: np.ndarray, freqs: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    kick_mask = (freqs >= KICK_BAND[0]) & (freqs < KICK_BAND[1])
    if not np.any(kick_mask):
        return np.zeros(magnitude.shape[1]), np.zeros(magnitude.shape[1])

    kick_mag = magnitude[kick_mask]
    kick_freqs = freqs[kick_mask]

    total = kick_mag.sum(axis=0) + 1e-12
    centroid = (kick_mag * kick_freqs[:, None]).sum(axis=0) / total

    geo_mean = np.exp(np.log(kick_mag + 1e-12).mean(axis=0))
    arith_mean = kick_mag.mean(axis=0) + 1e-12
    flatness = geo_mean / arith_mean

    return centroid, flatness


def _frame_to_bar(values: np.ndarray, start_frame: int, end_frame: int) -> float:
    if start_frame >= end_frame:
        return 0.0
    segment = values[start_frame:end_frame]
    if len(segment) == 0:
        return 0.0
    return float(np.mean(segment))


def _count_onsets_in_range(onset_times: np.ndarray, start: float, end: float) -> int:
    return int(((onset_times >= start) & (onset_times < end)).sum())


def extract_bar_features(
    y: np.ndarray,
    sr: int,
    bar_starts: np.ndarray,
    bar_duration: float,
    duration: float,
) -> pd.DataFrame:
    import librosa

    kick_energy, snare_energy, high_energy, magnitude, freqs = _stft_features(y, sr)
    onset_env, onset_times = _onset_features(y, sr)
    rms = _rms_features(y)
    centroid, flatness = _spectral_features(y, sr)
    kick_centroid, kick_flatness = _kick_band_spectral(magnitude, freqs, sr)

    frame_times = librosa.frames_to_time(
        np.arange(len(rms)), sr=sr, hop_length=HOP_LENGTH
    )

    rows = []
    n_bars = len(bar_starts)
    for i in range(n_bars):
        start = float(bar_starts[i])
        end = float(bar_starts[i + 1]) if i + 1 < n_bars else duration

        s_frame = int(np.searchsorted(frame_times, start))
        e_frame = int(np.searchsorted(frame_times, end))
        n_frames = max(e_frame - s_frame, 1)
        seg_dur = max(end - start, 1e-09)

        rows.append(
            {
                "bar_idx": i,
                "start_sec": start,
                "end_sec": end,
                "rms": _frame_to_bar(rms, s_frame, e_frame),
                "onset_rate": _count_onsets_in_range(onset_times, start, end)
                / seg_dur,
                "onset_strength": _frame_to_bar(onset_env, s_frame, e_frame),
                "spectral_centroid": _frame_to_bar(centroid, s_frame, e_frame),
                "spectral_flatness": _frame_to_bar(flatness[0], s_frame, e_frame),
                "kick_energy": _frame_to_bar(kick_energy, s_frame, e_frame),
                "snare_energy": _frame_to_bar(snare_energy, s_frame, e_frame),
                "high_freq_energy": _frame_to_bar(high_energy, s_frame, e_frame),
                "kick_centroid": _frame_to_bar(kick_centroid, s_frame, e_frame),
                "kick_flatness": _frame_to_bar(kick_flatness, s_frame, e_frame),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["novelty"] = 0.0
    for col in ("onset_rate", "onset_strength", "spectral_centroid", "rms"):
        df["novelty"] += np.abs(
            np.diff(df[col].to_numpy(), prepend=df[col].iloc[0])
        ) / (np.percentile(np.abs(np.diff(df[col].to_numpy())) + 1e-12, 95) + 1e-12)
    df["novelty"] = (df["novelty"] / 4.0).clip(0.0, 5.0)

    df["energy"] = df["rms"] / (df["rms"].mean() + 1e-12)
    df["percussive_ratio"] = (df["kick_energy"] + df["snare_energy"]) / (
        df["kick_energy"] + df["snare_energy"] + df["high_freq_energy"] + 1e-12
    )
    df["high_to_kick_ratio"] = df["high_freq_energy"] / (df["kick_energy"] + 1e-12)

    return df


def metric_fill_turnaround_rate(df: pd.DataFrame) -> dict:
    vals = []
    n = len(df)
    for start in range(0, n - WINDOW_BARS, WINDOW_BARS // 2):
        end = min(start + WINDOW_BARS, n)
        if end - start < WINDOW_BARS:
            continue
        mid = end - 1
        mid_bars = slice(start, mid)
        last_bar = mid
        mid_mean = df["onset_rate"].iloc[mid_bars].mean()
        if mid_mean < 1e-09:
            continue
        vals.append(float(df["onset_rate"].iloc[last_bar] / mid_mean))
    if not vals:
        return {}
    arr = np.array(vals)
    return {
        "fill_turnaround_ratio_median": float(np.median(arr)),
        "fill_turnaround_ratio_q25": float(np.percentile(arr, 25)),
        "fill_turnaround_ratio_q75": float(np.percentile(arr, 75)),
        "fill_turnaround_ratio_mean": float(np.mean(arr)),
    }


def metric_phrase_end_resolution(df: pd.DataFrame) -> dict:
    n = len(df)
    onset_strength_75 = float(df["onset_strength"].quantile(0.75))
    high_energy_75 = float(df["high_freq_energy"].quantile(0.75))

    resolved = 0
    total = 0
    for start in range(0, n - WINDOW_BARS, WINDOW_BARS // 2):
        end = min(start + WINDOW_BARS, n)
        if end - start < WINDOW_BARS:
            continue
        last = end - 1
        total += 1
        if (
            df["onset_strength"].iloc[last] >= onset_strength_75
            and df["high_freq_energy"].iloc[last] >= high_energy_75
        ):
            resolved += 1
    if total == 0:
        return {}
    share = resolved / total
    return {
        "resolution_share": share,
        "windows_checked": total,
        "windows_resolved": resolved,
    }


def metric_kick_dwell(df: pd.DataFrame) -> dict:
    kick_cent = df["kick_centroid"].to_numpy()
    if len(kick_cent) < 2:
        return {}
    c_range = np.percentile(kick_cent, 90) - np.percentile(kick_cent, 10)
    if c_range < 1e-09:
        return {
            "kick_cluster_median_bars": float(len(kick_cent)),
            "kick_cluster_q25_bars": float(len(kick_cent)),
            "kick_cluster_q75_bars": float(len(kick_cent)),
            "kick_changes_per_minute": 0.0,
            "kick_clusters_total": 1,
        }
    threshold = c_range * 0.20

    run_lengths = []
    current = 1
    for i in range(1, len(kick_cent)):
        if abs(kick_cent[i] - kick_cent[i - 1]) <= threshold:
            current += 1
        else:
            run_lengths.append(current)
            current = 1
    run_lengths.append(current)

    if not run_lengths:
        return {}

    arr = np.array(run_lengths, dtype=float)
    track_dur_min = float(df["end_sec"].iloc[-1] - df["start_sec"].iloc[0]) / 60.0
    changes = len(run_lengths) - 1
    return {
        "kick_cluster_median_bars": float(np.median(arr)),
        "kick_cluster_q25_bars": float(np.percentile(arr, 25)),
        "kick_cluster_q75_bars": float(np.percentile(arr, 75)),
        "kick_changes_per_minute": changes / max(track_dur_min, 1e-09),
        "kick_clusters_total": len(run_lengths),
    }


def metric_heavy_section_duration(df: pd.DataFrame) -> dict:
    hk_ratio = df["high_to_kick_ratio"].to_numpy()
    if len(hk_ratio) < 2:
        return {}
    heavy_threshold = float(np.percentile(hk_ratio, 75))
    if heavy_threshold < 1e-09:
        return {}

    heavy = hk_ratio >= heavy_threshold
    run_lengths = []
    current = 0
    for h in heavy:
        if h:
            current += 1
        else:
            if current > 0:
                run_lengths.append(current)
            current = 0
    if current > 0:
        run_lengths.append(current)

    if not run_lengths:
        return {}

    arr = np.array(run_lengths, dtype=float)
    return {
        "heavy_section_median_bars": float(np.median(arr)),
        "heavy_section_q25_bars": float(np.percentile(arr, 25)),
        "heavy_section_q75_bars": float(np.percentile(arr, 75)),
        "heavy_section_mean_bars": float(np.mean(arr)),
        "heavy_sections_total": len(run_lengths),
    }


def metric_glitch_mutation(df: pd.DataFrame) -> dict:
    flatness = df["spectral_flatness"].to_numpy()
    if len(flatness) < 2:
        return {}
    glitch_threshold = float(np.percentile(flatness, 80))
    if glitch_threshold < 1e-09:
        return {}

    glitch = flatness >= glitch_threshold
    run_lengths = []
    current = 0
    for g in glitch:
        if g:
            current += 1
        else:
            if current > 0:
                run_lengths.append(current)
            current = 0
    if current > 0:
        run_lengths.append(current)

    if not run_lengths:
        return {}

    fills = sum(1 for r in run_lengths if r <= 1)
    sections = sum(1 for r in run_lengths if r > 1)
    total = fills + sections
    return {
        "glitch_fill_count": fills,
        "glitch_section_count": sections,
        "glitch_fills_to_sections_ratio": fills / max(sections, 1),
        "glitch_fill_fraction": fills / max(total, 1),
        "glitch_burst_median_bars": float(np.median(run_lengths)),
        "glitch_burst_q75_bars": float(np.percentile(run_lengths, 75)),
    }


def metric_tension_cycle(df: pd.DataFrame) -> dict:
    energy = df["energy"].to_numpy()
    novelty = df["novelty"].to_numpy()
    if len(energy) < 8:
        return {}

    tension = energy + novelty / (novelty.mean() + 1e-12)
    tension = tension - tension.mean()

    corr = correlate(tension, tension, mode="full")
    corr = corr[len(corr) // 2 :]
    corr = corr / (corr[0] + 1e-12)

    max_lag = min(len(corr) - 1, 64)
    if max_lag < 2:
        return {}

    peaks = []
    for i in range(2, max_lag):
        if corr[i] > corr[i - 1] and corr[i] > corr[i + 1] and corr[i] > 0.1:
            peaks.append((i, corr[i]))

    if not peaks:
        return {}

    peaks.sort(key=lambda x: x[1], reverse=True)
    dominant_period = peaks[0][0]
    return {
        "tension_cycle_primary_bars": dominant_period,
        "tension_cycle_primary_corr": float(peaks[0][1]),
        "tension_cycle_secondary_bars": peaks[1][0] if len(peaks) > 1 else 0,
        "tension_cycle_secondary_corr": float(peaks[1][1]) if len(peaks) > 1 else 0.0,
    }


def analyze_track(path: Path) -> tuple[dict, pd.DataFrame | None, bool]:
    result = _load_track(path)
    if result is None:
        return {"track": path.name, "error": "failed to load"}, None, False
    y, sr, duration = result

    bar_starts, bar_duration, used_fallback = _build_bar_grid(y, sr, duration)
    df = extract_bar_features(y, sr, bar_starts, bar_duration, duration)

    if df.empty or len(df) < 4:
        return {
            "track": path.name,
            "duration_sec": duration,
            "error": "too few bars extracted",
        }, None, False

    metrics: dict = {
        "track": path.name,
        "duration_sec": duration,
        "n_bars": len(df),
        "bar_duration_sec": bar_duration,
        "used_fallback": used_fallback,
        "estimated_bpm": 60.0 / bar_duration * BEATS_PER_BAR if not used_fallback else None,
    }

    metrics.update(metric_fill_turnaround_rate(df))
    metrics.update(metric_phrase_end_resolution(df))
    metrics.update(metric_kick_dwell(df))
    metrics.update(metric_heavy_section_duration(df))
    metrics.update(metric_glitch_mutation(df))
    metrics.update(metric_tension_cycle(df))

    return metrics, df, True


def analyze_corpus(
    corpus_dir: Path, output_dir: Path
) -> tuple[pd.DataFrame, list[dict]]:
    import librosa

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = iter_audio_files(corpus_dir)
    if not paths:
        print(f"No supported audio files found in {corpus_dir}", file=sys.stderr)
        sys.exit(1)

    bars_dir = output_dir / "per_track_bars"
    bars_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: list[dict] = []
    errors: list[dict] = []

    for i, path in enumerate(paths):
        print(f"[{i + 1}/{len(paths)}] {path.name} ...", file=sys.stderr, end=" ")
        try:
            metrics, df, ok = analyze_track(path)
        except Exception as exc:
            errors.append({"track": path.name, "error": str(exc)})
            print("ERROR", file=sys.stderr)
            continue

        if not ok:
            errors.append(metrics)
            print("SKIP", file=sys.stderr)
            continue

        all_metrics.append(metrics)
        if df is not None:
            stem = path.stem.replace(" ", "_")
            df.to_csv(bars_dir / f"{stem}_bars.csv", index=False)
        print("OK", file=sys.stderr)

    if not all_metrics:
        print("No tracks successfully analyzed.", file=sys.stderr)
        sys.exit(1)

    summary_df = pd.DataFrame(all_metrics)
    summary_df.to_csv(output_dir / "corpus_summary.csv", index=False)

    if errors:
        pd.DataFrame(errors).to_csv(output_dir / "skipped_tracks.csv", index=False)

    return summary_df, errors


COMPOSITE_COLS = [
    "fill_turnaround_ratio_median",
    "resolution_share",
    "kick_cluster_median_bars",
    "heavy_section_median_bars",
    "glitch_fills_to_sections_ratio",
    "tension_cycle_primary_bars",
]

FALLBACK_COLS = {
    "fill_turnaround_ratio_median": True,
    "resolution_share": True,
    "kick_cluster_median_bars": False,
    "heavy_section_median_bars": False,
    "glitch_fills_to_sections_ratio": False,
    "tension_cycle_primary_bars": False,
}

METRIC_DISPLAY = {
    "fill_turnaround_ratio_median": ("Fill/turnaround rate", "last/mid onset-rate ratio"),
    "resolution_share": ("Phrase-end resolution share", "fraction of 8-bar windows"),
    "kick_cluster_median_bars": ("Kick-tone dwell", "median cluster length (bars)"),
    "heavy_section_median_bars": ("Heavy-section duration", "median angry-kick stretch (bars)"),
    "glitch_fills_to_sections_ratio": ("Glitch/mutation fills:sections", "ratio"),
    "tension_cycle_primary_bars": ("Tension/release cycle", "dominant period (bars)"),
}

TUNABLE_MAP = {
    "fill_turnaround_ratio_median": ("break.resolve_phrases", "TASK-150 §2"),
    "resolution_share": ("GROOVE/DROP vs BUILD cadence split", "TASK-150 §2"),
    "kick_cluster_median_bars": ("kick dwell contract", "TASK-151"),
    "heavy_section_median_bars": ("arrange.drop_bars", "TASK-151 §3"),
    "glitch_fills_to_sections_ratio": ("mutation event duration cap", "TASK-152"),
    "tension_cycle_primary_bars": ("section min_bars", "game/sections.py"),
}


def _recommended_value(col: str, median: float, q25: float, q75: float) -> str:
    if col == "fill_turnaround_ratio_median":
        v = np.clip(median, 0.5, 3.0)
        return f"resolve_phrases threshold = {v:.2f}"
    elif col == "resolution_share":
        return f"cadence split probability = {median:.2f}"
    elif col == "kick_cluster_median_bars":
        v = max(int(np.ceil(median)), 4)
        return f"dwell minimum = {v} bars"
    elif col == "heavy_section_median_bars":
        v = max(int(np.ceil(median)), 2)
        return f"drop_bars = {v}"
    elif col == "glitch_fills_to_sections_ratio":
        return f"fills-to-sections ratio cap = {median:.1f}:1"
    elif col == "tension_cycle_primary_bars":
        v = max(int(np.round(median)), 4)
        return f"min_bars = {v}"
    return str(median)


def generate_report(summary_df: pd.DataFrame, output_dir: Path, used_fallback_any: bool) -> None:
    lines: list[str] = []
    lines.append("# Arrangement Analysis Report")
    lines.append("")
    lines.append("**STATUS: EXTERNAL — UNVERIFIED** — measured from corpus;")
    lines.append("tune by ear and playtest before committing tunable values.")
    lines.append("")
    lines.append("## Corpus summary")
    lines.append("")
    lines.append(f"- Tracks analyzed: {len(summary_df)}")
    if used_fallback_any:
        fallback_count = int(summary_df["used_fallback"].sum()) if "used_fallback" in summary_df.columns else 0
        lines.append(
            f"- Fallback to {WINDOW_FALLBACK_SEC}s fixed windows: "
            f"{fallback_count} track(s) — bar-grid estimation was unreliable; "
            "distribution shape still answers the tuning questions."
        )
    lines.append("")

    for col in COMPOSITE_COLS:
        if col not in summary_df.columns or summary_df[col].dropna().empty:
            lines.append(f"### {METRIC_DISPLAY.get(col, (col, ''))[0]}")
            lines.append("")
            lines.append("(no data)")
            lines.append("")
            continue

        series = summary_df[col].dropna()
        median = float(series.median())
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        mean_val = float(series.mean())
        std_val = float(series.std())

        display_name, unit = METRIC_DISPLAY.get(col, (col, ""))
        tunable_name, task_ref = TUNABLE_MAP.get(col, ("unknown", "unknown"))
        recommended = _recommended_value(col, median, q25, q75)

        lines.append(f"### {display_name}")
        lines.append("")
        lines.append("| Statistic | Value |")
        lines.append("|-----------|-------|")
        lines.append(f"| Median | {median:.3f} {unit} |")
        lines.append(f"| Q25 | {q25:.3f} {unit} |")
        lines.append(f"| Q75 | {q75:.3f} {unit} |")
        lines.append(f"| Mean | {mean_val:.3f} {unit} |")
        lines.append(f"| StdDev | {std_val:.3f} |")
        lines.append(f"| N tracks | {len(series)} |")
        lines.append("")
        lines.append(f"**Informs:** `{tunable_name}` ({task_ref})")
        lines.append("")
        lines.append(f"**Recommended:** {recommended}")
        lines.append("")

    report_path = output_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"Report written to {report_path}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Corpus arrangement analysis for breakcore/jungle/gabber"
    )
    parser.add_argument(
        "corpus_dir", type=Path, help="Directory containing audio files to analyze"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("arrangement_analysis_output"),
        help="Output directory (default: arrangement_analysis_output)",
    )
    args = parser.parse_args()

    corpus_dir = args.corpus_dir.resolve()
    output_dir = args.output.resolve()

    if not corpus_dir.exists():
        print(f"Error: corpus directory not found: {corpus_dir}", file=sys.stderr)
        sys.exit(1)

    summary_df, errors = analyze_corpus(corpus_dir, output_dir)
    used_fallback_any = (
        bool(summary_df["used_fallback"].any())
        if "used_fallback" in summary_df.columns
        else False
    )

    generate_report(summary_df, output_dir, used_fallback_any)

    print(f"\nDone. {len(summary_df)} tracks analyzed.", file=sys.stderr)
    print(f"Output: {output_dir}", file=sys.stderr)
    if errors:
        print(f"Skipped: {len(errors)} track(s)", file=sys.stderr)


if __name__ == "__main__":
    main()
