from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


KICK_BAND_HZ = (20.0, 150.0)
SNARE_BAND_HZ = (150.0, 2500.0)
HAT_BAND_HZ = (6000.0, float("inf"))
PERCUSSION_STFT_N_FFT = 2048
PERCUSSION_FLUX_PEAK_DELTA = 0.08
PERCUSSION_FLUX_PEAK_WAIT_FRAMES = 1
PERCUSSION_ONSET_MERGE_SEC = 0.08
PERCUSSION_DOMINANT_FLUX_RATIO = 0.35
PERCUSSION_SIMULTANEOUS_FLUX_RATIO = 0.55
SNARE_NOISE_FLATNESS_THRESHOLD = 0.08
SNARE_NOISE_ZCR_THRESHOLD = 0.08
KICK_DOMINANT_RATIO_THRESHOLD = 0.55
KICK_DENSITY_SPARSE_THRESHOLD = 0.5
KICK_DENSITY_FAST_THRESHOLD = 2.8
KICK_REGULARITY_HIGH_THRESHOLD = 0.72


@dataclass(frozen=True)
class AudioData:
    path: Path
    y: np.ndarray
    sr: int
    duration_sec: float


def load_audio(path: str | Path, sr: int = 22050) -> AudioData:
    import librosa

    audio_path = Path(path)
    y, loaded_sr = librosa.load(audio_path, sr=sr, mono=True)
    duration = float(librosa.get_duration(y=y, sr=loaded_sr))
    return AudioData(path=audio_path, y=y, sr=loaded_sr, duration_sec=duration)


def _minmax(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    lo = np.nanmin(arr)
    hi = np.nanmax(arr)
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


def _cosine_similarity_matrix(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    xn = x / norm
    return np.clip(xn @ xn.T, -1.0, 1.0)


def _tonal_focus(chroma_window: np.ndarray) -> float:
    chroma_mean = chroma_window.mean(axis=1)
    probs = chroma_mean / (chroma_mean.sum() + 1e-12)
    entropy = -(probs * np.log2(probs + 1e-12)).sum() / math.log2(12)
    return float(1.0 - entropy)


def _positive_flux(magnitude: np.ndarray, band_mask: np.ndarray) -> np.ndarray:
    if not np.any(band_mask):
        return np.zeros(magnitude.shape[1], dtype=float)
    band_energy = np.log1p(magnitude[band_mask].mean(axis=0))
    return np.maximum(np.diff(band_energy, prepend=band_energy[0]), 0.0)


def _normalise_flux(flux: np.ndarray) -> np.ndarray:
    scale = np.percentile(flux, 95) + 1e-12
    return np.clip(flux / scale, 0.0, 1.0)


def _peak_times(librosa, envelope: np.ndarray, sr: int, frame_hop: int) -> np.ndarray:
    if len(envelope) == 0 or float(np.max(envelope)) <= 1e-12:
        return np.array([], dtype=float)
    frames = librosa.onset.onset_detect(
        onset_envelope=envelope,
        sr=sr,
        hop_length=frame_hop,
        backtrack=False,
        delta=PERCUSSION_FLUX_PEAK_DELTA,
        wait=PERCUSSION_FLUX_PEAK_WAIT_FRAMES,
    )
    return librosa.frames_to_time(frames, sr=sr, hop_length=frame_hop)


def _frame_value(values: np.ndarray, frame: int) -> float:
    if len(values) == 0:
        return 0.0
    idx = int(np.clip(frame, 0, len(values) - 1))
    return float(values[idx])


def _merge_close_onsets(times: list[float]) -> np.ndarray:
    if not times:
        return np.array([], dtype=float)
    merged = [float(times[0])]
    for time_sec in sorted(float(time) for time in times[1:]):
        if time_sec - merged[-1] >= PERCUSSION_ONSET_MERGE_SEC:
            merged.append(time_sec)
    return np.asarray(merged, dtype=float)


def _classify_percussion_onsets(
    librosa,
    percussive: np.ndarray,
    sr: int,
    frame_hop: int,
    flatness: np.ndarray,
    zcr: np.ndarray,
) -> dict[str, np.ndarray]:
    stft = librosa.stft(
        percussive,
        n_fft=PERCUSSION_STFT_N_FFT,
        hop_length=frame_hop,
        center=True,
    )
    magnitude = np.abs(stft)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=PERCUSSION_STFT_N_FFT)
    nyquist = sr / 2.0
    bands = {
        "kick": KICK_BAND_HZ,
        "snare": SNARE_BAND_HZ,
        "hat": (HAT_BAND_HZ[0], min(HAT_BAND_HZ[1], nyquist)),
    }
    raw_flux = {
        name: _positive_flux(magnitude, (freqs >= lo) & (freqs < hi))
        for name, (lo, hi) in bands.items()
    }
    flux = {name: _normalise_flux(values) for name, values in raw_flux.items()}

    candidate_times = np.unique(
        np.round(
            np.concatenate(
                [
                    _peak_times(librosa, flux["kick"], sr, frame_hop),
                    _peak_times(librosa, flux["snare"], sr, frame_hop),
                    _peak_times(librosa, flux["hat"], sr, frame_hop),
                ]
            ),
            decimals=6,
        )
    )
    classified: dict[str, list[float]] = {"kick": [], "snare": [], "hat": []}

    for time_sec in candidate_times:
        frame = int(round(float(time_sec) * sr / frame_hop))
        band_values = {name: _frame_value(values, frame) for name, values in raw_flux.items()}
        band_flux_01 = {name: _frame_value(values, frame) for name, values in flux.items()}
        dominant = max(band_values.values())
        if dominant <= 1e-12:
            continue

        if (
            band_values["kick"] >= PERCUSSION_SIMULTANEOUS_FLUX_RATIO * dominant
            and band_values["hat"] >= PERCUSSION_SIMULTANEOUS_FLUX_RATIO * dominant
            and band_flux_01["kick"] >= PERCUSSION_DOMINANT_FLUX_RATIO
            and band_flux_01["hat"] >= PERCUSSION_DOMINANT_FLUX_RATIO
        ):
            classified["kick"].append(float(time_sec))
            classified["hat"].append(float(time_sec))
            continue

        name = max(band_values, key=band_values.get)
        if band_flux_01[name] < PERCUSSION_DOMINANT_FLUX_RATIO:
            continue
        if name == "snare":
            flat = _frame_value(flatness, frame)
            crossings = _frame_value(zcr, frame)
            if flat < SNARE_NOISE_FLATNESS_THRESHOLD or crossings < SNARE_NOISE_ZCR_THRESHOLD:
                continue
        classified[name].append(float(time_sec))

    return {name: _merge_close_onsets(times) for name, times in classified.items()}


def _kick_regularity(kick_times: np.ndarray) -> float:
    if len(kick_times) < 3:
        return 0.0
    intervals = np.diff(np.sort(kick_times))
    mean_interval = float(intervals.mean())
    if mean_interval <= 1e-12:
        return 0.0
    coefficient_of_variation = float(intervals.std() / mean_interval)
    return float(np.clip(1.0 - coefficient_of_variation, 0.0, 1.0))


def _percussion_window_features(
    classified_onsets: dict[str, np.ndarray],
    onset_times: np.ndarray,
    start: float,
    end: float,
) -> dict[str, float]:
    duration = max(end - start, 1e-09)
    counts = {
        name: int(((times >= start) & (times < end)).sum())
        for name, times in classified_onsets.items()
    }
    kick_times = classified_onsets["kick"]
    kick_window = kick_times[(kick_times >= start) & (kick_times < end)]
    total_onsets = int(((onset_times >= start) & (onset_times < end)).sum())
    total_onsets = max(total_onsets, counts["kick"] + counts["snare"] + counts["hat"])
    return {
        "kick_density": float(counts["kick"] / duration),
        "snare_density": float(counts["snare"] / duration),
        "hat_density": float(counts["hat"] / duration),
        "kick_regularity": _kick_regularity(kick_window),
        "kick_to_total_onset_ratio": float(counts["kick"] / max(total_onsets, 1)),
    }


def compute_window_features(
    audio: AudioData,
    window_sec: float = 4.0,
    hop_sec: float = 2.0,
    frame_hop: int = 1024,
) -> tuple[pd.DataFrame, np.ndarray]:
    import librosa

    y = audio.y
    sr = audio.sr
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=frame_hop)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=frame_hop)[0]
    flatness = librosa.feature.spectral_flatness(y=y, hop_length=frame_hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=frame_hop)[0]
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=frame_hop)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=frame_hop,
        backtrack=False,
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=frame_hop)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=frame_hop)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=frame_hop)
    harmonic, percussive = librosa.effects.hpss(y)
    harmonic_rms = librosa.feature.rms(y=harmonic, frame_length=2048, hop_length=frame_hop)[0]
    percussive_rms = librosa.feature.rms(y=percussive, frame_length=2048, hop_length=frame_hop)[0]
    percussion_onsets = _classify_percussion_onsets(
        librosa,
        percussive,
        sr,
        frame_hop,
        flatness,
        zcr,
    )

    frame_count = min(
        len(rms),
        len(centroid),
        len(flatness),
        len(zcr),
        len(onset_env),
        chroma.shape[1],
        mfcc.shape[1],
        len(harmonic_rms),
        len(percussive_rms),
    )
    frame_times = librosa.frames_to_time(np.arange(frame_count), sr=sr, hop_length=frame_hop)

    rows = []
    embeddings = []
    last_start = max(0.0, audio.duration_sec - min(window_sec, audio.duration_sec))
    starts = np.arange(0.0, last_start + 1e-09, hop_sec)
    if len(starts) == 0:
        starts = np.array([0.0])

    for start in starts:
        end = min(audio.duration_sec, start + window_sec)
        idx = np.where((frame_times >= start) & (frame_times < end))[0]
        if len(idx) < 3:
            continue

        harmonic_mean = float(harmonic_rms[idx].mean())
        percussive_mean = float(percussive_rms[idx].mean())
        total = harmonic_mean + percussive_mean + 1e-12
        onset_rate = float(((onset_times >= start) & (onset_times < end)).sum() / max(end - start, 1e-09))
        chroma_window = chroma[:, :frame_count][:, idx]
        mfcc_window = mfcc[:, :frame_count][:, idx]

        row = {
            "start_sec": float(start),
            "end_sec": float(end),
            "rms": float(rms[idx].mean()),
            "onset_rate": onset_rate,
            "onset_strength": float(onset_env[idx].mean()),
            "spectral_centroid": float(centroid[idx].mean()),
            "spectral_flatness": float(flatness[idx].mean()),
            "zero_crossing_rate": float(zcr[idx].mean()),
            "percussive_ratio": float(percussive_mean / total),
            "harmonic_ratio": float(harmonic_mean / total),
            "tonal_focus": _tonal_focus(chroma_window),
        }
        row.update(_percussion_window_features(percussion_onsets, onset_times, float(start), float(end)))
        rows.append(row)
        embeddings.append(
            np.concatenate(
                [
                    mfcc_window.mean(axis=1),
                    chroma_window.mean(axis=1),
                ]
            )
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No analysis windows could be created for {audio.path}")

    base_cols = [
        "rms",
        "onset_rate",
        "onset_strength",
        "spectral_centroid",
        "spectral_flatness",
        "zero_crossing_rate",
        "percussive_ratio",
        "harmonic_ratio",
        "tonal_focus",
    ]
    for col in base_cols:
        df[f"{col}_01"] = _minmax(df[col].to_numpy())

    df["intensity_01"] = (
        0.4 * df["rms_01"] + 0.35 * df["onset_rate_01"] + 0.25 * df["onset_strength_01"]
    ).clip(0.0, 1.0)
    df["rhythm_density_01"] = (
        0.65 * df["onset_rate_01"] + 0.35 * df["percussive_ratio_01"]
    ).clip(0.0, 1.0)
    df["noise_glitch_01"] = (
        0.45 * df["spectral_flatness_01"]
        + 0.3 * df["zero_crossing_rate_01"]
        + 0.25 * df["spectral_centroid_01"]
    ).clip(0.0, 1.0)
    df["melody_focus_01"] = (df["tonal_focus_01"] * (1.0 - 0.35 * df["noise_glitch_01"])).clip(0.0, 1.0)
    df["percussive_focus_01"] = df["percussive_ratio_01"].clip(0.0, 1.0)

    embedding_array = np.asarray(embeddings, dtype=float)
    semantic = df[
        [
            "intensity_01",
            "rhythm_density_01",
            "noise_glitch_01",
            "melody_focus_01",
            "percussive_focus_01",
        ]
    ].to_numpy()
    combined = np.concatenate([embedding_array, semantic], axis=1)
    similarity = _cosine_similarity_matrix(combined)

    adjacent_distance = np.zeros(len(df), dtype=float)
    if len(df) > 1:
        adjacent_distance[1:] = 1.0 - np.diag(similarity, k=-1)
    df["style_change_score_01"] = _minmax(adjacent_distance)

    previous_similarity = np.zeros(len(df), dtype=float)
    for i in range(len(df)):
        if i == 0:
            previous_similarity[i] = 0.0
            continue
        previous_similarity[i] = float(np.max(similarity[i, :i]))
    df["material_similarity_score_01"] = _minmax(previous_similarity)
    return df, similarity


def style_label(row: pd.Series) -> str:
    """rhythm_density_01"""
    parts = []
    if row["rhythm_density_01"] > 0.66:
        parts.append("dense breaks")
    elif row["rhythm_density_01"] > 0.38:
        parts.append("active rhythm")
    else:
        parts.append("open/low-density")

    if row["noise_glitch_01"] > 0.62:
        parts.append("glitch/noise-bright")
    elif row["melody_focus_01"] > 0.5:
        parts.append("melody-forward")

    if row["intensity_01"] > 0.66:
        parts.append("high pressure")
    elif row["intensity_01"] < 0.33:
        parts.append("low pressure")
    return " + ".join(parts)


def add_style_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["style_state"] = out.apply(style_label, axis=1)
    return out
