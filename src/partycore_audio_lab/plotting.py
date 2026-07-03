from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pandas as pd

from .features import AudioData


def write_plots(
    audio: AudioData,
    features: pd.DataFrame,
    similarity: np.ndarray,
    outdir: Path,
    slug: str,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(outdir / ".matplotlib-cache"))

    import librosa
    import librosa.display
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = np.linspace(0.0, audio.duration_sec, num=len(audio.y))

    plt.figure(figsize=(13, 4))
    plt.plot(times, audio.y, linewidth=0.4, alpha=0.8)
    plt.plot(
        features["start_sec"],
        features["intensity_01"] * max(np.max(np.abs(audio.y)), 1e-09),
        label="intensity",
    )
    plt.title(f"{audio.path.stem}: waveform and intensity proxy")
    plt.xlabel("time (s)")
    plt.tight_layout()
    plt.savefig(outdir / f"{slug}_overview.png", dpi=150)
    plt.close()

    mel = librosa.feature.melspectrogram(y=audio.y, sr=audio.sr, n_mels=96)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    plt.figure(figsize=(13, 5))
    librosa.display.specshow(mel_db, sr=audio.sr, x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.title(f"{audio.path.stem}: mel spectrogram")
    plt.tight_layout()
    plt.savefig(outdir / f"{slug}_mel_spectrogram.png", dpi=150)
    plt.close()

    plt.figure(figsize=(13, 6))
    for col in ("intensity_01", "rhythm_density_01", "noise_glitch_01", "melody_focus_01"):
        plt.plot(features["start_sec"], features[col], label=col.replace("_01", ""))
    plt.ylim(-0.05, 1.05)
    plt.title(f"{audio.path.stem}: interpretable feature curves")
    plt.xlabel("time (s)")
    plt.ylabel("0-1 within track")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"{slug}_feature_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 6))
    plt.imshow(similarity, origin="lower", aspect="auto", vmin=-1, vmax=1)
    plt.colorbar(label="cosine similarity")
    plt.title(f"{audio.path.stem}: material/style self-similarity")
    plt.xlabel("analysis window")
    plt.ylabel("analysis window")
    plt.tight_layout()
    plt.savefig(outdir / f"{slug}_self_similarity.png", dpi=150)
    plt.close()
