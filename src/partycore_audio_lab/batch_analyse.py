from __future__ import annotations

from pathlib import Path

from .analyse_track import analyse_track
from .util import iter_audio_files


def batch_analyse(
    audio_root: str | Path,
    out_root: str | Path = "outputs",
    window_sec: float = 4.0,
    hop_sec: float = 2.0,
    sr: int = 22050,
    make_plots: bool = True,
) -> list[Path]:
    paths = iter_audio_files(Path(audio_root))
    if not paths:
        raise FileNotFoundError(f"No supported audio files found under {audio_root}")
    outputs = []
    for path in paths:
        outputs.append(
            analyse_track(
                path,
                out_root=out_root,
                window_sec=window_sec,
                hop_sec=hop_sec,
                sr=sr,
                make_plots=make_plots,
            )
        )
    return outputs
