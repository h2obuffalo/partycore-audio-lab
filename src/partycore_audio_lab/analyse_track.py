from __future__ import annotations

from pathlib import Path

from .export_partycore_timeline import export_timeline, write_annotation_template
from .features import add_style_labels, compute_window_features, load_audio
from .plotting import write_plots
from .segmentation import segment_windows
from .similarity import assign_material_ids
from .util import slugify, track_title


def analyse_track(
    audio_file: str | Path,
    out_root: str | Path = "outputs",
    window_sec: float = 4.0,
    hop_sec: float = 2.0,
    sr: int = 22050,
    make_plots: bool = True,
) -> Path:
    audio = load_audio(audio_file, sr=sr)

    features, similarity = compute_window_features(
        audio, window_sec=window_sec, hop_sec=hop_sec
    )
    features = add_style_labels(features)
    features["material_id"] = assign_material_ids(features)

    segments = segment_windows(features)

    slug = slugify(audio.path.stem)
    title = track_title(audio.path)
    outdir = Path(out_root) / slug
    outdir.mkdir(parents=True, exist_ok=True)

    features.to_csv(outdir / f"{slug}_window_features.csv", index=False)
    segments.to_csv(outdir / f"{slug}_segments.csv", index=False)

    timeline_path = outdir / f"{slug}_timeline.json"
    export_timeline(title, audio.path, audio.duration_sec, segments, timeline_path)
    write_annotation_template(
        title, segments, outdir / f"{slug}_annotation_template.csv"
    )

    if make_plots:
        write_plots(audio, features, similarity, outdir, slug)

    return timeline_path
