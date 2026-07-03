from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .features import (
    KICK_DENSITY_FAST_THRESHOLD,
    KICK_DENSITY_SPARSE_THRESHOLD,
    KICK_DOMINANT_RATIO_THRESHOLD,
    KICK_REGULARITY_HIGH_THRESHOLD,
)
from .util import format_time


def partycore_hint(row: pd.Series) -> str:
    """rhythm_density_01"""
    if row["rhythm_density_01"] > 0.68 and row["noise_glitch_01"] > 0.58:
        return "machine cue: visual corruption, input pressure, dense scoring pulse"
    if row["melody_focus_01"] > 0.55 and row["intensity_01"] < 0.55:
        return "human cue candidate: establish or return motif with lower gameplay pressure"
    if row["intensity_01"] > 0.7:
        return "machine cue: impact, screen shake, high-pressure scoring pulse"
    if row["style_change_score_01"] > 0.62:
        return "human ear-check: candidate rule, role, or scene transition"
    return "machine cue: maintain current pattern skin"


def label_machine(row: pd.Series) -> str:
    """style_state"""
    style = str(row["style_state"]).replace(" + ", "_").replace("/", "_").replace("-", "_")
    material = str(row["material_id"]).lower()
    return f"{material}_{style}"


def kick_pattern_hint(row: pd.Series) -> str:
    """EXTERNAL - UNVERIFIED percussion pattern heuristic."""
    kick_density = float(row.get("kick_density", 0.0))
    kick_regularity = float(row.get("kick_regularity", 0.0))
    if kick_density < KICK_DENSITY_SPARSE_THRESHOLD:
        return "sparse"
    if (
        kick_density >= KICK_DENSITY_FAST_THRESHOLD
        and kick_regularity >= KICK_REGULARITY_HIGH_THRESHOLD
    ):
        return "four_on_floor_fast"
    if kick_density >= KICK_DENSITY_FAST_THRESHOLD:
        return "rolling_gabba"
    return "broken"


def percussion_block(row: pd.Series) -> dict[str, object]:
    """EXTERNAL - UNVERIFIED machine heuristic; requires human ear-check."""
    kick_density = float(row.get("kick_density", 0.0))
    kick_regularity = float(row.get("kick_regularity", 0.0))
    kick_ratio = float(row.get("kick_to_total_onset_ratio", 0.0))
    return {
        "status": "EXTERNAL - UNVERIFIED",
        "kick_density": round(kick_density, 4),
        "kick_regularity": round(kick_regularity, 4),
        "kick_dominant": bool(kick_ratio >= KICK_DOMINANT_RATIO_THRESHOLD),
        "snare_density": round(float(row.get("snare_density", 0.0)), 4),
        "hat_density": round(float(row.get("hat_density", 0.0)), 4),
        "kick_pattern_hint": kick_pattern_hint(row),
    }


def export_timeline(
    track_title: str,
    source_file: Path,
    duration_sec: float,
    segments: pd.DataFrame,
    output_path: Path,
) -> dict[str, object]:
    items = []
    for _, row in segments.iterrows():
        confidence = 1.0 - min(
            1.0,
            0.55 * float(row["style_change_score_01"])
            + 0.45 * (1.0 - float(row["material_similarity_score_01"])),
        )
        items.append(
            {
                "start_sec": round(float(row["start_sec"]), 3),
                "end_sec": round(float(row["end_sec"]), 3),
                "start": format_time(float(row["start_sec"])),
                "end": format_time(float(row["end_sec"])),
                "label_machine": label_machine(row),
                "material_id": str(row["material_id"]),
                "style_state": str(row["style_state"]),
                "intensity_01": round(float(row["intensity_01"]), 4),
                "rhythm_density_01": round(float(row["rhythm_density_01"]), 4),
                "noise_glitch_01": round(float(row["noise_glitch_01"]), 4),
                "melody_focus_01": round(float(row["melody_focus_01"]), 4),
                "percussive_focus_01": round(float(row["percussive_focus_01"]), 4),
                "style_change_score_01": round(float(row["style_change_score_01"]), 4),
                "material_similarity_score_01": round(float(row["material_similarity_score_01"]), 4),
                "confidence_01": round(max(0.0, min(1.0, confidence)), 4),
                "human_check_needed": bool(row["human_check_needed"]),
                "partycore_hint": partycore_hint(row),
                "percussion": percussion_block(row),
            }
        )

    data = {
        "track": track_title,
        "source_file": source_file.name,
        "duration_sec": round(float(duration_sec), 3),
        "interpretation_status": "EXTERNAL - UNVERIFIED machine proxy; requires human ear-check",
        "segments": items,
    }
    output_path.write_text(json.dumps(data, indent=2) + "\n")
    return data


def write_annotation_template(track_title: str, segments: pd.DataFrame, output_path: Path) -> None:
    """track"""
    rows = []
    for _, row in segments.iterrows():
        rows.append(
            {
                "track": track_title,
                "start_sec": round(float(row["start_sec"]), 3),
                "end_sec": round(float(row["end_sec"]), 3),
                "material_id": row["material_id"],
                "style_state": row["style_state"],
                "human_label": "",
                "gameplay_use": "",
                "notes": "",
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False)
