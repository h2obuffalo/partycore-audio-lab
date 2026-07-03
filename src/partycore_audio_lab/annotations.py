from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def merge_human_labels(
    timeline_path: str | Path,
    annotation_csv: str | Path,
    out_path: str | Path | None = None,
) -> Path:
    """ """
    timeline_file = Path(timeline_path)
    annotation_file = Path(annotation_csv)
    data = json.loads(timeline_file.read_text())
    annotations = pd.read_csv(annotation_file).fillna("")

    for segment in data.get("segments", []):
        start = float(segment["start_sec"])
        end = float(segment["end_sec"])
        overlap = annotations[
            (annotations["start_sec"].astype(float) < end)
            & (annotations["end_sec"].astype(float) > start)
        ]
        if overlap.empty:
            continue
        row = overlap.iloc[0]
        human = {
            "material_id": row.get("material_id", ""),
            "style_state": row.get("style_state", ""),
            "human_label": row.get("human_label", ""),
            "gameplay_use": row.get("gameplay_use", ""),
            "notes": row.get("notes", ""),
        }
        segment["human"] = {k: str(v) for k, v in human.items() if str(v).strip()}
        if human.get("material_id"):
            segment["material_id"] = str(human["material_id"])
        if human.get("style_state"):
            segment["style_state"] = str(human["style_state"])
        segment["human_check_needed"] = False

    target = Path(out_path) if out_path else timeline_file.with_name(timeline_file.stem + "_human.json")
    target.write_text(json.dumps(data, indent=2) + "\n")
    return target
