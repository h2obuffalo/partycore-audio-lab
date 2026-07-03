from __future__ import annotations

import pandas as pd


SUMMARY_COLS = [
    "intensity_01",
    "rhythm_density_01",
    "noise_glitch_01",
    "melody_focus_01",
    "percussive_focus_01",
    "style_change_score_01",
    "material_similarity_score_01",
    "onset_rate",
    "kick_density",
    "snare_density",
    "hat_density",
    "kick_regularity",
    "kick_to_total_onset_ratio",
]


def segment_windows(df: pd.DataFrame, min_segment_sec: float = 6.0) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    change_cutoff = max(0.55, float(df["style_change_score_01"].quantile(0.82)))
    segment_ids = [0]
    current = 0
    for i in range(1, len(df)):
        label_changed = df.iloc[i]["style_state"] != df.iloc[i - 1]["style_state"]
        material_changed = df.iloc[i]["material_id"] != df.iloc[i - 1]["material_id"]
        novelty = df.iloc[i]["style_change_score_01"] >= change_cutoff
        if label_changed or (novelty and material_changed):
            current += 1
        segment_ids.append(current)

    working = df.copy()
    working["_segment"] = segment_ids
    segments = _summarize_segments(working)
    return _normalize_boundaries(_merge_short_segments(segments, min_segment_sec=min_segment_sec))


def _summarize_segments(df: pd.DataFrame) -> pd.DataFrame:
    """_segment"""
    rows = []
    for _, group in df.groupby("_segment", sort=True):
        row = {
            "start_sec": float(group["start_sec"].iloc[0]),
            "end_sec": float(group["end_sec"].iloc[-1]),
            "windows": int(len(group)),
            "style_state": str(group["style_state"].mode().iloc[0]),
            "material_id": str(group["material_id"].mode().iloc[0]),
            "human_check_needed": bool(
                group["style_change_score_01"].max() > 0.65
                or group["material_similarity_score_01"].mean() < 0.35
            ),
        }
        for col in SUMMARY_COLS:
            row[col] = float(group[col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _merge_short_segments(segments: pd.DataFrame, min_segment_sec: float) -> pd.DataFrame:
    if segments.empty or len(segments) == 1:
        return segments

    rows = segments.to_dict("records")
    merged = []
    for row in rows:
        duration = float(row["end_sec"]) - float(row["start_sec"])
        if merged and duration < min_segment_sec:
            prev = merged[-1]
            prev_duration = float(prev["end_sec"]) - float(prev["start_sec"])
            total = prev_duration + duration
            for col in SUMMARY_COLS:
                prev[col] = (
                    float(prev[col]) * prev_duration + float(row[col]) * duration
                ) / max(total, 1e-09)
            prev["end_sec"] = row["end_sec"]
            prev["windows"] = int(prev["windows"]) + int(row["windows"])
            prev["human_check_needed"] = bool(prev["human_check_needed"] or row["human_check_needed"])
            if float(row["style_change_score_01"]) > float(prev["style_change_score_01"]):
                prev["style_state"] = row["style_state"]
            continue
        merged.append(row.copy())
    return pd.DataFrame(merged)


def _normalize_boundaries(segments: pd.DataFrame) -> pd.DataFrame:
    if segments.empty or len(segments) == 1:
        return segments

    out = segments.copy()
    for i in range(len(out) - 1):
        next_start = float(out.iloc[i + 1]["start_sec"])
        out.iat[i, out.columns.get_loc("end_sec")] = next_start
    return out
