from __future__ import annotations

import numpy as np
import pandas as pd


def assign_material_ids(df: pd.DataFrame, similarity_threshold: float = 0.82) -> pd.Series:
    """intensity_01"""
    feature_cols = [
        "intensity_01",
        "rhythm_density_01",
        "noise_glitch_01",
        "melody_focus_01",
        "percussive_focus_01",
        "material_similarity_score_01",
    ]
    x = df[feature_cols].to_numpy(dtype=float)
    ids = []
    prototypes = []
    for row in x:
        if not prototypes:
            prototypes.append(row.copy())
            ids.append("pattern_A")
            continue
        prototype_array = np.vstack(prototypes)
        numerator = prototype_array @ row
        denom = np.linalg.norm(prototype_array, axis=1) * np.linalg.norm(row) + 1e-12
        sims = numerator / denom
        best = int(np.argmax(sims))
        if sims[best] >= similarity_threshold:
            ids.append(f"pattern_{chr(ord('A') + best)}")
            prototypes[best] = 0.8 * prototypes[best] + 0.2 * row
        else:
            prototypes.append(row.copy())
            ids.append(f"pattern_{chr(ord('A') + len(prototypes) - 1)}")
    return pd.Series(ids, index=df.index)
