from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from partycore_audio_lab.export_partycore_timeline import export_timeline
from partycore_audio_lab.features import AudioData, compute_window_features


SR = 22050
DURATION_SEC = 8.0


def _decaying_sine_train(frequency: float, length_sec: float, decay: float) -> np.ndarray:
    y = np.zeros(int(SR * DURATION_SEC), dtype=float)
    for onset_sec in np.arange(0.5, DURATION_SEC, 0.5):
        start = int(onset_sec * SR)
        length = int(length_sec * SR)
        t = np.arange(length) / SR
        y[start : start + length] += 0.8 * np.sin(2 * np.pi * frequency * t) * np.exp(-t * decay)
    return y


def test_kick_band_click_train_has_density_and_regularity() -> None:
    audio = AudioData(
        path=Path("synthetic_kick.wav"),
        y=_decaying_sine_train(70.0, 0.12, 35.0),
        sr=SR,
        duration_sec=DURATION_SEC,
    )

    features, _ = compute_window_features(audio, window_sec=4.0, hop_sec=2.0, frame_hop=512)

    assert {"kick_density", "snare_density", "hat_density", "kick_regularity"}.issubset(features.columns)
    assert features["kick_density"].iloc[:2].min() >= 1.75
    assert features["kick_regularity"].iloc[:2].min() >= 0.9
    assert features["hat_density"].max() == 0.0


def test_high_band_click_train_lands_in_hat_not_kick() -> None:
    audio = AudioData(
        path=Path("synthetic_hat.wav"),
        y=_decaying_sine_train(8000.0, 0.015, 300.0),
        sr=SR,
        duration_sec=DURATION_SEC,
    )

    features, _ = compute_window_features(audio, window_sec=4.0, hop_sec=2.0, frame_hop=512)

    assert features["hat_density"].iloc[:2].min() >= 1.75
    assert features["kick_density"].max() == 0.0


def test_timeline_json_contains_deterministic_percussion_block(tmp_path: Path) -> None:
    segments = pd.DataFrame(
        [
            {
                "start_sec": 0.0,
                "end_sec": 4.0,
                "material_id": "pattern_A",
                "style_state": "dense breaks + high pressure",
                "intensity_01": 0.8,
                "rhythm_density_01": 0.9,
                "noise_glitch_01": 0.2,
                "melody_focus_01": 0.1,
                "percussive_focus_01": 0.95,
                "style_change_score_01": 0.1,
                "material_similarity_score_01": 0.9,
                "human_check_needed": False,
                "kick_density": 3.2,
                "kick_regularity": 0.92,
                "kick_to_total_onset_ratio": 0.7,
                "snare_density": 0.5,
                "hat_density": 1.0,
            }
        ]
    )
    output_path = tmp_path / "timeline.json"

    data = export_timeline(
        "Synthetic Track",
        Path("synthetic.wav"),
        4.0,
        segments,
        output_path,
    )
    loaded = json.loads(output_path.read_text())

    assert data == loaded
    json.dumps(loaded, sort_keys=True)
    percussion = loaded["segments"][0]["percussion"]
    assert set(percussion) == {
        "status",
        "kick_density",
        "kick_regularity",
        "kick_dominant",
        "snare_density",
        "hat_density",
        "kick_pattern_hint",
    }
    assert percussion["status"] == "EXTERNAL - UNVERIFIED"
    assert percussion["kick_dominant"] is True
    assert percussion["kick_pattern_hint"] == "four_on_floor_fast"
