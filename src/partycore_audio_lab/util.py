from __future__ import annotations

import re
from pathlib import Path


SUPPORTED_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".aif", ".m4a"}


def slugify(value: str) -> str:
    """[^a-zA-Z0-9]+"""
    slug = re.sub("[^a-zA-Z0-9]+", "_", value.strip().lower())
    slug = re.sub("_+", "_", slug).strip("_")
    return slug or "track"


def track_title(path: Path) -> str:
    """_"""
    stem = path.stem.replace("_", " ").replace("-", " ")
    stem = re.sub("\\s+", " ", stem).strip()
    if stem:
        return stem.title()
    return "Untitled Track"


def format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:02d}:{rest:05.2f}"


def iter_audio_files(root: Path) -> list[Path]:
    if root.is_file():
        if root.suffix.lower() in SUPPORTED_AUDIO_EXTS:
            return [root]
        return []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_AUDIO_EXTS)
