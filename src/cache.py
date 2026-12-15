"""
Simple disk-based summary cache keyed on (text, model_name, settings).
Reusable in Phase 6 (benchmarking) and Phase 7 (Streamlit app.py).
"""

import hashlib
import json
from pathlib import Path


def make_cache_key(
    text: str,
    model_name: str,
    min_length: int,
    max_length: int,
    num_beams: int,
    chunk_overlap: int = 0,
    strategy: str = "direct",
) -> str:
    """Create a deterministic SHA-256 hash key from text, model, and settings."""
    payload = json.dumps(
        {
            "text": text,
            "model_name": model_name,
            "min_length": min_length,
            "max_length": max_length,
            "num_beams": num_beams,
            "chunk_overlap": chunk_overlap,
            "strategy": strategy,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SummaryCache:
    """Stores and retrieves cached summaries as JSON files in `cache_dir`."""

    def __init__(self, cache_dir: str = "outputs/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict | None:
        """Return cached result dict if present, otherwise None."""
        path = self._path_for(key)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def set(self, key: str, value: dict) -> None:
        """Save result dict to disk under `key`."""
        path = self._path_for(key)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, ensure_ascii=False)
