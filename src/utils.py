"""
Shared helper functions for the Document Summariser Prototype.
Keeps setup simple: random seeds, device detection, memory tracking, and version logging.
"""

import json
import os
import platform
import random
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import psutil
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds so results are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use GPU if available (e.g. in Google Colab), otherwise use CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_memory_mb() -> float:
    """Return current process memory usage (RSS) in megabytes using psutil."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def record_environment(output_path: str = "outputs/environment.json") -> dict:
    """Save Python, hardware, and package versions to a JSON file."""
    packages = [
        "datasets",
        "transformers",
        "torch",
        "psutil",
        "rouge-score",
        "nltk",
        "scikit-learn",
        "networkx",
        "numpy",
        "pandas",
        "streamlit",
        "sentencepiece",
        "protobuf",
    ]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not installed"

    info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "device": str(get_device()),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "packages": versions,
    }

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info
