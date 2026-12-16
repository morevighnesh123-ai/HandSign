"""Resource and model path resolution for development and PyInstaller sidecar runs."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def get_app_root() -> Path:
    """Return the HandSign root directory across source, frozen onedir, and frozen onefile runs."""
    env_root = os.environ.get("HANDSIGN_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def resource_path(*parts: str | Path) -> Path:
    """Resolve a bundled resource relative to the active HandSign application root."""
    rel = [str(p) for p in parts]
    root_candidate = get_app_root().joinpath(*rel)
    if getattr(sys, "frozen", False) and not root_candidate.exists():
        exe_candidate = Path(sys.executable).resolve().parent.joinpath(*rel)
        if exe_candidate.exists():
            return exe_candidate
    return root_candidate


def model_path(*parts: str | Path) -> Path:
    """Resolve a file or directory under `model/`, honoring optional HANDSIGN_MODELS_DIR."""
    override_models = os.environ.get("HANDSIGN_MODELS_DIR", "").strip()
    rel = [str(p) for p in parts]
    if override_models:
        return Path(override_models).resolve().joinpath(*rel)
    return resource_path("model", *rel)
