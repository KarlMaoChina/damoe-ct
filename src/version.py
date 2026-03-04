from __future__ import annotations

from pathlib import Path


def _repo_root() -> Path:
    # src/version.py -> src/ -> repo root
    return Path(__file__).resolve().parents[1]


def get_version() -> str:
    """
    Return the repository version string.

    Source of truth is the root `VERSION` file, typically updated via git-derived
    info (commit count + short SHA). Falls back to a git describe when possible.
    """
    root = _repo_root()
    version_file = root / "VERSION"
    if version_file.exists():
        v = version_file.read_text(encoding="utf-8").strip()
        if v:
            return v

    # Fallback: attempt to use git describe (best effort)
    try:
        import subprocess

        out = subprocess.check_output(
            ["git", "describe", "--tags", "--always", "--dirty"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "0.0.0"
    except Exception:
        return "0.0.0"


__version__ = get_version()

