"""Locate the Chapter 3 root so scripts can run from any directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def R(name):
    """Resolve a path written relative to the Chapter 3 root."""
    return ROOT / name
