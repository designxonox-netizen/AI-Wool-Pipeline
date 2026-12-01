"""Consolă `rich` sigură pe Windows (diacritice pe console cu cp1252/cp852)."""

from __future__ import annotations

import sys

from rich.console import Console


def make_console() -> Console:
    """Returnează o consolă care nu cade la caractere românești (ă, ș, ț)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
    # legacy_windows=False: secvențe ANSI (Windows 10+), nu API-ul vechi care cere cp1252.
    return Console(legacy_windows=False)
