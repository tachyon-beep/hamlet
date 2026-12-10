"""Who may reach the live viewer: the interface it listens on and the browser origins CORS allows.

The viewer listens on loopback and allows only the frontend dev server's localhost origins.
A launcher widens either only when its operator says so explicitly (``--host``, ``--allow-origin``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

LOOPBACK_HOST = "127.0.0.1"
# Browser origins of the Vue dev server (frontend/vite.config.js).
FRONTEND_DEV_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")
_ORIGIN = re.compile(r"https?://[^/\s]+")


def viewer_origins(extra_origins: Sequence[str]) -> tuple[str, ...]:
    """The CORS allow-list: the frontend dev server's localhost origins plus each explicit extra origin."""
    for origin in extra_origins:
        if _ORIGIN.fullmatch(origin) is None:
            raise ValueError(f"Allowed origin {origin!r} must be an explicit scheme://host[:port] origin, with no path or wildcard.")
    return tuple(dict.fromkeys((*FRONTEND_DEV_ORIGINS, *extra_origins)))
