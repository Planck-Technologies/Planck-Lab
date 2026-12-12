"""
Local test-account configuration for the Planck Lab benchmarks.

The API key used here belongs to a throwaway account created on a LOCAL
dev server (http://localhost:3000) purely for this benchmark session —
it is never a production credential and is not committed to the repo in
plaintext. Set it as an environment variable before running the notebooks:

    # Windows PowerShell
    $env:PLANCK_API_KEY = "pk_..."
    $env:PLANCK_BASE_URL = "http://localhost:3000"   # default

Or create a local, gitignored `.env` file (see `.env.example`).
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv  # type: ignore
    _ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
    # An empty-but-set env var (e.g. os.environ.setdefault(..., "")) must not
    # block the local .env from providing the key.
    if not os.environ.get("PLANCK_API_KEY"):
        load_dotenv(dotenv_path=_ENV_FILE, override=True)
except ImportError:
    pass

PLANCK_API_KEY = os.environ.get("PLANCK_API_KEY", "")
PLANCK_BASE_URL = os.environ.get("PLANCK_BASE_URL", "http://localhost:3000")


def get_client():
    """Return a configured planck_sdk.PlanckUser for this benchmark session."""
    from planck_sdk import PlanckUser

    if not PLANCK_API_KEY:
        raise RuntimeError(
            "PLANCK_API_KEY is not set. Export it in your shell or create a "
            "local .env file (see .env.example) before running the notebooks."
        )
    return PlanckUser(api_key=PLANCK_API_KEY, base_url=PLANCK_BASE_URL)


def call_with_retry(fn, *args, max_retries: int = 4, extra_wait_s: float = 1.5, **kwargs):
    """Retry a Planck SDK call on the server's 1-req/3s rate limit (429).

    The SDK already sleeps ~3s between its own requests, but that window is
    measured client-side only, so a 429 can still happen occasionally under
    real network/processing jitter. This just waits a bit longer and retries
    — no behavior of the call itself is changed.
    """
    import time as _time
    from planck_sdk.exceptions import APIError

    last_err = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except APIError as e:
            if "Rate limit" in str(e) or "429" in str(e):
                last_err = e
                _time.sleep(3.0 + extra_wait_s + attempt)
                continue
            raise
    raise last_err
