"""Small environment-loading helper shared by tools and scripts."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_env() -> None:
    """Load `.env` if python-dotenv is installed; never override real env vars."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)
