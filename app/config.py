"""Settings and YAML configuration loading."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env (no extra package needed). Real env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")
CONFIG_DIR = Path(os.getenv("DOCVERIFY_CONFIG_DIR", ROOT / "config"))


class Settings:
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'docverify.db'}")
    storage_dir: Path = Path(os.getenv("STORAGE_DIR", ROOT / "storage"))
    # auto = PaddleOCR if installed, else Tesseract
    ocr_engine: str = os.getenv("OCR_ENGINE", "auto")


settings = Settings()


@lru_cache
def languages() -> dict:
    with open(CONFIG_DIR / "languages.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["languages"]


@lru_cache
def scheme() -> dict:
    with open(CONFIG_DIR / "scheme.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
