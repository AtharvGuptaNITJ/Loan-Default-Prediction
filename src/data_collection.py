"""Data collection and schema validation for historical loan records."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from src.config import (
    DATASET_URL,
    RAW_DATA_DIR,
    RAW_DATA_PATH,
    RAW_FEATURE_COLUMNS,
    TARGET_COL,
)

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = RAW_FEATURE_COLUMNS + [TARGET_COL]


def download_raw_dataset(
    url: str = DATASET_URL,
    output_path: Path = RAW_DATA_PATH,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download the historical credit risk dataset if not already cached locally."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        logger.info("Using cached raw dataset at %s", output_path)
        return output_path

    logger.info("Downloading historical loan dataset from %s", url)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    output_path.write_bytes(response.content)
    logger.info("Saved raw dataset (%d bytes) to %s", len(response.content), output_path)
    return output_path


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate that required loan application columns exist in the DataFrame."""
    required = EXPECTED_COLUMNS if require_target else RAW_FEATURE_COLUMNS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def load_raw_dataset(path: Optional[Path] = None, auto_download: bool = True) -> pd.DataFrame:
    """Load the raw loan dataset from disk, optionally downloading if missing."""
    data_path = Path(path) if path is not None else RAW_DATA_PATH
    if not data_path.exists():
        if not auto_download:
            raise FileNotFoundError(f"Raw dataset not found at {data_path}")
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        download_raw_dataset(output_path=data_path)

    df = pd.read_csv(data_path)
    validate_schema(df, require_target=True)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    dataset = load_raw_dataset()
    print(f"Loaded raw dataset: {dataset.shape[0]} rows, {dataset.shape[1]} columns")
    print("Default rate:", f"{dataset[TARGET_COL].mean():.4%}")
