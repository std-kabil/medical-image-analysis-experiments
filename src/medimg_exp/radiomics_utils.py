from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from radiomics import featureextractor


def scalarize(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def extract_radiomics(image_path: Path, mask_path: Path) -> dict[str, Any]:
    settings = {
        "binWidth": 25,
        "normalize": True,
        "normalizeScale": 100,
        "correctMask": True,
    }
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.enableAllFeatures()
    result = extractor.execute(str(image_path), str(mask_path), label=1)
    return {key: scalarize(value) for key, value in result.items()}


def save_feature_table(rows: list[dict[str, Any]], csv_path: Path, txt_path: Path | None = None) -> pd.DataFrame:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    if txt_path:
        with txt_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                for key in sorted(row):
                    handle.write(f"{key}: {row[key]}\n")
                handle.write("\n")
    return df
