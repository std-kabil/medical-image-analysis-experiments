from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"


def data_root() -> Path:
    return Path(os.environ.get("MEDIMG_DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser()


def output_root() -> Path:
    return Path(os.environ.get("MEDIMG_OUTPUT_ROOT", PROJECT_ROOT / "outputs")).expanduser()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def manifest_csv() -> Path:
    return data_root() / "metadata.csv"
