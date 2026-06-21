"""Central path and artifact configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = PROJECT_ROOT / "data" / "raw"
ARTIFACTS = PROJECT_ROOT / "artifacts"
STORAGE = PROJECT_ROOT / "storage" / "users"
SAMPLES = PROJECT_ROOT / "data" / "samples"

GENERAL_ARTIFACTS = ARTIFACTS / "general"
HEART_ARTIFACTS = ARTIFACTS / "heart"
KIDNEY_ARTIFACTS = ARTIFACTS / "kidney"
DIABETES_ARTIFACTS = ARTIFACTS / "diabetes"

DATASETS = {
    "general": DATA_RAW / "general_training.csv",
    "heart": DATA_RAW / "heart.csv",
    "kidney": DATA_RAW / "kidney_disease.csv",
    "diabetes": DATA_RAW / "diabetes.csv",
}

LEGACY_DATASETS = {
    "general": PROJECT_ROOT / "XGBClassifier" / "General" / "Training.csv",
    "heart": PROJECT_ROOT / "Heart" / "heart.csv",
    "kidney": PROJECT_ROOT / "Kidney" / "kidney_disease.csv",
    "diabetes": PROJECT_ROOT / "Diabeties" / "DiaData.csv",
}


def ensure_dirs() -> None:
    for path in (ARTIFACTS, STORAGE, SAMPLES, DATA_RAW):
        path.mkdir(parents=True, exist_ok=True)
    for path in (GENERAL_ARTIFACTS, HEART_ARTIFACTS, KIDNEY_ARTIFACTS, DIABETES_ARTIFACTS):
        path.mkdir(parents=True, exist_ok=True)


def dataset_path(name: str) -> Path:
    configured = DATASETS[name]
    if configured.exists():
        return configured
    legacy = LEGACY_DATASETS[name]
    if legacy.exists():
        return legacy
    raise FileNotFoundError(f"Dataset not found for '{name}': {configured}")
