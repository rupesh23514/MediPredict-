"""User registration and local storage."""

from pathlib import Path

from ml.config import STORAGE, ensure_dirs
from ml.logging_config import setup_logging

logger = setup_logging("services.user")

try:
    from db.database import SessionLocal, init_db
    from db.repository import register_user_db, user_exists_db

    DB_ENABLED = True
except ImportError:
    DB_ENABLED = False


def register_user(user_id: int, name: str) -> Path:
    ensure_dirs()
    user_dir = STORAGE / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    info_path = user_dir / "patient_info.txt"
    info_path.write_text(f"Patient ID: {user_id}\nName: {name}\n", encoding="utf-8")

    if DB_ENABLED:
        init_db()
        db = SessionLocal()
        register_user_db(db, user_id, name)
        db.close()
        logger.info("User registered in DB user_id=%s", user_id)

    return user_dir


def user_exists(user_id: str) -> bool:
    if DB_ENABLED:
        init_db()
        db = SessionLocal()
        exists = user_exists_db(db, int(user_id))
        db.close()
        if exists:
            return True
    return (STORAGE / user_id).exists()


def list_user_csvs(user_id: str) -> list[Path]:
    user_dir = STORAGE / user_id
    if not user_dir.exists():
        return []
    return sorted(user_dir.glob("*.csv"))


def save_symptom_csv(user_id: str, frame, filename: str) -> Path:
    user_dir = STORAGE / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    output = user_dir / filename
    frame.to_csv(output, index=False)
    return output
