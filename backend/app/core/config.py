
import os
from pathlib import Path

from dotenv import load_dotenv


# Resolve the backend directory independently of the terminal's location.
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Load local backend environment variables, if the file exists.
ENV_FILE = BACKEND_DIR / ".env"
load_dotenv(ENV_FILE)


def get_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_int(name: str, default: int) -> int:
    value = os.getenv(name)

    if value is None:
        return default

    try:
        result = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid integer.") from exc

    if result <= 0:
        raise ValueError(f"{name} must be greater than zero.")

    return result


def get_path(name: str, default: str) -> Path:
    value = os.getenv(name, default)
    path = Path(value)

    if not path.is_absolute():
        path = BACKEND_DIR / path

    return path.resolve()


class Config:
    APP_NAME = os.getenv("APP_NAME", "FraudShield AI")

    ENVIRONMENT = os.getenv("FLASK_ENV", "development").strip().lower()
    DEBUG = get_bool("DEBUG", False)

    SECRET_KEY = os.getenv("SECRET_KEY", "")
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "")

    API_PREFIX = os.getenv("API_PREFIX", "/api/v1").rstrip("/")

    CORS_ORIGINS = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173"
        ).split(",")
        if origin.strip()
    ]

    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        "sqlite:///fraudshield_dev.db"
    )

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    UPLOAD_FOLDER = get_path("UPLOAD_FOLDER", "storage/uploads")
    REPORT_FOLDER = get_path("REPORT_FOLDER", "storage/reports")
    MODEL_FOLDER = get_path("MODEL_FOLDER", "storage/models")

    MAX_CONTENT_LENGTH = (
        get_int("MAX_CONTENT_LENGTH_MB", 100) * 1024 * 1024
    )

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

    JSON_SORT_KEYS = False

    @classmethod
    def validate(cls):
        if not cls.API_PREFIX.startswith("/"):
            raise ValueError("API_PREFIX must start with '/'.")

        if cls.ENVIRONMENT == "production":
            if not cls.SECRET_KEY or cls.SECRET_KEY.startswith("replace-"):
                raise ValueError("A secure SECRET_KEY is required in production.")

            if not cls.JWT_SECRET_KEY or cls.JWT_SECRET_KEY.startswith("replace-"):
                raise ValueError("A secure JWT_SECRET_KEY is required in production.")

            if cls.SECRET_KEY == cls.JWT_SECRET_KEY:
                raise ValueError("SECRET_KEY and JWT_SECRET_KEY must be different.")

            if cls.DEBUG:
                raise ValueError("DEBUG must be disabled in production.")

        if cls.LOG_LEVEL not in {
            "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
        }:
            raise ValueError("Invalid LOG_LEVEL.")

        return True
