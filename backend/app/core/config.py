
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

    API_PREFIX = os.getenv("API_PREFIX", "/api/v1").rstrip("/")

    CORS_ORIGINS = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            (
                ""
                if ENVIRONMENT == "production"
                else "http://localhost:5173"
            ),
        ).split(",")
        if origin.strip()
    ]

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    UPLOAD_FOLDER = get_path("UPLOAD_FOLDER", "storage/uploads")
    REPORT_FOLDER = get_path("REPORT_FOLDER", "storage/reports")
    MODEL_FOLDER = get_path("MODEL_FOLDER", "storage/models")
    ORIGINAL_DATASET_PATH = get_path(
        "ORIGINAL_DATASET_PATH",
        "../data/creditcard.csv",
    )

    MAX_CONTENT_LENGTH = get_int("MAX_CONTENT_LENGTH_MB", 22) * 1024 * 1024
    RATE_LIMIT_REQUESTS = get_int("RATE_LIMIT_REQUESTS", 120)
    RATE_LIMIT_WINDOW_SECONDS = get_int("RATE_LIMIT_WINDOW_SECONDS", 60)
    WORKSPACE_TTL_SECONDS = get_int("WORKSPACE_TTL_SECONDS", 1800)
    WORKSPACE_MAX_LIFETIME_SECONDS = get_int(
        "WORKSPACE_MAX_LIFETIME_SECONDS",
        43200,
    )
    WORKSPACE_MAX_COUNT = get_int("WORKSPACE_MAX_COUNT", 250)
    WORKSPACE_MAX_BYTES_MB = get_int("WORKSPACE_MAX_BYTES_MB", 32)
    WORKSPACE_TOTAL_BYTES_MB = get_int("WORKSPACE_TOTAL_BYTES_MB", 256)

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

    JSON_SORT_KEYS = False

    @classmethod
    def validate(cls):
        if not cls.API_PREFIX.startswith("/"):
            raise ValueError("API_PREFIX must start with '/'.")

        if cls.ENVIRONMENT == "production" and cls.DEBUG:
            raise ValueError("DEBUG must be disabled in production.")

        if cls.ENVIRONMENT == "production" and (
            not cls.CORS_ORIGINS or "*" in cls.CORS_ORIGINS
        ):
            raise ValueError(
                "CORS_ORIGINS must contain the exact frontend origin in production."
            )

        if cls.LOG_LEVEL not in {
            "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
        }:
            raise ValueError("Invalid LOG_LEVEL.")

        return True
