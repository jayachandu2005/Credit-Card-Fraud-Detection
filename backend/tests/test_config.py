
import os
import pytest

from backend.app.core.config import Config, get_int


def test_default_configuration():
    assert Config.APP_NAME == "FraudShield AI"
    assert Config.API_PREFIX == "/api/v1"
    assert Config.MAX_CONTENT_LENGTH == 22 * 1024 * 1024
    assert Config.validate() is True


def test_production_requires_an_exact_frontend_origin(monkeypatch):
    monkeypatch.setattr(Config, "ENVIRONMENT", "production")
    monkeypatch.setattr(Config, "CORS_ORIGINS", [])
    monkeypatch.setattr(Config, "DEBUG", False)

    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Config.validate()


def test_production_rejects_wildcard_cors(monkeypatch):
    monkeypatch.setattr(Config, "ENVIRONMENT", "production")
    monkeypatch.setattr(Config, "CORS_ORIGINS", ["*"])
    monkeypatch.setattr(Config, "DEBUG", False)

    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Config.validate()


def test_production_rejects_debug_mode(monkeypatch):
    monkeypatch.setattr(Config, "ENVIRONMENT", "production")
    monkeypatch.setattr(Config, "CORS_ORIGINS", ["https://fraudshield.onrender.com"])
    monkeypatch.setattr(Config, "DEBUG", True)

    with pytest.raises(ValueError, match="DEBUG"):
        Config.validate()


def test_invalid_log_level(monkeypatch):
    monkeypatch.setattr(Config, "ENVIRONMENT", "development")
    monkeypatch.setattr(Config, "LOG_LEVEL", "INVALID")

    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Config.validate()


def test_invalid_upload_limit(monkeypatch):
    monkeypatch.setenv("MAX_CONTENT_LENGTH_MB", "-1")

    with pytest.raises(ValueError, match="greater than zero"):
        get_int("MAX_CONTENT_LENGTH_MB", 100)


def test_non_integer_upload_limit(monkeypatch):
    monkeypatch.setenv("MAX_CONTENT_LENGTH_MB", "abc")

    with pytest.raises(ValueError, match="valid integer"):
        get_int("MAX_CONTENT_LENGTH_MB", 100)
