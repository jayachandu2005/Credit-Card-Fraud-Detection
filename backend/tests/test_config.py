
import os
import pytest

from backend.app.core.config import Config, get_int


def test_default_configuration():
    assert Config.APP_NAME == "FraudShield AI"
    assert Config.API_PREFIX == "/api/v1"
    assert Config.MAX_CONTENT_LENGTH == 100 * 1024 * 1024
    assert Config.validate() is True


def test_production_rejects_missing_secrets(monkeypatch):
    monkeypatch.setattr(Config, "ENVIRONMENT", "production")
    monkeypatch.setattr(Config, "SECRET_KEY", "")
    monkeypatch.setattr(Config, "JWT_SECRET_KEY", "")

    with pytest.raises(ValueError, match="SECRET_KEY"):
        Config.validate()


def test_production_rejects_identical_secrets(monkeypatch):
    monkeypatch.setattr(Config, "ENVIRONMENT", "production")
    monkeypatch.setattr(Config, "SECRET_KEY", "same-secret")
    monkeypatch.setattr(Config, "JWT_SECRET_KEY", "same-secret")
    monkeypatch.setattr(Config, "DEBUG", False)

    with pytest.raises(ValueError, match="must be different"):
        Config.validate()


def test_production_rejects_debug_mode(monkeypatch):
    monkeypatch.setattr(Config, "ENVIRONMENT", "production")
    monkeypatch.setattr(Config, "SECRET_KEY", "secret-one")
    monkeypatch.setattr(Config, "JWT_SECRET_KEY", "secret-two")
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
