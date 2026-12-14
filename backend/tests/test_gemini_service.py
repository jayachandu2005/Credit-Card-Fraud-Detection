
import pytest

from flask import Flask

from backend.app.services.ai.gemini_service import (
    GeminiService,
    GeminiServiceError,
)


@pytest.fixture()
def app():
    test_app = Flask(__name__)
    test_app.config.update({
        "GEMINI_API_KEY": "",
        "GEMINI_MODEL": "test-model",
    })

    return test_app


def test_rejects_empty_message(app):
    with app.app_context():
        with pytest.raises(ValueError, match="must not be empty"):
            GeminiService().generate_response("   ")


def test_rejects_non_string_message(app):
    with app.app_context():
        with pytest.raises(ValueError, match="must not be empty"):
            GeminiService().generate_response(None)


def test_rejects_message_over_4000_characters(app):
    with app.app_context():
        with pytest.raises(ValueError, match="4000 characters"):
            GeminiService().generate_response("A" * 4001)


def test_missing_api_key_raises_clear_error(app):
    with app.app_context():
        with pytest.raises(
            GeminiServiceError,
            match="GEMINI_API_KEY",
        ):
            GeminiService().generate_response("Explain fraud detection.")


def test_successful_mocked_gemini_response(app, monkeypatch):
    class FakeResponse:
        text = "Fraud detection identifies suspicious transactions."

    class FakeModels:
        def generate_content(self, model, contents):
            assert model == "test-model"
            assert "Explain fraud detection." in contents
            return FakeResponse()

    class FakeClient:
        models = FakeModels()

    service = GeminiService()

    monkeypatch.setattr(
        service,
        "_get_client",
        lambda: FakeClient(),
    )

    with app.app_context():
        answer = service.generate_response("Explain fraud detection.")

    assert answer == (
        "Fraud detection identifies suspicious transactions."
    )


def test_empty_gemini_response_raises_error(app, monkeypatch):
    class FakeResponse:
        text = "   "

    class FakeModels:
        def generate_content(self, model, contents):
            return FakeResponse()

    class FakeClient:
        models = FakeModels()

    service = GeminiService()

    monkeypatch.setattr(
        service,
        "_get_client",
        lambda: FakeClient(),
    )

    with app.app_context():
        with pytest.raises(
            GeminiServiceError,
            match="empty response",
        ):
            service.generate_response("Explain fraud detection.")


def test_gemini_sdk_failure_raises_safe_error(app, monkeypatch):
    class FakeModels:
        def generate_content(self, model, contents):
            raise RuntimeError("Simulated SDK failure.")

    class FakeClient:
        models = FakeModels()

    service = GeminiService()

    monkeypatch.setattr(
        service,
        "_get_client",
        lambda: FakeClient(),
    )

    with app.app_context():
        with pytest.raises(
            GeminiServiceError,
            match="could not generate a response",
        ):
            service.generate_response("Explain fraud detection.")
