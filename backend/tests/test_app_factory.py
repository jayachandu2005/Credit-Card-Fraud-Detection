from backend.app import create_app


def test_app_creation():
    app = create_app({"TESTING": True})

    assert app is not None
    assert app.config["TESTING"] is True


def test_health_endpoint():
    app = create_app({"TESTING": True})
    client = app.test_client()

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.get_json() == {
        "status": "healthy",
        "service": "FraudShield AI",
    }


def test_health_endpoint_is_get_only():
    app = create_app({"TESTING": True})
    client = app.test_client()

    response = client.post("/api/v1/health")

    assert response.status_code == 405


def test_frontend_cors_origin():
    app = create_app({"TESTING": True})
    client = app.test_client()

    response = client.get(
        "/api/v1/health",
        headers={"Origin": "http://localhost:5173"},
    )

    assert response.status_code == 200
    assert response.headers.get(
        "Access-Control-Allow-Origin"
    ) == "http://localhost:5173"


def test_app_logger_uses_configured_log_level():
    import logging

    app = create_app({"TESTING": True})

    expected_level = logging.getLevelName(
        app.config["LOG_LEVEL"]
    )

    assert app.logger.level == expected_level