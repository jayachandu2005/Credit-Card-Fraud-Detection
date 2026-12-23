from backend.app import create_app
from backend.app.api.routes import health


class FakePredictionService:
    feature_columns = ["Time", "Amount"]


def test_readiness_requires_every_asset(tmp_path, monkeypatch):
    dataset = tmp_path / "creditcard.csv"
    dataset.touch()
    model = tmp_path / "model.pkl"
    model.touch()
    isolation = tmp_path / "isolation_forest.pkl"
    metadata = tmp_path / "isolation_forest_metadata.json"
    metadata.touch()
    monkeypatch.setattr(
        health,
        "_required_asset_paths",
        lambda: (dataset, model, isolation, metadata),
    )
    monkeypatch.setattr(health, "get_prediction_service", lambda: object())

    response = create_app({"TESTING": True}).test_client().get(
        "/api/v1/health/ready",
    )

    assert response.status_code == 503
    assert response.get_json()["unavailable_artifacts"] == [
        "isolation_forest.pkl",
    ]


def test_readiness_requires_models_to_load(tmp_path, monkeypatch):
    assets = [tmp_path / name for name in (
        "creditcard.csv",
        "model.pkl",
        "isolation_forest.pkl",
        "isolation_forest_metadata.json",
    )]
    for path in assets:
        path.touch()
    monkeypatch.setattr(health, "_required_asset_paths", lambda: assets)

    def fail_model_load():
        raise RuntimeError("model version mismatch")

    monkeypatch.setattr(health, "get_prediction_service", fail_model_load)
    response = create_app({"TESTING": True}).test_client().get(
        "/api/v1/health/ready",
    )

    assert response.status_code == 503
    assert response.get_json()["unavailable_artifacts"] == ["models"]


def test_readiness_is_healthy_when_assets_and_models_are_available(
    tmp_path,
    monkeypatch,
):
    assets = [tmp_path / name for name in (
        "creditcard.csv",
        "model.pkl",
        "isolation_forest.pkl",
        "isolation_forest_metadata.json",
    )]
    assets[0].write_text("Time,Amount,Class\n", encoding="utf-8")
    for path in assets[1:]:
        path.touch()
    monkeypatch.setattr(health, "_required_asset_paths", lambda: assets)
    monkeypatch.setattr(
        health,
        "get_prediction_service",
        lambda: FakePredictionService(),
    )

    response = create_app({"TESTING": True}).test_client().get(
        "/api/v1/health/ready",
    )

    assert response.status_code == 200
    assert response.get_json()["models"] == "available"


def test_readiness_rejects_dataset_with_wrong_schema(tmp_path, monkeypatch):
    assets = [tmp_path / name for name in (
        "creditcard.csv",
        "model.pkl",
        "isolation_forest.pkl",
        "isolation_forest_metadata.json",
    )]
    assets[0].write_text("Time,Amount\n1,2\n", encoding="utf-8")
    for path in assets[1:]:
        path.touch()
    monkeypatch.setattr(health, "_required_asset_paths", lambda: assets)
    monkeypatch.setattr(
        health,
        "get_prediction_service",
        lambda: FakePredictionService(),
    )

    response = create_app({"TESTING": True}).test_client().get(
        "/api/v1/health/ready",
    )

    assert response.status_code == 503
    assert response.get_json()["unavailable_artifacts"] == ["creditcard.csv"]
