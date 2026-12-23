import secrets

import pandas as pd
import pytest

from backend.app import create_app
from backend.app.services.dataset_analysis.analysis_service import (
    DatasetAnalysisService,
)
from backend.tests.workspace_helpers import upload_csv


@pytest.fixture
def client():
    return create_app({"TESTING": True}).test_client()


def headers(key=None):
    return {"X-Workspace-Key": key or secrets.token_hex(32)}


def test_rich_dataset_statistics_and_quality(tmp_path):
    path = tmp_path / "rich.csv"
    pd.DataFrame({
        "age": [20, 21, 22, 100],
        "name": ["A", "B", "C", "D"],
        "active": [True, False, True, True],
        "missing": [1, None, 3, None],
    }).to_csv(path, index=False)

    result = DatasetAnalysisService.analyze_csv(path)

    age = next(column for column in result["columns"] if column["name"] == "age")
    assert age["statistics"]["quartile_1"] is not None
    assert age["statistics"]["quartile_3"] is not None
    assert age["statistics"]["variance"] is not None
    assert age["statistics"]["outlier_count"] >= 1
    assert 0 <= result["summary"]["quality_score"] <= 100
    assert result["insights"]


def test_dataset_preview_converts_nan_and_infinity_to_json_null(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        DatasetAnalysisService,
        "analyze_csv",
        lambda path: {"summary": {}, "columns": [], "insights": []},
    )
    monkeypatch.setattr(
        DatasetAnalysisService,
        "generate_chart_data",
        lambda path: {},
    )
    workspace_headers = headers()
    upload = upload_csv(
        client,
        workspace_headers,
        content=b"amount,label\n10,0\ninf,1\n,0\n",
        filename="preview.csv",
    )
    assert upload.status_code == 201
    dataset_id = upload.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}/preview",
        headers=workspace_headers,
    )

    assert response.status_code == 200
    rows = response.get_json()["rows"]
    assert rows[1]["amount"] is None
    assert rows[2]["amount"] is None


def test_workspace_cannot_preview_another_workspace_dataset(client):
    upload = upload_csv(client, headers())
    dataset_id = upload.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}/preview",
        headers=headers(),
    )

    assert response.status_code == 404


def test_dataset_preview_and_ai_context_use_workspace_summary(
    client,
    monkeypatch,
):
    from backend.app.api.routes.chatbot import GeminiService

    workspace_headers = headers()
    upload = upload_csv(
        client,
        workspace_headers,
        content=b"name,amount\nA,10\nB,20\n",
        filename="preview.csv",
    )
    dataset_id = upload.get_json()["dataset"]["id"]

    preview = client.get(
        f"/api/v1/datasets/{dataset_id}/preview",
        headers=workspace_headers,
    )
    assert preview.status_code == 200
    assert preview.get_json()["columns"] == ["name", "amount"]
    assert preview.get_json()["preview_row_count"] == 2

    def fake_generate_response(self, message, context=None):
        assert "Verified dataset analysis summary" in context
        assert "'row_count': 2" in context
        return "Workspace analysis summary used."

    monkeypatch.setattr(
        GeminiService,
        "generate_response",
        fake_generate_response,
    )
    response = client.post(
        "/api/v1/chatbot/chat",
        headers=workspace_headers,
        json={
            "message": "Summarize this dataset.",
            "dataset_id": dataset_id,
        },
    )

    assert response.status_code == 200
    assert response.get_json()["data"]["answer"] == (
        "Workspace analysis summary used."
    )
