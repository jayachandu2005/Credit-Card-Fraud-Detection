import io
import secrets


def new_workspace_key():
    return secrets.token_hex(32)


def workspace_headers(key=None):
    return {"X-Workspace-Key": key or new_workspace_key()}


def upload_csv(
    client,
    headers,
    content=b"Age,Amount,Category\n25,100,Food\n30,200,Travel\n35,300,Food\n",
    filename="dataset.csv",
):
    return client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        data={"file": (io.BytesIO(content), filename)},
        content_type="multipart/form-data",
    )
