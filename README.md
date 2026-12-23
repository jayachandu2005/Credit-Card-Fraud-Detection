# FraudShield AI

FraudShield AI is an anonymous credit-card fraud analytics application built
around the repository's original dataset and trained models. The web app uses a
React, TypeScript, and Vite frontend with a Flask API. It does not require user
accounts or a database.

## Privacy and temporary workspaces

- The Overview is calculated only from `data/creditcard.csv`. User uploads do
  not affect its statistics or charts.
- A browser tab creates an opaque, random 256-bit workspace key. It isolates
  temporary datasets, predictions, AutoML artifacts, reports, and AI Assistant
  conversation state; it is not an account or login credential.
- Uploaded files are processed in memory or a request-scoped temporary
  directory and are not saved as durable uploads or transaction records.
- Temporary server state expires after 30 minutes of inactivity and no later
  than 12 hours after creation. Users can also select **Clear session**.
- Closing or navigating away from the browser tab sends a best-effort cleanup
  request; the server-side expiry remains the fallback if the browser cannot
  deliver it.
- Workspace state is held in backend process memory. It is lost on a backend
  restart or redeploy, and cannot be shared across backend instances. Configure
  Render for exactly one backend instance and one Gunicorn worker initially.
- Browser-only session state, including the workspace key and assistant
  conversation, is cleared when the browser tab session ends. AutoML source
  files are held only in browser memory and must be uploaded again after a
  reload.

The workspace key is a high-entropy namespace selector, not authentication.
Anyone who obtains a key could access that temporary workspace, so do not share
workspace URLs or browser storage. HTTPS and exact-origin CORS should be used
in production.

## Dataset and model

The original dataset has the feature columns `Time`, `V1`–`V28`, and `Amount`,
plus the `Class` label. `Time` is elapsed seconds, and `V1`–`V28` are
anonymized PCA components; they are not ordinary transaction fields. Fraud
Detection therefore prioritizes CSV batch prediction and only offers sample
transactions drawn from the original dataset.

The application uses the existing supervised scikit-learn pipeline and
Isolation Forest artifacts; it does not retrain or replace them. Keep
`artifacts/model.pkl`, `artifacts/isolation_forest.pkl`, and
`artifacts/isolation_forest_metadata.json` in the backend deployment build
context. The readiness endpoint reports whether those artifacts and the
original dataset are present.

## Run locally with Docker Compose

Compose provides the required local defaults; no environment file is needed
unless you want the optional Gemini integration. If configured, set
`GEMINI_API_KEY` in an ignored local `.env` file. Do not overwrite an existing
`.env` file.

```powershell
docker compose up --build -d
docker compose ps
```

The frontend is available at `http://localhost:5173`; the API health endpoint
is `http://localhost:5000/api/v1/health/ready`. Docker Compose binds both
services to loopback. PostgreSQL is not started or required.

For local frontend development, set `VITE_API_URL=/api/v1` in
`frontend/.env` and run:

```powershell
Set-Location frontend
npm ci
npm run dev
```

For local backend development, use Python 3.12 and the pinned requirements
used by the Docker image. With `uv` installed, create and populate an isolated
environment from the project root:

```powershell
uv venv --python 3.12 backend\.venv
uv pip install --python backend\.venv\Scripts\python.exe -r backend\requirements.txt
.\backend\.venv\Scripts\Activate.ps1
```

Then run the Flask API from the project root:

```powershell
$env:CORS_ORIGINS = "http://localhost:5173"
python -m backend.wsgi
```

Backend settings and their defaults are listed in `.env.example` and
`backend/.env.example`. Optional Gemini integration requires `GEMINI_API_KEY`;
leave it empty to disable that external integration. Never commit API keys or
other secrets.

## Deploy to Render

### Required build assets

The Docker build must contain `data/creditcard.csv` and
`artifacts/model.pkl`, `artifacts/isolation_forest.pkl`, and
`artifacts/isolation_forest_metadata.json`. The current `.gitignore` excludes
both `data/` and `artifacts/`, so verify that your Render build source actually
provides these files. The original CSV is 150,828,752 bytes, above GitHub's
regular 100 MB per-file limit; use a Render-compatible asset delivery method
(and verify the files are present in the built service). Do not assume files
present only in a local working copy will be available to Render.

Recommended: keep immutable, versioned dataset/model assets in a private
object-storage bucket. Render supports Docker BuildKit secret mounts; use a
read-only secret file to fetch the pinned objects during the build and verify
their SHA-256 checksums before including them in the image. Add the exact
secret filename to `.dockerignore` (Render also copies secret files into the
build context), mount it only for the download instruction, and never pass
credentials as Docker build arguments or copy the secret into the image. This
repository does not yet contain the bucket fetcher or its secret
configuration, so the asset-delivery step must be completed before a Git-based
Render deploy can pass readiness. See [Render's Docker secrets guidance](https://render.com/docs/docker-secrets).

Deploy two Render services. Do not enable autoscaling or add a second API
instance while workspace state is process-local.

### 1. Flask API web service

- **Runtime:** Docker
- **Root directory:** repository root
- **Dockerfile path:** `./Dockerfile`
- **Health check path:** `/api/v1/health/ready`
- **Instances:** one
- **Workers:** one (the Dockerfile starts Gunicorn with one worker and four
  threads)
- **Build command:** handled by the Dockerfile
- **Start command:** handled by the Dockerfile:
  `gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120 backend.wsgi:app`

Set these environment variables on the API service:

```text
FLASK_ENV=production
DEBUG=false
CORS_ORIGINS=https://<your-frontend-service>.onrender.com
MAX_CONTENT_LENGTH_MB=22
RATE_LIMIT_REQUESTS=120
RATE_LIMIT_WINDOW_SECONDS=60
WORKSPACE_TTL_SECONDS=1800
WORKSPACE_MAX_LIFETIME_SECONDS=43200
WORKSPACE_MAX_COUNT=250
WORKSPACE_MAX_BYTES_MB=32
WORKSPACE_TOTAL_BYTES_MB=256
```

Set `GEMINI_API_KEY` only if the optional AI integration is enabled. Do not set
`DATABASE_URL`; the application does not need hosted PostgreSQL. Render
restarts and redeployments clear all in-memory workspaces.

### 2. Frontend Static Site

- **Root directory:** `frontend`
- **Build command:** `npm ci && npm run build`
- **Publish directory:** `dist`
- **Environment variable at build time:**
  `VITE_API_URL=https://<your-api-service>.onrender.com/api/v1`

After creating the frontend, update the API service's `CORS_ORIGINS` to the
frontend's exact HTTPS origin (no path or trailing slash), then redeploy the
API. Set the frontend API URL to the API service's HTTPS URL before building.
Static-site client-side routes are rewritten to `index.html` by
`frontend/public/_redirects`.

Render deployment instructions describe configuration only; no live Render
deployment or production URL has been tested.

## Checks

With the Python 3.12 backend environment above activated, run the complete
backend test suite from the project root:

```powershell
python -m pytest -q backend/tests
```

Run the frontend checks from its directory:

```powershell
Set-Location frontend
npm test
npm run build
```

The backend API tests cover the current anonymous, temporary-workspace
architecture; obsolete login/JWT and database-backed workspace expectations
have been migrated rather than restored in the application.

The original Streamlit app and training pipeline files remain in the
repository, separate from the anonymous web application's temporary
workspaces.
