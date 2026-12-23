# FraudShield AI — Single-user workspace and Overview

## Outcome

The web application opens directly to the Overview in a shared, isolated
workspace. The existing PostgreSQL records and ownership columns were retained;
shared mode reads records across their existing owners without reassigning or
deleting them. Standard authentication remains in the backend for deployments
that do not enable single-user mode. In shared mode, the workspace bootstrap is
restricted to configured client networks, API requests still require JWTs, and
account-administration endpoints are disabled.

Docker Compose publishes the web app and API on `127.0.0.1` only. This is a
local deployment, not permission to expose the unauthenticated workspace
bootstrap to a public network. Anyone able to use the local instance can access
the shared workspace's data.

## Data preservation and migration

- Before implementation, a PostgreSQL backup and copies of mounted uploads,
  models, and reports were created under
  `C:\Users\Jayac\.copilot\session-state\4be1c305-75a9-4808-b90a-d9272aac240b\files\fraudshield-pre-single-user-20260610`.
  The PostgreSQL archive was checked for readability.
- The pre-change database had four active users; datasets, AutoML models, and
  reports belonged to two users. No saved fraud predictions were present.
- No migration or ownership rewrite was needed. Existing foreign keys and
  owner IDs remain intact. The active database is at migration
  `c38f4d0b12ae` (head).
- New records use `SINGLE_USER_OWNER_ID` when set; otherwise the backend
  selects the lowest-ID active user. Account administration is unavailable
  while shared mode is enabled.
- The existing PostgreSQL role password was rotated to a new local-only value
  after backup. The value is stored only in the ignored root `.env`; it is not
  included in this report.

## Implemented

- Added a centralized shared-workspace access policy and network check, then
  applied it consistently to dataset, AutoML, fraud-prediction, assistant
  context, report, and dashboard queries.
- Added the actual-data Overview API and redesigned the dashboard around its
  aggregates, the selected dataset's saved analysis, task-appropriate model
  metrics, and recent datasets, experiments, predictions, and reports.
- Removed login and registration from the frontend route flow. The application
  bootstraps a workspace session and opens Overview; login, registration,
  Google login, and password reset are disabled in shared mode.
- Disabled user-management endpoints in shared mode to prevent cross-account
  administration.
- Updated dataset analysis chart behavior so selected classification targets
  are respected and regression targets are not presented as class
  distributions.
- Added regression tests, local root environment template, and setup and
  security documentation. The root `.env` is excluded from Docker build
  contexts and ignored by the repository rules.

## Files created or modified

- Backend: `backend/app/services/workspace_access.py`,
  `backend/app/core/config.py`, `backend/app/__init__.py`,
  `backend/app/api/routes/auth.py`, `dashboard.py`, `datasets.py`,
  `automl.py`, `fraud.py`, `reports.py`, `chatbot.py`, `admin.py`,
  `backend/app/services/dataset_analysis/analysis_service.py`,
  `backend/.env.example`, `backend/tests/test_single_user_workspace.py`,
  `backend/tests/test_dataset_analysis_service.py`.
- Frontend: `frontend/src/App.tsx`, `frontend/src/WorkspaceApp.tsx`,
  `frontend/src/styles.css`, `frontend/src/App.test.tsx`.
- Deployment and documentation: `docker-compose.yml`, `.env.example`,
  `README.md`, `docs/AUTHENTICATION.md`, and this report.

No database migration was created.

## Verification

- Backend: `python -m pytest -q backend/tests` — **252 passed**, no failures.
  Pytest reported 18 warnings (pytest deprecation and pandas date
  parsing warnings).
- Frontend: `npm test` — **14 passed**, no failures.
- Production build: `npm run build` — passed. Vite reported the existing
  single JavaScript chunk is approximately 760 kB and exceeds its 500 kB
  advisory threshold.
- Docker: Compose configuration validated; web, API, and PostgreSQL images
  rebuilt and services started. PostgreSQL and API health checks became
  healthy; the API readiness endpoint and web page responded on loopback.
  Published ports were confirmed as `127.0.0.1:5000` and `127.0.0.1:5173`.
- Database: migration check returned `c38f4d0b12ae (head)`.
- Browser: the actual Docker application was opened at desktop and mobile
  viewport sizes. The Overview loaded actual saved data; sidebar collapse and
  mobile navigation worked, and navigation to Fraud Detection and Dataset
  Analyzer succeeded. The dataset preview, numeric and categorical charts,
  correlation table, and saved regression evaluation were rendered from the
  existing dataset.

## Live data observed in browser

The shared workspace contained two saved datasets (both
`CarPrice_Dataset.csv`), three completed AutoML models, three reports, and no
saved fraud predictions. The selected dataset had 205 rows and 26 columns.
It was a regression dataset, so the dashboard correctly did not display fraud
counts or a class distribution. Its displayed saved test evaluation used 41
test rows and showed regression metrics only. No classification dataset was
available for a second live browser scenario; no synthetic data or user
activity was created to simulate one.

## Remaining limitations

- A live classification-dataset dashboard scenario remains unverified because
  the preserved workspace currently contains only the regression dataset. The
  backend and frontend regression tests cover the target-type distinction.
- `GEMINI_API_KEY` is not configured in the local environment, so live Gemini
  requests cannot be verified until a key is supplied privately. The UI should
  report missing configuration rather than imply an AI analysis was performed.
- Google OAuth and production email delivery are optional integrations and
  were not configured or tested.
- The dashboard's model comparison contains only the saved evaluation data
  available for the existing regression experiments; it does not fabricate a
  cross-task comparison.
- This deployment is intentionally loopback-only. Any future private-network
  access requires an explicit network and proxy review; do not make these
  unauthenticated workspace APIs public.
