# 🛡️ FraudShield AI
### Intelligent Credit Card Fraud Detection & Analytics

FraudShield AI is a credit card fraud detection and analytics application that combines machine learning with an interactive web interface. It uses **Random Forest** and **Isolation Forest** models to identify potentially fraudulent transactions and provide useful insights through data analysis, visualizations, and reports.

The application features a **React + TypeScript frontend** and a **Flask backend**, with optional Gemini AI Assistant integration.

---

## ✨ Key Features

- **Fraud Detection:** Analyze transaction data using existing machine learning models.
- **Dataset Analysis:** Explore transaction patterns, statistics, and visualizations.
- **AutoML:** Train and evaluate models using uploaded datasets.
- **AI Assistant:** Get explanations and assistance through optional Gemini integration.
- **Reports:** Generate and download analysis and prediction reports.
- **Temporary Workspaces:** Work with isolated datasets and results without creating an account.
- **Privacy-Focused Design:** Uploaded data and workspace information are temporary.

## 🧰 Technology Stack

| Category | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Styling | Tailwind CSS |
| Backend | Python, Flask |
| Machine Learning | Scikit-learn, Random Forest, Isolation Forest |
| Data Processing | Pandas, NumPy |
| AI Integration | Google Gemini API (optional) |
| Deployment | Docker, Docker Compose |
| Testing | Pytest, Vitest |

## 🔐 Privacy & Temporary Workspaces

FraudShield AI uses an anonymous, temporary workspace architecture.

- No user registration or login is required.
- Each browser tab receives a random 256-bit workspace key.
- The key isolates temporary datasets, predictions, AutoML artifacts, reports, and AI Assistant conversation state.
- Uploaded files are processed in memory or request-scoped temporary storage rather than retained as permanent uploads.
- Workspace data expires after 30 minutes of inactivity and no later than 12 hours after creation.
- Users can manually clear their session.
- Closing or navigating away from a tab triggers best-effort cleanup. Server-side expiry is the fallback.
- Workspace state is stored in backend process memory and is lost after a restart or redeployment.

**Important deployment limitation:** The current workspace implementation is process-local. Initially, use exactly one backend instance and one Gunicorn worker. Do not enable autoscaling or multiple backend instances without introducing shared workspace storage.

The workspace key is not an authentication credential. Anyone who obtains it may access that temporary workspace. Use HTTPS and exact-origin CORS in production.

## 📊 Dataset & Machine Learning Models

The application uses the original credit card transaction dataset.

**Dataset features:**
- `Time` – Seconds elapsed between the first transaction and the transaction.
- `V1` to `V28` – Anonymized PCA-transformed features.
- `Amount` – Transaction amount.
- `Class` – Target label indicating legitimate or fraudulent transactions.

The existing supervised scikit-learn pipeline and Isolation Forest artifacts are used by the application. The main Fraud Detection feature prioritizes CSV batch prediction and sample transactions from the original dataset.

**Required files:**

```text
data/
└── creditcard.csv

artifacts/
├── model.pkl
├── isolation_forest.pkl
└── isolation_forest_metadata.json
```

These dataset and model files are excluded from GitHub through `.gitignore`. They must be supplied separately when building a deployment image.

The readiness endpoint checks whether the required dataset and model artifacts are available.

## 🏗️ Project Architecture

```text
                 User / Browser
                       |
                       v
             React + TypeScript
                  Frontend
                       |
                       v
                  Flask API
                       |
          +------------+------------+
          |            |            |
          v            v            v
     Fraud Models  Dataset      AI Assistant
     Random Forest Analysis      (Optional)
     Isolation
       Forest
          |
          v
    Predictions & Reports
          |
          v
   Temporary Workspace
```

## 🚀 Run Locally with Docker

### Prerequisites

- Docker Desktop
- Git
- Windows, Linux, or macOS

### 1. Clone the repository

```bash
git clone https://github.com/jayachandu2005/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

### 2. Prepare the dataset and model files

Place the original dataset and trained model artifacts in the locations described in the Dataset & Machine Learning Models section.

These files are not included in the GitHub repository.

### 3. Start the application

From the project root:

```bash
docker compose up --build -d
```

Check the running services:

```bash
docker compose ps
```

### 4. Open the application

| Service | URL |
|---|---|
| Frontend | http://localhost:5173 |
| Backend API | http://localhost:5000 |
| API Readiness | http://localhost:5000/api/v1/health/ready |

Docker Compose binds the services to loopback. PostgreSQL is not required or started by the current anonymous application.

### Optional Gemini AI Integration

To enable the optional AI Assistant, configure `GEMINI_API_KEY` in an ignored local `.env` file.

Do not commit `.env` or share your API key.

## 💻 Development Setup

### Frontend

Set the frontend API URL in `frontend/.env`:

```env
VITE_API_URL=/api/v1
```

Install dependencies and start the development server:

```bash
cd frontend
npm ci
npm run dev
```

### Backend

The Docker image uses Python 3.12. For local development, create an isolated environment from the project root:

```powershell
uv venv --python 3.12 backend\.venv
uv pip install --python backend\.venv\Scripts\python.exe -r backend\requirements.txt
.\backend\.venv\Scripts\Activate.ps1
```

Configure the frontend origin:

```powershell
$env:CORS_ORIGINS = "http://localhost:5173"
```

Start the Flask API:

```powershell
python -m backend.wsgi
```

Backend configuration defaults are documented in `.env.example` and `backend/.env.example`.

## 🐳 Docker Services

The project includes Docker configuration for running the frontend and backend together.

Useful commands:

```bash
# Build and start
docker compose up --build -d

# View running containers
docker compose ps

# View application logs
docker compose logs -f

# Stop the application
docker compose down
```

## 🧪 Testing

### Backend tests

From the project root, with the Python 3.12 environment activated:

```bash
python -m pytest -q backend/tests
```

### Frontend tests

From the frontend directory:

```bash
npm test
```

### Frontend production build

```bash
npm run build
```

The backend tests cover the anonymous temporary-workspace architecture and related API functionality. Legacy authentication and database-backed workspace expectations have been migrated rather than restored in the current application.

## ☁️ Render Deployment

The repository contains Docker and frontend configurations for a possible Render deployment. However, a live production deployment has not yet been completed or verified.

### Required deployment assets

The Docker build requires:

```text
data/creditcard.csv
artifacts/model.pkl
artifacts/isolation_forest.pkl
artifacts/isolation_forest_metadata.json
```

The original CSV is approximately 143.8 MiB, exceeding GitHub's regular 100 MB per-file limit. The dataset and model artifacts are therefore excluded from GitHub.

A separate asset-delivery mechanism is required before a Git-based Render deployment can pass the readiness check.

A recommended approach is private object storage with versioned assets, BuildKit secret mounts for read-only access, and SHA-256 verification. Never include storage credentials in Docker build arguments or the final image.

See [Render Docker Secrets Documentation](https://render.com/docs/docker-secrets).

### API Web Service

| Setting | Value |
|---|---|
| Runtime | Docker |
| Root Directory | Repository root |
| Dockerfile | `./Dockerfile` |
| Health Check | `/api/v1/health/ready` |
| Instances | 1 |
| Gunicorn Workers | 1 |

The Dockerfile handles the build and start commands. The current Gunicorn configuration uses one worker and four threads.

Configure these environment variables:

```env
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

Set `GEMINI_API_KEY` only if the optional AI integration is enabled. A hosted `DATABASE_URL` is not required by the current anonymous application.

### Frontend Static Site

| Setting | Value |
|---|---|
| Root Directory | `frontend` |
| Build Command | `npm ci && npm run build` |
| Publish Directory | `dist` |

Set the frontend build-time variable:

```env
VITE_API_URL=https://<your-api-service>.onrender.com/api/v1
```

After creating the frontend service, configure `CORS_ORIGINS` on the API service to match the frontend's exact HTTPS origin.

The frontend includes a rewrite configuration for client-side routes.

**Deployment note:** Render configuration is documented here, but no live Render production URL has been tested.

## 📁 Repository Structure

```text
Credit-Card-Fraud-Detection/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── database/
│   │   ├── models/
│   │   └── services/
│   ├── migrations/
│   ├── tests/
│   └── wsgi.py
│
├── frontend/
│   ├── public/
│   └── src/
│
├── docs/
│   └── screenshots/
│
├── scripts/
├── src/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

The repository also retains the original Streamlit application and training pipeline files separately from the current anonymous web application.

## 📸 Application Screenshots

## Application Screenshots

### Dashboard
![FraudShield AI Dashboard](docs/screenshots/premium-dashboard.png)

### Dataset Analyzer
![Dataset Analyzer](docs/screenshots/premium-datasets.png)

### Fraud Detection
![Fraud Detection](docs/screenshots/premium-fraud.png)

### AutoML
![AutoML](docs/screenshots/premium-automl.png)

### AI Assistant
![AI Assistant](docs/screenshots/premium-assistant.png)

### Reports
![Reports](docs/screenshots/premium-reports.png)
## 🔒 Security Notes

- Never commit `.env`, API keys, passwords, or private credentials.
- Do not upload private datasets or trained model artifacts to a public repository.
- Use HTTPS for production services.
- Configure CORS with the exact frontend origin.
- Keep workspace URLs and workspace keys private.
- Use secure, private storage for deployment assets.

---

## 👨‍💻 Author

**G. Jaya Chandu**

GitHub: [@jayachandu2005](https://github.com/jayachandu2005)

Project Repository: [Credit Card Fraud Detection](https://github.com/jayachandu2005/Credit-Card-Fraud-Detection)

---

*FraudShield AI – Making transaction analysis smarter through machine learning.*