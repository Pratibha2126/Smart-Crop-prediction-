# Smart Crop Prediction

A local full-stack project with a React/Vite frontend, Flask REST API, scikit-learn crop classifier, prediction history, optional MongoDB persistence, and a market dashboard.

## Important project status

- **Crop model:** the included training script creates an illustrative synthetic dataset to make the app runnable immediately. Its predictions are for software demonstration only. They are not agronomic advice and must not be used to make planting or financial decisions. Replace the generated data with a trusted, labelled, locally relevant dataset and validate it with agricultural experts before real use.
- **Market dashboard:** starts in clearly-labelled demo mode. The CEDA Swagger documentation page was reachable but did not expose readable endpoint/authentication details in the project setup session. Therefore no CEDA endpoint paths, query parameters, or auth header are guessed. Configure the CEDA values in `.env` only after checking the official docs.
- **Database:** SQLite is used by default so the app runs locally without extra services. Set `MONGO_URI` to use MongoDB instead.

## Requirements

- Windows 10/11
- Python 3.11 recommended
- Node.js LTS and npm
- VS Code (recommended)
- Optional: MongoDB Community Server or MongoDB Atlas

## 1. Backend setup (PowerShell)

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python backend\ml\train_model.py
python backend\app.py
```

If PowerShell blocks activation for this terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Backend: http://127.0.0.1:5000
Health check: http://127.0.0.1:5000/api/health

## 2. Frontend setup

Open a second terminal in the project root:

```powershell
cd frontend
npm install
npm run dev
```

Open the URL Vite prints (normally http://localhost:5173).

## 3. Demo login and history

Register a new account from the app. The password is stored as a hash. SQLite is created automatically at `backend/smart_crop.db` when no MongoDB URI is configured.

## 4. MongoDB

To use MongoDB, start a local MongoDB service or create an Atlas database, then set in `.env`:

```dotenv
MONGO_URI=mongodb://localhost:27017/
MONGO_DATABASE=smart_crop_prediction
```

Restart Flask. The app will use MongoDB collections `users` and `predictions`. If MongoDB is unavailable, Flask will report a database connection error rather than silently pretending data was saved.

## 5. CEDA API integration

Official documentation: https://api.ceda.ashoka.edu.in/documentation/

The market dashboard defaults to sample data. To enable the CEDA proxy, inspect the official Swagger/OpenAPI documentation and fill the exact documented values in `.env`:

- `CEDA_COMMODITIES_PATH`: exact documented commodities endpoint path
- `CEDA_MARKET_DATA_PATH`: exact documented market-data endpoint path
- `CEDA_AUTH_HEADER_NAME`: exact documented authentication header name
- `CEDA_AUTH_PREFIX`: exact documented prefix, if any (leave empty if none)
- `CEDA_API_KEY`: your private key/token
- `MARKET_DEMO_MODE=false`

The backend sends the configured key only from Python. It is never placed in React code. Endpoint parameters are not assumed by this starter; the proxy accepts query parameters and forwards them to the configured path. Confirm the required parameters in CEDA docs before using live data. Do not commit `.env`.

CEDA attribution: “Market data source: CEDA Agri-Market, Ashoka University.” Confirm CEDA's current attribution/licensing terms before public deployment.

## 6. API routes

- `GET /api/health`
- `POST /api/auth/register`
- `POST /api/auth/login`
- `POST /api/predict`
- `GET /api/history` (Bearer token)
- `GET /api/market/commodities`
- `GET /api/market/data` (query parameters are forwarded only when CEDA mode is configured)

## 7. Production checklist

Before deployment:
1. Replace synthetic training data with a credible labelled dataset.
2. Evaluate Decision Tree, Random Forest, KNN and SVM on a leakage-safe split; retain metrics and confusion matrix.
3. Add input-domain checks and expert review of recommendations.
4. Configure real CEDA endpoint/auth details from its current docs and test against live responses.
5. Set a strong `FLASK_SECRET_KEY`, HTTPS, production database, CORS allowlist, rate limiting, logging, backups and secure deployment secrets.
6. Add weather provider integration only after choosing a provider and confirming its API terms.
7. Do not market the demo model as validated or production-ready.

## Project layout

```text
Smart_Crop_Prediction/
├── backend/
│   ├── app.py
│   ├── db.py
│   ├── ml/
│   │   └── train_model.py
│   └── data/
├── frontend/
│   ├── index.html
│   ├── package.json
│   └── src/
│       ├── App.jsx
│       ├── api.js
│       ├── main.jsx
│       └── styles.css
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Free public deployment (no paid subscription)

A Docker deployment bundle is included for Render free web service deployment. Follow `README_DEPLOY_FREE.md`. It requires free GitHub and Render accounts; connect the repository and deploy the included `render.yaml` Blueprint. The app serves the React build and Flask API from the same public URL. Render free services sleep when idle and have ephemeral local storage, so use MongoDB Atlas for persistence.
