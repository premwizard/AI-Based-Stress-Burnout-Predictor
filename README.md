# AI-Based Stress & Burnout Predictor

A privacy-first, Pure-ML desktop and web analytics system that predicts **Stress Level**, **Burnout Risk**, **Mental Fatigue**, and **Productivity Score** from keyboard dynamics, mouse kinematics, idle patterns, rage clicks, and microphone-derived typing pressure.

## Architecture

- **Privacy-Safe Desktop Collector (`backend/app/collector/`)**
  - Captures OS-wide keystroke timing metadata mapped strictly to abstract `KeyCategory` classes (`ALPHA`, `BACKSPACE`, `MODIFIER`, etc.). **Never records raw characters or typed text.**
  - Auto-pauses when sensitive windows are active (password managers, private/incognito browsers, lock screens).
  - Processes microphone audio in RAM only to extract keystroke-aligned RMS/peak pressure envelopes; raw PCM audio is immediately discarded.
- **Behavioral Feature Engine (`backend/app/features/`)**
  - Computes sliding-window features (default 30s window): typing speed variation, error correction bursts, Savitzky-Golay mouse velocity/acceleration/jerk + normalized jerk, path tortuosity, rage-click clusters, active/idle ratios, and audio typing pressure.
- **Pure ML Training & Explainability (`backend/app/ml/`)**
  - `LightGBM` multi-target regressors with `RobustScaler`, `GroupKFold` session-level cross-validation, optional `Optuna` hyperparameter search, and `SHAP` (`TreeExplainer`) behavioral attributions.
- **FastAPI + WebSocket Backend (`backend/app/api/`)**
  - Real-time telemetry loop, calibration ingestion, SQLite WAL storage, Parquet export, and model training endpoints.
- **React + TypeScript Dashboard (`frontend/`)**
  - Live Monitor (4 AI score gauges, Recharts time-series, SHAP drivers), Calibration & Labeling Lab, and Pure ML Training Studio.

## Running the Project

### 1. Backend API (Port 8000)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Dashboard (Port 5173)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

### 3. Running Tests & Build Verification

```powershell
# Backend tests (14 unit & integration tests)
cd backend
.\.venv\Scripts\python.exe -m pytest -v

# Frontend type-check & production build
cd frontend
npm run build
```
