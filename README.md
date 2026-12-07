# AI-Based Stress & Burnout Predictor

A privacy-first, pure-ML desktop and web analytics system that predicts **Stress Level**, **Burnout Risk**, **Mental Fatigue**, and **Productivity Score** from keyboard dynamics, mouse kinematics, idle patterns, rage clicks, and microphone-derived typing pressure.

## Architecture (Milestone 1)

- **Privacy-Safe Desktop Collector (`backend/app/collector/`)**
  - Captures OS-wide keystroke timing metadata mapped strictly to abstract `KeyCategory` classes (`ALPHA`, `BACKSPACE`, `MODIFIER`, etc.). **Never records raw characters or typed text.**
  - Auto-pauses when sensitive windows are active (password managers, private/incognito browsers, lock screens).
  - Processes microphone audio in RAM only to extract keystroke-aligned RMS/peak pressure envelopes; raw PCM audio is immediately discarded.
- **Behavioral Feature Engine (`backend/app/features/`)**
  - Computes sliding-window features (default 30s window, 15s step): typing speed variation, error correction bursts, mouse velocity/acceleration/jerk, path tortuosity, rage-click clusters, idle vs. active ratios, and typing impact pressure.
- **Storage & Dataset Pipeline (`backend/app/storage/`)**
  - Local-first `SQLite` database for sessions, feature windows, and ground-truth labels, plus `Parquet` export for pure-ML training (`LightGBM` / `PyTorch`).

## Setup & Tests (Backend)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
```
