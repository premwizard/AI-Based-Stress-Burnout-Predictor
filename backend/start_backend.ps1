$ErrorActionPreference = "Stop"
$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run: python -m venv .venv; .\.venv\Scripts\pip.exe install -r requirements.txt"
}
Set-Location $PSScriptRoot
& $VenvPython -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
