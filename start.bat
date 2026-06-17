@echo off
echo === ASTRA Traffic Command Center ===
echo.
echo [1/2] Starting API server on http://127.0.0.1:8000
start "ASTRA API" cmd /k "cd /d %~dp0 && python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"
timeout /t 3 /nobreak >nul
echo [2/2] Starting frontend on http://127.0.0.1:5173
start "ASTRA UI" cmd /k "cd /d %~dp0frontend && npm run dev"
echo.
echo Open http://127.0.0.1:5173 in your browser
echo API docs: http://127.0.0.1:8000/docs
