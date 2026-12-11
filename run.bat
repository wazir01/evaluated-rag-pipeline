@echo off
REM ===== Evaluated RAG dashboard =====
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [setup] creating virtual environment...
  "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv .venv
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install -r requirements.txt
)

echo.
echo   EvalRAG dashboard  ->  http://localhost:8003
echo   (make sure 'ollama serve' is running)
echo.

.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8003
