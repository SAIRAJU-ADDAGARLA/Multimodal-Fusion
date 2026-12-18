@echo off
setlocal EnableExtensions

title Histopathology AI - Launcher
set "PROJECT_ROOT=%~dp0"
set "BACKEND_DIR=%PROJECT_ROOT%backend"
set "FRONTEND_DIR=%PROJECT_ROOT%frontend"
set "BACKEND_PYTHON=%BACKEND_DIR%\.venv\Scripts\python.exe"

echo ============================================================
echo   Histopathology AI - Starting Full Project
echo ============================================================
echo.

REM Ensure local .env exists
if not exist "%PROJECT_ROOT%.env" (
    if exist "%PROJECT_ROOT%.env.example" (
        copy /Y "%PROJECT_ROOT%.env.example" "%PROJECT_ROOT%.env" >nul
        echo [INFO] Created .env from .env.example
    )
)

REM Verify backend virtual environment
if not exist "%BACKEND_PYTHON%" (
    echo [ERROR] Backend virtual environment not found:
    echo         %BACKEND_PYTHON%
    echo.
    echo Run these commands first:
    echo   cd backend
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

REM Verify frontend dependencies
if not exist "%FRONTEND_DIR%\node_modules" (
    echo [ERROR] Frontend node_modules not found:
    echo         %FRONTEND_DIR%\node_modules
    echo.
    echo Run these commands first:
    echo   cd frontend
    echo   npm install
    echo.
    pause
    exit /b 1
)

echo [1/3] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "Histopathology AI - Backend (8000)" /D "%BACKEND_DIR%" cmd /k ".venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"

timeout /t 3 /nobreak >nul

echo [2/3] Starting React Frontend on http://127.0.0.1:5173 ...
start "Histopathology AI - Frontend (5173)" /D "%FRONTEND_DIR%" cmd /k "npm run dev -- --host 127.0.0.1 --port 5173"

timeout /t 3 /nobreak >nul

echo [3/3] Opening browser at http://127.0.0.1:5173 ...
start "" "http://127.0.0.1:5173"

echo.
echo ============================================================
echo   Project Launched!
echo   - Frontend UI  : http://127.0.0.1:5173
echo   - Backend Docs : http://127.0.0.1:8000/docs
echo   - Health Check : http://127.0.0.1:8000/api/health
echo.
echo   To stop the app, close the Backend and Frontend windows
echo   (or press Ctrl+C inside each window).
echo ============================================================
echo.
pause
endlocal
