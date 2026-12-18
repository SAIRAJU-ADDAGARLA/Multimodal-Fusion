# Installation Guide (Windows 11)

## Prerequisites
- Python 3.11 (64-bit)
- Node.js 18+ and npm
- Git for Windows

## Quick Start (Recommended)
Double-click `run_project.bat` in `c:\Users\saira\team-15A\histopathology-ai\` (or run `.\run_project.bat` in PowerShell).

## Manual Installation
### 1. Environment Configuration
```powershell
cd c:\Users\saira\team-15A\histopathology-ai
Copy-Item .env.example .env
```

### 2. Backend Setup
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
pip install numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2 scipy==1.14.1 opencv-python-headless==4.10.0.84 matplotlib==3.9.2 reportlab==4.2.5 tifffile==2024.9.20
```
*(Optional for `.svs`/`.ndpi` whole-slide formats: install `openslide-python` + native OpenSlide Windows DLLs, or `tiatoolbox`.)*

### 3. Frontend Setup
```powershell
cd ..\frontend
npm install
```

### 4. Running Locally
Backend: `uvicorn app.main:app --reload --host 127.0.0.1 --port 8000` (from `backend/` with `.venv` active)  
Frontend: `npm run dev` (from `frontend/`)

### 5. Docker Deployment
```powershell
docker compose up --build
```
- Frontend: `http://localhost:8080`
- Backend API: `http://localhost:8000/docs`

### 6. Google Colab GPU Training
Upload the repository (or clone from GitHub) in Google Colab, switch runtime to **T4 GPU**, and run `notebooks/02_colab_training.ipynb`. Place downloaded `.pt` checkpoints into `histopathology-ai/models/`.
