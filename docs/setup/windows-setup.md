# Windows 11 Setup

## Prerequisites

- Windows 11 and Windows PowerShell
- Python 3.12
- Node.js and npm
- Local Ollama
- CPU resources for Python, PyTorch, embeddings, and Ollama

## Backend

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-embeddings.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Use unique isolated database and storage paths for testing. Do not copy a production database or FAISS directory.

## Frontend

```powershell
cd frontend
npm ci
Copy-Item .env.example .env
npm run dev
```

The default Vite development server is local loopback. Use `DEV_API_PROXY_TARGET=http://127.0.0.1:8000` with `VITE_API_BASE_URL=/api` for same-origin proxying.

## Verification

- Backend health: `http://127.0.0.1:8000/api/health`
- API docs: `http://127.0.0.1:8000/docs`
- Frontend: the URL printed by Vite
