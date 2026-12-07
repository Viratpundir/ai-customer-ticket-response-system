# Windows 11 Setup

For an extracted NTT DATA email-ZIP submission, follow the
[complete source-only setup](assessment-zip-setup.md) in order. It includes
database/model initialization and the exact evaluated knowledge corpus; no
deployment or pre-populated runtime data is required.

## Prerequisites

- Windows 11 and Windows PowerShell
- Python 3.12
- Node.js 24 LTS and npm (tested: 24.16.0 / 11.13.0)
- Local Ollama
- CPU resources for Python, PyTorch, embeddings, and Ollama

## Backend

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt -r requirements-embeddings.txt
.\.venv\Scripts\python.exe -m pip check
Copy-Item .env.example .env
```

Before starting, initialize the fresh database, train the solution model and
download MiniLM using the [complete guide](assessment-zip-setup.md).
Do not copy a genuine database or FAISS directory. Then, from `backend`:

```powershell
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Frontend

Open a **new terminal at the extracted project root**, not inside `backend`:

```powershell
cd frontend
npm ci
Copy-Item .env.example .env
npm run dev -- --port 5173 --strictPort
```

The default Vite development server is local loopback. Use `DEV_API_PROXY_TARGET=http://127.0.0.1:8000` with `VITE_API_BASE_URL=/api` for same-origin proxying.

## Verification

- Backend health: `http://127.0.0.1:8000/api/health`
- API docs: `http://127.0.0.1:8000/docs`
- Frontend: the URL printed by Vite
