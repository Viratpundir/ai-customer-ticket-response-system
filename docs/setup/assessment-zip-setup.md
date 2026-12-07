# NTT DATA assessment: source-only Windows setup

This is a local email-ZIP submission, not a deployment. Extract the single
`AI-Customer-Ticket-Response-System` project directory into a **new directory**.
Do not copy an old database, uploads, environment file, trained model or FAISS
index into it. No generated runtime files are supplied.

All ML, embeddings and LLM inference run locally. **No cloud AI API or cloud API
key is required.** Initial public package/model downloads require internet
access, or separately prepared compatible offline packages. No customer data
needs to be sent to a cloud AI service.

## 1. Prerequisites

- Windows x64, PowerShell 5.1 or later, Python 3.12 x64.
- Node.js 24 LTS and npm. The audit host uses Node 24.16.0/npm 11.13.0.
  Locked Vitest requires Node `^22.12.0 || ^24.0.0 || >=26.0.0`;
  use the tested Node 24 family rather than Node 18/20.
- Ollama for Windows, installed from <https://ollama.com/download/windows>.
- Native `curl.exe` 7.76 or later for the multipart example; the PowerShell `curl` alias is
  not equivalent. The Knowledge UI/OpenAPI upload is an alternative.
- Recommend 16 GB RAM and 10 GB free disk for local dependencies/models;
  these are planning estimates, not certified minimums. A GPU is not required.
- If native DLL imports fail, install the Microsoft Visual C++ x64
  Redistributable from Microsoft's official distribution.

Check the installed tools:

```powershell
py -3.12 --version
node --version
npm --version
curl.exe --version
ollama --version
```

The Python constraints record the tested Windows/Python 3.12 versions. They
are not a universal OS lock or a hash-verified wheel bundle. The frontend
lockfile supplies exact npm resolution/integrities. Do not copy virtual
environments or dependency directories from another machine.

Python 3.12 is required for this documented installation: the pinned NumPy
2.5.5 and SciPy 1.18.1 distributions require Python >=3.12, and the constrained
environment was verified on Python 3.12. Do not interpret older backend
instructions as certification of a Python 3.11 installation.

## 2. Install backend dependencies

Open PowerShell **in the extracted project root**. Use explicit virtualenv
executables; activation and execution-policy changes are unnecessary.

```powershell
$ErrorActionPreference = "Stop"
$Project = (Get-Location).Path
Set-Location (Join-Path $Project "backend")
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Virtualenv creation failed." }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Backend dependency installation failed." }
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt torch --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw "CPU PyTorch installation failed." }
.\.venv\Scripts\python.exe -m pip install -c constraints-windows-py312.txt -r requirements-embeddings.txt
if ($LASTEXITCODE -ne 0) { throw "Embedding dependency installation failed." }
.\.venv\Scripts\python.exe -m pip check
if ($LASTEXITCODE -ne 0) { throw "Dependency consistency check failed." }
Copy-Item .env.example .env
```

PowerShell 5.1 does not stop automatically on a failing native executable;
the explicit exit checks above are intentional. The root environment template
is a pointer; the application reads `backend\.env` when run from `backend`.
Keep the retrieval threshold unset. Do not use any existing genuine database.

## 3. Initialize fresh SQLite and train local ML

Continue in `backend`. Database initialization creates the parent directory and
all tables, including the nullable RAG snapshot column. Fresh installations do
**not** need the old-database migration.

```powershell
if (Test-Path .\data\tickets.db) { throw "Database already exists. Use a fresh extraction or inspect it; do not overwrite it." }
.\.venv\Scripts\python.exe -c "from app.core.config import get_settings; from app.db.session import create_database_engine; from app.db.init_db import initialize_database; engine=create_database_engine(get_settings().database_url); initialize_database(engine); engine.dispose(); print('Fresh database initialized.')"
if ($LASTEXITCODE -ne 0) { throw "Database initialization failed." }
.\.venv\Scripts\python.exe -m scripts.evaluate_solution_model
if ($LASTEXITCODE -ne 0) { throw "Solution evaluation failed." }
.\.venv\Scripts\python.exe -m scripts.train_solution_model --legacy-v1
if ($LASTEXITCODE -ne 0) { throw "Legacy v1 reproduction failed." }
.\.venv\Scripts\python.exe -m scripts.train_solution_model
if ($LASTEXITCODE -ne 0) { throw "Solution training failed." }
```

The explicit `--legacy-v1` command reproduces the retained original all-84
artifact at `backend\models\solution_predictor\v1.json` for the default app.
It is a legacy reproduction, not an independent evaluation.
The ordinary command uses the 150-example synthetic corpus, fits only its 117 training rows
and creates `backend\models\solution_predictor\v2.json`, preserving 33 evaluation
rows outside fitting. It refuses to overwrite an existing
artifact. This TF-IDF word/character nearest-neighbor solution model is separate
from MiniLM and Ollama. Reuse the constrained scikit-learn version to load it.
The application's default still selects `v1.json`; **keep that selection**.
The v2 candidate is not promoted. Its lower grouped holdout accuracy is
documented in the [ML evaluation](../architecture/ml-pipeline.md); it is not
automatically promoted.
No training artifact or pre-populated database belongs in the email ZIP.

For upgrading an existing database, follow the separate
[backup/migration contract](../../backend/README.md#persisted-rag-results-and-existing-database-upgrade),
not the fresh-install commands above.

## 4. Download the local embedding model

Continue in `backend`, online for this step only. Download the public revision
used by the evaluated corpus; exclude redundant ONNX, OpenVINO, TensorFlow and
alternative weight exports.

```powershell
$env:HF_HUB_OFFLINE = "0"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
.\.venv\Scripts\hf.exe download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir .\models\all-MiniLM-L6-v2 --include "*.json" --include "*.txt" --include "model.safetensors"
if ($LASTEXITCODE -ne 0) { throw "MiniLM download failed." }
$env:HF_HUB_OFFLINE = "1"
```

Keep the template's CPU/384-dimensional embedding settings and
`EMBEDDING_MODEL_REVISION=local`. The public download revision above pins the
files; `local` is the application's local configuration label. Runtime inference
uses the local directory and `local_files_only=True`, never an automatic model
download. The main float32 weights are approximately 87 MiB, outside the ZIP.

## 5. Start Ollama and install its model

Start the Ollama Windows application. Alternatively, in a separate terminal,
run `ollama serve` and leave it open. Do not start a second listener if Ollama is
already running. Then run:

```powershell
ollama pull llama3.2:3b
if ($LASTEXITCODE -ne 0) { throw "Ollama model download failed." }
ollama list
Invoke-RestMethod http://127.0.0.1:11434/api/version
```

The backend template uses `http://127.0.0.1:11434` and `llama3.2:3b`.
Weights require a separate multi-gigabyte download. The tag is not an immutable
model digest; record the ID from `ollama list` for repeatable comparisons.
Model outputs are stochastic and exact wording is not guaranteed.

## 6. Install frontend dependencies

In the original installation terminal, `$Project` still points at the extracted
root. If using a new terminal instead, open it at that root first and set
`$Project = (Get-Location).Path`.

```powershell
Set-Location (Join-Path $Project "frontend")
npm ci
if ($LASTEXITCODE -ne 0) { throw "Frontend dependency installation failed." }
Copy-Item .env.example .env
```

Vite explicitly loads the environment file for its development proxy. The
template contains `VITE_API_BASE_URL=/api` and
`DEV_API_PROXY_TARGET=http://127.0.0.1:8000`. A process-environment proxy override
still takes precedence. Do not place secrets in `VITE_*` variables.

## 7. Start the application

**Backend terminal**, opened at extracted project root:

```powershell
Set-Location .\backend
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Frontend terminal**, also opened at extracted project root:

```powershell
Set-Location .\frontend
npm run dev -- --port 5173 --strictPort
```

Keep both terminals open. No deployment, hosting account or cloud AI API is
needed. Verify from a third terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod http://127.0.0.1:5173/api/health
Invoke-RestMethod http://127.0.0.1:8000/api/llm/health
Invoke-RestMethod http://127.0.0.1:8000/api/embeddings/health
Invoke-RestMethod http://127.0.0.1:8000/api/ml/solution/health
```

Health must return `{"status":"ok"}` through both API URLs, not frontend HTML.
Open <http://127.0.0.1:5173> and <http://127.0.0.1:8000/docs>.
`/health` without `/api` is not the registered backend health route. Embedding
health does not itself load the model; the embedding operation below proves
real inference. An unavailable FAISS index before ingestion is expected.

## 8. Upload, process, embed and synchronize the evaluated corpus

Use the Knowledge UI or the API below. The ZIP preserves the five older numbered
samples unchanged. **Do not upload them for the v2 evaluation**: their content,
filenames and refund-policy assumptions differ.

The reproducible ten-document v2 corpus is:

- The five `.md` files in `sample_knowledge\evaluated_baseline`.
- The five non-numbered `.md` files directly in `sample_knowledge`
  (MFA, VPN comparison, payment reconciliation, cancellation and handoff).

All are explicitly synthetic source articles, not real company policy or
operational ticket data. The evaluated baseline contains no refund eligibility
window. Do not upload all fifteen articles recursively into the same evaluation.

In a third PowerShell terminal opened at the extracted project root:

```powershell
$ErrorActionPreference = "Stop"
$Api = "http://127.0.0.1:8000/api"
$Files = @(
  Get-ChildItem .\sample_knowledge\evaluated_baseline\*.md | Sort-Object Name
  Get-ChildItem .\sample_knowledge\*.md | Where-Object { $_.Name -notmatch '^\d{2}_' } | Sort-Object Name
)
if ($Files.Count -ne 10) { throw "Expected exactly ten evaluated articles." }
$Existing = Invoke-RestMethod "$Api/knowledge/documents"
if (@($Existing).Count -ne 0) { throw "Use an empty assessment knowledge library; do not delete or overwrite existing documents." }
foreach ($File in $Files) {
  $UploadedJson = & curl.exe --fail-with-body --silent --show-error --form "file=@$($File.FullName)" "$Api/knowledge/documents"
  if ($LASTEXITCODE -ne 0) { throw "Upload failed: $($File.Name)" }
  $Document = $UploadedJson | ConvertFrom-Json
  $Processed = Invoke-RestMethod -Method Post "$Api/knowledge/documents/$($Document.id)/process"
  if ($Processed.document.processing_status -ne "processed") { throw "Processing failed: $($File.Name)" }
  $Embedding = Invoke-RestMethod -Method Post "$Api/knowledge/documents/$($Document.id)/embed"
  if ($Embedding.status -ne "completed" -or $Embedding.dimension -ne 384 -or $Embedding.chunks_processed -ne $Processed.chunks_created) { throw "Embedding failed: $($File.Name)" }
  Write-Output "$($File.Name): $($Processed.chunks_created) chunks, $($Embedding.chunks_processed) embeddings"
}
Invoke-RestMethod -Method Post "$Api/knowledge/index/sync"
Invoke-RestMethod "$Api/knowledge/index/status"
Invoke-RestMethod "$Api/knowledge/search/config"
Invoke-RestMethod -Method Post "$Api/knowledge/search/text" -ContentType "application/json" -Body '{"query":"How do I reset a forgotten password?","top_k":5}'
```

With the documented defaults, expect **10 processed documents, 15 chunks,
15 current real embeddings and 15 vectors at dimension 384**. FAISS is created
from SQLite embeddings, not an included index. Synchronization is explicit and
idempotent. If the upload loop is interrupted, inspect the existing document IDs
and resume processing/embedding through the UI rather than uploading duplicates
or deleting data. Do not run these commands against a genuine knowledge library.

## 9. Ticket, prediction, RAG and human approval

In the UI:

1. Create a synthetic password-recovery ticket.
2. Observe automatic ML prediction progress and review its separate trained-model suggestion. **Predict ML solution** remains available for manual retries; prediction failure does not undo ticket creation.
3. Use Knowledge search to inspect ranked candidates.
4. Select **Generate grounded AI response**. With the intentionally unset live
   threshold, expect `insufficient_evidence`, an investigation draft, no accepted
   evidence/citations and **no Ollama generation call**. Health/model checks
   are separate and may contact Ollama. This is correct safety behavior.
5. Edit the final-response field as a human; generation alone must not approve it.
6. Select review, inspect the current draft and explicitly confirm resolution.
7. Reopen/reload: the final text persists separately from the original RAG result.
8. Repeat VPN, duplicate payment, unknown refund eligibility and unrelated cases.
   Never promise a refund/reversal/date without authorized evidence.

Historical positive, cited Ollama generation was verified in isolated integration
tests, not by enabling an arbitrary live threshold. The Phase 14 read-only check
confirmed the live threshold is still unset. The separately configured
[isolated experimental profile](../assessment/demonstration-guide.md#isolated-experimental-profile)
is now available without changing that default. Multipart review drafts explicitly
decline unsupported parts and preserve original model text separately. Independent
component retrieval and verified answer passages cover both-supported expired-link
guidance without changing the cutoff; review-only flag consistency is application-enforced. Automatic
post-create ML and durable rule-origin snapshots are implemented. Fresh databases
include the nullable column; existing databases require the
[separately approved backup and migration](../../backend/README.md#independent-suggestion-provenance-and-existing-database-upgrade).
These setup steps never migrate an existing genuine database automatically. See the
[workflow/provenance contract](../architecture/ticket-prediction-workflow-proposal.md).
Stale content requires renewed review. Structural citations do not guarantee
factual support.

## 10. Tests and evaluation

Ordinary backend tests use temporary databases; real-model tests are opt-in.
From `backend`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -ra
```

For the complete real-integration run, first finish the ten-document ingestion
above using the fresh copy's default `data`/`models` paths. Keep its backend
running. Reports stay outside the source tree:

```powershell
$EvaluationReport = Join-Path $env:TEMP ("ntt-retrieval-" + [guid]::NewGuid().ToString("N") + ".json")
$ReviewReport = Join-Path $env:TEMP ("ntt-review-" + [guid]::NewGuid().ToString("N") + ".json")
.\.venv\Scripts\python.exe -m scripts.evaluate_uploaded_knowledge --dataset evaluation\uploaded_knowledge_relevance_v2.json --json-report "$EvaluationReport"
if ($LASTEXITCODE -ne 0) { throw "Retrieval evaluation failed." }
$env:RUN_LOCAL_OLLAMA_RAG_TEST = "1"
$env:RUN_LOCAL_RAG_REVIEW_TESTS = "1"
$env:RUN_LOCAL_E2E_RAG_TEST = "1"
$env:OLLAMA_LIVE_SMOKE = "1"
$env:LOCAL_RAG_EVALUATION_REPORT = $EvaluationReport
$env:LOCAL_RAG_REVIEW_REPORT = $ReviewReport
try {
  .\.venv\Scripts\python.exe -m pytest -q -ra --tb=short
  if ($LASTEXITCODE -ne 0) { throw "Backend tests failed; inspect output." }
} finally {
  Remove-Item Env:RUN_LOCAL_OLLAMA_RAG_TEST, Env:RUN_LOCAL_RAG_REVIEW_TESTS, Env:RUN_LOCAL_E2E_RAG_TEST, Env:OLLAMA_LIVE_SMOKE, Env:LOCAL_RAG_EVALUATION_REPORT, Env:LOCAL_RAG_REVIEW_REPORT
}
```

The review fixture copies only this fresh database/index into temporary storage
and uses a measured **test-only** boundary. It checks matching FAISS generation
and never changes the running application's threshold or approves its tickets.
Skip counts must be reported honestly if local prerequisites are unavailable.

From `frontend`:

```powershell
npm test
npm run typecheck
npm run lint
npm run build
```

Build output, test caches and generated reports are not submission contents.
See [troubleshooting](troubleshooting.md) and
[assessment limitations](../../ASSESSMENT_AUDIT.md). Authentication,
authorization, tenant isolation and deployment security are not implemented;
keep services bound to loopback. No production-readiness claim is made.
