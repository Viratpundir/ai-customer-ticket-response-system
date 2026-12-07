# Local AI Setup

No cloud AI APIs or cloud credentials are required. Initial public model and
package downloads are separate from local inference. See the
[assessment setup](assessment-zip-setup.md) for the complete ordered workflow.

## MiniLM embeddings

Configure the local model directory:

```dotenv
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_MODEL_REVISION=local
EMBEDDING_MODEL_PATH=./models/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu
EMBEDDING_EXPECTED_DIMENSION=384
EMBEDDING_BATCH_SIZE=4
EMBEDDING_WINDOW_OVERLAP_TOKENS=32
```

The model directory must contain local SentenceTransformer files. Set `HF_HUB_OFFLINE=1` for offline execution. Application startup and ordinary tests do not download weights.

After installing the CPU torch wheel and `requirements-embeddings.txt` with
`constraints-windows-py312.txt`, run from `backend` while online:

```powershell
$env:HF_HUB_OFFLINE="0"
.\.venv\Scripts\hf.exe download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir .\models\all-MiniLM-L6-v2 --include "*.json" --include "*.txt" --include "model.safetensors"
$env:HF_HUB_OFFLINE="1"
```

The public download revision pins the files. Keep `EMBEDDING_MODEL_REVISION=local`
as the application's local configuration label.

## Solution model

```powershell
cd backend
.\.venv\Scripts\python.exe -m scripts.evaluate_solution_model
.\.venv\Scripts\python.exe -m scripts.train_solution_model --legacy-v1
.\.venv\Scripts\python.exe -m scripts.train_solution_model
```

The explicit legacy command reproduces the retained all-84 `v1.json` for the unchanged application default; it is not an independent evaluation. Ordinary training creates a separate `v2.json` candidate fitted only on its 117 training rows. Both refuse overwrites. Keep v1 active: v2's grouped holdout accuracy declined; see the [evaluation](../architecture/ml-pipeline.md), including both models' gardening-query limitation. Use the constrained scikit-learn version.

## Ollama

Install Ollama for Windows and start its desktop application, or run
`ollama serve` in a separate terminal if not already running.

```powershell
ollama pull llama3.2:3b
ollama list
```

Configure:

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
```

The backend accepts only loopback Ollama URLs. It can report Ollama availability without downloading a model.
