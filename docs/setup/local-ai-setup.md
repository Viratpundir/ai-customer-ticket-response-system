# Local AI Setup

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

## Solution model

```powershell
cd backend
.\.venv\Scripts\python.exe -m scripts.evaluate_solution_model
.\.venv\Scripts\python.exe -m scripts.train_solution_model
```

Training refuses to overwrite `models/solution_predictor/v1.json`. Use the same scikit-learn version used for training.

## Ollama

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
