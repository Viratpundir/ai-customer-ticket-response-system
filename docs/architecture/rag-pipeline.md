# RAG Pipeline

## Document ingestion

Uploaded PDF, TXT, and Markdown files are size-limited and validated. Text is extracted locally, normalized, and split into chunks. PDF page numbers are retained.

## Embeddings

The local SentenceTransformer provider uses CPU MiniLM and 384-dimensional normalized vectors. Long chunks are divided into overlapping model-token windows. Window vectors are averaged and normalized.

## Indexing

FAISS uses `IndexFlatIP`, where inner product is cosine similarity for normalized vectors. Rebuild/sync creates generation-specific files and atomically updates `manifest.json`. The process-local lock protects operations inside one backend process only.

## Retrieval

A ticket query is cleaned and truncated. Eligible current chunk embeddings are compared to the local index. Optional similarity threshold configuration controls whether evidence is assessed as sufficient.

## Response generation

The RAG orchestrator constructs bounded ticket and evidence context, marks document content untrusted, sends the prompt to local Ollama, and validates the returned JSON. Invalid or missing required citations cause retry or a safe failed response.

## Evidence handling

Source snapshots persist rank, filename, page, chunk, similarity, and included-in-prompt status. Citation presence is structural, not proof that the source entails the response.

## Insufficient evidence

If no usable evidence or threshold assessment is available, the system uses a static investigation response and does not call Ollama for a procedural draft.
