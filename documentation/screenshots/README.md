# Genuine application screenshots

These seven PNGs were captured from the running current React/FastAPI application
on 8 December 2026 using only synthetic ticket displays. No UI mockups, generated
images, edited response overlays or fabricated service indicators were used.
Some captures crop the actual relevant panel for readability.

The screenshot environment was an isolated copy with copied tickets removed
through its API before synthetic demonstrations were created. The genuine
database was never a screenshot write target. Active ML was the retained v1;
explicit RAG profile `synthetic-ten-v1` used the evaluated ten guides, real
MiniLM/384 embeddings, 15-vector FAISS index and local `llama3.2:3b`.

| File | Actual state captured |
| --- | --- |
| [01-dashboard.png](01-dashboard.png) | Real service checks, active ML v1 and synthetic ticket counts |
| [02-tickets.png](02-tickets.png) | Three synthetic tickets, including the resolved password case |
| [03-ml-prediction.png](03-ml-prediction.png) | Password ticket immediately after successful automatic UI-triggered ML prediction |
| [04-provenance.png](04-provenance.png) | Retained ML output and separate saved rule result after an explicit rule action |
| [05-knowledge.png](05-knowledge.png) | Ten processed synthetic guides and compatible 15-vector index |
| [06-rag-evidence.png](06-rag-evidence.png) | Actual local generated draft, accepted password source S1, excluded evidence and passed structural citation validation |
| [07-human-approval.png](07-human-approval.png) | Real explicit review dialog with human-edited text, immediately before confirmation |

After the final capture, **Confirm and resolve** returned HTTP 200 and persisted
the edited final response with resolved status. The original RAG snapshot remained
separate. An unrelated gardening RAG request then returned insufficient evidence,
no generation and no citations. It is not an eighth screenshot.

The positive screenshot run took about 18 seconds; this is one observed latency,
not a performance guarantee. Default safe mode still has an unset threshold and
does not generate from unassessed evidence. These captures demonstrate the
explicit synthetic profile, not a production-ready configuration.
