# Two-minute assessment demonstration

## Before starting the timer

Install the prerequisites and follow the [fresh setup](../setup/assessment-zip-setup.md),
including `train_solution_model --legacy-v1`. Keep active ML v1, the production
RAG threshold unset and the candidate unpromoted. Ingest exactly the ten guides
in the [full demonstration guide](demonstration-guide.md), process/embed them and
synchronize the isolated FAISS index. Then use that guide's explicit isolated
demo preparation/startup commands. Do not switch a genuine process into demo mode.

Preload the already installed local MiniLM and Ollama `llama3.2:3b` outside the
timer. Prepare an unrelated synthetic ticket with subject "Growing tomatoes"
and description "How do I grow tomatoes?". Show the real results, not a recording
presented as live. If generation takes longer, extend the demonstration honestly.

## Script

| Time | Action and explanation |
| --- | --- |
| 0:00-0:20 | Show dashboard. "React calls FastAPI; SQLite stores review history. TF-IDF suggests a solution, MiniLM/FAISS retrieve evidence, and local Ollama drafts a cited response. This is a synthetic assessment, not production-ready." |
| 0:20-0:40 | Create a synthetic ticket using the password scenario below. Creation succeeds independently of inference. |
| 0:40-1:00 | Observe automatic ML prediction and its saved version/dataset/timestamp. Show that rule suggestions have separate origin/history. Active model must be v1. |
| 1:00-1:20 | Explicitly generate a RAG response. Show the **synthetic demo** label, accepted/excluded evidence and password guide. Explain that standard mode with an unset threshold instead abstains. |
| 1:20-1:40 | Show actual local generation status, cited original draft and evidence snapshots. No citation is fabricated by the application; the draft is not approval. |
| 1:40-1:55 | Edit the final response, open the review dialog and explicitly approve. Show the saved resolved ticket; no external message is sent. |
| 1:55-2:00 | Switch to the prepared unrelated ticket and request RAG. Show insufficient evidence, no generation and no citations. Allow more time if needed. |

Password scenario: use the exact subject/description in the maintained
[synthetic scenarios](../../backend/evaluation/rag_demo_scenarios_v1.json),
case `password`. Use a synthetic customer name and no real contact information.

## Honest boundaries

- The unrelated **RAG** rejection is not a claim that the separate TF-IDF
  classifier rejects all unrelated wording. Both ML models falsely accept the
  additional gardening paraphrase documented in the [ML evaluation](../architecture/ml-pipeline.md).
- Legacy all-84 v1 remains active. The 150-example corpus candidate fits 117
  training rows and scored lower on the common 33-row scenario holdout.
- The demo cutoff is 0.622269, not a calibrated production threshold.
- Multipart answers use independent evidence gates and constrained, cited
  passages; unsupported components receive explicit application-owned abstention.
- Human review is mandatory. Citations prove source identity, not universal
  factual correctness, completeness or protection against prompt injection.
