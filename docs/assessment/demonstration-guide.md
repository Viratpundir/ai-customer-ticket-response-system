# Demonstration Guide

## Preparation

Use isolated database and storage paths. Upload only synthetic knowledge documents. Do not perform destructive operations against existing data.

## Flow

1. Open the dashboard and confirm backend, Ollama, FAISS, embedding, and solution-model status.
2. Upload one or more files from `sample_knowledge/`.
3. Process the documents and generate embeddings.
4. Synchronize the isolated FAISS index.
5. Create a synthetic password-reset, VPN, billing, refund, or escalation ticket.
6. Run the separate local ML solution prediction.
7. Request a RAG response. With the live threshold unset, verify a saved investigation draft and no LLM call; do not enable an arbitrary threshold for the demo.
8. Review the reported assessment reason and source attribution. Accepted evidence/citations must remain empty when unassessed. A cited positive example requires the separately documented isolated real-integration fixtures.
9. Edit the response and open human approval confirmation.
10. Confirm or cancel without external delivery.
11. Reopen the ticket to verify persisted human text and resolved status.
12. Reload and restart the isolated backend, then reopen the ticket: verify the original RAG draft, assessment/timestamps and exact saved source/citation mapping remain separate from the human final response.

## Speaking points

- The solution model is trained on synthetic labeled examples.
- Similarity is not probability or factual confidence.
- The retrieval threshold should be calibrated on representative real data.
- Citation validation is structural, not semantic entailment proof.
- Existing databases need the explicit additive snapshot migration after a verified backup. Legacy missing metadata must be labelled unavailable, never invented.
- Stale review must refresh the ticket and require renewed confirmation while preserving in-page edits.
- Authentication, authorization, and production privacy controls are outside the assessment implementation.
