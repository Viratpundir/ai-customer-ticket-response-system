import type { RAGAbstentionReason } from "@/types/api";

const abstentionMessages: Record<RAGAbstentionReason, string> = {
  no_indexed_knowledge: "No indexed knowledge was available for this request.",
  no_eligible_chunks: "No eligible knowledge chunks were available for this request.",
  no_usable_excerpts: "Retrieved sources contained no usable evidence excerpts.",
  partial_evidence: "Only partial evidence was available; the evidence gate did not pass.",
  threshold_not_configured: "Relevance is unassessed because no similarity threshold is configured.",
  relevance_not_assessed: "Relevance was not assessed for these results.",
  below_similarity_threshold: "No candidates passed the configured similarity threshold.",
  insufficient_evidence: "The backend reported insufficient evidence for generation.",
  model_insufficient_evidence: "The local model reported insufficient evidence to answer.",
};

export function abstentionMessage(reason: RAGAbstentionReason | null | undefined): string | null {
  return reason ? abstentionMessages[reason] : null;
}

const failureMessages: Record<string, string> = {
  embedding_failed: "Embedding provider is unavailable.",
  embedding_config_mismatch: "Embedding configuration is incompatible with the knowledge index.",
  faiss_unavailable: "Knowledge retrieval failed because the FAISS index is unavailable.",
  ollama_unavailable: "Local generation service is unavailable.",
  ollama_model_missing: "Configured local model is not installed.",
  ollama_timeout: "Local generation timed out.",
  ollama_failed: "Local generation failed.",
  ollama_malformed_response: "Local generation returned an invalid response.",
  malformed_model_output: "Generated response did not meet the required format.",
  incomplete_request_coverage: "Local model could not establish complete request coverage. No draft was saved; retry or review manually.",
  missing_required_citations: "Generated response omitted required source references.",
  invalid_citations: "Generated response contained invalid source references.",
  invalid_context: "Retrieved evidence could not be validated.",
  prompt_too_large: "Ticket and evidence exceed the supported prompt size.",
  persistence_failed: "RAG result could not be saved.",
};

export function ragFailureMessage(code: string | null): string {
  return code && failureMessages[code] ? failureMessages[code] : "The backend recorded a failed RAG run.";
}
