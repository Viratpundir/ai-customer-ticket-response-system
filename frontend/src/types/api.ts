export type TicketPriority = "low" | "medium" | "high" | "critical" | "urgent";
export type TicketCategory =
  | "account_access"
  | "billing"
  | "technical_issue"
  | "product_inquiry"
  | "general_inquiry";
export type TicketStatus = "open" | "in_progress" | "resolved" | "closed";
export type DynamicFieldType =
  | "text"
  | "textarea"
  | "number"
  | "dropdown"
  | "date"
  | "checkbox";
export type DynamicScalar = string | number | boolean;

export interface Ticket {
  id: number;
  ticket_number: string;
  customer_name: string;
  subject: string;
  description: string;
  category: string;
  priority: TicketPriority;
  predicted_solution: string | null;
  generated_response: string | null;
  final_response: string | null;
  status: TicketStatus;
  created_at: string;
  updated_at: string;
  review_token: string;
  solution_provenance?: SolutionProvenance | null;
  active_ml_prediction?: MLSolutionPrediction | null;
  last_ml_suggestion?: MLSolutionPrediction | null;
  rule_suggestion_matches_current_input?: boolean | null;
  generated_response_suggestion?: ResponseSuggestionUse | null;
}

export type ActiveSuggestion =
  | { source: "unknown" }
  | { source: "local_ml"; prediction_run_id: number }
  | { source: "rule_based"; rule_result_id: string };

export interface RuleSuggestionSnapshot {
  result_id: string;
  text: string;
  ruleset_id: string;
  ruleset_version: string;
  input_hash: string;
  category: string;
  created_at: string;
}

export interface ResponseSuggestionUse {
  suggestion: ActiveSuggestion;
  suggestion_text: string | null;
  rule_suggestion: RuleSuggestionSnapshot | null;
  response_sha256: string;
  recorded_at: string;
  relationship: "template_input" | "active_at_approval";
}

export interface SolutionProvenance {
  schema_version: 1;
  active: ActiveSuggestion;
  last_rule_suggestion: RuleSuggestionSnapshot | null;
  generated_response: ResponseSuggestionUse | null;
  final_response: ResponseSuggestionUse | null;
}

export interface SuggestionSelection {
  suggestion: Exclude<ActiveSuggestion, { source: "unknown" }>;
  expected_review_token: string;
}

export interface TicketCreateRequest {
  customer_name: string;
  subject: string;
  description: string;
  category: string;
  priority: TicketPriority;
  custom_fields?: Record<string, DynamicScalar | null>;
}

export type TicketUpdateRequest = Partial<
  Pick<
    Ticket,
    "customer_name" | "subject" | "description" | "category" | "priority" | "status"
  >
>;

export interface TicketListResponse {
  tickets: Ticket[];
  total: number;
  skip: number;
  limit: number;
}

export interface FinalResponseSubmit {
  final_response: string;
  expected_updated_at?: string;
  expected_review_token?: string;
  replace_existing?: boolean;
}

export interface CategoryPrediction {
  predicted_category: TicketCategory;
  confidence_score: number;
}

export interface PriorityPrediction {
  predicted_priority: TicketPriority;
  confidence_score: number;
}

export interface SolutionSuggestion {
  predicted_solution: string;
}

export interface MLSolutionPrediction {
  id: number;
  ticket_id: number;
  predicted_solution: string | null;
  model_name: string;
  model_version: string;
  prediction_method: string;
  dataset_version: string;
  dataset_sha256: string;
  similarity: number;
  similarity_threshold: number;
  abstained: boolean;
  matched_example_ids: string[];
  created_at: string;
  matches_current_input: boolean;
  is_current_suggestion: boolean;
}

export interface ResponseDraft {
  generated_response: string;
}

export interface DynamicField {
  id: number;
  field_name: string;
  field_label: string;
  field_type: DynamicFieldType;
  required: boolean;
  options: string[] | null;
  default_value: DynamicScalar | null;
  placeholder: string | null;
  description: string | null;
  is_active: boolean;
  display_order: number;
  created_at: string;
  updated_at: string;
}

export interface DynamicFieldCreateRequest {
  field_name: string;
  field_label: string;
  field_type: DynamicFieldType;
  required?: boolean;
  options?: string[] | null;
  default_value?: DynamicScalar | null;
  placeholder?: string | null;
  description?: string | null;
  is_active?: boolean;
  display_order?: number;
}

export type DynamicFieldUpdateRequest = Partial<DynamicFieldCreateRequest>;

export interface TicketFieldValue {
  field_id: number;
  field_name: string;
  field_label: string;
  field_type: DynamicFieldType;
  field_value: DynamicScalar;
  created_at: string;
  updated_at: string;
}

export interface TicketFieldValuesRead {
  ticket_id: number;
  custom_fields: TicketFieldValue[];
}

export interface TicketFieldValuesUpdate {
  custom_fields: Record<string, DynamicScalar | null>;
}

export type KnowledgeFileType = "pdf" | "txt" | "md";
export type DocumentProcessingStatus = "uploaded" | "processing" | "processed" | "failed";

export interface KnowledgeDocument {
  id: number;
  document_name: string;
  original_filename: string;
  file_type: KnowledgeFileType;
  file_size: number;
  sha256_hash: string;
  processing_status: DocumentProcessingStatus;
  error_message: string | null;
  uploaded_at: string;
  updated_at: string;
}

export interface DocumentChunk {
  id: number;
  document_id: number;
  source_filename: string;
  chunk_index: number;
  chunk_text: string;
  page_number: number | null;
  token_count: number;
  created_at: string;
}

export interface DocumentChunksRead {
  document_id: number;
  chunks: DocumentChunk[];
}

export interface DocumentProcessingRead {
  document: KnowledgeDocument;
  chunks_created: number;
}

export type EmbeddingRunStatus = "processing" | "completed" | "failed";

export interface DocumentEmbeddingRun {
  id: number;
  document_id: number;
  model_name: string;
  model_revision: string;
  config_fingerprint: string;
  dimension: number;
  batch_size: number;
  status: EmbeddingRunStatus;
  chunks_total: number;
  chunks_processed: number;
  error_message: string | null;
  started_at: string;
  completed_at: string | null;
}

export interface DocumentEmbeddingMetadata {
  chunk_id: number;
  version_id: number;
  version_number: number;
  source_hash: string;
  model_name: string;
  model_revision: string;
  config_fingerprint: string;
  dimension: number;
  is_current: boolean;
  created_at: string;
}

export interface DocumentEmbeddingsRead {
  document_id: number;
  embeddings: DocumentEmbeddingMetadata[];
}

export interface VectorIndexStatus {
  available: boolean;
  generation_id: string | null;
  generation_timestamp: string | null;
  vector_count: number;
  embedding_model_identifier: string | null;
  embedding_dimensions: number;
  distance_metric: string;
  compatible: boolean;
  error_message: string | null;
}

export interface VectorIndexOperation {
  generation_id: string;
  vector_count: number;
  rebuilt: boolean;
}

export type RAGRetrievalAssessment =
  | "no_indexed_knowledge"
  | "no_eligible_chunks"
  | "insufficient_evidence"
  | "partial"
  | "results_available";
export type RAGContextAssessment =
  | "no_retrieved_chunks"
  | "no_usable_excerpts"
  | "insufficient_evidence"
  | "partial_evidence"
  | "unassessed"
  | "available_for_review";
export type RAGAbstentionReason =
  | "no_indexed_knowledge" | "no_eligible_chunks" | "no_usable_excerpts"
  | "partial_evidence" | "threshold_not_configured" | "relevance_not_assessed"
  | "below_similarity_threshold" | "insufficient_evidence" | "model_insufficient_evidence";

export interface TicketRAGSourceSnapshot {
  id: number;
  rag_run_id: number;
  chunk_id: number | null;
  document_id: number | null;
  document_filename: string;
  page_number: number | null;
  chunk_index: number;
  rank: number;
  similarity_score: number;
  included_in_prompt: boolean;
  created_at: string;
}

export interface TicketRAGSourceAttribution {
  source_id: string;
  source_record_id: number;
  included_in_prompt: boolean;
}

export interface TicketRAGRunPublicRead {
  id: number;
  ticket_id: number;
  top_k: number;
  retrieval_threshold: number | null;
  retrieval_sufficient: boolean;
  human_investigation_recommended: boolean;
  status: "completed" | "insufficient_evidence";
  embedding_duration_ms: number;
  retrieval_duration_ms: number;
  generation_duration_ms: number;
  total_duration_ms: number;
  created_at: string;
  completed_at: string;
  sources: TicketRAGSourceSnapshot[];
}

export interface TicketRAGGenerationRequest {
  approved_dynamic_field_names?: string[];
}

export interface RAGExecutionMode {
  mode: "standard" | "synthetic_demo" | "unrecorded";
  profile: string | null;
  ollama_model: string | null;
  corpus_sha256: string | null;
  notice: string | null;
}

export interface RAGContextPolicy {
  allowed_dynamic_field_names: string[];
  execution_mode?: RAGExecutionMode;
}

export interface RAGGenerationAttempt {
  request_id: string | null;
  attempt: number;
  validated: boolean;
  validation_error: string | null;
}

export interface TicketRAGGenerationResponse {
  generation_attempts?: RAGGenerationAttempt[];
  request_coverage?: {
    request_id: string;
    request_text: string;
    status: "supported" | "unsupported";
    source_references: string[];
    supporting_quote?: string | null;
    retrieval?: {
      assessment: RAGRetrievalAssessment;
      similarity_threshold: number | null;
      similarity_threshold_met: boolean | null;
      results: TextKnowledgeSearchResult[];
      raw_candidates: TextKnowledgeSearchResult[];
    } | null;
  }[];
  component_drafts?: {
    request_id: string;
    generated_response: string;
    source_references: string[];
  }[];
  original_generated_response?: string | null;
  coverage_assessment_called?: boolean | null;
  execution_mode?: RAGExecutionMode;
  generation_called?: boolean | null;
  citation_validation_status?: "validated" | "not_generated" | "unrecorded";
  excluded_evidence?: TextKnowledgeSearchResult[];
  rag_run: TicketRAGRunPublicRead;
  generated_response: string;
  retrieval_assessment: RAGRetrievalAssessment;
  evidence_assessment: RAGContextAssessment;
  abstention_reason?: RAGAbstentionReason | null;
  accepted_evidence?: { source_id: string; text: string; truncated: boolean }[];
  source_references: string[];
  source_attributions: TicketRAGSourceAttribution[];
}

export interface TicketRAGHistoryRun {
  generation_attempts?: RAGGenerationAttempt[];
  audit_persisted?: boolean | null;
  id: number;
  status: "pending" | "retrieving" | "generating" | "completed" | "insufficient_evidence" | "failed";
  error_code: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface TicketRAGHistory {
  latest_run: TicketRAGHistoryRun | null;
  latest_draft_run: TicketRAGHistoryRun | null;
  response: TicketRAGGenerationResponse | null;
}

export interface BackendHealth {
  status: string;
}

export interface EmbeddingRuntimeHealth {
  model_name: string;
  model_directory_present: boolean;
  dependencies_detected: boolean;
  model_loaded: boolean;
  expected_dimension: number;
}

export interface SolutionModelHealth {
  available: boolean;
  model_name: string | null;
  model_version: string | null;
  dataset_version: string | null;
  prediction_method: string | null;
  error_message: string | null;
}

export interface OllamaHealth {
  available: boolean;
  ollama_version: string | null;
  configured_model: string;
  model_installed: boolean;
  error_message: string | null;
}

export interface TextKnowledgeSearchConfiguration {
  execution_mode?: RAGExecutionMode;
  production_similarity_threshold?: number | null;
  max_query_chars: number;
  default_top_k: number;
  max_top_k: number;
  similarity_threshold: number | null;
}

export interface TextKnowledgeSearchRequest {
  query: string;
  top_k: number;
}

export interface TextKnowledgeSearchResult {
  chunk_id: number;
  document_id: number;
  document_filename: string;
  page_number: number | null;
  chunk_index: number;
  chunk_text: string;
  rank: number;
  similarity_score: number;
}

export interface TextKnowledgeSearchResponse {
  assessment: RAGRetrievalAssessment;
  relevance_assessed: boolean;
  abstention_reason?: RAGAbstentionReason | null;
  similarity_threshold: number | null;
  similarity_threshold_met: boolean | null;
  threshold_rejected_count: number;
  results: TextKnowledgeSearchResult[];
  raw_candidates: TextKnowledgeSearchResult[];
  accepted_evidence: TextKnowledgeSearchResult[];
  evidence_sufficient: boolean;
}

export interface TicketListFilters {
  search?: string;
  status?: TicketStatus;
  priority?: TicketPriority;
  sort?: "newest" | "oldest" | "priority_high" | "priority_low";
}