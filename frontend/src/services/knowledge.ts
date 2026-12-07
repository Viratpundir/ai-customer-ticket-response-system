import { apiRequest, jsonBody } from "@/services/api";
import type {
  DocumentChunksRead,
  DocumentEmbeddingRun,
  DocumentEmbeddingsRead,
  DocumentProcessingRead,
  KnowledgeDocument,
  TextKnowledgeSearchConfiguration,
  TextKnowledgeSearchRequest,
  TextKnowledgeSearchResponse,
  VectorIndexOperation,
  VectorIndexStatus,
} from "@/types/api";

export function listKnowledgeDocuments(signal?: AbortSignal): Promise<KnowledgeDocument[]> {
  return apiRequest<KnowledgeDocument[]>("/knowledge/documents", { signal });
}

export function getKnowledgeDocument(documentId: number, signal?: AbortSignal): Promise<KnowledgeDocument> {
  return apiRequest<KnowledgeDocument>(`/knowledge/documents/${documentId}`, { signal });
}

export function uploadKnowledgeDocument(file: File): Promise<KnowledgeDocument> {
  const formData = new FormData();
  formData.append("file", file);
  return apiRequest<KnowledgeDocument>("/knowledge/documents", {
    method: "POST",
    body: formData,
    timeoutMs: 60_000,
  });
}

export function processKnowledgeDocument(documentId: number): Promise<DocumentProcessingRead> {
  return apiRequest<DocumentProcessingRead>(`/knowledge/documents/${documentId}/process`, {
    method: "POST",
    timeoutMs: 120_000,
  });
}

export function getDocumentChunks(documentId: number, signal?: AbortSignal): Promise<DocumentChunksRead> {
  return apiRequest<DocumentChunksRead>(`/knowledge/documents/${documentId}/chunks`, { signal });
}

export function embedKnowledgeDocument(documentId: number): Promise<DocumentEmbeddingRun> {
  return apiRequest<DocumentEmbeddingRun>(`/knowledge/documents/${documentId}/embed`, {
    method: "POST",
    timeoutMs: 300_000,
  });
}

export function getDocumentEmbeddings(documentId: number, signal?: AbortSignal): Promise<DocumentEmbeddingsRead> {
  return apiRequest<DocumentEmbeddingsRead>(`/knowledge/documents/${documentId}/embeddings`, { signal });
}

export function getDocumentEmbeddingRuns(documentId: number, signal?: AbortSignal): Promise<DocumentEmbeddingRun[]> {
  return apiRequest<DocumentEmbeddingRun[]>(
    `/knowledge/documents/${documentId}/embedding-runs`,
    { signal },
  );
}

export function deleteKnowledgeDocument(documentId: number): Promise<void> {
  return apiRequest<void>(`/knowledge/documents/${documentId}`, { method: "DELETE" });
}

export function getVectorIndexStatus(signal?: AbortSignal): Promise<VectorIndexStatus> {
  return apiRequest<VectorIndexStatus>("/knowledge/index/status", { signal });
}

export function syncVectorIndex(): Promise<VectorIndexOperation> {
  return apiRequest<VectorIndexOperation>("/knowledge/index/sync", {
    method: "POST",
    timeoutMs: 120_000,
  });
}

export function rebuildVectorIndex(): Promise<VectorIndexOperation> {
  return apiRequest<VectorIndexOperation>("/knowledge/index/rebuild", {
    method: "POST",
    timeoutMs: 120_000,
  });
}

export function getKnowledgeSearchConfiguration(signal?: AbortSignal): Promise<TextKnowledgeSearchConfiguration> {
  return apiRequest<TextKnowledgeSearchConfiguration>("/knowledge/search/config", { signal });
}

export function searchKnowledgeText(payload: TextKnowledgeSearchRequest): Promise<TextKnowledgeSearchResponse> {
  return apiRequest<TextKnowledgeSearchResponse>("/knowledge/search/text", {
    method: "POST",
    body: jsonBody(payload),
    timeoutMs: 120_000,
  });
}