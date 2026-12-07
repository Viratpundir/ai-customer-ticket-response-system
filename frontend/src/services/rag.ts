import { apiRequest, jsonBody } from "@/services/api";
import type {
  RAGContextPolicy,
  TicketRAGGenerationRequest,
  TicketRAGGenerationResponse,
} from "@/types/api";

export function getRAGContextPolicy(signal?: AbortSignal): Promise<RAGContextPolicy> {
  return apiRequest<RAGContextPolicy>("/rag/context-policy", { signal });
}

export function generateRagResponse(
  ticketId: number,
  payload: TicketRAGGenerationRequest = {},
): Promise<TicketRAGGenerationResponse> {
  return apiRequest<TicketRAGGenerationResponse>(
    `/tickets/${ticketId}/generate-rag-response`,
    { method: "POST", body: jsonBody(payload), timeoutMs: 120_000 },
  );
}

// TODO: The backend currently exposes no RAG run-history read endpoint.