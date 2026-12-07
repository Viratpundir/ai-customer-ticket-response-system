import { apiRequest, jsonBody } from "@/services/api";
import type {
  RAGContextPolicy,
  TicketRAGGenerationRequest,
  TicketRAGGenerationResponse,
  TicketRAGHistory,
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

export function getRagHistory(ticketId: number, signal?: AbortSignal): Promise<TicketRAGHistory> {
  return apiRequest<TicketRAGHistory>(`/tickets/${ticketId}/rag-response`, { signal });
}