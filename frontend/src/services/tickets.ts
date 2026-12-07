import { ApiError, apiRequest, jsonBody } from "@/services/api";
import type {
  CategoryPrediction,
  FinalResponseSubmit,
  MLSolutionPrediction,
  PriorityPrediction,
  ResponseDraft,
  SolutionSuggestion,
  Ticket,
  TicketCreateRequest,
  TicketListResponse,
  TicketListFilters,
  TicketUpdateRequest,
  SuggestionSelection,
} from "@/types/api";

export function listTickets(
  skip = 0,
  limit = 20,
  signal?: AbortSignal,
  filters?: TicketListFilters,
): Promise<TicketListResponse> {
  const query = new URLSearchParams({ skip: String(skip), limit: String(limit) });
  if (filters?.search) query.set("search", filters.search);
  if (filters?.status) query.set("status", filters.status);
  if (filters?.priority) query.set("priority", filters.priority);
  if (filters?.sort) query.set("sort", filters.sort);
  return apiRequest<TicketListResponse>(`/tickets?${query}`, { signal });
}

export function createTicket(payload: TicketCreateRequest): Promise<Ticket> {
  return apiRequest<Ticket>("/tickets", { method: "POST", body: jsonBody(payload) });
}

export function getTicket(ticketId: number, signal?: AbortSignal): Promise<Ticket> {
  return apiRequest<Ticket>(`/tickets/${ticketId}`, { signal });
}

export function updateTicket(
  ticketId: number,
  payload: TicketUpdateRequest,
): Promise<Ticket> {
  return apiRequest<Ticket>(`/tickets/${ticketId}`, {
    method: "PATCH",
    body: jsonBody(payload),
  });
}

export function deleteTicket(ticketId: number): Promise<void> {
  return apiRequest<void>(`/tickets/${ticketId}`, { method: "DELETE" });
}

export function submitFinalResponse(
  ticketId: number,
  payload: FinalResponseSubmit,
): Promise<Ticket> {
  return apiRequest<Ticket>(`/tickets/${ticketId}/final-response`, {
    method: "POST",
    body: jsonBody(payload),
  });
}

export function classifyTicket(ticketId: number): Promise<CategoryPrediction> {
  return apiRequest<CategoryPrediction>(`/tickets/${ticketId}/classify`, {
    method: "POST",
  });
}

export function predictTicketPriority(ticketId: number): Promise<PriorityPrediction> {
  return apiRequest<PriorityPrediction>(`/tickets/${ticketId}/predict-priority`, {
    method: "POST",
  });
}

export function generateTicketSolution(
  ticketId: number,
): Promise<SolutionSuggestion> {
  return apiRequest<SolutionSuggestion>(`/tickets/${ticketId}/generate-solution`, {
    method: "POST",
  });
}

export function generateTicketResponseDraft(
  ticketId: number,
): Promise<ResponseDraft> {
  return apiRequest<ResponseDraft>(`/tickets/${ticketId}/generate-response`, {
    method: "POST",
  });
}

export function predictMLSolution(ticketId: number): Promise<MLSolutionPrediction> {
  return apiRequest<MLSolutionPrediction>(`/tickets/${ticketId}/predict-solution`, { method: "POST" });
}

export function selectTicketSuggestion(ticketId: number, payload: SuggestionSelection): Promise<Ticket> {
  return apiRequest<Ticket>(`/tickets/${ticketId}/active-suggestion`, {
    method: "POST", body: jsonBody(payload),
  });
}

export async function getMLSolutionPrediction(ticketId: number, signal?: AbortSignal): Promise<MLSolutionPrediction | null> {
  try {
    return await apiRequest<MLSolutionPrediction>(`/tickets/${ticketId}/solution-prediction`, { signal });
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return null;
    throw error;
  }
}