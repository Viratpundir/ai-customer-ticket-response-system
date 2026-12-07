import { useQuery } from "@tanstack/react-query";
import { getVectorIndexStatus } from "@/services/knowledge";
import { listTickets } from "@/services/tickets";
import { getBackendHealth, getEmbeddingRuntimeHealth, getOllamaHealth, getSolutionModelHealth } from "@/services/system";
import { ticketQueryKeys } from "@/features/tickets/query-keys";
import { knowledgeQueryKeys } from "@/features/knowledge/query-keys";

export const DASHBOARD_TICKET_LIMIT = 100;

export const dashboardQueryKeys = {
  backendHealth: ["dashboard", "backend-health"] as const,
  tickets: ticketQueryKeys.list(0, DASHBOARD_TICKET_LIMIT),
  ollamaHealth: ["dashboard", "ollama-health"] as const,
  vectorIndex: knowledgeQueryKeys.index,
  embeddings: ["dashboard", "embedding-health"] as const,
  solutionModel: ["dashboard", "solution-model-health"] as const,
};

export function useDashboardBackendHealth() {
  return useQuery({
    queryKey: dashboardQueryKeys.backendHealth,
    queryFn: ({ signal }) => getBackendHealth(signal),
    staleTime: 30_000,
    retry: false,
  });
}

export function useDashboardTickets() {
  return useQuery({
    queryKey: dashboardQueryKeys.tickets,
    queryFn: ({ signal }) => listTickets(0, DASHBOARD_TICKET_LIMIT, signal),
    staleTime: 20_000,
    retry: false,
  });
}

export function useDashboardOllamaHealth() {
  return useQuery({
    queryKey: dashboardQueryKeys.ollamaHealth,
    queryFn: ({ signal }) => getOllamaHealth(signal),
    staleTime: 45_000,
    retry: false,
  });
}

export function useDashboardVectorIndexStatus() {
  return useQuery({
    queryKey: dashboardQueryKeys.vectorIndex,
    queryFn: ({ signal }) => getVectorIndexStatus(signal),
    staleTime: 45_000,
    retry: false,
  });
}

export function useDashboardEmbeddingHealth() {
  return useQuery({ queryKey: dashboardQueryKeys.embeddings, queryFn: ({ signal }) => getEmbeddingRuntimeHealth(signal), staleTime: 45_000, retry: false });
}

export function useDashboardSolutionModelHealth() {
  return useQuery({ queryKey: dashboardQueryKeys.solutionModel, queryFn: ({ signal }) => getSolutionModelHealth(signal), staleTime: 45_000, retry: false });
}