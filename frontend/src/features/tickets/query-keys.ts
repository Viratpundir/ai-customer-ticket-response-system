import type { TicketListFilters } from "@/types/api";

export const ticketQueryKeys = {
  all: ["tickets"] as const,
  lists: () => ["tickets", "list"] as const,
  list: (skip: number, limit: number, filters?: TicketListFilters) =>
    ["tickets", "list", filters ? { skip, limit, filters } : { skip, limit }] as const,
  details: () => ["tickets", "detail"] as const,
  detail: (ticketId: number) => ["tickets", "detail", ticketId] as const,
  mutations: (ticketId: number) => ["tickets", "mutations", ticketId] as const,
  ragHistory: (ticketId: number) => ["tickets", "rag-history", ticketId] as const,
  solutionPrediction: (ticketId: number) => ["tickets", "solution-prediction", ticketId] as const,
  solutionPredictionAttempt: (ticketId: number) => ["tickets", "solution-prediction-attempt", ticketId] as const,
  fieldValues: (ticketId: number) => ["tickets", "fields", ticketId] as const,
};

export const fieldQueryKeys = {
  all: ["fields"] as const,
  active: ["fields", "active"] as const,
  definitions: ["fields", "definitions"] as const,
};

export const ragQueryKeys = {
  contextPolicy: ["rag", "context-policy"] as const,
};