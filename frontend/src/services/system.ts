import { apiRequest } from "@/services/api";
import type { BackendHealth, EmbeddingRuntimeHealth, OllamaHealth, SolutionModelHealth } from "@/types/api";

export function getBackendHealth(signal?: AbortSignal): Promise<BackendHealth> {
  return apiRequest<BackendHealth>("/health", { signal });
}

export function getOllamaHealth(signal?: AbortSignal): Promise<OllamaHealth> {
  return apiRequest<OllamaHealth>("/llm/health", { signal });
}

export function getEmbeddingRuntimeHealth(signal?: AbortSignal): Promise<EmbeddingRuntimeHealth> {
  return apiRequest<EmbeddingRuntimeHealth>("/embeddings/health", { signal });
}

export function getSolutionModelHealth(signal?: AbortSignal): Promise<SolutionModelHealth> {
  return apiRequest<SolutionModelHealth>("/ml/solution/health", { signal });
}