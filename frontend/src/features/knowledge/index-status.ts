import type { VectorIndexStatus } from "@/types/api";

export function indexStatusLabel(status: VectorIndexStatus): string {
  if (!status.available) {
    return status.error_message === "FAISS index manifest is missing."
      ? "No index manifest"
      : "Index unavailable";
  }
  if (!status.compatible) return "Incompatible";
  return status.vector_count === 0 ? "Compatible, empty" : "Available and compatible";
}