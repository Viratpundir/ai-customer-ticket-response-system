import { toast } from "sonner";
import { ApiError, ApiTimeoutError } from "@/services/api";

export function notifyApiError(error: unknown): void {
  if (error instanceof ApiTimeoutError) {
    toast.error("The request timed out", { description: error.message });
    return;
  }
  if (error instanceof ApiError) {
    toast.error(error.message || `Request failed (${error.status}).`);
    return;
  }
  toast.error("Something went wrong", {
    description: error instanceof Error ? error.message : "Please try again.",
  });
}