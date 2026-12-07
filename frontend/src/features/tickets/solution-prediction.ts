import { skipToken, useQuery, type QueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { ticketQueryKeys } from "@/features/tickets/query-keys";
import { mergeTicketIntoCache } from "@/features/tickets/ticket-cache";
import { notifyApiError } from "@/hooks/use-api-error";
import { getMLSolutionPrediction, getTicket, predictMLSolution } from "@/services/tickets";
import type { MLSolutionPrediction, Ticket } from "@/types/api";

interface PredictionAttempt {
  phase: "pending" | "running" | "successful" | "abstained" | "failed";
  trigger: "automatic" | "manual";
  result: MLSolutionPrediction | null;
  error: Error | null;
  refreshError: Error | null;
}

export function useSolutionPredictionAttempt(ticketId: number) {
  return useQuery<PredictionAttempt | null>({
    queryKey: ticketQueryKeys.solutionPredictionAttempt(ticketId),
    queryFn: skipToken,
    initialData: null,
    enabled: false,
  }).data;
}

export async function refreshSolutionPrediction(queryClient: QueryClient, ticketId: number) {
  const detailKey = ticketQueryKeys.detail(ticketId);
  const predictionKey = ticketQueryKeys.solutionPrediction(ticketId);
  await Promise.all([
    queryClient.cancelQueries({ queryKey: detailKey }),
    queryClient.cancelQueries({ queryKey: predictionKey }),
  ]);
  const previousTicket = queryClient.getQueryData<Ticket>(detailKey);
  const previousPrediction = queryClient.getQueryData<MLSolutionPrediction | null>(predictionKey);
  const [ticket, prediction] = await Promise.all([getTicket(ticketId), getMLSolutionPrediction(ticketId)]);
  if (
    queryClient.getQueryData(detailKey) !== previousTicket ||
    queryClient.getQueryData(predictionKey) !== previousPrediction
  ) {
    throw new Error("The ticket changed while refreshing. Refresh the latest state before retrying.");
  }
  mergeTicketIntoCache(queryClient, ticket, ticket);
  queryClient.setQueryData(predictionKey, prediction);
  await Promise.all([
    queryClient.invalidateQueries({ queryKey: ticketQueryKeys.lists() }),
    queryClient.invalidateQueries({ queryKey: ticketQueryKeys.ragHistory(ticketId) }),
  ]);
  queryClient.setQueryData<PredictionAttempt | null>(
    ticketQueryKeys.solutionPredictionAttempt(ticketId),
    (attempt) => attempt ? { ...attempt, refreshError: null } : null,
  );
}

export function startSolutionPrediction(
  queryClient: QueryClient,
  ticket: Ticket,
  trigger: PredictionAttempt["trigger"],
) {
  const mutationKey = ticketQueryKeys.mutations(ticket.id);
  if (queryClient.isMutating({ mutationKey }) > 0) {
    toast.info("Wait for the current ticket operation before predicting again.");
    return;
  }
  const attemptKey = ticketQueryKeys.solutionPredictionAttempt(ticket.id);
  const attempt: PredictionAttempt = {
    phase: "pending", trigger, result: null, error: null, refreshError: null,
  };
  queryClient.setQueryData(attemptKey, attempt);
  const setAttempt = (patch: Partial<PredictionAttempt>) =>
    queryClient.setQueryData<PredictionAttempt>(attemptKey, (current) => ({ ...attempt, ...current, ...patch }));
  const refresh = async () => {
    try {
      await refreshSolutionPrediction(queryClient, ticket.id);
    } catch (error) {
      const refreshError = error instanceof Error ? error : new Error("Could not refresh the latest ticket.");
      setAttempt({ refreshError });
      toast.error("Could not refresh the latest prediction state", { description: refreshError.message });
    }
  };

  // A cache-owned mutation survives navigation away from the create form.
  const mutation = queryClient.getMutationCache().build<MLSolutionPrediction, Error, void, unknown>(queryClient, {
    mutationKey,
    retry: false,
    mutationFn: async () => {
      await queryClient.cancelQueries({ queryKey: ticketQueryKeys.solutionPrediction(ticket.id) });
      setAttempt({ phase: "running" });
      return predictMLSolution(ticket.id);
    },
    onSuccess: async (result) => {
      setAttempt({ phase: result.abstained ? "abstained" : "successful", result });
      if (result.abstained) toast.info("The local model abstained; the saved suggestion was not changed.");
      else toast.success("Local ML suggestion saved");
      await refresh();
    },
    onError: async (error) => {
      setAttempt({ phase: "failed", error });
      if (trigger === "automatic") toast.error("Ticket created; prediction failed", { description: error.message });
      else notifyApiError(error);
      await refresh();
    },
  });
  // Errors are surfaced by the mutation's shared state and onError handler.
  void mutation.execute().catch(() => undefined);
}
