import { useIsMutating, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  Bot,
  CheckCheck,
  ClipboardList,
  Lightbulb,
  Sparkles,
} from "lucide-react";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { notifyApiError } from "@/hooks/use-api-error";
import {
  classifyTicket,
  getMLSolutionPrediction,
  generateTicketSolution,
  predictTicketPriority,
} from "@/services/tickets";
import { ticketQueryKeys } from "@/features/tickets/query-keys";
import { mergeTicketIntoCache, refreshTicketInCache } from "@/features/tickets/ticket-cache";
import { refreshSolutionPrediction, startSolutionPrediction, useSolutionPredictionAttempt } from "@/features/tickets/solution-prediction";
import { TicketRagResponsePanel } from "@/features/tickets/TicketRagResponsePanel";
import { TicketSuggestionProvenance } from "@/features/tickets/TicketSuggestionProvenance";
import type {
  CategoryPrediction,
  PriorityPrediction,
  SolutionSuggestion,
  Ticket,
} from "@/types/api";

function confidenceLabel(confidence: number): string {
  return `${Math.round(confidence * 100)}% rule strength (not a probability)`;
}

function AIWorkspaceSection({
  icon: Icon,
  label,
  value,
  note,
  actionLabel,
  onAction,
  disabled,
  pending,
  error,
  success,
  resultDetail,
  status,
}: {
  icon: typeof Sparkles;
  label: string;
  value: string;
  note: string;
  actionLabel?: string;
  onAction?: () => void;
  disabled?: boolean;
  pending?: boolean;
  error?: Error | null;
  success?: boolean;
  resultDetail?: string;
  status?: string;
}) {
  return (
    <section aria-label={label} className="p-5 sm:px-6">
      <div className="flex items-start gap-3">
        <Icon aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
        <div className="min-w-0 flex-1">
          <h3 className="text-sm font-semibold">{label}</h3>
          <p className="mt-2 whitespace-pre-wrap break-words text-sm leading-6">{value}</p>
          <p className="mt-2 text-xs leading-5 text-muted-foreground">{note}</p>
          {status && <p className="mt-2 text-xs font-medium" role="status">{status}</p>}
          {resultDetail && (
            <p className="mt-2 text-xs font-medium text-success">{resultDetail}</p>
          )}
          {success && !resultDetail && (
            <p className="mt-2 text-xs font-medium text-success">Saved to this ticket.</p>
          )}
          {error && (
            <p className="mt-2 flex items-start gap-1.5 text-xs text-danger" role="alert">
              <AlertCircle aria-hidden="true" className="mt-0.5 size-3.5 shrink-0" />
              {error.message}
            </p>
          )}
          {actionLabel && onAction && (
            <Button
              className="mt-3"
              disabled={disabled || pending}
              onClick={onAction}
              size="sm"
              variant="outline"
            >
              {pending ? "Working…" : actionLabel}
            </Button>
          )}
        </div>
      </div>
    </section>
  );
}

export function TicketAIActions({
  ticket,
  onTicketUpdated,
}: {
  ticket: Ticket;
  onTicketUpdated: (ticket: Ticket) => void;
}) {
  const queryClient = useQueryClient();
  const [classificationResult, setClassificationResult] = useState<CategoryPrediction | null>(null);
  const [priorityResult, setPriorityResult] = useState<PriorityPrediction | null>(null);
  const [solutionResult, setSolutionResult] = useState<SolutionSuggestion | null>(null);
  const [solutionMayHaveReclassified, setSolutionMayHaveReclassified] = useState(false);
  const [ragPending, setRagPending] = useState(false);
  const attempt = useSolutionPredictionAttempt(ticket.id);
  const pendingTicketMutations = useIsMutating({ mutationKey: ticketQueryKeys.mutations(ticket.id) });
  const [refreshPending, setRefreshPending] = useState(false);
  const mlPredictionQuery = useQuery({
    queryKey: ticketQueryKeys.solutionPrediction(ticket.id),
    queryFn: ({ signal }) => getMLSolutionPrediction(ticket.id, signal),
    staleTime: 20_000,
    retry: false,
  });

  useEffect(() => {
    setClassificationResult(null);
    setPriorityResult(null);
    setSolutionResult(null);
    setSolutionMayHaveReclassified(false);
    setRagPending(false);
  }, [ticket.id]);

  useEffect(() => {
    void queryClient.invalidateQueries({ queryKey: ticketQueryKeys.solutionPrediction(ticket.id) });
  }, [queryClient, ticket.id, ticket.subject, ticket.description, ticket.predicted_solution]);

  useEffect(() => {
    if (attempt?.result && !attempt.result.abstained) {
      setSolutionResult(null);
      setSolutionMayHaveReclassified(false);
    }
  }, [attempt?.result]);

  const syncPersistedField = async (patch: Partial<Ticket>) => {
    const updatedTicket = mergeTicketIntoCache(queryClient, ticket, patch);
    onTicketUpdated(updatedTicket);
    try {
      onTicketUpdated(await refreshTicketInCache(queryClient, updatedTicket));
    } catch (error) {
      toast.error(`The operation was saved, but the latest ticket could not be refreshed: ${error instanceof Error ? error.message : "Refresh failed."}`);
    }
    await queryClient.invalidateQueries({ queryKey: ticketQueryKeys.lists() });
    await queryClient.invalidateQueries({ queryKey: ticketQueryKeys.solutionPrediction(ticket.id) });
    return updatedTicket;
  };

  const classification = useMutation<CategoryPrediction, Error, void>({
    mutationKey: ticketQueryKeys.mutations(ticket.id),
    mutationFn: () => classifyTicket(ticket.id),
    onSuccess: async (result) => {
      setClassificationResult(result);
      await syncPersistedField({ category: result.predicted_category });
      toast.success("Ticket category classified and saved");
    },
    onError: notifyApiError,
  });

  const priority = useMutation<PriorityPrediction, Error, void>({
    mutationKey: ticketQueryKeys.mutations(ticket.id),
    mutationFn: () => predictTicketPriority(ticket.id),
    onSuccess: async (result) => {
      setPriorityResult(result);
      await syncPersistedField({ priority: result.predicted_priority });
      toast.success("Ticket priority prediction saved");
    },
    onError: notifyApiError,
  });

  const solution = useMutation<SolutionSuggestion, Error, void>({
    mutationKey: ticketQueryKeys.mutations(ticket.id),
    mutationFn: () => generateTicketSolution(ticket.id),
    onSuccess: async (result) => {
      setSolutionResult(result);
      setSolutionMayHaveReclassified(true);
      await syncPersistedField({ predicted_solution: result.predicted_solution });
      toast.success("Suggested solution saved to the ticket");
    },
    onError: notifyApiError,
  });

  const mlPending = attempt?.phase === "pending" || attempt?.phase === "running";
  const otherOperationPending = pendingTicketMutations > 0 || refreshPending;
  const anyOperationPending = otherOperationPending || ragPending;
  const categoryValue = classificationResult?.predicted_category ?? ticket.category;
  const priorityValue = priorityResult?.predicted_priority ?? ticket.priority;
  const mlPrediction = attempt?.refreshError && attempt.result
    ? attempt.result
    : mlPredictionQuery.data ?? attempt?.result;
  const activeML = ticket.solution_provenance ? ticket.active_ml_prediction : mlPrediction;
  const currentML = !attempt?.refreshError && activeML?.is_current_suggestion &&
    activeML.matches_current_input && activeML.predicted_solution === ticket.predicted_solution;
  const origin = ticket.solution_provenance?.active.source;
  const solutionValue = ticket.solution_provenance || currentML ? ticket.predicted_solution : solutionResult?.predicted_solution ?? ticket.predicted_solution;
  const predictionStatus = attempt ? {
    pending: "Prediction pending.",
    running: "Prediction running.",
    successful: "Prediction successful.",
    abstained: "Prediction abstained.",
    failed: attempt.trigger === "automatic" ? "Prediction failed. The ticket was created successfully." : "Prediction failed.",
  }[attempt.phase] : mlPrediction ? mlPrediction.abstained ? "Prediction abstained." : "Prediction successful (saved)." : undefined;

  const refreshPrediction = async () => {
    setRefreshPending(true);
    try {
      await refreshSolutionPrediction(queryClient, ticket.id);
    } catch (error) {
      notifyApiError(error);
    } finally {
      setRefreshPending(false);
    }
  };

  return (
    <div className="space-y-5">
      <Card className="overflow-hidden">
        <div className="flex items-center justify-between gap-3 p-5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="grid size-9 place-items-center rounded-md bg-accent text-accent-foreground">
              <Sparkles aria-hidden="true" className="size-4" />
            </div>
            <div>
              <h2 className="text-base font-semibold">AI assistance</h2>
              <p className="mt-1 text-xs text-muted-foreground">Run each operation when needed.</p>
            </div>
          </div>
          <Badge variant="neutral">Human review required</Badge>
        </div>
        <div className="divide-y border-t">
          <AIWorkspaceSection
            actionLabel="Classify ticket"
            disabled={anyOperationPending}
            icon={ClipboardList}
            label="Classification"
            note="This operation updates the ticket’s persisted category."
            onAction={() => classification.mutate()}
            pending={classification.isPending}
            error={classification.error}
            success={classificationResult !== null}
            resultDetail={classificationResult
              ? confidenceLabel(classificationResult.confidence_score)
              : undefined}
            value={categoryValue}
          />
          <AIWorkspaceSection
            actionLabel="Predict priority"
            disabled={anyOperationPending}
            icon={CheckCheck}
            label="Priority prediction"
            note="This operation updates the ticket’s persisted priority."
            onAction={() => priority.mutate()}
            pending={priority.isPending}
            error={priority.error}
            success={priorityResult !== null}
            resultDetail={priorityResult
              ? confidenceLabel(priorityResult.confidence_score)
              : undefined}
            value={priorityValue}
          />
          <AIWorkspaceSection
            actionLabel="Predict ML solution"
            disabled={anyOperationPending}
            icon={Lightbulb}
            label="Local ML solution"
            note={attempt?.refreshError
              ? `The operation result is shown, but current ticket state is not confirmed: ${attempt.refreshError.message}`
              : mlPrediction?.abstained
              ? "The model abstained; the previously saved suggestion was not changed."
              : mlPrediction && !mlPrediction.is_current_suggestion
                ? "This earlier prediction no longer matches the current ticket or saved suggestion."
                : "Synthetic training data; review the suggestion before use. Similarity is not accuracy or confidence."}
            onAction={() => startSolutionPrediction(queryClient, ticket, "manual")}
            pending={mlPending}
            error={attempt?.error ?? mlPredictionQuery.error}
            status={predictionStatus}
            resultDetail={mlPrediction
              ? `${mlPrediction.model_name} v${mlPrediction.model_version} · ${mlPrediction.prediction_method} · dataset ${mlPrediction.dataset_version} · predicted ${mlPrediction.created_at} · similarity ${mlPrediction.similarity.toFixed(3)} · threshold ${mlPrediction.similarity_threshold.toFixed(3)}`
              : undefined}
            value={mlPredictionQuery.isPending ? "Loading prediction..." : mlPrediction?.abstained ? "Model abstained" : mlPrediction?.predicted_solution ?? "No ML prediction"}
          />
          {attempt?.refreshError && (
            <div className="p-5 sm:px-6">
              <Button disabled={anyOperationPending} onClick={() => void refreshPrediction()} size="sm" variant="outline">
                {refreshPending ? "Refreshing prediction state..." : "Refresh prediction state"}
              </Button>
            </div>
          )}
          <AIWorkspaceSection
            actionLabel="Suggest solution"
            disabled={anyOperationPending}
            icon={Lightbulb}
            label={origin === "rule_based" || (!ticket.solution_provenance && solutionResult && !currentML) ? "Rule-based suggested solution" : "Saved suggestion"}
            note={origin === "rule_based"
              ? "The saved suggestion has recorded rule-based provenance; review its input freshness below."
              : origin === "local_ml" && !currentML
                ? "The saved suggestion has recorded local ML provenance but is not current for this ticket input."
                : solutionMayHaveReclassified && !currentML
              ? "Saved as a suggestion, not a verified procedure. The backend also recalculates category; review the current ticket before using this suggestion."
              : currentML
                ? "The current saved suggestion is the local ML prediction shown above; it is not a verified procedure."
                : "The saved suggestion's origin is not established by the ticket record; it is not a verified procedure."}
            onAction={() => solution.mutate()}
            pending={solution.isPending}
            error={solution.error}
            success={solutionResult !== null}
            value={solutionValue ?? "No saved suggestion"}
          />
          <AIWorkspaceSection
            icon={Bot}
            label="AI-generated response"
            note="A saved draft is separate from the human-approved final response."
            value={ticket.generated_response ?? "No saved AI draft"}
          />
          <TicketSuggestionProvenance disabled={anyOperationPending} onTicketUpdated={onTicketUpdated} ticket={ticket} />
        </div>
      </Card>
      <TicketRagResponsePanel
        disabledByOtherMutation={otherOperationPending}
        onMutationPendingChange={setRagPending}
        onTicketUpdated={onTicketUpdated}
        ticket={ticket}
      />
    </div>
  );
}
