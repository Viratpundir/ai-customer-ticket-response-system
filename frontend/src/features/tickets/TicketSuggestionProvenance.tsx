import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { notifyApiError } from "@/hooks/use-api-error";
import { ticketQueryKeys } from "@/features/tickets/query-keys";
import { mergeTicketIntoCache, refreshTicketInCache } from "@/features/tickets/ticket-cache";
import { ApiError } from "@/services/api";
import { selectTicketSuggestion } from "@/services/tickets";
import type { ActiveSuggestion, SuggestionSelection, Ticket } from "@/types/api";

function suggestionOrigin(reference: ActiveSuggestion): string {
  if (reference.source === "local_ml") return `Local ML prediction #${reference.prediction_run_id}`;
  if (reference.source === "rule_based") return `Rule-based result ${reference.rule_result_id}`;
  return "Unknown (legacy or unrecorded)";
}

export function TicketSuggestionProvenance({
  ticket, disabled, onTicketUpdated,
}: {
  ticket: Ticket;
  disabled: boolean;
  onTicketUpdated: (ticket: Ticket) => void;
}) {
  const client = useQueryClient();
  const provenance = ticket.solution_provenance;
  const rule = provenance?.last_rule_suggestion;
  const ml = ticket.last_ml_suggestion;
  const activeML = ticket.active_ml_prediction;
  const selection = useMutation<Ticket, Error, SuggestionSelection>({
    mutationKey: ticketQueryKeys.mutations(ticket.id),
    mutationFn: (payload) => selectTicketSuggestion(ticket.id, payload),
    onSuccess: async (updated) => {
      mergeTicketIntoCache(client, updated, updated);
      onTicketUpdated(updated);
      toast.success("Active suggestion selected. Review again before approving a response.");
      await Promise.all([
        client.invalidateQueries({ queryKey: ticketQueryKeys.lists() }),
        client.invalidateQueries({ queryKey: ticketQueryKeys.solutionPrediction(ticket.id) }),
        client.invalidateQueries({ queryKey: ticketQueryKeys.ragHistory(ticket.id) }),
      ]);
    },
    onError: async (error) => {
      notifyApiError(error);
      if (error instanceof ApiError && error.status === 409) {
        try {
          onTicketUpdated(await refreshTicketInCache(client, ticket));
        } catch (refreshError) {
          notifyApiError(refreshError);
        }
      }
    },
  });
  const select = (suggestion: SuggestionSelection["suggestion"]) => {
    if (client.isMutating({ mutationKey: ticketQueryKeys.mutations(ticket.id) }) > 0) {
      toast.info("Wait for the current ticket operation before switching suggestions.");
      return;
    }
    selection.mutate({ suggestion, expected_review_token: ticket.review_token });
  };
  return (
    <section aria-label="Suggestion provenance" className="space-y-3 p-5 text-sm sm:px-6">
      <h3 className="font-semibold">Suggestion provenance</h3>
      <p>Active suggestion source: {suggestionOrigin(provenance?.active ?? { source: "unknown" })}</p>
      <p className="text-xs text-muted-foreground">
        Source and input freshness are separate. Switching preserves saved results and never approves a response.
      </p>
      {activeML && activeML.id !== ml?.id && (
        <div className="space-y-2 rounded-md border p-3">
          <h4 className="font-medium">Active historical ML suggestion</h4>
          <p className="whitespace-pre-wrap">{activeML.predicted_solution}</p>
          <p className="text-xs text-muted-foreground">
            {activeML.model_name} v{activeML.model_version} / {activeML.prediction_method} / dataset {activeML.dataset_version} / {activeML.created_at}
            {!activeML.matches_current_input && " / Older ticket input."}
          </p>
        </div>
      )}
      {ml && (
        <div className="space-y-2 rounded-md border p-3">
          <h4 className="font-medium">Retained ML suggestion</h4>
          <p className="whitespace-pre-wrap">{ml.predicted_solution}</p>
          <p className="text-xs text-muted-foreground">
            {ml.model_name} v{ml.model_version} / {ml.prediction_method} / dataset {ml.dataset_version} / {ml.created_at}
            {!ml.matches_current_input && " / Older ticket input; predict again before selecting."}
          </p>
          <Button
            disabled={disabled || selection.isPending || !ml.matches_current_input || (provenance?.active.source === "local_ml" && provenance.active.prediction_run_id === ml.id)}
            onClick={() => select({ source: "local_ml", prediction_run_id: ml.id })}
            size="sm" variant="outline"
          >Use saved ML suggestion</Button>
        </div>
      )}
      {rule && (
        <div className="space-y-2 rounded-md border p-3">
          <h4 className="font-medium">Retained rule-based suggestion</h4>
          <p className="whitespace-pre-wrap">{rule.text}</p>
          <p className="text-xs text-muted-foreground">
            {rule.ruleset_id} v{rule.ruleset_version} / {rule.category} / {rule.created_at}
            {ticket.rule_suggestion_matches_current_input !== true && " / Older ticket input; suggest again before selecting."}
          </p>
          <Button
            disabled={disabled || selection.isPending || ticket.rule_suggestion_matches_current_input !== true || (provenance?.active.source === "rule_based" && provenance.active.rule_result_id === rule.result_id)}
            onClick={() => select({ source: "rule_based", rule_result_id: rule.result_id })}
            size="sm" variant="outline"
          >Use saved rule suggestion</Button>
        </div>
      )}
      {ticket.generated_response_suggestion && (
        <p>Recorded template-draft input: {suggestionOrigin(ticket.generated_response_suggestion.suggestion)}.</p>
      )}
      {provenance?.final_response && (
        <p>Active suggestion at approval: {suggestionOrigin(provenance.final_response.suggestion)}. This records review context, not proof that the human copied the suggestion.</p>
      )}
      {selection.error && <p role="alert" className="text-danger">{selection.error.message}</p>}
    </section>
  );
}
