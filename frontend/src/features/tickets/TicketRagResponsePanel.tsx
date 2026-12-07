import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  LoaderCircle,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { notifyApiError } from "@/hooks/use-api-error";
import { fieldQueryKeys, ragQueryKeys, ticketQueryKeys } from "@/features/tickets/query-keys";
import { mergeTicketIntoCache, refreshTicketInCache } from "@/features/tickets/ticket-cache";
import { generateRagResponse, getRAGContextPolicy, getRagHistory } from "@/services/rag";
import { abstentionMessage, ragFailureMessage } from "@/lib/rag-messages";
import { listDynamicFields } from "@/services/fields";
import { ApiError, ApiTimeoutError } from "@/services/api";
import { RagEvidenceViewer } from "@/features/tickets/RagEvidenceViewer";
import type {
  RAGContextAssessment,
  RAGRetrievalAssessment,
  Ticket,
  TicketRAGGenerationResponse,
  TicketRAGHistory,
} from "@/types/api";

const MAX_APPROVED_FIELDS = 20;
const SENSITIVE_FIELD_PATTERN =
  /\b(?:password|passwd|passcode|secret|token|api[\s_-]*key|credential|auth(?:entication)?|otp|pin|verification\s+codes?|security\s+code|e[\s_-]*mail|phone|telephone|address|date\s+of\s+birth|birth\s*date|social\s+security|ssn|passport|credit\s+card|card\s+number|bank\s+account|medical|health)\b/i;
const NON_SEMANTIC_FIELD_PATTERN =
  /\b(?:customer\s+name|requester\s+name|ticket\s+(?:id|number)|created\s+at|updated\s+at|timestamp|file\s*path|filesystem\s+path)\b/i;
const SUPPORTED_FIELD_TYPES = new Set([
  "text",
  "textarea",
  "dropdown",
  "number",
  "date",
  "checkbox",
]);

const retrievalLabels: Record<RAGRetrievalAssessment, string> = {
  no_indexed_knowledge: "No indexed knowledge",
  no_eligible_chunks: "No eligible evidence",
  insufficient_evidence: "Insufficient evidence",
  partial: "Partial evidence",
  results_available: "Results available",
};

const evidenceLabels: Record<RAGContextAssessment, string> = {
  no_retrieved_chunks: "No retrieved chunks",
  no_usable_excerpts: "No usable excerpts",
  insufficient_evidence: "Insufficient evidence",
  partial_evidence: "Partial evidence",
  unassessed: "Unassessed",
  available_for_review: "Evidence available for review",
};

function ragErrorMessage(error: unknown): string {
  if (error instanceof ApiTimeoutError) {
    return "The local response operation timed out. Retry when local services are available.";
  }
  if (error instanceof ApiError) {
    return error.message;
  }
  return "Could not connect to the support backend. Check the connection and retry.";
}

function formatTimestamp(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function RagResult({ response }: { response: TicketRAGGenerationResponse }) {
  const run = response.rag_run;
  const isInsufficient =
    run.status === "insufficient_evidence" ||
    response.evidence_assessment === "insufficient_evidence";

  return (
    <div className="space-y-5" aria-live="polite">
      <section aria-label="Saved RAG execution mode" className="space-y-2 rounded-md border p-3 text-sm">
        <p>Saved run mode: {response.execution_mode?.mode === "synthetic_demo" ? `Synthetic demonstration (${response.execution_mode.profile})` : response.execution_mode?.mode === "standard" ? "Standard - demo disabled" : "Historical mode not recorded"}</p>
        <p>LLM: {response.execution_mode?.ollama_model ?? "Historical model not recorded"}</p>
        <p>Generation: {response.generation_called === true ? "Local Ollama invoked" : response.generation_called === false ? "Not invoked - abstained before generation" : "Historical invocation not recorded"}</p>
        <p>Citation validation: {response.citation_validation_status === "validated" ? "Passed structural validation; factual review still required" : response.citation_validation_status === "not_generated" ? "Not applicable - no model generation" : "Historical validation metadata not recorded"}</p>
        {response.execution_mode?.notice && <p className="text-warning">{response.execution_mode.notice}</p>}
      </section>
      {(response.request_coverage?.length ?? 0) > 0 && (
        <section aria-label="Request coverage" className="space-y-2 rounded-md border p-3 text-sm">
          <h3 className="font-semibold">
            {response.request_coverage?.some((part) => part.status === "unsupported")
              ? "Partial or unsupported response - human investigation required"
              : "All identified request components addressed - human review required"}
          </h3>
          <p>Supported guidance is model-generated. Unsupported-component abstentions are added by the application, not treated as verified answers.</p>
          <p>Component evidence assessment: {response.coverage_assessment_called ? "Local Ollama invoked" : "No model call - evidence gate rejected the request"}</p>
          <ul className="space-y-1">
            {response.request_coverage?.map((part) => (
              <li key={part.request_id}>{part.request_id}: {part.request_text} - {part.status === "supported" ? "Supported by accepted evidence" : "Unsupported - cannot confirm from available knowledge"}</li>
            ))}
          </ul>
        </section>
      )}
      <section aria-label="Retrieval assessment" className="space-y-3">
        {abstentionMessage(response.abstention_reason) && (
          <p className="text-sm text-warning" role="status">{abstentionMessage(response.abstention_reason)}</p>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant={isInsufficient ? "warning" : "default"}>
            {retrievalLabels[response.retrieval_assessment]}
          </Badge>
          <Badge variant={run.retrieval_sufficient ? "success" : "neutral"}>
            {run.retrieval_sufficient
              ? "Retrieval marked sufficient"
              : "Retrieval not marked sufficient"}
          </Badge>
          {run.human_investigation_recommended && (
            <Badge variant="warning">Human investigation recommended</Badge>
          )}
        </div>
        <dl className="grid gap-3 rounded-md bg-surface-muted/70 p-3 sm:grid-cols-2">
          <div>
            <dt className="text-xs text-muted-foreground">Evidence assessment</dt>
            <dd className="mt-1 text-sm font-medium">{evidenceLabels[response.evidence_assessment]}</dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Run status</dt>
            <dd className="mt-1 text-sm font-medium">{run.status === "completed" ? "Completed" : "Insufficient evidence"}</dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Run started</dt>
            <dd className="mt-1 text-sm font-medium">{formatTimestamp(run.created_at)}</dd>
          </div>
          <div>
            <dt className="text-xs text-muted-foreground">Total duration</dt>
            <dd className="mt-1 text-sm font-medium">{run.total_duration_ms} ms</dd>
          </div>
        </dl>
      </section>

      <section aria-label="AI-generated draft" className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold">AI-generated draft</h3>
          <Badge variant="warning">Not approved</Badge>
        </div>
        <Textarea
          aria-label="AI-generated response draft"
          className="min-h-40 bg-surface"
          readOnly
          value={response.generated_response}
        />
        <p className="text-xs text-muted-foreground">
          Citation presence indicates a source reference was returned; it does not prove factual entailment.
        </p>
      </section>

      {response.original_generated_response && (
        <details className="rounded-md border p-3">
          <summary className="cursor-pointer text-sm">Original model draft - preserved separately</summary>
          <p className="mt-2 text-xs text-muted-foreground">The review draft includes application-owned abstentions. This original model text is unchanged and is not approved.</p>
          <Textarea aria-label="Original model-generated draft" className="mt-2 min-h-32" readOnly value={response.original_generated_response} />
        </details>
      )}

      {(response.accepted_evidence?.length ?? 0) > 0 && (
        <section aria-label="Accepted evidence" className="space-y-2">
          <h3 className="text-sm font-semibold">Accepted evidence excerpts</h3>
          {response.accepted_evidence?.map((excerpt) => (
            <details className="rounded-md border p-3" key={excerpt.source_id}>
              <summary className="cursor-pointer text-sm">{excerpt.source_id} - accepted excerpt{excerpt.truncated ? " (truncated)" : ""}</summary>
              <p className="mt-2 whitespace-pre-wrap break-words text-sm">{excerpt.text}</p>
            </details>
          ))}
        </section>
      )}
      <RagEvidenceViewer response={response} />
      {(response.excluded_evidence?.length ?? 0) > 0 && (
        <section aria-label="Excluded evidence" className="space-y-2 text-sm">
          <h3 className="font-semibold">Excluded retrieval candidates - not citable</h3>
          {response.excluded_evidence?.map((source) => (
            <details className="rounded-md border p-3" key={source.chunk_id}>
              <summary>{source.document_filename} - {source.similarity_score.toFixed(6)}</summary>
              <p>Excluded by retrieval threshold or bounded context selection.</p>
              <p className="whitespace-pre-wrap">{source.chunk_text}</p>
            </details>
          ))}
        </section>
      )}
    </div>
  );
}

export function TicketRagResponsePanel({
  ticket,
  onTicketUpdated,
  disabledByOtherMutation,
  onMutationPendingChange,
}: {
  ticket: Ticket;
  onTicketUpdated: (ticket: Ticket) => void;
  disabledByOtherMutation: boolean;
  onMutationPendingChange: (pending: boolean) => void;
}) {
  const queryClient = useQueryClient();
  const [approvedDynamicFieldNames, setApprovedDynamicFieldNames] = useState<string[]>([]);
  const history = useQuery({
    queryKey: ticketQueryKeys.ragHistory(ticket.id),
    queryFn: ({ signal }) => getRagHistory(ticket.id, signal),
    retry: false,
  });
  const response = history.data?.response;
  const dynamicFields = useQuery({
    queryKey: fieldQueryKeys.active,
    queryFn: ({ signal }) => listDynamicFields(false, signal),
    staleTime: 60_000,
    retry: false,
  });
  const contextPolicy = useQuery({
    queryKey: ragQueryKeys.contextPolicy,
    queryFn: ({ signal }) => getRAGContextPolicy(signal),
    staleTime: 60_000,
    retry: false,
  });
  const selectableFields = useMemo(() =>
    (dynamicFields.data ?? []).filter((field) =>
      contextPolicy.isSuccess && !contextPolicy.isError &&
      contextPolicy.data.allowed_dynamic_field_names.includes(field.field_name) &&
      field.is_active &&
      SUPPORTED_FIELD_TYPES.has(field.field_type) &&
      !SENSITIVE_FIELD_PATTERN.test(`${field.field_name} ${field.field_label}`) &&
      !NON_SEMANTIC_FIELD_PATTERN.test(`${field.field_name} ${field.field_label}`),
    ), [dynamicFields.data, contextPolicy.data, contextPolicy.isSuccess, contextPolicy.isError]);
  const selectedFields = approvedDynamicFieldNames.filter((name) => selectableFields.some((field) => field.field_name === name));

  useEffect(() => {
    setApprovedDynamicFieldNames((current) => {
      const retained = current.filter((name) => selectableFields.some((field) => field.field_name === name));
      return retained.length === current.length ? current : retained;
    });
  }, [selectableFields]);

  useEffect(() => {
    setApprovedDynamicFieldNames([]);
  }, [ticket.id]);

  const generation = useMutation<TicketRAGGenerationResponse, Error, void>({
    mutationKey: ticketQueryKeys.mutations(ticket.id),
    mutationFn: () => generateRagResponse(ticket.id, {
      approved_dynamic_field_names: selectedFields,
    }),
    onMutate: () => onMutationPendingChange(true),
    onSuccess: async (result) => {
      await queryClient.cancelQueries({ queryKey: ticketQueryKeys.ragHistory(ticket.id) });
      const metadata = { ...result.rag_run, error_code: null };
      queryClient.setQueryData<TicketRAGHistory>(ticketQueryKeys.ragHistory(ticket.id), {
        latest_run: metadata, latest_draft_run: metadata, response: result,
      });
      const updatedTicket = mergeTicketIntoCache(queryClient, ticket, {
        generated_response: result.generated_response,
      });
      onTicketUpdated(updatedTicket);
      try {
        onTicketUpdated(await refreshTicketInCache(queryClient, updatedTicket));
      } catch (error) {
        toast.error(`The draft was saved, but the latest ticket could not be refreshed: ${error instanceof Error ? error.message : "Refresh failed."}`);
      }
      await queryClient.invalidateQueries({ queryKey: ticketQueryKeys.lists() });
      toast.success(result.rag_run.status === "completed" ? "RAG response draft generated" : "Investigation draft saved; evidence was insufficient.");
    },
    onError: async (error) => {
      notifyApiError(error);
      await queryClient.invalidateQueries({ queryKey: ticketQueryKeys.ragHistory(ticket.id) });
    },
    onSettled: () => onMutationPendingChange(false),
  });

  const toggleApprovedField = (fieldName: string, checked: boolean) => {
    setApprovedDynamicFieldNames((current) => {
      if (checked) {
        if (current.includes(fieldName) || current.length >= MAX_APPROVED_FIELDS) return current;
        return [...current, fieldName];
      }
      return current.filter((name) => name !== fieldName);
    });
  };

  const fieldsError = dynamicFields.isError
    ? "Optional dynamic fields are unavailable. You can continue without selecting any."
    : null;

  return (
    <Card className="overflow-hidden">
      <div className="flex items-center justify-between gap-3 p-5 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="grid size-9 place-items-center rounded-md bg-accent text-accent-foreground">
            <Sparkles aria-hidden="true" className="size-4" />
          </div>
          <div>
            <h2 className="text-base font-semibold">Grounded AI response</h2>
            <p className="mt-1 text-xs text-muted-foreground">Generation starts only when requested.</p>
          </div>
        </div>
        <Badge variant="neutral">Human review required</Badge>
      </div>

      <div className="space-y-5 border-t p-5 sm:p-6">
        <section aria-label="Active RAG mode" className="rounded-md border p-3 text-sm" role="status">
          {contextPolicy.data?.execution_mode ? <>
            <p className="font-semibold">{contextPolicy.data.execution_mode.mode === "synthetic_demo" ? `Demo mode enabled: ${contextPolicy.data.execution_mode.profile}` : "Demo mode disabled - standard evidence policy"}</p>
            <p>Active local LLM: {contextPolicy.data.execution_mode.ollama_model ?? "Not reported"}</p>
            {contextPolicy.data.execution_mode.notice && <p className="text-warning">{contextPolicy.data.execution_mode.notice}</p>}
          </> : <p>RAG mode metadata unavailable from this backend; no demonstration profile reported.</p>}
        </section>
        <section aria-labelledby="approved-context-title" className="space-y-3">
          <div>
            <h3 className="text-sm font-semibold" id="approved-context-title">Optional ticket fields for retrieval</h3>
            <p className="mt-1 text-xs leading-5 text-muted-foreground">
              None are selected by default. Selected values may contribute to retrieval. Values are not shown here; the backend also filters known sensitive names and redacts recognized secrets.
            </p>
          </div>
          {dynamicFields.isPending || contextPolicy.isPending ? (
            <div aria-busy="true" className="space-y-2" role="status">
              <div className="h-9 rounded bg-surface-muted motion-safe:animate-pulse" />
              <div className="h-9 rounded bg-surface-muted motion-safe:animate-pulse" />
            </div>
          ) : contextPolicy.isError ? (
            <div className="space-y-2 rounded-md border border-warning/30 bg-warning/5 p-3" role="status"><p className="text-xs text-muted-foreground">Optional field policy is unavailable. Generation can continue without optional fields.</p><Button onClick={() => void contextPolicy.refetch()} size="sm" variant="outline"><RefreshCw aria-hidden="true" />Retry policy</Button></div>
          ) : fieldsError ? (
            <div className="flex items-start gap-2 rounded-md border border-warning/30 bg-warning/5 p-3" role="status">
              <AlertCircle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-warning" />
              <div className="flex-1">
                <p className="text-xs text-muted-foreground">{fieldsError}</p>
                <Button className="mt-2" onClick={() => void dynamicFields.refetch()} size="sm" variant="outline">
                  <RefreshCw aria-hidden="true" />Retry fields
                </Button>
              </div>
            </div>
          ) : selectableFields.length > 0 ? (
            <fieldset className="max-h-52 space-y-2 overflow-y-auto rounded-md border p-3">
              <legend className="sr-only">Select optional dynamic fields</legend>
              {selectableFields.map((field) => {
                const selected = selectedFields.includes(field.field_name);
                const maxReached = selectedFields.length >= MAX_APPROVED_FIELDS;
                return (
                  <label className="flex cursor-pointer items-start gap-3 rounded-sm px-1 py-1.5 text-sm" key={field.id}>
                    <input
                      checked={selected}
                      className="mt-0.5 size-4 rounded border-border accent-primary"
                      disabled={generation.isPending || (!selected && maxReached)}
                      onChange={(event) => toggleApprovedField(field.field_name, event.currentTarget.checked)}
                      type="checkbox"
                    />
                    <span className="min-w-0">
                      <span className="block font-medium">{field.field_label}</span>
                      <span className="block text-xs text-muted-foreground">{field.field_type}</span>
                    </span>
                  </label>
                );
              })}
              <p className="pt-1 text-xs text-muted-foreground">
                {selectedFields.length} of {MAX_APPROVED_FIELDS} optional fields selected.
              </p>
            </fieldset>
          ) : (
            <p className="rounded-md border bg-surface-muted/50 p-3 text-xs text-muted-foreground">
              No active, supported optional fields are available.
            </p>
          )}
          {selectableFields.length > 0 && selectedFields.length === 0 && (
            <p className="text-xs text-muted-foreground">Optional fields will not be sent unless selected.</p>
          )}
        </section>

        <div className="flex flex-col gap-3 border-t pt-4 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-xs leading-5 text-muted-foreground">
            The backend validates evidence and citations. Generation does not approve or resolve the ticket.
          </p>
          <Button
            className="shrink-0"
            disabled={generation.isPending || disabledByOtherMutation}
            onClick={() => generation.mutate()}
            type="button"
          >
            {generation.isPending ? (
              <LoaderCircle aria-hidden="true" className="motion-safe:animate-spin" />
            ) : (
              <Sparkles aria-hidden="true" />
            )}
            {generation.isPending ? "Generating…" : "Generate grounded AI response"}
          </Button>
        </div>

        {generation.isError && (
          <div className="flex items-start gap-3 rounded-md border border-danger/30 bg-danger/5 p-4" role="alert">
            <AlertCircle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-danger" />
            <div className="flex-1">
              <h3 className="text-sm font-semibold">Response generation failed</h3>
              <p className="mt-1 text-sm text-muted-foreground">{ragErrorMessage(generation.error)}</p>
            </div>
            <Button
              disabled={generation.isPending || disabledByOtherMutation}
              onClick={() => generation.mutate()}
              size="sm"
              variant="outline"
            >
              Retry
            </Button>
          </div>
        )}

        {history.isPending && <p role="status" className="text-sm text-muted-foreground">Loading saved RAG details...</p>}
        {history.isError && (
          <div role="alert" className="space-y-2 text-sm text-danger">
            <p>Saved RAG details could not be loaded: {history.error.message}</p>
            <Button onClick={() => void history.refetch()} variant="outline" size="sm">Retry saved details</Button>
          </div>
        )}
        {history.data?.latest_run?.status === "failed" && !generation.isError && (
          <p role="alert" className="text-sm text-danger">
            Latest RAG run failed at {formatTimestamp(history.data.latest_run.created_at)}: {ragFailureMessage(history.data.latest_run.error_code)}
          </p>
        )}
        {history.data?.latest_draft_run && !response && (
          <p role="status" className="text-sm text-muted-foreground">
            Earlier RAG run: {history.data.latest_draft_run.status} at {formatTimestamp(history.data.latest_draft_run.created_at)}.
            Complete draft, evidence and citation metadata were not saved for this older run. No citations have been reconstructed.
          </p>
        )}
        {history.data?.latest_run && ["pending", "retrieving", "generating"].includes(history.data.latest_run.status) && (
          <p role="status" className="text-sm text-warning">Latest persisted RAG run is {history.data.latest_run.status}; no completed result is recorded for that attempt.</p>
        )}
        {response && <>
          {response.generated_response !== ticket.generated_response && <p className="text-xs text-muted-foreground">Showing the saved RAG run's original draft. The current ticket draft differs.</p>}
          <RagResult key={response.rag_run.id} response={response} />
        </>}
      </div>
    </Card>
  );
}
