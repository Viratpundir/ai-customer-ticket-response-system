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
import { mergeTicketIntoCache } from "@/features/tickets/ticket-cache";
import { generateRagResponse, getRAGContextPolicy } from "@/services/rag";
import { listDynamicFields } from "@/services/fields";
import { ApiError, ApiTimeoutError } from "@/services/api";
import { RagEvidenceViewer } from "@/features/tickets/RagEvidenceViewer";
import type {
  RAGContextAssessment,
  RAGRetrievalAssessment,
  Ticket,
  TicketRAGGenerationResponse,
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
    if (error.status === 404) return "This ticket is no longer available.";
    if (error.status === 409) return "The configured local model is not installed.";
    if (error.status === 422) return "The request could not be processed. Review optional field selection and retry.";
    if (error.status === 502) return "The local model response did not pass format or citation validation.";
    if (error.status === 503) return "An embedding, FAISS, or local generation service is unavailable.";
    if (error.status === 504) return "Local generation timed out. Retry when the service is available.";
    if (error.status >= 500) return "The response could not be saved. Your existing ticket response was not submitted as final.";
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
      <section aria-label="Retrieval assessment" className="space-y-3">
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

      <RagEvidenceViewer response={response} />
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
  const [response, setResponse] = useState<TicketRAGGenerationResponse | null>(null);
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
    setResponse(null);
  }, [ticket.id]);

  const generation = useMutation<TicketRAGGenerationResponse, Error, void>({
    mutationFn: () => generateRagResponse(ticket.id, {
      approved_dynamic_field_names: selectedFields,
    }),
    onMutate: () => onMutationPendingChange(true),
    onSuccess: async (result) => {
      setResponse(result);
      const updatedTicket = mergeTicketIntoCache(queryClient, ticket, {
        generated_response: result.generated_response,
      });
      onTicketUpdated(updatedTicket);
      await queryClient.invalidateQueries({ queryKey: ticketQueryKeys.lists() });
      toast.success("RAG response draft generated");
    },
    onError: notifyApiError,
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

        {response && <RagResult response={response} />}
      </div>
    </Card>
  );
}
