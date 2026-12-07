import { zodResolver } from "@hookform/resolvers/zod";
import { useIsMutating, useMutation, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, CheckCheck, Copy } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useForm, type Resolver } from "react-hook-form";
import { toast } from "sonner";
import { z } from "zod";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { notifyApiError } from "@/hooks/use-api-error";
import { getTicket, submitFinalResponse } from "@/services/tickets";
import { ApiError } from "@/services/api";
import { ticketQueryKeys } from "@/features/tickets/query-keys";
import { refreshTicketInCache } from "@/features/tickets/ticket-cache";
import type { FinalResponseSubmit, Ticket, TicketListResponse } from "@/types/api";

const MAX_FINAL_RESPONSE_LENGTH = 10_000;

const finalResponseSchema = z.object({
  final_response: z
    .string()
    .trim()
    .min(1, "A final response is required.")
    .max(MAX_FINAL_RESPONSE_LENGTH, "Final response must be 10,000 characters or fewer."),
});

type FinalResponseFormValues = z.infer<typeof finalResponseSchema>;

export function TicketFinalResponseEditor({
  ticket,
  onTicketUpdated,
}: {
  ticket: Ticket;
  onTicketUpdated: (ticket: Ticket) => void;
}) {
  const queryClient = useQueryClient();
  const [confirmationOpen, setConfirmationOpen] = useState(false);
  const [confirmationPreview, setConfirmationPreview] = useState("");
  const [confirmationVersion, setConfirmationVersion] = useState("");
  const [confirmationToken, setConfirmationToken] = useState("");
  const [reviewPending, setReviewPending] = useState(false);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const previousTicketId = useRef(ticket.id);
  const submissionInFlight = useRef(false);
  const reviewInFlight = useRef(false);
  const pendingTicketMutations = useIsMutating({ mutationKey: ticketQueryKeys.mutations(ticket.id) });
  const form = useForm<FinalResponseFormValues>({
    resolver: zodResolver(finalResponseSchema) as Resolver<FinalResponseFormValues>,
    defaultValues: { final_response: ticket.final_response ?? "" },
    mode: "onSubmit",
  });
  const { reset } = form;
  const responseValue = form.watch("final_response") ?? "";
  const hasSavedFinalResponse = ticket.final_response !== null;

  useEffect(() => {
    if (previousTicketId.current !== ticket.id || !form.formState.isDirty) {
      reset({ final_response: ticket.final_response ?? "" });
    }
    previousTicketId.current = ticket.id;
  }, [reset, ticket.id, ticket.final_response, form.formState.isDirty]);

  const submission = useMutation<Ticket, Error, FinalResponseSubmit>({
    mutationKey: ticketQueryKeys.mutations(ticket.id),
    mutationFn: (payload) => submitFinalResponse(ticket.id, payload),
    onSuccess: async (updatedTicket) => {
      queryClient.setQueryData(ticketQueryKeys.detail(ticket.id), updatedTicket);
      queryClient.setQueriesData<TicketListResponse>(
        { queryKey: ticketQueryKeys.lists() },
        (list) => list
          ? {
              ...list,
              tickets: list.tickets.map((record) =>
                record.id === updatedTicket.id ? updatedTicket : record,
              ),
            }
          : list,
      );
      onTicketUpdated(updatedTicket);
      setConfirmationOpen(false);
      setConfirmationPreview("");
      setConfirmationVersion("");
      setConfirmationToken("");
      reset({ final_response: updatedTicket.final_response ?? "" });
      toast.success(`${updatedTicket.ticket_number} resolved`);
      await queryClient.invalidateQueries({ queryKey: ticketQueryKeys.lists() });
    },
    onError: async (error) => {
      if (error instanceof ApiError && error.status === 409) {
        setConfirmationOpen(false);
        setConfirmationPreview("");
        setConfirmationToken("");
        setConfirmationVersion("");
        setReviewError("The ticket changed after review. Your editor text has been preserved. Review the refreshed ticket and draft, then review your response again.");
        try {
          onTicketUpdated(await refreshTicketInCache(queryClient, ticket));
          await Promise.all([
            queryClient.invalidateQueries({ queryKey: ticketQueryKeys.fieldValues(ticket.id) }),
            queryClient.invalidateQueries({ queryKey: ticketQueryKeys.ragHistory(ticket.id) }),
          ]);
        } catch (refreshError) {
          setReviewError(`The response was not submitted and your edits are preserved. Could not refresh the latest ticket: ${refreshError instanceof Error ? refreshError.message : "Refresh failed."} Try review again.`);
        }
      } else {
        notifyApiError(error);
      }
    },
    onSettled: () => { submissionInFlight.current = false; },
  });

  useEffect(() => {
    if (confirmationOpen && (ticket.review_token !== confirmationToken || ticket.updated_at !== confirmationVersion)) {
      setConfirmationOpen(false);
      setConfirmationToken("");
      setConfirmationVersion("");
      setConfirmationPreview("");
      setReviewError("The ticket changed after review. Your editor text has been preserved. Review the latest ticket and draft before approving.");
    }
  }, [ticket.review_token, ticket.updated_at, confirmationOpen, confirmationToken, confirmationVersion]);

  const reviewResponse = form.handleSubmit(async (values) => {
    if (reviewInFlight.current || submissionInFlight.current || pendingTicketMutations > 0) return;
    reviewInFlight.current = true;
    submission.reset();
    setReviewPending(true);
    setReviewError(null);
    try {
      const latest = await getTicket(ticket.id);
      const fields: (keyof Ticket)[] = ["customer_name", "subject", "description", "category", "priority", "status", "predicted_solution", "generated_response", "final_response"];
      if (latest.review_token !== ticket.review_token || fields.some((field) => latest[field] !== ticket[field])) {
        setReviewError("The ticket changed since it was displayed. Review the latest ticket before submitting; your editor text has been preserved.");
        queryClient.setQueryData(ticketQueryKeys.detail(ticket.id), latest);
        onTicketUpdated(latest);
        await Promise.all([
          queryClient.invalidateQueries({ queryKey: ticketQueryKeys.fieldValues(ticket.id) }),
          queryClient.invalidateQueries({ queryKey: ticketQueryKeys.ragHistory(ticket.id) }),
        ]);
        return;
      }
      if (!/^[0-9a-f]{64}$/.test(latest.review_token)) {
        setReviewError("The backend did not provide a valid review token. The response was not submitted.");
        return;
      }
      setConfirmationPreview(values.final_response.trim());
      setConfirmationVersion(latest.updated_at);
      setConfirmationToken(latest.review_token);
      setConfirmationOpen(true);
    } catch (error) {
      setReviewError(error instanceof Error ? error.message : "Could not verify the current ticket.");
    } finally {
      setReviewPending(false);
      reviewInFlight.current = false;
    }
  });

  const copyDraftToEditor = () => {
    if (!ticket.generated_response) return;
    form.setValue("final_response", ticket.generated_response, {
      shouldDirty: true,
      shouldTouch: true,
      shouldValidate: true,
    });
    toast.info("AI draft copied to the human editor. Review and edit before submitting.");
  };

  return (
    <>
      <Card className="p-5 sm:p-6">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-center gap-2">
            <CheckCheck aria-hidden="true" className="size-4 text-muted-foreground" />
            <div>
              <h2 className="text-base font-semibold">Human review</h2>
              <p className="mt-1 text-xs text-muted-foreground">
                Submission is explicit and marks this ticket resolved.
              </p>
            </div>
          </div>
          {hasSavedFinalResponse && <Badge variant="success">Existing final response</Badge>}
        </div>

        {ticket.generated_response && (
          <div className="mb-4 flex flex-col gap-2 rounded-md border bg-surface-muted/50 p-3 sm:flex-row sm:items-center sm:justify-between">
            <p className="text-xs leading-5 text-muted-foreground">
              AI draft is separate and is not approved. Copying is optional and does not submit it.
            </p>
            {!hasSavedFinalResponse && (
              <Button onClick={copyDraftToEditor} size="sm" type="button" variant="outline">
                <Copy aria-hidden="true" />Copy AI draft to editor
              </Button>
            )}
          </div>
        )}

        {hasSavedFinalResponse && (
          <p className="mb-3 flex items-start gap-2 rounded-md border border-warning/30 bg-warning/5 p-3 text-xs leading-5 text-muted-foreground">
            <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-warning" />
            Submitting a replacement will overwrite the existing final response. The backend permits resubmission.
          </p>
        )}

        <form className="space-y-3" noValidate onSubmit={reviewResponse}>
          <label className="block text-sm font-medium" htmlFor="human-final-response">
            {hasSavedFinalResponse ? "Edit final response" : "Human-edited final response"}
          </label>
          <Textarea
            aria-describedby="final-response-help final-response-count final-response-error"
            aria-invalid={Boolean(form.formState.errors.final_response)}
            id="human-final-response"
            maxLength={MAX_FINAL_RESPONSE_LENGTH}
            onChange={(event) => form.setValue("final_response", event.currentTarget.value, {
              shouldDirty: true,
              shouldTouch: true,
              shouldValidate: form.formState.isSubmitted,
            })}
            placeholder="Write or edit the response for the customer."
            value={responseValue}
          />
          <div className="flex flex-wrap justify-between gap-2">
            <p className="text-xs text-muted-foreground" id="final-response-help">
              AI-generated text is never submitted automatically. Review the content before continuing.
            </p>
            <p className="text-xs tabular-nums text-muted-foreground" id="final-response-count">
              {responseValue.length.toLocaleString()} / {MAX_FINAL_RESPONSE_LENGTH.toLocaleString()}
            </p>
          </div>
          {form.formState.errors.final_response && (
            <p className="text-sm text-danger" id="final-response-error" role="alert">
              {form.formState.errors.final_response.message}
            </p>
          )}
          {reviewError && <p className="text-sm text-danger" role="alert">{reviewError}</p>}
          <div className="flex justify-end border-t pt-4">
            <Button
              disabled={submission.isPending || reviewPending || pendingTicketMutations > 0 || ticket.status === "closed"}
              type="submit"
              variant={hasSavedFinalResponse ? "danger" : "default"}
            >
              {reviewPending ? "Checking ticket..." : hasSavedFinalResponse ? "Review replacement" : "Review final response"}
            </Button>
          </div>
        </form>
      </Card>

      <Dialog
        onOpenChange={(open) => {
          if (!open && !submission.isPending) setConfirmationOpen(false);
        }}
        open={confirmationOpen}
      >
        <DialogContent
          closeLabel="Close final response confirmation"
          className="inset-y-auto left-1/2 top-1/2 w-[min(38rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-lg border p-0"
        >
          <div className="space-y-2 border-b p-5 pr-12">
            <DialogTitle className="text-base font-semibold">
              {hasSavedFinalResponse ? "Replace final response and resolve ticket?" : "Submit final response and resolve ticket?"}
            </DialogTitle>
            <DialogDescription>
              Ticket {ticket.ticket_number} · {ticket.customer_name}
            </DialogDescription>
          </div>
          <div className="space-y-3 p-5">
            <div className="flex items-start gap-2 rounded-md border border-warning/30 bg-warning/5 p-3 text-sm">
              <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-warning" />
              <div className="space-y-1">
                <p className="font-semibold">Submitting marks the ticket resolved.</p>
                {hasSavedFinalResponse && (
                  <p className="text-muted-foreground">The current final response will be replaced.</p>
                )}
              </div>
            </div>
            <div>
              <p className="mb-2 text-xs font-semibold text-muted-foreground">Final response preview</p>
              <div className="max-h-48 overflow-y-auto whitespace-pre-wrap break-words rounded-md border bg-surface-muted/50 p-3 text-sm leading-6">
                {confirmationPreview}
              </div>
            </div>
            {submission.error && (
              <p className="text-sm text-danger" role="alert">
                {submission.error instanceof ApiError && submission.error.status === 409
                  ? "The ticket changed after review. Close this dialog and review the current ticket before retrying."
                  : submission.error.message}
              </p>
            )}
          </div>
          <div className="flex flex-col-reverse justify-end gap-2 border-t p-5 sm:flex-row">
            <Button
              disabled={submission.isPending}
              onClick={() => setConfirmationOpen(false)}
              type="button"
              variant="outline"
            >
              Cancel
            </Button>
            <Button
              disabled={submission.isPending || pendingTicketMutations > 0 || confirmationPreview.trim().length === 0 || !confirmationVersion || !confirmationToken}
              onClick={() => {
                if (submissionInFlight.current || !confirmationToken || !confirmationVersion || !confirmationPreview.trim()) return;
                submissionInFlight.current = true;
                submission.mutate({ final_response: confirmationPreview, expected_updated_at: confirmationVersion, expected_review_token: confirmationToken, replace_existing: hasSavedFinalResponse });
              }}
              type="button"
              variant="danger"
            >
              {submission.isPending ? "Submitting…" : hasSavedFinalResponse ? "Confirm replacement" : "Confirm and resolve"}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
