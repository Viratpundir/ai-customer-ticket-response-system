import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  ArrowLeft,
  CalendarDays,
  ClipboardList,
  FileText,
  PencilLine,
  Sparkles,
  UserRound,
} from "lucide-react";
import { useEffect } from "react";
import { useForm, type Resolver } from "react-hook-form";
import { Link, useLocation, useParams } from "react-router-dom";
import { toast } from "sonner";
import { z } from "zod";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { notifyApiError } from "@/hooks/use-api-error";
import { getTicket, updateTicket } from "@/services/tickets";
import { ApiError } from "@/services/api";
import { ticketQueryKeys } from "@/features/tickets/query-keys";
import type { Ticket, TicketListResponse, TicketPriority, TicketStatus, TicketUpdateRequest } from "@/types/api";
import { TicketCustomFieldsEditor } from "@/features/tickets/TicketCustomFieldsEditor";
import { TicketAIActions } from "@/features/tickets/TicketAIActions";
import { TicketFinalResponseEditor } from "@/features/tickets/TicketFinalResponseEditor";

const priorityOptions: TicketPriority[] = ["low", "medium", "high", "critical", "urgent"];
const statusOptions: { value: TicketStatus; label: string }[] = [
  { value: "open", label: "Open" },
  { value: "in_progress", label: "In progress" },
  { value: "resolved", label: "Resolved" },
  { value: "closed", label: "Closed" },
];

const ticketEditSchema = z.object({
  customer_name: z.string().trim().min(1, "Customer name is required.").max(200),
  subject: z.string().trim().min(1, "Subject is required.").max(300),
  description: z.string().trim().min(1, "Description is required.").max(10_000),
  category: z.string().trim().min(1, "Category is required.").max(100),
  priority: z.enum(priorityOptions),
  status: z.enum(["open", "in_progress", "resolved", "closed"]),
});

type TicketEditValues = z.infer<typeof ticketEditSchema>;

function valuesFromTicket(ticket: Ticket): TicketEditValues {
  return {
    customer_name: ticket.customer_name,
    subject: ticket.subject,
    description: ticket.description,
    category: ticket.category,
    priority: ticket.priority,
    status: ticket.status,
  };
}

function findCachedTicket(
  queryClient: ReturnType<typeof useQueryClient>,
  ticketId: number,
): Ticket | undefined {
  const cachedDetail = queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(ticketId));
  if (cachedDetail) return cachedDetail;

  const cachedLists = queryClient.getQueriesData<TicketListResponse>({
    queryKey: ticketQueryKeys.lists(),
  });
  for (const [, response] of cachedLists) {
    const ticket = response?.tickets.find((item) => item.id === ticketId);
    if (ticket) return ticket;
  }
  return undefined;
}

function TicketCoreEditor({
  ticket,
  onTicketUpdated,
}: {
  ticket: Ticket;
  onTicketUpdated: (ticket: Ticket) => void;
}) {
  const queryClient = useQueryClient();
  const form = useForm<TicketEditValues>({
    resolver: zodResolver(ticketEditSchema) as Resolver<TicketEditValues>,
    defaultValues: valuesFromTicket(ticket),
  });
  const { reset } = form;
  const { id, customer_name, subject, description, category, priority, status } = ticket;

  useEffect(() => {
    reset({ customer_name, subject, description, category, priority, status });
  }, [reset, id, customer_name, subject, description, category, priority, status]);

  const mutation = useMutation({
    mutationFn: (payload: TicketUpdateRequest) => updateTicket(ticket.id, payload),
    onSuccess: async (updatedTicket) => {
      queryClient.setQueryData(ticketQueryKeys.detail(ticket.id), updatedTicket);
      queryClient.setQueriesData<TicketListResponse>(
        { queryKey: ticketQueryKeys.lists() },
        (current) => current
          ? {
              ...current,
              tickets: current.tickets.map((item) =>
                item.id === updatedTicket.id ? updatedTicket : item,
              ),
            }
          : current,
      );
      reset(valuesFromTicket(updatedTicket));
      onTicketUpdated(updatedTicket);
      await queryClient.invalidateQueries({ queryKey: ticketQueryKeys.lists() });
      toast.success(`${updatedTicket.ticket_number} updated`);
    },
    onError: notifyApiError,
  });

  const onSubmit = form.handleSubmit((values) => {
    const patch: TicketUpdateRequest = {};
    if (values.customer_name !== ticket.customer_name) patch.customer_name = values.customer_name;
    if (values.subject !== ticket.subject) patch.subject = values.subject;
    if (values.description !== ticket.description) patch.description = values.description;
    if (values.category !== ticket.category) patch.category = values.category;
    if (values.priority !== ticket.priority) patch.priority = values.priority;
    if (values.status !== ticket.status) patch.status = values.status;

    if (Object.keys(patch).length === 0) {
      toast.info("There are no ticket changes to save.");
      return;
    }
    mutation.mutate(patch);
  });

  return (
    <Card className="p-5 sm:p-6">
      <div className="mb-5 flex items-center gap-2">
        <PencilLine aria-hidden="true" className="size-4 text-muted-foreground" />
        <h2 className="text-base font-semibold">Ticket information</h2>
      </div>
      <form className="space-y-5" noValidate onSubmit={onSubmit}>
        <div className="grid gap-5 sm:grid-cols-2">
          <div className="space-y-2">
            <Label htmlFor="edit-customer-name">Customer name</Label>
            <Input id="edit-customer-name" maxLength={200} {...form.register("customer_name")} aria-invalid={Boolean(form.formState.errors.customer_name)} />
            {form.formState.errors.customer_name && <p className="text-xs text-danger">{form.formState.errors.customer_name.message}</p>}
          </div>
          <div className="space-y-2">
            <Label htmlFor="edit-category">Category</Label>
            <Input id="edit-category" maxLength={100} {...form.register("category")} aria-invalid={Boolean(form.formState.errors.category)} />
            {form.formState.errors.category && <p className="text-xs text-danger">{form.formState.errors.category.message}</p>}
          </div>
          <div className="space-y-2 sm:col-span-2">
            <Label htmlFor="edit-subject">Subject</Label>
            <Input id="edit-subject" maxLength={300} {...form.register("subject")} aria-invalid={Boolean(form.formState.errors.subject)} />
            {form.formState.errors.subject && <p className="text-xs text-danger">{form.formState.errors.subject.message}</p>}
          </div>
          <div className="space-y-2">
            <Label htmlFor="edit-priority">Priority</Label>
            <select className="h-10 w-full rounded-md border bg-surface px-3 text-sm" id="edit-priority" {...form.register("priority")}>
              {priorityOptions.map((priority) => <option key={priority} value={priority}>{priority}</option>)}
            </select>
          </div>
          <div className="space-y-2">
            <Label htmlFor="edit-status">Status</Label>
            <select className="h-10 w-full rounded-md border bg-surface px-3 text-sm" id="edit-status" {...form.register("status")}>
              {statusOptions.map((status) => <option key={status.value} value={status.value}>{status.label}</option>)}
            </select>
          </div>
          <div className="space-y-2 sm:col-span-2">
            <Label htmlFor="edit-description">Description</Label>
            <Textarea id="edit-description" maxLength={10_000} {...form.register("description")} aria-invalid={Boolean(form.formState.errors.description)} />
            {form.formState.errors.description && <p className="text-xs text-danger">{form.formState.errors.description.message}</p>}
          </div>
        </div>
        <div className="flex justify-end border-t pt-4">
          <Button disabled={!form.formState.isDirty || mutation.isPending} type="submit">
            {mutation.isPending ? "Saving…" : "Save ticket changes"}
          </Button>
        </div>
      </form>
    </Card>
  );
}

export function TicketDetailPage({ workspaceOnly = false }: { workspaceOnly?: boolean }) {
  const { ticketId: routeTicketId } = useParams();
  const ticketId = Number(routeTicketId);
  const location = useLocation();
  const queryClient = useQueryClient();
  const locationTicket = (location.state as { ticket?: Ticket } | null)?.ticket;
  const validTicketId = Number.isInteger(ticketId) && ticketId > 0;
  const cachedTicket = validTicketId
    ? findCachedTicket(queryClient, ticketId)
    : undefined;
  const ticketQuery = useQuery({
    queryKey: ticketQueryKeys.detail(ticketId),
    queryFn: ({ signal }) => getTicket(ticketId, signal),
    enabled: validTicketId,
    initialData: cachedTicket ?? (locationTicket?.id === ticketId ? locationTicket : undefined),
    initialDataUpdatedAt: 0,
    retry: false,
  });
  const ticket = ticketQuery.data;
  const setTicketOverride = (updated: Ticket) => queryClient.setQueryData(ticketQueryKeys.detail(updated.id), updated);

  if (!validTicketId || ticketQuery.isError || !ticket || (ticketQuery.isFetching && !ticketQuery.isFetchedAfterMount)) {
    const loading = validTicketId && !ticketQuery.isError && (ticketQuery.isPending || ticketQuery.isFetching);
    const notFound = ticketQuery.error instanceof ApiError && ticketQuery.error.status === 404;
    return (
      <div className="mx-auto max-w-2xl space-y-5">
        <Button asChild variant="ghost"><Link to="/tickets"><ArrowLeft aria-hidden="true" />Back to tickets</Link></Button>
        <Card className="space-y-3 p-5 sm:p-7">
          <div className="flex items-start gap-3">
            <AlertCircle aria-hidden="true" className="mt-0.5 size-5 shrink-0 text-warning" />
            <div className="space-y-2">
              <h1 className="text-xl font-semibold">{loading ? "Loading ticket..." : !validTicketId ? "Invalid ticket ID" : notFound ? "Ticket not found" : "Ticket details unavailable"}</h1>
              <p className="text-sm leading-6 text-muted-foreground">
                {loading ? "Fetching the latest ticket record." : notFound ? "This ticket no longer exists." : "The ticket could not be loaded."}
              </p>
              {!loading && validTicketId && !notFound && <Button onClick={() => void ticketQuery.refetch()} size="sm" variant="outline">Retry</Button>}
            </div>
          </div>
        </Card>
      </div>
    );
  }

  const createdAt = new Date(ticket.created_at);
  const createdAtText = Number.isNaN(createdAt.getTime())
    ? "—"
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(createdAt);
  const statusLabels: Record<TicketStatus, string> = {
    open: "Open",
    in_progress: "In progress",
    resolved: "Resolved",
    closed: "Closed",
  };
  const statusVariant = ticket.status === "resolved" || ticket.status === "closed"
    ? "success"
    : ticket.status === "open"
      ? "warning"
      : "default";
  const priorityVariant = ticket.priority === "critical" || ticket.priority === "urgent"
    ? "danger"
    : ticket.priority === "high"
      ? "warning"
      : "neutral";

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
        <div className="space-y-3">
          <Button asChild className="-ml-3" variant="ghost"><Link to="/tickets"><ArrowLeft aria-hidden="true" />Tickets</Link></Button>
          <div>
            <p className="text-xs font-bold tracking-widest text-primary">{ticket.ticket_number}</p>
            <h1 className="mt-2 text-2xl font-bold sm:text-[30px]">{ticket.subject}</h1>
            <p className="mt-1 text-sm text-muted-foreground">{ticket.customer_name}</p>
          </div>
        </div>
        <Button asChild variant="outline">
          {workspaceOnly ? (
            <Link to={`/tickets/${ticket.id}`} state={{ ticket }}><ArrowLeft aria-hidden="true" />Ticket details</Link>
          ) : (
            <Link to={`/tickets/${ticket.id}/ai`} state={{ ticket }}><Sparkles aria-hidden="true" />AI response workspace</Link>
          )}
        </Button>
      </div>
      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1.05fr)_minmax(360px,0.95fr)]">
        <div className="min-w-0 space-y-5">
          <Card className="p-5 sm:p-6">
            <div className="mb-5 flex items-center gap-2">
              <ClipboardList aria-hidden="true" className="size-4 text-muted-foreground" />
              <h2 className="text-base font-semibold">Ticket context</h2>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="flex items-start gap-3">
                <UserRound aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                <div className="min-w-0">
                  <p className="text-xs text-muted-foreground">Customer</p>
                  <p className="mt-1 break-words text-sm font-medium">{ticket.customer_name}</p>
                </div>
              </div>
              <div className="flex items-start gap-3">
                <CalendarDays aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                <div>
                  <p className="text-xs text-muted-foreground">Created</p>
                  <p className="mt-1 text-sm font-medium">{createdAtText}</p>
                </div>
              </div>
              <div className="flex items-start gap-3">
                <FileText aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                <div className="min-w-0">
                  <p className="text-xs text-muted-foreground">Category</p>
                  <p className="mt-1 break-words text-sm font-medium">{ticket.category}</p>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant={priorityVariant}>{ticket.priority}</Badge>
                <Badge variant={statusVariant}>{statusLabels[ticket.status]}</Badge>
              </div>
              <div className="border-t pt-4 sm:col-span-2">
                <h3 className="text-xs font-semibold text-muted-foreground">Description</h3>
                <p className="mt-2 whitespace-pre-wrap break-words text-sm leading-6">{ticket.description}</p>
              </div>
            </div>
          </Card>

          {!workspaceOnly && <>
            <TicketCoreEditor
              key={`${ticket.id}-${ticket.updated_at}`}
              onTicketUpdated={setTicketOverride}
              ticket={ticket}
            />
            <TicketCustomFieldsEditor ticketId={ticket.id} />
          </>}
        </div>

        <div className="min-w-0 space-y-5">
          <TicketAIActions onTicketUpdated={setTicketOverride} ticket={ticket} />

          <TicketFinalResponseEditor key={ticket.id} onTicketUpdated={setTicketOverride} ticket={ticket} />
        </div>
      </div>
    </div>
  );
}
