import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, ArrowRight, Plus, RefreshCw, Search, Ticket as TicketIcon, Trash2 } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { toast } from "sonner";
import { Badge, type BadgeProps } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { notifyApiError } from "@/hooks/use-api-error";
import { deleteTicket, listTickets } from "@/services/tickets";
import type { Ticket, TicketListFilters, TicketListResponse, TicketPriority, TicketStatus } from "@/types/api";
import { ticketQueryKeys } from "@/features/tickets/query-keys";

const PAGE_SIZE_OPTIONS = [10, 20, 50, 100];

const statusPresentation: Record<
  TicketStatus,
  { label: string; variant: NonNullable<BadgeProps["variant"]> }
> = {
  open: { label: "Open", variant: "warning" },
  in_progress: { label: "In progress", variant: "default" },
  resolved: { label: "Resolved", variant: "success" },
  closed: { label: "Closed", variant: "neutral" },
};

function priorityVariant(priority: TicketPriority): NonNullable<BadgeProps["variant"]> {
  if (priority === "critical" || priority === "urgent") return "danger";
  if (priority === "high") return "warning";
  if (priority === "medium") return "default";
  return "neutral";
}

const dateFormatter = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "short",
});

function createdAtLabel(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : dateFormatter.format(date);
}

function LoadingTickets() {
  return (
    <div aria-busy="true" aria-label="Loading tickets" className="space-y-3 p-5" role="status">
      {Array.from({ length: 5 }, (_, index) => (
        <div className="h-12 rounded-md bg-surface-muted motion-safe:animate-pulse" key={index} />
      ))}
    </div>
  );
}

function TicketTable({
  tickets,
  onDelete,
}: {
  tickets: Ticket[];
  onDelete: (ticket: Ticket) => void;
}) {
  return (
    <div aria-label="Ticket table" className="relative max-w-full overflow-x-auto" role="region" tabIndex={0}>
      <table className="w-full min-w-[880px] border-collapse text-left text-sm">
        <thead>
          <tr className="border-y bg-surface-muted/60 text-xs text-muted-foreground">
            <th className="px-4 py-3 font-semibold">Ticket</th>
            <th className="px-4 py-3 font-semibold">Subject</th>
            <th className="px-4 py-3 font-semibold">Customer</th>
            <th className="px-4 py-3 font-semibold">Category</th>
            <th className="px-4 py-3 font-semibold">Priority</th>
            <th className="px-4 py-3 font-semibold">Status</th>
            <th className="px-4 py-3 font-semibold">Created</th>
            <th className="px-4 py-3"><span className="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody className="divide-y">
          {tickets.map((ticket) => (
            <tr className="transition-colors hover:bg-surface-muted/50" key={ticket.id}>
              <td className="whitespace-nowrap px-4 py-3">
                <Link
                  aria-label={`Open ${ticket.ticket_number} ticket`}
                  className="font-semibold text-primary hover:underline"
                  state={{ ticket }}
                  to={`/tickets/${ticket.id}`}
                >
                  {ticket.ticket_number}
                </Link>
              </td>
              <td className="min-w-56 max-w-64 whitespace-normal px-4 py-3 font-medium [overflow-wrap:anywhere]">{ticket.subject}</td>
              <td className="max-w-40 truncate px-4 py-3 text-muted-foreground">
                {ticket.customer_name}
              </td>
              <td className="whitespace-nowrap px-4 py-3 text-muted-foreground">
                {ticket.category}
              </td>
              <td className="px-4 py-3">
                <Badge variant={priorityVariant(ticket.priority)}>{ticket.priority}</Badge>
              </td>
              <td className="px-4 py-3">
                <Badge variant={statusPresentation[ticket.status].variant}>
                  {statusPresentation[ticket.status].label}
                </Badge>
              </td>
              <td className="whitespace-nowrap px-4 py-3 text-muted-foreground">
                {createdAtLabel(ticket.created_at)}
              </td>
              <td className="px-3 py-2 text-right">
                <Button
                  aria-label={`Delete ${ticket.ticket_number}`}
                  onClick={() => onDelete(ticket)}
                  size="icon"
                  title={`Delete ${ticket.ticket_number}`}
                  variant="ghost"
                >
                  <Trash2 aria-hidden="true" />
                </Button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function TicketsPage() {
  const queryClient = useQueryClient();
  const [skip, setSkip] = useState(0);
  const [limit, setLimit] = useState(20);
  const [ticketToDelete, setTicketToDelete] = useState<Ticket | null>(null);
  const [searchText, setSearchText] = useState("");
  const [filters, setFilters] = useState<TicketListFilters>({});
  const activeFilters = Object.keys(filters).length > 0 ? filters : undefined;
  const ticketsQuery = useQuery({
    queryKey: ticketQueryKeys.list(skip, limit, activeFilters),
    queryFn: ({ signal }) => activeFilters ? listTickets(skip, limit, signal, activeFilters) : listTickets(skip, limit, signal),
    staleTime: 20_000,
    retry: false,
  });

  const deletion = useMutation({
    mutationFn: (ticket: Ticket) => deleteTicket(ticket.id),
    onSuccess: async (_, deletedTicket) => {
      queryClient.removeQueries({ queryKey: ticketQueryKeys.detail(deletedTicket.id) });
      queryClient.removeQueries({ queryKey: ticketQueryKeys.fieldValues(deletedTicket.id) });
      queryClient.setQueriesData<TicketListResponse>(
        { queryKey: ticketQueryKeys.lists() },
        (current) => current && current.tickets.some((ticket) => ticket.id === deletedTicket.id)
          ? {
              ...current,
              tickets: current.tickets.filter((ticket) => ticket.id !== deletedTicket.id),
              total: Math.max(0, current.total - 1),
            }
          : current,
      );
      const currentPageRows = ticketsQuery.data?.tickets.length ?? 0;
      if (currentPageRows <= 1 && skip > 0) setSkip(Math.max(0, skip - limit));
      setTicketToDelete(null);
      toast.success(`${deletedTicket.ticket_number} deleted`);
      await queryClient.invalidateQueries({ queryKey: ticketQueryKeys.lists() });
    },
    onError: (error) => notifyApiError(error),
  });

  const data = ticketsQuery.data;
  const pageCount = data ? Math.max(1, Math.ceil(data.total / limit)) : 1;
  const pageNumber = Math.floor(skip / limit) + 1;
  const rangeStart = data && data.total > 0 ? skip + 1 : 0;
  const rangeEnd = data ? Math.min(skip + data.tickets.length, data.total) : 0;

  return (
    <div className="space-y-7">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div className="space-y-2">
          <p className="text-xs font-bold tracking-widest text-primary">SUPPORT</p>
          <h1 className="text-2xl font-bold sm:text-[30px]">Tickets</h1>
          <p className="text-sm text-muted-foreground">Browse and manage the support queue.</p>
        </div>
        <Button asChild className="self-start sm:self-auto">
          <Link to="/tickets/new"><Plus aria-hidden="true" />Create ticket</Link>
        </Button>
      </div>

      <Card>
        <div className="grid gap-3 border-b p-4 sm:grid-cols-2 lg:grid-cols-[minmax(0,1fr)_repeat(3,minmax(140px,0.5fr))] sm:px-5">
          <form className="flex min-w-0 gap-2" onSubmit={(event) => { event.preventDefault(); setSkip(0); setFilters((current) => { const next = { ...current }; const value = searchText.trim(); if (value) next.search = value; else delete next.search; return next; }); }}>
            <Input aria-label="Search tickets" className="min-w-0" maxLength={200} onChange={(event) => setSearchText(event.currentTarget.value)} placeholder="Search tickets" value={searchText} />
            <Button aria-label="Submit ticket search" size="icon" title="Search tickets" type="submit" variant="outline"><Search aria-hidden="true" /></Button>
          </form>
          <select aria-label="Filter ticket status" className="h-10 min-w-0 rounded-md border bg-surface px-3 text-sm" onChange={(event) => { const value = event.currentTarget.value as TicketStatus | ""; setSkip(0); setFilters((current) => { const next = { ...current }; if (value) next.status = value; else delete next.status; return next; }); }} value={filters.status ?? ""}><option value="">All statuses</option><option value="open">Open</option><option value="in_progress">In progress</option><option value="resolved">Resolved</option><option value="closed">Closed</option></select>
          <select aria-label="Filter ticket priority" className="h-10 min-w-0 rounded-md border bg-surface px-3 text-sm" onChange={(event) => { const value = event.currentTarget.value as TicketPriority | ""; setSkip(0); setFilters((current) => { const next = { ...current }; if (value) next.priority = value; else delete next.priority; return next; }); }} value={filters.priority ?? ""}><option value="">All priorities</option>{(["low", "medium", "high", "critical", "urgent"] as TicketPriority[]).map((value) => <option key={value} value={value}>{value}</option>)}</select>
          <select aria-label="Sort tickets" className="h-10 min-w-0 rounded-md border bg-surface px-3 text-sm" onChange={(event) => { const value = event.currentTarget.value as NonNullable<TicketListFilters["sort"]>; setSkip(0); setFilters((current) => { const next = { ...current }; if (value === "newest") delete next.sort; else next.sort = value; return next; }); }} value={filters.sort ?? "newest"}><option value="newest">Newest first</option><option value="oldest">Oldest first</option><option value="priority_high">Highest priority</option><option value="priority_low">Lowest priority</option></select>
        </div>
        <div className="flex flex-col gap-3 border-b p-4 sm:flex-row sm:items-center sm:justify-between sm:px-5">
          <div>
            <h2 className="text-sm font-semibold">Ticket queue</h2>
            <p className="mt-1 text-xs text-muted-foreground">
              {data ? `${data.total} ${activeFilters ? "matching" : "total"} tickets` : "Ticket records from the backend"}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <label className="text-xs text-muted-foreground" htmlFor="ticket-page-size">
              Rows per page
            </label>
            <select
              className="h-9 rounded-md border bg-surface px-2 text-sm"
              id="ticket-page-size"
              onChange={(event) => {
                setLimit(Number(event.currentTarget.value));
                setSkip(0);
              }}
              value={limit}
            >
              {PAGE_SIZE_OPTIONS.map((size) => <option key={size} value={size}>{size}</option>)}
            </select>
            <Button
              aria-label="Refresh ticket list"
              disabled={ticketsQuery.isFetching}
              onClick={() => void ticketsQuery.refetch()}
              size="icon"
              title="Refresh ticket list"
              variant="ghost"
            >
              <RefreshCw aria-hidden="true" className={ticketsQuery.isFetching ? "motion-safe:animate-spin" : ""} />
            </Button>
          </div>
        </div>

        {ticketsQuery.isPending ? (
          <LoadingTickets />
        ) : ticketsQuery.isError ? (
          <div className="flex flex-col items-start gap-3 p-5 sm:flex-row sm:items-center sm:justify-between" role="alert">
            <div>
              <p className="text-sm font-semibold">Ticket list unavailable</p>
              <p className="mt-1 text-sm text-muted-foreground">{ticketsQuery.error.message}</p>
            </div>
            <Button onClick={() => void ticketsQuery.refetch()} variant="outline">Retry</Button>
          </div>
        ) : data ? (
          data.tickets.length === 0 ? (
            <div className="grid min-h-56 place-items-center px-5 py-10 text-center" role="status">
              <div>
                <div className="mx-auto grid size-11 place-items-center rounded-full bg-surface-muted text-muted-foreground">
                  <TicketIcon aria-hidden="true" className="size-5" />
                </div>
                <p className="mt-3 text-sm font-semibold">
                  {data.total === 0 ? (filters.search || filters.status || filters.priority ? "No matching tickets" : "No tickets yet") : "No tickets on this page"}
                </p>
                <p className="mt-1 text-sm text-muted-foreground">
                  {data.total === 0
                    ? (filters.search || filters.status || filters.priority ? "Try a different search or filter." : "The backend reports an empty ticket list.")
                    : "No ticket records were returned for this page."}
                </p>
              </div>
            </div>
          ) : (
            <TicketTable
              onDelete={(ticket) => {
                deletion.reset();
                setTicketToDelete(ticket);
              }}
              tickets={data.tickets}
            />
          )
        ) : null}

        <div className="flex flex-col gap-3 border-t px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-5">
          <p aria-live="polite" className="text-xs text-muted-foreground">
            {ticketsQuery.isSuccess
              ? `Showing ${rangeStart}–${rangeEnd} of ${data?.total ?? 0}`
              : "Pagination is available when ticket data loads."}
          </p>
          <div className="flex items-center justify-between gap-3 sm:justify-end">
            <span className="text-xs text-muted-foreground">Page {pageNumber} of {pageCount}</span>
            <div className="flex gap-1">
              <Button
                aria-label="Previous ticket page"
                disabled={skip === 0 || !ticketsQuery.isSuccess}
                onClick={() => setSkip(Math.max(0, skip - limit))}
                size="icon"
                variant="outline"
              >
                <ArrowLeft aria-hidden="true" />
              </Button>
              <Button
                aria-label="Next ticket page"
                disabled={!data || skip + limit >= data.total}
                onClick={() => setSkip(skip + limit)}
                size="icon"
                variant="outline"
              >
                <ArrowRight aria-hidden="true" />
              </Button>
            </div>
          </div>
        </div>
      </Card>

      <Dialog
        onOpenChange={(open) => {
          if (!open && !deletion.isPending) setTicketToDelete(null);
        }}
        open={ticketToDelete !== null}
      >
        <DialogContent className="inset-y-auto left-1/2 top-1/2 w-[min(28rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-lg border p-0">
          <div className="space-y-2 border-b p-5 pr-12">
            <DialogTitle className="text-base font-semibold">Delete ticket?</DialogTitle>
            <DialogDescription>
              This permanently deletes {ticketToDelete?.ticket_number}. This action cannot be undone.
            </DialogDescription>
          </div>
          {deletion.error && (
            <p className="px-5 pt-4 text-sm text-danger" role="alert">{deletion.error.message}</p>
          )}
          <div className="flex justify-end gap-2 p-5">
            <Button
              disabled={deletion.isPending}
              onClick={() => setTicketToDelete(null)}
              variant="outline"
            >
              Cancel
            </Button>
            <Button
              disabled={deletion.isPending || ticketToDelete === null}
              onClick={() => ticketToDelete && deletion.mutate(ticketToDelete)}
              variant="danger"
            >
              {deletion.isPending ? "Deleting…" : "Delete ticket"}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}