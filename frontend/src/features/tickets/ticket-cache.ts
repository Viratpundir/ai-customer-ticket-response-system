import type { QueryClient } from "@tanstack/react-query";
import { ticketQueryKeys } from "@/features/tickets/query-keys";
import type { Ticket, TicketListResponse } from "@/types/api";
import { getTicket } from "@/services/tickets";

export async function refreshTicketInCache(queryClient: QueryClient, ticket: Ticket): Promise<Ticket> {
  await queryClient.cancelQueries({ queryKey: ticketQueryKeys.detail(ticket.id) });
  const latest = await getTicket(ticket.id);
  return mergeTicketIntoCache(queryClient, latest, latest);
}

export function mergeTicketIntoCache(
  queryClient: QueryClient,
  fallbackTicket: Ticket,
  patch: Partial<Ticket>,
): Ticket {
  const current = queryClient.getQueryData<Ticket>(
    ticketQueryKeys.detail(fallbackTicket.id),
  ) ?? fallbackTicket;
  const updated = { ...current, ...patch };

  queryClient.setQueryData(ticketQueryKeys.detail(updated.id), updated);
  queryClient.setQueriesData<TicketListResponse>(
    { queryKey: ticketQueryKeys.lists() },
    (list) => list
      ? {
          ...list,
          tickets: list.tickets.map((ticket) =>
            ticket.id === updated.id ? { ...ticket, ...patch } : ticket,
          ),
        }
      : list,
  );
  return updated;
}
