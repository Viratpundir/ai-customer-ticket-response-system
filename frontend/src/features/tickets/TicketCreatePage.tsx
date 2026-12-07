import { useQuery } from "@tanstack/react-query";
import { AlertCircle, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { listDynamicFields } from "@/services/fields";
import { fieldQueryKeys } from "@/features/tickets/query-keys";
import { TicketCreateForm } from "@/features/tickets/TicketCreateForm";

export function TicketCreatePage() {
  const fieldsQuery = useQuery({
    queryKey: fieldQueryKeys.active,
    queryFn: ({ signal }) => listDynamicFields(false, signal),
    staleTime: 60_000,
    retry: false,
  });

  return (
    <div className="space-y-7">
      <header className="space-y-2">
        <p className="text-xs font-bold tracking-widest text-primary">SUPPORT / NEW</p>
        <h1 className="text-2xl font-bold sm:text-[30px]">Create ticket</h1>
        <p className="text-sm text-muted-foreground">
          Add the customer’s issue and any applicable structured fields.
        </p>
      </header>

      {fieldsQuery.isPending ? (
        <Card aria-busy="true" className="p-5" role="status">
          <div className="h-5 w-48 rounded bg-surface-muted motion-safe:animate-pulse" />
          <div className="mt-4 h-10 rounded bg-surface-muted motion-safe:animate-pulse" />
        </Card>
      ) : fieldsQuery.isError ? (
        <Card className="flex flex-col items-start gap-3 p-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-3" role="alert">
            <AlertCircle aria-hidden="true" className="mt-0.5 size-5 text-danger" />
            <div>
              <p className="text-sm font-semibold">Ticket field definitions unavailable</p>
              <p className="mt-1 text-sm text-muted-foreground">{fieldsQuery.error.message}</p>
            </div>
          </div>
          <Button onClick={() => void fieldsQuery.refetch()} variant="outline">
            <RefreshCw aria-hidden="true" />Retry fields
          </Button>
        </Card>
      ) : (
        <TicketCreateForm fields={fieldsQuery.data ?? []} />
      )}
    </div>
  );
}