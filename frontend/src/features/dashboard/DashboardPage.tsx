import type { UseQueryResult } from "@tanstack/react-query";
import {
  Activity,
  AlertCircle,
  Database,
  RefreshCw,
  Server,
  Ticket as TicketIcon,
} from "lucide-react";
import { Link } from "react-router-dom";
import { notifyApiError } from "@/hooks/use-api-error";
import { Button } from "@/components/ui/button";
import { Badge, type BadgeProps } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import type {
  BackendHealth,
  EmbeddingRuntimeHealth,
  OllamaHealth,
  SolutionModelHealth,
  Ticket as TicketRecord,
  TicketListResponse,
  TicketStatus,
  VectorIndexStatus,
} from "@/types/api";
import {
  useDashboardBackendHealth,
  useDashboardEmbeddingHealth,
  useDashboardOllamaHealth,
  useDashboardSolutionModelHealth,
  useDashboardTickets,
  useDashboardVectorIndexStatus,
} from "@/features/dashboard/hooks/use-dashboard-queries";

type ServicePresentation = {
  label: string;
  detail: string;
  variant: NonNullable<BadgeProps["variant"]>;
};

interface ServiceCardProps<T> {
  title: string;
  icon: typeof Server;
  query: UseQueryResult<T, Error>;
  present: (data: T) => ServicePresentation;
}

async function retryQuery<T>(query: UseQueryResult<T, Error>): Promise<void> {
  const result = await query.refetch();
  if (result.isError) notifyApiError(result.error);
}

function ServiceCard<T>({ title, icon: Icon, query, present }: ServiceCardProps<T>) {
  const presentation = query.data === undefined ? undefined : present(query.data);

  return (
    <Card className="min-w-0 p-4 sm:p-5">
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <div className="grid size-9 shrink-0 place-items-center rounded-md bg-surface-muted text-muted-foreground">
            <Icon aria-hidden="true" className="size-4" />
          </div>
          <h2 className="truncate text-sm font-semibold">{title}</h2>
        </div>
        <Button
          aria-label={`Refresh ${title}`}
          disabled={query.isFetching}
          onClick={() => void retryQuery(query)}
          size="icon"
          title={`Refresh ${title}`}
          variant="ghost"
        >
          <RefreshCw aria-hidden="true" className={query.isFetching ? "motion-safe:animate-spin" : ""} />
        </Button>
      </div>

      {query.isPending ? (
        <div aria-busy="true" aria-label={`Checking ${title}`} className="mt-5 space-y-3" role="status">
          <div className="h-5 w-28 rounded bg-surface-muted motion-safe:animate-pulse" />
          <div className="h-4 w-4/5 rounded bg-surface-muted motion-safe:animate-pulse" />
        </div>
      ) : query.isError ? (
        <div className="mt-4 flex items-start gap-2" role="alert">
          <AlertCircle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-danger" />
          <div className="min-w-0">
            <p className="text-sm font-semibold text-danger">Unavailable</p>
            <p className="mt-1 break-words text-xs leading-5 text-muted-foreground">
              {query.error.message}
            </p>
            <Button
              className="mt-2"
              onClick={() => void retryQuery(query)}
              size="sm"
              variant="outline"
            >
              Retry {title}
            </Button>
          </div>
        </div>
      ) : presentation ? (
        <div className="mt-4 min-h-14">
          <Badge variant={presentation.variant}>{presentation.label}</Badge>
          <p className="mt-2 break-words text-xs leading-5 text-muted-foreground">
            {presentation.detail}
          </p>
        </div>
      ) : null}
    </Card>
  );
}

function backendPresentation(data: BackendHealth): ServicePresentation {
  const healthy = data.status === "ok";
  return {
    label: healthy ? "Connected" : "Unavailable",
    detail: `Health endpoint: ${data.status}`,
    variant: healthy ? "success" : "danger",
  };
}

function ollamaPresentation(data: OllamaHealth): ServicePresentation {
  if (!data.available) {
    return {
      label: "Unavailable",
      detail: data.error_message ?? "Ollama did not report as available.",
      variant: "danger",
    };
  }
  if (!data.model_installed) {
    return {
      label: "Model not installed",
      detail: `Configured model: ${data.configured_model}`,
      variant: "warning",
    };
  }
  return {
    label: "Available",
    detail: `${data.configured_model}${data.ollama_version ? ` · Ollama ${data.ollama_version}` : ""}`,
    variant: "success",
  };
}

function indexPresentation(data: VectorIndexStatus): ServicePresentation {
  if (!data.available) {
    return {
      label: "Unavailable",
      detail: "The backend reports no available index.",
      variant: "danger",
    };
  }
  if (!data.compatible) {
    return {
      label: "Incompatible",
      detail: `Reported dimension: ${data.embedding_dimensions}`,
      variant: "warning",
    };
  }
  if (data.vector_count === 0) {
    return {
      label: "Available · empty",
      detail: "The index is available but contains no vectors.",
      variant: "warning",
    };
  }
  return {
    label: "Available",
    detail: `${data.vector_count} vectors · ${data.embedding_dimensions} dimensions · ${data.distance_metric}`,
    variant: "success",
  };
}

function embeddingPresentation(data: EmbeddingRuntimeHealth): ServicePresentation {
  if (!data.model_directory_present || !data.dependencies_detected) return { label: "Unavailable", detail: "Model directory or runtime dependencies were not detected.", variant: "warning" };
  return { label: data.model_loaded ? "Loaded" : "Files detected", detail: data.model_loaded ? `${data.model_name} · ${data.expected_dimension} configured dimensions` : "Model not loaded; inference has not been verified by this check.", variant: data.model_loaded ? "success" : "neutral" };
}

function solutionModelPresentation(data: SolutionModelHealth): ServicePresentation {
  return data.available
    ? { label: "Available", detail: `${data.model_name} v${data.model_version} · ${data.dataset_version}`, variant: "success" }
    : { label: "Unavailable", detail: data.error_message ?? "Local solution model unavailable.", variant: "warning" };
}

export function SystemOverview() {
  const backend = useDashboardBackendHealth();
  const ollama = useDashboardOllamaHealth();
  const index = useDashboardVectorIndexStatus();
  const embeddings = useDashboardEmbeddingHealth();
  const solutionModel = useDashboardSolutionModelHealth();
  return (
    <section aria-labelledby="service-overview-title" className="space-y-3">
      <div className="flex items-center gap-2"><Activity aria-hidden="true" className="size-4 text-muted-foreground" /><h2 className="text-sm font-semibold" id="service-overview-title">System overview</h2></div>
      <div className="grid gap-3 md:grid-cols-3">
        <ServiceCard icon={Server} present={backendPresentation} query={backend} title="Backend API" />
        <ServiceCard icon={Activity} present={ollamaPresentation} query={ollama} title="Local LLM" />
        <ServiceCard icon={Database} present={indexPresentation} query={index} title="FAISS index" />
        <ServiceCard icon={Database} present={embeddingPresentation} query={embeddings} title="Embedding runtime" />
        <ServiceCard icon={Activity} present={solutionModelPresentation} query={solutionModel} title="Solution model" />
      </div>
    </section>
  );
}

const STATUS_ITEMS: { value: TicketStatus; label: string; variant: NonNullable<BadgeProps["variant"]> }[] = [
  { value: "open", label: "Open", variant: "warning" },
  { value: "in_progress", label: "In progress", variant: "default" },
  { value: "resolved", label: "Resolved", variant: "success" },
  { value: "closed", label: "Closed", variant: "neutral" },
];

const dateFormatter = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
});

function formatCreatedAt(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : dateFormatter.format(date);
}

function TicketDataError({
  error,
  onRetry,
}: {
  error: Error;
  onRetry: () => void;
}) {
  return (
    <div className="flex flex-col items-start gap-3 p-5 sm:flex-row sm:items-center sm:justify-between">
      <div className="flex items-start gap-3" role="alert">
        <AlertCircle aria-hidden="true" className="mt-0.5 size-5 shrink-0 text-danger" />
        <div>
          <h3 className="text-sm font-semibold">Ticket data unavailable</h3>
          <p className="mt-1 text-sm text-muted-foreground">{error.message}</p>
        </div>
      </div>
      <Button onClick={onRetry} variant="outline">Retry tickets</Button>
    </div>
  );
}

function LoadingTickets() {
  return (
    <div aria-busy="true" aria-label="Loading ticket data" className="space-y-4 p-5" role="status">
      <div className="h-8 w-40 rounded bg-surface-muted motion-safe:animate-pulse" />
      <div className="h-16 rounded bg-surface-muted motion-safe:animate-pulse" />
      <div className="h-10 rounded bg-surface-muted motion-safe:animate-pulse" />
    </div>
  );
}

function statusCount(data: TicketListResponse, status: TicketStatus): number {
  return data.tickets.filter((ticket) => ticket.status === status).length;
}

function TicketMetrics({ data }: { data: TicketListResponse }) {
  return (
    <div>
      <div className="grid grid-cols-2 divide-x divide-y border-y sm:grid-cols-5 sm:divide-y-0">
        <div className="col-span-2 px-4 py-4 sm:col-span-1 sm:py-3">
          <p className="text-xs font-medium text-muted-foreground">All tickets</p>
          <p className="mt-1 text-2xl font-semibold tabular-nums">{data.total}</p>
          <p className="text-[11px] text-muted-foreground">Full database count</p>
        </div>
        {STATUS_ITEMS.map(({ value, label }) => (
          <div className="px-4 py-4 sm:py-3" key={value}>
            <p className="text-xs font-medium text-muted-foreground">{label}</p>
            <p className="mt-1 text-2xl font-semibold tabular-nums">
              {statusCount(data, value)}
            </p>
            <p className="text-[11px] text-muted-foreground">This page</p>
          </div>
        ))}
      </div>
      <p className="px-4 pt-2 text-xs text-muted-foreground">
        Status counts reflect the {data.tickets.length} tickets fetched on this page, not all {data.total} tickets.
      </p>
    </div>
  );
}

function RecentTickets({
  tickets,
  total,
}: {
  tickets: TicketRecord[];
  total: number;
}) {
  if (tickets.length === 0) {
    return (
      <div className="grid min-h-48 place-items-center px-5 py-8 text-center" role="status">
        <div>
          <div className="mx-auto grid size-10 place-items-center rounded-full bg-surface-muted text-muted-foreground">
            <TicketIcon aria-hidden="true" className="size-5" />
          </div>
          <p className="mt-3 text-sm font-semibold">
            {total === 0 ? "No tickets yet" : "No tickets on this page"}
          </p>
          <p className="mt-1 text-sm text-muted-foreground">
            {total === 0
              ? "The API reports that there are no tickets."
              : "The API reports tickets exist, but this page returned no records."}
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[760px] border-collapse text-left text-sm">
        <thead>
          <tr className="border-y bg-surface-muted/60 text-xs text-muted-foreground">
            <th className="px-4 py-3 font-semibold">Ticket</th>
            <th className="px-4 py-3 font-semibold">Subject</th>
            <th className="px-4 py-3 font-semibold">Customer</th>
            <th className="px-4 py-3 font-semibold">Category</th>
            <th className="px-4 py-3 font-semibold">Priority</th>
            <th className="px-4 py-3 font-semibold">Status</th>
            <th className="px-4 py-3 font-semibold">Created</th>
          </tr>
        </thead>
        <tbody className="divide-y">
          {tickets.slice(0, 8).map((ticket) => {
            const statusItem = STATUS_ITEMS.find((item) => item.value === ticket.status);
            const priorityVariant =
              ticket.priority === "critical" || ticket.priority === "urgent"
                ? "danger"
                : ticket.priority === "high"
                  ? "warning"
                  : "neutral";
            return (
              <tr className="transition-colors hover:bg-surface-muted/50" key={ticket.id}>
                <td className="whitespace-nowrap px-4 py-3">
                  <Link
                    aria-label={`Open ${ticket.ticket_number} placeholder`}
                    className="font-semibold text-primary hover:underline"
                    state={{ ticket }}
                    to={`/tickets/${ticket.id}`}
                  >
                    {ticket.ticket_number}
                  </Link>
                </td>
                <td className="max-w-64 truncate px-4 py-3 font-medium">{ticket.subject}</td>
                <td className="max-w-40 truncate px-4 py-3 text-muted-foreground">
                  {ticket.customer_name}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-muted-foreground">
                  {ticket.category}
                </td>
                <td className="px-4 py-3">
                  <Badge variant={priorityVariant}>{ticket.priority}</Badge>
                </td>
                <td className="px-4 py-3">
                  <Badge variant={statusItem?.variant ?? "neutral"}>
                    {statusItem?.label ?? ticket.status}
                  </Badge>
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-muted-foreground">
                  {formatCreatedAt(ticket.created_at)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function DashboardPage() {
  const backend = useDashboardBackendHealth();
  const tickets = useDashboardTickets();
  const ollama = useDashboardOllamaHealth();
  const index = useDashboardVectorIndexStatus();
  const embeddings = useDashboardEmbeddingHealth();
  const solutionModel = useDashboardSolutionModelHealth();

  const refreshDashboard = async () => {
    const results = await Promise.all([
      backend.refetch(),
      tickets.refetch(),
      ollama.refetch(),
      index.refetch(),
      embeddings.refetch(),
      solutionModel.refetch(),
    ]);
    results.forEach((result) => {
      if (result.isError) notifyApiError(result.error);
    });
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div className="space-y-2">
          <p className="text-xs font-bold tracking-widest text-primary">OPERATIONS</p>
          <h1 className="text-2xl font-bold sm:text-[30px]">Dashboard</h1>
          <p className="text-sm text-muted-foreground">
            Live ticket and local service status from the support API.
          </p>
        </div>
        <Button
          className="self-start sm:self-auto"
          disabled={backend.isFetching || tickets.isFetching || ollama.isFetching || index.isFetching || embeddings.isFetching || solutionModel.isFetching}
          onClick={() => void refreshDashboard()}
          variant="outline"
        >
          <RefreshCw aria-hidden="true" className="size-4" />
          Refresh dashboard
        </Button>
      </div>

      <SystemOverview />

      <section aria-labelledby="ticket-overview-title" className="space-y-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <TicketIcon aria-hidden="true" className="size-4 text-muted-foreground" />
            <h2 className="text-sm font-semibold" id="ticket-overview-title">Ticket overview</h2>
          </div>
          <Button
            aria-label="Refresh ticket data"
            disabled={tickets.isFetching}
            onClick={() => void retryQuery(tickets)}
            size="icon"
            title="Refresh ticket data"
            variant="ghost"
          >
            <RefreshCw aria-hidden="true" className={tickets.isFetching ? "motion-safe:animate-spin" : ""} />
          </Button>
        </div>
        <Card>
          {tickets.isPending ? (
            <LoadingTickets />
          ) : tickets.isError ? (
            <TicketDataError
              error={tickets.error}
              onRetry={() => void retryQuery(tickets)}
            />
          ) : tickets.data ? (
            <>
              <TicketMetrics data={tickets.data} />
              <div className="flex items-center justify-between gap-3 px-5 pb-3 pt-5">
                <div>
                  <h3 className="text-sm font-semibold">Recent tickets</h3>
                  <p className="mt-1 text-xs text-muted-foreground">
                    Newest records from the first {tickets.data.limit} results.
                  </p>
                </div>
                {tickets.data.total > 0 && (
                  <Link className="text-sm font-semibold text-primary hover:underline" to="/tickets">
                    View tickets
                  </Link>
                )}
              </div>
              <RecentTickets
                tickets={tickets.data.tickets}
                total={tickets.data.total}
              />
            </>
          ) : null}
        </Card>
      </section>

      <p className="text-xs leading-5 text-muted-foreground">
        Index availability and compatibility are reported by the backend; freshness against current knowledge records is not exposed by this status endpoint.
      </p>
    </div>
  );
}