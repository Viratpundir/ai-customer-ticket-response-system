import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DashboardPage } from "@/features/dashboard/DashboardPage";
import { getVectorIndexStatus } from "@/services/knowledge";
import { listTickets } from "@/services/tickets";
import { getBackendHealth, getEmbeddingRuntimeHealth, getOllamaHealth, getSolutionModelHealth } from "@/services/system";
import type {
  OllamaHealth,
  Ticket,
  TicketListResponse,
  TicketStatus,
  VectorIndexStatus,
} from "@/types/api";

vi.mock("@/services/knowledge", () => ({
  getVectorIndexStatus: vi.fn(),
}));
vi.mock("@/services/tickets", () => ({
  listTickets: vi.fn(),
}));
vi.mock("@/services/system", () => ({
  getBackendHealth: vi.fn(),
  getOllamaHealth: vi.fn(),
  getEmbeddingRuntimeHealth: vi.fn(),
  getSolutionModelHealth: vi.fn(),
}));

const statusValues: TicketStatus[] = ["open", "in_progress", "resolved", "closed"];

function makeTicket(id: number, status: TicketStatus): Ticket {
  return {
    id,
    ticket_number: `TKT-${String(id).padStart(3, "0")}`,
    customer_name: `Customer ${id}`,
    subject: `Support request ${id}`,
    description: "Synthetic test fixture only.",
    category: "technical_issue",
    priority: "high",
    predicted_solution: null,
    generated_response: null,
    final_response: null,
    status,
    created_at: "2026-12-01T12:00:00Z",
    updated_at: "2026-12-01T12:00:00Z",
    review_token: "a".repeat(64),
  };
}

function ticketPage(tickets: Ticket[], total = tickets.length): TicketListResponse {
  return { tickets, total, skip: 0, limit: 100 };
}

const healthyBackend = { status: "ok" };
const healthyOllama: OllamaHealth = {
  available: true,
  ollama_version: "test-version",
  configured_model: "local-test-model",
  model_installed: true,
  error_message: null,
};
const availableIndex: VectorIndexStatus = {
  available: true,
  generation_id: "test-generation",
  generation_timestamp: "2026-12-01T12:00:00Z",
  vector_count: 12,
  embedding_model_identifier: "local-test-model",
  embedding_dimensions: 384,
  distance_metric: "inner_product_cosine",
  compatible: true,
  error_message: null,
};

function renderDashboard() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(getBackendHealth).mockResolvedValue(healthyBackend);
  vi.mocked(listTickets).mockResolvedValue(ticketPage([]));
  vi.mocked(getOllamaHealth).mockResolvedValue(healthyOllama);
  vi.mocked(getVectorIndexStatus).mockResolvedValue(availableIndex);
  vi.mocked(getEmbeddingRuntimeHealth).mockResolvedValue({ model_name: "local-embedding", model_directory_present: true, dependencies_detected: true, model_loaded: false, expected_dimension: 384 });
  vi.mocked(getSolutionModelHealth).mockResolvedValue({ available: true, model_name: "local-solution", model_version: "1", dataset_version: "synthetic", prediction_method: "tfidf", error_message: null });
});

afterEach(() => {
  cleanup();
});

describe("DashboardPage", () => {
  it("shows independently loading ticket data", () => {
    vi.mocked(listTickets).mockReturnValue(new Promise(() => {}));

    renderDashboard();

    expect(screen.getByRole("status", { name: "Loading ticket data" })).toBeInTheDocument();
  });

  it("shows the global total and labels status counts as page-level", async () => {
    const tickets = Array.from({ length: 100 }, (_, index) =>
      makeTicket(index + 1, statusValues[index % statusValues.length]!),
    );
    vi.mocked(listTickets).mockResolvedValue(ticketPage(tickets, 120));

    renderDashboard();

    expect(await screen.findByText("Full database count")).toBeInTheDocument();
    expect(screen.getByText("120")).toBeInTheDocument();
    expect(
      screen.getByText(
        "Status counts reflect the 100 tickets fetched on this page, not all 120 tickets.",
      ),
    ).toBeInTheDocument();
    expect(screen.getAllByText("25")).toHaveLength(4);
    expect(screen.getByText("TKT-001")).toBeInTheDocument();
    expect(screen.getByText("Customer 1")).toBeInTheDocument();
  });

  it("shows an explicit empty state when the API reports no tickets", async () => {
    vi.mocked(listTickets).mockResolvedValue(ticketPage([], 0));

    renderDashboard();

    expect(await screen.findByText("No tickets yet")).toBeInTheDocument();
    expect(screen.getByText("The API reports that there are no tickets.")).toBeInTheDocument();
  });

  it.each([
    ["Backend API", () => vi.mocked(getBackendHealth).mockRejectedValue(new Error("Backend health unavailable")), "Backend health unavailable"],
    ["Local LLM", () => vi.mocked(getOllamaHealth).mockRejectedValue(new Error("Ollama unavailable")), "Ollama unavailable"],
    ["FAISS index", () => vi.mocked(getVectorIndexStatus).mockRejectedValue(new Error("Index unavailable")), "Index unavailable"],
  ])("keeps ticket results visible when %s fails", async (_service, failService, errorText) => {
    vi.mocked(listTickets).mockResolvedValue(ticketPage([makeTicket(7, "open")]));
    failService();

    renderDashboard();

    expect(await screen.findByText("TKT-007")).toBeInTheDocument();
    expect(await screen.findByText(errorText)).toBeInTheDocument();
  });

  it("shows API-reported service readiness without inferring readiness from one service", async () => {
    vi.mocked(getOllamaHealth).mockResolvedValue({
      ...healthyOllama,
      model_installed: false,
    });
    vi.mocked(getVectorIndexStatus).mockResolvedValue({
      ...availableIndex,
      vector_count: 0,
    });

    renderDashboard();

    expect(await screen.findByText("Connected")).toBeInTheDocument();
    expect(screen.getByText("Model not installed")).toBeInTheDocument();
    expect(screen.getByText("Available · empty")).toBeInTheDocument();
  });

  it("allows retry after the ticket endpoint fails", async () => {
    vi.mocked(listTickets)
      .mockRejectedValueOnce(new Error("Ticket API unavailable"))
      .mockResolvedValueOnce(ticketPage([makeTicket(9, "resolved")]));

    renderDashboard();

    expect(await screen.findByText("Ticket data unavailable")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Retry tickets" }));

    expect(await screen.findByText("TKT-009")).toBeInTheDocument();
    await waitFor(() => expect(listTickets).toHaveBeenCalledTimes(2));
  });

  it("passes TanStack Query cancellation signals to the service layer", async () => {
    renderDashboard();

    expect(await screen.findByText("Connected")).toBeInTheDocument();
    const [signal] = vi.mocked(getBackendHealth).mock.calls[0] ?? [];
    expect(signal).toBeDefined();
    expect(signal).toHaveProperty("aborted", false);
  });
});
