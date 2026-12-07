import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useParams } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TicketsPage } from "@/features/tickets/TicketsPage";
import { TicketCreateForm } from "@/features/tickets/TicketCreateForm";
import { TicketDetailPage } from "@/features/tickets/TicketDetailPage";
import { AIResponsePage } from "@/features/tickets/AIResponsePage";
import {
  classifyTicket,
  createTicket,
  deleteTicket,
  generateTicketResponseDraft,
  generateTicketSolution,
  getMLSolutionPrediction,
  getTicket,
  listTickets,
  predictTicketPriority,
  predictMLSolution,
  submitFinalResponse,
  updateTicket,
  selectTicketSuggestion,
} from "@/services/tickets";
import { generateRagResponse, getRAGContextPolicy, getRagHistory } from "@/services/rag";
import { ApiError } from "@/services/api";
import {
  getTicketFieldValues,
  listDynamicFields,
  updateTicketFieldValues,
} from "@/services/fields";
import { ticketQueryKeys } from "@/features/tickets/query-keys";
import { refreshSolutionPrediction, startSolutionPrediction } from "@/features/tickets/solution-prediction";
import type {
  DynamicField,
  MLSolutionPrediction,
  Ticket,
  TicketFieldValue,
  TicketFieldValuesRead,
  TicketListResponse,
  TicketRAGGenerationResponse,
  SolutionProvenance,
} from "@/types/api";

vi.mock("@/services/tickets", () => ({
  listTickets: vi.fn(),
  createTicket: vi.fn(),
  updateTicket: vi.fn(),
  deleteTicket: vi.fn(),
  classifyTicket: vi.fn(),
  predictTicketPriority: vi.fn(),
  generateTicketSolution: vi.fn(),
  getMLSolutionPrediction: vi.fn(),
  getTicket: vi.fn(),
  predictMLSolution: vi.fn(),
  generateTicketResponseDraft: vi.fn(),
  submitFinalResponse: vi.fn(),
  selectTicketSuggestion: vi.fn(),
}));
vi.mock("@/services/rag", () => ({ generateRagResponse: vi.fn(), getRAGContextPolicy: vi.fn(), getRagHistory: vi.fn() }));
vi.mock("@/services/fields", () => ({
  listDynamicFields: vi.fn(),
  getTicketFieldValues: vi.fn(),
  updateTicketFieldValues: vi.fn(),
}));

function makeTicket(id: number, overrides: Partial<Ticket> = {}): Ticket {
  return {
    id,
    ticket_number: `TKT-${String(id).padStart(6, "0")}`,
    customer_name: `Customer ${id}`,
    subject: `Support request ${id}`,
    description: `Description for ticket ${id}`,
    category: "technical_issue",
    priority: "medium",
    predicted_solution: null,
    generated_response: null,
    final_response: null,
    status: "open",
    created_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-01T10:00:00Z",
    review_token: "a".repeat(64),
    ...overrides,
  };
}

function makeList(
  tickets: Ticket[],
  total = tickets.length,
  skip = 0,
  limit = 20,
): TicketListResponse {
  return { tickets, total, skip, limit };
}

const regionField: DynamicField = {
  id: 8,
  field_name: "service_region",
  field_label: "Service region",
  field_type: "dropdown",
  required: true,
  options: ["north", "south"],
  default_value: null,
  placeholder: null,
  description: null,
  is_active: true,
  display_order: 1,
  created_at: "2026-12-01T00:00:00Z",
  updated_at: "2026-12-01T00:00:00Z",
};

function makeTicketFieldValue(value: string): TicketFieldValue {
  return {
    field_id: regionField.id,
    field_name: regionField.field_name,
    field_label: regionField.field_label,
    field_type: regionField.field_type,
    field_value: value,
    created_at: "2026-12-01T00:00:00Z",
    updated_at: "2026-12-01T00:00:00Z",
  };
}

function makeFieldValues(ticketId: number, values: TicketFieldValue[] = []): TicketFieldValuesRead {
  return { ticket_id: ticketId, custom_fields: values };
}

function makeRagResponse(
  ticketId: number,
  overrides: Partial<TicketRAGGenerationResponse> = {},
): TicketRAGGenerationResponse {
  return {
    rag_run: {
      id: 501,
      ticket_id: ticketId,
      top_k: 5,
      retrieval_threshold: null,
      retrieval_sufficient: true,
      human_investigation_recommended: false,
      status: "completed",
      embedding_duration_ms: 12,
      retrieval_duration_ms: 18,
      generation_duration_ms: 40,
      total_duration_ms: 70,
      created_at: "2026-12-01T10:01:00Z",
      completed_at: "2026-12-01T10:01:01Z",
      sources: [
        {
          id: 701,
          rag_run_id: 501,
          chunk_id: 81,
          document_id: 41,
          document_filename: "support-guide.md",
          page_number: 3,
          chunk_index: 2,
          rank: 1,
          similarity_score: 0.73421,
          included_in_prompt: true,
          created_at: "2026-12-01T10:01:00Z",
        },
        {
          id: 702,
          rag_run_id: 501,
          chunk_id: 82,
          document_id: 42,
          document_filename: "other-guide.txt",
          page_number: null,
          chunk_index: 0,
          rank: 2,
          similarity_score: 0.42,
          included_in_prompt: false,
          created_at: "2026-12-01T10:01:00Z",
        },
      ],
    },
    generated_response: "Please restart the fictional service and reply if the issue continues.",
    retrieval_assessment: "results_available",
    evidence_assessment: "available_for_review",
    source_references: ["S1"],
    source_attributions: [
      { source_id: "S1", source_record_id: 701, included_in_prompt: true },
      { source_id: "S2", source_record_id: 702, included_in_prompt: false },
    ],
    ...overrides,
  };
}

function makeMLPrediction(ticketId: number, overrides: Partial<MLSolutionPrediction> = {}): MLSolutionPrediction {
  return {
    id: 1, ticket_id: ticketId, predicted_solution: "Use the official password-reset flow.",
    model_name: "local-tfidf", model_version: "1", prediction_method: "tfidf_cosine",
    dataset_version: "synthetic-v1", dataset_sha256: "test-hash", similarity: 0.72,
    similarity_threshold: 0.25, abstained: false, matched_example_ids: ["reset-01"],
    created_at: "2026-12-01T10:01:00Z", matches_current_input: true, is_current_suggestion: true,
    ...overrides,
  };
}

function createQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false, gcTime: Number.POSITIVE_INFINITY },
      mutations: { retry: false },
    },
  });
}

function renderTickets(queryClient = createQueryClient()) {
  return {
    queryClient,
    ...render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={["/tickets"]}>
          <Routes><Route path="/tickets" element={<TicketsPage />} /></Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    ),
  };
}

function renderCreateForm(fields: DynamicField[] = [], queryClient = createQueryClient(), showDetail = false) {
  return {
    queryClient,
    ...render(
      <QueryClientProvider client={queryClient}>
        <StrictMode>
        <MemoryRouter initialEntries={["/tickets/new"]}>
          <Routes>
            <Route path="/tickets/new" element={<TicketCreateForm fields={fields} />} />
            <Route path="/tickets/:ticketId" element={showDetail ? <TicketDetailPage /> : <CreatedTicketRoute />} />
          </Routes>
        </MemoryRouter>
        </StrictMode>
      </QueryClientProvider>,
    ),
  };
}

function CreatedTicketRoute() {
  const { ticketId } = useParams();
  return <p>Created ticket route {ticketId}</p>;
}

function renderTicketDetail(
  ticketId: number,
  queryClient = createQueryClient(),
  ticket?: Ticket,
) {
  if (ticket) vi.mocked(getTicket).mockResolvedValue(ticket);
  return {
    queryClient,
    ...render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter
          initialEntries={[
            { pathname: `/tickets/${ticketId}`, state: ticket ? { ticket } : null },
          ]}
        >
          <Routes>
            <Route path="/tickets/:ticketId" element={<TicketDetailPage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    ),
  };
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(listTickets).mockResolvedValue(makeList([]));
  vi.mocked(getMLSolutionPrediction).mockResolvedValue(null);
  vi.mocked(predictMLSolution).mockImplementation(async (ticketId) => makeMLPrediction(ticketId));
  vi.mocked(getRAGContextPolicy).mockResolvedValue({ allowed_dynamic_field_names: ["service_region"] });
  vi.mocked(getRagHistory).mockResolvedValue({ latest_run: null, latest_draft_run: null, response: null });
  vi.mocked(getTicket).mockRejectedValue(new ApiError("Ticket not found", 404, null));
  vi.mocked(createTicket).mockImplementation(async (payload) => makeTicket(44, payload));
  vi.mocked(updateTicket).mockImplementation(async (ticketId, payload) =>
    makeTicket(ticketId, payload),
  );
  vi.mocked(deleteTicket).mockResolvedValue(undefined);
  vi.mocked(listDynamicFields).mockResolvedValue([]);
  vi.mocked(getTicketFieldValues).mockImplementation(async (ticketId) => makeFieldValues(ticketId));
  vi.mocked(updateTicketFieldValues).mockImplementation(async (ticketId, payload) =>
    makeFieldValues(ticketId, Object.entries(payload.custom_fields).map(([field_name, field_value]) => ({
      ...makeTicketFieldValue(typeof field_value === "string" ? field_value : ""),
      field_name,
      field_value: field_value ?? "",
    }))),
  );
});

afterEach(() => cleanup());

describe("ticket list", () => {
  it("keeps the complete long subject and row actions in a keyboard-accessible table region", async () => {
    const ticket = makeTicket(1, { subject: "LongSubject".repeat(25) });
    vi.mocked(listTickets).mockResolvedValue(makeList([ticket]));
    renderTickets();
    const region = await screen.findByRole("region", { name: "Ticket table" });
    expect(region).toHaveAttribute("tabindex", "0");
    expect(within(region).getByText(ticket.subject)).toBeInTheDocument();
    expect(within(region).getByRole("button", { name: `Delete ${ticket.ticket_number}` })).toBeEnabled();
  });
  it("loads real list data and paginates with skip/limit", async () => {
    const first = makeTicket(1);
    const secondPageTicket = makeTicket(21);
    vi.mocked(listTickets).mockImplementation(async (skip, limit) =>
      skip === 0
        ? makeList([first], 21, skip, limit)
        : makeList([secondPageTicket], 21, skip, limit),
    );
    const user = userEvent.setup();
    renderTickets();

    expect(await screen.findByText("TKT-000001")).toBeInTheDocument();
    expect(screen.getByText("21 total tickets")).toBeInTheDocument();
    expect(listTickets).toHaveBeenLastCalledWith(0, 20, expect.anything());

    await user.click(screen.getByRole("button", { name: "Next ticket page" }));

    expect(await screen.findByText("TKT-000021")).toBeInTheDocument();
    expect(listTickets).toHaveBeenLastCalledWith(20, 20, expect.anything());
  });

  it("submits search and filters to the backend and resets pagination", async () => {
    vi.mocked(listTickets).mockResolvedValue(makeList([], 0));
    const user = userEvent.setup();
    renderTickets();
    await screen.findByText("No tickets yet");
    await user.type(screen.getByLabelText("Search tickets"), "VPN");
    expect(listTickets).toHaveBeenCalledTimes(1);
    await user.click(screen.getByRole("button", { name: "Submit ticket search" }));
    await waitFor(() => expect(listTickets).toHaveBeenLastCalledWith(0, 20, expect.anything(), { search: "VPN" }));
    expect(await screen.findByText("No matching tickets")).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Filter ticket status"), "open");
    await user.selectOptions(screen.getByLabelText("Filter ticket priority"), "high");
    await user.selectOptions(screen.getByLabelText("Sort tickets"), "priority_high");
    await waitFor(() => expect(listTickets).toHaveBeenLastCalledWith(0, 20, expect.anything(), { search: "VPN", status: "open", priority: "high", sort: "priority_high" }));
  });

  it("supports page size 100 without exceeding the backend maximum", async () => {
    const user = userEvent.setup();
    renderTickets();

    await screen.findByText("No tickets yet");
    await user.selectOptions(screen.getByLabelText("Rows per page"), "100");

    await waitFor(() => expect(listTickets).toHaveBeenLastCalledWith(0, 100, expect.anything()));
  });

  it("shows an empty state and retries a failed request", async () => {
    vi.mocked(listTickets)
      .mockRejectedValueOnce(new Error("Ticket API unavailable"))
      .mockResolvedValueOnce(makeList([], 0));
    const user = userEvent.setup();
    renderTickets();

    expect(await screen.findByText("Ticket list unavailable")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("No tickets yet")).toBeInTheDocument();
    expect(listTickets).toHaveBeenCalledTimes(2);
  });

  it("confirms deletion before calling the API and refreshes the total", async () => {
    const ticket = makeTicket(4);
    vi.mocked(listTickets)
      .mockResolvedValueOnce(makeList([ticket], 1))
      .mockResolvedValue(makeList([], 0));
    const user = userEvent.setup();
    renderTickets();

    await screen.findByText(ticket.ticket_number);
    await user.click(screen.getByRole("button", { name: `Delete ${ticket.ticket_number}` }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText(/permanently deletes/)).toBeInTheDocument();
    expect(deleteTicket).not.toHaveBeenCalled();

    await user.click(within(dialog).getByRole("button", { name: "Delete ticket" }));

    expect(await screen.findByText("No tickets yet")).toBeInTheDocument();
    expect(deleteTicket).toHaveBeenCalledWith(ticket.id);
    expect(listTickets).toHaveBeenCalledTimes(2);
  });

  it("keeps the confirmation open and reports a delete error", async () => {
    const ticket = makeTicket(5);
    vi.mocked(listTickets).mockResolvedValue(makeList([ticket], 1));
    vi.mocked(deleteTicket).mockRejectedValueOnce(new Error("Delete failed"));
    const user = userEvent.setup();
    renderTickets();

    await screen.findByText(ticket.ticket_number);
    await user.click(screen.getByRole("button", { name: `Delete ${ticket.ticket_number}` }));
    const dialog = screen.getByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Delete ticket" }));

    expect(await within(dialog).findByText("Delete failed")).toBeInTheDocument();
    expect(screen.getByText(ticket.ticket_number)).toBeInTheDocument();
  });
});

describe("ticket creation", () => {
  async function fillRequiredFields(user: ReturnType<typeof userEvent.setup>) {
    await user.type(screen.getByLabelText(/Customer name/), "Jordan Example");
    await user.type(screen.getByLabelText(/Subject/), "Connection issue");
    await user.type(screen.getByLabelText(/Description/), "The client displays an error.");
    await user.selectOptions(screen.getByLabelText(/Category/), "technical_issue");
    await user.selectOptions(screen.getByLabelText(/Priority/), "high");
  }

  it("validates required fields before submitting", async () => {
    const user = userEvent.setup();
    renderCreateForm();

    await user.click(screen.getByRole("button", { name: "Create ticket" }));

    expect(await screen.findByText("Customer name is required.")).toBeInTheDocument();
    expect(createTicket).not.toHaveBeenCalled();
  });

  it("validates required dynamic fields before creating a ticket", async () => {
    const user = userEvent.setup();
    renderCreateForm([regionField]);
    await fillRequiredFields(user);
    await user.click(screen.getByRole("button", { name: "Create ticket" }));
    expect(await screen.findByText("A value is required.")).toBeInTheDocument();
    expect(createTicket).not.toHaveBeenCalled();
  });

  it("submits text, dropdown, number, date, and checkbox values with their real types", async () => {
    const definitions: DynamicField[] = [
      { ...regionField, id: 11, field_name: "issue_note", field_label: "Issue note", field_type: "text", options: null, required: true },
      regionField,
      { ...regionField, id: 12, field_name: "device_count", field_label: "Device count", field_type: "number", options: null, required: true },
      { ...regionField, id: 13, field_name: "incident_date", field_label: "Incident date", field_type: "date", options: null, required: true },
      { ...regionField, id: 14, field_name: "service_affected", field_label: "Service affected", field_type: "checkbox", options: null, required: true },
    ];
    const user = userEvent.setup();
    renderCreateForm(definitions);
    await fillRequiredFields(user);
    await user.type(screen.getByLabelText(/Issue note/), "Network interruption");
    await user.selectOptions(screen.getByLabelText(/Service region/), "south");
    await user.type(screen.getByLabelText(/Device count/), "3");
    await user.type(screen.getByLabelText(/Incident date/), "2026-12-01");
    await user.click(screen.getByLabelText(/Service affected/));
    await user.click(screen.getByRole("button", { name: "Create ticket" }));
    await waitFor(() => expect(createTicket).toHaveBeenCalledWith(expect.objectContaining({ custom_fields: { issue_note: "Network interruption", service_region: "south", device_count: 3, incident_date: "2026-12-01", service_affected: true } })));
  });

  it("submits dynamic fields, prevents duplicate submission, and navigates to the returned ticket", async () => {
    const ticket = makeTicket(44);
    let resolveCreate!: (result: Ticket) => void;
    const pendingCreate = new Promise<Ticket>((resolve) => { resolveCreate = resolve; });
    vi.mocked(createTicket).mockReturnValue(pendingCreate);
    const user = userEvent.setup();
    renderCreateForm([regionField]);

    await fillRequiredFields(user);
    await user.selectOptions(screen.getByLabelText(/Service region/), "north");
    const submit = screen.getByRole("button", { name: "Create ticket" });
    await user.click(submit);
    await waitFor(() => expect(submit).toBeDisabled());
    await user.click(submit);
    expect(createTicket).toHaveBeenCalledTimes(1);
    expect(predictMLSolution).not.toHaveBeenCalled();
    expect(createTicket).toHaveBeenCalledWith({
      customer_name: "Jordan Example",
      subject: "Connection issue",
      description: "The client displays an error.",
      category: "technical_issue",
      priority: "high",
      custom_fields: { service_region: "north" },
    });

    resolveCreate(ticket);
    expect(await screen.findByText("Created ticket route 44")).toBeInTheDocument();
    await waitFor(() => expect(predictMLSolution).toHaveBeenCalledExactlyOnceWith(44));
  });

  function savedTicketServer(ticket: Ticket) {
    let current = ticket;
    let prediction: MLSolutionPrediction | null = null;
    vi.mocked(createTicket).mockResolvedValue(ticket);
    vi.mocked(getTicket).mockImplementation(async () => current);
    vi.mocked(getMLSolutionPrediction).mockImplementation(async () => prediction);
    return (result: MLSolutionPrediction) => {
      prediction = result;
      if (!result.abstained) current = {
        ...current, predicted_solution: result.predicted_solution,
        updated_at: "2026-12-01T10:02:00Z", review_token: "b".repeat(64),
      };
      return result;
    };
  }

  it("automatically predicts after save and preserves returned provenance across navigation", async () => {
    const ticket = makeTicket(144);
    const prediction = makeMLPrediction(144, { model_version: "7", dataset_version: "synthetic-v7" });
    const save = savedTicketServer(ticket);
    vi.mocked(predictMLSolution).mockImplementation(async () => save(prediction));
    const queryClient = createQueryClient();
    const user = userEvent.setup();
    renderCreateForm([], queryClient, true);
    await fillRequiredFields(user);
    await user.click(screen.getByRole("button", { name: "Create ticket" }));
    expect(await screen.findByText("Prediction successful.")).toBeInTheDocument();
    const section = screen.getByRole("region", { name: "Local ML solution" });
    expect(await within(section).findByText(prediction.predicted_solution!)).toBeInTheDocument();
    expect(within(section).getByText(/local-tfidf v7.*tfidf_cosine.*synthetic-v7.*2026-12-01T10:01:00Z/)).toBeInTheDocument();
    await waitFor(() => expect(queryClient.getQueryData(ticketQueryKeys.solutionPrediction(144))).toEqual(prediction));
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(144))?.review_token).toBe("b".repeat(64));
    expect(createTicket).toHaveBeenCalledTimes(1);
    expect(predictMLSolution).toHaveBeenCalledExactlyOnceWith(144);
  });

  it.each([
    new ApiError("Local model unavailable", 503, null),
    new ApiError("Ticket changed during prediction", 409, null),
    new Error("Network request failed"),
  ])("keeps ticket creation successful on prediction failure %s and supports explicit manual retry", async (error) => {
    const ticket = makeTicket(145);
    const prediction = makeMLPrediction(145);
    const save = savedTicketServer(ticket);
    vi.mocked(predictMLSolution).mockRejectedValueOnce(error);
    const user = userEvent.setup();
    renderCreateForm([], createQueryClient(), true);
    await fillRequiredFields(user);
    await user.click(screen.getByRole("button", { name: "Create ticket" }));
    expect(await screen.findByText("Prediction failed. The ticket was created successfully.")).toBeInTheDocument();
    expect(screen.getByText(error.message)).toBeInTheDocument();
    expect(screen.getByText(ticket.ticket_number)).toBeInTheDocument();
    const retry = screen.getByRole("button", { name: "Predict ML solution" });
    await waitFor(() => expect(retry).toBeEnabled());
    vi.mocked(predictMLSolution).mockImplementation(async () => save(prediction));
    await user.click(retry);
    expect(await screen.findByText("Prediction successful.")).toBeInTheDocument();
    expect(createTicket).toHaveBeenCalledTimes(1);
    expect(predictMLSolution).toHaveBeenCalledTimes(2);
  });

  it("records automatic abstention without inventing a saved suggestion", async () => {
    const ticket = makeTicket(146);
    const prediction = makeMLPrediction(146, { abstained: true, predicted_solution: null, is_current_suggestion: false });
    const save = savedTicketServer(ticket);
    vi.mocked(predictMLSolution).mockImplementation(async () => save(prediction));
    const client = createQueryClient();
    const user = userEvent.setup();
    renderCreateForm([], client, true);
    await fillRequiredFields(user);
    await user.click(screen.getByRole("button", { name: "Create ticket" }));
    expect(await screen.findByText("Prediction abstained.")).toBeInTheDocument();
    expect(screen.getByText("Model abstained")).toBeInTheDocument();
    expect(screen.getByText("No saved suggestion")).toBeInTheDocument();
    expect(client.getQueryData<Ticket>(ticketQueryKeys.detail(146))?.predicted_solution).toBeNull();
    await waitFor(() => expect(client.getQueryData(ticketQueryKeys.solutionPrediction(146))).toEqual(prediction));
  });

  it("shows queued/running progress, blocks duplicate inference and preserves unsaved core edits", async () => {
    const ticket = makeTicket(147);
    const prediction = makeMLPrediction(147);
    const save = savedTicketServer(ticket);
    let releaseCancellation!: () => void;
    let finishPrediction!: (result: MLSolutionPrediction) => void;
    const client = createQueryClient();
    vi.spyOn(client, "cancelQueries").mockReturnValueOnce(new Promise<void>((resolve) => { releaseCancellation = resolve; }));
    vi.mocked(predictMLSolution).mockReturnValue(new Promise((resolve) => { finishPrediction = resolve; }));
    const user = userEvent.setup();
    renderCreateForm([], client, true);
    await fillRequiredFields(user);
    await user.click(screen.getByRole("button", { name: "Create ticket" }));
    expect(await screen.findByText("Prediction pending.")).toBeInTheDocument();
    expect(predictMLSolution).not.toHaveBeenCalled();
    releaseCancellation();
    expect(await screen.findByText("Prediction running.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Working…" })).toBeDisabled();
    startSolutionPrediction(client, ticket, "manual");
    const subject = screen.getByLabelText("Subject");
    await user.clear(subject);
    await user.type(subject, "Unsaved human changes");
    finishPrediction(save(prediction));
    await waitFor(() => expect(screen.getByRole("button", { name: "Predict ML solution" })).toBeEnabled());
    expect(subject).toHaveValue("Unsaved human changes");
    expect(predictMLSolution).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Prediction successful.")).toBeInTheDocument();
  });

  it("only reads persisted prediction after a fresh page mount, without recreating or predicting", async () => {
    const ticket = makeTicket(148);
    const prediction = makeMLPrediction(148);
    const save = savedTicketServer(ticket);
    vi.mocked(predictMLSolution).mockImplementation(async () => save(prediction));
    const user = userEvent.setup();
    const page = renderCreateForm([], createQueryClient(), true);
    await fillRequiredFields(user);
    await user.click(screen.getByRole("button", { name: "Create ticket" }));
    await screen.findByText("Prediction successful.");
    await waitFor(() => expect(page.queryClient.isMutating()).toBe(0));
    page.unmount();
    renderTicketDetail(148, createQueryClient());
    expect(await screen.findByText("Prediction successful (saved).")).toBeInTheDocument();
    expect(createTicket).toHaveBeenCalledTimes(1);
    expect(predictMLSolution).toHaveBeenCalledTimes(1);
  });

  it("offers a GET-only refresh when prediction was saved but refresh failed", async () => {
    const ticket = makeTicket(149);
    const prediction = makeMLPrediction(149);
    const save = savedTicketServer(ticket);
    let finishPrediction!: (result: MLSolutionPrediction) => void;
    vi.mocked(predictMLSolution).mockReturnValue(new Promise((resolve) => { finishPrediction = resolve; }));
    const client = createQueryClient();
    const user = userEvent.setup();
    renderCreateForm([], client, true);
    await fillRequiredFields(user);
    await user.click(screen.getByRole("button", { name: "Create ticket" }));
    await screen.findByText("Prediction running.");
    vi.mocked(getTicket).mockRejectedValue(new Error("Refresh unavailable"));
    finishPrediction(save(prediction));
    expect(await screen.findByText(/current ticket state is not confirmed: Refresh unavailable/)).toBeInTheDocument();
    const refresh = screen.getByRole("button", { name: "Refresh prediction state" });
    await waitFor(() => expect(refresh).toBeEnabled());
    vi.mocked(getTicket).mockResolvedValue({ ...ticket, predicted_solution: prediction.predicted_solution });
    await user.click(refresh);
    await waitFor(() => expect(screen.queryByRole("button", { name: "Refresh prediction state" })).not.toBeInTheDocument());
    expect(predictMLSolution).toHaveBeenCalledTimes(1);
    expect(createTicket).toHaveBeenCalledTimes(1);
  });

  it("does not start inference when ticket creation fails", async () => {
    vi.mocked(createTicket).mockRejectedValue(new ApiError("Creation failed", 503, null));
    const user = userEvent.setup();
    renderCreateForm();
    await fillRequiredFields(user);
    await user.click(screen.getByRole("button", { name: "Create ticket" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Create ticket" })).toBeEnabled());
    expect(createTicket).toHaveBeenCalledTimes(1);
    expect(predictMLSolution).not.toHaveBeenCalled();
  });

  it("does not overwrite a newer cached ticket with a delayed refresh response", async () => {
    const client = createQueryClient();
    const ticket = makeTicket(150);
    const newer = { ...ticket, subject: "Newer server state", review_token: "c".repeat(64) };
    client.setQueryData(ticketQueryKeys.detail(150), ticket);
    let finishRead!: (ticket: Ticket) => void;
    vi.mocked(getTicket).mockReturnValue(new Promise((resolve) => { finishRead = resolve; }));
    const refreshing = refreshSolutionPrediction(client, 150);
    await waitFor(() => expect(getTicket).toHaveBeenCalledWith(150));
    client.setQueryData(ticketQueryKeys.detail(150), newer);
    finishRead(ticket);
    await expect(refreshing).rejects.toThrow("The ticket changed while refreshing");
    expect(client.getQueryData(ticketQueryKeys.detail(150))).toEqual(newer);
  });
});

describe("ticket details and edits", () => {
  it("restores independent rule and ML sources and switches without predicting or approving again", async () => {
    const prediction = makeMLPrediction(171, { is_current_suggestion: false });
    const provenance: SolutionProvenance = {
      schema_version: 1,
      active: { source: "rule_based", rule_result_id: "rule-171" },
      last_rule_suggestion: {
        result_id: "rule-171", text: "Recorded rule text.", ruleset_id: "support-category-rules",
        ruleset_version: "1", input_hash: "c".repeat(64), category: "technical_issue",
        created_at: "2026-12-01T10:02:00Z",
      },
      generated_response: null, final_response: null,
    };
    const ticket = makeTicket(171, {
      predicted_solution: "Recorded rule text.", solution_provenance: provenance,
      last_ml_suggestion: prediction, active_ml_prediction: null,
      rule_suggestion_matches_current_input: true,
    });
    const updated = {
      ...ticket, predicted_solution: prediction.predicted_solution,
      active_ml_prediction: { ...prediction, is_current_suggestion: true },
      solution_provenance: { ...provenance, active: { source: "local_ml" as const, prediction_run_id: prediction.id } },
      review_token: "b".repeat(64), updated_at: "2026-12-01T10:03:00Z",
    };
    vi.mocked(getMLSolutionPrediction).mockResolvedValue(prediction);
    vi.mocked(selectTicketSuggestion).mockResolvedValue(updated);
    const user = userEvent.setup();
    const queryClient = createQueryClient();
    renderTicketDetail(171, queryClient, ticket);
    const region = await screen.findByRole("region", { name: "Suggestion provenance" });
    expect(within(region).getByText("Active suggestion source: Rule-based result rule-171")).toBeInTheDocument();
    expect(within(region).getByText(prediction.predicted_solution!)).toBeInTheDocument();
    expect(within(region).getByText("Recorded rule text.")).toBeInTheDocument();
    expect(within(region).getByRole("button", { name: "Use saved rule suggestion" })).toBeDisabled();
    await user.click(within(region).getByRole("button", { name: "Use saved ML suggestion" }));
    await waitFor(() => expect(queryClient.getQueryData(ticketQueryKeys.detail(171))).toEqual(updated));
    expect(selectTicketSuggestion).toHaveBeenCalledExactlyOnceWith(171, {
      suggestion: { source: "local_ml", prediction_run_id: prediction.id },
      expected_review_token: ticket.review_token,
    });
    expect(within(region).getByText("Active suggestion source: Local ML prediction #1")).toBeInTheDocument();
    expect(predictMLSolution).not.toHaveBeenCalled();
    expect(submitFinalResponse).not.toHaveBeenCalled();
    expect(within(region).getByText("Recorded rule text.")).toBeInTheDocument();
  });

  it("keeps an active accepted ML result separate from the latest abstained attempt", async () => {
    const active = makeMLPrediction(172);
    const finalUse = {
      suggestion: { source: "rule_based" as const, rule_result_id: "previous-rule" },
      suggestion_text: "Earlier rule", rule_suggestion: null,
      response_sha256: "d".repeat(64), recorded_at: "2026-12-01T10:01:00Z",
      relationship: "active_at_approval" as const,
    };
    vi.mocked(getMLSolutionPrediction).mockResolvedValue({
      ...active, id: 3, abstained: true, predicted_solution: null, is_current_suggestion: false,
    });
    renderTicketDetail(172, createQueryClient(), makeTicket(172, {
      predicted_solution: active.predicted_solution, active_ml_prediction: active,
      last_ml_suggestion: { ...active, id: 2, model_version: "2", predicted_solution: "Newer retained ML text.", is_current_suggestion: false },
      solution_provenance: {
        schema_version: 1, active: { source: "local_ml", prediction_run_id: active.id },
        last_rule_suggestion: null, generated_response: null, final_response: finalUse,
      },
    }));
    expect(await screen.findByText("Model abstained")).toBeInTheDocument();
    const region = screen.getByRole("region", { name: "Suggestion provenance" });
    expect(within(region).getByText(active.predicted_solution!)).toBeInTheDocument();
    expect(within(region).getByText("Active historical ML suggestion")).toBeInTheDocument();
    expect(within(region).getByText("Newer retained ML text.")).toBeInTheDocument();
    expect(within(region).getByText(/Active suggestion at approval: Rule-based result previous-rule/)).toBeInTheDocument();
    expect(screen.getByText(/current saved suggestion is the local ML prediction/)).toBeInTheDocument();
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("refreshes a rejected source switch and preserves the human editor", async () => {
    const prediction = makeMLPrediction(173, { is_current_suggestion: false });
    const ticket = makeTicket(173, { last_ml_suggestion: prediction });
    vi.mocked(selectTicketSuggestion).mockRejectedValue(new ApiError("Ticket changed since it was displayed", 409, null));
    const user = userEvent.setup();
    renderTicketDetail(173, createQueryClient(), ticket);
    await user.type(await screen.findByLabelText("Human-edited final response"), "Unsubmitted human text");
    const latest = { ...ticket, subject: "Updated elsewhere", review_token: "c".repeat(64) };
    vi.mocked(getTicket).mockResolvedValue(latest);
    await user.click(screen.getByRole("button", { name: "Use saved ML suggestion" }));
    await waitFor(() => expect(screen.getAllByRole("alert").some((node) => node.textContent?.includes("Ticket changed"))).toBe(true));
    await waitFor(() => expect(screen.getByLabelText("Subject")).toHaveValue("Updated elsewhere"));
    expect(screen.getByLabelText("Human-edited final response")).toHaveValue("Unsubmitted human text");
    expect(selectTicketSuggestion).toHaveBeenCalledTimes(1);
    expect(predictMLSolution).not.toHaveBeenCalled();
  });

  it("does not invent legacy provenance or enable selecting a stale ML result", async () => {
    renderTicketDetail(174, createQueryClient(), makeTicket(174, {
      predicted_solution: "Legacy text", solution_provenance: null,
      last_ml_suggestion: makeMLPrediction(174, { matches_current_input: false, is_current_suggestion: false }),
    }));
    const region = await screen.findByRole("region", { name: "Suggestion provenance" });
    expect(within(region).getByText("Active suggestion source: Unknown (legacy or unrecorded)")).toBeInTheDocument();
    expect(within(region).getByRole("button", { name: "Use saved ML suggestion" })).toBeDisabled();
    expect(predictMLSolution).not.toHaveBeenCalled();
    expect(selectTicketSuggestion).not.toHaveBeenCalled();
  });

  it("does not revive an older rule suggestion when an accepted ML result later becomes stale", async () => {
    const ticket = makeTicket(162);
    const prediction = makeMLPrediction(162);
    const mlTicket = { ...ticket, predicted_solution: prediction.predicted_solution };
    vi.mocked(generateTicketSolution).mockImplementation(async () => {
      vi.mocked(getTicket).mockResolvedValue({ ...ticket, predicted_solution: "Earlier rule suggestion" });
      return { predicted_solution: "Earlier rule suggestion" };
    });
    vi.mocked(predictMLSolution).mockImplementation(async () => {
      vi.mocked(getTicket).mockResolvedValue(mlTicket);
      vi.mocked(getMLSolutionPrediction).mockResolvedValue(prediction);
      return prediction;
    });
    vi.mocked(updateTicket).mockImplementation(async (_id, patch) => {
      const updated = { ...mlTicket, ...patch };
      vi.mocked(getTicket).mockResolvedValue(updated);
      vi.mocked(getMLSolutionPrediction).mockResolvedValue({
        ...prediction, matches_current_input: false, is_current_suggestion: false,
      });
      return updated;
    });
    const user = userEvent.setup();
    renderTicketDetail(162, createQueryClient(), ticket);
    await user.click(await screen.findByRole("button", { name: "Suggest solution" }));
    await screen.findByRole("region", { name: "Rule-based suggested solution" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Predict ML solution" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Predict ML solution" }));
    await screen.findByText("Prediction successful.");
    await waitFor(() => expect(screen.getByRole("button", { name: "Predict ML solution" })).toBeEnabled());
    await user.clear(screen.getByLabelText("Subject"));
    await user.type(screen.getByLabelText("Subject"), "A different issue");
    await user.click(screen.getByRole("button", { name: "Save ticket changes" }));
    await screen.findByText("This earlier prediction no longer matches the current ticket or saved suggestion.");
    expect(within(screen.getByRole("region", { name: "Saved suggestion" })).getByText(prediction.predicted_solution!)).toBeInTheDocument();
    expect(screen.queryByText("Earlier rule suggestion")).not.toBeInTheDocument();
  });

  it("runs local ML explicitly and displays its provenance without labeling it as a rule", async () => {
    const ticket = makeTicket(61);
    const prediction = makeMLPrediction(61);
    vi.mocked(predictMLSolution).mockImplementation(async () => {
      vi.mocked(getMLSolutionPrediction).mockResolvedValue(prediction);
      vi.mocked(getTicket).mockResolvedValue({ ...ticket, predicted_solution: prediction.predicted_solution });
      return prediction;
    });
    const user = userEvent.setup();
    const queryClient = createQueryClient();
    renderTicketDetail(61, queryClient, ticket);
    expect(predictMLSolution).not.toHaveBeenCalled();
    await user.click(await screen.findByRole("button", { name: "Predict ML solution" }));
    const section = screen.getByRole("region", { name: "Local ML solution" });
    expect(await within(section).findByText(prediction.predicted_solution!)).toBeInTheDocument();
    expect(within(section).getByText(/similarity 0.720/)).toBeInTheDocument();
    expect(screen.getByText(/current saved suggestion is the local ML prediction/)).toBeInTheDocument();
    expect(screen.queryByText("Rule-based suggested solution")).not.toBeInTheDocument();
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(61))?.predicted_solution).toBe(prediction.predicted_solution);
  });

  it("reports ML abstention without replacing a saved suggestion", async () => {
    const ticket = makeTicket(62, { predicted_solution: "Existing suggestion." });
    const prediction = makeMLPrediction(62, { predicted_solution: null, abstained: true, is_current_suggestion: false, similarity: 0.1, matched_example_ids: [] });
    vi.mocked(predictMLSolution).mockResolvedValue(prediction);
    const user = userEvent.setup();
    const queryClient = createQueryClient();
    queryClient.setQueryData(ticketQueryKeys.detail(62), ticket);
    renderTicketDetail(62, queryClient, ticket);
    await user.click(await screen.findByRole("button", { name: "Predict ML solution" }));
    expect(await screen.findByText("Model abstained")).toBeInTheDocument();
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(62))?.predicted_solution).toBe("Existing suggestion.");
  });

  it("shows local model failures without inventing a prediction", async () => {
    vi.mocked(predictMLSolution).mockRejectedValueOnce(new Error("Local solution model is unavailable."));
    const user = userEvent.setup();
    renderTicketDetail(63, createQueryClient(), makeTicket(63));
    await user.click(await screen.findByRole("button", { name: "Predict ML solution" }));
    expect(await screen.findByText("Local solution model is unavailable.")).toBeInTheDocument();
    expect(screen.getByText("No ML prediction")).toBeInTheDocument();
  });

  it("shows a not-found state for a missing ticket", async () => {
    renderTicketDetail(77);

    expect(await screen.findByRole("heading", { name: "Ticket not found" })).toBeInTheDocument();
    expect(getTicket).toHaveBeenCalledWith(77, expect.any(AbortSignal));
  });

  it("loads a direct ticket URL without navigation state", async () => {
    const ticket = makeTicket(78);
    vi.mocked(getTicket).mockResolvedValue(ticket);
    renderTicketDetail(78);
    expect(await screen.findByText(ticket.ticket_number)).toBeInTheDocument();
    expect(getTicket).toHaveBeenCalledWith(78, expect.any(AbortSignal));
  });

  it("loads the AI workspace directly with the existing review controls", async () => {
    const ticket = makeTicket(80);
    vi.mocked(getTicket).mockResolvedValue(ticket);
    render(<QueryClientProvider client={createQueryClient()}><MemoryRouter initialEntries={["/tickets/80/ai"]}><Routes><Route path="/tickets/:ticketId/ai" element={<AIResponsePage />} /></Routes></MemoryRouter></QueryClientProvider>);
    expect(await screen.findByText(ticket.ticket_number)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Predict ML solution" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Review final response" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Ticket details" })).toBeInTheDocument();
  });

  it("retries a failed ticket detail request", async () => {
    vi.mocked(getTicket).mockRejectedValueOnce(new Error("Offline")).mockResolvedValueOnce(makeTicket(79));
    const user = userEvent.setup();
    renderTicketDetail(79);
    expect(await screen.findByRole("heading", { name: "Ticket details unavailable" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("TKT-000079")).toBeInTheDocument();
  });

  it("patches changed core fields and updates/invalidate ticket caches", async () => {
    const ticket = makeTicket(12);
    const queryClient = createQueryClient();
    const listKey = ticketQueryKeys.list(0, 20);
    queryClient.setQueryData(listKey, makeList([ticket], 1));
    vi.mocked(updateTicket).mockResolvedValue(makeTicket(12, { subject: "Updated subject" }));
    const user = userEvent.setup();
    renderTicketDetail(12, queryClient, ticket);

    const subject = await screen.findByLabelText("Subject");
    await user.clear(subject);
    await user.type(subject, "Updated subject");
    await user.click(screen.getByRole("button", { name: "Save ticket changes" }));

    await waitFor(() => expect(updateTicket).toHaveBeenCalledWith(12, { subject: "Updated subject" }));
    await waitFor(() => {
      expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(12))?.subject).toBe("Updated subject");
    });
    expect(queryClient.getQueryData<TicketListResponse>(listKey)?.tickets[0]?.subject).toBe("Updated subject");
    expect(queryClient.getQueryState(listKey)?.isInvalidated).toBe(true);
  });

  it("patches only the changed dynamic field value", async () => {
    const ticket = makeTicket(15);
    vi.mocked(listDynamicFields).mockResolvedValue([regionField]);
    vi.mocked(getTicketFieldValues).mockResolvedValue(
      makeFieldValues(15, [makeTicketFieldValue("north")]),
    );
    vi.mocked(updateTicketFieldValues).mockResolvedValue(
      makeFieldValues(15, [makeTicketFieldValue("south")]),
    );
    const queryClient = createQueryClient();
    const user = userEvent.setup();
    renderTicketDetail(15, queryClient, ticket);

    const region = await screen.findByRole("combobox", { name: /Service region/ });
    await user.selectOptions(region, "south");
    await user.click(screen.getByRole("button", { name: "Save additional fields" }));

    await waitFor(() => {
      expect(updateTicketFieldValues).toHaveBeenCalledWith(15, {
        custom_fields: { service_region: "south" },
      });
    });
    expect(queryClient.getQueryData<TicketFieldValuesRead>(ticketQueryKeys.fieldValues(15))?.custom_fields[0]?.field_value).toBe("south");
  });

  it("renders real context from navigation state and shows AI sections without invoking actions", async () => {
    const ticket = makeTicket(18, {
      predicted_solution: "Collect the exact error text for support review.",
      generated_response: "Hello. A support specialist will review this issue.",
    });
    renderTicketDetail(18, createQueryClient(), ticket);

    expect(await screen.findByText(ticket.ticket_number)).toBeInTheDocument();
    expect(screen.getAllByText(ticket.customer_name).length).toBeGreaterThan(0);
    expect(screen.getByText(ticket.description)).toBeInTheDocument();
    expect(screen.getByText("Created")).toBeInTheDocument();
    expect(screen.getByText("Classification")).toBeInTheDocument();
    expect(screen.getByText("Priority prediction")).toBeInTheDocument();
    expect(screen.getByText("Saved suggestion")).toBeInTheDocument();
    expect(screen.getByText("AI-generated response")).toBeInTheDocument();
    expect(screen.getByText(ticket.predicted_solution!)).toBeInTheDocument();
    expect(screen.getByText(ticket.generated_response!)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Review final response" })).toBeInTheDocument();
    expect(screen.getByLabelText("Human-edited final response")).toBeEnabled();
    expect(classifyTicket).not.toHaveBeenCalled();
    expect(predictTicketPriority).not.toHaveBeenCalled();
    expect(generateTicketSolution).not.toHaveBeenCalled();
    expect(generateTicketResponseDraft).not.toHaveBeenCalled();
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("refreshes a ticket from the backend when list data is cached", async () => {
    const ticket = makeTicket(19);
    const queryClient = createQueryClient();
    queryClient.setQueryData(ticketQueryKeys.list(0, 20), makeList([ticket], 1));
    vi.mocked(getTicket).mockResolvedValue(ticket);

    renderTicketDetail(19, queryClient);

    expect(await screen.findByText(ticket.ticket_number)).toBeInTheDocument();
    expect(getTicket).toHaveBeenCalledWith(19, expect.any(AbortSignal));
    expect(listTickets).not.toHaveBeenCalled();
  });

  it("displays returned custom-field values in the workspace", async () => {
    const ticket = makeTicket(20);
    vi.mocked(listDynamicFields).mockResolvedValue([regionField]);
    vi.mocked(getTicketFieldValues).mockResolvedValue(
      makeFieldValues(20, [makeTicketFieldValue("south")]),
    );

    renderTicketDetail(20, createQueryClient(), ticket);

    const region = await screen.findByRole("combobox", { name: /Service region/ });
    expect(region).toHaveValue("south");
    expect(screen.getByText("Only changed values are sent to the ticket fields endpoint.")).toBeInTheDocument();
  });

  it("keeps returned values for inactive definitions visible as read-only history", async () => {
    const ticket = makeTicket(21);
    vi.mocked(listDynamicFields).mockResolvedValue([]);
    vi.mocked(getTicketFieldValues).mockResolvedValue(
      makeFieldValues(21, [makeTicketFieldValue("historical value")]),
    );

    renderTicketDetail(21, createQueryClient(), ticket);

    expect(await screen.findByText("Saved values for inactive fields")).toBeInTheDocument();
    expect(screen.getByText("historical value")).toBeInTheDocument();
  });

  it("classifies only after click and synchronizes the returned category and confidence", async () => {
    const ticket = makeTicket(31, {
      status: "in_progress",
      final_response: "Previously approved text.",
    });
    const queryClient = createQueryClient();
    const listKey = ticketQueryKeys.list(0, 20);
    queryClient.setQueryData(listKey, makeList([ticket], 1));
    vi.mocked(classifyTicket).mockImplementation(async () => {
      vi.mocked(getTicket).mockResolvedValue({ ...ticket, category: "billing" });
      return { predicted_category: "billing", confidence_score: 0.84 };
    });
    const user = userEvent.setup();
    renderTicketDetail(31, queryClient, ticket);

    expect(classifyTicket).not.toHaveBeenCalled();
    await user.click(await screen.findByRole("button", { name: "Classify ticket" }));

    expect(await screen.findByText("84% rule strength (not a probability)")).toBeInTheDocument();
    expect((await screen.findAllByText("billing", { exact: true })).length).toBeGreaterThan(0);
    expect(classifyTicket).toHaveBeenCalledWith(31);
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(31))?.category).toBe("billing");
    const cachedListTicket = queryClient.getQueryData<TicketListResponse>(listKey)?.tickets[0];
    expect(cachedListTicket?.category).toBe("billing");
    expect(cachedListTicket?.status).toBe("in_progress");
    expect(cachedListTicket?.final_response).toBe("Previously approved text.");
    expect(queryClient.getQueryState(listKey)?.isInvalidated).toBe(true);
  });

  it("shows a classification error without changing the selected ticket", async () => {
    const ticket = makeTicket(32, { final_response: "Approved response." });
    const queryClient = createQueryClient();
    queryClient.setQueryData(ticketQueryKeys.detail(32), ticket);
    vi.mocked(classifyTicket).mockRejectedValueOnce(new Error("Classification unavailable"));
    const user = userEvent.setup();
    renderTicketDetail(32, queryClient, ticket);

    await user.click(await screen.findByRole("button", { name: "Classify ticket" }));

    expect(await screen.findByText("Classification unavailable")).toBeInTheDocument();
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(32))).toEqual(ticket);
  });

  it("updates priority and displays only the confidence returned by the API", async () => {
    const ticket = makeTicket(33, { status: "closed", final_response: "Closed response." });
    const queryClient = createQueryClient();
    const listKey = ticketQueryKeys.list(0, 20);
    queryClient.setQueryData(listKey, makeList([ticket], 1));
    vi.mocked(predictTicketPriority).mockImplementation(async () => {
      vi.mocked(getTicket).mockResolvedValue({ ...ticket, priority: "critical" });
      return { predicted_priority: "critical", confidence_score: 0.91 };
    });
    const user = userEvent.setup();
    renderTicketDetail(33, queryClient, ticket);

    await user.click(await screen.findByRole("button", { name: "Predict priority" }));

    expect(await screen.findByText("91% rule strength (not a probability)")).toBeInTheDocument();
    expect((await screen.findAllByText("critical", { exact: true })).length).toBeGreaterThan(0);
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(33))?.priority).toBe("critical");
    const cached = queryClient.getQueryData<TicketListResponse>(listKey)?.tickets[0];
    expect(cached?.priority).toBe("critical");
    expect(cached?.status).toBe("closed");
    expect(cached?.final_response).toBe("Closed response.");
    expect(queryClient.getQueryState(listKey)?.isInvalidated).toBe(true);
  });

  it("shows a priority prediction failure without changing the selected ticket", async () => {
    const ticket = makeTicket(34);
    const queryClient = createQueryClient();
    queryClient.setQueryData(ticketQueryKeys.detail(34), ticket);
    vi.mocked(predictTicketPriority).mockRejectedValueOnce(new Error("Priority service unavailable"));
    const user = userEvent.setup();
    renderTicketDetail(34, queryClient, ticket);

    await user.click(await screen.findByRole("button", { name: "Predict priority" }));

    expect(await screen.findByText("Priority service unavailable")).toBeInTheDocument();
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(34))).toEqual(ticket);
  });

  it("saves the suggested solution and refreshes the server-recalculated category", async () => {
    const ticket = makeTicket(35, {
      status: "in_progress",
      final_response: "Human-approved response.",
      predicted_solution: null,
    });
    const queryClient = createQueryClient();
    const listKey = ticketQueryKeys.list(0, 20);
    queryClient.setQueryData(listKey, makeList([ticket], 1));
    vi.mocked(generateTicketSolution).mockImplementation(async () => {
      vi.mocked(getTicket).mockResolvedValue({ ...ticket, category: "general_inquiry", predicted_solution: "Record the exact error text for support review." });
      return { predicted_solution: "Record the exact error text for support review." };
    });
    const user = userEvent.setup();
    renderTicketDetail(35, queryClient, ticket);

    await user.click(await screen.findByRole("button", { name: "Suggest solution" }));

    expect(await screen.findByText("Record the exact error text for support review.")).toBeInTheDocument();
    expect(screen.getByText(/backend also recalculates category/)).toBeInTheDocument();
    const cached = queryClient.getQueryData<TicketListResponse>(listKey)?.tickets[0];
    expect(cached?.predicted_solution).toBe("Record the exact error text for support review.");
    expect(cached?.category).toBe("general_inquiry");
    expect(cached?.status).toBe("in_progress");
    expect(cached?.final_response).toBe("Human-approved response.");
    expect(queryClient.getQueryState(listKey)?.isInvalidated).toBe(true);
  });

  it("shows a solution failure without changing the selected ticket", async () => {
    const ticket = makeTicket(36);
    const queryClient = createQueryClient();
    queryClient.setQueryData(ticketQueryKeys.detail(36), ticket);
    vi.mocked(generateTicketSolution).mockRejectedValueOnce(new Error("Suggestion unavailable"));
    const user = userEvent.setup();
    renderTicketDetail(36, queryClient, ticket);

    await user.click(await screen.findByRole("button", { name: "Suggest solution" }));

    expect(await screen.findByText("Suggestion unavailable")).toBeInTheDocument();
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(36))).toEqual(ticket);
  });

  it("prevents conflicting AI mutations from running concurrently", async () => {
    const ticket = makeTicket(37);
    let resolveClassification!: (result: { predicted_category: "billing"; confidence_score: number }) => void;
    vi.mocked(classifyTicket).mockReturnValueOnce(new Promise((resolve) => {
      resolveClassification = resolve;
    }));
    const user = userEvent.setup();
    renderTicketDetail(37, createQueryClient(), ticket);

    await user.click(await screen.findByRole("button", { name: "Classify ticket" }));
    const predictButton = screen.getByRole("button", { name: "Predict priority" });
    const solutionButton = screen.getByRole("button", { name: "Suggest solution" });
    await waitFor(() => {
      expect(predictButton).toBeDisabled();
      expect(solutionButton).toBeDisabled();
    });
    expect(predictTicketPriority).not.toHaveBeenCalled();
    expect(generateTicketSolution).not.toHaveBeenCalled();

    resolveClassification({ predicted_category: "billing", confidence_score: 0.8 });
    expect(await screen.findByText("80% rule strength (not a probability)")).toBeInTheDocument();
  });

  it("labels the isolated demo and saved model without automatically generating or approving", async () => {
      const mode = {
        mode: "synthetic_demo" as const, profile: "synthetic-ten-v1",
        ollama_model: "llama3.2:3b", corpus_sha256: "a".repeat(64),
        notice: "Synthetic demonstration only. Human review required.",
      };
      vi.mocked(getRAGContextPolicy).mockResolvedValue({
        allowed_dynamic_field_names: [], execution_mode: mode,
      });
      const response = makeRagResponse(79, {
        execution_mode: mode, generation_called: true, citation_validation_status: "validated",
      });
      vi.mocked(getRagHistory).mockResolvedValue({
        latest_run: { ...response.rag_run, error_code: null },
        latest_draft_run: { ...response.rag_run, error_code: null }, response,
      });
      renderTicketDetail(79, createQueryClient(), makeTicket(79));
      expect(await screen.findByText("Demo mode enabled: synthetic-ten-v1")).toBeInTheDocument();
      expect(await screen.findByText("Saved run mode: Synthetic demonstration (synthetic-ten-v1)")).toBeInTheDocument();
      expect(screen.getByText("Active local LLM: llama3.2:3b")).toBeInTheDocument();
      expect(screen.getByText("Generation: Local Ollama invoked")).toBeInTheDocument();
      expect(screen.getByText(/Citation validation: Passed structural validation/)).toBeInTheDocument();
      expect(generateRagResponse).not.toHaveBeenCalled();
      expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("separates partial review text from the untouched model draft and requires human review", async () => {
    const original = "Use the official password recovery option.";
    const response = makeRagResponse(81, {
      generated_response: `${original}\nUnsupported refund date request: I cannot confirm it from available knowledge.`,
      original_generated_response: original,
      coverage_assessment_called: true,
      request_coverage: [
        { request_id: "R1", request_text: "How do I reset my password?", status: "supported", source_references: ["S1"] },
        { request_id: "R2", request_text: "Confirm my refund date.", status: "unsupported", source_references: [] },
      ],
      component_drafts: [{ request_id: "R1", generated_response: original, source_references: ["S1"] }],
    });
    vi.mocked(getRagHistory).mockResolvedValue({
      latest_run: { ...response.rag_run, error_code: null },
      latest_draft_run: { ...response.rag_run, error_code: null }, response,
    });
    renderTicketDetail(81, createQueryClient(), makeTicket(81));
    expect(await screen.findByText("Partial or unsupported response - human investigation required")).toBeInTheDocument();
    expect(screen.getByText(/Unsupported - cannot confirm from available knowledge/)).toBeInTheDocument();
    const user = userEvent.setup();
    await user.click(screen.getByText("Original model draft - preserved separately"));
    expect(screen.getByRole("textbox", { name: "Original model-generated draft" })).toHaveValue(original);
    expect(screen.getByRole("textbox", { name: "AI-generated response draft" })).toHaveValue(response.generated_response);
    expect(submitFinalResponse).not.toHaveBeenCalled();
    expect(generateRagResponse).not.toHaveBeenCalled();
  });

  it("shows a standard backend as demo disabled", async () => {
    vi.mocked(getRAGContextPolicy).mockResolvedValue({
      allowed_dynamic_field_names: [],
      execution_mode: { mode: "standard", profile: null, ollama_model: "llama3.2:3b", corpus_sha256: null, notice: null },
    });
    renderTicketDetail(80, createQueryClient(), makeTicket(80));
    expect(await screen.findByText("Demo mode disabled - standard evidence policy")).toBeInTheDocument();
    expect(generateRagResponse).not.toHaveBeenCalled();
  });

  it("generates only after explicit click and renders returned assessments, sources, and the draft", async () => {
    const ticket = makeTicket(38, {
      status: "in_progress",
      final_response: "Existing human-approved response.",
      generated_response: "Older saved draft.",
    });
    const queryClient = createQueryClient();
    const listKey = ticketQueryKeys.list(0, 20);
    queryClient.setQueryData(listKey, makeList([ticket], 1));
    const ragResponse = makeRagResponse(38);
    vi.mocked(listDynamicFields).mockResolvedValue([regionField]);
    vi.mocked(generateRagResponse).mockImplementation(async () => {
      vi.mocked(getTicket).mockResolvedValue({ ...ticket, generated_response: ragResponse.generated_response });
      return ragResponse;
    });
    const user = userEvent.setup();
    renderTicketDetail(38, queryClient, ticket);

    expect(generateRagResponse).not.toHaveBeenCalled();
    const region = await screen.findByRole("checkbox", { name: /Service region/ });
    expect(region).not.toBeChecked();
    await user.click(region);
    await user.click(screen.getByRole("button", { name: "Generate grounded AI response" }));

    expect(await screen.findByRole("textbox", { name: "AI-generated response draft" })).toHaveValue(
      ragResponse.generated_response,
    );
    expect(generateRagResponse).toHaveBeenCalledWith(38, {
      approved_dynamic_field_names: ["service_region"],
    });
    expect(screen.getByText("Evidence available for review")).toBeInTheDocument();
    expect(screen.getAllByText("S1", { exact: true }).length).toBeGreaterThan(0);
    expect(screen.getByText("support-guide.md")).toBeInTheDocument();
    expect(screen.getByText("Page 3 · Chunk 2 · Rank 1 · Similarity score 0.734")).toBeInTheDocument();
    expect(screen.getByText("other-guide.txt")).toBeInTheDocument();
    expect(screen.getByText("Not included in prompt")).toBeInTheDocument();
    const includedSource = screen.getByText("support-guide.md").closest("li");
    expect(includedSource).not.toBeNull();
    await user.click(within(includedSource as HTMLElement).getByRole("button", { name: "Show source details" }));
    expect(within(includedSource as HTMLElement).getByText("Cited as S1")).toBeInTheDocument();
    expect(screen.queryByText("chunk_id")).not.toBeInTheDocument();

    await waitFor(() => {
      expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(38))?.generated_response).toBe(
        ragResponse.generated_response,
      );
    });
    const cached = queryClient.getQueryData<TicketListResponse>(listKey)?.tickets[0];
    expect(cached?.final_response).toBe("Existing human-approved response.");
    expect(cached?.status).toBe("in_progress");
    expect(queryClient.getQueryState(listKey)?.isInvalidated).toBe(true);
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it.each([
    {
      name: "insufficient evidence",
      assessment: "Insufficient evidence",
      response: makeRagResponse(39, {
        rag_run: {
          ...makeRagResponse(39).rag_run,
          retrieval_sufficient: false,
          human_investigation_recommended: true,
          status: "insufficient_evidence",
        },
        retrieval_assessment: "insufficient_evidence",
        evidence_assessment: "insufficient_evidence",
        source_references: [],
        source_attributions: [],
        generated_response: "We need more information before recommending a next step.",
      }),
    },
    {
      name: "unassessed retrieval",
      assessment: "Unassessed",
      response: makeRagResponse(39, {
        rag_run: {
          ...makeRagResponse(39).rag_run,
          retrieval_sufficient: false,
          human_investigation_recommended: true,
          status: "insufficient_evidence",
        },
        retrieval_assessment: "results_available",
        evidence_assessment: "unassessed",
        source_references: [],
        source_attributions: [],
        generated_response: "Please share the exact error message.",
      }),
    },
    {
      name: "partial evidence",
      assessment: "Partial evidence",
      response: makeRagResponse(39, {
        rag_run: {
          ...makeRagResponse(39).rag_run,
          retrieval_sufficient: false,
          human_investigation_recommended: true,
          status: "insufficient_evidence",
        },
        retrieval_assessment: "partial",
        evidence_assessment: "partial_evidence",
        source_references: [],
        source_attributions: [],
        generated_response: "A support specialist should investigate further.",
      }),
    },
  ])("preserves $name and human-review state", async ({ response, assessment }) => {
    vi.mocked(generateRagResponse).mockResolvedValue(response);
    const user = userEvent.setup();
    renderTicketDetail(39, createQueryClient(), makeTicket(39));

    await user.click(await screen.findByRole("button", { name: "Generate grounded AI response" }));

    expect((await screen.findAllByText(assessment)).length).toBeGreaterThan(0);
    expect(screen.getByText("Human investigation recommended")).toBeInTheDocument();
    expect(screen.getByText("Retrieval not marked sufficient")).toBeInTheDocument();
    expect(response.source_references).toEqual([]);
  });

  it("provides a safe retry after an API failure", async () => {
    const response = makeRagResponse(40);
    vi.mocked(generateRagResponse)
      .mockRejectedValueOnce(new Error("Could not connect to the support backend. Check the connection and retry."))
      .mockResolvedValueOnce(response);
    const user = userEvent.setup();
    renderTicketDetail(40, createQueryClient(), makeTicket(40));

    await user.click(await screen.findByRole("button", { name: "Generate grounded AI response" }));
    expect(await screen.findByText("Response generation failed")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByRole("textbox", { name: "AI-generated response draft" })).toHaveValue(
      response.generated_response,
    );
    expect(generateRagResponse).toHaveBeenCalledTimes(2);
  });

  it("prevents duplicate generation and blocks other AI mutations while generating", async () => {
    let resolveGeneration!: (response: TicketRAGGenerationResponse) => void;
    vi.mocked(generateRagResponse).mockReturnValueOnce(new Promise((resolve) => {
      resolveGeneration = resolve;
    }));
    const user = userEvent.setup();
    renderTicketDetail(41, createQueryClient(), makeTicket(41));

    const generateButton = await screen.findByRole("button", { name: "Generate grounded AI response" });
    await user.click(generateButton);
    await waitFor(() => expect(generateButton).toBeDisabled());
    expect(screen.getByRole("button", { name: "Classify ticket" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Predict priority" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Suggest solution" })).toBeDisabled();
    await user.click(generateButton);
    expect(generateRagResponse).toHaveBeenCalledTimes(1);

    resolveGeneration(makeRagResponse(41));
    expect(await screen.findByRole("textbox", { name: "AI-generated response draft" })).toHaveValue(
      makeRagResponse(41).generated_response,
    );
  });

  it("defaults approved fields to none and excludes inactive and sensitive definitions", async () => {
    const sensitiveField: DynamicField = {
      ...regionField,
      id: 9,
      field_name: "account_password",
      field_label: "Account password",
    };
    const inactiveField: DynamicField = {
      ...regionField,
      id: 10,
      field_name: "legacy_note",
      field_label: "Legacy note",
      is_active: false,
    };
    vi.mocked(listDynamicFields).mockResolvedValue([regionField, sensitiveField, inactiveField]);
    vi.mocked(generateRagResponse).mockResolvedValue(makeRagResponse(42));
    const user = userEvent.setup();
    renderTicketDetail(42, createQueryClient(), makeTicket(42));

    const region = await screen.findByRole("checkbox", { name: /Service region/ });
    expect(region).not.toBeChecked();
    expect(screen.queryByRole("checkbox", { name: /Account password/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: /Legacy note/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Generate grounded AI response" }));

    await screen.findByRole("textbox", { name: "AI-generated response draft" });
    expect(generateRagResponse).toHaveBeenCalledWith(42, {
      approved_dynamic_field_names: [],
    });
  });

  it("fails closed when the server field policy is unavailable", async () => {
    vi.mocked(listDynamicFields).mockResolvedValue([regionField]);
    vi.mocked(getRAGContextPolicy).mockRejectedValueOnce(new Error("Offline"));
    vi.mocked(generateRagResponse).mockResolvedValue(makeRagResponse(43));
    const user = userEvent.setup();
    renderTicketDetail(43, createQueryClient(), makeTicket(43));
    expect(await screen.findByText(/Optional field policy is unavailable/)).toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: /Service region/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Generate grounded AI response" }));
    await screen.findByRole("textbox", { name: "AI-generated response draft" });
    expect(generateRagResponse).toHaveBeenCalledWith(43, { approved_dynamic_field_names: [] });
  });

  it("restores persisted RAG details without generating or changing the human final", async () => {
    const response = makeRagResponse(60);
    const metadata = { ...response.rag_run, error_code: null };
    vi.mocked(getRagHistory).mockResolvedValue({
      latest_run: metadata, latest_draft_run: metadata, response,
    });
    renderTicketDetail(60, createQueryClient(), makeTicket(60, { final_response: "Reviewed human final." }));
    expect(await screen.findByRole("textbox", { name: "AI-generated response draft" })).toHaveValue(response.generated_response);
    expect(screen.getByRole("button", { name: "Navigate to citation S1 source" })).toBeInTheDocument();
    expect(screen.getByLabelText("Edit final response")).toHaveValue("Reviewed human final.");
    expect(generateRagResponse).not.toHaveBeenCalled();
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("shows legacy metadata without reconstructing citations or an old run's draft", async () => {
    const response = makeRagResponse(61);
    const metadata = { ...response.rag_run, error_code: null };
    vi.mocked(getRagHistory).mockResolvedValue({ latest_run: metadata, latest_draft_run: metadata, response: null });
    renderTicketDetail(61, createQueryClient(), makeTicket(61, { generated_response: "A legacy saved ticket draft." }));
    expect(await screen.findByText(/No citations have been reconstructed/)).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "AI-generated response draft" })).not.toBeInTheDocument();
  });

  it.each([
    ["no_indexed_knowledge", "No indexed knowledge was available for this request."],
    ["threshold_not_configured", "Relevance is unassessed because no similarity threshold is configured."],
    ["relevance_not_assessed", "Relevance was not assessed for these results."],
    ["model_insufficient_evidence", "The local model reported insufficient evidence to answer."],
  ] as const)("shows only the backend's %s abstention explanation", async (reason, message) => {
    const original = makeRagResponse(62);
    const response = { ...original, abstention_reason: reason, rag_run: { ...original.rag_run, status: "insufficient_evidence" as const, retrieval_sufficient: false } };
    const metadata = { ...response.rag_run, error_code: null };
    vi.mocked(getRagHistory).mockResolvedValue({ latest_run: metadata, latest_draft_run: metadata, response });
    renderTicketDetail(62, createQueryClient(), makeTicket(62));
    expect(await screen.findByText(message)).toBeInTheDocument();
    if (reason !== "threshold_not_configured") expect(screen.queryByText(/no similarity threshold is configured/)).not.toBeInTheDocument();
  });

  it.each([
    [503, "Embedding provider is unavailable.", "embedding_failed"],
    [503, "Knowledge index is unavailable.", "faiss_unavailable"],
    [503, "Local generation service is unavailable.", "ollama_unavailable"],
    [502, "Generated response contained invalid source references.", "invalid_citations"],
    [502, "Local generation failed.", "ollama_failed"],
  ] as const)("preserves backend error reason %s %s without guessing from HTTP status", async (status, message, code) => {
    vi.mocked(generateRagResponse).mockRejectedValue(new ApiError(message, status, message, code));
    const user = userEvent.setup();
    renderTicketDetail(63, createQueryClient(), makeTicket(63));
    await user.click(await screen.findByRole("button", { name: "Generate grounded AI response" }));
    expect(await screen.findByText(message)).toBeInTheDocument();
    expect(screen.queryByText(/no similarity threshold is configured/)).not.toBeInTheDocument();
  });

  it("refreshes and requires renewed review after a submission conflict while preserving edits", async () => {
    const ticket = makeTicket(64);
    const latest = makeTicket(64, { generated_response: "Newer server draft.", updated_at: "2026-12-01T10:03:00Z", review_token: "b".repeat(64) });
    vi.mocked(submitFinalResponse).mockRejectedValueOnce(new ApiError("The ticket changed after review.", 409, null));
    const user = userEvent.setup();
    renderTicketDetail(64, createQueryClient(), ticket);
    await user.type(await screen.findByLabelText("Human-edited final response"), "My preserved human edit.");
    await user.click(screen.getByRole("button", { name: "Review final response" }));
    vi.mocked(getTicket).mockResolvedValue(latest);
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Confirm and resolve" }));
    expect(await screen.findByText(/Review the refreshed ticket and draft/)).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(await screen.findByText("Newer server draft.")).toBeInTheDocument();
    expect(screen.getByLabelText("Human-edited final response")).toHaveValue("My preserved human edit.");
    expect(submitFinalResponse).toHaveBeenCalledTimes(1);
    vi.mocked(submitFinalResponse).mockResolvedValue({ ...latest, status: "resolved", final_response: "My preserved human edit." });
    await user.click(screen.getByRole("button", { name: "Review final response" }));
    const confirm = within(screen.getByRole("dialog")).getByRole("button", { name: "Confirm and resolve" });
    fireEvent.click(confirm);
    fireEvent.click(confirm);
    await waitFor(() => expect(submitFinalResponse).toHaveBeenCalledTimes(2));
    expect(submitFinalResponse).toHaveBeenLastCalledWith(64, {
      final_response: "My preserved human edit.", expected_updated_at: latest.updated_at,
      expected_review_token: latest.review_token, replace_existing: false,
    });
  });

  it("invalidates an open preview when refreshed ticket content changes", async () => {
    const ticket = makeTicket(65);
    const queryClient = createQueryClient();
    const user = userEvent.setup();
    renderTicketDetail(65, queryClient, ticket);
    await user.type(await screen.findByLabelText("Human-edited final response"), "Keep this edit.");
    await user.click(screen.getByRole("button", { name: "Review final response" }));
    queryClient.setQueryData(ticketQueryKeys.detail(65), { ...ticket, review_token: "b".repeat(64), generated_response: "Changed draft." });
    expect(await screen.findByText(/Review the latest ticket and draft before approving/)).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Human-edited final response")).toHaveValue("Keep this edit.");
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("refreshes review metadata after its own ML mutation without a false stale conflict", async () => {
    const ticket = makeTicket(66);
    const latest = { ...ticket, predicted_solution: "Use the official password-reset flow.", review_token: "b".repeat(64), updated_at: "2026-12-01T10:03:00Z" };
    vi.mocked(predictMLSolution).mockImplementation(async () => {
      vi.mocked(getTicket).mockResolvedValue(latest);
      return makeMLPrediction(66);
    });
    const user = userEvent.setup();
    renderTicketDetail(66, createQueryClient(), ticket);
    await user.click(await screen.findByRole("button", { name: "Predict ML solution" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Review final response" })).toBeEnabled());
    await user.type(screen.getByLabelText("Human-edited final response"), "Reviewed response.");
    await user.click(screen.getByRole("button", { name: "Review final response" }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.queryByText(/ticket changed since it was displayed/i)).not.toBeInTheDocument();
  });

  it("requires non-empty human text before opening the confirmation", async () => {
    const user = userEvent.setup();
    renderTicketDetail(50, createQueryClient(), makeTicket(50));

    await user.click(await screen.findByRole("button", { name: "Review final response" }));

    expect(await screen.findByText("A final response is required.")).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("preserves edited response text when the ticket changes before review", async () => {
    const ticket = makeTicket(56);
    const user = userEvent.setup();
    renderTicketDetail(56, createQueryClient(), ticket);
    const editor = await screen.findByLabelText("Human-edited final response");
    await user.type(editor, "A carefully edited response.");
    vi.mocked(getTicket).mockResolvedValue(makeTicket(56, { subject: "Changed on server", updated_at: "2026-12-01T10:02:00Z" }));
    await user.click(screen.getByRole("button", { name: "Review final response" }));
    expect(await screen.findByText(/ticket changed since it was displayed/i)).toBeInTheDocument();
    expect(editor).toHaveValue("A carefully edited response.");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("requires a fresh review when only the review token changes", async () => {
    const ticket = makeTicket(58);
    const user = userEvent.setup();
    renderTicketDetail(58, createQueryClient(), ticket);
    const editor = await screen.findByLabelText("Human-edited final response");
    await user.type(editor, "My reviewed response.");
    vi.mocked(getTicket).mockResolvedValue({ ...ticket, review_token: "b".repeat(64) });
    await user.click(screen.getByRole("button", { name: "Review final response" }));
    expect(await screen.findByText(/ticket changed since it was displayed/i)).toBeInTheDocument();
    expect(editor).toHaveValue("My reviewed response.");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("preserves unsent text when another reviewer has submitted a final response", async () => {
    const ticket = makeTicket(57);
    const user = userEvent.setup();
    renderTicketDetail(57, createQueryClient(), ticket);
    const editor = await screen.findByLabelText("Human-edited final response");
    await user.type(editor, "My unsent response.");
    vi.mocked(getTicket).mockResolvedValue(makeTicket(57, { status: "resolved", final_response: "Another reviewer's response.", updated_at: "2026-12-01T10:02:00Z" }));
    await user.click(screen.getByRole("button", { name: "Review final response" }));
    expect(await screen.findByText(/ticket changed since it was displayed/i)).toBeInTheDocument();
    expect(await screen.findByLabelText("Edit final response")).toHaveValue("My unsent response.");
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("rejects final-response content beyond the backend limit", async () => {
    const user = userEvent.setup();
    renderTicketDetail(55, createQueryClient(), makeTicket(55));

    const editor = await screen.findByLabelText("Human-edited final response");
    fireEvent.change(editor, { target: { value: "x".repeat(10_001) } });
    await user.click(screen.getByRole("button", { name: "Review final response" }));

    expect(await screen.findByText("Final response must be 10,000 characters or fewer.")).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("copies an AI draft only after an explicit click and keeps it unsent", async () => {
    const ticket = makeTicket(51, { generated_response: "An AI-created response draft." });
    const user = userEvent.setup();
    renderTicketDetail(51, createQueryClient(), ticket);

    const editor = await screen.findByLabelText("Human-edited final response");
    expect(editor).toHaveValue("");
    await user.click(screen.getByRole("button", { name: "Copy AI draft to editor" }));

    expect(editor).toHaveValue(ticket.generated_response);
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("loads an existing final response and requires confirmation before replacement", async () => {
    const ticket = makeTicket(52, { final_response: "Existing approved answer." });
    const user = userEvent.setup();
    renderTicketDetail(52, createQueryClient(), ticket);

    const editor = await screen.findByLabelText("Edit final response");
    expect(editor).toHaveValue("Existing approved answer.");
    await user.clear(editor);
    await user.type(editor, "Replacement answer after review.");
    await user.click(screen.getByRole("button", { name: "Review replacement" }));

    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("Ticket TKT-000052 · Customer 52")).toBeInTheDocument();
    expect(within(dialog).getByText(/will be replaced/)).toBeInTheDocument();
    expect(within(dialog).getByText(/marks the ticket resolved/)).toBeInTheDocument();
    expect(within(dialog).getByText("Replacement answer after review.")).toBeInTheDocument();
    expect(submitFinalResponse).not.toHaveBeenCalled();

    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(submitFinalResponse).not.toHaveBeenCalled();
  });

  it("waits for server success, resolves the ticket, and preserves AI draft and RAG evidence", async () => {
    const ticket = makeTicket(53, {
      status: "in_progress",
      generated_response: null,
      final_response: null,
    });
    const ragResponse = makeRagResponse(53, {
      generated_response: "AI draft remains a separate record.",
    });
    vi.mocked(generateRagResponse).mockImplementation(async () => {
      vi.mocked(getTicket).mockResolvedValue({ ...ticket, generated_response: ragResponse.generated_response });
      return ragResponse;
    });
    let resolveSubmission!: (updated: Ticket) => void;
    vi.mocked(submitFinalResponse).mockReturnValueOnce(new Promise((resolve) => {
      resolveSubmission = resolve;
    }));
    const queryClient = createQueryClient();
    const listKey = ticketQueryKeys.list(0, 20);
    queryClient.setQueryData(listKey, makeList([ticket], 1));
    const user = userEvent.setup();
    renderTicketDetail(53, queryClient, ticket);

    await user.click(await screen.findByRole("button", { name: "Generate grounded AI response" }));
    expect(await screen.findByText("support-guide.md")).toBeInTheDocument();
    vi.mocked(getTicket).mockResolvedValue(makeTicket(53, { status: "in_progress", generated_response: ragResponse.generated_response }));
    const editor = await screen.findByLabelText("Human-edited final response");
    await user.type(editor, "Human-edited and reviewed final response.");
    await user.click(screen.getByRole("button", { name: "Review final response" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("Human-edited and reviewed final response.")).toBeInTheDocument();
    const confirmButton = within(dialog).getByRole("button", { name: "Confirm and resolve" });
    await user.click(confirmButton);

    expect(submitFinalResponse).toHaveBeenCalledWith(53, {
      final_response: "Human-edited and reviewed final response.",
      expected_updated_at: ticket.updated_at,
      expected_review_token: ticket.review_token,
      replace_existing: false,
    });
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(53))?.status).toBe("in_progress");
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(53))?.final_response).toBeNull();
    expect(confirmButton).toBeDisabled();
    await user.click(confirmButton);
    expect(submitFinalResponse).toHaveBeenCalledTimes(1);

    const serverTicket = makeTicket(53, {
      status: "resolved",
      generated_response: ragResponse.generated_response,
      final_response: "Human-edited and reviewed final response.",
      updated_at: "2026-12-01T10:02:00Z",
    });
    resolveSubmission(serverTicket);

    await waitFor(() => {
      expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(53))?.status).toBe("resolved");
    });
    expect(await screen.findByText("Existing final response")).toBeInTheDocument();
    expect(screen.getByLabelText("Edit final response")).toHaveValue(
      "Human-edited and reviewed final response.",
    );
    expect(screen.getAllByText("Resolved", { exact: true }).length).toBeGreaterThan(0);
    expect(screen.getByRole("textbox", { name: "AI-generated response draft" })).toHaveValue(
      "AI draft remains a separate record.",
    );
    expect(screen.getByText("support-guide.md")).toBeInTheDocument();
    const cachedTicket = queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(53));
    expect(cachedTicket?.status).toBe("resolved");
    expect(cachedTicket?.final_response).toBe("Human-edited and reviewed final response.");
    expect(cachedTicket?.generated_response).toBe("AI draft remains a separate record.");
    expect(queryClient.getQueryData<TicketListResponse>(listKey)?.tickets[0]?.status).toBe("resolved");
    expect(queryClient.getQueryState(listKey)?.isInvalidated).toBe(true);
  });

  it("keeps confirmation open and does not resolve or overwrite on submission failure", async () => {
    const ticket = makeTicket(54, { status: "in_progress", final_response: "Prior final." });
    vi.mocked(submitFinalResponse).mockRejectedValueOnce(new Error("Approval failed"));
    const queryClient = createQueryClient();
    queryClient.setQueryData(ticketQueryKeys.detail(54), ticket);
    const user = userEvent.setup();
    renderTicketDetail(54, queryClient, ticket);

    const editor = await screen.findByLabelText("Edit final response");
    await user.clear(editor);
    await user.type(editor, "Replacement final.");
    await user.click(screen.getByRole("button", { name: "Review replacement" }));
    const dialog = screen.getByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Confirm replacement" }));

    expect(await within(dialog).findByText("Approval failed")).toBeInTheDocument();
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(54))).toEqual(ticket);
    expect(queryClient.getQueryData<Ticket>(ticketQueryKeys.detail(54))?.status).toBe("in_progress");
  });
});
