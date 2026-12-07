import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { KnowledgeEmbeddings } from "@/features/knowledge/KnowledgeEmbeddings";
import { knowledgeQueryKeys } from "@/features/knowledge/query-keys";
import { embedKnowledgeDocument, getDocumentEmbeddingRuns, getDocumentEmbeddings } from "@/services/knowledge";
import type { DocumentEmbeddingMetadata, DocumentEmbeddingRun, DocumentProcessingStatus } from "@/types/api";

vi.mock("@/services/knowledge", () => ({
  embedKnowledgeDocument: vi.fn(),
  getDocumentEmbeddingRuns: vi.fn(),
  getDocumentEmbeddings: vi.fn(),
}));

function makeRun(overrides: Partial<DocumentEmbeddingRun> = {}): DocumentEmbeddingRun {
  return {
    id: 5, document_id: 1, model_name: "local-model", model_revision: "local",
    config_fingerprint: "config-123", dimension: 384, batch_size: 4, status: "completed",
    chunks_total: 1, chunks_processed: 1, error_message: null,
    started_at: "2026-12-01T10:00:00Z", completed_at: "2026-12-01T10:00:01Z",
    ...overrides,
  };
}

function makeVersion(overrides: Partial<DocumentEmbeddingMetadata> = {}): DocumentEmbeddingMetadata {
  return {
    chunk_id: 3, version_id: 10, version_number: 1, source_hash: "hash",
    model_name: "local-model", model_revision: "local", config_fingerprint: "config-123",
    dimension: 384, is_current: true, created_at: "2026-12-01T10:00:00Z",
    ...overrides,
  };
}

function renderEmbeddings(overrides: Partial<{
  documentStatus: DocumentProcessingStatus;
  chunksReady: boolean;
  chunkCount: number;
  isProcessing: boolean;
  isDeleting: boolean;
}> = {}) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { retry: false } } });
  const props = { documentId: 1, documentStatus: "processed" as const, chunksReady: true, chunkCount: 1, isProcessing: false, isDeleting: false, ...overrides };
  return { queryClient, ...render(<QueryClientProvider client={queryClient}><KnowledgeEmbeddings {...props} /></QueryClientProvider>) };
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(getDocumentEmbeddings).mockResolvedValue({ document_id: 1, embeddings: [] });
  vi.mocked(getDocumentEmbeddingRuns).mockResolvedValue([]);
});

afterEach(() => cleanup());

describe("document embeddings", () => {
  it("loads empty metadata and history without generating automatically", async () => {
    renderEmbeddings();
    expect(await screen.findByText("No embedding versions returned.")).toBeInTheDocument();
    expect(await screen.findByText("No embedding runs returned.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate embeddings" })).toBeEnabled();
    expect(embedKnowledgeDocument).not.toHaveBeenCalled();
    expect(vi.mocked(getDocumentEmbeddings).mock.calls[0]?.[1]).toBeInstanceOf(AbortSignal);
    expect(vi.mocked(getDocumentEmbeddingRuns).mock.calls[0]?.[1]).toBeInstanceOf(AbortSignal);
  });

  it("generates explicitly and refreshes only affected queries", async () => {
    vi.mocked(embedKnowledgeDocument).mockResolvedValue(makeRun());
    const user = userEvent.setup();
    const { queryClient } = renderEmbeddings();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await screen.findByText("No embedding runs returned.");
    await user.click(screen.getByRole("button", { name: "Generate embeddings" }));
    expect(await screen.findByText("Embedding run completed: 1 of 1 chunks processed.")).toBeInTheDocument();
    expect(embedKnowledgeDocument).toHaveBeenCalledWith(1);
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.embeddingRuns(1) }));
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.embeddings(1) });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.detail(1) });
    expect(invalidate).not.toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.index });
    expect(invalidate).not.toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.list });
  });

  it("reports a failed run returned with HTTP success", async () => {
    vi.mocked(embedKnowledgeDocument).mockResolvedValue(makeRun({ status: "failed", error_message: "Local model unavailable.", chunks_processed: 0 }));
    const user = userEvent.setup();
    const { queryClient } = renderEmbeddings();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await screen.findByText("No embedding runs returned.");
    await user.click(screen.getByRole("button", { name: "Generate embeddings" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Local model unavailable.");
    expect(screen.queryByText(/Embedding run completed/)).not.toBeInTheDocument();
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.embeddings(1) }));
  });

  it("reports request failures and refreshes potentially partially committed results", async () => {
    vi.mocked(embedKnowledgeDocument).mockRejectedValueOnce(new Error("Backend unavailable"));
    const user = userEvent.setup();
    const { queryClient } = renderEmbeddings();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await screen.findByText("No embedding runs returned.");
    await user.click(screen.getByRole("button", { name: "Generate embeddings" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Backend unavailable");
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.embeddingRuns(1) }));
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.embeddings(1) });
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh embedding runs" })).toBeEnabled());
    expect(screen.getByRole("button", { name: "Generate embeddings" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Refresh embedding runs" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate embeddings" })).toBeEnabled());
  });

  it("prevents duplicate clicks while generation is pending", async () => {
    let resolveRun!: (run: DocumentEmbeddingRun) => void;
    vi.mocked(embedKnowledgeDocument).mockReturnValueOnce(new Promise((resolve) => { resolveRun = resolve; }));
    const user = userEvent.setup();
    renderEmbeddings();
    await screen.findByText("No embedding runs returned.");
    await user.click(screen.getByRole("button", { name: "Generate embeddings" }));
    const button = await screen.findByRole("button", { name: "Generating embeddings..." });
    expect(button).toBeDisabled();
    await user.click(button);
    expect(embedKnowledgeDocument).toHaveBeenCalledTimes(1);
    resolveRun(makeRun());
    expect(await screen.findByText("Embedding run completed: 1 of 1 chunks processed.")).toBeInTheDocument();
  });

  it("distinguishes current from historical versions and shows returned metadata", async () => {
    vi.mocked(getDocumentEmbeddings).mockResolvedValue({ document_id: 1, embeddings: [makeVersion(), makeVersion({ version_id: 11, version_number: 2, is_current: false })] });
    vi.mocked(getDocumentEmbeddingRuns).mockResolvedValue([makeRun({ completed_at: null, error_message: null })]);
    const user = userEvent.setup();
    renderEmbeddings();
    expect(await screen.findByText("Current: 1 | Historical versions: 1")).toBeInTheDocument();
    expect(screen.getByText("Current")).toBeInTheDocument();
    expect(screen.getByText("Historical")).toBeInTheDocument();
    expect(screen.getAllByText(/local-model \| local \| 384 dimensions/).filter((element) => !element.closest("details"))).toHaveLength(2);
    await user.click(screen.getByText("Run history (1)"));
    const history = screen.getByText("Run history (1)").closest("details") as HTMLElement;
    expect(within(history).getByText("Processed chunks: 1 / 1 | Batch size: 4")).toBeInTheDocument();
    expect(within(history).queryByText(/Completed:/)).not.toBeInTheDocument();
    expect(within(history).queryByText(/null/)).not.toBeInTheDocument();
  });

  it.each([
    { documentStatus: "uploaded" as const, chunksReady: true, chunkCount: 1 },
    { documentStatus: "failed" as const, chunksReady: true, chunkCount: 1 },
    { documentStatus: "processed" as const, chunksReady: true, chunkCount: 0 },
    { documentStatus: "processed" as const, chunksReady: false, chunkCount: 1 },
  ])("disables generation without a processed document and confirmed chunks", async (props) => {
    renderEmbeddings(props);
    await screen.findByText("No embedding runs returned.");
    expect(screen.getByRole("button", { name: "Generate embeddings" })).toBeDisabled();
    expect(embedKnowledgeDocument).not.toHaveBeenCalled();
  });

  it("blocks another generation when a run is marked processing", async () => {
    vi.mocked(getDocumentEmbeddingRuns).mockResolvedValue([makeRun({ status: "processing", completed_at: null })]);
    renderEmbeddings();
    expect(await screen.findByText(/An embedding run is marked processing/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate embeddings" })).toBeDisabled();
  });

  it("offers independent retries when the metadata and history endpoints fail", async () => {
    vi.mocked(getDocumentEmbeddings).mockRejectedValueOnce(new Error("Offline")).mockResolvedValue({ document_id: 1, embeddings: [] });
    vi.mocked(getDocumentEmbeddingRuns).mockRejectedValueOnce(new Error("Offline")).mockResolvedValue([]);
    const user = userEvent.setup();
    renderEmbeddings();
    await user.click(await screen.findByRole("button", { name: "Retry embeddings" }));
    await user.click(await screen.findByRole("button", { name: "Retry embedding runs" }));
    expect(await screen.findByText("No embedding versions returned.")).toBeInTheDocument();
    expect(await screen.findByText("No embedding runs returned.")).toBeInTheDocument();
    expect(embedKnowledgeDocument).not.toHaveBeenCalled();
  });
});