import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { KnowledgePage } from "@/features/knowledge/KnowledgePage";
import { knowledgeQueryKeys } from "@/features/knowledge/query-keys";
import { ApiError } from "@/services/api";
import { deleteKnowledgeDocument, embedKnowledgeDocument, getDocumentChunks, getDocumentEmbeddingRuns, getDocumentEmbeddings, getKnowledgeDocument, getVectorIndexStatus, listKnowledgeDocuments, processKnowledgeDocument, syncVectorIndex, uploadKnowledgeDocument } from "@/services/knowledge";
import type { KnowledgeDocument } from "@/types/api";

vi.mock("@/services/knowledge", () => ({
  listKnowledgeDocuments: vi.fn(),
  getKnowledgeDocument: vi.fn(),
  getDocumentChunks: vi.fn(),
  getDocumentEmbeddings: vi.fn(),
  getDocumentEmbeddingRuns: vi.fn(),
  embedKnowledgeDocument: vi.fn(),
  uploadKnowledgeDocument: vi.fn(),
  deleteKnowledgeDocument: vi.fn(),
  processKnowledgeDocument: vi.fn(),
  getVectorIndexStatus: vi.fn(),
  syncVectorIndex: vi.fn(),
  rebuildVectorIndex: vi.fn(),
}));

function makeDocument(id: number, overrides: Partial<KnowledgeDocument> = {}): KnowledgeDocument {
  return {
    id,
    document_name: `guide-${id}.txt`,
    original_filename: `guide-${id}.txt`,
    file_type: "txt",
    file_size: 2048,
    sha256_hash: "abc123",
    processing_status: "processed",
    error_message: null,
    uploaded_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-01T10:00:00Z",
    ...overrides,
  };
}

function renderPage() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { retry: false } } });
  return {
    queryClient,
    ...render(<QueryClientProvider client={queryClient}><KnowledgePage /></QueryClientProvider>),
  };
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(listKnowledgeDocuments).mockResolvedValue([]);
  vi.mocked(getKnowledgeDocument).mockImplementation(async (id) => makeDocument(id));
  vi.mocked(getDocumentChunks).mockImplementation(async (id) => ({ document_id: id, chunks: [] }));
  vi.mocked(getDocumentEmbeddings).mockImplementation(async (id) => ({ document_id: id, embeddings: [] }));
  vi.mocked(getDocumentEmbeddingRuns).mockResolvedValue([]);
  vi.mocked(getVectorIndexStatus).mockResolvedValue({ available: true, compatible: true, vector_count: 2, embedding_dimensions: 384, generation_id: "generation", generation_timestamp: null, embedding_model_identifier: null, distance_metric: "inner_product_cosine", error_message: null });
  vi.mocked(deleteKnowledgeDocument).mockResolvedValue(undefined);
});

afterEach(() => cleanup());

describe("knowledge library", () => {
  it("loads returned documents and derives overview counts without inventing index state", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([
      makeDocument(1),
      makeDocument(2, { processing_status: "uploaded" }),
      makeDocument(3, { processing_status: "failed" }),
      makeDocument(4, { processing_status: "processing" }),
    ]);
    renderPage();

    expect(await screen.findByRole("button", { name: "View guide-1.txt" })).toBeInTheDocument();
    const overview = screen.getByRole("region", { name: "Knowledge overview" });
    expect(within(overview).getByText("4")).toBeInTheDocument();
    expect(within(overview).getAllByText("1")).toHaveLength(3);
    expect(screen.getByText("Processing")).toBeInTheDocument();
    expect(within(screen.getByRole("table")).queryByText(/indexed|embedding/i)).not.toBeInTheDocument();
    expect(vi.mocked(listKnowledgeDocuments).mock.calls[0]?.[0]).toBeInstanceOf(AbortSignal);
  });

  it("shows a loading state while the list is pending", () => {
    vi.mocked(listKnowledgeDocuments).mockReturnValue(new Promise(() => {}));
    renderPage();
    expect(screen.getByRole("status", { name: "Loading documents" })).toBeInTheDocument();
  });

  it("shows an empty state for an empty list", async () => {
    renderPage();
    expect(await screen.findByText("No documents yet")).toBeInTheDocument();
  });

  it("retries a failed list request", async () => {
    vi.mocked(listKnowledgeDocuments).mockRejectedValueOnce(new Error("Offline")).mockResolvedValueOnce([makeDocument(1)]);
    const user = userEvent.setup();
    renderPage();
    expect(await screen.findByText("Document library unavailable")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByRole("button", { name: "View guide-1.txt" })).toBeInTheDocument();
    expect(listKnowledgeDocuments).toHaveBeenCalledTimes(2);
  });

  it("uploads a single file once and refreshes the list", async () => {
    let resolveUpload!: (document: KnowledgeDocument) => void;
    vi.mocked(uploadKnowledgeDocument).mockReturnValueOnce(new Promise((resolve) => { resolveUpload = resolve; }));
    const user = userEvent.setup();
    const { queryClient } = renderPage();
    await screen.findByText("No documents yet");
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    const file = new File(["sample"], "new.txt", { type: "text/plain" });
    await user.upload(screen.getByLabelText("Choose documents"), file);
    const button = screen.getByRole("button", { name: "Upload documents" });
    await user.click(button);
    expect(button).toBeDisabled();
    await user.click(button);
    expect(uploadKnowledgeDocument).toHaveBeenCalledTimes(1);
    resolveUpload(makeDocument(1, { original_filename: "new.txt" }));
    expect(await screen.findByText("new.txt: Uploaded")).toBeInTheDocument();
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.list }));
  });

  it("uploads multiple files individually and reports partial failures", async () => {
    vi.mocked(uploadKnowledgeDocument).mockResolvedValueOnce(makeDocument(1)).mockRejectedValueOnce(new ApiError("Duplicate", 409, null));
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("No documents yet");
    await user.upload(screen.getByLabelText("Choose documents"), [new File(["a"], "one.txt"), new File(["b"], "two.md")]);
    await user.click(screen.getByRole("button", { name: "Upload documents" }));
    expect(await screen.findByText("one.txt: Uploaded")).toBeInTheDocument();
    expect(screen.getByText("two.md: An identical document has already been uploaded.")).toBeInTheDocument();
    expect(uploadKnowledgeDocument).toHaveBeenCalledTimes(2);
  });

  it("blocks unsupported extensions before upload", async () => {
    const user = userEvent.setup({ applyAccept: false });
    renderPage();
    await user.upload(screen.getByLabelText("Choose documents"), new File(["content"], "bad.exe"));
    expect(screen.getByText("Only PDF, TXT, and Markdown files are supported.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Upload documents" })).toBeDisabled();
    expect(uploadKnowledgeDocument).not.toHaveBeenCalled();
  });

  it("leaves size enforcement to the server when no frontend limit is configured", async () => {
    const user = userEvent.setup();
    renderPage();
    await user.upload(screen.getByLabelText("Choose documents"), new File([new Uint8Array(10 * 1024 * 1024 + 1)], "large.pdf"));
    expect(screen.getByRole("button", { name: "Upload documents" })).toBeEnabled();
    expect(uploadKnowledgeDocument).not.toHaveBeenCalled();
  });

  it("reports a server upload-size rejection", async () => {
    vi.mocked(uploadKnowledgeDocument).mockRejectedValueOnce(new ApiError("Too large", 413, null));
    const user = userEvent.setup();
    renderPage();
    await user.upload(screen.getByLabelText("Choose documents"), new File(["content"], "large.pdf"));
    await user.click(screen.getByRole("button", { name: "Upload documents" }));
    expect(await screen.findByText("large.pdf: The file exceeds the server's upload limit.")).toBeInTheDocument();
  });

  it("shows actual detail metadata and expandable chunks", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    vi.mocked(getDocumentChunks).mockResolvedValue({ document_id: 1, chunks: [{ id: 8, document_id: 1, source_filename: "guide-1.txt", chunk_index: 0, page_number: 3, token_count: 7, chunk_text: "Returned chunk text.", created_at: "2026-12-01T10:00:00Z" }] });
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    const details = screen.getByRole("region", { name: "Document details" });
    expect(await within(details).findByText("abc123")).toBeInTheDocument();
    expect(await within(details).findByText("Extracted chunks (1)")).toBeInTheDocument();
    await user.click(within(details).getByText("Chunk 0 | Page 3 | 7 tokens"));
    expect(within(details).getByText("Returned chunk text.")).toBeVisible();
    expect(vi.mocked(getKnowledgeDocument).mock.calls[0]?.[1]).toBeInstanceOf(AbortSignal);
    expect(vi.mocked(getDocumentChunks).mock.calls[0]?.[1]).toBeInstanceOf(AbortSignal);
  });

  it("reports a failed processing result even when the request succeeds", async () => {
    const uploaded = makeDocument(1, { processing_status: "uploaded" });
    const failed = makeDocument(1, { processing_status: "failed", error_message: "Extraction failed." });
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([uploaded]);
    vi.mocked(getKnowledgeDocument).mockResolvedValueOnce(uploaded).mockResolvedValue(failed);
    vi.mocked(processKnowledgeDocument).mockResolvedValue({ document: failed, chunks_created: 0 });
    const user = userEvent.setup();
    const { queryClient } = renderPage();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    await user.click(await screen.findByRole("button", { name: "Process document" }));
    expect((await screen.findAllByRole("alert")).some((alert) => alert.textContent?.includes("Extraction failed."))).toBe(true);
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.chunks(1) }));
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.detail(1) });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.list });
    expect(screen.queryByText(/Processing completed/)).not.toBeInTheDocument();
  });

  it("processes only on request and refreshes the document, list, and chunks", async () => {
    const uploaded = makeDocument(1, { processing_status: "uploaded" });
    const processed = makeDocument(1);
    vi.mocked(listKnowledgeDocuments).mockResolvedValueOnce([uploaded]).mockResolvedValue([processed]);
    vi.mocked(getKnowledgeDocument).mockResolvedValueOnce(uploaded).mockResolvedValue(processed);
    vi.mocked(getDocumentChunks).mockResolvedValueOnce({ document_id: 1, chunks: [] }).mockResolvedValue({ document_id: 1, chunks: [{ id: 8, document_id: 1, source_filename: "guide-1.txt", chunk_index: 0, page_number: null, token_count: 7, chunk_text: "Fresh chunk", created_at: "2026-12-01T10:00:00Z" }] });
    vi.mocked(processKnowledgeDocument).mockResolvedValue({ document: processed, chunks_created: 1 });
    const user = userEvent.setup();
    const { queryClient } = renderPage();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    expect(await screen.findByText("No chunks returned for this document.")).toBeInTheDocument();
    expect(processKnowledgeDocument).not.toHaveBeenCalled();
    await user.click(await screen.findByRole("button", { name: "Process document" }));
    expect(await screen.findByText("Processing completed: 1 chunk(s) created.")).toBeInTheDocument();
    expect(await screen.findByText("Extracted chunks (1)")).toBeInTheDocument();
    expect(processKnowledgeDocument).toHaveBeenCalledWith(1);
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.chunks(1) }));
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.detail(1) });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.list });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.index });
  });

  it("prevents duplicate processing even after closing and reopening details", async () => {
    const uploaded = makeDocument(1, { processing_status: "uploaded" });
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([uploaded]);
    vi.mocked(getKnowledgeDocument).mockResolvedValue(uploaded);
    let resolveProcessing!: (result: { document: KnowledgeDocument; chunks_created: number }) => void;
    vi.mocked(processKnowledgeDocument).mockReturnValueOnce(new Promise((resolve) => { resolveProcessing = resolve; }));
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    await user.click(await screen.findByRole("button", { name: "Process document" }));
    expect(await screen.findByRole("button", { name: "Processing..." })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Delete guide-1.txt" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Sync index" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Close document details" }));
    await user.click(screen.getByRole("button", { name: "View guide-1.txt" }));
    const pending = await screen.findByRole("button", { name: "Processing..." });
    expect(pending).toBeDisabled();
    await user.click(pending);
    expect(processKnowledgeDocument).toHaveBeenCalledTimes(1);
    resolveProcessing({ document: makeDocument(1), chunks_created: 1 });
    await waitFor(() => expect(screen.getByRole("button", { name: "Delete guide-1.txt" })).toBeEnabled());
  });

  it("blocks processing and deletion while embedding is pending, including after reopening", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    vi.mocked(getDocumentChunks).mockResolvedValue({ document_id: 1, chunks: [{ id: 8, document_id: 1, source_filename: "guide-1.txt", chunk_index: 0, page_number: null, token_count: 7, chunk_text: "Chunk", created_at: "2026-12-01T10:00:00Z" }] });
    let resolveEmbedding!: (result: { id: number; document_id: number; model_name: string; model_revision: string; config_fingerprint: string; dimension: number; batch_size: number; status: "completed"; chunks_total: number; chunks_processed: number; error_message: null; started_at: string; completed_at: string }) => void;
    vi.mocked(embedKnowledgeDocument).mockReturnValueOnce(new Promise((resolve) => { resolveEmbedding = resolve; }));
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    await screen.findByText("No embedding runs returned.");
    await user.click(screen.getByRole("button", { name: "Generate embeddings" }));
    expect(await screen.findByRole("button", { name: "Generating embeddings..." })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reprocess document" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Delete guide-1.txt" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Sync index" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Close document details" }));
    await user.click(screen.getByRole("button", { name: "View guide-1.txt" }));
    expect(await screen.findByRole("button", { name: "Generating embeddings..." })).toBeDisabled();
    expect(embedKnowledgeDocument).toHaveBeenCalledTimes(1);
    resolveEmbedding({ id: 5, document_id: 1, model_name: "local-model", model_revision: "local", config_fingerprint: "test", dimension: 384, batch_size: 4, status: "completed", chunks_total: 1, chunks_processed: 1, error_message: null, started_at: "2026-12-01T10:00:00Z", completed_at: "2026-12-01T10:00:01Z" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Delete guide-1.txt" })).toBeEnabled());
  });

  it("blocks document mutations while an index operation is pending", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    vi.mocked(getDocumentChunks).mockResolvedValue({ document_id: 1, chunks: [{ id: 8, document_id: 1, source_filename: "guide-1.txt", chunk_index: 0, page_number: null, token_count: 7, chunk_text: "Chunk", created_at: "2026-12-01T10:00:00Z" }] });
    let resolveSync!: (result: { generation_id: string; vector_count: number; rebuilt: boolean }) => void;
    vi.mocked(syncVectorIndex).mockReturnValueOnce(new Promise((resolve) => { resolveSync = resolve; }));
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    await screen.findByText("No embedding runs returned.");
    await user.click(await screen.findByRole("button", { name: "Sync index" }));
    expect(await screen.findByRole("button", { name: "Synchronizing..." })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Delete guide-1.txt" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reprocess document" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Generate embeddings" })).toBeDisabled();
    resolveSync({ generation_id: "generation", vector_count: 2, rebuilt: false });
    await waitFor(() => expect(screen.getByRole("button", { name: "Delete guide-1.txt" })).toBeEnabled());
  });

  it("reports request failures and refreshes affected queries", async () => {
    const uploaded = makeDocument(1, { processing_status: "uploaded" });
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([uploaded]);
    vi.mocked(getKnowledgeDocument).mockResolvedValue(uploaded);
    vi.mocked(processKnowledgeDocument).mockRejectedValueOnce(new Error("Backend unavailable"));
    const user = userEvent.setup();
    const { queryClient } = renderPage();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    await user.click(await screen.findByRole("button", { name: "Process document" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Backend unavailable");
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.chunks(1) }));
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.detail(1) });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.list });
  });

  it("requires confirmation before replacing chunks for a processed document", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    await user.click(await screen.findByRole("button", { name: "Reprocess document" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText(/removes existing chunks and their embeddings/)).toBeInTheDocument();
    expect(processKnowledgeDocument).not.toHaveBeenCalled();
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(processKnowledgeDocument).not.toHaveBeenCalled();
  });

  it("reprocesses a processed document only after confirmation", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    vi.mocked(processKnowledgeDocument).mockResolvedValue({ document: makeDocument(1), chunks_created: 1 });
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    await user.click(await screen.findByRole("button", { name: "Reprocess document" }));
    expect(processKnowledgeDocument).not.toHaveBeenCalled();
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Confirm reprocessing" }));
    expect(await screen.findByText("Processing completed: 1 chunk(s) created.")).toBeInTheDocument();
    expect(processKnowledgeDocument).toHaveBeenCalledTimes(1);
  });

  it.each([
    { status: "uploaded" as const, label: "Process document", disabled: false },
    { status: "processing" as const, label: "Process document", disabled: true },
    { status: "processed" as const, label: "Reprocess document", disabled: false },
    { status: "failed" as const, label: "Process document", disabled: false },
  ])("renders the returned $status state", async ({ status, label, disabled }) => {
    const document = makeDocument(1, { processing_status: status, error_message: status === "failed" ? "Could not extract text." : null });
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([document]);
    vi.mocked(getKnowledgeDocument).mockResolvedValue(document);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    const details = screen.getByRole("region", { name: "Document details" });
    expect(await within(details).findByText(status)).toBeInTheDocument();
    const button = within(details).getByRole("button", { name: label });
    if (disabled) expect(button).toBeDisabled();
    else expect(button).toBeEnabled();
    if (status === "failed") expect(within(details).getByRole("alert")).toHaveTextContent("Could not extract text.");
    expect(processKnowledgeDocument).not.toHaveBeenCalled();
  });

  it("keeps long returned chunk text in a wrapping scrollable section", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    const longText = "longword".repeat(5000);
    vi.mocked(getDocumentChunks).mockResolvedValue({ document_id: 1, chunks: [{ id: 8, document_id: 1, source_filename: "guide-1.txt", chunk_index: 0, page_number: null, token_count: 5000, chunk_text: longText, created_at: "2026-12-01T10:00:00Z" }] });
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    await user.click(await screen.findByText("Chunk 0 | 5000 tokens"));
    expect(screen.getByText(longText)).toHaveClass("break-words", "overflow-y-auto", "max-h-80");
  });

  it("offers independent retries when details or chunks are unavailable", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    vi.mocked(getKnowledgeDocument).mockRejectedValueOnce(new Error("Offline")).mockResolvedValue(makeDocument(1));
    vi.mocked(getDocumentChunks).mockRejectedValueOnce(new Error("Offline")).mockResolvedValue({ document_id: 1, chunks: [] });
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    await user.click(await screen.findByRole("button", { name: "Retry details" }));
    await user.click(await screen.findByRole("button", { name: "Retry chunks" }));
    expect(await screen.findByText("No chunks returned for this document.")).toBeInTheDocument();
    expect(processKnowledgeDocument).not.toHaveBeenCalled();
  });

  it("does not expose internal paths in processing errors", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1, { processing_status: "failed" })]);
    vi.mocked(getKnowledgeDocument).mockResolvedValue(makeDocument(1, { processing_status: "failed", error_message: "Failed to open C:\\private\\knowledge\\file.txt" }));
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "View guide-1.txt" }));
    expect(await screen.findByText("Error details are hidden because they may contain an internal path.")).toBeInTheDocument();
    expect(screen.queryByText(/private/)).not.toBeInTheDocument();
  });

  it("requires confirmation and warns about stale index entries", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Delete guide-1.txt" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("guide-1.txt")).toBeInTheDocument();
    expect(within(dialog).getByText(/index entries may be stale/)).toBeInTheDocument();
    expect(deleteKnowledgeDocument).not.toHaveBeenCalled();
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(deleteKnowledgeDocument).not.toHaveBeenCalled();
  });

  it("deletes once and invalidates document and index queries", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    let resolveDelete!: () => void;
    vi.mocked(deleteKnowledgeDocument).mockReturnValueOnce(new Promise((resolve) => { resolveDelete = resolve; }));
    const user = userEvent.setup();
    const { queryClient } = renderPage();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await user.click(await screen.findByRole("button", { name: "Delete guide-1.txt" }));
    const confirm = within(screen.getByRole("dialog")).getByRole("button", { name: "Delete document" });
    await user.click(confirm);
    expect(confirm).toBeDisabled();
    await user.click(confirm);
    expect(deleteKnowledgeDocument).toHaveBeenCalledTimes(1);
    expect(deleteKnowledgeDocument).toHaveBeenCalledWith(1);
    resolveDelete();
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.list }));
    expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.index });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("keeps the confirmation open after a delete error", async () => {
    vi.mocked(listKnowledgeDocuments).mockResolvedValue([makeDocument(1)]);
    vi.mocked(deleteKnowledgeDocument).mockRejectedValueOnce(new ApiError("Not found", 404, null));
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Delete guide-1.txt" }));
    const dialog = screen.getByRole("dialog");
    await user.click(within(dialog).getByRole("button", { name: "Delete document" }));
    expect(await within(dialog).findByText("This document no longer exists. Refresh the library.")).toBeInTheDocument();
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });
});