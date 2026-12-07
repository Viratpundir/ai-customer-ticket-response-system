import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { KnowledgeIndexPanel } from "@/features/knowledge/KnowledgeIndexPanel";
import { knowledgeQueryKeys } from "@/features/knowledge/query-keys";
import { getVectorIndexStatus, rebuildVectorIndex, syncVectorIndex } from "@/services/knowledge";
import type { VectorIndexOperation, VectorIndexStatus } from "@/types/api";

vi.mock("@/services/knowledge", () => ({
  getVectorIndexStatus: vi.fn(),
  syncVectorIndex: vi.fn(),
  rebuildVectorIndex: vi.fn(),
}));

const available: VectorIndexStatus = {
  available: true, compatible: true, vector_count: 2, embedding_dimensions: 384,
  generation_id: "generation-1", generation_timestamp: "2026-12-01T10:00:00Z",
  embedding_model_identifier: "local-model", distance_metric: "inner_product_cosine", error_message: null,
};

function renderPanel(blockedByDocumentMutation = false) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity }, mutations: { retry: false } } });
  return { queryClient, ...render(<QueryClientProvider client={queryClient}><KnowledgeIndexPanel blockedByDocumentMutation={blockedByDocumentMutation} /></QueryClientProvider>) };
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(getVectorIndexStatus).mockResolvedValue(available);
});

afterEach(() => cleanup());

describe("vector index management", () => {
  it("reports a missing manifest without inventing a vector count", async () => {
    vi.mocked(getVectorIndexStatus).mockResolvedValue({ ...available, available: false, compatible: false, vector_count: 0, generation_id: null, generation_timestamp: null, embedding_model_identifier: null, error_message: "FAISS index manifest is missing." });
    renderPanel();
    expect(await screen.findByText("No index manifest")).toBeInTheDocument();
    expect(screen.getAllByText("Unavailable")).toHaveLength(2);
    expect(syncVectorIndex).not.toHaveBeenCalled();
    expect(rebuildVectorIndex).not.toHaveBeenCalled();
  });

  it("shows returned compatible metadata without inferring freshness", async () => {
    renderPanel();
    expect(await screen.findByText("Available and compatible")).toBeInTheDocument();
    expect(screen.getByText("generation-1")).toBeInTheDocument();
    expect(screen.getByText("384")).toBeInTheDocument();
    expect(screen.getByText(/does not establish index freshness/)).toBeInTheDocument();
    expect(vi.mocked(getVectorIndexStatus).mock.calls[0]?.[0]).toBeInstanceOf(AbortSignal);
    expect(syncVectorIndex).not.toHaveBeenCalled();
    expect(rebuildVectorIndex).not.toHaveBeenCalled();
  });

  it("shows an incompatible response without claiming it is stale", async () => {
    vi.mocked(getVectorIndexStatus).mockResolvedValue({ ...available, compatible: false });
    renderPanel();
    expect((await screen.findAllByText("Incompatible")).length).toBeGreaterThan(0);
    expect(screen.queryByText("Stale")).not.toBeInTheDocument();
  });

  it("reports an unavailable backend and retries status", async () => {
    vi.mocked(getVectorIndexStatus).mockRejectedValueOnce(new Error("Offline")).mockResolvedValue(available);
    const user = userEvent.setup();
    renderPanel();
    expect(await screen.findByText("Index status is unavailable: Offline")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Sync index" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Retry index status" }));
    expect(await screen.findByText("Available and compatible")).toBeInTheDocument();
  });

  it("synchronizes explicitly and refreshes only index status", async () => {
    vi.mocked(syncVectorIndex).mockResolvedValue({ generation_id: "generation-1", vector_count: 2, rebuilt: false });
    const user = userEvent.setup();
    const { queryClient } = renderPanel();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await screen.findByText("Available and compatible");
    await user.click(screen.getByRole("button", { name: "Sync index" }));
    expect(await screen.findByText("Index already matches current embeddings (2 vectors).")).toBeInTheDocument();
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.index }));
    expect(invalidate).not.toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.list });
    expect(syncVectorIndex).toHaveBeenCalledTimes(1);
  });

  it("reports a sync failure and requires status refresh before retry", async () => {
    vi.mocked(syncVectorIndex).mockRejectedValueOnce(new Error("Index unavailable"));
    const user = userEvent.setup();
    renderPanel();
    await screen.findByText("Available and compatible");
    await user.click(screen.getByRole("button", { name: "Sync index" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Index unavailable");
    expect(screen.getByRole("button", { name: "Sync index" })).toBeDisabled();
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh index status" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Refresh index status" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Sync index" })).toBeEnabled());
  });

  it("requires confirmation before rebuilding", async () => {
    const user = userEvent.setup();
    renderPanel();
    await screen.findByText("Available and compatible");
    await user.click(screen.getByRole("button", { name: "Rebuild index" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText(/current embedding records/)).toBeInTheDocument();
    expect(rebuildVectorIndex).not.toHaveBeenCalled();
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(rebuildVectorIndex).not.toHaveBeenCalled();
  });

  it("rebuilds after confirmation and refreshes status", async () => {
    vi.mocked(rebuildVectorIndex).mockResolvedValue({ generation_id: "generation-2", vector_count: 2, rebuilt: true });
    const user = userEvent.setup();
    const { queryClient } = renderPanel();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await screen.findByText("Available and compatible");
    await user.click(screen.getByRole("button", { name: "Rebuild index" }));
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Confirm rebuild" }));
    expect(await screen.findByText("Index rebuilt: 2 vectors.")).toBeInTheDocument();
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: knowledgeQueryKeys.index }));
    expect(rebuildVectorIndex).toHaveBeenCalledTimes(1);
  });

  it("reports rebuild failures without presenting success", async () => {
    vi.mocked(rebuildVectorIndex).mockRejectedValueOnce(new Error("Rebuild failed"));
    const user = userEvent.setup();
    renderPanel();
    await screen.findByText("Available and compatible");
    await user.click(screen.getByRole("button", { name: "Rebuild index" }));
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Confirm rebuild" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Rebuild failed");
    expect(screen.queryByText(/Index rebuilt:/)).not.toBeInTheDocument();
  });

  it.each(["sync", "rebuild"] as const)("prevents duplicate and conflicting actions during %s", async (action) => {
    let resolveOperation!: (result: VectorIndexOperation) => void;
    const pending = new Promise<VectorIndexOperation>((resolve) => { resolveOperation = resolve; });
    vi.mocked(action === "sync" ? syncVectorIndex : rebuildVectorIndex).mockReturnValueOnce(pending);
    const user = userEvent.setup();
    renderPanel();
    await screen.findByText("Available and compatible");
    if (action === "sync") {
      await user.click(screen.getByRole("button", { name: "Sync index" }));
      expect(screen.getByRole("button", { name: "Synchronizing..." })).toBeDisabled();
      expect(screen.getByRole("button", { name: "Rebuild index" })).toBeDisabled();
    } else {
      await user.click(screen.getByRole("button", { name: "Rebuild index" }));
      await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Confirm rebuild" }));
      expect(within(screen.getByRole("dialog")).getByRole("button", { name: "Rebuilding..." })).toBeDisabled();
      expect(screen.getByRole("button", { name: "Sync index", hidden: true })).toBeDisabled();
    }
    expect(action === "sync" ? syncVectorIndex : rebuildVectorIndex).toHaveBeenCalledTimes(1);
    expect(action === "sync" ? rebuildVectorIndex : syncVectorIndex).not.toHaveBeenCalled();
    resolveOperation({ generation_id: "generation-2", vector_count: 2, rebuilt: true });
    expect(await screen.findByText(action === "sync" ? "Index synchronized: 2 vectors." : "Index rebuilt: 2 vectors.")).toBeInTheDocument();
  });

  it("does not claim success for an invalid HTTP-200 operation body", async () => {
    vi.mocked(rebuildVectorIndex).mockResolvedValue({ generation_id: "generation-1", vector_count: 2, rebuilt: false });
    const user = userEvent.setup();
    renderPanel();
    await screen.findByText("Available and compatible");
    await user.click(screen.getByRole("button", { name: "Rebuild index" }));
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Confirm rebuild" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The index operation returned an invalid response.");
    expect(screen.queryByText(/Index rebuilt:/)).not.toBeInTheDocument();
  });

  it("blocks index operations while document mutation is pending", async () => {
    renderPanel(true);
    await screen.findByText("Available and compatible");
    expect(screen.getByRole("button", { name: "Sync index" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Rebuild index" })).toBeDisabled();
  });
});