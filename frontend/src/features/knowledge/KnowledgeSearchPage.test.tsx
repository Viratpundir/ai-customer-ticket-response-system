import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { KnowledgeSearchPage } from "@/features/knowledge/KnowledgeSearchPage";
import { getKnowledgeSearchConfiguration, searchKnowledgeText } from "@/services/knowledge";
import type { TextKnowledgeSearchResponse } from "@/types/api";

vi.mock("@/services/knowledge", () => ({ getKnowledgeSearchConfiguration: vi.fn(), searchKnowledgeText: vi.fn() }));

const configuration = { max_query_chars: 100, default_top_k: 3, max_top_k: 5, similarity_threshold: 0.6 };
const evidence = [{ chunk_id: 1, document_id: 2, document_filename: "synthetic.txt", page_number: 3, chunk_index: 0, chunk_text: "Returned evidence.", rank: 1, similarity_score: 0.71234 }];
const result: TextKnowledgeSearchResponse = {
  assessment: "results_available", relevance_assessed: true, similarity_threshold: 0.6,
  similarity_threshold_met: true, threshold_rejected_count: 0,
  results: evidence, raw_candidates: evidence, accepted_evidence: evidence, evidence_sufficient: true,
};

function renderSearch() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(<QueryClientProvider client={queryClient}><KnowledgeSearchPage /></QueryClientProvider>);
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(getKnowledgeSearchConfiguration).mockResolvedValue(configuration);
  vi.mocked(searchKnowledgeText).mockResolvedValue(result);
});

afterEach(() => cleanup());

describe("knowledge search", () => {
  it("searches only on explicit Enter and displays returned evidence", async () => {
    const user = userEvent.setup();
    renderSearch();
    const input = await screen.findByLabelText("Search knowledge");
    await user.type(input, "VPN issue");
    expect(searchKnowledgeText).not.toHaveBeenCalled();
    await user.type(input, "{enter}");
    expect(await screen.findByText("synthetic.txt")).toBeInTheDocument();
    expect(screen.getByText("Chunk 0 | Page 3 | Similarity 0.712")).toBeInTheDocument();
    expect(screen.getByText("Returned evidence.")).toBeInTheDocument();
    expect(screen.getByText(/Similarity is not confidence or factual correctness/)).toBeInTheDocument();
    expect(screen.getByText(/1 retrieved candidates; 1 passed the relevance filter/)).toBeInTheDocument();
    expect(screen.getByText(/Retrieval gate passed; factual support still requires review/)).toBeInTheDocument();
    expect(searchKnowledgeText).toHaveBeenCalledWith({ query: "VPN issue", top_k: 3 });
  });

  it("distinguishes unassessed relevance from an empty threshold result", async () => {
    vi.mocked(searchKnowledgeText).mockResolvedValue({ ...result, assessment: "insufficient_evidence", relevance_assessed: true, similarity_threshold_met: false, results: [], accepted_evidence: [], evidence_sufficient: false });
    const user = userEvent.setup();
    renderSearch();
    await user.type(await screen.findByLabelText("Search knowledge"), "unrelated");
    await user.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByText("Insufficient evidence")).toBeInTheDocument();
    expect(screen.getByText("No matching chunks were returned.")).toBeInTheDocument();
    expect(screen.getByText(/1 retrieved candidates; 0 passed the relevance filter/)).toBeInTheDocument();
    expect(screen.getByText(/Evidence is insufficient for generation/)).toBeInTheDocument();
    expect(screen.queryByText("Returned evidence.")).not.toBeInTheDocument();
  });

  it("labels results unassessed when no threshold is configured", async () => {
    vi.mocked(searchKnowledgeText).mockResolvedValue({ ...result, abstention_reason: "threshold_not_configured", relevance_assessed: false, similarity_threshold: null, similarity_threshold_met: null, accepted_evidence: [], evidence_sufficient: false });
    const user = userEvent.setup();
    renderSearch();
    await user.type(await screen.findByLabelText("Search knowledge"), "VPN");
    await user.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByText(/Relevance is unassessed because no similarity threshold/)).toBeInTheDocument();
    expect(screen.getByText(/Evidence is insufficient for generation/)).toBeInTheDocument();
    expect(screen.getByText("Returned evidence.")).toBeInTheDocument();
  });

  it("reports unassessed empty index results without claiming the threshold is missing", async () => {
    vi.mocked(searchKnowledgeText).mockResolvedValue({ ...result, assessment: "no_indexed_knowledge", relevance_assessed: false, similarity_threshold: 0.6, similarity_threshold_met: null, results: [] });
    const user = userEvent.setup();
    renderSearch();
    await user.type(await screen.findByLabelText("Search knowledge"), "VPN");
    await user.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByText(/Relevance was not assessed for these results/)).toBeInTheDocument();
  });

  it("does not blame an unset threshold when the backend reports an empty index", async () => {
    vi.mocked(searchKnowledgeText).mockResolvedValue({ ...result, abstention_reason: "no_indexed_knowledge", assessment: "no_indexed_knowledge", relevance_assessed: false, similarity_threshold: null, results: [], raw_candidates: [], accepted_evidence: [], evidence_sufficient: false });
    const user = userEvent.setup();
    renderSearch();
    await user.type(await screen.findByLabelText("Search knowledge"), "VPN");
    await user.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByText(/No indexed knowledge was available/)).toBeInTheDocument();
    expect(screen.queryByText(/no similarity threshold is configured/)).not.toBeInTheDocument();
  });

  it("retries a failed search and can clear the results", async () => {
    vi.mocked(searchKnowledgeText).mockRejectedValueOnce(new Error("Offline")).mockResolvedValue(result);
    const user = userEvent.setup();
    renderSearch();
    await user.type(await screen.findByLabelText("Search knowledge"), "VPN");
    await user.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByText("Search failed: Offline")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry search" }));
    expect(await screen.findByText("synthetic.txt")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.queryByText("synthetic.txt")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Search knowledge")).toHaveValue("");
  });

  it("validates top-K against the returned backend maximum", async () => {
    const user = userEvent.setup();
    renderSearch();
    await user.type(await screen.findByLabelText("Search knowledge"), "VPN");
    const limit = screen.getByLabelText("Results");
    await user.clear(limit);
    await user.type(limit, "6");
    expect(screen.getByText("Choose a result count from 1 to 5.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Search" })).toBeDisabled();
    expect(searchKnowledgeText).not.toHaveBeenCalled();
  });

  it("prevents duplicate submissions while pending", async () => {
    let resolve!: (value: TextKnowledgeSearchResponse) => void;
    vi.mocked(searchKnowledgeText).mockReturnValueOnce(new Promise((done) => { resolve = done; }));
    const user = userEvent.setup();
    renderSearch();
    await user.type(await screen.findByLabelText("Search knowledge"), "VPN");
    await user.click(screen.getByRole("button", { name: "Search" }));
    const pending = screen.getByRole("button", { name: "Searching..." });
    expect(pending).toBeDisabled();
    await user.click(pending);
    expect(searchKnowledgeText).toHaveBeenCalledTimes(1);
    resolve(result);
    expect(await screen.findByText("synthetic.txt")).toBeInTheDocument();
  });

  it("retries unavailable search settings", async () => {
    vi.mocked(getKnowledgeSearchConfiguration).mockRejectedValueOnce(new Error("Offline")).mockResolvedValue(configuration);
    const user = userEvent.setup();
    renderSearch();
    expect(await screen.findByText("Search settings unavailable: Offline")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry settings" }));
    await waitFor(() => expect(screen.getByLabelText("Search knowledge")).toBeInTheDocument());
  });
});