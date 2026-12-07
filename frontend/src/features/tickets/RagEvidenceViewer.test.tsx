import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it } from "vitest";
import {
  RagEvidenceViewer,
} from "@/features/tickets/RagEvidenceViewer";
import { analyzeRagEvidence } from "@/features/tickets/rag-evidence-analysis";
import type {
  TicketRAGGenerationResponse,
  TicketRAGSourceSnapshot,
} from "@/types/api";

function makeSnapshot(
  id: number,
  overrides: Partial<TicketRAGSourceSnapshot> = {},
): TicketRAGSourceSnapshot {
  return {
    id,
    rag_run_id: 90,
    chunk_id: 800 + id,
    document_id: 100 + id,
    document_filename: `guide-${id}.md`,
    page_number: 4,
    chunk_index: id - 1,
    rank: id,
    similarity_score: 0.73421,
    included_in_prompt: true,
    created_at: "2026-12-01T10:00:00Z",
    ...overrides,
  };
}

function makeResponse(
  overrides: Partial<TicketRAGGenerationResponse> = {},
): TicketRAGGenerationResponse {
  return {
    rag_run: {
      id: 90,
      ticket_id: 5,
      top_k: 5,
      retrieval_threshold: null,
      retrieval_sufficient: true,
      human_investigation_recommended: false,
      status: "completed",
      embedding_duration_ms: 4,
      retrieval_duration_ms: 9,
      generation_duration_ms: 22,
      total_duration_ms: 35,
      created_at: "2026-12-01T10:00:00Z",
      completed_at: "2026-12-01T10:00:01Z",
      sources: [makeSnapshot(1)],
    },
    generated_response: "Please follow the returned support guidance.",
    retrieval_assessment: "results_available",
    evidence_assessment: "available_for_review",
    source_references: ["S1"],
    source_attributions: [
      { source_id: "S1", source_record_id: 1, included_in_prompt: true },
    ],
    ...overrides,
  };
}

afterEach(() => cleanup());

describe("RagEvidenceViewer", () => {
  it("does not treat uncited excluded candidates as citation failures during abstention", () => {
    const response = makeResponse({
      source_references: [],
      source_attributions: [{ source_id: "S1", source_record_id: 1, included_in_prompt: false }],
      rag_run: { ...makeResponse().rag_run, status: "insufficient_evidence", retrieval_sufficient: false, sources: [makeSnapshot(1, { included_in_prompt: false })] },
    });
    render(<RagEvidenceViewer response={response} />);
    expect(screen.getByText("No source citations were returned.")).toBeInTheDocument();
    expect(screen.queryByRole("status", { name: "Citation and source mapping warnings" })).not.toBeInTheDocument();
  });
  it("groups sources by backend prompt-inclusion status", () => {
    const response = makeResponse({
      rag_run: {
        ...makeResponse().rag_run,
        sources: [
          makeSnapshot(1, { included_in_prompt: true, document_filename: "included.md" }),
          makeSnapshot(2, { included_in_prompt: false, document_filename: "excluded.txt" }),
        ],
      },
      source_attributions: [
        { source_id: "S1", source_record_id: 1, included_in_prompt: true },
        { source_id: "S2", source_record_id: 2, included_in_prompt: false },
      ],
      source_references: ["S1"],
    });

    render(<RagEvidenceViewer response={response} />);

    const included = screen.getByRole("region", { name: "Included in AI context" });
    const excluded = screen.getByRole("region", { name: "Retrieved but excluded" });
    expect(within(included).getByText("included.md")).toBeInTheDocument();
    expect(within(excluded).getByText("excluded.txt")).toBeInTheDocument();
  });

  it("maps one citation to the snapshot named by source_record_id", () => {
    const analysis = analyzeRagEvidence(makeResponse());

    expect(analysis.citations).toEqual([
      { citationId: "S1", occurrence: 1, status: "mapped", targetRecordId: 1 },
    ]);
    expect(analysis.includedSources[0]?.citedSourceIds).toEqual(["S1"]);
  });

  it("allows multiple citation IDs to navigate to the same snapshot", async () => {
    const response = makeResponse({
      source_references: ["S1", "S2"],
      source_attributions: [
        { source_id: "S1", source_record_id: 1, included_in_prompt: true },
        { source_id: "S2", source_record_id: 1, included_in_prompt: true },
      ],
    });
    const user = userEvent.setup();
    render(<RagEvidenceViewer response={response} />);

    await user.click(screen.getByRole("button", { name: "Navigate to citation S2 source" }));

    const source = screen.getByText("guide-1.md").closest("article");
    expect(source).toHaveAttribute("aria-current", "location");
    expect(source).toHaveClass("ring-2");
    expect(screen.getAllByText("S1").length).toBeGreaterThan(0);
    expect(screen.getAllByText("S2").length).toBeGreaterThan(0);
  });

  it("keeps citations without attribution unresolved rather than assigning a source", () => {
    const response = makeResponse({ source_references: ["S99"], source_attributions: [] });
    const analysis = analyzeRagEvidence(response);

    expect(analysis.citations[0]?.status).toBe("unresolved");
    expect(analysis.citations[0]?.targetRecordId).toBeUndefined();
    expect(analysis.warnings).toContain("Citation S99 has no matching source snapshot attribution.");

    render(<RagEvidenceViewer response={response} />);
    expect(screen.getByText("S99 · Unresolved citation")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Navigate to citation S99 source" })).not.toBeInTheDocument();
  });

  it("reports attribution records with no displayed response citation and snapshots without attribution", () => {
    const response = makeResponse({
      source_references: [],
      source_attributions: [
        { source_id: "S4", source_record_id: 1, included_in_prompt: true },
      ],
      rag_run: {
        ...makeResponse().rag_run,
        sources: [makeSnapshot(1), makeSnapshot(2)],
      },
    });
    const analysis = analyzeRagEvidence(response);

    expect(analysis.warnings.some((warning) => warning.includes("no corresponding response citation"))).toBe(false);
    expect(analysis.warnings).toContain("1 source snapshot(s) have no attribution record.");

    render(<RagEvidenceViewer response={response} />);
    expect(screen.getByText("No source citations were returned.")).toBeInTheDocument();
    expect(screen.getByText("Source mapping warnings")).toBeInTheDocument();
  });

  it("marks repeated citation IDs as duplicate and does not navigate them", () => {
    const response = makeResponse({ source_references: ["S1", "S1"] });
    const analysis = analyzeRagEvidence(response);

    expect(analysis.citations.map((citation) => citation.status)).toEqual([
      "duplicate",
      "duplicate",
    ]);
    expect(analysis.warnings).toContain("Duplicate citation IDs returned: S1.");

    render(<RagEvidenceViewer response={response} />);
    expect(screen.getAllByText("S1 · Duplicate citation ID")).toHaveLength(2);
    expect(screen.queryByRole("button", { name: "Navigate to citation S1 source" })).not.toBeInTheDocument();
  });

  it("marks a citation mapped to multiple snapshots as ambiguous", () => {
    const response = makeResponse({
      source_references: ["S1"],
      source_attributions: [
        { source_id: "S1", source_record_id: 1, included_in_prompt: true },
        { source_id: "S1", source_record_id: 2, included_in_prompt: true },
      ],
      rag_run: {
        ...makeResponse().rag_run,
        sources: [makeSnapshot(1), makeSnapshot(2)],
      },
    });
    const analysis = analyzeRagEvidence(response);

    expect(analysis.citations[0]?.status).toBe("ambiguous");
    expect(analysis.citations[0]?.targetRecordId).toBeUndefined();
    expect(analysis.warnings).toContain("Citation S1 maps ambiguously; no source was selected.");

    render(<RagEvidenceViewer response={response} />);
    expect(screen.getByText("S1 · Ambiguous attribution")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Navigate to citation S1 source" })).not.toBeInTheDocument();
  });

  it("reports duplicate attribution records without silently choosing one", () => {
    const response = makeResponse({
      source_attributions: [
        { source_id: "S1", source_record_id: 1, included_in_prompt: true },
        { source_id: "S1", source_record_id: 1, included_in_prompt: true },
      ],
    });
    const analysis = analyzeRagEvidence(response);

    expect(analysis.citations[0]?.status).toBe("ambiguous");
    expect(analysis.citations[0]?.targetRecordId).toBeUndefined();
  });

  it("handles missing optional page metadata without inventing a page", () => {
    const response = makeResponse({
      rag_run: {
        ...makeResponse().rag_run,
        sources: [makeSnapshot(1, { page_number: null })],
      },
    });

    render(<RagEvidenceViewer response={response} />);

    expect(screen.getByText(/Chunk 0 · Rank 1 · Similarity score 0.734/)).toBeInTheDocument();
    expect(screen.queryByText(/Page /)).not.toBeInTheDocument();
  });

  it("shows an empty state when the response has no citations or snapshots", () => {
    const response = makeResponse({
      source_references: [],
      source_attributions: [],
      rag_run: { ...makeResponse().rag_run, sources: [] },
    });

    render(<RagEvidenceViewer response={response} />);

    expect(screen.getByText("No source citations were returned.")).toBeInTheDocument();
    expect(screen.getByText("No evidence source snapshots were returned.")).toBeInTheDocument();
  });

  it("expands source details with accessible state and navigates to/highlights the matching source", async () => {
    const user = userEvent.setup();
    render(<RagEvidenceViewer response={makeResponse()} />);

    const reference = screen.getByRole("button", { name: "Navigate to citation S1 source" });
    await user.click(reference);
    const source = screen.getByText("guide-1.md").closest("article");
    expect(source).toHaveAttribute("aria-current", "location");
    expect(source).toHaveClass("ring-2");

    const detailsButton = within(source as HTMLElement).getByRole("button", { name: "Hide source details" });
    expect(detailsButton).toHaveAttribute("aria-expanded", "true");
    expect(within(source as HTMLElement).getByText("Prompt inclusion")).toBeInTheDocument();
    expect(within(source as HTMLElement).getAllByText("Included in prompt").length).toBeGreaterThan(0);
    await user.click(detailsButton);
    expect(within(source as HTMLElement).getByRole("button", { name: "Show source details" })).toHaveAttribute("aria-expanded", "false");
  });
});
