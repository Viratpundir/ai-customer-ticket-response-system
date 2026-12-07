import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronRight, ExternalLink } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  analyzeRagEvidence,
  type CitationResolutionStatus,
  type EvidenceSourceEntry,
} from "@/features/tickets/rag-evidence-analysis";
import type {
  TicketRAGGenerationResponse,
} from "@/types/api";

function citationStateLabel(status: CitationResolutionStatus): string {
  switch (status) {
    case "mapped": return "Mapped source";
    case "unresolved": return "Unresolved citation";
    case "excluded": return "Maps to excluded source";
    case "ambiguous": return "Ambiguous attribution";
    case "duplicate": return "Duplicate citation ID";
  }
}

function SourceEntry({
  entry,
  index,
  selected,
  expanded,
  onToggleExpanded,
}: {
  entry: EvidenceSourceEntry;
  index: number;
  selected: boolean;
  expanded: boolean;
  onToggleExpanded: (recordId: number) => void;
}) {
  const sourceAnchorId = `rag-evidence-source-${index + 1}`;

  return (
    <article
      aria-current={selected ? "location" : undefined}
      className={`min-w-0 rounded-md border p-3 transition-colors ${selected ? "border-primary bg-accent/50 ring-2 ring-primary" : "bg-surface"}`}
      id={sourceAnchorId}
      tabIndex={-1}
    >
      <div className="flex flex-wrap items-start gap-2">
        {entry.sourceIds.length > 0 ? (
          entry.sourceIds.map((sourceId) => (
            <Badge
              key={sourceId}
              variant={entry.citedSourceIds.includes(sourceId) ? "default" : "neutral"}
            >
              {sourceId}
            </Badge>
          ))
        ) : (
          <Badge variant="neutral">No attribution</Badge>
        )}
        <p className="min-w-0 flex-1 break-words text-sm font-medium">
          {entry.snapshot.document_filename}
        </p>
        <Badge variant={entry.snapshot.included_in_prompt ? "success" : "neutral"}>
          {entry.snapshot.included_in_prompt ? "Included in prompt" : "Not included in prompt"}
        </Badge>
      </div>
      <p className="mt-1 text-xs text-muted-foreground">
        {entry.snapshot.page_number !== null ? `Page ${entry.snapshot.page_number} · ` : ""}
        Chunk {entry.snapshot.chunk_index} · Rank {entry.snapshot.rank} · Similarity score {Number.isFinite(entry.snapshot.similarity_score) ? entry.snapshot.similarity_score.toFixed(3) : "—"}
      </p>
      {entry.inclusionMismatch && (
        <p className="mt-2 text-xs text-warning" role="status">
          Snapshot and attribution disagree about prompt inclusion.
        </p>
      )}
      <button
        aria-controls={`rag-evidence-details-${index + 1}`}
        aria-expanded={expanded}
        className="mt-2 inline-flex min-h-9 items-center gap-1 rounded px-1 text-xs font-medium text-primary hover:underline"
        onClick={() => onToggleExpanded(entry.snapshot.id)}
        type="button"
      >
        {expanded ? <ChevronDown aria-hidden="true" className="size-3.5" /> : <ChevronRight aria-hidden="true" className="size-3.5" />}
        {expanded ? "Hide source details" : "Show source details"}
      </button>
      <dl
        className="mt-2 grid gap-2 border-t pt-3 text-xs sm:grid-cols-2"
        hidden={!expanded}
        id={`rag-evidence-details-${index + 1}`}
      >
          <div>
            <dt className="text-muted-foreground">Prompt inclusion</dt>
            <dd className="mt-0.5 font-medium">
              {entry.snapshot.included_in_prompt ? "Included in prompt" : "Excluded from prompt"}
            </dd>
          </div>
          <div>
            <dt className="text-muted-foreground">Citation attribution</dt>
            <dd className="mt-0.5 font-medium">
              {entry.citedSourceIds.length > 0
                ? `Cited as ${entry.citedSourceIds.join(", ")}`
                : "No matching response citation"}
            </dd>
          </div>
      </dl>
    </article>
  );
}

export function RagEvidenceViewer({
  response,
}: {
  response: TicketRAGGenerationResponse;
}) {
  const analysis = useMemo(() => analyzeRagEvidence(response), [response]);
  const [selectedRecordId, setSelectedRecordId] = useState<number | null>(null);
  const [expandedRecordIds, setExpandedRecordIds] = useState<Set<number>>(() => new Set());

  useEffect(() => {
    if (selectedRecordId === null) return;
    const sourceIndex = response.rag_run.sources.findIndex(
      (snapshot) => snapshot.id === selectedRecordId,
    );
    if (sourceIndex < 0) return;
    const target = document.getElementById(`rag-evidence-source-${sourceIndex + 1}`);
    target?.scrollIntoView?.({ behavior: "smooth", block: "center" });
    target?.focus({ preventScroll: true });
  }, [response.rag_run.sources, selectedRecordId]);

  const anchorByRecordId = useMemo(() => new Map(
    response.rag_run.sources.map((snapshot, index) => [
      snapshot.id,
      `rag-evidence-source-${index + 1}`,
    ]),
  ), [response.rag_run.sources]);

  const navigateToCitation = (recordId: number) => {
    setSelectedRecordId(recordId);
    setExpandedRecordIds((current) => new Set(current).add(recordId));
  };

  const renderSourceGroup = (title: string, entries: EvidenceSourceEntry[]) => (
    <section aria-label={title} className="space-y-2">
      <h4 className="text-xs font-semibold text-muted-foreground">{title}</h4>
      {entries.length === 0 ? (
        <p className="text-sm text-muted-foreground">None returned.</p>
      ) : (
        <ul className="space-y-2">
          {entries.map((entry) => {
            const index = response.rag_run.sources.findIndex(
              (snapshot) => snapshot.id === entry.snapshot.id,
            );
            return (
              <li key={`${entry.snapshot.id}-${index}`}>
                <SourceEntry
                  entry={entry}
                  expanded={expandedRecordIds.has(entry.snapshot.id)}
                  index={index}
                  onToggleExpanded={(recordId) => {
                    setExpandedRecordIds((current) => {
                      const next = new Set(current);
                      if (next.has(recordId)) next.delete(recordId);
                      else next.add(recordId);
                      return next;
                    });
                  }}
                  selected={selectedRecordId === entry.snapshot.id}
                />
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );

  return (
    <div className="space-y-5">
      <section aria-label="Citation references" className="space-y-2">
        <h3 className="text-sm font-semibold">Citations in response</h3>
        {analysis.citations.length === 0 ? (
          <p className="text-sm text-muted-foreground">No source citations were returned.</p>
        ) : (
          <ul className="flex flex-wrap gap-2">
            {analysis.citations.map((citation) => {
              const targetId = citation.targetRecordId;
              const targetAnchor = targetId === undefined ? undefined : anchorByRecordId.get(targetId);
              const canNavigate = citation.status === "mapped" && targetId !== undefined && targetAnchor;
              return (
                <li key={`${citation.citationId}-${citation.occurrence}`}>
                  {canNavigate ? (
                    <button
                      aria-label={`Navigate to citation ${citation.citationId} source`}
                      className="inline-flex min-h-9 items-center gap-1.5 rounded-md border border-primary/30 bg-accent px-3 text-sm font-semibold text-accent-foreground hover:border-primary focus-visible:outline-2 focus-visible:outline-primary"
                      onClick={() => navigateToCitation(targetId)}
                      type="button"
                    >
                      <ExternalLink aria-hidden="true" className="size-3.5" />
                      {citation.citationId}
                    </button>
                  ) : (
                    <Badge variant="warning">
                      {citation.citationId} · {citationStateLabel(citation.status)}
                    </Badge>
                  )}
                </li>
              );
            })}
          </ul>
        )}
        <p className="text-xs text-muted-foreground">
          Citation-to-source mapping is structural; citation presence does not establish factual support.
        </p>
      </section>

      {analysis.warnings.length > 0 && (
        <div className="space-y-2 rounded-md border border-warning/30 bg-warning/5 p-3" role="status" aria-label="Citation and source mapping warnings">
          <p className="text-xs font-semibold text-warning">Source mapping warnings</p>
          <ul className="list-inside list-disc space-y-1 text-xs leading-5 text-muted-foreground">
            {analysis.warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}
          </ul>
        </div>
      )}

      <div className="space-y-5 border-t pt-4">
        {response.rag_run.sources.length === 0 ? (
          <p className="text-sm text-muted-foreground">No evidence source snapshots were returned.</p>
        ) : (
          <>
            {renderSourceGroup("Included in AI context", analysis.includedSources)}
            {renderSourceGroup("Retrieved but excluded", analysis.excludedSources)}
          </>
        )}
      </div>
      <p className="text-xs text-muted-foreground">
        This viewer shows returned source metadata and attribution only; it is not a document preview.
      </p>
    </div>
  );
}
