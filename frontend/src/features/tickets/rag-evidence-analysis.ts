import type {
  TicketRAGGenerationResponse,
  TicketRAGSourceAttribution,
  TicketRAGSourceSnapshot,
} from "@/types/api";

export type CitationResolutionStatus =
  | "mapped"
  | "unresolved"
  | "excluded"
  | "ambiguous"
  | "duplicate";

export interface CitationResolution {
  citationId: string;
  occurrence: number;
  status: CitationResolutionStatus;
  targetRecordId?: number;
}

export interface EvidenceSourceEntry {
  snapshot: TicketRAGSourceSnapshot;
  attributions: TicketRAGSourceAttribution[];
  sourceIds: string[];
  citedSourceIds: string[];
  inclusionMismatch: boolean;
}

export interface RagEvidenceAnalysis {
  citations: CitationResolution[];
  includedSources: EvidenceSourceEntry[];
  excludedSources: EvidenceSourceEntry[];
  warnings: string[];
}

export function analyzeRagEvidence(
  response: TicketRAGGenerationResponse,
): RagEvidenceAnalysis {
  const snapshotsByRecordId = new Map<number, TicketRAGSourceSnapshot[]>();
  for (const snapshot of response.rag_run.sources) {
    const group = snapshotsByRecordId.get(snapshot.id) ?? [];
    group.push(snapshot);
    snapshotsByRecordId.set(snapshot.id, group);
  }

  const attributionsBySourceId = new Map<string, TicketRAGSourceAttribution[]>();
  const attributionsByRecordId = new Map<number, TicketRAGSourceAttribution[]>();
  const attributionPairCounts = new Map<string, number>();
  for (const attribution of response.source_attributions) {
    const sourceGroup = attributionsBySourceId.get(attribution.source_id) ?? [];
    sourceGroup.push(attribution);
    attributionsBySourceId.set(attribution.source_id, sourceGroup);

    const recordGroup = attributionsByRecordId.get(attribution.source_record_id) ?? [];
    recordGroup.push(attribution);
    attributionsByRecordId.set(attribution.source_record_id, recordGroup);

    const pair = `${attribution.source_id}:${attribution.source_record_id}`;
    attributionPairCounts.set(pair, (attributionPairCounts.get(pair) ?? 0) + 1);
  }

  const citationCounts = new Map<string, number>();
  for (const citationId of response.source_references) {
    citationCounts.set(citationId, (citationCounts.get(citationId) ?? 0) + 1);
  }

  const citations = response.source_references.map((citationId, index) => {
    const attributions = attributionsBySourceId.get(citationId) ?? [];
    let status: CitationResolutionStatus = "mapped";
    let targetRecordId: number | undefined;

    if ((citationCounts.get(citationId) ?? 0) > 1) {
      status = "duplicate";
    } else if (attributions.length === 0) {
      status = "unresolved";
    } else if (attributions.length !== 1) {
      status = "ambiguous";
    } else {
      const attribution = attributions[0];
      if (!attribution) {
        status = "unresolved";
      } else {
        const snapshotMatches = snapshotsByRecordId.get(attribution.source_record_id) ?? [];
        const snapshot = snapshotMatches[0];
        const pair = `${citationId}:${attribution.source_record_id}`;
        if ((attributionPairCounts.get(pair) ?? 0) > 1 || snapshotMatches.length > 1) {
          status = "ambiguous";
        } else if (!snapshot) {
          status = "unresolved";
        } else if (attribution.included_in_prompt !== snapshot.included_in_prompt) {
          status = "ambiguous";
        } else if (!attribution.included_in_prompt || !snapshot.included_in_prompt) {
          status = "excluded";
        } else {
          targetRecordId = attribution.source_record_id;
        }
      }
    }

    return { citationId, occurrence: index + 1, status, targetRecordId };
  });

  const citedIds = new Set(response.source_references);
  const sourceEntries = response.rag_run.sources.map((snapshot) => {
    const attributions = attributionsByRecordId.get(snapshot.id) ?? [];
    const sourceIds = [...new Set(attributions.map((attribution) => attribution.source_id))];
    const citedSourceIds = sourceIds.filter((sourceId) =>
      citations.some(
        (citation) =>
          citation.citationId === sourceId &&
          citation.status === "mapped" &&
          citation.targetRecordId === snapshot.id,
      ),
    );
    return {
      snapshot,
      attributions,
      sourceIds,
      citedSourceIds,
      inclusionMismatch: attributions.some(
        (attribution) => attribution.included_in_prompt !== snapshot.included_in_prompt,
      ),
    };
  });

  const warnings: string[] = [];
  const duplicateCitationIds = [...citationCounts]
    .filter(([, count]) => count > 1)
    .map(([sourceId]) => sourceId);
  if (duplicateCitationIds.length > 0) {
    warnings.push(`Duplicate citation IDs returned: ${duplicateCitationIds.join(", ")}.`);
  }
  for (const citationId of [...new Set(citations.map((citation) => citation.citationId))]) {
    const matching = citations.filter((citation) => citation.citationId === citationId);
    if (matching.some((citation) => citation.status === "ambiguous")) {
      warnings.push(`Citation ${citationId} maps ambiguously; no source was selected.`);
    } else if (matching.some((citation) => citation.status === "unresolved")) {
      warnings.push(`Citation ${citationId} has no matching source snapshot attribution.`);
    } else if (matching.some((citation) => citation.status === "excluded")) {
      warnings.push(`Citation ${citationId} maps to a source excluded from the prompt.`);
    }
  }

  const missingSnapshotAttributions = response.source_attributions.filter(
    (attribution) => !snapshotsByRecordId.has(attribution.source_record_id),
  ).length;
  if (missingSnapshotAttributions > 0) {
    warnings.push(`${missingSnapshotAttributions} attribution record(s) have no matching source snapshot.`);
  }
  const unreferencedAttributions = response.source_attributions.filter(
    (attribution) => !citedIds.has(attribution.source_id),
  ).length;
  if (unreferencedAttributions > 0) {
    warnings.push(`${unreferencedAttributions} attribution record(s) have no corresponding response citation.`);
  }
  const unattributedSnapshots = response.rag_run.sources.filter(
    (snapshot) => !attributionsByRecordId.has(snapshot.id),
  ).length;
  if (unattributedSnapshots > 0) {
    warnings.push(`${unattributedSnapshots} source snapshot(s) have no attribution record.`);
  }
  const inclusionMismatches = sourceEntries.filter((entry) => entry.inclusionMismatch).length;
  if (inclusionMismatches > 0) {
    warnings.push(`${inclusionMismatches} source snapshot(s) conflict with attribution inclusion state.`);
  }

  return {
    citations,
    includedSources: sourceEntries.filter((entry) => entry.snapshot.included_in_prompt),
    excludedSources: sourceEntries.filter((entry) => !entry.snapshot.included_in_prompt),
    warnings,
  };
}
