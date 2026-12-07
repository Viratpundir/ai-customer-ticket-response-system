import { useMutation, useQuery } from "@tanstack/react-query";
import { FileText, RefreshCw, Search, X } from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { safeKnowledgeError } from "@/features/knowledge/knowledge-errors";
import { knowledgeQueryKeys } from "@/features/knowledge/query-keys";
import { getKnowledgeSearchConfiguration, searchKnowledgeText } from "@/services/knowledge";
import type { RAGRetrievalAssessment, TextKnowledgeSearchRequest } from "@/types/api";
import { abstentionMessage } from "@/lib/rag-messages";

const assessmentLabels: Record<RAGRetrievalAssessment, string> = {
  no_indexed_knowledge: "No indexed knowledge",
  no_eligible_chunks: "No eligible chunks",
  insufficient_evidence: "Insufficient evidence",
  partial: "Partial results",
  results_available: "Results available",
};

export function KnowledgeSearchPage() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState<string | null>(null);
  const [lastRequest, setLastRequest] = useState<TextKnowledgeSearchRequest | null>(null);
  const configuration = useQuery({
    queryKey: knowledgeQueryKeys.searchConfiguration,
    queryFn: ({ signal }) => getKnowledgeSearchConfiguration(signal),
    staleTime: 60_000,
    retry: false,
  });
  const search = useMutation({ mutationFn: (request: TextKnowledgeSearchRequest) => searchKnowledgeText(request) });
  const limitValue = topK ?? (configuration.data ? String(configuration.data.default_top_k) : "");
  const limit = Number(limitValue);
  const validLimit = Boolean(configuration.data) && Number.isInteger(limit) && limit >= 1 && limit <= (configuration.data?.max_top_k ?? 0);
  const validQuery = query.trim().length > 0 && query.trim().length <= (configuration.data?.max_query_chars ?? 0);

  const submit = () => {
    if (!validQuery || !validLimit || search.isPending) return;
    const request = { query: query.trim(), top_k: limit };
    setLastRequest(request);
    search.mutate(request);
  };

  return (
    <div className="space-y-7">
      <header className="space-y-2"><p className="text-xs font-bold tracking-widest text-primary">KNOWLEDGE</p><h1 className="text-2xl font-bold sm:text-[30px]">Knowledge search</h1></header>
      <Card className="p-5 sm:p-6">
        {configuration.isPending ? <p aria-busy="true" className="text-sm text-muted-foreground" role="status">Loading search settings...</p>
          : configuration.isError ? <div className="space-y-3" role="alert"><p className="text-sm text-danger">Search settings unavailable: {safeKnowledgeError(configuration.error.message)}</p><Button onClick={() => void configuration.refetch()} variant="outline"><RefreshCw aria-hidden="true" />Retry settings</Button></div>
            : configuration.data && <form className="space-y-4" onSubmit={(event) => { event.preventDefault(); submit(); }}>
              <div className="space-y-2"><Label htmlFor="knowledge-query">Search knowledge</Label><Input id="knowledge-query" maxLength={configuration.data.max_query_chars} onChange={(event) => setQuery(event.currentTarget.value)} placeholder="Describe a support question" value={query} /></div>
              <div className="flex flex-wrap items-end gap-3"><div className="w-32 space-y-2"><Label htmlFor="knowledge-top-k">Results</Label><Input id="knowledge-top-k" max={configuration.data.max_top_k} min={1} onChange={(event) => setTopK(event.currentTarget.value)} type="number" value={limitValue} /></div><Button disabled={!validQuery || !validLimit || search.isPending} type="submit"><Search aria-hidden="true" />{search.isPending ? "Searching..." : "Search"}</Button><Button disabled={search.isPending || (!query && !search.data && !search.error)} onClick={() => { setQuery(""); setTopK(null); setLastRequest(null); search.reset(); }} type="button" variant="outline"><X aria-hidden="true" />Clear</Button></div>
              {!validLimit && <p className="text-xs text-danger" role="alert">Choose a result count from 1 to {configuration.data.max_top_k}.</p>}
            </form>}
      </Card>
      {search.isPending && <p aria-busy="true" className="text-sm text-muted-foreground" role="status">Searching local knowledge...</p>}
      {search.isError && <div className="space-y-2 rounded-md border border-danger/30 bg-danger/5 p-4" role="alert"><p className="text-sm text-danger">Search failed: {safeKnowledgeError(search.error.message)}</p>{lastRequest && <Button onClick={() => search.mutate(lastRequest)} size="sm" variant="outline">Retry search</Button>}</div>}
      {search.data && !search.isPending && <section aria-label="Search results" className="space-y-4">
        <div className="flex flex-wrap items-center gap-2"><h2 className="text-sm font-semibold">Search results</h2><Badge variant={search.data.assessment === "results_available" ? "default" : "warning"}>{assessmentLabels[search.data.assessment]}</Badge><span className="text-xs text-muted-foreground">{search.data.results.length} returned</span></div>
        <p className="text-xs leading-5 text-muted-foreground">{abstentionMessage(search.data.abstention_reason) ?? (search.data.relevance_assessed ? `Configured similarity threshold: ${search.data.similarity_threshold}.` : "Relevance was not assessed for these results.")} Similarity is not confidence or factual correctness.</p>
        <p className="text-xs leading-5 text-muted-foreground">
          {search.data.raw_candidates.length} retrieved candidates; {search.data.accepted_evidence.length} passed the relevance filter.{" "}
          {search.data.evidence_sufficient
            ? "Retrieval gate passed; factual support still requires review."
            : "Evidence is insufficient for generation. Clarification or human review is required."}
        </p>
        {search.data.results.length === 0 ? <p className="border-y py-6 text-sm text-muted-foreground">No matching chunks were returned.</p> : <ul className="divide-y border-y">{search.data.results.map((result) => <li className="space-y-2 py-4" key={`${result.document_id}-${result.chunk_id}`}>
          <div className="flex flex-wrap items-center gap-2"><FileText aria-hidden="true" className="size-4 shrink-0 text-muted-foreground" /><p className="min-w-0 break-words text-sm font-semibold">{result.document_filename}</p><Badge variant="neutral">Rank {result.rank}</Badge></div>
          <p className="text-xs text-muted-foreground">Chunk {result.chunk_index}{result.page_number !== null ? ` | Page ${result.page_number}` : ""} | Similarity {result.similarity_score.toFixed(3)}</p>
          <p className="max-h-48 overflow-y-auto whitespace-pre-wrap break-words text-sm leading-6">{result.chunk_text}</p>
        </li>)}</ul>}
      </section>}
    </div>
  );
}