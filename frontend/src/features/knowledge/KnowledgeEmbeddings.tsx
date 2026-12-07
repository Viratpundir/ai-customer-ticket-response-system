import { useIsMutating, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, RefreshCw } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { safeKnowledgeError } from "@/features/knowledge/knowledge-errors";
import { knowledgeQueryKeys } from "@/features/knowledge/query-keys";
import { ApiError } from "@/services/api";
import { embedKnowledgeDocument, getDocumentEmbeddingRuns, getDocumentEmbeddings } from "@/services/knowledge";
import type { DocumentProcessingStatus } from "@/types/api";

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Unavailable" : new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

export function KnowledgeEmbeddings({
  documentId,
  documentStatus,
  chunksReady,
  chunkCount,
  isProcessing,
  isDeleting,
}: {
  documentId: number;
  documentStatus: DocumentProcessingStatus;
  chunksReady: boolean;
  chunkCount: number;
  isProcessing: boolean;
  isDeleting: boolean;
}) {
  const queryClient = useQueryClient();
  const [message, setMessage] = useState<{ type: "success" | "error"; text: string } | null>(null);
  const embeddingCount = useIsMutating({ mutationKey: knowledgeQueryKeys.embedding(documentId) });
  const outcome = useQuery({
    queryKey: knowledgeQueryKeys.embeddingOutcome(documentId),
    queryFn: () => false,
    enabled: false,
    initialData: false,
    staleTime: Infinity,
  });
  const embeddings = useQuery({
    queryKey: knowledgeQueryKeys.embeddings(documentId),
    queryFn: ({ signal }) => getDocumentEmbeddings(documentId, signal),
    staleTime: 20_000,
    retry: false,
  });
  const runs = useQuery({
    queryKey: knowledgeQueryKeys.embeddingRuns(documentId),
    queryFn: ({ signal }) => getDocumentEmbeddingRuns(documentId, signal),
    staleTime: 20_000,
    retry: false,
  });
  const generation = useMutation({
    mutationKey: knowledgeQueryKeys.embedding(documentId),
    mutationFn: () => embedKnowledgeDocument(documentId),
    onMutate: () => setMessage(null),
    onSuccess: (run) => {
      if (run.status === "completed") {
        const text = `Embedding run completed: ${run.chunks_processed} of ${run.chunks_total} chunks processed.`;
        setMessage({ type: "success", text });
        toast.success(text);
      } else {
        const text = run.error_message ? safeKnowledgeError(run.error_message) : `Embedding run status: ${run.status}.`;
        setMessage({ type: "error", text });
        toast.error("Embedding generation did not complete.");
      }
    },
    onError: (error) => {
      const text = error instanceof ApiError && error.status === 404
        ? "This document no longer exists."
        : safeKnowledgeError(error.message);
      setMessage({ type: "error", text });
      queryClient.setQueryData(knowledgeQueryKeys.embeddingOutcome(documentId), true);
      toast.error("Embedding request failed. Refresh to check its outcome.");
    },
    onSettled: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.detail(documentId) }),
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.embeddings(documentId) }),
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.embeddingRuns(documentId) }),
      ]);
    },
  });
  const isEmbedding = embeddingCount > 0;
  const runInProgress = runs.data?.some((run) => run.status === "processing") ?? false;
  const canGenerate = documentStatus === "processed" && chunksReady && chunkCount > 0 &&
    !isProcessing && !isDeleting && !isEmbedding && !runInProgress && !outcome.data &&
    !embeddings.isPending && !embeddings.isFetching && !embeddings.isError &&
    !runs.isPending && !runs.isFetching && !runs.isError;
  const current = embeddings.data?.embeddings.filter((embedding) => embedding.is_current) ?? [];
  const historical = embeddings.data?.embeddings.filter((embedding) => !embedding.is_current) ?? [];
  const refreshRuns = () => {
    void runs.refetch().then((result) => {
      if (!result.isError) queryClient.setQueryData(knowledgeQueryKeys.embeddingOutcome(documentId), false);
    });
  };

  return (
    <section aria-label="Document embeddings" className="space-y-4 border-t pt-4">
      <div className="flex items-center gap-2"><Database aria-hidden="true" className="size-4 text-muted-foreground" /><h3 className="text-sm font-semibold">Embeddings</h3></div>
      <Button disabled={!canGenerate} onClick={() => generation.mutate()} type="button" variant="outline">
        <Database aria-hidden="true" />{isEmbedding ? "Generating embeddings..." : "Generate embeddings"}
      </Button>
      {isEmbedding && <p aria-live="polite" className="text-xs text-muted-foreground" role="status">Generating embeddings...</p>}
      {!isEmbedding && (documentStatus !== "processed" || (chunksReady && chunkCount === 0)) && <p className="text-xs text-muted-foreground">A processed document with chunks is required.</p>}
      {runInProgress && !isEmbedding && <p className="text-xs text-muted-foreground">An embedding run is marked processing. Refresh run history to check its status.</p>}
      {outcome.data && !isEmbedding && <p className="text-xs text-warning">The last request may still have completed. Refresh run history before retrying.</p>}
      {message && <p className={`break-words text-xs ${message.type === "error" ? "text-danger" : "text-success"}`} role={message.type === "error" ? "alert" : "status"}>{message.text}</p>}

      <div className="space-y-2">
        <div className="flex items-center justify-between gap-2"><h4 className="text-xs font-semibold">Embedding versions</h4><Button aria-label="Refresh embeddings" disabled={embeddings.isFetching || isEmbedding} onClick={() => void embeddings.refetch()} size="icon" title="Refresh embeddings" variant="ghost"><RefreshCw aria-hidden="true" className={embeddings.isFetching ? "motion-safe:animate-spin" : ""} /></Button></div>
        {embeddings.isPending ? <p aria-busy="true" className="text-sm text-muted-foreground" role="status">Loading embeddings...</p>
          : embeddings.isError ? <div className="space-y-2" role="alert"><p className="text-sm text-danger">Embedding information is unavailable.</p><Button onClick={() => void embeddings.refetch()} size="sm" variant="outline">Retry embeddings</Button></div>
            : embeddings.data?.embeddings.length ? <>
              <p className="text-xs text-muted-foreground">Current: {current.length} | Historical versions: {historical.length}</p>
              <ul className="space-y-2">{embeddings.data.embeddings.map((embedding) => <li className="min-w-0 border-l-2 border-border pl-3 text-xs" key={embedding.version_id}>
                <div className="flex flex-wrap items-center gap-2"><span className="font-semibold">Chunk {embedding.chunk_id} | Version {embedding.version_number}</span><Badge variant={embedding.is_current ? "success" : "neutral"}>{embedding.is_current ? "Current" : "Historical"}</Badge></div>
                <p className="mt-1 break-words">{embedding.model_name} | {embedding.model_revision} | {embedding.dimension} dimensions</p>
                <p className="mt-1 break-all text-muted-foreground">Configuration: {embedding.config_fingerprint}</p>
                <p className="mt-1 text-muted-foreground">Created: {formatDate(embedding.created_at)}</p>
              </li>)}</ul>
            </> : <p className="text-sm text-muted-foreground">No embedding versions returned.</p>}
      </div>

      <div className="space-y-2 border-t pt-3">
        <div className="flex items-center justify-between gap-2"><h4 className="text-xs font-semibold">Embedding runs</h4><Button aria-label="Refresh embedding runs" disabled={runs.isFetching || isEmbedding} onClick={refreshRuns} size="icon" title="Refresh embedding runs" variant="ghost"><RefreshCw aria-hidden="true" className={runs.isFetching ? "motion-safe:animate-spin" : ""} /></Button></div>
        {runs.isPending ? <p aria-busy="true" className="text-sm text-muted-foreground" role="status">Loading embedding runs...</p>
          : runs.isError ? <div className="space-y-2" role="alert"><p className="text-sm text-danger">Embedding run history is unavailable.</p><Button onClick={refreshRuns} size="sm" variant="outline">Retry embedding runs</Button></div>
            : runs.data?.length ? <details className="rounded-md border bg-surface-muted/30"><summary className="cursor-pointer px-3 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-primary">Run history ({runs.data.length})</summary><ul className="divide-y border-t">{runs.data.map((run) => <li className="space-y-1 px-3 py-3 text-xs" key={run.id}>
              <div className="flex flex-wrap items-center gap-2"><span className="font-semibold">Run {run.id}</span><Badge variant={run.status === "completed" ? "success" : run.status === "failed" ? "danger" : "default"}>{run.status}</Badge></div>
              <p className="break-words">{run.model_name} | {run.model_revision} | {run.dimension} dimensions</p>
              <p>Processed chunks: {run.chunks_processed} / {run.chunks_total} | Batch size: {run.batch_size}</p>
              <p className="break-all text-muted-foreground">Configuration: {run.config_fingerprint}</p>
              <p className="text-muted-foreground">Started: {formatDate(run.started_at)}</p>
              {run.completed_at && <p className="text-muted-foreground">Completed: {formatDate(run.completed_at)}</p>}
              {run.error_message && <p className="break-words text-danger" role="alert">{safeKnowledgeError(run.error_message)}</p>}
            </li>)}</ul></details> : <p className="text-sm text-muted-foreground">No embedding runs returned.</p>}
      </div>
    </section>
  );
}