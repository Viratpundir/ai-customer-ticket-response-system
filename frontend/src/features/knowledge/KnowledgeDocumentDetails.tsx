import { useIsMutating, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FileText, RefreshCw, X } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { KnowledgeEmbeddings } from "@/features/knowledge/KnowledgeEmbeddings";
import { safeKnowledgeError } from "@/features/knowledge/knowledge-errors";
import { knowledgeQueryKeys } from "@/features/knowledge/query-keys";
import { ApiError } from "@/services/api";
import { getDocumentChunks, getKnowledgeDocument, processKnowledgeDocument } from "@/services/knowledge";

function formatDate(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Unavailable" : new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

export function KnowledgeDocumentDetails({
  documentId,
  isDeleting,
  onClose,
}: {
  documentId: number;
  isDeleting: boolean;
  onClose: () => void;
}) {
  const queryClient = useQueryClient();
  const [confirmReprocess, setConfirmReprocess] = useState(false);
  const [processingMessage, setProcessingMessage] = useState<{ type: "success" | "error"; text: string } | null>(null);
  const processingCount = useIsMutating({ mutationKey: knowledgeQueryKeys.processing(documentId) });
  const embeddingCount = useIsMutating({ mutationKey: knowledgeQueryKeys.embedding(documentId) });
  const documentQuery = useQuery({
    queryKey: knowledgeQueryKeys.detail(documentId),
    queryFn: ({ signal }) => getKnowledgeDocument(documentId, signal),
    staleTime: 20_000,
    retry: false,
  });
  const chunksQuery = useQuery({
    queryKey: knowledgeQueryKeys.chunks(documentId),
    queryFn: ({ signal }) => getDocumentChunks(documentId, signal),
    enabled: Boolean(documentQuery.data),
    staleTime: 20_000,
    retry: false,
  });
  const document = documentQuery.data;
  const processing = useMutation({
    mutationKey: knowledgeQueryKeys.processing(documentId),
    mutationFn: () => processKnowledgeDocument(documentId),
    onMutate: () => setProcessingMessage(null),
    onSuccess: (result) => {
      queryClient.setQueryData(knowledgeQueryKeys.detail(documentId), result.document);
      setConfirmReprocess(false);
      if (result.document.processing_status === "processed") {
        const message = `Processing completed: ${result.chunks_created} chunk(s) created.`;
        setProcessingMessage({ type: "success", text: message });
        toast.success(message);
      } else {
        const message = result.document.error_message
          ? safeKnowledgeError(result.document.error_message)
          : `Processing returned status: ${result.document.processing_status}.`;
        setProcessingMessage({ type: "error", text: message });
        toast.error("Document processing did not complete.");
      }
    },
    onError: (error) => {
      const message = error instanceof ApiError && error.status === 404
        ? "This document no longer exists."
        : safeKnowledgeError(error.message);
      setConfirmReprocess(false);
      setProcessingMessage({ type: "error", text: message });
      toast.error("Document processing request failed.");
    },
    onSettled: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.detail(documentId) }),
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.chunks(documentId) }),
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.embeddings(documentId) }),
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.embeddingRuns(documentId) }),
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.list }),
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.index }),
      ]);
    },
  });
  const isProcessing = processingCount > 0;

  return (
    <Card className="min-w-0 overflow-hidden" role="region" aria-label="Document details">
      <div className="flex items-center justify-between gap-3 border-b p-4">
        <div className="flex items-center gap-2">
          <FileText aria-hidden="true" className="size-4 text-muted-foreground" />
          <h2 className="text-sm font-semibold">Document details</h2>
        </div>
        <div className="flex items-center gap-1">
          <Button aria-label="Refresh document details" disabled={documentQuery.isFetching || isProcessing} onClick={() => void documentQuery.refetch()} size="icon" title="Refresh document details" variant="ghost"><RefreshCw aria-hidden="true" className={documentQuery.isFetching ? "motion-safe:animate-spin" : ""} /></Button>
          <Button aria-label="Close document details" onClick={onClose} size="icon" title="Close details" variant="ghost"><X aria-hidden="true" /></Button>
        </div>
      </div>
      {documentQuery.isPending ? (
        <p aria-busy="true" className="p-4 text-sm text-muted-foreground" role="status">Loading document details...</p>
      ) : documentQuery.isError ? (
        <div className="space-y-3 p-4" role="alert">
          <p className="text-sm text-danger">{documentQuery.error instanceof ApiError && documentQuery.error.status === 404 ? "This document no longer exists." : "Document details are unavailable."}</p>
          <Button onClick={() => void documentQuery.refetch()} size="sm" variant="outline"><RefreshCw aria-hidden="true" />Retry details</Button>
        </div>
      ) : document && (
        <div className="space-y-5 p-4">
          <div className="space-y-2">
            <p className="break-words text-sm font-semibold">{document.original_filename}</p>
            <Badge variant={document.processing_status === "processed" ? "success" : document.processing_status === "failed" ? "danger" : document.processing_status === "processing" ? "default" : "neutral"}>{document.processing_status}</Badge>
          </div>
          <dl className="grid gap-3 text-xs sm:grid-cols-2 xl:grid-cols-1">
            <div><dt className="text-muted-foreground">Document ID</dt><dd className="mt-1 font-medium">{document.id}</dd></div>
            <div><dt className="text-muted-foreground">Uploaded</dt><dd className="mt-1 font-medium">{formatDate(document.uploaded_at)}</dd></div>
            <div className="sm:col-span-2 xl:col-span-1"><dt className="text-muted-foreground">SHA-256</dt><dd className="mt-1 break-all font-mono">{document.sha256_hash}</dd></div>
          </dl>
          {document.error_message && <p className="break-words rounded-md border border-danger/30 bg-danger/5 p-3 text-xs text-danger" role="alert">{safeKnowledgeError(document.error_message)}</p>}
          <div className="space-y-2 border-t pt-4">
            <Button
              disabled={isProcessing || embeddingCount > 0 || isDeleting || document.processing_status === "processing" || documentQuery.isFetching}
              onClick={() => document.processing_status === "processed" ? setConfirmReprocess(true) : processing.mutate()}
              type="button"
              variant="outline"
            >
              <RefreshCw aria-hidden="true" className={isProcessing ? "motion-safe:animate-spin" : ""} />
              {isProcessing ? "Processing..." : document.processing_status === "processed" ? "Reprocess document" : "Process document"}
            </Button>
            {isProcessing && <p aria-live="polite" className="text-xs text-muted-foreground" role="status">Processing document...</p>}
            {!isProcessing && document.processing_status === "processing" && <p className="text-xs text-muted-foreground">The document is marked as processing. Refresh details to check its status.</p>}
            {processingMessage && <p className={`break-words text-xs ${processingMessage.type === "error" ? "text-danger" : "text-success"}`} role={processingMessage.type === "error" ? "alert" : "status"}>{processingMessage.text}</p>}
          </div>
          <section aria-label="Document chunks" className="space-y-3 border-t pt-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold">Extracted chunks{chunksQuery.data ? ` (${chunksQuery.data.chunks.length})` : ""}</h3>
              <Button aria-label="Refresh chunks" disabled={chunksQuery.isFetching} onClick={() => void chunksQuery.refetch()} size="icon" title="Refresh chunks" variant="ghost"><RefreshCw aria-hidden="true" className={chunksQuery.isFetching ? "motion-safe:animate-spin" : ""} /></Button>
            </div>
            {chunksQuery.isPending ? (
              <p aria-busy="true" className="text-sm text-muted-foreground" role="status">Loading chunks...</p>
            ) : chunksQuery.isError ? (
              <div className="space-y-2" role="alert"><p className="text-sm text-danger">Chunks are unavailable.</p><Button onClick={() => void chunksQuery.refetch()} size="sm" variant="outline">Retry chunks</Button></div>
            ) : chunksQuery.data?.chunks.length ? (
              <ul className="space-y-2">
                {chunksQuery.data.chunks.map((chunk) => (
                  <li key={chunk.id}>
                    <details className="rounded-md border bg-surface-muted/30">
                      <summary className="cursor-pointer px-3 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-primary">
                        Chunk {chunk.chunk_index}{chunk.page_number !== null ? ` | Page ${chunk.page_number}` : ""} | {chunk.token_count} tokens
                      </summary>
                      <p className="max-h-80 overflow-y-auto whitespace-pre-wrap break-words border-t px-3 py-3 text-sm leading-6">{chunk.chunk_text}</p>
                    </details>
                  </li>
                ))}
              </ul>
            ) : <p className="text-sm text-muted-foreground">No chunks returned for this document.</p>}
          </section>
          <KnowledgeEmbeddings
            chunkCount={chunksQuery.data?.chunks.length ?? 0}
            chunksReady={chunksQuery.isSuccess && !chunksQuery.isFetching}
            documentId={documentId}
            documentStatus={document.processing_status}
            isDeleting={isDeleting}
            isProcessing={isProcessing || documentQuery.isFetching}
          />
        </div>
      )}
      <Dialog onOpenChange={(open) => { if (!open && !isProcessing) setConfirmReprocess(false); }} open={confirmReprocess}>
        <DialogContent closeLabel="Close reprocessing confirmation" className="inset-y-auto left-1/2 top-1/2 w-[min(30rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-lg border p-0">
          <div className="space-y-2 border-b p-5 pr-12"><DialogTitle className="text-base font-semibold">Reprocess document?</DialogTitle><DialogDescription className="break-words">{document?.original_filename}</DialogDescription></div>
          <p className="p-5 text-sm leading-6">Reprocessing removes existing chunks and their embeddings before extracting new chunks. Existing search index entries may become stale.</p>
          <div className="flex flex-col-reverse justify-end gap-2 border-t p-5 sm:flex-row"><Button disabled={isProcessing} onClick={() => setConfirmReprocess(false)} type="button" variant="outline">Cancel</Button><Button disabled={isProcessing} onClick={() => processing.mutate()} type="button">{isProcessing ? "Processing..." : "Confirm reprocessing"}</Button></div>
        </DialogContent>
      </Dialog>
    </Card>
  );
}