import { useIsMutating, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, RefreshCw } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { indexStatusLabel } from "@/features/knowledge/index-status";
import { safeKnowledgeError } from "@/features/knowledge/knowledge-errors";
import { knowledgeQueryKeys } from "@/features/knowledge/query-keys";
import { ApiTimeoutError } from "@/services/api";
import { getVectorIndexStatus, rebuildVectorIndex, syncVectorIndex } from "@/services/knowledge";
import type { VectorIndexOperation } from "@/types/api";

type IndexAction = "sync" | "rebuild";

function validateOperation(result: VectorIndexOperation, action: IndexAction): VectorIndexOperation {
  if (!result || typeof result.generation_id !== "string" || !result.generation_id.trim() ||
      !Number.isSafeInteger(result.vector_count) || result.vector_count < 0 ||
      typeof result.rebuilt !== "boolean" || (action === "rebuild" && !result.rebuilt)) {
    throw new Error("The index operation returned an invalid response.");
  }
  return result;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Unavailable" : new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

export function KnowledgeIndexPanel({ blockedByDocumentMutation }: { blockedByDocumentMutation: boolean }) {
  const queryClient = useQueryClient();
  const [confirmRebuild, setConfirmRebuild] = useState(false);
  const [message, setMessage] = useState<{ type: "success" | "error"; text: string } | null>(null);
  const operationCount = useIsMutating({ mutationKey: knowledgeQueryKeys.indexOperation });
  const status = useQuery({
    queryKey: knowledgeQueryKeys.index,
    queryFn: ({ signal }) => getVectorIndexStatus(signal),
    staleTime: 45_000,
    retry: false,
  });
  const outcome = useQuery({
    queryKey: knowledgeQueryKeys.indexOutcome,
    queryFn: () => false,
    enabled: false,
    initialData: false,
    staleTime: Infinity,
  });
  const operation = useMutation({
    mutationKey: knowledgeQueryKeys.indexOperation,
    mutationFn: async (action: IndexAction) => validateOperation(
      action === "sync" ? await syncVectorIndex() : await rebuildVectorIndex(),
      action,
    ),
    onMutate: async () => {
      setMessage(null);
      await queryClient.cancelQueries({ queryKey: knowledgeQueryKeys.index });
    },
    onSuccess: (result, action) => {
      setConfirmRebuild(false);
      const text = action === "sync" && !result.rebuilt
        ? `Index already matches current embeddings (${result.vector_count} vectors).`
        : `Index ${action === "sync" ? "synchronized" : "rebuilt"}: ${result.vector_count} vectors.`;
      setMessage({ type: "success", text });
      toast.success(text);
    },
    onError: (error) => {
      setConfirmRebuild(false);
      const text = error instanceof ApiTimeoutError
        ? "The request timed out; the operation may still be running. Refresh status before retrying."
        : safeKnowledgeError(error.message);
      setMessage({ type: "error", text });
      queryClient.setQueryData(knowledgeQueryKeys.indexOutcome, true);
      toast.error("Index operation failed. Refresh status before retrying.");
    },
    onSettled: async () => {
      await queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.index });
    },
  });
  const isBusy = operationCount > 0;
  const disabled = isBusy || blockedByDocumentMutation || outcome.data || status.isPending || status.isFetching || status.isError;
  const start = (action: IndexAction) => {
    if (disabled || queryClient.isMutating({ mutationKey: knowledgeQueryKeys.indexOperation }) > 0) return;
    operation.mutate(action);
  };
  const refresh = () => {
    void status.refetch().then((result) => {
      if (!result.isError) queryClient.setQueryData(knowledgeQueryKeys.indexOutcome, false);
    });
  };
  const data = status.data;

  return (
    <Card className="min-w-0 overflow-hidden" role="region" aria-label="Vector index">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b p-4 sm:px-5">
        <div className="flex items-center gap-2"><Database aria-hidden="true" className="size-4 text-muted-foreground" /><h2 className="text-sm font-semibold">Vector index</h2></div>
        <Button aria-label="Refresh index status" disabled={status.isFetching || isBusy} onClick={refresh} size="icon" title="Refresh index status" variant="ghost"><RefreshCw aria-hidden="true" className={status.isFetching ? "motion-safe:animate-spin" : ""} /></Button>
      </div>
      <div className="space-y-4 p-4 sm:p-5">
        {status.isPending ? <p aria-busy="true" className="text-sm text-muted-foreground" role="status">Loading index status...</p>
          : status.isError ? <div className="space-y-2" role="alert"><p className="text-sm text-danger">Index status is unavailable: {safeKnowledgeError(status.error.message)}</p><Button onClick={refresh} size="sm" variant="outline">Retry index status</Button></div>
            : data && <>
              <Badge variant={data.available && data.compatible ? "success" : "warning"}>{indexStatusLabel(data)}</Badge>
              <dl className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
                <div><dt className="text-muted-foreground">Compatibility</dt><dd className="mt-1 font-medium">{data.available ? (data.compatible ? "Compatible" : "Incompatible") : "Unavailable"}</dd></div>
                <div><dt className="text-muted-foreground">Indexed vectors</dt><dd className="mt-1 font-medium">{data.available ? data.vector_count : "Unavailable"}</dd></div>
                <div><dt className="text-muted-foreground">Expected dimensions</dt><dd className="mt-1 font-medium">{data.embedding_dimensions}</dd></div>
                <div><dt className="text-muted-foreground">Distance metric</dt><dd className="mt-1 break-words font-medium">{data.distance_metric}</dd></div>
                {data.generation_id && <div className="sm:col-span-2"><dt className="text-muted-foreground">Generation</dt><dd className="mt-1 break-all font-mono">{data.generation_id}</dd></div>}
                {data.generation_timestamp && <div><dt className="text-muted-foreground">Generation created</dt><dd className="mt-1 font-medium">{formatDate(data.generation_timestamp)}</dd></div>}
                {data.embedding_model_identifier && <div><dt className="text-muted-foreground">Embedding model</dt><dd className="mt-1 break-words font-medium">{data.embedding_model_identifier}</dd></div>}
              </dl>
              {data.error_message && <p className="break-words text-xs text-warning" role="status">{safeKnowledgeError(data.error_message)}</p>}
            </>}
        <p className="text-xs leading-5 text-muted-foreground">Compatibility does not establish index freshness or retrieval quality. Synchronization updates the index from current embedding records.</p>
        <div className="flex flex-wrap gap-2">
          <Button disabled={disabled} onClick={() => start("sync")} type="button" variant="outline"><RefreshCw aria-hidden="true" />{isBusy && operation.variables === "sync" ? "Synchronizing..." : "Sync index"}</Button>
          <Button disabled={disabled} onClick={() => setConfirmRebuild(true)} type="button" variant="outline"><Database aria-hidden="true" />{isBusy && operation.variables === "rebuild" ? "Rebuilding..." : "Rebuild index"}</Button>
        </div>
        {isBusy && <p aria-live="polite" className="text-xs text-muted-foreground" role="status">Index operation in progress...</p>}
        {outcome.data && !isBusy && <p className="text-xs text-warning">The operation may have changed the index. Refresh status before retrying.</p>}
        {message && <p className={`break-words text-xs ${message.type === "error" ? "text-danger" : "text-success"}`} role={message.type === "error" ? "alert" : "status"}>{message.text}</p>}
      </div>
      <Dialog onOpenChange={(open) => { if (!open && !isBusy) setConfirmRebuild(false); }} open={confirmRebuild}>
        <DialogContent closeLabel="Close rebuild confirmation" className="inset-y-auto left-1/2 top-1/2 w-[min(30rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-lg border p-0">
          <div className="space-y-2 border-b p-5 pr-12"><DialogTitle className="text-base font-semibold">Rebuild index?</DialogTitle><DialogDescription>A new index generation will replace the active index.</DialogDescription></div>
          <p className="p-5 text-sm leading-6">Rebuilding reconstructs the index from current embedding records. Previous index generations may be removed.</p>
          <div className="flex flex-col-reverse justify-end gap-2 border-t p-5 sm:flex-row"><Button disabled={isBusy} onClick={() => setConfirmRebuild(false)} type="button" variant="outline">Cancel</Button><Button disabled={disabled} onClick={() => start("rebuild")} type="button" variant="danger">{isBusy ? "Rebuilding..." : "Confirm rebuild"}</Button></div>
        </DialogContent>
      </Dialog>
    </Card>
  );
}