import { useIsMutating, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertCircle, BookOpenText, FileText, RefreshCw, Trash2, Upload, X } from "lucide-react";
import { useState } from "react";
import { Badge, type BadgeProps } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { KnowledgeDocumentDetails } from "@/features/knowledge/KnowledgeDocumentDetails";
import { KnowledgeIndexPanel } from "@/features/knowledge/KnowledgeIndexPanel";
import { safeKnowledgeError } from "@/features/knowledge/knowledge-errors";
import { knowledgeQueryKeys } from "@/features/knowledge/query-keys";
import { ApiError } from "@/services/api";
import { deleteKnowledgeDocument, listKnowledgeDocuments, uploadKnowledgeDocument } from "@/services/knowledge";
import type { DocumentProcessingStatus, KnowledgeDocument } from "@/types/api";

const configuredLimit = Number(import.meta.env.VITE_KNOWLEDGE_MAX_UPLOAD_MB);
const MAX_FILE_MB = Number.isSafeInteger(configuredLimit) && configuredLimit > 0 && configuredLimit <= Number.MAX_SAFE_INTEGER / (1024 * 1024)
  ? configuredLimit
  : null;
const statuses: Record<DocumentProcessingStatus, { label: string; variant: NonNullable<BadgeProps["variant"]> }> = {
  uploaded: { label: "Awaiting processing", variant: "neutral" },
  processing: { label: "Processing", variant: "default" },
  processed: { label: "Processed", variant: "success" },
  failed: { label: "Failed", variant: "danger" },
};

function fileError(file: File): string | null {
  if (!/\.(pdf|txt|md)$/i.test(file.name)) return "Only PDF, TXT, and Markdown files are supported.";
  if (file.size === 0) return "Empty files cannot be uploaded.";
  if (MAX_FILE_MB !== null && file.size > MAX_FILE_MB * 1024 * 1024) return `File exceeds the ${MAX_FILE_MB} MB frontend limit.`;
  return null;
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Unavailable" : new Intl.DateTimeFormat(undefined, { dateStyle: "medium" }).format(date);
}

function uploadError(error: unknown): string {
  if (error instanceof ApiError && error.status === 409) return "An identical document has already been uploaded.";
  if (error instanceof ApiError && error.status === 413) return "The file exceeds the server's upload limit.";
  return error instanceof Error ? safeKnowledgeError(error.message) : "Upload failed.";
}

interface UploadResult {
  file: File;
  document?: KnowledgeDocument;
  error?: string;
}

export function KnowledgePage() {
  const queryClient = useQueryClient();
  const processingCount = useIsMutating({ mutationKey: ["knowledge", "process"] });
  const embeddingCount = useIsMutating({ mutationKey: ["knowledge", "embed"] });
  const indexOperationCount = useIsMutating({ mutationKey: knowledgeQueryKeys.indexOperation });
  const [selectedDocumentId, setSelectedDocumentId] = useState<number | null>(null);
  const [documentToDelete, setDocumentToDelete] = useState<KnowledgeDocument | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [uploadResults, setUploadResults] = useState<UploadResult[]>([]);
  const documentsQuery = useQuery({
    queryKey: knowledgeQueryKeys.list,
    queryFn: ({ signal }) => listKnowledgeDocuments(signal),
    staleTime: 20_000,
    retry: false,
  });
  const upload = useMutation({
    mutationFn: async (selectedFiles: File[]) => {
      const results: UploadResult[] = [];
      for (const file of selectedFiles) {
        try {
          results.push({ file, document: await uploadKnowledgeDocument(file) });
        } catch (error) {
          results.push({ file, error: uploadError(error) });
        }
      }
      return results;
    },
    onSuccess: async (results) => {
      setUploadResults(results);
      setFiles(results.filter((result) => result.error).map((result) => result.file));
      if (results.some((result) => result.document)) {
        await queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.list });
      }
    },
  });
  const deletion = useMutation({
    mutationFn: (document: KnowledgeDocument) => deleteKnowledgeDocument(document.id),
    onSuccess: async (_, document) => {
      setDocumentToDelete(null);
      setSelectedDocumentId((current) => current === document.id ? null : current);
      queryClient.removeQueries({ queryKey: knowledgeQueryKeys.detail(document.id) });
      queryClient.removeQueries({ queryKey: knowledgeQueryKeys.chunks(document.id) });
      queryClient.removeQueries({ queryKey: knowledgeQueryKeys.embeddings(document.id) });
      queryClient.removeQueries({ queryKey: knowledgeQueryKeys.embeddingRuns(document.id) });
      queryClient.removeQueries({ queryKey: knowledgeQueryKeys.embeddingOutcome(document.id) });
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.list }),
        queryClient.invalidateQueries({ queryKey: knowledgeQueryKeys.index }),
      ]);
    },
  });
  const documents = documentsQuery.data;
  const counts = documents ? [
    { label: "Documents", value: documents.length },
    { label: "Processed", value: documents.filter((document) => document.processing_status === "processed").length },
    { label: "Awaiting processing", value: documents.filter((document) => document.processing_status === "uploaded").length },
    { label: "Failed", value: documents.filter((document) => document.processing_status === "failed").length },
  ] : null;
  const hasInvalidFile = files.some((file) => fileError(file));

  return (
    <div className="space-y-7">
      <header className="space-y-2">
        <p className="text-xs font-bold tracking-widest text-primary">KNOWLEDGE</p>
        <h1 className="text-2xl font-bold sm:text-[30px]">Knowledge base</h1>
        <p className="text-sm text-muted-foreground">Manage support documents and inspect extracted content.</p>
      </header>

      <section aria-label="Knowledge overview" className="grid grid-cols-2 gap-y-4 border-y py-4 sm:grid-cols-5">
        {(counts ?? [{ label: "Documents", value: null }, { label: "Processed", value: null }, { label: "Awaiting processing", value: null }, { label: "Failed", value: null }]).map((count) => (
          <div className="min-w-0 border-l px-4 first:border-l-0" key={count.label}>
            <p className="text-xs text-muted-foreground">{count.label}</p>
            <p className="mt-1 text-xl font-semibold tabular-nums">{count.value ?? "--"}</p>
          </div>
        ))}
        <div className="min-w-0 border-l px-4"><p className="text-xs text-muted-foreground">Formats</p><p className="mt-1 text-sm font-semibold">PDF, TXT, MD</p></div>
      </section>

      <KnowledgeIndexPanel blockedByDocumentMutation={processingCount > 0 || embeddingCount > 0 || deletion.isPending || documentToDelete !== null} />

      <section aria-labelledby="upload-title" className="space-y-3">
        <div><h2 className="text-sm font-semibold" id="upload-title">Add documents</h2><p className="mt-1 text-xs text-muted-foreground">PDF, TXT, or Markdown. {MAX_FILE_MB !== null ? `Frontend limit: ${MAX_FILE_MB} MB per file; the server limit may differ.` : "The server determines the maximum file size."}</p></div>
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <input
            accept=".pdf,.txt,.md"
            aria-label="Choose documents"
            className="block min-w-0 flex-1 text-sm text-muted-foreground file:mr-3 file:rounded-md file:border file:bg-surface file:px-3 file:py-2 file:text-sm file:font-medium file:text-foreground focus-visible:outline-2 focus-visible:outline-primary"
            disabled={upload.isPending}
            multiple
            onChange={(event) => {
              setFiles(Array.from(event.currentTarget.files ?? []));
              setUploadResults([]);
              event.currentTarget.value = "";
            }}
            type="file"
          />
          <Button disabled={files.length === 0 || hasInvalidFile || upload.isPending} onClick={() => upload.mutate(files)} type="button">
            <Upload aria-hidden="true" />{upload.isPending ? "Uploading..." : "Upload documents"}
          </Button>
        </div>
        {files.length > 0 && <ul aria-label="Selected documents" className="space-y-2">{files.map((file, index) => {
          const error = fileError(file);
          return <li className="flex items-start gap-2 text-sm" key={`${file.name}-${file.size}-${index}`}><FileText aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-muted-foreground" /><div className="min-w-0 flex-1"><p className="break-words">{file.name} <span className="text-xs text-muted-foreground">({formatSize(file.size)})</span></p>{error && <p className="mt-1 text-xs text-danger" role="alert">{error}</p>}</div><Button aria-label={`Remove ${file.name} from selection`} disabled={upload.isPending} onClick={() => setFiles((current) => current.filter((_, fileIndex) => fileIndex !== index))} size="icon" title="Remove from selection" variant="ghost"><X aria-hidden="true" /></Button></li>;
        })}</ul>}
        {uploadResults.length > 0 && <ul aria-label="Upload results" aria-live="polite" className="space-y-1">{uploadResults.map((result, index) => <li className={`break-words text-xs ${result.error ? "text-danger" : "text-success"}`} key={`${result.file.name}-${index}`}>{result.file.name}: {result.error ?? "Uploaded"}</li>)}</ul>}
      </section>

      <div className={`grid items-start gap-5 ${selectedDocumentId !== null ? "xl:grid-cols-[minmax(0,1.3fr)_minmax(320px,0.7fr)]" : ""}`}>
        <Card className="min-w-0 overflow-hidden">
          <div className="flex items-center justify-between gap-3 p-4 sm:px-5">
            <div><h2 className="text-sm font-semibold">Document library</h2><p className="mt-1 text-xs text-muted-foreground">{documents ? `${documents.length} documents` : "Documents from the backend"}</p></div>
            <Button aria-label="Refresh documents" disabled={documentsQuery.isFetching} onClick={() => void documentsQuery.refetch()} size="icon" title="Refresh documents" variant="ghost"><RefreshCw aria-hidden="true" className={documentsQuery.isFetching ? "motion-safe:animate-spin" : ""} /></Button>
          </div>
          {documentsQuery.isPending ? (
            <div aria-busy="true" aria-label="Loading documents" className="space-y-3 border-t p-5" role="status">{Array.from({ length: 4 }, (_, index) => <div className="h-12 rounded-md bg-surface-muted motion-safe:animate-pulse" key={index} />)}</div>
          ) : documentsQuery.isError ? (
            <div className="flex flex-wrap items-center justify-between gap-3 border-t p-5" role="alert"><div><p className="text-sm font-semibold">Document library unavailable</p><p className="mt-1 text-sm text-muted-foreground">{safeKnowledgeError(documentsQuery.error.message)}</p></div><Button onClick={() => void documentsQuery.refetch()} variant="outline">Retry</Button></div>
          ) : documents?.length ? (
            <div className="overflow-x-auto border-t">
              <table className="w-full min-w-[690px] border-collapse text-left text-sm">
                <thead><tr className="bg-surface-muted/60 text-xs text-muted-foreground"><th className="px-4 py-3 font-semibold">Document</th><th className="px-4 py-3 font-semibold">Type</th><th className="px-4 py-3 font-semibold">Size</th><th className="px-4 py-3 font-semibold">Status</th><th className="px-4 py-3 font-semibold">Uploaded</th><th className="relative px-3 py-3"><span className="sr-only">Actions</span></th></tr></thead>
                <tbody className="divide-y">{documents.map((document) => <tr className="hover:bg-surface-muted/50" key={document.id}>
                  <td className="max-w-72 px-4 py-3"><button aria-label={`View ${document.original_filename}`} className="break-words text-left font-semibold text-primary hover:underline focus-visible:outline-2 focus-visible:outline-primary" onClick={() => setSelectedDocumentId(document.id)} type="button">{document.original_filename}</button></td>
                  <td className="whitespace-nowrap px-4 py-3 uppercase text-muted-foreground">{document.file_type}</td><td className="whitespace-nowrap px-4 py-3 text-muted-foreground">{formatSize(document.file_size)}</td>
                  <td className="px-4 py-3"><Badge variant={statuses[document.processing_status].variant}>{statuses[document.processing_status].label}</Badge></td>
                  <td className="whitespace-nowrap px-4 py-3 text-muted-foreground">{formatDate(document.uploaded_at)}</td>
                  <td className="px-3 py-2 text-right"><Button aria-label={`Delete ${document.original_filename}`} disabled={processingCount > 0 || embeddingCount > 0 || indexOperationCount > 0} onClick={() => { deletion.reset(); setDocumentToDelete(document); }} size="icon" title={`Delete ${document.original_filename}`} variant="ghost"><Trash2 aria-hidden="true" /></Button></td>
                </tr>)}</tbody>
              </table>
            </div>
          ) : (
            <div className="grid min-h-48 place-items-center border-t px-5 py-10 text-center" role="status"><div><BookOpenText aria-hidden="true" className="mx-auto size-5 text-muted-foreground" /><p className="mt-3 text-sm font-semibold">No documents yet</p></div></div>
          )}
        </Card>
        {selectedDocumentId !== null && <KnowledgeDocumentDetails documentId={selectedDocumentId} isDeleting={deletion.isPending || documentToDelete !== null || indexOperationCount > 0} key={selectedDocumentId} onClose={() => setSelectedDocumentId(null)} />}
      </div>

      <Dialog onOpenChange={(open) => { if (!open && !deletion.isPending) setDocumentToDelete(null); }} open={documentToDelete !== null}>
        <DialogContent closeLabel="Close delete confirmation" className="inset-y-auto left-1/2 top-1/2 w-[min(30rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-lg border p-0">
          <div className="space-y-2 border-b p-5 pr-12"><DialogTitle className="text-base font-semibold">Delete document?</DialogTitle><DialogDescription className="break-words">{documentToDelete?.original_filename}</DialogDescription></div>
          <div className="space-y-3 p-5"><p className="text-sm leading-6">This permanently deletes the document, its stored file, chunks, and embeddings. Existing search index entries may be stale; index synchronization may be needed.</p>{deletion.error && <p className="flex items-start gap-2 text-sm text-danger" role="alert"><AlertCircle aria-hidden="true" className="mt-0.5 size-4 shrink-0" />{deletion.error instanceof ApiError && deletion.error.status === 404 ? "This document no longer exists. Refresh the library." : safeKnowledgeError(deletion.error.message)}</p>}</div>
          <div className="flex flex-col-reverse justify-end gap-2 border-t p-5 sm:flex-row"><Button disabled={deletion.isPending} onClick={() => setDocumentToDelete(null)} type="button" variant="outline">Cancel</Button><Button disabled={deletion.isPending || !documentToDelete} onClick={() => { if (documentToDelete) deletion.mutate(documentToDelete); }} type="button" variant="danger">{deletion.isPending ? "Deleting..." : "Delete document"}</Button></div>
        </DialogContent>
      </Dialog>
    </div>
  );
}