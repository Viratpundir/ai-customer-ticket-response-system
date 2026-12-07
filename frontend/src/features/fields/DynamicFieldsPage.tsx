import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Pencil, Plus, RefreshCw, Undo2, X } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { DynamicFieldForm } from "@/features/fields/DynamicFieldForm";
import { fieldQueryKeys } from "@/features/tickets/query-keys";
import { safeKnowledgeError } from "@/features/knowledge/knowledge-errors";
import { createDynamicField, deactivateDynamicField, listDynamicFields, updateDynamicField } from "@/services/fields";
import type { DynamicField, DynamicFieldCreateRequest } from "@/types/api";

export function DynamicFieldsPage() {
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState<DynamicField | null | undefined>(undefined);
  const [deactivating, setDeactivating] = useState<DynamicField | null>(null);
  const fields = useQuery({ queryKey: fieldQueryKeys.definitions, queryFn: ({ signal }) => listDynamicFields(true, signal), staleTime: 20_000, retry: false });
  const save = useMutation({
    mutationFn: ({ field, payload }: { field: DynamicField | null; payload: DynamicFieldCreateRequest }) => field ? updateDynamicField(field.id, payload) : createDynamicField(payload),
    onSuccess: async () => { setEditing(undefined); toast.success("Field saved"); await queryClient.invalidateQueries({ queryKey: fieldQueryKeys.all }); },
  });
  const deactivate = useMutation({
    mutationFn: (field: DynamicField) => deactivateDynamicField(field.id),
    onSuccess: async () => { setDeactivating(null); toast.success("Field deactivated"); await queryClient.invalidateQueries({ queryKey: fieldQueryKeys.all }); },
  });
  const activate = useMutation({
    mutationFn: (field: DynamicField) => updateDynamicField(field.id, { is_active: true }),
    onSuccess: async () => { toast.success("Field reactivated"); await queryClient.invalidateQueries({ queryKey: fieldQueryKeys.all }); },
  });
  const busy = save.isPending || deactivate.isPending || activate.isPending;

  return (
    <div className="space-y-7">
      <header className="flex flex-wrap items-end justify-between gap-4"><div className="space-y-2"><p className="text-xs font-bold tracking-widest text-primary">ADMINISTRATION</p><h1 className="text-2xl font-bold sm:text-[30px]">Dynamic fields</h1></div><Button disabled={busy} onClick={() => { save.reset(); setEditing(null); }}><Plus aria-hidden="true" />Create field</Button></header>
      <Card className="overflow-hidden">
        <div className="flex items-center justify-between gap-3 p-4 sm:px-5"><div><h2 className="text-sm font-semibold">Field definitions</h2><p className="mt-1 text-xs text-muted-foreground">{fields.data ? `${fields.data.length} fields` : "Definitions from the backend"}</p></div><Button aria-label="Refresh fields" disabled={fields.isFetching} onClick={() => void fields.refetch()} size="icon" title="Refresh fields" variant="ghost"><RefreshCw aria-hidden="true" className={fields.isFetching ? "motion-safe:animate-spin" : ""} /></Button></div>
        {fields.isPending ? <p aria-busy="true" className="border-t p-5 text-sm text-muted-foreground" role="status">Loading fields...</p>
          : fields.isError ? <div className="space-y-3 border-t p-5" role="alert"><p className="text-sm text-danger">Fields unavailable: {safeKnowledgeError(fields.error.message)}</p><Button onClick={() => void fields.refetch()} variant="outline">Retry</Button></div>
            : fields.data?.length ? <div className="overflow-x-auto border-t"><table className="w-full min-w-[680px] text-left text-sm"><thead><tr className="bg-surface-muted/60 text-xs text-muted-foreground"><th className="px-4 py-3">Label</th><th className="px-4 py-3">Name</th><th className="px-4 py-3">Type</th><th className="px-4 py-3">Required</th><th className="px-4 py-3">Status</th><th className="relative px-4 py-3"><span className="sr-only">Actions</span></th></tr></thead><tbody className="divide-y">{fields.data.map((field) => <tr key={field.id}><td className="max-w-56 break-words px-4 py-3 font-medium">{field.field_label}</td><td className="max-w-56 break-words px-4 py-3 text-muted-foreground">{field.field_name}</td><td className="px-4 py-3">{field.field_type}</td><td className="px-4 py-3">{field.required ? "Yes" : "No"}</td><td className="px-4 py-3"><Badge variant={field.is_active ? "success" : "neutral"}>{field.is_active ? "Active" : "Inactive"}</Badge></td><td className="whitespace-nowrap px-2 py-2 text-right"><Button aria-label={`Edit ${field.field_label}`} disabled={busy} onClick={() => { save.reset(); setEditing(field); }} size="icon" title="Edit field" variant="ghost"><Pencil aria-hidden="true" /></Button>{field.is_active ? <Button aria-label={`Deactivate ${field.field_label}`} disabled={busy} onClick={() => { deactivate.reset(); setDeactivating(field); }} size="icon" title="Deactivate field" variant="ghost"><X aria-hidden="true" /></Button> : <Button aria-label={`Reactivate ${field.field_label}`} disabled={busy} onClick={() => activate.mutate(field)} size="icon" title="Reactivate field" variant="ghost"><Undo2 aria-hidden="true" /></Button>}</td></tr>)}</tbody></table></div>
              : <p className="border-t p-8 text-center text-sm text-muted-foreground">No field definitions yet.</p>}
        {activate.error && <p className="border-t p-4 text-sm text-danger" role="alert">{safeKnowledgeError(activate.error.message)}</p>}
      </Card>
      <Dialog onOpenChange={(open) => { if (!open && !save.isPending) setEditing(undefined); }} open={editing !== undefined}>
        <DialogContent closeLabel="Close field editor" className="inset-y-auto left-1/2 top-1/2 max-h-[90vh] w-[min(42rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border p-5">
          <DialogTitle className="text-base font-semibold">{editing ? "Edit field" : "Create field"}</DialogTitle><DialogDescription>Configure a ticket field definition.</DialogDescription>
          {editing !== undefined && <DynamicFieldForm error={save.error ? safeKnowledgeError(save.error.message) : null} field={editing} key={editing?.id ?? "new"} onCancel={() => setEditing(undefined)} onSave={(payload) => save.mutate({ field: editing, payload })} pending={save.isPending} />}
        </DialogContent>
      </Dialog>
      <Dialog onOpenChange={(open) => { if (!open && !deactivate.isPending) setDeactivating(null); }} open={deactivating !== null}>
        <DialogContent closeLabel="Close deactivation confirmation" className="inset-y-auto left-1/2 top-1/2 w-[min(30rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-lg border p-5"><DialogTitle className="text-base font-semibold">Deactivate field?</DialogTitle><DialogDescription>{deactivating?.field_label}</DialogDescription><p className="text-sm">Existing ticket values remain available as history.</p>{deactivate.error && <p className="text-sm text-danger" role="alert">{safeKnowledgeError(deactivate.error.message)}</p>}<div className="flex flex-col-reverse justify-end gap-2 sm:flex-row"><Button disabled={deactivate.isPending} onClick={() => setDeactivating(null)} variant="outline">Cancel</Button><Button disabled={deactivate.isPending || !deactivating} onClick={() => { if (deactivating) deactivate.mutate(deactivating); }} variant="danger">{deactivate.isPending ? "Deactivating..." : "Deactivate field"}</Button></div></DialogContent>
      </Dialog>
    </div>
  );
}