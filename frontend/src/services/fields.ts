import { apiRequest, jsonBody } from "@/services/api";
import type {
  DynamicField,
  DynamicFieldCreateRequest,
  DynamicFieldUpdateRequest,
  TicketFieldValuesRead,
  TicketFieldValuesUpdate,
} from "@/types/api";

export function listDynamicFields(
  includeInactive = false,
  signal?: AbortSignal,
): Promise<DynamicField[]> {
  return apiRequest<DynamicField[]>(
    `/fields${includeInactive ? "?include_inactive=true" : ""}`,
    { signal },
  );
}

export function createDynamicField(
  payload: DynamicFieldCreateRequest,
): Promise<DynamicField> {
  return apiRequest<DynamicField>("/fields", {
    method: "POST",
    body: jsonBody(payload),
  });
}

export function updateDynamicField(
  fieldId: number,
  payload: DynamicFieldUpdateRequest,
): Promise<DynamicField> {
  return apiRequest<DynamicField>(`/fields/${fieldId}`, {
    method: "PATCH",
    body: jsonBody(payload),
  });
}

export function deactivateDynamicField(fieldId: number): Promise<void> {
  return apiRequest<void>(`/fields/${fieldId}`, { method: "DELETE" });
}

export function getTicketFieldValues(
  ticketId: number,
  signal?: AbortSignal,
): Promise<TicketFieldValuesRead> {
  return apiRequest<TicketFieldValuesRead>(`/tickets/${ticketId}/fields`, { signal });
}

export function updateTicketFieldValues(
  ticketId: number,
  payload: TicketFieldValuesUpdate,
): Promise<TicketFieldValuesRead> {
  return apiRequest<TicketFieldValuesRead>(`/tickets/${ticketId}/fields`, {
    method: "PATCH",
    body: jsonBody(payload),
  });
}