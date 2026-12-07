import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertCircle, RefreshCw } from "lucide-react";
import { Controller, useForm, type FieldPath, type Resolver } from "react-hook-form";
import { toast } from "sonner";
import { z } from "zod";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { notifyApiError } from "@/hooks/use-api-error";
import { listDynamicFields, getTicketFieldValues, updateTicketFieldValues } from "@/services/fields";
import { fieldQueryKeys, ticketQueryKeys } from "@/features/tickets/query-keys";
import type {
  DynamicField,
  DynamicScalar,
  TicketFieldValue,
  TicketFieldValuesRead,
  TicketFieldValuesUpdate,
} from "@/types/api";

interface FieldFormValues {
  custom_fields: Record<string, DynamicScalar | null>;
}

function valueForField(field: DynamicField, valuesByName: Map<string, TicketFieldValue>): DynamicScalar | null {
  const savedValue = valuesByName.get(field.field_name)?.field_value;
  if (savedValue !== undefined) return savedValue;
  if (field.default_value !== null) return field.default_value;
  return field.field_type === "checkbox" ? false : null;
}

function isBlank(value: DynamicScalar | null | undefined): boolean {
  return value === null || value === undefined || (typeof value === "string" && value.trim() === "");
}

function isValidISODate(value: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const date = new Date(`${value}T00:00:00.000Z`);
  return !Number.isNaN(date.getTime()) && date.toISOString().slice(0, 10) === value;
}

function makeSchema(fields: DynamicField[]) {
  return z.object({
    custom_fields: z.record(
      z.string(),
      z.union([z.string(), z.number().finite(), z.boolean()]).nullable(),
    ),
  }).superRefine(({ custom_fields }, context) => {
    for (const definition of fields) {
      const value = custom_fields[definition.field_name];
      if (isBlank(value)) continue;

      const validType =
        (["text", "textarea", "dropdown", "date"].includes(definition.field_type) && typeof value === "string") ||
        (definition.field_type === "number" && typeof value === "number" && Number.isFinite(value)) ||
        (definition.field_type === "checkbox" && typeof value === "boolean");
      let message: string | undefined;
      if (!validType) message = "Enter a value that matches this field type.";
      else if (definition.field_type === "dropdown" && !definition.options?.includes(value as string)) {
        message = "Select one of the configured options.";
      } else if (definition.field_type === "date" && !isValidISODate(value as string)) {
        message = "Enter a valid date in YYYY-MM-DD format.";
      }

      if (message) {
        context.addIssue({
          code: "custom",
          path: ["custom_fields", definition.field_name],
          message,
        });
      }
    }
  });
}

function DynamicFieldInput({
  definition,
  control,
}: {
  definition: DynamicField;
  control: ReturnType<typeof useForm<FieldFormValues>>["control"];
}) {
  const id = `ticket-field-${definition.field_name}`;
  const name = `custom_fields.${definition.field_name}` as FieldPath<FieldFormValues>;

  return (
    <Controller
      control={control}
      name={name}
      render={({ field, fieldState }) => {
        const value = field.value;
        const textValue = typeof value === "string" || typeof value === "number" ? String(value) : "";
        const common = {
          id,
          name: field.name,
          onBlur: field.onBlur,
          ref: field.ref,
          "aria-invalid": Boolean(fieldState.error),
          "aria-describedby": fieldState.error ? `${id}-error` : undefined,
        };

        let controlElement;
        if (definition.field_type === "checkbox") {
          controlElement = (
            <input
              {...common}
              checked={value === true}
              className="size-4 rounded border-border accent-primary"
              onChange={(event) => field.onChange(event.currentTarget.checked)}
              type="checkbox"
            />
          );
        } else if (definition.field_type === "dropdown") {
          controlElement = (
            <select
              {...common}
              className="h-10 w-full rounded-md border bg-surface px-3 text-sm"
              onChange={(event) => field.onChange(event.currentTarget.value === "" ? null : event.currentTarget.value)}
              value={textValue}
            >
              <option value="">{definition.required ? "Select an option" : "No value"}</option>
              {(definition.options ?? []).map((option) => <option key={option} value={option}>{option}</option>)}
            </select>
          );
        } else if (definition.field_type === "textarea") {
          controlElement = (
            <Textarea
              {...common}
              onChange={(event) => field.onChange(event.currentTarget.value)}
              placeholder={definition.placeholder ?? undefined}
              value={textValue}
            />
          );
        } else {
          controlElement = (
            <Input
              {...common}
              onChange={(event) => {
                const rawValue = event.currentTarget.value;
                field.onChange(definition.field_type === "number"
                  ? rawValue === "" ? null : Number(rawValue)
                  : rawValue === "" ? null : rawValue);
              }}
              placeholder={definition.placeholder ?? undefined}
              type={definition.field_type === "number" ? "number" : definition.field_type === "date" ? "date" : "text"}
              value={textValue}
            />
          );
        }

        return (
          <div className="space-y-2">
            <div className={definition.field_type === "checkbox" ? "flex items-center gap-2" : "space-y-2"}>
              {controlElement}
              <Label htmlFor={id}>
                {definition.field_label}
                {definition.required && <span aria-hidden="true" className="ml-1 text-danger">*</span>}
              </Label>
            </div>
            {fieldState.error && <p className="text-xs text-danger" id={`${id}-error`}>{fieldState.error.message}</p>}
          </div>
        );
      }}
    />
  );
}

function DynamicFieldsForm({
  ticketId,
  fields,
  values,
}: {
  ticketId: number;
  fields: DynamicField[];
  values: TicketFieldValuesRead;
}) {
  const queryClient = useQueryClient();
  const activeFieldNames = new Set(fields.map((field) => field.field_name));
  const historicalValues = values.custom_fields.filter(
    (value) => !activeFieldNames.has(value.field_name),
  );
  const valuesByName = new Map(values.custom_fields.map((field) => [field.field_name, field]));
  const defaults = Object.fromEntries(
    fields.map((field) => [field.field_name, valueForField(field, valuesByName)]),
  );
  const schema = makeSchema(fields);
  const form = useForm<FieldFormValues>({
    resolver: zodResolver(schema) as Resolver<FieldFormValues>,
    defaultValues: { custom_fields: defaults },
  });
  const mutation = useMutation({
    mutationFn: (payload: TicketFieldValuesUpdate) => updateTicketFieldValues(ticketId, payload),
    onSuccess: async (updatedValues) => {
      queryClient.setQueryData(ticketQueryKeys.fieldValues(ticketId), updatedValues);
      form.reset({
        custom_fields: Object.fromEntries(
          fields.map((field) => [field.field_name, valueForField(field, new Map(updatedValues.custom_fields.map((item) => [item.field_name, item])))]),
        ),
      });
      toast.success("Additional fields updated");
    },
    onError: notifyApiError,
  });

  const onSubmit = form.handleSubmit((formValues) => {
    const dirty = form.formState.dirtyFields.custom_fields ?? {};
    const changedNames = Object.keys(dirty);
    if (changedNames.length === 0) {
      toast.info("There are no additional-field changes to save.");
      return;
    }

    const payload: Record<string, DynamicScalar | null> = {};
    for (const name of changedNames) {
      const definition = fields.find((field) => field.field_name === name);
      const value = formValues.custom_fields[name];
      if (!definition || value === undefined) continue;
      if (definition.required && isBlank(value)) {
        form.setError(`custom_fields.${name}` as FieldPath<FieldFormValues>, {
          type: "required",
          message: "A value is required.",
        });
        return;
      }
      payload[name] = isBlank(value) ? null : typeof value === "string" ? value.trim() : value;
    }
    if (Object.keys(payload).length > 0) mutation.mutate({ custom_fields: payload });
  });

  return (
    <Card className="p-5 sm:p-6">
      <div className="mb-5">
        <h2 className="text-base font-semibold">Additional fields</h2>
        <p className="mt-1 text-sm text-muted-foreground">
          Only changed values are sent to the ticket fields endpoint.
        </p>
      </div>
      {fields.length === 0 ? (
        <p className="text-sm text-muted-foreground">No active dynamic fields are configured.</p>
      ) : (
        <form className="space-y-5" noValidate onSubmit={onSubmit}>
          <div className="grid gap-5 sm:grid-cols-2">
            {fields.map((field) => (
              <DynamicFieldInput control={form.control} definition={field} key={field.id} />
            ))}
          </div>
          <div className="flex justify-end border-t pt-4">
            <Button disabled={!form.formState.isDirty || mutation.isPending} type="submit">
              {mutation.isPending ? "Saving…" : "Save additional fields"}
            </Button>
          </div>
        </form>
      )}
      {historicalValues.length > 0 && (
        <section aria-label="Saved values for inactive fields" className="mt-5 border-t pt-4">
          <h3 className="text-sm font-semibold">Saved values for inactive fields</h3>
          <dl className="mt-3 grid gap-3 sm:grid-cols-2">
            {historicalValues.map((value) => (
              <div className="min-w-0 rounded-md bg-surface-muted/70 p-3" key={value.field_id}>
                <dt className="text-xs font-medium text-muted-foreground">{value.field_label}</dt>
                <dd className="mt-1 break-words text-sm">
                  {typeof value.field_value === "boolean"
                    ? value.field_value ? "Yes" : "No"
                    : String(value.field_value)}
                </dd>
              </div>
            ))}
          </dl>
        </section>
      )}
    </Card>
  );
}

export function TicketCustomFieldsEditor({ ticketId }: { ticketId: number }) {
  const definitions = useQuery({
    queryKey: fieldQueryKeys.active,
    queryFn: ({ signal }) => listDynamicFields(false, signal),
    staleTime: 60_000,
    retry: false,
  });
  const values = useQuery({
    queryKey: ticketQueryKeys.fieldValues(ticketId),
    queryFn: ({ signal }) => getTicketFieldValues(ticketId, signal),
    staleTime: 20_000,
    retry: false,
  });

  if (definitions.isPending || values.isPending) {
    return (
      <Card aria-busy="true" className="space-y-3 p-5" role="status">
        <div className="h-5 w-40 rounded bg-surface-muted motion-safe:animate-pulse" />
        <div className="h-10 rounded bg-surface-muted motion-safe:animate-pulse" />
      </Card>
    );
  }

  if (definitions.isError || values.isError) {
    const error = definitions.error ?? values.error;
    return (
      <Card className="flex flex-col items-start gap-3 p-5 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3" role="alert">
          <AlertCircle aria-hidden="true" className="mt-0.5 size-5 text-danger" />
          <div>
            <h2 className="text-sm font-semibold">Additional fields unavailable</h2>
            <p className="mt-1 text-sm text-muted-foreground">
              {error?.message ?? "Could not load ticket field values."}
            </p>
          </div>
        </div>
        <Button
          onClick={() => {
            void definitions.refetch();
            void values.refetch();
          }}
          variant="outline"
        >
          <RefreshCw aria-hidden="true" />Retry fields
        </Button>
      </Card>
    );
  }

  return (
    <DynamicFieldsForm
      fields={definitions.data ?? []}
      key={`${ticketId}-${definitions.dataUpdatedAt}-${values.dataUpdatedAt}`}
      ticketId={ticketId}
      values={values.data}
    />
  );
}