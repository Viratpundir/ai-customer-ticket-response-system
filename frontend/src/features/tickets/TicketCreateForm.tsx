import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, LoaderCircle } from "lucide-react";
import { useMemo } from "react";
import { Controller, useForm, type FieldPath, type Resolver } from "react-hook-form";
import { Link, useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { z } from "zod";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { notifyApiError } from "@/hooks/use-api-error";
import { createTicket } from "@/services/tickets";
import { ticketQueryKeys } from "@/features/tickets/query-keys";
import { startSolutionPrediction } from "@/features/tickets/solution-prediction";
import type {
  DynamicField,
  DynamicScalar,
  TicketCategory,
  TicketCreateRequest,
  TicketPriority,
} from "@/types/api";

const CATEGORY_OPTIONS: { value: TicketCategory; label: string }[] = [
  { value: "account_access", label: "Account access" },
  { value: "billing", label: "Billing" },
  { value: "technical_issue", label: "Technical issue" },
  { value: "product_inquiry", label: "Product inquiry" },
  { value: "general_inquiry", label: "General inquiry" },
];

const PRIORITY_OPTIONS: TicketPriority[] = ["low", "medium", "high", "critical", "urgent"];
const dynamicScalarSchema = z.union([z.string(), z.number().finite(), z.boolean()]);

interface TicketCreateFormValues {
  customer_name: string;
  subject: string;
  description: string;
  category: TicketCategory;
  priority: TicketPriority;
  custom_fields: Record<string, DynamicScalar | null | undefined>;
}

function validISODate(value: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const parsed = new Date(`${value}T00:00:00.000Z`);
  return !Number.isNaN(parsed.getTime()) && parsed.toISOString().slice(0, 10) === value;
}

function buildTicketSchema(fields: DynamicField[]) {
  return z.object({
    customer_name: z.string().trim().min(1, "Customer name is required.").max(200),
    subject: z.string().trim().min(1, "Subject is required.").max(300),
    description: z.string().trim().min(1, "Description is required.").max(10_000),
    category: z.enum(CATEGORY_OPTIONS.map((item) => item.value) as [TicketCategory, ...TicketCategory[]]),
    priority: z.enum(PRIORITY_OPTIONS),
    custom_fields: z.record(
      z.string(),
      dynamicScalarSchema.nullable().optional(),
    ),
  }).superRefine((values, context) => {
    for (const definition of fields) {
      const value = values.custom_fields[definition.field_name];
      const blank =
        value === undefined ||
        value === null ||
        (typeof value === "string" && value.trim() === "");

      if (blank) {
        if (definition.required && definition.default_value === null) {
          context.addIssue({
            code: "custom",
            path: ["custom_fields", definition.field_name],
            message: "A value is required.",
          });
        }
        continue;
      }

      const stringField = ["text", "textarea", "dropdown", "date"].includes(
        definition.field_type,
      );
      const validType =
        (stringField && typeof value === "string") ||
        (definition.field_type === "number" && typeof value === "number" && Number.isFinite(value)) ||
        (definition.field_type === "checkbox" && typeof value === "boolean");
      if (!validType) {
        context.addIssue({
          code: "custom",
          path: ["custom_fields", definition.field_name],
          message: "Enter a value that matches this field type.",
        });
      } else if (
        definition.field_type === "dropdown" &&
        !definition.options?.includes(value as string)
      ) {
        context.addIssue({
          code: "custom",
          path: ["custom_fields", definition.field_name],
          message: "Select one of the configured options.",
        });
      } else if (definition.field_type === "date" && !validISODate(value as string)) {
        context.addIssue({
          code: "custom",
          path: ["custom_fields", definition.field_name],
          message: "Enter a valid date in YYYY-MM-DD format.",
        });
      }
    }
  });
}

function initialDynamicValue(field: DynamicField): DynamicScalar | "" {
  if (field.default_value !== null) return field.default_value;
  return field.field_type === "checkbox" ? false : "";
}

function DynamicFieldControl({
  definition,
  control,
}: {
  definition: DynamicField;
  control: ReturnType<typeof useForm<TicketCreateFormValues>>["control"];
}) {
  const id = `custom-field-${definition.field_name}`;
  const name = `custom_fields.${definition.field_name}` as FieldPath<TicketCreateFormValues>;

  return (
    <Controller
      control={control}
      name={name}
      render={({ field, fieldState }) => {
        const errorId = `${id}-error`;
        const value = field.value;
        const textValue = typeof value === "string" || typeof value === "number" ? String(value) : "";
        const controlProps = {
          id,
          "aria-invalid": Boolean(fieldState.error),
          "aria-describedby": fieldState.error ? errorId : undefined,
          name: field.name,
          onBlur: field.onBlur,
          ref: field.ref,
        };

        let input;
        if (definition.field_type === "checkbox") {
          input = (
            <input
              {...controlProps}
              checked={value === true}
              className="size-4 rounded border-border accent-primary"
              onChange={(event) => field.onChange(event.currentTarget.checked)}
              type="checkbox"
            />
          );
        } else if (definition.field_type === "dropdown") {
          input = (
            <select
              {...controlProps}
              className="h-10 w-full rounded-md border bg-surface px-3 text-sm"
              onChange={(event) => field.onChange(event.currentTarget.value)}
              value={textValue}
            >
              <option value="">Select an option</option>
              {(definition.options ?? []).map((option) => (
                <option key={option} value={option}>{option}</option>
              ))}
            </select>
          );
        } else if (definition.field_type === "textarea") {
          input = (
            <Textarea
              {...controlProps}
              onChange={(event) => field.onChange(event.currentTarget.value)}
              placeholder={definition.placeholder ?? undefined}
              value={textValue}
            />
          );
        } else {
          input = (
            <Input
              {...controlProps}
              onChange={(event) => {
                const rawValue = event.currentTarget.value;
                if (definition.field_type === "number") {
                  field.onChange(rawValue === "" ? null : Number(rawValue));
                } else {
                  field.onChange(rawValue);
                }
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
              {input}
              <Label htmlFor={id}>
                {definition.field_label}
                {definition.required && <span aria-hidden="true" className="ml-1 text-danger">*</span>}
              </Label>
            </div>
            {definition.description && (
              <p className="text-xs text-muted-foreground">{definition.description}</p>
            )}
            {fieldState.error && (
              <p className="text-xs text-danger" id={errorId}>{fieldState.error.message}</p>
            )}
          </div>
        );
      }}
    />
  );
}

export function TicketCreateForm({ fields }: { fields: DynamicField[] }) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const schema = useMemo(() => buildTicketSchema(fields), [fields]);
  const form = useForm<TicketCreateFormValues>({
    resolver: zodResolver(schema) as Resolver<TicketCreateFormValues>,
    defaultValues: {
      customer_name: "",
      subject: "",
      description: "",
      category: "general_inquiry",
      priority: "medium",
      custom_fields: Object.fromEntries(
        fields.map((field) => [field.field_name, initialDynamicValue(field)]),
      ),
    },
  });

  const mutation = useMutation({
    mutationFn: (payload: TicketCreateRequest) => createTicket(payload),
    onSuccess: (ticket) => {
      queryClient.setQueryData(ticketQueryKeys.detail(ticket.id), ticket);
      void queryClient.invalidateQueries({ queryKey: ticketQueryKeys.lists() });
      toast.success(`${ticket.ticket_number} created`);
      startSolutionPrediction(queryClient, ticket, "automatic");
      navigate(`/tickets/${ticket.id}`, { state: { ticket } });
    },
    onError: notifyApiError,
  });

  const onSubmit = form.handleSubmit((values) => {
    const customFields = Object.fromEntries(
      Object.entries(values.custom_fields).flatMap(([fieldName, value]) => {
        if (value === undefined || value === null || value === "") return [];
        if (typeof value === "string" && value.trim() === "") return [];
        return [[fieldName, typeof value === "string" ? value.trim() : value]];
      }),
    );
    mutation.mutate({
      customer_name: values.customer_name,
      subject: values.subject,
      description: values.description,
      category: values.category,
      priority: values.priority,
      custom_fields: customFields,
    });
  });

  return (
    <form className="max-w-4xl space-y-5" noValidate onSubmit={onSubmit}>
      <Card className="p-5 sm:p-6">
        <div className="grid gap-5 sm:grid-cols-2">
          <div className="space-y-2">
            <Label htmlFor="customer_name">Customer name <span aria-hidden="true" className="text-danger">*</span></Label>
            <Input autoComplete="name" id="customer_name" maxLength={200} {...form.register("customer_name")} aria-invalid={Boolean(form.formState.errors.customer_name)} aria-describedby="customer_name-error" />
            {form.formState.errors.customer_name && <p className="text-xs text-danger" id="customer_name-error">{form.formState.errors.customer_name.message}</p>}
          </div>
          <div className="space-y-2">
            <Label htmlFor="category">Category <span aria-hidden="true" className="text-danger">*</span></Label>
            <select className="h-10 w-full rounded-md border bg-surface px-3 text-sm" id="category" {...form.register("category")} aria-invalid={Boolean(form.formState.errors.category)} aria-describedby="category-error">
              {CATEGORY_OPTIONS.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
            </select>
            {form.formState.errors.category && <p className="text-xs text-danger" id="category-error">{form.formState.errors.category.message}</p>}
          </div>
          <div className="space-y-2">
            <Label htmlFor="subject">Subject <span aria-hidden="true" className="text-danger">*</span></Label>
            <Input id="subject" maxLength={300} {...form.register("subject")} aria-invalid={Boolean(form.formState.errors.subject)} aria-describedby="subject-error" />
            {form.formState.errors.subject && <p className="text-xs text-danger" id="subject-error">{form.formState.errors.subject.message}</p>}
          </div>
          <div className="space-y-2">
            <Label htmlFor="priority">Priority <span aria-hidden="true" className="text-danger">*</span></Label>
            <select className="h-10 w-full rounded-md border bg-surface px-3 text-sm" id="priority" {...form.register("priority")} aria-invalid={Boolean(form.formState.errors.priority)} aria-describedby="priority-error">
              {PRIORITY_OPTIONS.map((priority) => <option key={priority} value={priority}>{priority}</option>)}
            </select>
            {form.formState.errors.priority && <p className="text-xs text-danger" id="priority-error">{form.formState.errors.priority.message}</p>}
          </div>
          <div className="space-y-2 sm:col-span-2">
            <Label htmlFor="description">Description <span aria-hidden="true" className="text-danger">*</span></Label>
            <Textarea id="description" maxLength={10_000} {...form.register("description")} aria-invalid={Boolean(form.formState.errors.description)} aria-describedby="description-error" />
            <div className="flex justify-between gap-3">
              {form.formState.errors.description
                ? <p className="text-xs text-danger" id="description-error">{form.formState.errors.description.message}</p>
                : <span aria-hidden="true" id="description-error" />}
              <span className="text-xs text-muted-foreground">Up to 10,000 characters</span>
            </div>
          </div>
        </div>
      </Card>

      {fields.length > 0 && (
        <Card className="p-5 sm:p-6">
          <div className="mb-5">
            <h2 className="text-base font-semibold">Additional fields</h2>
            <p className="mt-1 text-sm text-muted-foreground">
              Required fields without defaults must be completed.
            </p>
          </div>
          <div className="grid gap-5 sm:grid-cols-2">
            {fields.map((field) => (
              <DynamicFieldControl control={form.control} definition={field} key={field.id} />
            ))}
          </div>
        </Card>
      )}

      {form.formState.errors.custom_fields?.root?.message && (
        <p className="text-sm text-danger" role="alert">{form.formState.errors.custom_fields.root.message}</p>
      )}
      <div className="flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
        <Button asChild variant="outline"><Link to="/tickets"><ArrowLeft aria-hidden="true" />Cancel</Link></Button>
        <Button disabled={mutation.isPending || form.formState.isSubmitting} type="submit">
          {mutation.isPending ? <LoaderCircle aria-hidden="true" className="motion-safe:animate-spin" /> : null}
          {mutation.isPending ? "Creating…" : "Create ticket"}
        </Button>
      </div>
    </form>
  );
}