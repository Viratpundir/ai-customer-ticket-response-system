import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import type { DynamicField, DynamicFieldCreateRequest, DynamicFieldType, DynamicScalar } from "@/types/api";

const types: DynamicFieldType[] = ["text", "textarea", "dropdown", "number", "date", "checkbox"];

export function DynamicFieldForm({ field, pending, error, onSave, onCancel }: {
  field: DynamicField | null;
  pending: boolean;
  error: string | null;
  onSave: (payload: DynamicFieldCreateRequest) => void;
  onCancel: () => void;
}) {
  const [name, setName] = useState(field?.field_name ?? "");
  const [label, setLabel] = useState(field?.field_label ?? "");
  const [type, setType] = useState<DynamicFieldType>(field?.field_type ?? "text");
  const [options, setOptions] = useState(field?.options?.join("\n") ?? "");
  const [defaultValue, setDefaultValue] = useState(field?.default_value === null || field?.default_value === undefined ? "" : String(field.default_value));
  const [required, setRequired] = useState(field?.required ?? false);
  const [active, setActive] = useState(field?.is_active ?? true);
  const [order, setOrder] = useState(String(field?.display_order ?? 0));
  const [placeholder, setPlaceholder] = useState(field?.placeholder ?? "");
  const [description, setDescription] = useState(field?.description ?? "");
  const [validationError, setValidationError] = useState<string | null>(null);

  const submit = () => {
    const cleanName = name.trim();
    const cleanLabel = label.trim();
    const optionValues = options.split(/\r?\n/).map((value) => value.trim()).filter(Boolean);
    const orderValue = Number(order);
    let parsedDefault: DynamicScalar | null = defaultValue.trim() === "" ? null : defaultValue.trim();
    if (!/^[a-z][a-z0-9_]*$/.test(cleanName) || cleanName.length > 100) return setValidationError("Field name must start with a lowercase letter and contain only lowercase letters, numbers, or underscores.");
    if (!cleanLabel || cleanLabel.length > 150) return setValidationError("A label of 150 characters or fewer is required.");
    if (!Number.isSafeInteger(orderValue) || orderValue < 0 || !order.trim()) return setValidationError("Display order must be a non-negative integer.");
    if (type === "dropdown" && (optionValues.length === 0 || optionValues.length > 100 || optionValues.some((option) => option.length > 200) || new Set(optionValues.map((option) => option.toLocaleLowerCase())).size !== optionValues.length)) return setValidationError("Provide 1 to 100 unique dropdown options, each at most 200 characters.");
    if (type === "number" && parsedDefault !== null) {
      const number = Number(parsedDefault);
      if (!Number.isFinite(number)) return setValidationError("The default must be a finite number.");
      parsedDefault = number;
    }
    if (type === "checkbox" && parsedDefault !== null) parsedDefault = parsedDefault === "true";
    if (type === "dropdown" && parsedDefault !== null && !optionValues.includes(String(parsedDefault))) return setValidationError("The default must match a dropdown option.");
    if (type === "date" && parsedDefault !== null) {
      const date = new Date(`${parsedDefault}T00:00:00.000Z`);
      if (!/^\d{4}-\d{2}-\d{2}$/.test(String(parsedDefault)) || Number.isNaN(date.getTime()) || date.toISOString().slice(0, 10) !== parsedDefault) return setValidationError("The default must be a valid date.");
    }
    setValidationError(null);
    onSave({
      field_name: cleanName, field_label: cleanLabel, field_type: type,
      options: type === "dropdown" ? optionValues : null,
      default_value: parsedDefault, required, is_active: active, display_order: orderValue,
      placeholder: placeholder.trim() || null, description: description.trim() || null,
    });
  };

  return (
    <form className="space-y-4" noValidate onSubmit={(event) => { event.preventDefault(); submit(); }}>
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-2"><Label htmlFor="field-name">Field name</Label><Input id="field-name" maxLength={100} onChange={(event) => setName(event.currentTarget.value)} value={name} /></div>
        <div className="space-y-2"><Label htmlFor="field-label">Label</Label><Input id="field-label" maxLength={150} onChange={(event) => setLabel(event.currentTarget.value)} value={label} /></div>
        <div className="space-y-2"><Label htmlFor="field-type">Type</Label><select className="h-10 w-full rounded-md border bg-surface px-3 text-sm" id="field-type" onChange={(event) => { setType(event.currentTarget.value as DynamicFieldType); setDefaultValue(""); }} value={type}>{types.map((item) => <option key={item} value={item}>{item}</option>)}</select></div>
        <div className="space-y-2"><Label htmlFor="field-order">Display order</Label><Input id="field-order" min={0} onChange={(event) => setOrder(event.currentTarget.value)} type="number" value={order} /></div>
        {type === "dropdown" && <div className="space-y-2 sm:col-span-2"><Label htmlFor="field-options">Options, one per line</Label><Textarea id="field-options" onChange={(event) => setOptions(event.currentTarget.value)} value={options} /></div>}
        <div className="space-y-2"><Label htmlFor="field-default">Default value</Label>{type === "checkbox" ? <select className="h-10 w-full rounded-md border bg-surface px-3 text-sm" id="field-default" onChange={(event) => setDefaultValue(event.currentTarget.value)} value={defaultValue}><option value="">No default</option><option value="true">Checked</option><option value="false">Unchecked</option></select> : <Input id="field-default" onChange={(event) => setDefaultValue(event.currentTarget.value)} type={type === "number" ? "number" : type === "date" ? "date" : "text"} value={defaultValue} />}</div>
        <div className="space-y-2"><Label htmlFor="field-placeholder">Placeholder</Label><Input id="field-placeholder" maxLength={300} onChange={(event) => setPlaceholder(event.currentTarget.value)} value={placeholder} /></div>
        <div className="space-y-2 sm:col-span-2"><Label htmlFor="field-description">Description</Label><Textarea id="field-description" maxLength={2000} onChange={(event) => setDescription(event.currentTarget.value)} value={description} /></div>
        <label className="flex items-center gap-2 text-sm"><input checked={required} onChange={(event) => setRequired(event.currentTarget.checked)} type="checkbox" />Required</label>
        <label className="flex items-center gap-2 text-sm"><input checked={active} onChange={(event) => setActive(event.currentTarget.checked)} type="checkbox" />Active</label>
      </div>
      {(validationError || error) && <p className="break-words text-sm text-danger" role="alert">{validationError ?? error}</p>}
      <div className="flex flex-col-reverse justify-end gap-2 border-t pt-4 sm:flex-row"><Button disabled={pending} onClick={onCancel} type="button" variant="outline">Cancel</Button><Button disabled={pending} type="submit">{pending ? "Saving..." : field ? "Save field" : "Create field"}</Button></div>
    </form>
  );
}