import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DynamicFieldForm } from "@/features/fields/DynamicFieldForm";
import { DynamicFieldsPage } from "@/features/fields/DynamicFieldsPage";
import { createDynamicField, deactivateDynamicField, listDynamicFields, updateDynamicField } from "@/services/fields";
import type { DynamicField, DynamicFieldType } from "@/types/api";

vi.mock("@/services/fields", () => ({ listDynamicFields: vi.fn(), createDynamicField: vi.fn(), updateDynamicField: vi.fn(), deactivateDynamicField: vi.fn() }));

const field: DynamicField = {
  id: 1, field_name: "service_region", field_label: "Service region", field_type: "dropdown",
  required: true, options: ["north", "south"], default_value: "north", placeholder: null,
  description: null, is_active: true, display_order: 1, created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z",
};

function renderPage() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return { queryClient, ...render(<QueryClientProvider client={queryClient}><DynamicFieldsPage /></QueryClientProvider>) };
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(listDynamicFields).mockResolvedValue([]);
  vi.mocked(createDynamicField).mockResolvedValue(field);
  vi.mocked(updateDynamicField).mockResolvedValue(field);
  vi.mocked(deactivateDynamicField).mockResolvedValue(undefined);
});
afterEach(() => cleanup());

describe("dynamic field administration", () => {
  it("loads all field definitions without mutating them", async () => {
    vi.mocked(listDynamicFields).mockResolvedValue([field, { ...field, id: 2, field_name: "old_region", field_label: "Old region", is_active: false }]);
    renderPage();
    expect(await screen.findByText("Service region")).toBeInTheDocument();
    expect(screen.getByText("Inactive")).toBeInTheDocument();
    expect(listDynamicFields).toHaveBeenCalledWith(true, expect.any(AbortSignal));
    expect(createDynamicField).not.toHaveBeenCalled();
    expect(deactivateDynamicField).not.toHaveBeenCalled();
  });

  it("creates a typed dropdown and invalidates field queries", async () => {
    const user = userEvent.setup();
    const { queryClient } = renderPage();
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    await user.click(screen.getByRole("button", { name: "Create field" }));
    const dialog = screen.getByRole("dialog");
    await user.type(within(dialog).getByLabelText("Field name"), "service_region");
    await user.type(within(dialog).getByLabelText("Label"), "Service region");
    await user.selectOptions(within(dialog).getByLabelText("Type"), "dropdown");
    await user.type(within(dialog).getByLabelText("Options, one per line"), "north\nsouth");
    await user.type(within(dialog).getByLabelText("Default value"), "north");
    await user.click(within(dialog).getByLabelText("Required"));
    await user.click(within(dialog).getByRole("button", { name: "Create field" }));
    await waitFor(() => expect(createDynamicField).toHaveBeenCalledWith(expect.objectContaining({ field_name: "service_region", field_type: "dropdown", options: ["north", "south"], default_value: "north", required: true })));
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ["fields"] });
  });

  it("rejects duplicate dropdown options before making a request", async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(screen.getByRole("button", { name: "Create field" }));
    const dialog = screen.getByRole("dialog");
    await user.type(within(dialog).getByLabelText("Field name"), "region");
    await user.type(within(dialog).getByLabelText("Label"), "Region");
    await user.selectOptions(within(dialog).getByLabelText("Type"), "dropdown");
    await user.type(within(dialog).getByLabelText("Options, one per line"), "North\nnorth");
    await user.click(within(dialog).getByRole("button", { name: "Create field" }));
    expect(within(dialog).getByRole("alert")).toHaveTextContent("unique dropdown options");
    expect(createDynamicField).not.toHaveBeenCalled();
  });

  it("confirms deactivation and preserves history", async () => {
    vi.mocked(listDynamicFields).mockResolvedValue([field]);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Deactivate Service region" }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText(/values remain available as history/)).toBeInTheDocument();
    expect(deactivateDynamicField).not.toHaveBeenCalled();
    await user.click(within(dialog).getByRole("button", { name: "Deactivate field" }));
    await waitFor(() => expect(deactivateDynamicField).toHaveBeenCalledWith(1));
  });

  it("edits an existing definition through the update endpoint", async () => {
    vi.mocked(listDynamicFields).mockResolvedValue([field]);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Edit Service region" }));
    const dialog = screen.getByRole("dialog");
    await user.clear(within(dialog).getByLabelText("Label"));
    await user.type(within(dialog).getByLabelText("Label"), "Support region");
    await user.click(within(dialog).getByRole("button", { name: "Save field" }));
    await waitFor(() => expect(updateDynamicField).toHaveBeenCalledWith(1, expect.objectContaining({ field_label: "Support region" })));
  });

  it("reactivates an inactive definition", async () => {
    vi.mocked(listDynamicFields).mockResolvedValue([{ ...field, is_active: false }]);
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Reactivate Service region" }));
    await waitFor(() => expect(updateDynamicField).toHaveBeenCalledWith(1, { is_active: true }));
  });

  it("shows server errors without discarding the editor", async () => {
    vi.mocked(createDynamicField).mockRejectedValueOnce(new Error("Duplicate field"));
    const user = userEvent.setup();
    renderPage();
    await user.click(screen.getByRole("button", { name: "Create field" }));
    const dialog = screen.getByRole("dialog");
    await user.type(within(dialog).getByLabelText("Field name"), "region");
    await user.type(within(dialog).getByLabelText("Label"), "Region");
    await user.click(within(dialog).getByRole("button", { name: "Create field" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("Duplicate field");
    expect(within(dialog).getByLabelText("Field name")).toHaveValue("region");
  });

  it("retries unavailable definitions", async () => {
    vi.mocked(listDynamicFields).mockRejectedValueOnce(new Error("Offline")).mockResolvedValue([field]);
    const user = userEvent.setup();
    renderPage();
    expect(await screen.findByText("Fields unavailable: Offline")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("Service region")).toBeInTheDocument();
  });

  it.each<DynamicFieldType>(["text", "textarea", "dropdown", "number", "date", "checkbox"])("offers the %s field type", async (type) => {
    const user = userEvent.setup();
    render(<DynamicFieldForm field={null} pending={false} error={null} onSave={vi.fn()} onCancel={vi.fn()} />);
    await user.selectOptions(screen.getByLabelText("Type"), type);
    expect(screen.getByLabelText("Type")).toHaveValue(type);
  });

  it("sends a checkbox default as a boolean", async () => {
    const user = userEvent.setup();
    const onSave = vi.fn();
    render(<DynamicFieldForm field={null} pending={false} error={null} onSave={onSave} onCancel={vi.fn()} />);
    await user.type(screen.getByLabelText("Field name"), "approved");
    await user.type(screen.getByLabelText("Label"), "Approved");
    await user.selectOptions(screen.getByLabelText("Type"), "checkbox");
    await user.selectOptions(screen.getByLabelText("Default value"), "false");
    await user.click(screen.getByRole("button", { name: "Create field" }));
    expect(onSave).toHaveBeenCalledWith(expect.objectContaining({ default_value: false, field_type: "checkbox" }));
  });

  it("sends a numeric default as a number", async () => {
    const user = userEvent.setup();
    const onSave = vi.fn();
    render(<DynamicFieldForm field={null} pending={false} error={null} onSave={onSave} onCancel={vi.fn()} />);
    await user.type(screen.getByLabelText("Field name"), "quantity");
    await user.type(screen.getByLabelText("Label"), "Quantity");
    await user.selectOptions(screen.getByLabelText("Type"), "number");
    await user.type(screen.getByLabelText("Default value"), "12.5");
    await user.click(screen.getByRole("button", { name: "Create field" }));
    expect(onSave).toHaveBeenCalledWith(expect.objectContaining({ default_value: 12.5, field_type: "number" }));
  });
});