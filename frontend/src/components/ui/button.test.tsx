import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Button } from "@/components/ui/button";

describe("Button", () => {
  it("supports keyboard focus and invokes its action", () => {
    const onClick = vi.fn();
    render(<Button onClick={onClick}>Create ticket</Button>);

    const button = screen.getByRole("button", { name: "Create ticket" });
    button.focus();
    fireEvent.click(button);

    expect(button).toHaveFocus();
    expect(onClick).toHaveBeenCalledOnce();
  });
});