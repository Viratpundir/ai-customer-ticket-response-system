import type { LucideIcon } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";

interface PagePlaceholderProps {
  eyebrow: string;
  title: string;
  description: string;
  icon: LucideIcon;
  capabilities: string[];
}

export function PagePlaceholder({
  eyebrow,
  title,
  description,
  icon: Icon,
  capabilities,
}: PagePlaceholderProps) {
  return (
    <div className="space-y-7">
      <div className="max-w-3xl space-y-2">
        <p className="text-xs font-bold tracking-widest text-primary">{eyebrow}</p>
        <h1 className="text-2xl font-bold sm:text-[30px]">{title}</h1>
        <p className="text-sm leading-6 text-muted-foreground sm:text-base">{description}</p>
      </div>

      <Card className="max-w-4xl">
        <CardHeader className="flex-row items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="grid size-10 shrink-0 place-items-center rounded-lg bg-accent text-accent-foreground">
              <Icon aria-hidden="true" className="size-5" />
            </div>
            <div className="space-y-1">
              <CardTitle>Workspace section ready</CardTitle>
              <CardDescription>
                This page is a structural shell. Live data and actions will be connected in a
                later phase.
              </CardDescription>
            </div>
          </div>
          <Badge className="hidden sm:inline-flex" variant="neutral">Foundation</Badge>
        </CardHeader>
        <CardContent>
          <div className="grid gap-3 border-t pt-4 sm:grid-cols-2">
            {capabilities.map((capability, index) => (
              <div className="flex items-start gap-3 rounded-md bg-surface-muted/70 p-3" key={capability}>
                <span className="mt-0.5 grid size-5 shrink-0 place-items-center rounded-full border bg-surface text-[10px] font-bold text-muted-foreground">
                  {index + 1}
                </span>
                <p className="text-sm leading-5 text-muted-foreground">{capability}</p>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}