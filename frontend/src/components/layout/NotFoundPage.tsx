import { ArrowLeft, CircleHelp } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export function NotFoundPage() {
  return (
    <div className="grid min-h-[60vh] place-items-center">
      <Card className="w-full max-w-md">
        <CardHeader>
          <div className="mb-2 grid size-10 place-items-center rounded-lg bg-surface-muted text-muted-foreground">
            <CircleHelp aria-hidden="true" className="size-5" />
          </div>
          <CardTitle>Page not found</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-sm text-muted-foreground">This route is not part of the support workspace.</p>
          <Button asChild variant="outline">
            <Link to="/"><ArrowLeft aria-hidden="true" />Return to dashboard</Link>
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}