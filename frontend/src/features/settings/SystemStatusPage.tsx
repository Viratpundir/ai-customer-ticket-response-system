import { SystemOverview } from "@/features/dashboard/DashboardPage";

export function SystemStatusPage() {
  return (
    <div className="space-y-7"><header><p className="text-xs font-bold tracking-widest text-primary">ADMINISTRATION</p><h1 className="mt-2 text-2xl font-bold sm:text-[30px]">System status</h1></header><SystemOverview /><p className="text-xs text-muted-foreground">Index compatibility does not establish freshness or retrieval quality.</p></div>
  );
}