import { Menu, Moon, Sun } from "lucide-react";
import { useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { useTheme } from "@/hooks/use-theme";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Sidebar } from "@/components/layout/Sidebar";

const routeTitles: [string, string][] = [
  ["/tickets/new", "Create ticket"],
  ["/tickets/", "Ticket workspace"],
  ["/tickets", "Tickets"],
  ["/knowledge/search", "Knowledge search"],
  ["/knowledge", "Knowledge base"],
  ["/fields", "Dynamic fields"],
  ["/status", "System status"],
  ["/settings", "Settings"],
  ["/", "Dashboard"],
];

function titleForPath(pathname: string): string {
  if (pathname === "/tickets/new") return "Create ticket";
  if (pathname.endsWith("/ai")) return "AI response workspace";
  if (/^\/tickets\/[^/]+$/.test(pathname)) return "Ticket details";
  return routeTitles.find(([prefix]) =>
    prefix === "/" ? pathname === "/" : pathname.startsWith(prefix),
  )?.[1] ?? "Support workspace";
}

function ThemeButton() {
  const { theme, toggleTheme } = useTheme();
  const Icon = theme === "dark" ? Sun : Moon;
  const label = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
  return (
    <Button
      aria-label={label}
      className="text-muted-foreground"
      onClick={toggleTheme}
      size="icon"
      title={label}
      variant="ghost"
    >
      <Icon aria-hidden="true" />
    </Button>
  );
}

export function AppLayout() {
  const { pathname } = useLocation();
  const [mobileNavigationOpen, setMobileNavigationOpen] = useState(false);

  return (
    <div className="min-h-screen bg-background md:flex">
      <aside className="fixed inset-y-0 left-0 z-20 hidden w-63 border-r bg-surface md:block">
        <Sidebar />
      </aside>

      <div className="min-w-0 flex-1 md:pl-63">
        <header className="sticky top-0 z-10 flex h-16 items-center justify-between border-b bg-surface/95 px-4 backdrop-blur sm:px-6 lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <Dialog open={mobileNavigationOpen} onOpenChange={setMobileNavigationOpen}>
              <DialogTrigger asChild>
                <Button aria-label="Open navigation" className="md:hidden" size="icon" variant="ghost">
                  <Menu aria-hidden="true" />
                </Button>
              </DialogTrigger>
              <DialogContent closeLabel="Close navigation">
                <DialogTitle className="sr-only">Main navigation</DialogTitle>
                <DialogDescription className="sr-only">
                  Navigate the support workspace.
                </DialogDescription>
                <Sidebar onNavigate={() => setMobileNavigationOpen(false)} />
              </DialogContent>
            </Dialog>
            <div aria-hidden="true" className="hidden h-5 w-px bg-border sm:block" />
            <p className="truncate text-sm font-semibold">{titleForPath(pathname)}</p>
          </div>
          <div className="flex items-center gap-2">
            <span className="hidden text-xs text-muted-foreground sm:inline">Local workspace</span>
            <ThemeButton />
          </div>
        </header>

        <main className="mx-auto w-full max-w-360 px-4 py-7 sm:px-6 sm:py-9 lg:px-10">
          <div className="page-enter"><Outlet /></div>
        </main>
      </div>
    </div>
  );
}