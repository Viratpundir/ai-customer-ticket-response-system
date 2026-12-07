import {
  Activity,
  BookOpenText,
  LayoutDashboard,
  Search,
  Settings2,
  SlidersHorizontal,
  TicketCheck,
  Tickets,
  type LucideIcon,
} from "lucide-react";
import { NavLink } from "react-router-dom";
import { cn } from "@/lib/utils";

interface NavigationItem {
  label: string;
  to: string;
  icon: LucideIcon;
  end?: boolean;
}

const sections: { label: string; items: NavigationItem[] }[] = [
  {
    label: "WORKSPACE",
    items: [
      { label: "Dashboard", to: "/", icon: LayoutDashboard, end: true },
      { label: "Tickets", to: "/tickets", icon: Tickets },
      { label: "Knowledge base", to: "/knowledge", icon: BookOpenText, end: true },
      { label: "Knowledge search", to: "/knowledge/search", icon: Search },
    ],
  },
  {
    label: "ADMINISTRATION",
    items: [
      { label: "Dynamic fields", to: "/fields", icon: SlidersHorizontal },
      { label: "System status", to: "/status", icon: Activity },
      { label: "Settings", to: "/settings", icon: Settings2 },
    ],
  },
];

export function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <div className="flex h-full flex-col">
      <div className="flex h-16 items-center gap-3 border-b px-5">
        <div className="grid size-8 place-items-center rounded-lg bg-primary text-primary-foreground">
          <TicketCheck aria-hidden="true" className="size-4" />
        </div>
        <div className="min-w-0">
          <p className="truncate text-sm font-bold">Support Ops</p>
          <p className="text-[11px] text-muted-foreground">AI Customer Response</p>
        </div>
      </div>

      <nav aria-label="Main navigation" className="flex-1 space-y-7 overflow-y-auto px-3 py-6">
        {sections.map((section) => (
          <section aria-label={section.label} key={section.label}>
            <p className="px-3 text-[10px] font-bold tracking-[0.12em] text-muted-foreground">
              {section.label}
            </p>
            <div className="mt-2 space-y-1">
              {section.items.map(({ label, to, icon: Icon, end }) => (
                <NavLink
                  aria-label={label}
                  end={end}
                  key={label}
                  onClick={onNavigate}
                  to={to}
                  className={({ isActive }) =>
                    cn(
                      "flex h-10 items-center gap-3 rounded-md px-3 text-sm font-medium text-muted-foreground transition-colors hover:bg-surface-muted hover:text-foreground",
                      isActive && "bg-accent text-accent-foreground",
                    )
                  }
                >
                  <Icon aria-hidden="true" className="size-4 shrink-0" />
                  <span>{label}</span>
                </NavLink>
              ))}
            </div>
          </section>
        ))}
      </nav>

      <div className="border-t p-4">
        <div className="rounded-md bg-surface-muted px-3 py-2.5">
          <p className="text-xs font-medium text-muted-foreground">Local support workspace</p>
        </div>
      </div>
    </div>
  );
}