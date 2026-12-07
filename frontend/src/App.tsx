import { lazy, Suspense } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "sonner";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { ThemeProvider } from "@/app/theme-provider";
import { useTheme } from "@/hooks/use-theme";
import { AppErrorBoundary } from "@/components/layout/AppErrorBoundary";
import { AppLayout } from "@/components/layout/AppLayout";
import { NotFoundPage } from "@/components/layout/NotFoundPage";

const DashboardPage = lazy(() =>
  import("@/features/dashboard/DashboardPage").then((module) => ({
    default: module.DashboardPage,
  })),
);
const TicketsPage = lazy(() =>
  import("@/features/tickets/TicketsPage").then((module) => ({
    default: module.TicketsPage,
  })),
);
const TicketCreatePage = lazy(() =>
  import("@/features/tickets/TicketCreatePage").then((module) => ({
    default: module.TicketCreatePage,
  })),
);
const TicketDetailPage = lazy(() =>
  import("@/features/tickets/TicketDetailPage").then((module) => ({
    default: module.TicketDetailPage,
  })),
);
const AIResponsePage = lazy(() =>
  import("@/features/tickets/AIResponsePage").then((module) => ({
    default: module.AIResponsePage,
  })),
);
const KnowledgePage = lazy(() =>
  import("@/features/knowledge/KnowledgePage").then((module) => ({
    default: module.KnowledgePage,
  })),
);
const KnowledgeSearchPage = lazy(() =>
  import("@/features/knowledge/KnowledgeSearchPage").then((module) => ({
    default: module.KnowledgeSearchPage,
  })),
);
const DynamicFieldsPage = lazy(() =>
  import("@/features/fields/DynamicFieldsPage").then((module) => ({
    default: module.DynamicFieldsPage,
  })),
);
const SystemStatusPage = lazy(() =>
  import("@/features/settings/SystemStatusPage").then((module) => ({
    default: module.SystemStatusPage,
  })),
);
const SettingsPage = lazy(() =>
  import("@/features/settings/SettingsPage").then((module) => ({
    default: module.SettingsPage,
  })),
);

function RouteLoading() {
  return (
    <div aria-busy="true" aria-label="Loading workspace section" className="space-y-4" role="status">
      <div className="h-8 w-48 rounded bg-surface-muted motion-safe:animate-pulse" />
      <div className="h-32 rounded-lg border bg-surface motion-safe:animate-pulse" />
    </div>
  );
}

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
      staleTime: 15_000,
    },
    mutations: { retry: 0 },
  },
});

export function AppRoutes() {
  return (
    <Suspense fallback={<RouteLoading />}>
      <Routes>
        <Route element={<AppLayout />}>
          <Route index element={<DashboardPage />} />
          <Route path="tickets" element={<TicketsPage />} />
          <Route path="tickets/new" element={<TicketCreatePage />} />
          <Route path="tickets/:ticketId/ai" element={<AIResponsePage />} />
          <Route path="tickets/:ticketId" element={<TicketDetailPage />} />
          <Route path="knowledge" element={<KnowledgePage />} />
          <Route path="knowledge/search" element={<KnowledgeSearchPage />} />
          <Route path="fields" element={<DynamicFieldsPage />} />
          <Route path="status" element={<SystemStatusPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
    </Suspense>
  );
}

function NotificationHost() {
  const { theme } = useTheme();
  return <Toaster closeButton position="top-right" theme={theme} />;
}

export default function App() {
  return (
    <ThemeProvider>
      <QueryClientProvider client={queryClient}>
        <AppErrorBoundary>
          <BrowserRouter>
            <AppRoutes />
          </BrowserRouter>
        </AppErrorBoundary>
        <NotificationHost />
      </QueryClientProvider>
    </ThemeProvider>
  );
}