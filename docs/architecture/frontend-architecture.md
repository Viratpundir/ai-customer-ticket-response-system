# Frontend Architecture

The frontend is a React 19/Vite application using React Router, TanStack Query, React Hook Form, Zod, and Tailwind CSS.

## Structure

- `src/app/`: theme provider and application-level theme state.
- `src/components/`: shared layout and UI primitives.
- `src/features/`: dashboard, tickets, knowledge, fields, and settings workflows.
- `src/hooks/`: shared API-error and theme hooks.
- `src/lib/`: utility functions.
- `src/services/`: API clients.
- `src/test/`: Vitest setup.
- `src/types/`: frontend API contracts.

## Communication

Vite proxies `/api` to `DEV_API_PROXY_TARGET` when configured. Production builds use `VITE_API_BASE_URL` directly. TanStack Query owns server-data caching and invalidation.

## Human review

Ticket pages fetch current ticket state before opening final-response confirmation. Review tokens and ticket timestamps are sent to the backend. AI mutations refresh the full ticket rather than retaining stale review metadata. Changed content invalidates an open preview; a 409 refreshes the ticket and requires renewed review without automatically resubmitting. Unsaved editor text is preserved during in-page conflicts, not autosaved across reloads.

## RAG history

The RAG panel hydrates the saved result through the history GET endpoint after
reload. It keeps the original RAG draft, accepted excerpts and source/citation
mapping separate from later human edits. Legacy incomplete snapshots are
labelled unavailable; citations are never reconstructed. Abstention messages
use backend reasons rather than guessing from threshold values or HTTP status.
