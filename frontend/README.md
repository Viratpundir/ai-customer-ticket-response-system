# Support Operations Frontend

React 19, TypeScript, Vite, Tailwind CSS v4, React Router, and TanStack Query foundation for the AI Customer Ticket Response System.

## Run

```powershell
npm ci
npm run dev
```

Set `VITE_API_BASE_URL` in the frontend environment to the API root. The local default is `http://127.0.0.1:8000/api`; same-origin deployments can use `/api`. No authentication is assumed.

For an isolated development backend, enable the Vite proxy in the server process:

```powershell
$env:VITE_API_BASE_URL = "/api"
$env:DEV_API_PROXY_TARGET = "http://127.0.0.1:8001"
npm run dev -- --port 5174 --strictPort
```

The proxy preserves the `/api` prefix and is not used by production builds.

Knowledge search sends text only after explicit submission. The backend embeds it locally and applies its configured threshold; an unset threshold is shown as unassessed. Search never synchronizes or rebuilds the index.

The backend defaults to a 10 MB upload limit and does not expose the configured limit through a read-only frontend configuration API. The frontend can set `VITE_KNOWLEDGE_MAX_UPLOAD_MB` as an optional client-side alignment, but the backend remains authoritative. Keep both values synchronized; a mismatched frontend value may reject files the server allows or allow selection of files the server rejects.

## Quality checks

```powershell
npm run build
npm run lint
npm run typecheck
npm run test
```

See [BACKEND_DEPENDENCIES.md](BACKEND_DEPENDENCIES.md) for missing backend read/security capabilities. DTOs in `src/types/api.ts` mirror the current FastAPI Pydantic response fields; regenerate/review them when backend schemas change.