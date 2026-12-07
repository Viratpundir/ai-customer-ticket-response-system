# Backend Dependencies for Frontend

- `GET /api/tickets/{ticket_id}` supports direct ticket reads; dynamic values remain available from the separate ticket-fields endpoint.
- No RAG run-history read endpoint is implemented. A generated run can be displayed from the generation response, but cannot be reloaded later through the public API.
- The backend has no authentication or authorization. Frontend navigation is not a security boundary; privileged endpoints remain unprotected.
- The backend has no CORS middleware. Use same-origin deployment/proxying or add explicit backend CORS configuration before serving the UI from another origin.
- Server settings are environment-backed and have no public read/write settings API.

Do not call unimplemented endpoints or treat client-side route visibility as authorization.