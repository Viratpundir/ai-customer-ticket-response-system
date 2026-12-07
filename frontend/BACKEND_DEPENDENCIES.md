# Backend Dependencies for Frontend

- `GET /api/tickets/{ticket_id}` supports direct ticket reads; dynamic values remain available from the separate ticket-fields endpoint.
- `GET /api/tickets/{ticket_id}/rag-response` restores the latest saved RAG draft, accepted excerpts and citation mappings separately from the latest attempt's status. Older runs without a saved snapshot expose metadata only; missing citations are never reconstructed. Existing databases require the explicit snapshot migration documented in the backend README.
- The backend has no authentication or authorization. Frontend navigation is not a security boundary; privileged endpoints remain unprotected.
- The backend permits explicitly configured loopback browser origins through CORS. Vite can instead proxy same-origin `/api` requests. CORS is not authentication or authorization; keep the API bound to loopback.
- Server settings are environment-backed and have no public read/write settings API.

Do not call unimplemented endpoints or treat client-side route visibility as authorization.