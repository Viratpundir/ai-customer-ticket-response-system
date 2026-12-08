import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiRequest } from "@/services/api";
import { embedKnowledgeDocument, getKnowledgeDocument, rebuildVectorIndex, syncVectorIndex, uploadKnowledgeDocument } from "@/services/knowledge";

afterEach(() => vi.unstubAllGlobals());

describe("API audit failure diagnostics", () => {
  it("preserves audit loss and its original validation error without reporting success", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({
      detail: "RAG audit could not be saved.",
      error_code: "audit_persistence_failed",
      original_error_code: "missing_required_citations",
      audit_persisted: false,
    }), { status: 500 })));
    await expect(apiRequest("/tickets/1/generate-rag-response", { method: "POST" })).rejects.toMatchObject({
      name: "ApiError", status: 500, code: "audit_persistence_failed",
      originalErrorCode: "missing_required_citations", auditPersisted: false,
    });
  });

  it("does not coerce malformed audit diagnostics or change legacy errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({
      detail: "Unavailable.", error_code: "ollama_unavailable",
      original_error_code: 42, audit_persisted: "true",
    }), { status: 503 })));
    const request = apiRequest("/tickets/1/generate-rag-response", { method: "POST" });
    await expect(request).rejects.toBeInstanceOf(ApiError);
    await expect(request).rejects.toMatchObject({
      status: 503, code: "ollama_unavailable", originalErrorCode: undefined, auditPersisted: undefined,
    });
  });
});

describe("knowledge service", () => {
  it("uploads a file in the backend's multipart field without setting a content type", async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 201, json: async () => ({ id: 1 }) });
    vi.stubGlobal("fetch", fetchMock);
    const file = new File(["test"], "guide.txt", { type: "text/plain" });

    await uploadKnowledgeDocument(file);

    const [url, options] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toMatch(/\/knowledge\/documents$/);
    expect(options.method).toBe("POST");
    expect(options.body).toBeInstanceOf(FormData);
    expect((options.body as FormData).get("file")).toBe(file);
    expect((options.headers as Headers).has("Content-Type")).toBe(false);
  });

  it("propagates cancellation to the document request", async () => {
    const fetchMock = vi.fn((_url: string, options: RequestInit) => new Promise((_resolve, reject) => {
      options.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
    }));
    vi.stubGlobal("fetch", fetchMock);
    const controller = new AbortController();
    const request = getKnowledgeDocument(4, controller.signal);
    controller.abort();

    await expect(request).rejects.toHaveProperty("name", "AbortError");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("starts an embedding run with a bodyless POST", async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, json: async () => ({ status: "failed" }) });
    vi.stubGlobal("fetch", fetchMock);

    const result = await embedKnowledgeDocument(4);

    const [url, options] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toMatch(/\/knowledge\/documents\/4\/embed$/);
    expect(options.method).toBe("POST");
    expect(options.body).toBeUndefined();
    expect(result.status).toBe("failed");
  });

  it.each([["sync", syncVectorIndex], ["rebuild", rebuildVectorIndex]] as const)("sends a bodyless %s request", async (action, operation) => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, json: async () => ({ generation_id: "test", vector_count: 0, rebuilt: true }) });
    vi.stubGlobal("fetch", fetchMock);
    await operation();
    const [url, options] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toMatch(new RegExp(`/knowledge/index/${action}$`));
    expect(options.method).toBe("POST");
    expect(options.body).toBeUndefined();
  });
});