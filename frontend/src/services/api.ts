const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000/api";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL?.trim() || DEFAULT_API_BASE_URL
).replace(/\/+$/, "");

export class ApiError extends Error {
  readonly status: number;
  readonly detail: unknown;
  readonly code?: string;
  readonly originalErrorCode?: string;
  readonly auditPersisted?: boolean;

  constructor(
    message: string, status: number, detail: unknown, code?: string,
    originalErrorCode?: string, auditPersisted?: boolean,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.code = code;
    this.originalErrorCode = originalErrorCode;
    this.auditPersisted = auditPersisted;
  }
}

export class ApiTimeoutError extends Error {
  constructor(timeoutMs: number) {
    super(`The request timed out after ${timeoutMs} ms.`);
    this.name = "ApiTimeoutError";
  }
}

export interface RequestOptions extends RequestInit {
  timeoutMs?: number;
}

function errorMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    const messages = detail.flatMap((item) => {
      if (typeof item === "object" && item !== null && "msg" in item) {
        return typeof item.msg === "string" ? [item.msg] : [];
      }
      return [];
    });
    if (messages.length) return messages.join(" ");
  }
  return fallback;
}

async function readError(response: Response): Promise<ApiError> {
  let detail: unknown;
  let code: string | undefined;
  let originalErrorCode: string | undefined;
  let auditPersisted: boolean | undefined;
  try {
    const payload: unknown = await response.json();
    if (typeof payload === "object" && payload !== null && "error_code" in payload && typeof payload.error_code === "string") {
      code = payload.error_code;
    }
    if (typeof payload === "object" && payload !== null && "original_error_code" in payload && typeof payload.original_error_code === "string") {
      originalErrorCode = payload.original_error_code;
    }
    if (typeof payload === "object" && payload !== null && "audit_persisted" in payload && typeof payload.audit_persisted === "boolean") {
      auditPersisted = payload.audit_persisted;
    }
    detail =
      typeof payload === "object" && payload !== null && "detail" in payload
        ? payload.detail
        : payload;
  } catch {
    detail = response.statusText;
  }
  return new ApiError(
    errorMessage(detail, `Request failed with status ${response.status}.`),
    response.status,
    detail,
    code,
    originalErrorCode,
    auditPersisted,
  );
}

export async function apiRequest<T>(
  path: string,
  options: RequestOptions = {},
): Promise<T> {
  const { timeoutMs = 30_000, headers: suppliedHeaders, body, signal, ...init } =
    options;
  const controller = new AbortController();
  let timedOut = false;
  const timeoutId = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const abortFromCaller = () => controller.abort(signal?.reason);

  if (signal?.aborted) abortFromCaller();
  else signal?.addEventListener("abort", abortFromCaller, { once: true });

  const headers = new Headers(suppliedHeaders);
  const isFormData = body instanceof FormData;
  if (body !== undefined && !isFormData && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  headers.set("Accept", "application/json");

  try {
    const response = await fetch(`${API_BASE_URL}/${path.replace(/^\/+/, "")}`, {
      ...init,
      body,
      headers,
      signal: controller.signal,
    });
    if (!response.ok) throw await readError(response);
    if (response.status === 204) return undefined as T;
    return (await response.json()) as T;
  } catch (error) {
    if (timedOut) throw new ApiTimeoutError(timeoutMs);
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
    signal?.removeEventListener("abort", abortFromCaller);
  }
}

export function jsonBody(value: unknown): string {
  return JSON.stringify(value);
}