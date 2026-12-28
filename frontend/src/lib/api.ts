import type {
  ChatRequest,
  ChatResponse,
  DocumentDeleteResponse,
  DocumentListResponse,
  DocumentSummaryResponse,
  DocumentUploadResponse,
  HealthResponse,
} from "@/types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") ||
  "http://localhost:8000";

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

interface ValidationDetailItem {
  msg?: unknown;
}

interface ErrorPayload {
  detail?: string | ValidationDetailItem[];
  message?: string;
}

async function extractErrorMessage(
  response: Response,
  fallback: string,
): Promise<string> {
  try {
    const data = (await response.json()) as ErrorPayload;
    if (typeof data.detail === "string" && data.detail.trim()) {
      return data.detail.trim();
    }
    if (Array.isArray(data.detail) && data.detail.length > 0) {
      const firstMsg = data.detail[0]?.msg;
      if (typeof firstMsg === "string" && firstMsg.trim()) {
        return firstMsg.trim();
      }
    }
    if (typeof data.message === "string" && data.message.trim()) {
      return data.message.trim();
    }
  } catch {
    // Ignore non-JSON error responses and return sanitized fallback below.
  }

  if (response.status >= 500) {
    return `${fallback} Please try again in a moment.`;
  }
  return fallback;
}

async function requestJson<T>(
  path: string,
  init: RequestInit,
  fallbackError: string,
  timeoutMs?: number,
): Promise<T> {
  const controller = new AbortController();
  const timer =
    typeof timeoutMs === "number"
      ? setTimeout(() => controller.abort(), timeoutMs)
      : null;

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
    });

    if (!response.ok) {
      const message = await extractErrorMessage(response, fallbackError);
      throw new ApiError(message, response.status);
    }

    return (await response.json()) as T;
  } catch (error) {
    if (error instanceof ApiError) {
      throw error;
    }
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError(
        "The request timed out while waiting for the backend server.",
        0,
      );
    }
    throw new ApiError(
      "Unable to connect to the backend server at http://localhost:8000.",
      0,
    );
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
  }
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>(
    "/api/health",
    { method: "GET" },
    "Unable to check backend health.",
    5000,
  );
}

export function fetchDocuments(): Promise<DocumentListResponse> {
  return requestJson<DocumentListResponse>(
    "/api/documents",
    { method: "GET" },
    "Failed to load uploaded documents.",
  );
}

export function uploadDocument(file: File): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  return requestJson<DocumentUploadResponse>(
    "/api/documents/upload",
    {
      method: "POST",
      body: formData,
    },
    "Failed to upload the PDF file.",
  );
}

export function deleteDocument(docId: string): Promise<DocumentDeleteResponse> {
  return requestJson<DocumentDeleteResponse>(
    `/api/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
    "Failed to delete the selected document.",
  );
}

export function sendChatMessage(payload: ChatRequest): Promise<ChatResponse> {
  return requestJson<ChatResponse>(
    "/api/chat",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    },
    "Could not get an answer from the assistant.",
  );
}

export function generateDocumentSummary(
  docId: string,
): Promise<DocumentSummaryResponse> {
  return requestJson<DocumentSummaryResponse>(
    `/api/documents/${encodeURIComponent(docId)}/summary`,
    {
      method: "POST",
    },
    "Failed to generate document summary.",
    300_000,
  );
}
