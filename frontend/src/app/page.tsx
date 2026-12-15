"use client";

import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  deleteDocument,
  fetchDocuments,
  fetchHealth,
  sendChatMessage,
  uploadDocument,
} from "@/lib/api";
import type {
  ChatMessageItem,
  DocumentSummary,
  HealthResponse,
  UploadNotice,
} from "@/types";
import { ChatArea } from "@/components/ChatArea";
import { Sidebar } from "@/components/Sidebar";

function createMessageId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

export default function HomePage() {
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [isLoadingDocs, setIsLoadingDocs] = useState(true);
  const [documentsError, setDocumentsError] = useState<string | null>(null);

  const [isUploading, setIsUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<UploadNotice | null>(null);
  const [deletingDocId, setDeletingDocId] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendUnavailable, setBackendUnavailable] = useState(false);

  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [chatInputText, setChatInputText] = useState("");
  const [isSending, setIsSending] = useState(false);

  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false);

  const applyInitialResults = useCallback(
    (
      healthResult: PromiseSettledResult<HealthResponse>,
      docsResult: PromiseSettledResult<{ documents: DocumentSummary[]; total: number }>,
    ) => {
      if (healthResult.status === "fulfilled") {
        setHealth(healthResult.value);
        setBackendUnavailable(false);
      } else {
        setHealth(null);
        setBackendUnavailable(true);
      }

      if (docsResult.status === "fulfilled") {
        setDocuments(docsResult.value.documents);
        setBackendUnavailable(false);
      } else {
        const err = docsResult.reason;
        if (err instanceof ApiError && err.status === 0) {
          setBackendUnavailable(true);
        } else {
          setDocumentsError(
            err instanceof Error ? err.message : "Failed to load documents.",
          );
        }
      }

      setIsLoadingDocs(false);
    },
    [],
  );

  const retryInitialLoad = useCallback(async () => {
    setIsLoadingDocs(true);
    setDocumentsError(null);
    const [healthResult, docsResult] = await Promise.allSettled([
      fetchHealth(),
      fetchDocuments(),
    ]);
    applyInitialResults(healthResult, docsResult);
  }, [applyInitialResults]);

  useEffect(() => {
    let active = true;
    void Promise.allSettled([fetchHealth(), fetchDocuments()]).then(
      ([healthResult, docsResult]) => {
        if (active) {
          applyInitialResults(healthResult, docsResult);
        }
      },
    );
    return () => {
      active = false;
    };
  }, [applyInitialResults]);

  const refreshDocuments = useCallback(async () => {
    const docsResp = await fetchDocuments();
    setDocuments(docsResp.documents);
    setDocumentsError(null);
    setBackendUnavailable(false);
  }, []);

  const handleUploadFile = async (file: File) => {
    setIsUploading(true);
    setUploadNotice(null);
    setDocumentsError(null);

    try {
      const result = await uploadDocument(file);
      await refreshDocuments();

      if (result.status === "duplicate") {
        setUploadNotice({
          type: "info",
          text:
            result.message ||
            `Duplicate PDF detected (matches "${result.duplicate_of ?? result.document_name}").`,
        });
      } else if (result.status === "skipped") {
        setUploadNotice({
          type: "info",
          text: result.message || `"${result.document_name}" is already uploaded.`,
        });
      } else {
        setUploadNotice({
          type: "success",
          text: result.message || `"${result.document_name}" uploaded and ready.`,
        });
      }
    } catch (error) {
      if (error instanceof ApiError && error.status === 0) {
        setBackendUnavailable(true);
      }
      setUploadNotice({
        type: "error",
        text:
          error instanceof Error
            ? error.message
            : "Upload failed. Please try again with a valid PDF.",
      });
    } finally {
      setIsUploading(false);
    }
  };

  const handleInvalidUploadFile = (message: string) => {
    setUploadNotice({ type: "error", text: message });
  };

  const handleDeleteDoc = async (docId: string) => {
    setDeletingDocId(docId);
    setUploadNotice(null);
    setDocumentsError(null);

    try {
      const result = await deleteDocument(docId);
      if (selectedDocId === docId) {
        setSelectedDocId(null);
      }
      await refreshDocuments();
      setUploadNotice({
        type: "info",
        text: result.message || "Document removed.",
      });
    } catch (error) {
      if (error instanceof ApiError && error.status === 0) {
        setBackendUnavailable(true);
      }
      setUploadNotice({
        type: "error",
        text:
          error instanceof Error
            ? error.message
            : "Could not delete the document.",
      });
    } finally {
      setDeletingDocId(null);
    }
  };

  const handleSendMessage = async (question: string): Promise<boolean> => {
    if (isSending) {
      return false;
    }

    const userMsg: ChatMessageItem = {
      id: createMessageId(),
      role: "user",
      content: question,
      sources: [],
    };
    setMessages((prev) => [...prev, userMsg]);
    setIsSending(true);

    try {
      const response = await sendChatMessage({
        message: question,
        doc_id: selectedDocId,
      });
      setBackendUnavailable(false);

      const assistantMsg: ChatMessageItem = {
        id: createMessageId(),
        role: "assistant",
        content: response.answer,
        sources: Array.isArray(response.sources) ? response.sources : [],
        answered: response.answered,
      };
      setMessages((prev) => [...prev, assistantMsg]);
      return true;
    } catch (error) {
      if (error instanceof ApiError && error.status === 0) {
        setBackendUnavailable(true);
      }
      const friendlyError =
        error instanceof Error
          ? error.message
          : "Something went wrong while generating an answer.";

      const errorMsg: ChatMessageItem = {
        id: createMessageId(),
        role: "assistant",
        content: friendlyError,
        sources: [],
        isError: true,
      };
      setMessages((prev) => [...prev, errorMsg]);
      return true;
    } finally {
      setIsSending(false);
    }
  };

  const selectedDocument =
    selectedDocId === null
      ? null
      : documents.find((doc) => doc.document_id === selectedDocId) ?? null;

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-[#fafaf8] text-[#1f2924]">
      <Sidebar
        documents={documents}
        selectedDocId={selectedDocId}
        isLoadingDocs={isLoadingDocs}
        isUploading={isUploading}
        deletingDocId={deletingDocId}
        uploadNotice={uploadNotice}
        documentsError={documentsError}
        isMobileOpen={isMobileSidebarOpen}
        onCloseMobile={() => setIsMobileSidebarOpen(false)}
        onSelectDoc={setSelectedDocId}
        onUploadFile={(file) => {
          void handleUploadFile(file);
        }}
        onInvalidUploadFile={handleInvalidUploadFile}
        onDismissNotice={() => setUploadNotice(null)}
        onDeleteDoc={(docId) => {
          void handleDeleteDoc(docId);
        }}
      />

      <ChatArea
        messages={messages}
        inputText={chatInputText}
        onInputTextChange={setChatInputText}
        selectedDocument={selectedDocument}
        hasDocuments={documents.length > 0}
        isSending={isSending}
        health={health}
        backendUnavailable={backendUnavailable}
        onOpenMobileSidebar={() => setIsMobileSidebarOpen(true)}
        onRetryConnection={() => {
          void retryInitialLoad();
        }}
        onSendMessage={handleSendMessage}
      />
    </div>
  );
}
