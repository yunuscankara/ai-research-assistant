"use client";

import { useEffect, useRef, type ReactNode } from "react";
import type {
  ChatMessageItem,
  DocumentSummary,
  HealthResponse,
  WorkspaceTab,
} from "@/types";
import { ChatInput } from "@/components/ChatInput";
import { ChatMessage } from "@/components/ChatMessage";
import { DocumentTabs } from "@/components/DocumentTabs";

const SAMPLE_QUESTIONS = [
  "How is [key concept] defined in the text?",
  "What are the main principles or rules described?",
  "What conditions or steps are required according to the document?",
];

interface ChatAreaProps {
  messages: ChatMessageItem[];
  inputText: string;
  onInputTextChange: (value: string) => void;
  selectedDocument: DocumentSummary | null;
  hasDocuments: boolean;
  isSending: boolean;
  health: HealthResponse | null;
  backendUnavailable: boolean;
  onOpenMobileSidebar: () => void;
  onRetryConnection: () => void;
  onSendMessage: (message: string) => Promise<boolean>;
  activeTab?: WorkspaceTab;
  onTabChange?: (tab: WorkspaceTab) => void;
  summaryContent?: ReactNode;
}

export function ChatArea({
  messages,
  inputText,
  onInputTextChange,
  selectedDocument,
  hasDocuments,
  isSending,
  health,
  backendUnavailable,
  onOpenMobileSidebar,
  onRetryConnection,
  onSendMessage,
  activeTab = "chat",
  onTabChange,
  summaryContent,
}: ChatAreaProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending]);

  const scopeLabel = selectedDocument
    ? selectedDocument.document_name
    : "All Documents";

  const showOllamaWarning =
    !backendUnavailable && health !== null && !health.ollama_available;

  const showSummaryView =
    selectedDocument !== null && activeTab === "summary" && summaryContent != null;

  return (
    <main className="flex min-w-0 flex-1 flex-col bg-[#fafaf8]">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-[#e2e8e3] bg-white px-4 py-3 sm:px-6">
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenMobileSidebar}
            aria-label="Open documents menu"
            className="rounded-md border border-[#d8e0d9] p-1.5 text-[#37463d] hover:bg-[#f4f7f4] md:hidden"
          >
            <svg
              className="h-4 w-4"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth={2}
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <line x1="3" y1="6" x2="21" y2="6" />
              <line x1="3" y1="12" x2="21" y2="12" />
              <line x1="3" y1="18" x2="21" y2="18" />
            </svg>
          </button>

          <div className="flex min-w-0 items-center gap-2 text-xs sm:text-sm">
            <span className="shrink-0 text-[#5f7066]">Search scope:</span>
            <span
              title={scopeLabel}
              className="inline-flex max-w-[220px] items-center gap-1.5 truncate rounded-full border border-[#d0dfd5] bg-[#eef4f0] px-2.5 py-0.5 font-medium text-[#284d3a] sm:max-w-xs"
            >
              <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#4a7860]" />
              <span className="truncate">{scopeLabel}</span>
            </span>
          </div>
        </div>

        {selectedDocument !== null && onTabChange && (
          <DocumentTabs activeTab={activeTab} onTabChange={onTabChange} />
        )}
      </header>

      {(backendUnavailable || showOllamaWarning) && (
        <div className="border-b border-[#e6c4c4] bg-[#fdf5f5] px-4 py-2 text-xs text-[#8c2f2f] sm:px-6">
          <div className="mx-auto flex max-w-3xl items-center justify-between gap-3">
            <span>
              {backendUnavailable
                ? "Backend service is currently unavailable. Please make sure the FastAPI server is running on localhost:8000."
                : `Local LLM service (Ollama) is not reachable. Make sure Ollama and model '${health?.model_name}' are running before asking questions.`}
            </span>
            <button
              type="button"
              onClick={onRetryConnection}
              className="shrink-0 rounded border border-[#d9adad] bg-white px-2.5 py-1 font-medium text-[#8c2f2f] hover:bg-[#faf0f0]"
            >
              Retry
            </button>
          </div>
        </div>
      )}

      {showSummaryView ? (
        summaryContent
      ) : (
        <>
          <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
            <div className="mx-auto flex max-w-3xl flex-col gap-4">
              {messages.length === 0 ? (
                <div className="my-10 rounded-2xl border border-[#e2e8e3] bg-white px-6 py-8 text-center">
                  <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-full bg-[#e7efe9] text-[#4a7860]">
                    <svg
                      className="h-5 w-5"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth={1.9}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
                    </svg>
                  </div>
                  <h2 className="text-lg font-semibold text-[#1f2924]">
                    Welcome to AI Study Assistant
                  </h2>
                  <p className="mt-2 text-sm text-[#4f5f55]">
                    Upload a PDF and ask questions about its contents.
                  </p>
                  <p className="mt-1 text-xs text-[#708076]">
                    {hasDocuments
                      ? `Ready to answer questions from ${
                          selectedDocument
                            ? `"${selectedDocument.document_name}"`
                            : "all uploaded documents"
                        } with page citations.`
                      : "Use the sidebar to upload your first PDF document."}
                  </p>

                  <div className="mt-6 border-t border-[#eef2ef] pt-5">
                    <p className="mb-2.5 text-[11px] font-medium uppercase tracking-wider text-[#64756a]">
                      Example questions
                    </p>
                    <div className="flex flex-wrap justify-center gap-2">
                      {SAMPLE_QUESTIONS.map((sample) => (
                        <button
                          key={sample}
                          type="button"
                          onClick={() => onInputTextChange(sample)}
                          className="rounded-full border border-[#d6e3da] bg-[#f6f9f6] px-3 py-1.5 text-xs text-[#2d4a3a] transition-colors hover:border-[#b7cebe] hover:bg-[#ebf3ed]"
                        >
                          {sample}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              ) : (
                messages.map((msg) => <ChatMessage key={msg.id} message={msg} />)
              )}

              {isSending && (
                <div className="flex justify-start">
                  <div className="rounded-2xl rounded-bl-sm border border-[#e2e8e3] bg-white px-4 py-3 text-sm text-[#5d6f64]">
                    Searching documents and generating an answer...
                  </div>
                </div>
              )}

              <div ref={bottomRef} />
            </div>
          </div>

          <ChatInput
            text={inputText}
            onTextChange={onInputTextChange}
            isSending={isSending}
            hasDocuments={hasDocuments}
            onSendMessage={onSendMessage}
          />
        </>
      )}
    </main>
  );
}
