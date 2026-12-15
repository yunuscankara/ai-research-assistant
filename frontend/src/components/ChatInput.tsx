"use client";

import { useRef, useState } from "react";

interface ChatInputProps {
  text: string;
  onTextChange: (value: string) => void;
  isSending: boolean;
  hasDocuments: boolean;
  onSendMessage: (message: string) => Promise<boolean>;
}

export function ChatInput({
  text,
  onTextChange,
  isSending,
  hasDocuments,
  onSendMessage,
}: ChatInputProps) {
  const [validationError, setValidationError] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const submit = async () => {
    if (isSending) {
      return;
    }
    const trimmed = text.trim();
    if (!trimmed) {
      setValidationError("Please enter a question before sending.");
      return;
    }

    setValidationError(null);
    const succeeded = await onSendMessage(trimmed);
    if (succeeded) {
      onTextChange("");
      textareaRef.current?.focus();
    }
  };

  const handleFormSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void submit();
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submit();
    }
  };

  return (
    <div className="border-t border-[#e2e8e3] bg-white px-4 py-3 sm:px-6">
      <form
        onSubmit={handleFormSubmit}
        className="mx-auto flex max-w-3xl items-end gap-2.5"
      >
        <div className="flex-1">
          <textarea
            ref={textareaRef}
            rows={1}
            value={text}
            disabled={isSending}
            onChange={(event) => {
              onTextChange(event.target.value);
              if (validationError) {
                setValidationError(null);
              }
            }}
            onKeyDown={handleKeyDown}
            placeholder={
              hasDocuments
                ? "Ask a question about your PDFs..."
                : "Upload a PDF first, or ask a question..."
            }
            aria-label="Question input"
            className="max-h-36 min-h-[44px] w-full resize-y rounded-xl border border-[#d4ddd6] bg-[#fafaf8] px-3.5 py-2.5 text-sm text-[#1f2924] placeholder:text-[#7c8a81] focus:border-[#4a7860] focus:bg-white focus:outline-none disabled:opacity-60"
          />
          {validationError && (
            <p className="mt-1 text-xs text-[#9c3636]">{validationError}</p>
          )}
        </div>

        <button
          type="submit"
          disabled={isSending}
          className="inline-flex h-[44px] shrink-0 items-center justify-center gap-1.5 rounded-xl bg-[#4a7860] px-4 text-sm font-medium text-white transition-colors hover:bg-[#3c634f] disabled:cursor-not-allowed disabled:opacity-60"
        >
          <span>{isSending ? "Thinking..." : "Send"}</span>
          {!isSending && (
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
              <line x1="22" y1="2" x2="11" y2="13" />
              <polygon points="22 2 15 22 11 13 2 9 22 2" />
            </svg>
          )}
        </button>
      </form>
    </div>
  );
}
