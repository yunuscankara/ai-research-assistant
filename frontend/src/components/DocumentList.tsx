"use client";

import { useState } from "react";
import type { DocumentSummary } from "@/types";

interface DocumentListProps {
  documents: DocumentSummary[];
  selectedDocId: string | null;
  isLoading: boolean;
  deletingDocId: string | null;
  onSelectDoc: (docId: string | null) => void;
  onDeleteDoc: (docId: string) => void;
}

export function DocumentList({
  documents,
  selectedDocId,
  isLoading,
  deletingDocId,
  onSelectDoc,
  onDeleteDoc,
}: DocumentListProps) {
  const [confirmDocId, setConfirmDocId] = useState<string | null>(null);

  return (
    <nav aria-label="Uploaded PDF documents" className="flex flex-col gap-1.5">
      <button
        type="button"
        onClick={() => onSelectDoc(null)}
        className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-sm transition-colors ${
          selectedDocId === null
            ? "bg-[#e7efe9] font-medium text-[#234232]"
            : "text-[#37463d] hover:bg-[#ebf0ec]"
        }`}
      >
        <svg
          className="h-4 w-4 shrink-0 text-[#4a7860]"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth={1.8}
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20" />
        </svg>
        <span className="truncate">All Documents</span>
        {documents.length > 0 && (
          <span className="ml-auto rounded-full bg-white/80 px-2 py-0.5 text-[11px] font-normal text-[#56665c]">
            {documents.length}
          </span>
        )}
      </button>

      <div className="my-1 border-t border-[#e2e8e3]" />

      {isLoading ? (
        <p className="px-3 py-4 text-xs text-[#617066]">Loading documents...</p>
      ) : documents.length === 0 ? (
        <p className="px-3 py-4 text-xs leading-relaxed text-[#617066]">
          No PDFs uploaded yet. Upload a study document to get started.
        </p>
      ) : (
        <ul className="flex flex-col gap-1">
          {documents.map((doc) => {
            const isSelected = selectedDocId === doc.document_id;
            const isConfirming = confirmDocId === doc.document_id;
            const isDeleting = deletingDocId === doc.document_id;

            return (
              <li
                key={doc.document_id}
                className={`group rounded-lg border transition-colors ${
                  isSelected
                    ? "border-[#bfd3c5] bg-[#e7efe9]"
                    : "border-transparent hover:bg-[#ebf0ec]"
                }`}
              >
                <div className="flex items-center gap-2 px-2.5 py-2">
                  <button
                    type="button"
                    onClick={() => {
                      setConfirmDocId(null);
                      onSelectDoc(doc.document_id);
                    }}
                    className="flex min-w-0 flex-1 items-start gap-2 text-left"
                    title={doc.document_name}
                  >
                    <svg
                      className="mt-0.5 h-4 w-4 shrink-0 text-[#4a7860]"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth={1.8}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                      <polyline points="14 2 14 8 20 8" />
                      <line x1="8" y1="13" x2="16" y2="13" />
                      <line x1="8" y1="17" x2="13" y2="17" />
                    </svg>
                    <span className="min-w-0 flex-1">
                      <span
                        title={doc.document_name}
                        className={`block truncate text-sm ${
                          isSelected
                            ? "font-medium text-[#234232]"
                            : "text-[#2c3831]"
                        }`}
                      >
                        {doc.document_name}
                      </span>
                      {doc.page_count > 0 && (
                        <span className="block text-[11px] text-[#607066]">
                          {doc.page_count}{" "}
                          {doc.page_count === 1 ? "page" : "pages"}
                        </span>
                      )}
                    </span>
                  </button>

                  {!isConfirming && (
                    <button
                      type="button"
                      disabled={isDeleting}
                      onClick={(event) => {
                        event.stopPropagation();
                        setConfirmDocId(doc.document_id);
                      }}
                      aria-label={`Delete ${doc.document_name}`}
                      title={`Delete ${doc.document_name}`}
                      className="rounded p-1 text-[#6d7c73] transition-colors hover:bg-white/80 hover:text-[#b43c3c] disabled:opacity-50"
                    >
                      <svg
                        className="h-3.5 w-3.5"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth={1.9}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <polyline points="3 6 5 6 21 6" />
                        <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
                        <path d="M10 11v6" />
                        <path d="M14 11v6" />
                        <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" />
                      </svg>
                    </button>
                  )}
                </div>

                {isConfirming && (
                  <div className="flex items-center justify-between gap-2 border-t border-[#d8e3da] bg-white/75 px-2.5 py-1.5 text-xs rounded-b-lg">
                    <span className="text-[#5a3b3b]">Remove document?</span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => {
                          setConfirmDocId(null);
                          onDeleteDoc(doc.document_id);
                        }}
                        className="rounded bg-[#b43c3c] px-2 py-0.5 font-medium text-white hover:bg-[#992f2f] disabled:opacity-50"
                      >
                        {isDeleting ? "..." : "Delete"}
                      </button>
                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => setConfirmDocId(null)}
                        className="rounded border border-[#d4ddd6] bg-white px-2 py-0.5 text-[#37463d] hover:bg-[#f2f5f2]"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </nav>
  );
}
