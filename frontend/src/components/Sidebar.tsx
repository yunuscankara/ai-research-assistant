"use client";

import type { DocumentSummary, UploadNotice } from "@/types";
import { DocumentList } from "@/components/DocumentList";
import { UploadButton } from "@/components/UploadButton";

interface SidebarProps {
  documents: DocumentSummary[];
  selectedDocId: string | null;
  isLoadingDocs: boolean;
  isUploading: boolean;
  deletingDocId: string | null;
  uploadNotice: UploadNotice | null;
  documentsError: string | null;
  isMobileOpen: boolean;
  onCloseMobile: () => void;
  onSelectDoc: (docId: string | null) => void;
  onUploadFile: (file: File) => void;
  onInvalidUploadFile: (message: string) => void;
  onDismissNotice: () => void;
  onDeleteDoc: (docId: string) => void;
}

export function Sidebar({
  documents,
  selectedDocId,
  isLoadingDocs,
  isUploading,
  deletingDocId,
  uploadNotice,
  documentsError,
  isMobileOpen,
  onCloseMobile,
  onSelectDoc,
  onUploadFile,
  onInvalidUploadFile,
  onDismissNotice,
  onDeleteDoc,
}: SidebarProps) {
  const handleSelect = (docId: string | null) => {
    onSelectDoc(docId);
    onCloseMobile();
  };

  const noticeStyles =
    uploadNotice?.type === "error"
      ? "border-[#e6c4c4] bg-[#fdf3f3] text-[#8c2f2f]"
      : uploadNotice?.type === "info"
        ? "border-[#d8dfda] bg-[#f1f4f2] text-[#3c4d43]"
        : "border-[#c7dccd] bg-[#edf5ef] text-[#28513c]";

  return (
    <>
      {isMobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/25 md:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 shrink-0 flex-col border-r border-[#e2e8e3] bg-[#f4f7f4] transition-transform duration-200 md:static md:translate-x-0 ${
          isMobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex items-center justify-between border-b border-[#e2e8e3] px-4 py-3.5">
          <div className="flex items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-md bg-[#4a7860] text-white">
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
                <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z" />
                <path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z" />
              </svg>
            </span>
            <h1 className="text-base font-semibold tracking-tight text-[#1f2924]">
              AI Study Assistant
            </h1>
          </div>

          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close documents menu"
            className="rounded-md p-1 text-[#5e6e64] hover:bg-[#e5ebe7] md:hidden"
          >
            <svg
              className="h-5 w-5"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth={2}
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </div>

        <div className="p-3">
          <UploadButton
            isUploading={isUploading}
            onUploadFile={onUploadFile}
            onInvalidFile={onInvalidUploadFile}
          />

          {uploadNotice && (
            <div
              role="status"
              className={`mt-2.5 flex items-start justify-between gap-2 rounded-md border px-2.5 py-2 text-xs ${noticeStyles}`}
            >
              <span className="leading-snug">{uploadNotice.text}</span>
              <button
                type="button"
                onClick={onDismissNotice}
                aria-label="Dismiss notification"
                className="shrink-0 opacity-70 hover:opacity-100"
              >
                ×
              </button>
            </div>
          )}

          {documentsError && (
            <div
              role="alert"
              className="mt-2.5 rounded-md border border-[#e6c4c4] bg-[#fdf3f3] px-2.5 py-2 text-xs text-[#8c2f2f]"
            >
              {documentsError}
            </div>
          )}
        </div>

        <div className="flex-1 overflow-y-auto px-3 pb-4">
          <DocumentList
            documents={documents}
            selectedDocId={selectedDocId}
            isLoading={isLoadingDocs}
            deletingDocId={deletingDocId}
            onSelectDoc={handleSelect}
            onDeleteDoc={onDeleteDoc}
          />
        </div>
      </aside>
    </>
  );
}
