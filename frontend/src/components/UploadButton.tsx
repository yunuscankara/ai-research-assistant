"use client";

import { useRef, useState } from "react";

interface UploadButtonProps {
  isUploading: boolean;
  onUploadFile: (file: File) => void;
  onInvalidFile: (message: string) => void;
}

export function UploadButton({
  isUploading,
  onUploadFile,
  onInvalidFile,
}: UploadButtonProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleCandidateFile = (file: File | undefined | null) => {
    if (!file || isUploading) {
      return;
    }
    const isPdf =
      file.type === "application/pdf" ||
      file.name.toLowerCase().endsWith(".pdf");
    if (!isPdf) {
      onInvalidFile("Please select a valid PDF (.pdf) file.");
      return;
    }
    onUploadFile(file);
  };

  const handleInputChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    handleCandidateFile(file);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    if (isUploading) {
      return;
    }
    const file = event.dataTransfer.files?.[0];
    handleCandidateFile(file);
  };

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (!isUploading) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  return (
    <div
      onDrop={handleDrop}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      className={`rounded-lg border border-dashed p-2.5 transition-colors ${
        isDragging
          ? "border-[#4a7860] bg-[#e7efe9]/70"
          : "border-[#d4ddd6] bg-white/80"
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".pdf,application/pdf"
        onChange={handleInputChange}
        className="hidden"
        aria-label="Select PDF file"
      />
      <button
        type="button"
        disabled={isUploading}
        onClick={() => inputRef.current?.click()}
        className="flex w-full items-center justify-center gap-2 rounded-md bg-[#4a7860] px-3 py-2 text-sm font-medium text-white transition-colors hover:bg-[#3c634f] disabled:cursor-not-allowed disabled:opacity-60"
      >
        <svg
          className="h-4 w-4 shrink-0"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth={2}
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
          <polyline points="17 8 12 3 7 8" />
          <line x1="12" y1="3" x2="12" y2="15" />
        </svg>
        <span>{isUploading ? "Uploading PDF..." : "Upload PDF"}</span>
      </button>
      <p className="mt-1.5 text-center text-[11px] text-[#5e6e64]">
        {isUploading ? "Indexing document..." : "or drag and drop a PDF here"}
      </p>
    </div>
  );
}
