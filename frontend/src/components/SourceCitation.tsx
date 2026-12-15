import type { ChatSource } from "@/types";

interface SourceCitationProps {
  sources: ChatSource[];
}

export function SourceCitation({ sources }: SourceCitationProps) {
  if (sources.length === 0) {
    return null;
  }

  return (
    <div className="mt-3.5 border-t border-[#e7ece8] pt-3">
      <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[#586b60]">
        Sources
      </p>
      <div className="flex flex-col gap-1.5 sm:flex-row sm:flex-wrap">
        {sources.map((src) => (
          <div
            key={`${src.document_id}-${src.page_number}-${src.chunk_id}`}
            title={`${src.document_name} (Page ${src.page_number})`}
            className="inline-flex max-w-full items-center justify-between gap-2 rounded-lg border border-[#d6e3da] bg-[#f6f9f6] px-2.5 py-1.5 text-xs text-[#284535]"
          >
            <span className="inline-flex min-w-0 items-center gap-1.5">
              <svg
                className="h-3.5 w-3.5 shrink-0 text-[#4a7860]"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                <polyline points="14 2 14 8 20 8" />
              </svg>
              <span
                title={src.document_name}
                className="max-w-[200px] truncate font-medium sm:max-w-[260px]"
              >
                {src.document_name}
              </span>
            </span>
            <span className="shrink-0 rounded bg-white px-1.5 py-0.5 text-[11px] font-medium text-[#426653] ring-1 ring-[#dce6df]">
              Page {src.page_number}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
