"use client";

import { useEffect, useState } from "react";
import type { DocumentSummary, DocumentSummaryResponse } from "@/types";
import { PageBadges, SummarySection } from "@/components/SummarySection";

const LOADING_MESSAGES = [
  "Preparing PDF...",
  "Analyzing your document...",
  "Processing document sections...",
  "Preparing the final summary...",
];

interface SummaryAreaProps {
  selectedDocument: DocumentSummary;
  summary: DocumentSummaryResponse | null;
  isGenerating: boolean;
  error: string | null;
  onGenerateSummary: () => void;
}

export function SummaryArea({
  selectedDocument,
  summary,
  isGenerating,
  error,
  onGenerateSummary,
}: SummaryAreaProps) {
  const [stageIndex, setStageIndex] = useState(0);

  useEffect(() => {
    if (!isGenerating) {
      return;
    }

    const timer = setInterval(() => {
      setStageIndex((prev) =>
        prev + 1 < LOADING_MESSAGES.length ? prev + 1 : prev,
      );
    }, 4500);

    return () => {
      clearInterval(timer);
    };
  }, [isGenerating]);

  const handleTriggerGenerate = () => {
    if (isGenerating) {
      return;
    }
    setStageIndex(0);
    onGenerateSummary();
  };

  const allSourcePages = summary
    ? Array.from(
        new Set([
          ...summary.summary.sections.flatMap((s) => s.source_pages),
          ...summary.summary.important_concepts.flatMap((c) => c.source_pages),
        ]),
      ).sort((a, b) => a - b)
    : [];

  return (
    <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
      <div className="mx-auto flex max-w-3xl flex-col gap-4">
        {/* Document header card */}
        <div className="flex flex-col gap-3 rounded-xl border border-[#e2e8e3] bg-white px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <svg
                className="h-4 w-4 shrink-0 text-[#4a7860]"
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
                <line x1="16" y1="13" x2="8" y2="13" />
                <line x1="16" y1="17" x2="8" y2="17" />
              </svg>
              <h2
                title={selectedDocument.document_name}
                className="truncate text-sm font-semibold text-[#1f2924]"
              >
                {selectedDocument.document_name}
              </h2>
            </div>
            <p className="mt-1 text-xs text-[#5f7066]">
              {selectedDocument.page_count}{" "}
              {selectedDocument.page_count === 1 ? "page" : "pages"}
              {summary ? ` · Language: ${summary.language}` : ""}
            </p>
          </div>

          {summary && !isGenerating && (
            <button
              type="button"
              onClick={handleTriggerGenerate}
              disabled={isGenerating}
              className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg border border-[#d0dfd5] bg-[#eef4f0] px-3.5 py-2 text-xs font-medium text-[#284d3a] transition-colors hover:bg-[#e2ede6] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <svg
                className="h-3.5 w-3.5"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <polyline points="23 4 23 10 17 10" />
                <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10" />
              </svg>
              Regenerate Summary
            </button>
          )}
        </div>

        {/* Empty / pre-generation state */}
        {!summary && !isGenerating && !error && (
          <div className="rounded-2xl border border-[#e2e8e3] bg-white px-6 py-10 text-center">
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
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                <polyline points="14 2 14 8 20 8" />
                <line x1="16" y1="13" x2="8" y2="13" />
                <line x1="16" y1="17" x2="8" y2="17" />
              </svg>
            </div>
            <h3 className="text-base font-semibold text-[#1f2924]">
              Document Summary
            </h3>
            <p className="mx-auto mt-2 max-w-md text-sm text-[#4f5f55]">
              Generate a detailed summary of this PDF, including its main
              topics, important concepts and key findings.
            </p>
            <button
              type="button"
              onClick={handleTriggerGenerate}
              disabled={isGenerating}
              className="mt-5 inline-flex items-center justify-center rounded-lg bg-[#4a7860] px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#3d6450] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Generate Summary
            </button>
          </div>
        )}

        {/* Loading state */}
        {isGenerating && (
          <div className="rounded-2xl border border-[#e2e8e3] bg-white px-6 py-10 text-center">
            <div
              className="mx-auto mb-3 h-7 w-7 animate-spin rounded-full border-2 border-[#d0dfd5] border-t-[#4a7860]"
              aria-hidden="true"
            />
            <p className="text-sm font-medium text-[#1f2924]">
              {LOADING_MESSAGES[stageIndex]}
            </p>
            <p className="mt-1.5 text-xs text-[#64756a]">
              This may take a moment depending on document length.
            </p>
          </div>
        )}

        {/* Error state */}
        {error && !isGenerating && (
          <div className="rounded-xl border border-[#e6c4c4] bg-[#fdf5f5] px-5 py-4 text-sm text-[#8c2f2f]">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <p className="font-medium">Could not generate summary</p>
                <p className="mt-1 text-xs text-[#7a2929]">{error}</p>
              </div>
              <button
                type="button"
                onClick={handleTriggerGenerate}
                className="shrink-0 self-start rounded-lg border border-[#d9adad] bg-white px-3.5 py-1.5 text-xs font-medium text-[#8c2f2f] transition-colors hover:bg-[#faf0f0] sm:self-center"
              >
                Retry
              </button>
            </div>
          </div>
        )}

        {/* Structured summary result */}
        {summary && !isGenerating && (
          <div className="flex flex-col gap-4 pb-4">
            {/* 1. Document Overview */}
            <SummarySection title="1. Document Overview">
              <p className="whitespace-pre-line">{summary.summary.overview}</p>
            </SummarySection>

            {/* 2. Main Topics */}
            {summary.summary.main_topics.length > 0 && (
              <SummarySection title="2. Main Topics">
                <ul className="list-disc space-y-1.5 pl-5">
                  {summary.summary.main_topics.map((topic, idx) => (
                    <li key={`${topic}-${idx}`}>{topic}</li>
                  ))}
                </ul>
              </SummarySection>
            )}

            {/* 3. Detailed Section Summaries */}
            {summary.summary.sections.length > 0 && (
              <section className="rounded-xl border border-[#e2e8e3] bg-white p-5">
                <h3 className="text-sm font-semibold text-[#1f2924]">
                  3. Detailed Section Summaries
                </h3>
                <div className="mt-3.5 flex flex-col gap-4">
                  {summary.summary.sections.map((section, idx) => (
                    <div
                      key={`${section.title}-${idx}`}
                      className="rounded-lg border border-[#ebf0ec] bg-[#fafcf9] p-4"
                    >
                      <h4 className="text-sm font-semibold text-[#284d3a]">
                        {section.title}
                      </h4>
                      <p className="mt-1.5 whitespace-pre-line text-sm leading-relaxed text-[#2d3b33]">
                        {section.content}
                      </p>
                      <PageBadges pages={section.source_pages} />
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* 4. Important Concepts and Definitions */}
            {summary.summary.important_concepts.length > 0 && (
              <section className="rounded-xl border border-[#e2e8e3] bg-white p-5">
                <h3 className="text-sm font-semibold text-[#1f2924]">
                  4. Important Concepts and Definitions
                </h3>
                <div className="mt-3.5 flex flex-col gap-3">
                  {summary.summary.important_concepts.map((concept, idx) => (
                    <div
                      key={`${concept.term}-${idx}`}
                      className="rounded-lg border border-[#ebf0ec] bg-[#fafcf9] p-3.5"
                    >
                      <p className="text-sm font-semibold text-[#1f2924]">
                        {concept.term}
                      </p>
                      <p className="mt-1 text-sm leading-relaxed text-[#2d3b33]">
                        {concept.definition}
                      </p>
                      <PageBadges pages={concept.source_pages} />
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* 5. Key Findings and Conclusions */}
            {(summary.summary.key_findings.length > 0 ||
              summary.summary.conclusion) && (
              <SummarySection title="5. Key Findings and Conclusions">
                {summary.summary.key_findings.length > 0 && (
                  <ul className="list-disc space-y-1.5 pl-5">
                    {summary.summary.key_findings.map((finding, idx) => (
                      <li key={`${finding}-${idx}`}>{finding}</li>
                    ))}
                  </ul>
                )}
                {summary.summary.conclusion && (
                  <p
                    className={`whitespace-pre-line ${
                      summary.summary.key_findings.length > 0 ? "mt-3" : ""
                    }`}
                  >
                    {summary.summary.conclusion}
                  </p>
                )}
              </SummarySection>
            )}

            {/* 6. Source Pages */}
            <SummarySection title="6. Source Pages">
              {allSourcePages.length > 0 ? (
                <div className="flex flex-wrap gap-1.5">
                  {allSourcePages.map((page) => (
                    <span
                      key={page}
                      className="inline-flex items-center rounded border border-[#d6e3da] bg-[#f6f9f6] px-2.5 py-1 text-xs font-medium text-[#284535]"
                    >
                      Page {page}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-[#64756a]">
                  No verified page references were attached to this summary.
                </p>
              )}
            </SummarySection>
          </div>
        )}
      </div>
    </div>
  );
}
