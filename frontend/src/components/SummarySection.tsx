import type { ReactNode } from "react";

interface SummarySectionProps {
  title: string;
  sourcePages?: number[];
  children: ReactNode;
}

export function PageBadges({ pages }: { pages: number[] }) {
  if (!pages || pages.length === 0) {
    return null;
  }

  return (
    <div className="mt-3 flex flex-wrap items-center gap-1.5">
      <span className="text-[11px] font-medium uppercase tracking-wider text-[#64756a]">
        Sources:
      </span>
      {pages.map((page) => (
        <span
          key={page}
          className="inline-flex items-center rounded border border-[#d6e3da] bg-[#f6f9f6] px-2 py-0.5 text-[11px] font-medium text-[#284535]"
        >
          Page {page}
        </span>
      ))}
    </div>
  );
}

export function SummarySection({
  title,
  sourcePages,
  children,
}: SummarySectionProps) {
  return (
    <section className="rounded-xl border border-[#e2e8e3] bg-white p-5">
      <h3 className="text-sm font-semibold text-[#1f2924]">{title}</h3>
      <div className="mt-2.5 text-sm leading-relaxed text-[#2d3b33]">
        {children}
      </div>
      {sourcePages && sourcePages.length > 0 && (
        <PageBadges pages={sourcePages} />
      )}
    </section>
  );
}
