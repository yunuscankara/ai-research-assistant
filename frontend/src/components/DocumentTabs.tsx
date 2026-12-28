"use client";

import type { WorkspaceTab } from "@/types";

interface DocumentTabsProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
}

export function DocumentTabs({ activeTab, onTabChange }: DocumentTabsProps) {
  return (
    <div
      role="tablist"
      aria-label="Document view"
      className="inline-flex shrink-0 items-center rounded-lg border border-[#dce4de] bg-[#f4f7f4] p-0.5 text-xs"
    >
      <button
        type="button"
        role="tab"
        aria-selected={activeTab === "chat"}
        onClick={() => onTabChange("chat")}
        className={`rounded-md px-3 py-1 font-medium transition-colors ${
          activeTab === "chat"
            ? "bg-white text-[#284d3a] shadow-xs ring-1 ring-[#d6e3da]"
            : "text-[#5f7066] hover:text-[#1f2924]"
        }`}
      >
        Chat
      </button>
      <button
        type="button"
        role="tab"
        aria-selected={activeTab === "summary"}
        onClick={() => onTabChange("summary")}
        className={`rounded-md px-3 py-1 font-medium transition-colors ${
          activeTab === "summary"
            ? "bg-white text-[#284d3a] shadow-xs ring-1 ring-[#d6e3da]"
            : "text-[#5f7066] hover:text-[#1f2924]"
        }`}
      >
        Summary
      </button>
    </div>
  );
}
