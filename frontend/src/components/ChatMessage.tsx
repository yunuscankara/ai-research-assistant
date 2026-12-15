import type { ChatMessageItem } from "@/types";
import { SourceCitation } from "@/components/SourceCitation";

interface ChatMessageProps {
  message: ChatMessageItem;
}

export function ChatMessage({ message }: ChatMessageProps) {
  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-sm border border-[#cfe0d5] bg-[#e7efe9] px-4 py-2.5 text-sm leading-relaxed text-[#1f2924] sm:max-w-[75%]">
          <p className="whitespace-pre-wrap break-words">{message.content}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start">
      <div
        className={`max-w-[92%] rounded-2xl rounded-bl-sm border px-4 py-3 text-sm leading-relaxed sm:max-w-[82%] ${
          message.isError
            ? "border-[#e6c4c4] bg-[#fdf5f5] text-[#8c2f2f]"
            : "border-[#e2e8e3] bg-white text-[#1f2924]"
        }`}
      >
        <p className="whitespace-pre-wrap break-words">{message.content}</p>
        {!message.isError && <SourceCitation sources={message.sources} />}
      </div>
    </div>
  );
}
