import { useEffect, useRef } from "react";
import type { AttachmentItem, ChatMessage, RetrievedSource } from "../types/chat";
import { MessageItem } from "./MessageItem";

interface MessageListProps {
  messages: ChatMessage[];
  isStreaming: boolean;
  onEditUserMessage: (messageId: string, newContent: string, attachments: AttachmentItem[]) => void;
  onRegenerateAssistant: (messageId: string) => void;
  onPreviewAttachment?: (attachment: AttachmentItem) => void;
  onOpenSource?: (source: RetrievedSource) => void;
}

export function MessageList({
  messages,
  isStreaming,
  onEditUserMessage,
  onRegenerateAssistant,
  onPreviewAttachment,
  onOpenSource,
}: MessageListProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: isStreaming ? "auto" : "smooth", block: "end" });
  }, [messages, isStreaming]);

  return (
    <div className="mx-auto w-full max-w-[760px] px-4 sm:px-6 pt-4 pb-8 space-y-4">
      {messages.map((msg) => (
        <MessageItem
          key={msg.id}
          message={msg}
          isStreamingGlobal={isStreaming}
          onEditUserMessage={onEditUserMessage}
          onRegenerateAssistant={onRegenerateAssistant}
          onPreviewAttachment={onPreviewAttachment}
          onOpenSource={onOpenSource}
        />
      ))}
      <div ref={bottomRef} />
    </div>
  );
}
