import { Check, Copy, Pencil, RotateCcw, X } from "lucide-react";
import { useState } from "react";
import type { AttachmentItem, ChatMessage, RetrievedSource } from "../types/chat";
import { AttachmentChip } from "./AttachmentChip";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { SourceCitations } from "./SourceCitations";

interface CopyMessageButtonProps {
  copied: boolean;
  onCopy: () => void;
  ariaLabel: string;
  className: string;
}

function CopyMessageButton({ copied, onCopy, ariaLabel, className }: CopyMessageButtonProps) {
  return (
    <button type="button" onClick={onCopy} className={className} aria-label={ariaLabel}>
      {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
      <span>{copied ? "Copié" : "Copier"}</span>
    </button>
  );
}

interface MessageItemProps {
  message: ChatMessage;
  isStreamingGlobal: boolean;
  onEditUserMessage: (messageId: string, newContent: string, attachments: AttachmentItem[]) => void;
  onRegenerateAssistant: (messageId: string) => void;
  onPreviewAttachment?: (attachment: AttachmentItem) => void;
  onOpenSource?: (source: RetrievedSource) => void;
}

export function MessageItem({
  message,
  isStreamingGlobal,
  onEditUserMessage,
  onRegenerateAssistant,
  onPreviewAttachment,
  onOpenSource,
}: MessageItemProps) {
  const [copied, setCopied] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [draft, setDraft] = useState(message.content);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleSaveEdit = () => {
    const trimmed = draft.trim();
    if (!trimmed) return;
    setIsEditing(false);
    onEditUserMessage(message.id, trimmed, message.attachments);
  };

  if (message.role === "user") {
    return (
      <article className="group py-2" aria-label="Message utilisateur">
        <div className="rounded-[2px] bg-[var(--mc-surface)] px-5 py-4">
          <div className="mb-2 flex items-center justify-between gap-2">
            <span className="text-[11px] font-bold uppercase tracking-widest text-[var(--mc-ink-muted)]">
              Vous
            </span>
            {!isEditing && !isStreamingGlobal && (
              <div className="mc-no-print flex items-center gap-1 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity">
                <CopyMessageButton
                  copied={copied}
                  onCopy={handleCopy}
                  ariaLabel="Copier le message"
                  className="inline-flex items-center gap-1 rounded-[2px] px-2 py-1 text-xs text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] hover:text-[var(--mc-ink-strong)] transition-colors cursor-pointer"
                />
                <button
                  type="button"
                  onClick={() => {
                    setDraft(message.content);
                    setIsEditing(true);
                  }}
                  className="inline-flex items-center gap-1 rounded-[2px] px-2 py-1 text-xs text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] hover:text-[var(--mc-ink-strong)] transition-colors cursor-pointer"
                  aria-label="Modifier le message"
                >
                  <Pencil className="h-3.5 w-3.5" />
                  <span>Modifier</span>
                </button>
              </div>
            )}
          </div>

          {message.attachments.length > 0 && (
            <div className="mb-3 flex flex-wrap items-start gap-2">
              {message.attachments.map((att) => (
                <AttachmentChip
                  key={att.id}
                  attachment={att}
                  variant="card"
                  onPreview={onPreviewAttachment}
                />
              ))}
            </div>
          )}

          {isEditing ? (
            <div className="space-y-3">
              <textarea
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                rows={3}
                aria-label="Modifier votre message"
                className="w-full resize-y rounded-[2px] bg-[var(--mc-canvas)] px-3 py-2.5 text-[0.95rem] leading-relaxed text-[var(--mc-ink)] border-0"
              />
              <div className="flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setIsEditing(false)}
                  className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--mc-surface-strong)] px-3 py-1.5 text-xs font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-active)] cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                  <span>Annuler</span>
                </button>
                <button
                  type="button"
                  onClick={handleSaveEdit}
                  disabled={!draft.trim()}
                  className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--mc-action-bg)] px-3 py-1.5 text-xs font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] disabled:opacity-40 cursor-pointer"
                >
                  <Check className="h-3.5 w-3.5" />
                  <span>Enregistrer et relancer</span>
                </button>
              </div>
            </div>
          ) : (
            <p className="m-0 whitespace-pre-wrap text-[0.96875rem] leading-relaxed text-[var(--mc-ink)]">
              {message.content}
            </p>
          )}
        </div>
      </article>
    );
  }

  const telemetryParts: string[] = [];
  if (message.model_used) {
    telemetryParts.push(
      message.fallback_from ? `fallback → ${message.model_used}` : message.model_used
    );
  }
  if (typeof message.ttft_ms === "number") {
    telemetryParts.push(`${message.ttft_ms} ms`);
  }
  const telemetryLabel = telemetryParts.join(" · ");

  return (
    <article className="group py-3" aria-label="Réponse de l'assistant">
      <div className="mb-2 flex flex-wrap items-center gap-2 text-[11px] uppercase tracking-widest text-[var(--mc-ink-muted)]">
        <span className="font-bold text-[var(--mc-ink-strong)]">Marianne</span>
      </div>

      <div className="min-h-[1.5rem]">
        {message.content ? <MarkdownRenderer content={message.content} /> : null}
        {message.isStreaming && <span className="mc-cursor" aria-label="Génération en cours" />}
      </div>

      {((message.sources && message.sources.length > 0) ||
        (message.graph_paths && message.graph_paths.length > 0) ||
        (message.visual_pages && message.visual_pages.length > 0)) && (
        <SourceCitations
          sources={message.sources ?? []}
          graphPaths={message.graph_paths}
          visualPages={message.visual_pages}
          onOpenSource={onOpenSource}
        />
      )}

      {(telemetryLabel || (!message.isStreaming && message.content)) && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          {telemetryLabel ? (
            <span
              data-testid="assistant-telemetry"
              className="font-mono text-[11px] text-[var(--mc-ink-muted)]"
              title={
                message.fallback_from
                  ? `Repli automatique depuis ${message.fallback_from}`
                  : undefined
              }
            >
              {telemetryLabel}
            </span>
          ) : (
            <span />
          )}

          {!message.isStreaming && message.content && (
            <div className="mc-no-print flex items-center gap-1 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity">
              <CopyMessageButton
                copied={copied}
                onCopy={handleCopy}
                ariaLabel="Copier la réponse"
                className="inline-flex items-center gap-1.5 rounded-[2px] px-2 py-1 text-xs text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface)] hover:text-[var(--mc-ink-strong)] transition-colors cursor-pointer"
              />
              {!isStreamingGlobal && (
                <button
                  type="button"
                  onClick={() => onRegenerateAssistant(message.id)}
                  className="inline-flex items-center gap-1.5 rounded-[2px] px-2 py-1 text-xs text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface)] hover:text-[var(--mc-ink-strong)] transition-colors cursor-pointer"
                  aria-label="Régénérer la réponse"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>Régénérer</span>
                </button>
              )}
            </div>
          )}
        </div>
      )}
    </article>
  );
}
