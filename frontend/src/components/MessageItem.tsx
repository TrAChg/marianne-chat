import { Check, Copy, FileText, Image as ImageIcon, Pencil, RotateCcw, X } from "lucide-react";
import { useState } from "react";
import { formatFileSize } from "../lib/dates";
import type { AttachmentItem, ChatMessage } from "../types/chat";
import { MarkdownRenderer } from "./MarkdownRenderer";

interface MessageItemProps {
  message: ChatMessage;
  isStreamingGlobal: boolean;
  onEditUserMessage: (messageId: string, newContent: string, attachments: AttachmentItem[]) => void;
  onRegenerateAssistant: (messageId: string) => void;
}

export function MessageItem({
  message,
  isStreamingGlobal,
  onEditUserMessage,
  onRegenerateAssistant,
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
                <button
                  type="button"
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1 rounded-[2px] px-2 py-1 text-xs text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] hover:text-[var(--mc-ink-strong)] transition-colors cursor-pointer"
                  aria-label="Copier le message"
                >
                  {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                  <span>{copied ? "Copié" : "Copier"}</span>
                </button>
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
            <div className="mb-3 flex flex-wrap gap-2">
              {message.attachments.map((att) => (
                <span
                  key={att.id}
                  className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--mc-surface-strong)] px-2.5 py-1 text-xs text-[var(--mc-ink)]"
                >
                  {att.is_image ? (
                    <ImageIcon className="h-3.5 w-3.5 shrink-0" />
                  ) : (
                    <FileText className="h-3.5 w-3.5 shrink-0" />
                  )}
                  <span className="max-w-[200px] truncate font-medium">{att.filename}</span>
                  <span className="text-[var(--mc-ink-muted)]">
                    {formatFileSize(att.size_bytes)}
                  </span>
                </span>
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
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 rounded-[2px] px-2 py-1 text-xs text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface)] hover:text-[var(--mc-ink-strong)] transition-colors cursor-pointer"
                aria-label="Copier la réponse"
              >
                {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                <span>{copied ? "Copié" : "Copier"}</span>
              </button>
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
