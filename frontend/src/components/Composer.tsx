import { ArrowUp, FileText, Image as ImageIcon, Paperclip, Square, X } from "lucide-react";
import { type DragEvent, type KeyboardEvent, useEffect, useRef, useState } from "react";
import { formatFileSize } from "../lib/dates";
import type { AttachmentItem } from "../types/chat";

interface ComposerProps {
  attachments: AttachmentItem[];
  isUploading: boolean;
  isStreaming: boolean;
  isBackendWaking?: boolean;
  onSend: (content: string) => void;
  onStop: () => void;
  onUploadFiles: (files: FileList | File[]) => void;
  onRemoveAttachment: (id: string) => void;
}

export function Composer({
  attachments,
  isUploading,
  isStreaming,
  isBackendWaking = false,
  onSend,
  onStop,
  onUploadFiles,
  onRemoveAttachment,
}: ComposerProps) {
  const [text, setText] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [text]);

  const submit = () => {
    const trimmed = text.trim();
    if (!trimmed || isStreaming || isUploading || isBackendWaking) return;
    setText("");
    onSend(trimmed);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (isUploading || isStreaming || isBackendWaking) return;
    setIsDragging(true);
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (isUploading || isStreaming || isBackendWaking) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onUploadFiles(e.dataTransfer.files);
    }
  };

  const canSend = Boolean(text.trim()) && !isUploading && !isStreaming && !isBackendWaking;

  return (
    <div className="mc-no-print w-full bg-[var(--mc-canvas)] px-4 sm:px-6 pt-2 pb-4">
      <div className="mx-auto w-full max-w-[760px]">
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`rounded-[2px] transition-colors ${
            isDragging
              ? "bg-[var(--mc-surface-strong)] border-l-[3px] border-l-[var(--mc-ink-strong)]"
              : "bg-[var(--mc-surface)]"
          } px-3.5 py-3`}
        >
          {attachments.length > 0 && (
            <div className="mb-2.5 flex flex-wrap gap-2" aria-label="Pièces jointes">
              {attachments.map((att) => (
                <span
                  key={att.id}
                  className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--mc-surface-strong)] pl-2.5 pr-1.5 py-1 text-xs text-[var(--mc-ink)]"
                >
                  {att.is_image ? (
                    <ImageIcon className="h-3.5 w-3.5 shrink-0" />
                  ) : (
                    <FileText className="h-3.5 w-3.5 shrink-0" />
                  )}
                  <span className="max-w-[180px] truncate font-medium">{att.filename}</span>
                  <span className="text-[var(--mc-ink-muted)]">
                    {formatFileSize(att.size_bytes)}
                  </span>
                  <button
                    type="button"
                    onClick={() => onRemoveAttachment(att.id)}
                    aria-label={`Retirer ${att.filename}`}
                    className="ml-0.5 inline-flex h-5 w-5 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-active)] hover:text-[var(--mc-ink-strong)] cursor-pointer"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              ))}
            </div>
          )}

          <div className="flex items-end gap-2">
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".png,.jpg,.jpeg,.webp,.pdf,.txt,.md,image/png,image/jpeg,image/webp,application/pdf,text/plain,text/markdown"
              className="hidden"
              onChange={(e) => {
                if (isUploading || isStreaming || isBackendWaking) return;
                if (e.target.files && e.target.files.length > 0) {
                  onUploadFiles(e.target.files);
                  e.target.value = "";
                }
              }}
            />

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isUploading || isStreaming || isBackendWaking}
              aria-label="Joindre un fichier"
              title="Joindre une image (PNG, JPEG, WEBP) ou un document (PDF, TXT, MD)"
              className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-[2px] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] disabled:opacity-40 transition-colors cursor-pointer disabled:cursor-not-allowed"
            >
              <Paperclip className="h-4 w-4" />
            </button>

            <textarea
              ref={textareaRef}
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={handleKeyDown}
              rows={1}
              placeholder={
                isUploading
                  ? "Téléversement en cours…"
                  : isBackendWaking
                    ? "Réveil du serveur en cours… Vous pouvez déjà rédiger votre message."
                    : "Écrivez votre message ou déposez un PDF / une image…"
              }
              aria-label="Message à envoyer"
              className="max-h-[220px] min-h-[36px] flex-1 resize-none bg-transparent py-1.5 text-[0.96875rem] leading-relaxed text-[var(--mc-ink)] placeholder:text-[var(--mc-ink-subtle)] border-0 focus:outline-none"
            />

            {isStreaming ? (
              <button
                type="button"
                onClick={onStop}
                aria-label="Arrêter la génération"
                className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-[2px] bg-[var(--mc-action-bg)] px-3 text-xs font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] transition-colors cursor-pointer"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                <span>Arrêter</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={submit}
                disabled={!canSend}
                aria-label="Envoyer le message"
                className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-[2px] bg-[var(--mc-action-bg)] text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] disabled:bg-[var(--mc-disabled-bg)] disabled:text-[var(--mc-disabled-ink)] transition-colors cursor-pointer disabled:cursor-not-allowed"
              >
                <ArrowUp className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        <p className="mt-2 text-center text-[11px] text-[var(--mc-ink-subtle)]">
          Session anonyme sans compte · Entrée pour envoyer, Maj+Entrée pour un retour à la ligne ·
          Images &amp; PDF (max 10 Mo)
        </p>
      </div>
    </div>
  );
}
