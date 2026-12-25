import { Download, ExternalLink, FileText, Image as ImageIcon, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  fetchAttachmentBlob,
  fetchAttachmentText,
  isAttachmentExpiredError,
} from "../lib/api";
import { formatFileSize } from "../lib/dates";
import type { AttachmentItem } from "../types/chat";
import { MarkdownRenderer } from "./MarkdownRenderer";

interface AttachmentPreviewModalProps {
  attachment: AttachmentItem | null;
  onClose: () => void;
}

type PreviewState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "image"; blobUrl: string }
  | { status: "pdf"; blobUrl: string }
  | { status: "text"; blobUrl: string | null; textContent: string; isMarkdown: boolean }
  | { status: "expired-text"; extractedText: string; isMarkdown: boolean }
  | { status: "unavailable"; message: string };

function createBlobUrl(blob: Blob): string | null {
  if (typeof URL === "undefined" || typeof URL.createObjectURL !== "function") {
    return null;
  }
  return URL.createObjectURL(blob);
}

function revokeBlobUrl(url: string | null): void {
  if (url && typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
    URL.revokeObjectURL(url);
  }
}

async function readBlobAsText(blob: Blob): Promise<string> {
  if (typeof blob.text === "function") {
    return await blob.text();
  }
  return await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => reject(reader.error ?? new Error("Unable to read text content."));
    reader.readAsText(blob);
  });
}

async function resolveBlobPreview(
  attachment: AttachmentItem,
  blob: Blob,
  createdUrl: string | null
): Promise<PreviewState> {
  if (attachment.is_image) {
    return createdUrl
      ? { status: "image", blobUrl: createdUrl }
      : {
          status: "unavailable",
          message: "Impossible d'afficher l'aperçu de cette image dans ce navigateur.",
        };
  }

  if (attachment.mime_type === "application/pdf") {
    return createdUrl
      ? { status: "pdf", blobUrl: createdUrl }
      : {
          status: "unavailable",
          message: "Impossible d'afficher l'aperçu de ce document PDF dans ce navigateur.",
        };
  }

  const textContent = await readBlobAsText(blob);
  return {
    status: "text",
    blobUrl: createdUrl,
    textContent,
    isMarkdown: attachment.mime_type === "text/markdown",
  };
}

async function resolveExpiredFallback(
  attachment: AttachmentItem,
  signal: AbortSignal
): Promise<PreviewState> {
  if (attachment.is_image) {
    return {
      status: "unavailable",
      message: "Le fichier image original a expiré sur le serveur et n'est plus disponible.",
    };
  }

  const expiredMessage =
    "Le fichier original a expiré sur le serveur et aucun texte extrait n'est disponible.";

  try {
    const fallback = await fetchAttachmentText(attachment.id, signal);
    if (fallback.extracted_text && fallback.extracted_text.trim().length > 0) {
      return {
        status: "expired-text",
        extractedText: fallback.extracted_text,
        isMarkdown: attachment.mime_type === "text/markdown",
      };
    }
    return { status: "unavailable", message: expiredMessage };
  } catch {
    return { status: "unavailable", message: expiredMessage };
  }
}

async function fetchAttachmentPreviewState(
  attachment: AttachmentItem,
  signal: AbortSignal,
  isCancelled: () => boolean,
  onBlobUrlCreated: (url: string | null) => void
): Promise<PreviewState | null> {
  try {
    const blob = await fetchAttachmentBlob(attachment.id, signal);
    if (isCancelled()) return null;

    const createdUrl = createBlobUrl(blob);
    if (isCancelled()) {
      revokeBlobUrl(createdUrl);
      return null;
    }
    onBlobUrlCreated(createdUrl);

    const nextState = await resolveBlobPreview(attachment, blob, createdUrl);
    return isCancelled() ? null : nextState;
  } catch (err) {
    if (isCancelled()) return null;
    if (isAttachmentExpiredError(err)) {
      const fallbackState = await resolveExpiredFallback(attachment, signal);
      return isCancelled() ? null : fallbackState;
    }
    return {
      status: "unavailable",
      message: "Impossible de charger l'aperçu de cette pièce jointe.",
    };
  }
}

export function AttachmentPreviewModal({
  attachment,
  onClose,
}: AttachmentPreviewModalProps) {
  const [preview, setPreview] = useState<PreviewState>({ status: "idle" });
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (attachment) {
      closeButtonRef.current?.focus();
    }
  }, [attachment]);

  useEffect(() => {
    if (!attachment) {
      setPreview({ status: "idle" });
      return;
    }

    let cancelled = false;
    let activeBlobUrl: string | null = null;
    const controller = new AbortController();

    setPreview({ status: "loading" });

    void fetchAttachmentPreviewState(
      attachment,
      controller.signal,
      () => cancelled,
      (url) => {
        activeBlobUrl = url;
      }
    ).then((nextState) => {
      if (nextState) {
        setPreview(nextState);
      }
    });

    return () => {
      cancelled = true;
      controller.abort();
      revokeBlobUrl(activeBlobUrl);
    };
  }, [attachment]);

  if (!attachment) return null;

  const blobUrl =
    preview.status === "image" || preview.status === "pdf" || preview.status === "text"
      ? preview.blobUrl
      : null;

  return (
    <div
      className="mc-no-print fixed inset-0 z-50 flex items-center justify-center bg-[var(--mc-scrim)] p-3 sm:p-6"
      role="presentation"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="attachment-preview-title"
        onClick={(e) => e.stopPropagation()}
        className="flex max-h-[92vh] w-full max-w-4xl flex-col overflow-hidden rounded-[2px] bg-[var(--mc-canvas)] text-[var(--mc-ink)]"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 bg-[var(--mc-surface)] px-4 sm:px-5 py-3.5">
          <div className="flex min-w-0 items-center gap-2.5">
            {attachment.is_image ? (
              <ImageIcon className="h-4 w-4 shrink-0 text-[var(--mc-ink-muted)]" aria-hidden="true" />
            ) : (
              <FileText className="h-4 w-4 shrink-0 text-[var(--mc-ink-muted)]" aria-hidden="true" />
            )}
            <div className="min-w-0">
              <h2
                id="attachment-preview-title"
                className="m-0 truncate text-sm font-bold text-[var(--mc-ink-strong)]"
              >
                {attachment.filename}
              </h2>
              <p className="m-0 font-mono text-[11px] text-[var(--mc-ink-muted)]">
                {attachment.size_bytes > 0 ? `${formatFileSize(attachment.size_bytes)} · ` : ""}
                {attachment.mime_type}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {blobUrl && (
              <>
                <a
                  href={blobUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex h-8 items-center gap-1.5 rounded-[2px] bg-[var(--mc-surface-strong)] px-2.5 text-xs font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-active)] transition-colors no-underline"
                >
                  <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Ouvrir dans un nouvel onglet</span>
                </a>
                <a
                  href={blobUrl}
                  download={attachment.filename}
                  className="inline-flex h-8 items-center gap-1.5 rounded-[2px] bg-[var(--mc-action-bg)] px-2.5 text-xs font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] transition-colors no-underline"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Télécharger</span>
                </a>
              </>
            )}

            <button
              ref={closeButtonRef}
              type="button"
              onClick={onClose}
              aria-label="Fermer l'aperçu"
              className="inline-flex h-8 items-center gap-1 rounded-[2px] bg-[var(--mc-surface-strong)] px-2.5 text-xs font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-active)] transition-colors cursor-pointer"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Fermer</span>
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-auto bg-[var(--mc-canvas)] p-4 sm:p-5">
          {preview.status === "loading" && (
            <div
              role="status"
              className="flex min-h-[240px] items-center justify-center text-xs text-[var(--mc-ink-muted)]"
            >
              Chargement de l&apos;aperçu…
            </div>
          )}

          {preview.status === "image" && (
            <div className="flex min-h-[240px] items-center justify-center rounded-[2px] bg-[var(--mc-surface)] p-4">
              <img
                src={preview.blobUrl}
                alt={attachment.filename}
                className="max-h-[75vh] max-w-full object-contain"
              />
            </div>
          )}

          {preview.status === "pdf" && (
            <div className="space-y-3">
              <iframe
                src={preview.blobUrl}
                title={attachment.filename}
                className="h-[72vh] w-full rounded-[2px] bg-[var(--mc-surface)] border-0"
              />
              <p className="m-0 rounded-[2px] bg-[var(--mc-surface)] px-3.5 py-2 text-xs text-[var(--mc-ink-muted)]">
                Si le document ne s&apos;affiche pas dans votre navigateur, utilisez les boutons
                ci-dessus pour l&apos;ouvrir dans un nouvel onglet ou le télécharger.
              </p>
            </div>
          )}

          {preview.status === "text" && (
            <div className="rounded-[2px] bg-[var(--mc-surface)] p-4 sm:p-5">
              {preview.isMarkdown ? (
                <MarkdownRenderer content={preview.textContent} />
              ) : (
                <pre className="m-0 whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-[var(--mc-ink)]">
                  {preview.textContent}
                </pre>
              )}
            </div>
          )}

          {preview.status === "expired-text" && (
            <div className="space-y-4">
              <div role="status" className="mc-notice px-4 py-2.5 text-xs">
                Le fichier original a expiré sur le serveur — aperçu du texte extrait :
              </div>
              <div className="rounded-[2px] bg-[var(--mc-surface)] p-4 sm:p-5">
                {preview.isMarkdown ? (
                  <MarkdownRenderer content={preview.extractedText} />
                ) : (
                  <pre className="m-0 whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-[var(--mc-ink)]">
                    {preview.extractedText}
                  </pre>
                )}
              </div>
            </div>
          )}

          {preview.status === "unavailable" && (
            <div role="status" className="mc-notice px-4 py-3 text-xs">
              {preview.message}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
