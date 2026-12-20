import { FileText, Image as ImageIcon, ImageOff, X } from "lucide-react";
import { useEffect, useState } from "react";
import { fetchAttachmentBlob } from "../lib/api";
import { formatFileSize } from "../lib/dates";
import type { AttachmentItem } from "../types/chat";

type ThumbnailStatus = "idle" | "loading" | "ready" | "error";

interface ThumbnailState {
  status: ThumbnailStatus;
  url: string | null;
}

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

function useAttachmentImageThumbnail(attachmentId: string, enabled: boolean) {
  const [state, setState] = useState<ThumbnailState>(() => ({
    status: enabled ? "loading" : "idle",
    url: null,
  }));

  useEffect(() => {
    if (!enabled) {
      setState({ status: "idle", url: null });
      return;
    }

    let cancelled = false;
    let activeUrl: string | null = null;
    const controller = new AbortController();

    setState({ status: "loading", url: null });

    fetchAttachmentBlob(attachmentId, controller.signal)
      .then((blob) => {
        if (cancelled) return;
        const createdUrl = createBlobUrl(blob);
        if (!createdUrl) {
          setState({ status: "error", url: null });
          return;
        }
        activeUrl = createdUrl;
        setState({ status: "ready", url: createdUrl });
      })
      .catch(() => {
        if (!cancelled) {
          setState({ status: "error", url: null });
        }
      });

    return () => {
      cancelled = true;
      controller.abort();
      revokeBlobUrl(activeUrl);
    };
  }, [attachmentId, enabled]);

  const markError = () => {
    setState((prev) => (prev.status === "error" ? prev : { status: "error", url: null }));
  };

  return { ...state, markError };
}

interface AttachmentChipProps {
  attachment: AttachmentItem;
  variant: "compact" | "card";
  onPreview?: (attachment: AttachmentItem) => void;
  onRemove?: (id: string) => void;
}

export function AttachmentChip({
  attachment,
  variant,
  onPreview,
  onRemove,
}: AttachmentChipProps) {
  const thumbnail = useAttachmentImageThumbnail(attachment.id, attachment.is_image);
  const previewLabel = `Aperçu de ${attachment.filename}`;

  const handlePreview = () => {
    onPreview?.(attachment);
  };

  if (attachment.is_image && variant === "card") {
    if (thumbnail.status === "error") {
      return (
        <button
          type="button"
          onClick={handlePreview}
          aria-label={previewLabel}
          className="inline-flex items-center gap-2 rounded-[2px] bg-[var(--mc-surface-strong)] px-2.5 py-1.5 text-left text-xs text-[var(--mc-ink)] hover:bg-[var(--mc-surface-active)] transition-colors cursor-pointer"
        >
          <ImageOff className="h-3.5 w-3.5 shrink-0 text-[var(--mc-ink-muted)]" aria-hidden="true" />
          <span className="max-w-[180px] truncate font-medium">{attachment.filename}</span>
          <span className="text-[11px] text-[var(--mc-ink-muted)]">Fichier indisponible</span>
        </button>
      );
    }

    return (
      <button
        type="button"
        onClick={handlePreview}
        aria-label={previewLabel}
        className="group/thumb flex w-[144px] flex-col overflow-hidden rounded-[2px] bg-[var(--mc-surface-strong)] text-left text-xs text-[var(--mc-ink)] hover:bg-[var(--mc-surface-active)] transition-colors cursor-pointer"
      >
        <div className="flex h-[108px] w-full items-center justify-center overflow-hidden bg-[var(--mc-canvas)]">
          {thumbnail.status === "ready" && thumbnail.url ? (
            <img
              src={thumbnail.url}
              alt={attachment.filename}
              onError={thumbnail.markError}
              className="h-full w-full object-cover"
            />
          ) : (
            <ImageIcon
              className="h-5 w-5 text-[var(--mc-ink-muted)]"
              aria-hidden="true"
            />
          )}
        </div>
        <div className="w-full px-2 py-1.5">
          <div className="truncate text-[11px] font-medium text-[var(--mc-ink)]">
            {attachment.filename}
          </div>
          <div className="text-[10px] text-[var(--mc-ink-muted)]">
            {formatFileSize(attachment.size_bytes)}
          </div>
        </div>
      </button>
    );
  }

  if (attachment.is_image && variant === "compact") {
    return (
      <div className="inline-flex items-center gap-1 rounded-[2px] bg-[var(--mc-surface-strong)] p-1 pr-1.5 text-xs text-[var(--mc-ink)]">
        <button
          type="button"
          onClick={handlePreview}
          aria-label={previewLabel}
          className="inline-flex items-center gap-2 rounded-[2px] px-1 py-0.5 text-left hover:bg-[var(--mc-surface-active)] transition-colors cursor-pointer"
        >
          {thumbnail.status === "ready" && thumbnail.url ? (
            <img
              src={thumbnail.url}
              alt={attachment.filename}
              onError={thumbnail.markError}
              className="h-10 w-10 shrink-0 rounded-[2px] bg-[var(--mc-canvas)] object-cover"
            />
          ) : thumbnail.status === "error" ? (
            <ImageOff
              className="h-3.5 w-3.5 shrink-0 text-[var(--mc-ink-muted)]"
              aria-hidden="true"
            />
          ) : (
            <span className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-[2px] bg-[var(--mc-surface-active)] text-[var(--mc-ink-muted)]">
              <ImageIcon className="h-4 w-4" aria-hidden="true" />
            </span>
          )}
          <span className="flex min-w-0 flex-col">
            <span className="max-w-[160px] truncate font-medium">{attachment.filename}</span>
            <span className="text-[11px] text-[var(--mc-ink-muted)]">
              {thumbnail.status === "error"
                ? "Fichier indisponible"
                : formatFileSize(attachment.size_bytes)}
            </span>
          </span>
        </button>

        {onRemove && (
          <button
            type="button"
            onClick={() => onRemove(attachment.id)}
            aria-label={`Retirer ${attachment.filename}`}
            className="ml-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-active)] hover:text-[var(--mc-ink-strong)] cursor-pointer"
          >
            <X className="h-3 w-3" />
          </button>
        )}
      </div>
    );
  }

  if (variant === "compact") {
    return (
      <div className="inline-flex items-center gap-1 rounded-[2px] bg-[var(--mc-surface-strong)] pl-1 pr-1.5 py-0.5 text-xs text-[var(--mc-ink)]">
        <button
          type="button"
          onClick={handlePreview}
          aria-label={previewLabel}
          className="inline-flex items-center gap-1.5 rounded-[2px] px-1.5 py-0.5 text-left hover:bg-[var(--mc-surface-active)] transition-colors cursor-pointer"
        >
          <FileText className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="max-w-[180px] truncate font-medium">{attachment.filename}</span>
          <span className="text-[var(--mc-ink-muted)]">
            {formatFileSize(attachment.size_bytes)}
          </span>
        </button>
        {onRemove && (
          <button
            type="button"
            onClick={() => onRemove(attachment.id)}
            aria-label={`Retirer ${attachment.filename}`}
            className="ml-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-active)] hover:text-[var(--mc-ink-strong)] cursor-pointer"
          >
            <X className="h-3 w-3" />
          </button>
        )}
      </div>
    );
  }

  return (
    <button
      type="button"
      onClick={handlePreview}
      aria-label={previewLabel}
      className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--mc-surface-strong)] px-2.5 py-1.5 text-left text-xs text-[var(--mc-ink)] hover:bg-[var(--mc-surface-active)] transition-colors cursor-pointer"
    >
      <FileText className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span className="max-w-[200px] truncate font-medium">{attachment.filename}</span>
      <span className="text-[var(--mc-ink-muted)]">{formatFileSize(attachment.size_bytes)}</span>
    </button>
  );
}
