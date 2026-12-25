import { FileText, X } from "lucide-react";
import { useState } from "react";
import { resolveSourcesRetrievalLabel } from "../lib/knowledge";
import type { RetrievedSource } from "../types/chat";

interface SourceCitationsProps {
  sources: RetrievedSource[];
  onOpenSource?: (source: RetrievedSource) => void;
}

export function SourceCitations({ sources, onOpenSource }: SourceCitationsProps) {
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);

  if (sources.length === 0) return null;

  const retrievalLabel = resolveSourcesRetrievalLabel(sources);
  const selectedSource = sources.find((source) => source.chunk_id === selectedChunkId) ?? null;

  return (
    <section aria-label="Sources citées" className="mt-3 space-y-2">
      <div className="flex items-center gap-2">
        <span className="text-[11px] font-bold uppercase tracking-wider text-[var(--mc-ink-muted)]">
          Sources
        </span>
        <span className="rounded-[2px] bg-[var(--mc-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--mc-ink-muted)]">
          {retrievalLabel}
        </span>
      </div>

      <div className="flex flex-wrap gap-1.5">
        {sources.map((source) => {
          const isSelected = source.chunk_id === selectedChunkId;
          return (
            <button
              key={source.chunk_id}
              type="button"
              aria-expanded={isSelected}
              onClick={() => setSelectedChunkId(isSelected ? null : source.chunk_id)}
              className={`inline-flex max-w-full items-center gap-1.5 rounded-[2px] px-2 py-1 text-left text-xs transition-colors cursor-pointer ${
                isSelected
                  ? "bg-[var(--mc-action-bg)] text-[var(--mc-action-ink)]"
                  : "bg-[var(--mc-surface)] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)]"
              }`}
            >
              <span className="shrink-0 font-mono font-bold">[{source.index}]</span>
              <span className="max-w-[200px] truncate font-medium">{source.filename}</span>
              {typeof source.page_number === "number" && (
                <span className="shrink-0 font-mono text-[11px] opacity-75">
                  · p. {source.page_number}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {selectedSource && (
        <div
          role="region"
          aria-label={`Extrait source ${selectedSource.index}`}
          className="mc-notice px-4 py-3 space-y-2.5"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0 font-mono text-[11px] text-[var(--mc-ink-muted)]">
              <strong className="text-[var(--mc-ink-strong)]">[{selectedSource.index}]</strong>{" "}
              <span className="break-all text-[var(--mc-ink)]">{selectedSource.filename}</span>
              {typeof selectedSource.page_number === "number" && (
                <span> · p. {selectedSource.page_number}</span>
              )}
            </div>
            <button
              type="button"
              onClick={() => setSelectedChunkId(null)}
              aria-label="Fermer l'extrait"
              className="mc-no-print inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] hover:text-[var(--mc-ink-strong)] cursor-pointer"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>

          <p className="m-0 text-xs leading-relaxed text-[var(--mc-ink)]">
            « {selectedSource.excerpt} »
          </p>

          {onOpenSource && (
            <div className="mc-no-print flex justify-end">
              <button
                type="button"
                onClick={() => onOpenSource(selectedSource)}
                className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--mc-action-bg)] px-2.5 py-1 text-xs font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] transition-colors cursor-pointer"
              >
                <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Ouvrir le document</span>
              </button>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
