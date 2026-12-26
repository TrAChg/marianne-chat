import { ChevronDown, ChevronRight, FileText, Network, X } from "lucide-react";
import { useState } from "react";
import { resolveSourcesRetrievalLabel } from "../lib/knowledge";
import type { GraphPathItem, RetrievedSource } from "../types/chat";

interface SourceCitationsProps {
  sources: RetrievedSource[];
  graphPaths?: GraphPathItem[];
  onOpenSource?: (source: RetrievedSource) => void;
}

export function SourceCitations({
  sources,
  graphPaths = [],
  onOpenSource,
}: SourceCitationsProps) {
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [graphOpen, setGraphOpen] = useState(false);

  if (sources.length === 0 && graphPaths.length === 0) return null;

  const retrievalLabel = resolveSourcesRetrievalLabel(sources, graphPaths);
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

      {sources.length > 0 && (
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
                {source.retrieval_mode === "graph_bridge" && (
                  <span className="shrink-0 rounded-[2px] bg-[var(--mc-surface-strong)] px-1 py-0.2 font-mono text-[10px] text-[var(--mc-ink-strong)]">
                    Pont graphe
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}

      {graphPaths.length > 0 && (
        <div className="rounded-[2px] bg-[var(--mc-surface)] px-3 py-2">
          <button
            type="button"
            aria-expanded={graphOpen}
            onClick={() => setGraphOpen((prev) => !prev)}
            className="flex w-full items-center justify-between gap-2 text-left text-xs font-medium text-[var(--mc-ink)] hover:text-[var(--mc-ink-strong)] cursor-pointer"
          >
            <span className="inline-flex items-center gap-1.5">
              <Network className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Relations du graphe ({graphPaths.length})</span>
            </span>
            {graphOpen ? (
              <ChevronDown className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            )}
          </button>

          {graphOpen && (
            <ul className="mt-2 space-y-1.5 border-t border-[var(--mc-surface-active)] pt-2">
              {graphPaths.map((path, idx) => (
                <li
                  key={`${path.evidence_chunk_id}-${path.source_entity}-${path.target_entity}-${idx}`}
                  title={path.evidence_excerpt}
                  className="text-[11px] leading-snug text-[var(--mc-ink)]"
                >
                  <div className="flex flex-wrap items-center gap-1 font-mono">
                    <span className="font-semibold text-[var(--mc-ink-strong)]">
                      {path.source_entity}
                    </span>
                    <span className="text-[var(--mc-ink-muted)]">→ {path.relation} →</span>
                    <span className="font-semibold text-[var(--mc-ink-strong)]">
                      {path.target_entity}
                    </span>
                    {typeof path.evidence_page === "number" && (
                      <span className="text-[var(--mc-ink-muted)]">· p. {path.evidence_page}</span>
                    )}
                  </div>
                  {path.evidence_excerpt && (
                    <p className="mt-0.5 line-clamp-2 text-[11px] text-[var(--mc-ink-muted)]">
                      {path.evidence_excerpt}
                    </p>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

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
