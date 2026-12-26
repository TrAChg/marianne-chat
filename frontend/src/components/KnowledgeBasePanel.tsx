import { BookOpen, ChevronDown, ChevronRight, FileText, Plus, Trash2, X } from "lucide-react";
import { useRef, useState } from "react";
import { formatEmbeddingStatus, knowledgeDocumentToAttachment } from "../lib/knowledge";
import type { AttachmentItem, KnowledgeDocument } from "../types/chat";

export interface KnowledgeBasePanelProps {
  documents: KnowledgeDocument[];
  isLoading: boolean;
  isUploading: boolean;
  isLoadingDemo: boolean;
  deletingIds?: string[];
  error: string | null;
  disabled?: boolean;
  onUploadDocument: (file: File) => void;
  onLoadDemoDocument: () => void;
  onRemoveDocument: (id: string) => void;
  onPreviewDocument: (attachment: AttachmentItem) => void;
  onDismissError: () => void;
}

export function KnowledgeBasePanel({
  documents,
  isLoading,
  isUploading,
  isLoadingDemo,
  deletingIds = [],
  error,
  disabled = false,
  onUploadDocument,
  onLoadDemoDocument,
  onRemoveDocument,
  onPreviewDocument,
  onDismissError,
}: KnowledgeBasePanelProps) {
  const [isExpanded, setIsExpanded] = useState(true);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const isBusy = disabled || isUploading || isLoadingDemo;

  return (
    <section
      aria-label="Base documentaire"
      className="mx-3 mb-3 rounded-[2px] bg-[var(--mc-canvas)] p-3"
    >
      <div className="flex items-center justify-between gap-1.5">
        <button
          type="button"
          onClick={() => setIsExpanded((prev) => !prev)}
          aria-expanded={isExpanded}
          className="inline-flex min-w-0 items-center gap-1.5 rounded-[2px] py-0.5 text-left text-[11px] font-bold uppercase tracking-wider text-[var(--mc-ink-muted)] hover:text-[var(--mc-ink-strong)] transition-colors cursor-pointer"
        >
          {isExpanded ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          )}
          <span className="truncate">Base documentaire</span>
          <span
            data-testid="kb-doc-count"
            className="shrink-0 rounded-[2px] bg-[var(--mc-surface)] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[var(--mc-ink-muted)]"
          >
            {documents.length}
          </span>
        </button>

        <div className="flex shrink-0 items-center gap-1">
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown"
            className="hidden"
            aria-label="Téléverser un document dans la base documentaire"
            onChange={(e) => {
              const selected = e.target.files?.[0];
              if (selected && !isBusy) {
                onUploadDocument(selected);
              }
              e.target.value = "";
            }}
          />
          <button
            type="button"
            disabled={isBusy}
            onClick={() => fileInputRef.current?.click()}
            aria-label="Ajouter un document"
            title="Ajouter un document PDF, TXT ou MD"
            className="inline-flex h-6 w-6 items-center justify-center rounded-[2px] bg-[var(--mc-surface)] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] disabled:opacity-40 transition-colors cursor-pointer disabled:cursor-not-allowed"
          >
            <Plus className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            disabled={isBusy}
            onClick={onLoadDemoDocument}
            aria-label="Document démo"
            title="Charger le guide de démonstration Marianne Chat"
            className="inline-flex h-6 items-center gap-1 rounded-[2px] bg-[var(--mc-surface)] px-2 text-[11px] font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] disabled:opacity-40 transition-colors cursor-pointer disabled:cursor-not-allowed"
          >
            <BookOpen className="h-3 w-3 shrink-0" aria-hidden="true" />
            <span>{isLoadingDemo ? "…" : "Démo"}</span>
          </button>
        </div>
      </div>

      {isExpanded && (
        <div className="mt-2.5 space-y-2">
          {error && (
            <div role="alert" className="mc-notice flex items-start justify-between gap-2 px-2.5 py-2 text-[11px]">
              <span className="min-w-0 break-words">{error}</span>
              <button
                type="button"
                onClick={onDismissError}
                aria-label="Fermer l'erreur de la base documentaire"
                className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] hover:text-[var(--mc-ink-strong)] cursor-pointer"
              >
                <X className="h-3 w-3" aria-hidden="true" />
              </button>
            </div>
          )}

          {(isUploading || isLoadingDemo) && (
            <p role="status" className="m-0 font-mono text-[11px] text-[var(--mc-ink-muted)]">
              {isLoadingDemo ? "Indexation du guide démo…" : "Indexation du document…"}
            </p>
          )}

          {isLoading && documents.length === 0 ? (
            <p className="m-0 text-[11px] text-[var(--mc-ink-subtle)]">Chargement…</p>
          ) : documents.length === 0 ? (
            <div className="space-y-2">
              <p className="m-0 text-[11px] leading-relaxed text-[var(--mc-ink-subtle)]">
                Ajoutez un PDF/MD ou chargez le guide démo pour tester le RAG.
              </p>
              <button
                type="button"
                disabled={isBusy}
                onClick={onLoadDemoDocument}
                className="flex w-full items-center justify-center gap-1.5 rounded-[2px] bg-[var(--mc-action-bg)] px-2.5 py-1.5 text-xs font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] disabled:opacity-40 transition-colors cursor-pointer disabled:cursor-not-allowed"
              >
                <BookOpen className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>
                  {isLoadingDemo ? "Indexation en cours…" : "Charger un document de démo"}
                </span>
              </button>
            </div>
          ) : (
            <ul className="max-h-40 space-y-1 overflow-y-auto list-none m-0 p-0">
              {documents.map((doc) => {
                const isDeleting = deletingIds.includes(doc.id);
                return (
                  <li
                    key={doc.id}
                    className="group flex items-center gap-1 rounded-[2px] bg-[var(--mc-surface)] px-2 py-1.5 transition-colors hover:bg-[var(--mc-surface-strong)]"
                  >
                    <button
                      type="button"
                      disabled={isDeleting}
                      onClick={() => onPreviewDocument(knowledgeDocumentToAttachment(doc))}
                      title={`Aperçu de ${doc.filename}`}
                      className="flex min-w-0 flex-1 items-start gap-2 text-left disabled:opacity-50 cursor-pointer disabled:cursor-not-allowed"
                    >
                      <FileText
                        className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--mc-ink-muted)]"
                        aria-hidden="true"
                      />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-xs font-medium text-[var(--mc-ink)]">
                          {doc.filename}
                        </span>
                        {doc.embedding_status === "indexing" ? (
                          <span className="flex flex-wrap items-center gap-1 font-mono text-[10px] text-[var(--mc-ink-muted)]">
                            <span>
                              {doc.chunk_count} {doc.chunk_count === 1 ? "bloc" : "blocs"} ·
                            </span>
                            <span
                              title="BM25 et GraphRAG sont déjà prêts à être interrogés pendant que les vecteurs denses terminent leur indexation en arrière-plan."
                              className="inline-flex items-center gap-1 rounded-[2px] bg-[var(--mc-surface-strong)] px-1 py-0.2 text-[var(--mc-ink)]"
                            >
                              <span className="mc-pulse-dot h-1.5 w-1.5" aria-hidden="true" />
                              <span>{formatEmbeddingStatus(doc.embedding_status)}</span>
                            </span>
                          </span>
                        ) : (
                          <span className="block font-mono text-[10px] text-[var(--mc-ink-muted)]">
                            {doc.chunk_count} {doc.chunk_count === 1 ? "bloc" : "blocs"} ·{" "}
                            {formatEmbeddingStatus(doc.embedding_status)}
                          </span>
                        )}
                      </span>
                    </button>
                    <button
                      type="button"
                      disabled={disabled || isDeleting}
                      onClick={() => onRemoveDocument(doc.id)}
                      aria-label={`Supprimer ${doc.filename}`}
                      className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-active)] hover:text-[var(--mc-ink-strong)] disabled:opacity-40 transition-colors cursor-pointer disabled:cursor-not-allowed"
                    >
                      <Trash2 className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
