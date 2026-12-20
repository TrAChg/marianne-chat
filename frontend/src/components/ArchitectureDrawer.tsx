import { ExternalLink, X } from "lucide-react";
import { useEffect, useRef } from "react";
import type { ModelsCatalog } from "../types/chat";

const DEFAULT_CHAIN = [
  "gemini-3.5-flash-lite",
  "gemini-3.1-flash-lite",
  "gemma-4-31b-it",
  "gemma-4-26b-a4b-it",
];

const GITHUB_REPO_URL = "https://github.com/TrAChg/marianne-chat";

interface ArchitectureDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  modelsCatalog: ModelsCatalog | null;
}

export function ArchitectureDrawer({
  isOpen,
  onClose,
  modelsCatalog,
}: ArchitectureDrawerProps) {
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (isOpen) {
      closeButtonRef.current?.focus();
    }
  }, [isOpen]);

  if (!isOpen) return null;

  const fallbackChain =
    modelsCatalog?.fallback_chain && modelsCatalog.fallback_chain.length > 0
      ? modelsCatalog.fallback_chain
      : DEFAULT_CHAIN;

  return (
    <div
      className="mc-no-print fixed inset-0 z-50 flex justify-end bg-[var(--mc-scrim)]"
      role="presentation"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="architecture-drawer-title"
        onClick={(e) => e.stopPropagation()}
        className="flex h-full w-full max-w-md flex-col bg-[var(--mc-canvas)] text-[var(--mc-ink)]"
      >
        <div className="flex items-start justify-between gap-4 px-6 pt-6 pb-4">
          <div>
            <div className="mb-3 h-[3px] w-8 bg-[var(--mc-ink-strong)]" aria-hidden="true" />
            <h2
              id="architecture-drawer-title"
              className="m-0 text-lg font-bold tracking-tight text-[var(--mc-ink-strong)]"
            >
              À propos &amp; Architecture
            </h2>
            <p className="mt-1 mb-0 text-xs leading-relaxed text-[var(--mc-ink-muted)]">
              Conception technique de Marianne Chat — interface DSFR monochrome sans compte.
            </p>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label="Fermer le panneau Architecture"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-[2px] bg-[var(--mc-surface)] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] transition-colors cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-6 pb-6 space-y-3">
          <section className="rounded-[2px] bg-[var(--mc-surface)] p-4">
            <h3 className="m-0 text-xs font-bold uppercase tracking-wider text-[var(--mc-ink-strong)]">
              Streaming SSE asynchrone
            </h3>
            <p className="mt-1.5 mb-0 text-xs leading-relaxed text-[var(--mc-ink)]">
              Backend FastAPI asynchrone diffusant les réponses en Server-Sent Events (
              <code className="font-mono text-[11px]">meta</code>,{" "}
              <code className="font-mono text-[11px]">token</code>,{" "}
              <code className="font-mono text-[11px]">title</code>,{" "}
              <code className="font-mono text-[11px]">done</code>) avec mesure client du temps au
              premier jeton (TTFT) et annulation immédiate.
            </p>
          </section>

          <section className="rounded-[2px] bg-[var(--mc-surface)] p-4">
            <h3 className="m-0 text-xs font-bold uppercase tracking-wider text-[var(--mc-ink-strong)]">
              Repli automatique 4 modèles (Google AI Studio)
            </h3>
            <p className="mt-1.5 mb-2 text-xs leading-relaxed text-[var(--mc-ink)]">
              Bascule transparente avant le premier jeton en cas de quota ou d&apos;erreur amont :
            </p>
            <p className="m-0 rounded-[2px] bg-[var(--mc-surface-strong)] px-3 py-2 font-mono text-[11px] leading-relaxed text-[var(--mc-ink-strong)] break-words">
              {fallbackChain.join(" → ")}
            </p>
          </section>

          <section className="rounded-[2px] bg-[var(--mc-surface)] p-4">
            <h3 className="m-0 text-xs font-bold uppercase tracking-wider text-[var(--mc-ink-strong)]">
              Pipeline multimodal PDF &amp; Images
            </h3>
            <p className="mt-1.5 mb-0 text-xs leading-relaxed text-[var(--mc-ink)]">
              Extraction texte des documents PDF, TXT et Markdown côté serveur et transmission
              multimodale native des images (PNG, JPEG, WEBP jusqu&apos;à 10 Mo).
            </p>
          </section>

          <section className="rounded-[2px] bg-[var(--mc-surface)] p-4">
            <h3 className="m-0 text-xs font-bold uppercase tracking-wider text-[var(--mc-ink-strong)]">
              Isolation sans compte &amp; limitation de débit IP
            </h3>
            <p className="mt-1.5 mb-0 text-xs leading-relaxed text-[var(--mc-ink)]">
              Sessions anonymes isolées par UUID (<code className="font-mono text-[11px]">X-Client-ID</code>{" "}
              + cookie HttpOnly) sur SQLite asynchrone, protégées par une limitation de débit IP en
              fenêtre glissante (15 req/min · 100 req/jour).
            </p>
          </section>

          <section className="rounded-[2px] bg-[var(--mc-surface)] p-4">
            <h3 className="m-0 text-xs font-bold uppercase tracking-wider text-[var(--mc-ink-strong)]">
              Accessibilité DSFR monochrome &amp; raccourcis
            </h3>
            <p className="mt-1.5 mb-2 text-xs leading-relaxed text-[var(--mc-ink)]">
              Typographie officielle Marianne, thèmes clair et sombre 100 % noir et blanc sans
              bordure ni ombre, export Markdown et impression PDF institutionnelle.
            </p>
            <div className="flex flex-wrap gap-2 font-mono text-[11px] text-[var(--mc-ink-muted)]">
              <span className="rounded-[2px] bg-[var(--mc-surface-strong)] px-2 py-0.5 text-[var(--mc-ink)]">
                Ctrl/Cmd+K · Recherche
              </span>
              <span className="rounded-[2px] bg-[var(--mc-surface-strong)] px-2 py-0.5 text-[var(--mc-ink)]">
                Esc · Fermer
              </span>
            </div>
          </section>
        </div>

        <div className="bg-[var(--mc-surface)] px-6 py-4">
          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="flex w-full items-center justify-center gap-2 rounded-[2px] bg-[var(--mc-action-bg)] px-4 py-2.5 text-xs font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] transition-colors no-underline"
          >
            <span>Voir le code source sur GitHub</span>
            <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
        </div>
      </div>
    </div>
  );
}
