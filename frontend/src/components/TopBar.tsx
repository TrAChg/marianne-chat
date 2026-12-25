import {
  BookOpen,
  Download,
  Moon,
  PanelLeftOpen,
  Printer,
  SlidersHorizontal,
  Sun,
  X,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { Theme } from "../lib/theme";
import type { FallbackNotice, ModelsCatalog, Persona } from "../types/chat";

interface TopBarProps {
  isSidebarOpen: boolean;
  onOpenSidebar: () => void;
  modelsCatalog: ModelsCatalog | null;
  personas: Persona[];
  selectedModelId: string;
  selectedPersonaId: string;
  customSystemPrompt: string;
  fallbackNotice: FallbackNotice | null;
  onSelectModel: (modelId: string) => void;
  onSelectPersona: (personaId: string) => void;
  onSaveSystemPrompt: (prompt: string) => void;
  isPromptDrawerOpen?: boolean;
  onPromptDrawerOpenChange?: (open: boolean) => void;
  canExport?: boolean;
  onExportMarkdown?: () => void;
  onPrint?: () => void;
  theme?: Theme;
  onToggleTheme?: () => void;
  useRag?: boolean;
  knowledgeDocCount?: number;
  onToggleRag?: () => void;
}

export function TopBar({
  isSidebarOpen,
  onOpenSidebar,
  modelsCatalog,
  personas,
  selectedModelId,
  selectedPersonaId,
  customSystemPrompt,
  fallbackNotice,
  onSelectModel,
  onSelectPersona,
  onSaveSystemPrompt,
  isPromptDrawerOpen: controlledPromptOpen,
  onPromptDrawerOpenChange,
  canExport = false,
  onExportMarkdown,
  onPrint,
  theme = "light",
  onToggleTheme,
  useRag = true,
  knowledgeDocCount = 0,
  onToggleRag,
}: TopBarProps) {
  const [uncontrolledPromptOpen, setUncontrolledPromptOpen] = useState(false);
  const [promptDraft, setPromptDraft] = useState(customSystemPrompt);

  const isPromptDrawerOpen =
    controlledPromptOpen !== undefined ? controlledPromptOpen : uncontrolledPromptOpen;

  const setPromptDrawerOpen = (next: boolean) => {
    if (onPromptDrawerOpenChange) {
      onPromptDrawerOpenChange(next);
    } else {
      setUncontrolledPromptOpen(next);
    }
  };

  useEffect(() => {
    setPromptDraft(customSystemPrompt);
  }, [customSystemPrompt]);

  const activePersona = personas.find((p) => p.id === selectedPersonaId);
  const hasCustomPrompt = Boolean(customSystemPrompt.trim());

  const balancedModels = modelsCatalog?.models.filter((m) => m.tier === "balanced") ?? [];
  const flagshipModels = modelsCatalog?.models.filter((m) => m.tier === "flagship") ?? [];
  const openModels = modelsCatalog?.models.filter((m) => m.tier === "open") ?? [];

  return (
    <header className="mc-no-print w-full bg-[var(--mc-canvas)]">
      <div className="mx-auto flex w-full max-w-[760px] flex-wrap items-center justify-between gap-2 px-4 sm:px-6 py-3">
        <div className="flex flex-wrap items-center gap-2">
          {!isSidebarOpen && (
            <button
              type="button"
              onClick={onOpenSidebar}
              aria-label="Ouvrir la barre latérale"
              className="inline-flex h-8 w-8 items-center justify-center rounded-[2px] bg-[var(--mc-surface)] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] transition-colors cursor-pointer"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          )}

          <label className="sr-only" htmlFor="model-selector">
            Sélection du modèle
          </label>
          <select
            id="model-selector"
            aria-label="Sélection du modèle"
            value={selectedModelId}
            onChange={(e) => onSelectModel(e.target.value)}
            className="h-8 rounded-[2px] bg-[var(--mc-surface)] px-2.5 text-xs font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] border-0 cursor-pointer"
          >
            <option value="auto">Auto · Flash-Lite → Gemma</option>
            {balancedModels.length > 0 && (
              <optgroup label="Équilibré (500 RPD)">
                {balancedModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </optgroup>
            )}
            {flagshipModels.length > 0 && (
              <optgroup label="Flagship (repli auto)">
                {flagshipModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </optgroup>
            )}
            {openModels.length > 0 && (
              <optgroup label="Gemma (14.4K RPD)">
                {openModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </optgroup>
            )}
          </select>

          <label className="sr-only" htmlFor="persona-selector">
            Sélection du persona
          </label>
          <select
            id="persona-selector"
            aria-label="Sélection du persona"
            value={selectedPersonaId}
            onChange={(e) => onSelectPersona(e.target.value)}
            className="h-8 rounded-[2px] bg-[var(--mc-surface)] px-2.5 text-xs font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] border-0 cursor-pointer"
          >
            {personas.length === 0 ? (
              <option value="general">Assistant Général</option>
            ) : (
              personas.map((persona) => (
                <option key={persona.id} value={persona.id}>
                  {persona.name}
                </option>
              ))
            )}
          </select>

          <button
            type="button"
            onClick={() => setPromptDrawerOpen(!isPromptDrawerOpen)}
            aria-expanded={isPromptDrawerOpen}
            className={`inline-flex h-8 items-center gap-1.5 rounded-[2px] px-2.5 text-xs font-medium transition-colors cursor-pointer ${
              hasCustomPrompt || isPromptDrawerOpen
                ? "bg-[var(--mc-action-bg)] text-[var(--mc-action-ink)]"
                : "bg-[var(--mc-surface)] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)]"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span>Prompt système</span>
          </button>

          {onToggleRag && (
            <button
              type="button"
              onClick={onToggleRag}
              aria-pressed={useRag}
              title={
                useRag
                  ? "Recherche documentaire (RAG Hybride) activée pour les requêtes"
                  : "Recherche documentaire (RAG) désactivée"
              }
              className={`inline-flex h-8 items-center gap-1.5 rounded-[2px] px-2.5 text-xs font-medium transition-colors cursor-pointer ${
                useRag
                  ? "bg-[var(--mc-action-bg)] text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)]"
                  : "bg-[var(--mc-surface)] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] hover:text-[var(--mc-ink)]"
              }`}
            >
              <BookOpen className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>{useRag ? "RAG · Actif" : "RAG · Inactif"}</span>
              {knowledgeDocCount > 0 && (
                <span className="font-mono text-[10px] opacity-80">({knowledgeDocCount})</span>
              )}
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {fallbackNotice && (
            <div
              role="status"
              className="mc-notice px-2.5 py-1 text-[11px] font-mono text-[var(--mc-ink)]"
              title={`Repli automatique activé depuis ${fallbackNotice.fallbackFrom}`}
            >
              Repli · {fallbackNotice.modelUsed}
            </div>
          )}

          {canExport && onExportMarkdown && (
            <button
              type="button"
              onClick={onExportMarkdown}
              aria-label="Exporter en Markdown"
              title="Exporter la conversation (.md)"
              className="inline-flex h-8 items-center gap-1 rounded-[2px] bg-[var(--mc-surface)] px-2.5 text-xs font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] transition-colors cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">.md</span>
            </button>
          )}

          {canExport && onPrint && (
            <button
              type="button"
              onClick={onPrint}
              aria-label="Imprimer ou enregistrer en PDF"
              title="Imprimer / PDF"
              className="inline-flex h-8 items-center gap-1 rounded-[2px] bg-[var(--mc-surface)] px-2.5 text-xs font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] transition-colors cursor-pointer"
            >
              <Printer className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">PDF</span>
            </button>
          )}

          {onToggleTheme && (
            <button
              type="button"
              onClick={onToggleTheme}
              aria-label={theme === "dark" ? "Activer le thème clair" : "Activer le thème sombre"}
              aria-pressed={theme === "dark"}
              title={theme === "dark" ? "Passer en mode clair" : "Passer en mode sombre"}
              className="inline-flex h-8 w-8 items-center justify-center rounded-[2px] bg-[var(--mc-surface)] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] transition-colors cursor-pointer"
            >
              {theme === "dark" ? (
                <Sun className="h-3.5 w-3.5" />
              ) : (
                <Moon className="h-3.5 w-3.5" />
              )}
            </button>
          )}
        </div>
      </div>

      {isPromptDrawerOpen && (
        <div className="mx-auto w-full max-w-[760px] px-4 sm:px-6 pb-3">
          <div className="rounded-[2px] bg-[var(--mc-surface)] p-4 space-y-3">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h2 className="m-0 text-xs font-bold uppercase tracking-wider text-[var(--mc-ink-strong)]">
                  Instructions système personnalisées
                </h2>
                {activePersona && (
                  <p className="mt-1 mb-0 text-xs text-[var(--mc-ink-muted)]">
                    Persona actif :{" "}
                    <strong className="text-[var(--mc-ink)]">{activePersona.name}</strong> —{" "}
                    {activePersona.description}
                  </p>
                )}
              </div>
              <button
                type="button"
                onClick={() => setPromptDrawerOpen(false)}
                aria-label="Fermer le panneau du prompt système"
                className="inline-flex h-7 w-7 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] hover:text-[var(--mc-ink-strong)] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            <textarea
              value={promptDraft}
              onChange={(e) => setPromptDraft(e.target.value)}
              rows={3}
              placeholder={
                activePersona?.system_prompt ??
                "Laissez vide pour utiliser le prompt par défaut du persona sélectionné."
              }
              aria-label="Prompt système personnalisé"
              className="w-full resize-y rounded-[2px] bg-[var(--mc-canvas)] px-3 py-2 text-xs leading-relaxed text-[var(--mc-ink)] placeholder:text-[var(--mc-ink-subtle)] border-0"
            />

            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setPromptDraft("");
                  onSaveSystemPrompt("");
                }}
                className="rounded-[2px] bg-[var(--mc-surface-strong)] px-3 py-1.5 text-xs font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-active)] cursor-pointer"
              >
                Réinitialiser
              </button>
              <button
                type="button"
                onClick={() => {
                  onSaveSystemPrompt(promptDraft);
                  setPromptDrawerOpen(false);
                }}
                className="rounded-[2px] bg-[var(--mc-action-bg)] px-3 py-1.5 text-xs font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] cursor-pointer"
              >
                Appliquer
              </button>
            </div>
          </div>
        </div>
      )}
    </header>
  );
}
