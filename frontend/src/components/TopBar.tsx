import { PanelLeftOpen, SlidersHorizontal, X } from "lucide-react";
import { useEffect, useState } from "react";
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
}: TopBarProps) {
  const [isPromptDrawerOpen, setIsPromptDrawerOpen] = useState(false);
  const [promptDraft, setPromptDraft] = useState(customSystemPrompt);

  useEffect(() => {
    setPromptDraft(customSystemPrompt);
  }, [customSystemPrompt]);

  const activePersona = personas.find((p) => p.id === selectedPersonaId);
  const hasCustomPrompt = Boolean(customSystemPrompt.trim());

  const balancedModels = modelsCatalog?.models.filter((m) => m.tier === "balanced") ?? [];
  const flagshipModels = modelsCatalog?.models.filter((m) => m.tier === "flagship") ?? [];
  const openModels = modelsCatalog?.models.filter((m) => m.tier === "open") ?? [];

  return (
    <header className="w-full bg-[#FFFFFF]">
      <div className="mx-auto flex w-full max-w-[760px] flex-wrap items-center justify-between gap-2 px-4 sm:px-6 py-3">
        <div className="flex flex-wrap items-center gap-2">
          {!isSidebarOpen && (
            <button
              type="button"
              onClick={onOpenSidebar}
              aria-label="Ouvrir la barre latérale"
              className="inline-flex h-8 w-8 items-center justify-center rounded-[2px] bg-[#F6F6F6] text-[#161616] hover:bg-[#EEEEEE] transition-colors cursor-pointer"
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
            className="h-8 rounded-[2px] bg-[#F6F6F6] px-2.5 text-xs font-medium text-[#161616] hover:bg-[#EEEEEE] border-0 cursor-pointer"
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
            className="h-8 rounded-[2px] bg-[#F6F6F6] px-2.5 text-xs font-medium text-[#161616] hover:bg-[#EEEEEE] border-0 cursor-pointer"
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
            onClick={() => setIsPromptDrawerOpen((open) => !open)}
            aria-expanded={isPromptDrawerOpen}
            className={`inline-flex h-8 items-center gap-1.5 rounded-[2px] px-2.5 text-xs font-medium transition-colors cursor-pointer ${
              hasCustomPrompt || isPromptDrawerOpen
                ? "bg-[#000000] text-[#FFFFFF]"
                : "bg-[#F6F6F6] text-[#161616] hover:bg-[#EEEEEE]"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span>Prompt système</span>
          </button>
        </div>

        {fallbackNotice && (
          <div
            role="status"
            className="mc-notice px-2.5 py-1 text-[11px] font-mono text-[#161616]"
            title={`Repli automatique activé depuis ${fallbackNotice.fallbackFrom}`}
          >
            Repli · {fallbackNotice.modelUsed}
          </div>
        )}
      </div>

      {isPromptDrawerOpen && (
        <div className="mx-auto w-full max-w-[760px] px-4 sm:px-6 pb-3">
          <div className="rounded-[2px] bg-[#F6F6F6] p-4 space-y-3">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h2 className="m-0 text-xs font-bold uppercase tracking-wider text-[#000000]">
                  Instructions système personnalisées
                </h2>
                {activePersona && (
                  <p className="mt-1 mb-0 text-xs text-[#555555]">
                    Persona actif : <strong className="text-[#161616]">{activePersona.name}</strong>{" "}
                    — {activePersona.description}
                  </p>
                )}
              </div>
              <button
                type="button"
                onClick={() => setIsPromptDrawerOpen(false)}
                aria-label="Fermer le panneau du prompt système"
                className="inline-flex h-7 w-7 items-center justify-center rounded-[2px] text-[#555555] hover:bg-[#EEEEEE] hover:text-[#000000] cursor-pointer"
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
              className="w-full resize-y rounded-[2px] bg-[#FFFFFF] px-3 py-2 text-xs leading-relaxed text-[#161616] placeholder:text-[#666666] border-0"
            />

            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setPromptDraft("");
                  onSaveSystemPrompt("");
                }}
                className="rounded-[2px] bg-[#EEEEEE] px-3 py-1.5 text-xs font-medium text-[#161616] hover:bg-[#E5E5E5] cursor-pointer"
              >
                Réinitialiser
              </button>
              <button
                type="button"
                onClick={() => {
                  onSaveSystemPrompt(promptDraft);
                  setIsPromptDrawerOpen(false);
                }}
                className="rounded-[2px] bg-[#000000] px-3 py-1.5 text-xs font-medium text-[#FFFFFF] hover:bg-[#2A2A2A] cursor-pointer"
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
