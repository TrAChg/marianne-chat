import { RotateCw, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { AttachmentPreviewModal } from "./components/AttachmentPreviewModal";
import { Composer } from "./components/Composer";
import { MessageList } from "./components/MessageList";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { WelcomeScreen } from "./components/WelcomeScreen";
import { useChatSession } from "./hooks/useChatSession";
import { useTheme } from "./hooks/useTheme";
import { downloadConversationMarkdown } from "./lib/exportConversation";
import type { AttachmentItem } from "./types/chat";

export function App() {
  const [isSidebarOpen, setIsSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 768 : true
  );
  const [isPromptDrawerOpen, setIsPromptDrawerOpen] = useState(false);
  const [previewAttachment, setPreviewAttachment] = useState<AttachmentItem | null>(null);

  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const pendingSearchFocusRef = useRef(false);

  const { theme, toggleTheme } = useTheme();
  const session = useChatSession();

  useEffect(() => {
    if (isSidebarOpen && pendingSearchFocusRef.current) {
      pendingSearchFocusRef.current = false;
      searchInputRef.current?.focus();
      searchInputRef.current?.select();
    }
  }, [isSidebarOpen]);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (
        (e.ctrlKey || e.metaKey) &&
        !e.shiftKey &&
        !e.altKey &&
        e.key.toLowerCase() === "k"
      ) {
        e.preventDefault();
        setPreviewAttachment(null);
        setIsPromptDrawerOpen(false);
        if (isSidebarOpen && searchInputRef.current) {
          searchInputRef.current.focus();
          searchInputRef.current.select();
        } else {
          pendingSearchFocusRef.current = true;
          setIsSidebarOpen(true);
        }
        return;
      }

      if (e.key === "Escape") {
        if (previewAttachment) {
          setPreviewAttachment(null);
        } else if (isPromptDrawerOpen) {
          setIsPromptDrawerOpen(false);
        } else if (isSidebarOpen && typeof window !== "undefined" && window.innerWidth < 768) {
          setIsSidebarOpen(false);
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [previewAttachment, isPromptDrawerOpen, isSidebarOpen]);

  const activePersona = session.personas.find((p) => p.id === session.selectedPersonaId);
  const conversationTitle = session.activeConversationTitle || "Nouvelle conversation";
  const hasExportableMessages = session.messages.some((m) => m.content.trim().length > 0);

  const handleExportMarkdown = () => {
    if (!hasExportableMessages) return;
    downloadConversationMarkdown({
      title: conversationTitle,
      personaName: activePersona?.name,
      modelId: session.selectedModelId,
      messages: session.messages,
    });
  };

  const handlePrint = () => {
    window.print();
  };

  return (
    <div className="flex h-full w-full overflow-hidden bg-[var(--mc-canvas)] text-[var(--mc-ink)]">
      {isSidebarOpen && (
        <div
          aria-hidden="true"
          onClick={() => setIsSidebarOpen(false)}
          className="mc-no-print fixed inset-0 z-20 bg-[var(--mc-scrim)] md:hidden"
        />
      )}

      <Sidebar
        isOpen={isSidebarOpen}
        conversations={session.conversations}
        activeConversationId={session.activeConversationId}
        searchQuery={session.searchQuery}
        searchInputRef={searchInputRef}
        onSearchChange={session.setSearchQuery}
        onNewChat={() => {
          setPreviewAttachment(null);
          session.startNewChat();
          if (window.innerWidth < 768) setIsSidebarOpen(false);
        }}
        onSelectConversation={(id) => {
          setPreviewAttachment(null);
          void session.selectConversation(id);
          if (window.innerWidth < 768) setIsSidebarOpen(false);
        }}
        onRenameConversation={(id, title) => {
          void session.renameConversation(id, title);
        }}
        onDeleteConversation={(id) => {
          void session.removeConversation(id);
        }}
        onClose={() => setIsSidebarOpen(false)}
      />

      <main className="flex min-w-0 flex-1 flex-col bg-[var(--mc-canvas)]">
        <TopBar
          isSidebarOpen={isSidebarOpen}
          onOpenSidebar={() => setIsSidebarOpen(true)}
          modelsCatalog={session.modelsCatalog}
          personas={session.personas}
          selectedModelId={session.selectedModelId}
          selectedPersonaId={session.selectedPersonaId}
          customSystemPrompt={session.customSystemPrompt}
          fallbackNotice={session.fallbackNotice}
          onSelectModel={(modelId) => {
            void session.changeModel(modelId);
          }}
          onSelectPersona={(personaId) => {
            void session.changePersona(personaId);
          }}
          onSaveSystemPrompt={(prompt) => {
            void session.saveCustomSystemPrompt(prompt);
          }}
          isPromptDrawerOpen={isPromptDrawerOpen}
          onPromptDrawerOpenChange={setIsPromptDrawerOpen}
          canExport={hasExportableMessages}
          onExportMarkdown={handleExportMarkdown}
          onPrint={handlePrint}
          theme={theme}
          onToggleTheme={toggleTheme}
        />

        {session.isWakingBackend && (
          <div className="mc-no-print mx-auto w-full max-w-[760px] px-4 sm:px-6 pb-2">
            <div
              role="status"
              aria-live="polite"
              className="mc-notice flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-xs"
            >
              <div className="flex items-center gap-2.5">
                <span className="mc-pulse-dot shrink-0" aria-hidden="true" />
                <span>
                  <strong className="font-bold text-[var(--mc-ink-strong)]">
                    Réveil du serveur…
                  </strong>{" "}
                  <span className="text-[var(--mc-ink-muted)]">
                    Démarrage de l&apos;instance backend, reconnexion automatique.
                  </span>
                </span>
              </div>
              {session.wakeAttempt > 0 && (
                <span className="font-mono text-[11px] text-[var(--mc-ink-muted)]">
                  tentative {session.wakeAttempt}/{session.wakeMaxAttempts}
                </span>
              )}
            </div>
          </div>
        )}

        {session.wakeFailed && !session.isWakingBackend && (
          <div className="mc-no-print mx-auto w-full max-w-[760px] px-4 sm:px-6 pb-2">
            <div
              role="alert"
              className="mc-notice flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 text-xs"
            >
              <span>
                Le serveur met plus de temps que prévu à démarrer. Relancez la connexion lorsque
                l&apos;instance est prête.
              </span>
              <button
                type="button"
                onClick={session.retryBackendBoot}
                className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--mc-action-bg)] px-2.5 py-1 text-xs font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] cursor-pointer"
              >
                <RotateCw className="h-3 w-3" />
                <span>Réessayer</span>
              </button>
            </div>
          </div>
        )}

        {session.errorMessage && (
          <div className="mc-no-print mx-auto w-full max-w-[760px] px-4 sm:px-6 pb-2">
            <div
              role="alert"
              className="mc-notice flex items-center justify-between gap-3 px-4 py-2.5 text-xs"
            >
              <span>{session.errorMessage}</span>
              <button
                type="button"
                onClick={session.dismissError}
                aria-label="Fermer l'alerte"
                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-[2px] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}

        <div className="mc-print-scroll flex flex-1 flex-col overflow-y-auto">
          {hasExportableMessages && (
            <div className="mc-print-header mx-auto w-full max-w-[760px] px-4 sm:px-6">
              <div className="text-[10px] font-bold uppercase tracking-widest text-[var(--mc-ink-muted)]">
                Marianne Chat · Transcription
              </div>
              <h1 className="mt-1 mb-1 text-xl font-bold text-[var(--mc-ink-strong)]">
                {conversationTitle}
              </h1>
              <div className="font-mono text-[11px] text-[var(--mc-ink-muted)]">
                {activePersona ? `Persona : ${activePersona.name} · ` : ""}
                Imprimé le {new Date().toLocaleDateString("fr-FR")}
              </div>
            </div>
          )}

          {session.isLoadingConversation ? (
            <div className="mx-auto flex w-full max-w-[760px] flex-1 items-center justify-center px-6 text-xs text-[var(--mc-ink-muted)]">
              Chargement de la conversation…
            </div>
          ) : session.messages.length === 0 ? (
            <WelcomeScreen
              disabled={session.isWakingBackend}
              onSelectPrompt={(prompt) => {
                void session.sendMessage(prompt);
              }}
            />
          ) : (
            <MessageList
              messages={session.messages}
              isStreaming={session.isStreaming}
              onEditUserMessage={(messageId, newContent, attachments) => {
                void session.sendMessage(newContent, {
                  replaceMessageId: messageId,
                  attachmentsOverride: attachments,
                });
              }}
              onRegenerateAssistant={(messageId) => {
                void session.regenerateReply(messageId);
              }}
              onPreviewAttachment={setPreviewAttachment}
            />
          )}
        </div>

        <Composer
          attachments={session.pendingAttachments}
          isUploading={session.isUploading}
          isStreaming={session.isStreaming}
          isBackendWaking={session.isWakingBackend}
          onSend={(content) => {
            void session.sendMessage(content);
          }}
          onStop={session.stopStreaming}
          onUploadFiles={(files) => {
            void session.uploadFiles(files);
          }}
          onRemoveAttachment={session.removePendingAttachment}
          onPreviewAttachment={setPreviewAttachment}
        />
      </main>

      <AttachmentPreviewModal
        attachment={previewAttachment}
        onClose={() => setPreviewAttachment(null)}
      />
    </div>
  );
}

export default App;
