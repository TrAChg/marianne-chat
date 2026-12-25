import { RotateCw, X } from "lucide-react";
import { useEffect, useRef, useState, type MutableRefObject } from "react";
import { AttachmentPreviewModal } from "./components/AttachmentPreviewModal";
import { Composer } from "./components/Composer";
import type { KnowledgeBasePanelProps } from "./components/KnowledgeBasePanel";
import { MessageList } from "./components/MessageList";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { WelcomeScreen } from "./components/WelcomeScreen";
import { useChatSession } from "./hooks/useChatSession";
import { useKnowledgeBase } from "./hooks/useKnowledgeBase";
import { useTheme } from "./hooks/useTheme";
import { downloadConversationMarkdown } from "./lib/exportConversation";
import { knowledgeDocumentToAttachment, sourceToAttachment } from "./lib/knowledge";
import type { AttachmentItem, RetrievedSource } from "./types/chat";

const DEMO_RAG_PROMPT =
  "Résume le moteur RAG hybride et la chaîne de secours multi-modèles de Marianne Chat en citant tes sources.";

interface KeyboardShortcutOptions {
  isSidebarOpen: boolean;
  isPromptDrawerOpen: boolean;
  previewAttachment: AttachmentItem | null;
  searchInputRef: MutableRefObject<HTMLInputElement | null>;
  setIsSidebarOpen: (open: boolean) => void;
  setIsPromptDrawerOpen: (open: boolean) => void;
  setPreviewAttachment: (att: AttachmentItem | null) => void;
}

function useAppKeyboardShortcuts({
  isSidebarOpen,
  isPromptDrawerOpen,
  previewAttachment,
  searchInputRef,
  setIsSidebarOpen,
  setIsPromptDrawerOpen,
  setPreviewAttachment,
}: KeyboardShortcutOptions) {
  const pendingSearchFocusRef = useRef(false);

  useEffect(() => {
    if (isSidebarOpen && pendingSearchFocusRef.current) {
      pendingSearchFocusRef.current = false;
      searchInputRef.current?.focus();
      searchInputRef.current?.select();
    }
  }, [isSidebarOpen, searchInputRef]);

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
  }, [
    previewAttachment,
    isPromptDrawerOpen,
    isSidebarOpen,
    searchInputRef,
    setIsSidebarOpen,
    setIsPromptDrawerOpen,
    setPreviewAttachment,
  ]);
}

interface StatusBannersProps {
  isWakingBackend: boolean;
  wakeAttempt: number;
  wakeMaxAttempts: number;
  wakeFailed: boolean;
  errorMessage: string | null;
  onRetryBoot: () => void;
  onDismissError: () => void;
}

function StatusBanners({
  isWakingBackend,
  wakeAttempt,
  wakeMaxAttempts,
  wakeFailed,
  errorMessage,
  onRetryBoot,
  onDismissError,
}: StatusBannersProps) {
  return (
    <>
      {isWakingBackend && (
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
            {wakeAttempt > 0 && (
              <span className="font-mono text-[11px] text-[var(--mc-ink-muted)]">
                tentative {wakeAttempt}/{wakeMaxAttempts}
              </span>
            )}
          </div>
        </div>
      )}

      {wakeFailed && !isWakingBackend && (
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
              onClick={onRetryBoot}
              className="inline-flex items-center gap-1.5 rounded-[2px] bg-[var(--mc-action-bg)] px-2.5 py-1 text-xs font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] cursor-pointer"
            >
              <RotateCw className="h-3 w-3" />
              <span>Réessayer</span>
            </button>
          </div>
        </div>
      )}

      {errorMessage && (
        <div className="mc-no-print mx-auto w-full max-w-[760px] px-4 sm:px-6 pb-2">
          <div
            role="alert"
            className="mc-notice flex items-center justify-between gap-3 px-4 py-2.5 text-xs"
          >
            <span>{errorMessage}</span>
            <button
              type="button"
              onClick={onDismissError}
              aria-label="Fermer l'alerte"
              className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-[2px] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}
    </>
  );
}

interface PrintTranscriptHeaderProps {
  title: string;
  personaName?: string;
}

function PrintTranscriptHeader({ title, personaName }: PrintTranscriptHeaderProps) {
  return (
    <div className="mc-print-header mx-auto w-full max-w-[760px] px-4 sm:px-6">
      <div className="text-[10px] font-bold uppercase tracking-widest text-[var(--mc-ink-muted)]">
        Marianne Chat · Transcription
      </div>
      <h1 className="mt-1 mb-1 text-xl font-bold text-[var(--mc-ink-strong)]">{title}</h1>
      <div className="font-mono text-[11px] text-[var(--mc-ink-muted)]">
        {personaName ? `Persona : ${personaName} · ` : ""}
        Imprimé le {new Date().toLocaleDateString("fr-FR")}
      </div>
    </div>
  );
}

function buildKnowledgeBaseProps(
  knowledge: ReturnType<typeof useKnowledgeBase>,
  isWakingBackend: boolean,
  onPreviewDocument: (attachment: AttachmentItem) => void
): KnowledgeBasePanelProps {
  return {
    documents: knowledge.documents,
    isLoading: knowledge.isLoading,
    isUploading: knowledge.isUploading,
    isLoadingDemo: knowledge.isLoadingDemo,
    error: knowledge.error,
    disabled: isWakingBackend,
    onUploadDocument: (file) => {
      void knowledge.uploadDocument(file);
    },
    onLoadDemoDocument: () => {
      void knowledge.loadDemoDocument();
    },
    onRemoveDocument: (id) => {
      void knowledge.removeDocument(id);
    },
    onPreviewDocument,
    onDismissError: knowledge.dismissError,
  };
}

interface ChatCanvasProps {
  session: ReturnType<typeof useChatSession>;
  knowledge: ReturnType<typeof useKnowledgeBase>;
  conversationTitle: string;
  activePersonaName?: string;
  hasExportableMessages: boolean;
  onTryDemoRag: () => void;
  onPreviewAttachment: (attachment: AttachmentItem) => void;
  onOpenSource: (source: RetrievedSource) => void;
}

function ChatCanvas({
  session,
  knowledge,
  conversationTitle,
  activePersonaName,
  hasExportableMessages,
  onTryDemoRag,
  onPreviewAttachment,
  onOpenSource,
}: ChatCanvasProps) {
  return (
    <div className="mc-print-scroll flex flex-1 flex-col overflow-y-auto">
      {hasExportableMessages && (
        <PrintTranscriptHeader title={conversationTitle} personaName={activePersonaName} />
      )}

      {session.isLoadingConversation ? (
        <div className="mx-auto flex w-full max-w-[760px] flex-1 items-center justify-center px-6 text-xs text-[var(--mc-ink-muted)]">
          Chargement de la conversation…
        </div>
      ) : session.messages.length === 0 ? (
        <WelcomeScreen
          disabled={session.isWakingBackend}
          onSelectPrompt={(prompt) => {
            void session.sendMessage(prompt, { useRag: knowledge.useRag });
          }}
          showDemoRagAction={knowledge.documents.length === 0}
          isLoadingDemoRag={knowledge.isLoadingDemo}
          onTryDemoRag={onTryDemoRag}
        />
      ) : (
        <MessageList
          messages={session.messages}
          isStreaming={session.isStreaming}
          onEditUserMessage={(messageId, newContent, attachments) => {
            void session.sendMessage(newContent, {
              replaceMessageId: messageId,
              attachmentsOverride: attachments,
              useRag: knowledge.useRag,
            });
          }}
          onRegenerateAssistant={(messageId) => {
            void session.regenerateReply(messageId, { useRag: knowledge.useRag });
          }}
          onPreviewAttachment={onPreviewAttachment}
          onOpenSource={onOpenSource}
        />
      )}
    </div>
  );
}

export function App() {
  const [isSidebarOpen, setIsSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 768 : true
  );
  const [isPromptDrawerOpen, setIsPromptDrawerOpen] = useState(false);
  const [previewAttachment, setPreviewAttachment] = useState<AttachmentItem | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  const { theme, toggleTheme } = useTheme();
  const session = useChatSession();
  const knowledge = useKnowledgeBase({
    isWakingBackend: session.isWakingBackend,
    isBackendReady: Boolean(session.modelsCatalog),
  });

  useAppKeyboardShortcuts({
    isSidebarOpen,
    isPromptDrawerOpen,
    previewAttachment,
    searchInputRef,
    setIsSidebarOpen,
    setIsPromptDrawerOpen,
    setPreviewAttachment,
  });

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

  const handleOpenSource = (source: RetrievedSource) => {
    const knownAttachments = [
      ...knowledge.documents.map(knowledgeDocumentToAttachment),
      ...session.messages.flatMap((m) => m.attachments),
    ];
    setPreviewAttachment(sourceToAttachment(source, knownAttachments));
  };

  const handleTryDemoRag = async () => {
    const doc = await knowledge.loadDemoDocument();
    if (!doc) return;
    if (!knowledge.useRag) {
      knowledge.setUseRag(true);
    }
    void session.sendMessage(DEMO_RAG_PROMPT, { useRag: true });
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
        knowledgeBase={buildKnowledgeBaseProps(
          knowledge,
          session.isWakingBackend,
          setPreviewAttachment
        )}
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
          onPrint={() => window.print()}
          theme={theme}
          onToggleTheme={toggleTheme}
          useRag={knowledge.useRag}
          knowledgeDocCount={knowledge.documents.length}
          onToggleRag={() => knowledge.setUseRag(!knowledge.useRag)}
        />

        <StatusBanners
          isWakingBackend={session.isWakingBackend}
          wakeAttempt={session.wakeAttempt}
          wakeMaxAttempts={session.wakeMaxAttempts}
          wakeFailed={session.wakeFailed}
          errorMessage={session.errorMessage}
          onRetryBoot={session.retryBackendBoot}
          onDismissError={session.dismissError}
        />

        <ChatCanvas
          session={session}
          knowledge={knowledge}
          conversationTitle={conversationTitle}
          activePersonaName={activePersona?.name}
          hasExportableMessages={hasExportableMessages}
          onTryDemoRag={() => {
            void handleTryDemoRag();
          }}
          onPreviewAttachment={setPreviewAttachment}
          onOpenSource={handleOpenSource}
        />

        <Composer
          attachments={session.pendingAttachments}
          isUploading={session.isUploading}
          isStreaming={session.isStreaming}
          isBackendWaking={session.isWakingBackend}
          onSend={(content) => {
            void session.sendMessage(content, { useRag: knowledge.useRag });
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
