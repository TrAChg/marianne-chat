import { X } from "lucide-react";
import { useState } from "react";
import { Composer } from "./components/Composer";
import { MessageList } from "./components/MessageList";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { WelcomeScreen } from "./components/WelcomeScreen";
import { useChatSession } from "./hooks/useChatSession";

export function App() {
  const [isSidebarOpen, setIsSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 768 : true
  );

  const session = useChatSession();

  return (
    <div className="flex h-full w-full overflow-hidden bg-[#FFFFFF] text-[#161616]">
      {isSidebarOpen && (
        <div
          aria-hidden="true"
          onClick={() => setIsSidebarOpen(false)}
          className="fixed inset-0 z-20 bg-[#000000]/20 md:hidden"
        />
      )}

      <Sidebar
        isOpen={isSidebarOpen}
        conversations={session.conversations}
        activeConversationId={session.activeConversationId}
        searchQuery={session.searchQuery}
        onSearchChange={session.setSearchQuery}
        onNewChat={() => {
          session.startNewChat();
          if (window.innerWidth < 768) setIsSidebarOpen(false);
        }}
        onSelectConversation={(id) => {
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

      <main className="flex min-w-0 flex-1 flex-col bg-[#FFFFFF]">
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
        />

        {session.errorMessage && (
          <div className="mx-auto w-full max-w-[760px] px-4 sm:px-6 pb-2">
            <div
              role="alert"
              className="mc-notice flex items-center justify-between gap-3 px-4 py-2.5 text-xs"
            >
              <span>{session.errorMessage}</span>
              <button
                type="button"
                onClick={session.dismissError}
                aria-label="Fermer l'alerte"
                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-[2px] text-[#161616] hover:bg-[#EEEEEE] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}

        <div className="flex flex-1 flex-col overflow-y-auto">
          {session.isLoadingConversation ? (
            <div className="mx-auto flex w-full max-w-[760px] flex-1 items-center justify-center px-6 text-xs text-[#555555]">
              Chargement de la conversation…
            </div>
          ) : session.messages.length === 0 ? (
            <WelcomeScreen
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
            />
          )}
        </div>

        <Composer
          attachments={session.pendingAttachments}
          isUploading={session.isUploading}
          isStreaming={session.isStreaming}
          onSend={(content) => {
            void session.sendMessage(content);
          }}
          onStop={session.stopStreaming}
          onUploadFiles={(files) => {
            void session.uploadFiles(files);
          }}
          onRemoveAttachment={session.removePendingAttachment}
        />
      </main>
    </div>
  );
}

export default App;
