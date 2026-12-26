import { Check, PanelLeftClose, Pencil, Plus, Search, Trash2, X } from "lucide-react";
import { type CSSProperties, type RefObject, useState } from "react";
import {
  SIDEBAR_MAX_WIDTH,
  SIDEBAR_MIN_WIDTH,
  type SidebarResizeState,
} from "../hooks/useSidebarWidth";
import { groupConversationsByDate } from "../lib/dates";
import type { ConversationSummary } from "../types/chat";
import { KnowledgeBasePanel, type KnowledgeBasePanelProps } from "./KnowledgeBasePanel";

interface SidebarProps {
  isOpen: boolean;
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  searchQuery: string;
  searchInputRef?: RefObject<HTMLInputElement | null>;
  onSearchChange: (q: string) => void;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  onRenameConversation: (id: string, title: string) => void;
  onDeleteConversation: (id: string) => void;
  onClose: () => void;
  knowledgeBase?: KnowledgeBasePanelProps;
  resize?: SidebarResizeState;
}

export function Sidebar({
  isOpen,
  conversations,
  activeConversationId,
  searchQuery,
  searchInputRef,
  onSearchChange,
  onNewChat,
  onSelectConversation,
  onRenameConversation,
  onDeleteConversation,
  onClose,
  knowledgeBase,
  resize,
}: SidebarProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");

  if (!isOpen) return null;

  const groups = groupConversationsByDate(conversations);

  const commitRename = (id: string) => {
    const trimmed = editTitle.trim();
    setEditingId(null);
    if (trimmed) {
      onRenameConversation(id, trimmed);
    }
  };

  const desktopStyle = resize
    ? ({ "--mc-sidebar-width": `${resize.width}px` } as CSSProperties)
    : undefined;

  return (
    <aside
      aria-label="Historique des conversations"
      style={desktopStyle}
      className="mc-no-print mc-sidebar-resizable fixed inset-y-0 left-0 z-30 flex w-72 shrink-0 flex-col bg-[var(--mc-surface)] md:relative md:z-auto"
    >
      <div className="flex items-center justify-between px-4 pt-4 pb-3">
        <div className="flex items-center gap-2.5">
          <span className="inline-block h-4 w-1 bg-[var(--mc-ink-strong)]" aria-hidden="true" />
          <span className="text-sm font-bold tracking-tight text-[var(--mc-ink-strong)]">
            Marianne Chat
          </span>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Replier la barre latérale"
          className="inline-flex h-8 w-8 items-center justify-center rounded-[2px] text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)] transition-colors cursor-pointer"
        >
          <PanelLeftClose className="h-4 w-4" />
        </button>
      </div>

      <div className="px-4 pb-3 space-y-2.5">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center justify-center gap-2 rounded-[2px] bg-[var(--mc-action-bg)] px-3.5 py-2.5 text-sm font-medium text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)] transition-colors cursor-pointer"
        >
          <Plus className="h-4 w-4" />
          <span>Nouvelle conversation</span>
        </button>

        <div className="relative flex items-center rounded-[2px] bg-[var(--mc-canvas)]">
          <Search
            className="pointer-events-none ml-3 h-3.5 w-3.5 shrink-0 text-[var(--mc-ink-muted)]"
            aria-hidden="true"
          />
          <input
            ref={searchInputRef}
            type="search"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Rechercher…"
            aria-label="Rechercher dans les conversations"
            className="w-full bg-transparent px-2.5 py-2 text-xs text-[var(--mc-ink)] placeholder:text-[var(--mc-ink-subtle)] border-0 focus:outline-none"
          />
          {searchQuery ? (
            <button
              type="button"
              onClick={() => onSearchChange("")}
              aria-label="Effacer la recherche"
              className="mr-1.5 inline-flex h-6 w-6 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] hover:text-[var(--mc-ink-strong)] cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          ) : (
            <kbd
              aria-hidden="true"
              className="mr-2 hidden sm:inline-block shrink-0 rounded-[2px] bg-[var(--mc-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--mc-ink-muted)]"
            >
              Ctrl K
            </kbd>
          )}
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto px-3 pb-4 space-y-5">
        {groups.length === 0 ? (
          <p className="px-2 py-6 text-xs text-[var(--mc-ink-subtle)]">
            {searchQuery ? "Aucune conversation trouvée." : "Aucune conversation pour le moment."}
          </p>
        ) : (
          groups.map((group) => (
            <div key={group.label}>
              <h2 className="mb-1.5 px-2 text-[11px] font-bold uppercase tracking-wider text-[var(--mc-ink-muted)]">
                {group.label}
              </h2>
              <ul className="space-y-0.5 list-none m-0 p-0">
                {group.items.map((conv) => {
                  const isActive = conv.id === activeConversationId;
                  const isEditing = editingId === conv.id;

                  if (isEditing) {
                    return (
                      <li
                        key={conv.id}
                        className="flex items-center gap-1 rounded-[2px] bg-[var(--mc-canvas)] px-2 py-1.5"
                      >
                        <input
                          type="text"
                          value={editTitle}
                          onChange={(e) => setEditTitle(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") commitRename(conv.id);
                            if (e.key === "Escape") {
                              e.stopPropagation();
                              setEditingId(null);
                            }
                          }}
                          autoFocus
                          aria-label="Nouveau titre de la conversation"
                          className="min-w-0 flex-1 bg-transparent text-xs text-[var(--mc-ink)] border-0 focus:outline-none"
                        />
                        <button
                          type="button"
                          onClick={() => commitRename(conv.id)}
                          aria-label="Valider le titre"
                          className="inline-flex h-6 w-6 items-center justify-center rounded-[2px] bg-[var(--mc-action-bg)] text-[var(--mc-action-ink)] cursor-pointer"
                        >
                          <Check className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingId(null)}
                          aria-label="Annuler le renommage"
                          className="inline-flex h-6 w-6 items-center justify-center rounded-[2px] text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-strong)] cursor-pointer"
                        >
                          <X className="h-3 w-3" />
                        </button>
                      </li>
                    );
                  }

                  return (
                    <li
                      key={conv.id}
                      className={`group flex items-center rounded-[2px] transition-colors ${
                        isActive
                          ? "bg-[var(--mc-action-bg)] text-[var(--mc-action-ink)]"
                          : "text-[var(--mc-ink)] hover:bg-[var(--mc-surface-strong)]"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => onSelectConversation(conv.id)}
                        className="min-w-0 flex-1 truncate px-2.5 py-2 text-left text-xs font-medium cursor-pointer"
                        title={conv.title}
                      >
                        {conv.title}
                      </button>
                      <div
                        className={`flex shrink-0 items-center pr-1 transition-opacity ${
                          isActive
                            ? "opacity-100"
                            : "opacity-0 group-hover:opacity-100 group-focus-within:opacity-100"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => {
                            setEditingId(conv.id);
                            setEditTitle(conv.title);
                          }}
                          aria-label={`Renommer ${conv.title}`}
                          className={`inline-flex h-6 w-6 items-center justify-center rounded-[2px] cursor-pointer ${
                            isActive
                              ? "text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)]"
                              : "text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-active)] hover:text-[var(--mc-ink-strong)]"
                          }`}
                        >
                          <Pencil className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          onClick={() => onDeleteConversation(conv.id)}
                          aria-label={`Supprimer ${conv.title}`}
                          className={`inline-flex h-6 w-6 items-center justify-center rounded-[2px] cursor-pointer ${
                            isActive
                              ? "text-[var(--mc-action-ink)] hover:bg-[var(--mc-action-hover)]"
                              : "text-[var(--mc-ink-muted)] hover:bg-[var(--mc-surface-active)] hover:text-[var(--mc-ink-strong)]"
                          }`}
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))
        )}
      </nav>

      {knowledgeBase && <KnowledgeBasePanel {...knowledgeBase} />}

      {resize && (
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Redimensionner la barre latérale"
          aria-valuemin={SIDEBAR_MIN_WIDTH}
          aria-valuemax={SIDEBAR_MAX_WIDTH}
          aria-valuenow={resize.width}
          tabIndex={0}
          title="Glisser pour redimensionner · Double-clic pour réinitialiser"
          onPointerDown={resize.startResize}
          onDoubleClick={resize.resetWidth}
          onKeyDown={resize.handleResizeKeyDown}
          className="group absolute inset-y-0 right-0 z-10 hidden w-2 translate-x-1/2 cursor-col-resize select-none md:flex md:items-center md:justify-center focus:outline-none"
        >
          <span
            aria-hidden="true"
            className={`h-full w-[2px] transition-colors ${
              resize.isResizing
                ? "bg-[var(--mc-ink-strong)]"
                : "bg-transparent group-hover:bg-[var(--mc-ink-muted)] group-focus-visible:bg-[var(--mc-ink-strong)]"
            }`}
          />
        </div>
      )}
    </aside>
  );
}
