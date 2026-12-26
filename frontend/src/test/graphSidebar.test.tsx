import { act, fireEvent, render, renderHook, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GraphVisualization } from "../components/GraphVisualization";
import { KnowledgeBasePanel } from "../components/KnowledgeBasePanel";
import { Sidebar } from "../components/Sidebar";
import { useKnowledgeBase } from "../hooks/useKnowledgeBase";
import {
  SIDEBAR_DEFAULT_WIDTH,
  SIDEBAR_MAX_WIDTH,
  SIDEBAR_MIN_WIDTH,
  SIDEBAR_WIDTH_STORAGE_KEY,
  useSidebarWidth,
} from "../hooks/useSidebarWidth";
import { formatEmbeddingStatus } from "../lib/knowledge";
import type { GraphPathItem, KnowledgeDocument } from "../types/chat";

const SAMPLE_GRAPH_PATHS: GraphPathItem[] = [
  {
    source_entity: "SQLite FTS5",
    relation: "uses",
    target_entity: "Reciprocal Rank Fusion",
    hop: 1,
    weight: 2.5,
    attachment_id: "doc-1",
    filename: "Architecture_RAG.pdf",
    evidence_chunk_id: "chunk-1",
    evidence_page: 4,
    evidence_excerpt: "SQLite FTS5 est combiné via Reciprocal Rank Fusion avec les vecteurs denses.",
  },
  {
    source_entity: "Reciprocal Rank Fusion",
    relation: "depends_on",
    target_entity: "BM25",
    hop: 2,
    weight: 1.5,
    attachment_id: "doc-1",
    filename: "Architecture_RAG.pdf",
    evidence_chunk_id: "chunk-2",
    evidence_page: 7,
    evidence_excerpt: "Le score RRF dépend du classement lexical BM25 et de la similarité cosinus.",
  },
];

function ResizableSidebarHarness() {
  const resize = useSidebarWidth();
  return (
    <Sidebar
      isOpen
      conversations={[]}
      activeConversationId={null}
      searchQuery=""
      onSearchChange={vi.fn()}
      onNewChat={vi.fn()}
      onSelectConversation={vi.fn()}
      onRenameConversation={vi.fn()}
      onDeleteConversation={vi.fn()}
      onClose={vi.fn()}
      resize={resize}
    />
  );
}

describe("GraphVisualization", () => {
  it("renders SVG vertices and edges, inspects edge/node excerpts, zooms, and toggles Graphe/Liste", async () => {
    const user = userEvent.setup();
    render(<GraphVisualization graphPaths={SAMPLE_GRAPH_PATHS} />);

    expect(screen.getByText("3 nœuds · 2 liens")).toBeInTheDocument();
    const svg = screen.getByRole("img", { name: /Graphe de connaissances : 3 nœuds et 2 liens/i });
    expect(svg).toBeInTheDocument();
    expect(screen.getByText("SQLite FTS5")).toBeInTheDocument();
    expect(screen.getByText("Reciprocal Rank Fusion")).toBeInTheDocument();
    expect(screen.getByText("BM25")).toBeInTheDocument();
    expect(screen.getByText("utilise")).toBeInTheDocument();
    expect(screen.getByText("dépend de")).toBeInTheDocument();

    const firstEdge = screen.getByRole("button", {
      name: /Lien SQLite FTS5 utilise Reciprocal Rank Fusion/i,
    });
    await user.click(firstEdge);
    expect(firstEdge).toHaveAttribute("aria-pressed", "true");
    expect(
      screen.getByText(/SQLite FTS5 est combiné via Reciprocal Rank Fusion avec les vecteurs denses/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/p\. 4/i)).toBeInTheDocument();

    const hubNode = screen.getByRole("button", { name: "Nœud Reciprocal Rank Fusion" });
    await user.click(hubNode);
    expect(screen.getByRole("region", { name: "Détail du nœud Reciprocal Rank Fusion" })).toBeInTheDocument();
    expect(screen.getByText("2 relations")).toBeInTheDocument();

    const initialViewBox = svg.getAttribute("viewBox");
    await user.click(screen.getByRole("button", { name: "Zoom avant" }));
    expect(screen.getByRole("button", { name: "Réinitialiser le zoom" })).toHaveTextContent("115%");
    expect(svg.getAttribute("viewBox")).not.toBe(initialViewBox);

    await user.click(screen.getByRole("button", { name: "Réinitialiser le zoom" }));
    expect(screen.getByRole("button", { name: "Réinitialiser le zoom" })).toHaveTextContent("100%");
    expect(svg.getAttribute("viewBox")).toBe(initialViewBox);

    await user.click(screen.getByRole("button", { name: "Liste" }));
    expect(screen.queryByRole("img", { name: /Graphe de connaissances/i })).not.toBeInTheDocument();
    expect(
      screen.getByText(/Le score RRF dépend du classement lexical BM25 et de la similarité cosinus/i)
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Graphe" }));
    expect(screen.getByRole("img", { name: /Graphe de connaissances/i })).toBeInTheDocument();
  });
});

describe("Resizable desktop Sidebar", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("supports keyboard resizing, clamping to [220, 480], double-click reset, pointer drag, and localStorage persistence", async () => {
    const user = userEvent.setup();
    render(<ResizableSidebarHarness />);

    const separator = screen.getByRole("separator", { name: "Redimensionner la barre latérale" });
    expect(separator).toHaveAttribute("aria-orientation", "vertical");
    expect(separator).toHaveAttribute("aria-valuemin", String(SIDEBAR_MIN_WIDTH));
    expect(separator).toHaveAttribute("aria-valuemax", String(SIDEBAR_MAX_WIDTH));
    expect(separator).toHaveAttribute("aria-valuenow", String(SIDEBAR_DEFAULT_WIDTH));

    separator.focus();
    await user.keyboard("{ArrowRight}");
    expect(separator).toHaveAttribute("aria-valuenow", "304");
    expect(window.localStorage.getItem(SIDEBAR_WIDTH_STORAGE_KEY)).toBe("304");

    await user.keyboard("{ArrowLeft}");
    expect(separator).toHaveAttribute("aria-valuenow", "288");

    await user.keyboard("{Home}");
    expect(separator).toHaveAttribute("aria-valuenow", String(SIDEBAR_MIN_WIDTH));
    await user.keyboard("{ArrowLeft}");
    expect(separator).toHaveAttribute("aria-valuenow", String(SIDEBAR_MIN_WIDTH));

    await user.keyboard("{End}");
    expect(separator).toHaveAttribute("aria-valuenow", String(SIDEBAR_MAX_WIDTH));
    await user.keyboard("{ArrowRight}");
    expect(separator).toHaveAttribute("aria-valuenow", String(SIDEBAR_MAX_WIDTH));

    fireEvent.doubleClick(separator);
    expect(separator).toHaveAttribute("aria-valuenow", String(SIDEBAR_DEFAULT_WIDTH));
    expect(window.localStorage.getItem(SIDEBAR_WIDTH_STORAGE_KEY)).toBe(String(SIDEBAR_DEFAULT_WIDTH));

    fireEvent(
      separator,
      new MouseEvent("pointerdown", { bubbles: true, button: 0, clientX: 288 })
    );
    fireEvent(window, new MouseEvent("pointermove", { clientX: 358 }));
    fireEvent(window, new MouseEvent("pointerup"));
    expect(separator).toHaveAttribute("aria-valuenow", "358");
    expect(window.localStorage.getItem(SIDEBAR_WIDTH_STORAGE_KEY)).toBe("358");
  });

  it("hydrates and clamps persisted sidebar width from localStorage", () => {
    window.localStorage.setItem(SIDEBAR_WIDTH_STORAGE_KEY, "999");
    render(<ResizableSidebarHarness />);

    const separator = screen.getByRole("separator", { name: "Redimensionner la barre latérale" });
    expect(separator).toHaveAttribute("aria-valuenow", String(SIDEBAR_MAX_WIDTH));
  });
});

describe("Background indexing embedding status", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("renders Indexation… badge with tooltip while keeping document clickable", async () => {
    const user = userEvent.setup();
    const onPreview = vi.fn();
    const indexingDoc: KnowledgeDocument = {
      id: "kb-idx-1",
      filename: "Rapport_Annuel_2026.pdf",
      mime_type: "application/pdf",
      size_bytes: 51200,
      chunk_count: 14,
      embedding_status: "indexing",
      created_at: "2026-06-15T12:00:00.000Z",
    };

    expect(formatEmbeddingStatus("indexing")).toBe("Indexation…");

    render(
      <KnowledgeBasePanel
        documents={[indexingDoc]}
        isLoading={false}
        isUploading={false}
        isLoadingDemo={false}
        error={null}
        onUploadDocument={vi.fn()}
        onLoadDemoDocument={vi.fn()}
        onRemoveDocument={vi.fn()}
        onPreviewDocument={onPreview}
        onDismissError={vi.fn()}
      />
    );

    const badge = screen.getByText("Indexation…");
    expect(badge).toBeInTheDocument();
    expect(badge.closest("[title]")?.getAttribute("title")).toMatch(/BM25.*GraphRAG/i);

    await user.click(screen.getByText("Rapport_Annuel_2026.pdf"));
    expect(onPreview).toHaveBeenCalledTimes(1);
  });

  it("polls lightly while any document is indexing and stops once indexed", async () => {
    vi.useFakeTimers();
    const indexingDoc: KnowledgeDocument = {
      id: "kb-poll-1",
      filename: "Decret_Numerique.pdf",
      mime_type: "application/pdf",
      size_bytes: 8400,
      chunk_count: 6,
      embedding_status: "indexing",
      created_at: "2026-06-15T12:00:00.000Z",
    };
    const indexedDoc: KnowledgeDocument = {
      ...indexingDoc,
      embedding_status: "indexed",
    };

    let fetchCount = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => {
      fetchCount += 1;
      const payload = fetchCount >= 2 ? [indexedDoc] : [indexingDoc];
      return new Response(JSON.stringify(payload), { status: 200 });
    });

    const { result, unmount } = renderHook(() =>
      useKnowledgeBase({ isBackendReady: true, isWakingBackend: false })
    );

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchCount).toBe(1);
    expect(result.current.documents[0]?.embedding_status).toBe("indexing");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
    });
    expect(fetchCount).toBe(2);
    expect(result.current.documents[0]?.embedding_status).toBe("indexed");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(12000);
    });
    expect(fetchCount).toBe(2);
    unmount();
  });
});
