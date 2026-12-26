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
import { buildGraphLayout, computeEdgeGeometry, humanizeRelation } from "../lib/graphLayout";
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
    const svg = screen.getByRole("group", { name: /Graphe de connaissances : 3 nœuds et 2 liens/i });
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
    expect(initialViewBox).toBe("0 0 680 340");
    expect(svg.style.width).toBe("100%");

    await user.click(screen.getByRole("button", { name: "Zoom avant" }));
    expect(screen.getByRole("button", { name: "Réinitialiser le zoom" })).toHaveTextContent("115%");
    expect(svg.getAttribute("viewBox")).toBe(initialViewBox);
    expect(svg.style.width).toBe("115%");

    await user.click(screen.getByRole("button", { name: "Réinitialiser le zoom" }));
    expect(screen.getByRole("button", { name: "Réinitialiser le zoom" })).toHaveTextContent("100%");
    expect(svg.getAttribute("viewBox")).toBe(initialViewBox);
    expect(svg.style.width).toBe("100%");

    await user.click(screen.getByRole("button", { name: "Zoom arrière" }));
    expect(screen.getByRole("button", { name: "Réinitialiser le zoom" })).toHaveTextContent("85%");
    expect(svg.getAttribute("viewBox")).toBe(initialViewBox);
    expect(svg.style.width).toBe("85%");

    await user.click(screen.getByRole("button", { name: "Liste" }));
    expect(screen.queryByRole("group", { name: /Graphe de connaissances/i })).not.toBeInTheDocument();
    expect(
      screen.getByText(/Le score RRF dépend du classement lexical BM25 et de la similarité cosinus/i)
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Graphe" }));
    expect(screen.getByRole("group", { name: /Graphe de connaissances/i })).toBeInTheDocument();
  });

  it("handles empty graph paths without crashing and trims edge endpoints outside node pills", () => {
    const emptyLayout = buildGraphLayout([]);
    expect(emptyLayout.nodes).toEqual([]);
    expect(emptyLayout.edges).toEqual([]);

    render(<GraphVisualization graphPaths={[]} />);
    expect(screen.getByText("0 nœuds · 0 liens")).toBeInTheDocument();

    const twoNodeLayout = buildGraphLayout([SAMPLE_GRAPH_PATHS[0]]);
    const nodeById = new Map(twoNodeLayout.nodes.map((node) => [node.id, node]));
    const edge = twoNodeLayout.edges[0];
    const source = nodeById.get(edge.sourceId);
    const target = nodeById.get(edge.targetId);
    const geometry = computeEdgeGeometry(edge, nodeById);
    expect(source).toBeDefined();
    expect(target).toBeDefined();
    expect(geometry).not.toBeNull();
    if (!source || !target || !geometry) return;
    const match = geometry.pathD.match(/^M ([\d.-]+) ([\d.-]+) L ([\d.-]+) ([\d.-]+)$/);
    expect(match).not.toBeNull();
    if (!match) return;
    const startX = Number(match[1]);
    const endX = Number(match[3]);
    const dir = Math.sign(target.x - source.x);
    expect(dir).not.toBe(0);
    expect((startX - source.x) * dir).toBeGreaterThan(source.rx);
    expect((target.x - endX) * dir).toBeGreaterThan(target.rx);
    expect((endX - startX) * dir).toBeGreaterThan(0);
  });

  it("previews focused edges and nodes in GraphInspector on keyboard focus and clears on blur", () => {
    render(<GraphVisualization graphPaths={SAMPLE_GRAPH_PATHS} />);

    const firstEdge = screen.getByRole("button", {
      name: /Lien SQLite FTS5 utilise Reciprocal Rank Fusion/i,
    });
    fireEvent.focus(firstEdge);
    expect(
      screen.getByText(/SQLite FTS5 est combiné via Reciprocal Rank Fusion avec les vecteurs denses/i)
    ).toBeInTheDocument();

    fireEvent.blur(firstEdge);
    expect(
      screen.queryByText(/SQLite FTS5 est combiné via Reciprocal Rank Fusion avec les vecteurs denses/i)
    ).not.toBeInTheDocument();

    const hubNode = screen.getByRole("button", { name: "Nœud Reciprocal Rank Fusion" });
    fireEvent.focus(hubNode);
    expect(screen.getByRole("region", { name: "Détail du nœud Reciprocal Rank Fusion" })).toBeInTheDocument();

    fireEvent.blur(hubNode);
    expect(
      screen.queryByRole("region", { name: "Détail du nœud Reciprocal Rank Fusion" })
    ).not.toBeInTheDocument();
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

  it("finishes resize and restores body styles when window blurs mid-drag", () => {
    render(<ResizableSidebarHarness />);
    const separator = screen.getByRole("separator", { name: "Redimensionner la barre latérale" });

    fireEvent(separator, new MouseEvent("pointerdown", { bubbles: true, button: 0, clientX: 288 }));
    expect(document.body.style.cursor).toBe("col-resize");
    expect(document.body.style.userSelect).toBe("none");

    fireEvent(window, new MouseEvent("pointermove", { clientX: 340 }));
    fireEvent(window, new Event("blur"));

    expect(document.body.style.cursor).toBe("");
    expect(document.body.style.userSelect).toBe("");
    expect(separator).toHaveAttribute("aria-valuenow", "340");
    expect(window.localStorage.getItem(SIDEBAR_WIDTH_STORAGE_KEY)).toBe("340");

    fireEvent(window, new MouseEvent("pointermove", { clientX: 420 }));
    expect(separator).toHaveAttribute("aria-valuenow", "340");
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

  it("does not abort slow in-flight indexing polls before they settle", async () => {
    vi.useFakeTimers();
    const docA: KnowledgeDocument = {
      id: "kb-slow-a",
      filename: "Guide_A.pdf",
      mime_type: "application/pdf",
      size_bytes: 4096,
      chunk_count: 4,
      embedding_status: "indexing",
      created_at: "2026-06-15T12:00:00.000Z",
    };

    let getCount = 0;
    let slowPollAborted = false;
    let resolveSlowPoll: ((res: Response) => void) | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation((_input, init) => {
      getCount += 1;
      if (getCount === 1) {
        return Promise.resolve(new Response(JSON.stringify([docA]), { status: 200 }));
      }
      return new Promise<Response>((resolve, reject) => {
        resolveSlowPoll = resolve;
        init?.signal?.addEventListener("abort", () => {
          slowPollAborted = true;
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    });

    const { result, unmount } = renderHook(() =>
      useKnowledgeBase({ isBackendReady: true, isWakingBackend: false })
    );

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(getCount).toBe(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
    });
    expect(getCount).toBe(2);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(8000);
    });
    expect(slowPollAborted).toBe(false);
    expect(getCount).toBe(2);

    await act(async () => {
      resolveSlowPoll?.(
        new Response(JSON.stringify([{ ...docA, embedding_status: "indexed" }]), { status: 200 })
      );
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(result.current.documents[0]?.embedding_status).toBe("indexed");
    unmount();
  });

  it("restarts indexing polling when a new indexing document is uploaded after polling stops", async () => {
    vi.useFakeTimers();
    const docA: KnowledgeDocument = {
      id: "kb-restart-a",
      filename: "Guide_A.pdf",
      mime_type: "application/pdf",
      size_bytes: 4096,
      chunk_count: 4,
      embedding_status: "indexing",
      created_at: "2026-06-15T12:00:00.000Z",
    };
    const docB: KnowledgeDocument = {
      id: "kb-restart-b",
      filename: "Guide_B.pdf",
      mime_type: "application/pdf",
      size_bytes: 4096,
      chunk_count: 5,
      embedding_status: "indexing",
      created_at: "2026-06-15T12:05:00.000Z",
    };

    let getCount = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/knowledge/upload") && init?.method === "POST") {
        return Promise.resolve(new Response(JSON.stringify(docB), { status: 201 }));
      }
      getCount += 1;
      if (getCount === 1) {
        return Promise.resolve(new Response(JSON.stringify([docA]), { status: 200 }));
      }
      if (getCount <= 4) {
        return Promise.reject(new Error("Temporary network error"));
      }
      return Promise.resolve(
        new Response(
          JSON.stringify([
            { ...docA, embedding_status: "indexed" },
            { ...docB, embedding_status: "indexed" },
          ]),
          { status: 200 }
        )
      );
    });

    const { result, unmount } = renderHook(() =>
      useKnowledgeBase({ isBackendReady: true, isWakingBackend: false })
    );

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(getCount).toBe(1);

    for (let i = 0; i < 3; i += 1) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(4000);
      });
    }
    expect(getCount).toBe(4);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(12000);
    });
    expect(getCount).toBe(4);

    await act(async () => {
      await result.current.uploadDocument(new File(["pdf"], "Guide_B.pdf", { type: "application/pdf" }));
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
    });
    expect(getCount).toBe(5);
    expect(result.current.documents.every((doc) => doc.embedding_status === "indexed")).toBe(true);
    unmount();
  });
});

describe("humanizeRelation", () => {
  it("maps structural and macro graph relations to clean French labels", () => {
    expect(humanizeRelation("contains")).toBe("contient");
    expect(humanizeRelation("builds_on")).toBe("s'appuie sur");
    expect(humanizeRelation("connects_to")).toBe("relie à");
  });
});
