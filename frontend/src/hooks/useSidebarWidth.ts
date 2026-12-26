import {
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

export const SIDEBAR_WIDTH_STORAGE_KEY = "marianne_sidebar_width";
export const SIDEBAR_DEFAULT_WIDTH = 288;
export const SIDEBAR_MIN_WIDTH = 220;
export const SIDEBAR_MAX_WIDTH = 480;
export const SIDEBAR_KEYBOARD_STEP = 16;

export function clampSidebarWidth(value: number): number {
  if (!Number.isFinite(value)) return SIDEBAR_DEFAULT_WIDTH;
  return Math.max(SIDEBAR_MIN_WIDTH, Math.min(SIDEBAR_MAX_WIDTH, Math.round(value)));
}

function readStoredSidebarWidth(): number {
  if (typeof window === "undefined") return SIDEBAR_DEFAULT_WIDTH;
  try {
    const raw = window.localStorage.getItem(SIDEBAR_WIDTH_STORAGE_KEY);
    if (!raw) return SIDEBAR_DEFAULT_WIDTH;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? clampSidebarWidth(parsed) : SIDEBAR_DEFAULT_WIDTH;
  } catch {
    return SIDEBAR_DEFAULT_WIDTH;
  }
}

function persistSidebarWidth(width: number): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(SIDEBAR_WIDTH_STORAGE_KEY, String(clampSidebarWidth(width)));
  } catch {
    return;
  }
}

function resolveKeyboardResizeWidth(key: string, currentWidth: number): number | null {
  if (key === "ArrowRight") return currentWidth + SIDEBAR_KEYBOARD_STEP;
  if (key === "ArrowLeft") return currentWidth - SIDEBAR_KEYBOARD_STEP;
  if (key === "Home") return SIDEBAR_MIN_WIDTH;
  if (key === "End") return SIDEBAR_MAX_WIDTH;
  return null;
}

export interface SidebarResizeState {
  width: number;
  isResizing: boolean;
  startResize: (event: ReactPointerEvent<HTMLDivElement>) => void;
  resetWidth: () => void;
  handleResizeKeyDown: (event: ReactKeyboardEvent<HTMLDivElement>) => void;
}

export function useSidebarWidth(): SidebarResizeState {
  const [width, setWidthState] = useState<number>(() => readStoredSidebarWidth());
  const [isResizing, setIsResizing] = useState(false);
  const cleanupRef = useRef<(() => void) | null>(null);
  const widthRef = useRef(width);
  widthRef.current = width;

  const updateWidth = useCallback((next: number) => {
    const clamped = clampSidebarWidth(next);
    widthRef.current = clamped;
    setWidthState(clamped);
    persistSidebarWidth(clamped);
  }, []);

  const resetWidth = useCallback(() => {
    updateWidth(SIDEBAR_DEFAULT_WIDTH);
  }, [updateWidth]);

  const startResize = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || typeof window === "undefined") return;
    event.preventDefault();
    cleanupRef.current?.();

    const startX = event.clientX;
    const startWidth = widthRef.current;
    const prevCursor = document.body.style.cursor;
    const prevUserSelect = document.body.style.userSelect;

    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    setIsResizing(true);

    const onPointerMove = (moveEvent: PointerEvent) => {
      const next = clampSidebarWidth(startWidth + (moveEvent.clientX - startX));
      widthRef.current = next;
      setWidthState(next);
    };

    const finishResize = () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", finishResize);
      window.removeEventListener("pointercancel", finishResize);
      window.removeEventListener("blur", finishResize);
      document.body.style.cursor = prevCursor;
      document.body.style.userSelect = prevUserSelect;
      cleanupRef.current = null;
      setIsResizing(false);
      persistSidebarWidth(widthRef.current);
    };

    cleanupRef.current = finishResize;
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", finishResize);
    window.addEventListener("pointercancel", finishResize);
    window.addEventListener("blur", finishResize);
  }, []);

  useEffect(() => {
    return () => {
      cleanupRef.current?.();
    };
  }, []);

  const handleResizeKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      const nextWidth = resolveKeyboardResizeWidth(event.key, widthRef.current);
      if (nextWidth === null) return;
      event.preventDefault();
      updateWidth(nextWidth);
    },
    [updateWidth]
  );

  return {
    width,
    isResizing,
    startResize,
    resetWidth,
    handleResizeKeyDown,
  };
}
