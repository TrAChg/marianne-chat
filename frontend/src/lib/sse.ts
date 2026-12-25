import type {
  StreamDonePayload,
  StreamErrorPayload,
  StreamMetaPayload,
  StreamSourcesPayload,
  StreamTitlePayload,
  StreamTokenPayload,
} from "../types/chat";

export interface SseHandlers {
  onOpen?: () => void;
  onMeta?: (payload: StreamMetaPayload) => void;
  onSources?: (payload: StreamSourcesPayload) => void;
  onToken?: (payload: StreamTokenPayload) => void;
  onTitle?: (payload: StreamTitlePayload) => void;
  onDone?: (payload: StreamDonePayload) => void;
  onError?: (payload: StreamErrorPayload) => void;
}

export async function consumeSseResponse(
  response: Response,
  handlers: SseHandlers
): Promise<void> {
  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchBlock = (rawBlock: string) => {
    const lines = rawBlock.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) {
      return;
    }

    const payload = JSON.parse(dataLines.join("\n"));
    switch (eventName) {
      case "meta":
        handlers.onMeta?.(payload as StreamMetaPayload);
        break;
      case "sources":
        handlers.onSources?.(payload as StreamSourcesPayload);
        break;
      case "token":
        handlers.onToken?.(payload as StreamTokenPayload);
        break;
      case "title":
        handlers.onTitle?.(payload as StreamTitlePayload);
        break;
      case "done":
        handlers.onDone?.(payload as StreamDonePayload);
        break;
      case "error":
        handlers.onError?.(payload as StreamErrorPayload);
        break;
      default:
        break;
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? "";
      for (const block of blocks) {
        if (block.trim()) {
          dispatchBlock(block);
        }
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
  } finally {
    reader.releaseLock();
  }
}
