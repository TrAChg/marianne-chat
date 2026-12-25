import type { ChatMessage } from "../types/chat";
import { formatFileSize } from "./dates";
import { formatRetrievalMode } from "./knowledge";

export interface ExportConversationOptions {
  title: string;
  personaName?: string;
  modelId?: string;
  exportedAt?: Date;
  messages: ChatMessage[];
}

export function slugifyTitle(title: string): string {
  const normalized = title
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);

  return normalized || "conversation";
}

function formatTimestamp(isoOrDate: string | Date): string {
  const date = isoOrDate instanceof Date ? isoOrDate : new Date(isoOrDate);
  if (Number.isNaN(date.getTime())) {
    return String(isoOrDate);
  }
  return date.toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

export function buildConversationMarkdown({
  title,
  personaName,
  modelId,
  exportedAt = new Date(),
  messages,
}: ExportConversationOptions): string {
  const cleanTitle = title.trim() || "Conversation Marianne Chat";
  const lines: string[] = [
    `# ${cleanTitle}`,
    "",
    `- **Application** : Marianne Chat`,
  ];

  if (personaName) {
    lines.push(`- **Persona** : ${personaName}`);
  }
  if (modelId) {
    lines.push(`- **Modèle configuré** : \`${modelId}\``);
  }
  lines.push(`- **Exporté le** : ${formatTimestamp(exportedAt)}`);
  lines.push("", "---", "");

  const exportableMessages = messages.filter((msg) => msg.content.trim().length > 0);

  exportableMessages.forEach((msg, index) => {
    if (msg.role === "user") {
      lines.push(`## Vous`);
    } else {
      const metaParts: string[] = [];
      if (msg.model_used) {
        metaParts.push(
          msg.fallback_from ? `fallback → ${msg.model_used}` : msg.model_used
        );
      }
      if (typeof msg.ttft_ms === "number") {
        metaParts.push(`${msg.ttft_ms} ms`);
      }
      const suffix = metaParts.length > 0 ? ` (${metaParts.join(" · ")})` : "";
      lines.push(`## Marianne${suffix}`);
    }

    lines.push(`*${formatTimestamp(msg.created_at)}*`, "");

    if (msg.attachments.length > 0) {
      const attList = msg.attachments
        .map((att) => `\`${att.filename}\` (${formatFileSize(att.size_bytes)})`)
        .join(", ");
      lines.push(`*Pièces jointes : ${attList}*`, "");
    }

    lines.push(msg.content.trim(), "");

    if (msg.sources && msg.sources.length > 0) {
      lines.push("**Sources :**");
      for (const source of msg.sources) {
        const pageSuffix =
          typeof source.page_number === "number" ? ` · p. ${source.page_number}` : "";
        const modeLabel = formatRetrievalMode(source.retrieval_mode);
        lines.push(
          `- [${source.index}] \`${source.filename}\`${pageSuffix} (${modeLabel}) — ${source.excerpt}`
        );
      }
      lines.push("");
    }

    if (index < exportableMessages.length - 1) {
      lines.push("---", "");
    }
  });

  return lines.join("\n");
}

export function downloadConversationMarkdown(options: ExportConversationOptions): string {
  const filename = `${slugifyTitle(options.title)}.md`;
  const markdown = buildConversationMarkdown(options);
  const blob = new Blob([markdown], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  let appended = false;
  let clicked = false;

  try {
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    appended = true;
    link.click();
    clicked = true;
  } finally {
    if (appended) {
      document.body.removeChild(link);
    }
    if (clicked) {
      window.setTimeout(() => {
        URL.revokeObjectURL(url);
      }, 1000);
    } else {
      URL.revokeObjectURL(url);
    }
  }

  return filename;
}
