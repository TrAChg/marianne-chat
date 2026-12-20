import { Check, Copy } from "lucide-react";
import { type ComponentPropsWithoutRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

function CodeBlock({ language, code }: { language: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="mc-code-block my-4 rounded-[2px] bg-[var(--mc-surface)] overflow-hidden">
      <div className="flex items-center justify-between bg-[var(--mc-surface-strong)] px-3.5 py-2 text-xs">
        <span className="font-mono uppercase tracking-wider text-[var(--mc-ink-muted)]">
          {language || "code"}
        </span>
        <button
          type="button"
          onClick={handleCopy}
          className="mc-no-print inline-flex items-center gap-1.5 rounded-[2px] px-2 py-0.5 text-xs font-medium text-[var(--mc-ink)] hover:bg-[var(--mc-surface-active)] transition-colors cursor-pointer"
          aria-label="Copier le code"
        >
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          <span>{copied ? "Copié" : "Copier"}</span>
        </button>
      </div>
      <div className="overflow-x-auto px-4 py-3.5">
        <pre>
          <code className="font-mono text-[0.84375rem] leading-relaxed text-[var(--mc-ink)]">
            {code}
          </code>
        </pre>
      </div>
    </div>
  );
}

interface MarkdownRendererProps {
  content: string;
}

export function MarkdownRenderer({ content }: MarkdownRendererProps) {
  return (
    <div className="mc-prose">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { throwOnError: false, errorColor: "#161616" }]]}
        components={{
          pre({ children }) {
            return <>{children}</>;
          },
          code(props: ComponentPropsWithoutRef<"code">) {
            const { className, children, ...rest } = props;
            const match = /language-([\w-]+)/.exec(className ?? "");
            const rawText = String(children ?? "");
            const isBlock = Boolean(match) || rawText.includes("\n");

            if (isBlock) {
              return (
                <CodeBlock
                  language={match?.[1] ?? ""}
                  code={rawText.replace(/\n$/, "")}
                />
              );
            }

            return (
              <code className={className} {...rest}>
                {children}
              </code>
            );
          },
          table({ children }) {
            return (
              <div className="my-4 overflow-x-auto">
                <table>{children}</table>
              </div>
            );
          },
          a({ href, children, ...rest }) {
            return (
              <a href={href} target="_blank" rel="noopener noreferrer" {...rest}>
                {children}
              </a>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
