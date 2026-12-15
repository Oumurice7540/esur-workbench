import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { KnowledgeSource } from "../shared/api";

function MarkdownBody({ text }: { text: string }) {
  return <Markdown skipHtml remarkPlugins={[remarkGfm]} components={{
      a: ({ children, href }) => <span className="reference" title={href}>{children}</span>,
      img: ({ alt }) => alt ? <span>{alt}</span> : null,
      table: ({ children }) => <div className="markdown-table"><table>{children}</table></div>,
  }}>{text}</Markdown>;
}

export function AssistantMarkdown({ text, sources }: { text: string; sources?: KnowledgeSource[] }) {
  return <div className="assistant-markdown">
    <MarkdownBody text={text} />
    {!!sources?.length && <details className="knowledge-sources">
      <summary>參考來源（{sources.length}）</summary>
      {sources.map(source => <details key={source.id} className="knowledge-source">
        <summary>[{source.id}] {source.section}</summary>
        <div className="knowledge-excerpt">
          <small>{source.file}</small>
          <MarkdownBody text={source.text} />
        </div>
      </details>)}
    </details>}
  </div>;
}
