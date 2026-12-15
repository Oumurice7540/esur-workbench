import { useState } from "react";
import { MessageSquare, Pencil, Plus, Search, Trash2 } from "lucide-react";
import type { ConversationSummary } from "../shared/api";

export function ConversationList({ items, active, disabled, onNew, onOpen, onRename, onDelete }: {
  items: ConversationSummary[];
  active: string;
  disabled: boolean;
  onNew: () => void;
  onOpen: (id: string) => void;
  onRename: (id: string, title: string) => Promise<boolean>;
  onDelete: (id: string) => void;
}) {
  const [filter, setFilter] = useState("");
  const [editing, setEditing] = useState("");
  const [draft, setDraft] = useState("");
  const query = filter.trim().toLocaleLowerCase();
  const visible = items.filter(item => (item.title || "新對話").toLocaleLowerCase().includes(query));

  return <section className="conversation-list" aria-label="對話紀錄">
    <div className="conversation-heading">
      <h2>對話紀錄</h2>
      <button type="button" className="icon-button" aria-label="開始新對話" title="開始新對話"
        disabled={disabled} onClick={() => { setFilter(""); setEditing(""); onNew(); }}><Plus size={16} /></button>
    </div>
    <label className="conversation-search">
      <Search size={13} aria-hidden="true" />
      <input aria-label="搜尋對話標題" placeholder="搜尋對話" type="search" value={filter}
        onChange={event => setFilter(event.target.value)} />
    </label>
    <ul>
      {visible.map(item => <li key={item.id} className="conversation-entry" data-active={active === item.id}>
        {editing === item.id ? <form onSubmit={async event => {
          event.preventDefault();
          if (!disabled && draft.trim() && await onRename(item.id, draft)) setEditing("");
        }}>
          <input aria-label="對話名稱" value={draft} maxLength={72} autoFocus
            onFocus={event => event.target.select()} onChange={event => setDraft(event.target.value)}
            onKeyDown={event => { if (event.key === "Escape") setEditing(""); }} />
          <button type="submit" disabled={disabled || !draft.trim()}>儲存</button>
          <button type="button" onClick={() => setEditing("")}>取消</button>
        </form> : <>
          <button type="button" className="conversation-open" title={item.title || "新對話"}
            aria-current={active === item.id ? "true" : undefined} disabled={disabled}
            onClick={() => onOpen(item.id)}>
            <MessageSquare size={14} aria-hidden="true" /><span>{item.title || "新對話"}</span>
          </button>
          {active === item.id && <div className="conversation-actions">
            <button type="button" className="icon-button" title="重新命名對話" aria-label="重新命名對話" disabled={disabled}
              onClick={() => { setDraft(item.title); setEditing(item.id); }}><Pencil size={13} /></button>
            <button type="button" className="icon-button" title="刪除對話" aria-label="刪除對話" disabled={disabled}
              onClick={() => onDelete(item.id)}><Trash2 size={13} /></button>
          </div>}
        </>}
      </li>)}
    </ul>
    {query && !visible.length && <p className="conversation-empty" role="status">找不到符合的對話</p>}
  </section>;
}
