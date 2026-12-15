import { randomUUID } from "node:crypto";
import { mkdirSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ConversationMessage, ConversationSummary, ConversationView } from "../shared/api";

export type ConversationExchange = { user: string; assistant: string };

type ConversationRow = ConversationSummary & { customTitle: number };

function titleFor(text: string, length: number) {
  return Array.from(text.trim().replace(/[\s\x00-\x1f]+/g, " ")).slice(0, length).join("");
}

export class Conversations {
  private readonly db: DatabaseSync;

  constructor(folder?: string) {
    if (folder) mkdirSync(folder, { recursive: true });
    this.db = new DatabaseSync(folder ? path.join(folder, "assistant-conversations.sqlite") : ":memory:");
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA foreign_keys = ON;
      PRAGMA busy_timeout = 3000;
      PRAGMA secure_delete = ON;
      CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, customTitle INTEGER NOT NULL DEFAULT 0,
        updatedAt INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS conversations_updated ON conversations(updatedAt DESC);
      CREATE TABLE IF NOT EXISTS messages (
        sequence INTEGER PRIMARY KEY, conversation TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')), text TEXT NOT NULL, model TEXT,
        attachment TEXT, memoryUser TEXT, memoryAssistant TEXT
      );
      CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation, sequence);
      CREATE TABLE IF NOT EXISTS selection (
        slot INTEGER PRIMARY KEY CHECK (slot = 1), conversation TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE
      );
      CREATE TABLE IF NOT EXISTS conversation_runs (
        sequence INTEGER PRIMARY KEY, conversation TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        run TEXT NOT NULL UNIQUE
      );
    `);
  }

  private transact<T>(work: () => T): T {
    this.db.exec("BEGIN IMMEDIATE");
    try {
      const result = work();
      this.db.exec("COMMIT");
      return result;
    } catch (failure) {
      this.db.exec("ROLLBACK");
      throw failure;
    }
  }

  require(id: unknown) {
    if (typeof id !== "string" || !/^[a-f0-9-]{36}$/.test(id)) throw new Error("對話代號無效。");
    const saved = this.db.prepare("SELECT * FROM conversations WHERE id = ?").get(id) as ConversationRow | undefined;
    if (!saved) throw new Error("找不到這則對話。");
    return saved;
  }

  private summaries(): ConversationSummary[] {
    return this.db.prepare("SELECT id, title, updatedAt FROM conversations ORDER BY updatedAt DESC, rowid DESC")
      .all().map(row => ({ id: row.id as string, title: row.title as string, updatedAt: row.updatedAt as number }));
  }

  private select(id: string): ConversationView {
    this.db.prepare("INSERT OR REPLACE INTO selection (slot, conversation) VALUES (1, ?)").run(id);
    return {
      id,
      conversations: this.summaries(),
      messages: this.db.prepare("SELECT role, text, model, attachment FROM messages WHERE conversation = ? ORDER BY sequence")
        .all(id).map(row => ({
          role: row.role as ConversationMessage["role"], text: row.text as string,
          model: row.model as string | null, attachment: row.attachment as string | null,
        })),
    };
  }

  private createSelected() {
    const id = randomUUID();
    this.db.prepare("INSERT INTO conversations (id, title, updatedAt) VALUES (?, '', ?)").run(id, Date.now());
    return this.select(id);
  }

  private restoreSelected() {
    const selected = this.db.prepare("SELECT conversation FROM selection WHERE slot = 1").get();
    if (typeof selected?.conversation === "string") return this.select(selected.conversation);
    const recent = this.summaries()[0];
    return recent ? this.select(recent.id) : this.createSelected();
  }

  restore(fresh = false) {
    return this.transact(() => {
      const saved = this.restoreSelected();
      return fresh && saved.messages.length ? this.createSelected() : saved;
    });
  }

  create() {
    return this.transact(() => this.createSelected());
  }

  open(id: unknown) {
    return this.transact(() => this.select(this.require(id).id));
  }

  rename(id: unknown, name: unknown) {
    if (typeof name !== "string" || name.length > 240 || !titleFor(name, 72)) throw new Error("請輸入對話名稱。");
    this.db.prepare("UPDATE conversations SET title = ?, customTitle = 1 WHERE id = ?")
      .run(titleFor(name, 72), this.require(id).id);
    return this.summaries();
  }

  remove(id: unknown) {
    return this.transact(() => {
      this.db.prepare("DELETE FROM conversations WHERE id = ?").run(this.require(id).id);
      return this.restoreSelected();
    });
  }

  append(id: unknown, raw: unknown, exchange?: ConversationExchange) {
    if (!raw || typeof raw !== "object") throw new Error("對話訊息無效。");
    const { role, text, model, attachment } = raw as Partial<ConversationMessage>;
    if ((role !== "user" && role !== "assistant") || typeof text !== "string" || text.length > 500_000
      || (model != null && (typeof model !== "string" || model.length > 160))
      || (attachment != null && (typeof attachment !== "string" || attachment.length > 1024))) {
      throw new Error("對話訊息格式或長度無效。");
    }
    return this.transact(() => {
      const saved = this.require(id);
      this.db.prepare(`
        INSERT INTO messages (conversation, role, text, model, attachment, memoryUser, memoryAssistant)
        VALUES (?, ?, ?, ?, ?, ?, ?)
      `).run(saved.id, role, text, model ?? null, attachment ?? null, exchange?.user ?? null, exchange?.assistant ?? null);
      const title = role === "user" && !saved.title && !saved.customTitle ? titleFor(text || attachment || "", 38) : saved.title;
      this.db.prepare("UPDATE conversations SET title = ?, updatedAt = ? WHERE id = ?").run(title, Date.now(), saved.id);
      return this.summaries();
    });
  }

  context(id: string) {
    const recent = this.db.prepare(`
      SELECT memoryUser AS user, memoryAssistant AS assistant FROM messages
      WHERE conversation = ? AND memoryUser IS NOT NULL ORDER BY sequence DESC LIMIT 8
    `).all(id) as ConversationExchange[];
    const history: ConversationExchange[] = [];
    let characters = 0;
    for (const exchange of recent) {
      characters += exchange.user.length + exchange.assistant.length;
      if (characters > 12_000) break;
      history.unshift(exchange);
    }
    return history;
  }

  linkRun(chat: string, run: string) {
    this.db.prepare("INSERT INTO conversation_runs (conversation, run) VALUES (?, ?)").run(chat, run);
  }

  runs(chat: string) {
    return this.db.prepare("SELECT run FROM conversation_runs WHERE conversation = ? ORDER BY sequence DESC")
      .all(chat).map(row => row.run as string);
  }

  close() {
    try { this.db.close(); } catch { /* Already closed. */ }
  }
}
