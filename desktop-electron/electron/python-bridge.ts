import type { ChildProcess } from "node:child_process";
import path from "node:path";
import { createInterface } from "node:readline";
import { repo, startPython } from "./local-python";

export class PythonBridge {
  private worker: ChildProcess | null = null;
  private sequence = 0;
  private pending = new Map<number, {
    method: string;
    resolve: (value: unknown) => void;
    reject: (error: Error) => void;
    timeout: NodeJS.Timeout;
  }>();

  constructor(private readonly onEvent?: (message: Record<string, unknown>) => void) {}

  private start() {
    const child = startPython([path.join(repo, "backend", "backend.py")], true);
    this.worker = child;
    const reader = createInterface({ input: child.stdout! });
    reader.on("line", (line) => {
      if (this.worker !== child) return;
      try {
        const response = JSON.parse(line) as { id?: number; event?: string; result?: unknown; error?: string } & Record<string, unknown>;
        if (typeof response.event === "string" && response.id === undefined) {
          this.onEvent?.(response);
          return;
        }
        const entry = typeof response.id === "number" ? this.pending.get(response.id) : undefined;
        if (!entry || typeof response.id !== "number") return;
        this.pending.delete(response.id);
        clearTimeout(entry.timeout);
        if (response.error) entry.reject(new Error(response.error));
        else entry.resolve(response.result);
      } catch {
        this.stop("Python 回傳格式有誤，請重新載入工作台。");
      }
    });
    child.stdin?.on("error", () => {
      if (this.worker === child) this.stop("無法連線至本機 Python，請重新載入工作台。");
    });
    child.on("error", () => {
      if (this.worker === child) this.stop("無法啟動本機 Python，請檢查環境。");
    });
    child.on("close", () => {
      reader.close();
      if (this.worker === child) this.stop("本機 Python 已結束，請重新載入工作台。");
    });
    return child;
  }

  request(method: string, params: Record<string, unknown> = {}, timeoutMs = 90_000): Promise<unknown> {
    return new Promise((resolve, reject) => {
      const child = this.worker ?? this.start();
      const id = ++this.sequence;
      const timeout = setTimeout(() => {
        const entry = this.pending.get(id);
        if (!entry) return;
        this.pending.delete(id);
        if (method === "deep_send" || method === "deep_resume") {
          this.notify("deep_cancel");
        }
        entry.reject(new Error("本機處理逾時，請稍後再試。"));
      }, timeoutMs);
      this.pending.set(id, { method, resolve, reject, timeout });
      child.stdin!.write(JSON.stringify({ id, method, params }) + "\n");
    });
  }

  notify(method: string, params: Record<string, unknown> = {}) {
    if (!this.worker?.stdin?.writable) return;
    const id = ++this.sequence;
    this.worker.stdin.write(JSON.stringify({ id, method, params }) + "\n");
  }

  stop(message = "工作台已關閉。") {
    const child = this.worker;
    this.worker = null;
    child?.kill();
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timeout);
      entry.reject(new Error(message));
    }
    this.pending.clear();
  }
}
