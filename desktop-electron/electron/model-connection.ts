import { safeStorage } from "electron";
import { randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { schoolConnection, type ModelConnectionInput, type ModelConnection } from "../shared/model-connection";

type Profile = Pick<ModelConnection, "provider" | "baseURL" | "model"> & { protectedKey?: string };

function endpoint(value: string, provider: ModelConnection["provider"]) {
  let url: URL;
  try { url = new URL(value.trim()); }
  catch { throw new Error("請輸入有效的模型 API 網址。"); }
  if (url.username || url.password || url.search || url.hash || value.length > 500) {
    throw new Error("API 網址須填基底網址，並將金鑰填在獨立欄位。");
  }
  if (provider === "local") {
    if (!["http:", "https:"].includes(url.protocol)
      || !["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)) {
      throw new Error("本機模型網址須使用 localhost、127.0.0.1 或 [::1]。");
    }
    if (url.hostname === "localhost") url.hostname = "127.0.0.1";
  } else if (url.protocol !== "https:") {
    throw new Error("雲端模型網址須使用 HTTPS。");
  }
  const prefix = url.pathname.replace(/\/+$/, "").replace(/\/chat\/completions$/, "");
  return url.origin + (prefix || "/v1");
}

export class ModelConnections {
  private profile: Profile = schoolConnection;

  constructor(private readonly file: string | undefined, private readonly cloudAllowed: boolean) {
    if (!file) return;
    try {
      const raw = JSON.parse(readFileSync(file, "utf8")) as Profile;
      if (raw.provider !== "local" && (raw.provider !== "cloud" || !cloudAllowed)) return;
      if (!/^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,159}$/.test(raw.model)) return;
      this.profile = { ...raw, baseURL: endpoint(raw.baseURL, raw.provider) };
    } catch {
      // An unavailable preferences file leaves the existing school profile selected.
    }
  }

  status(): ModelConnection {
    const { provider, model, baseURL, protectedKey } = this.profile;
    return { provider, model, baseURL, hasKey: !!protectedKey, cloudAllowed: this.cloudAllowed };
  }

  save(raw: unknown) {
    if (!raw || typeof raw !== "object") throw new Error("模型接入設定無效。");
    const { provider, model, baseURL, apiKey, clearKey } = raw as Partial<ModelConnectionInput>;
    if (provider !== "school" && provider !== "local" && !(provider === "cloud" && this.cloudAllowed)) {
      throw new Error("目前版本無法使用這種連線方式。");
    }
    let next: Profile = schoolConnection;
    if (provider !== "school") {
      if (typeof model !== "string" || !/^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,159}$/.test(model.trim()) || typeof baseURL !== "string") {
        throw new Error("請填入 API 網址及模型 ID。");
      }
      const url = endpoint(baseURL, provider);
      let protectedKey = !clearKey && this.profile.provider === provider && this.profile.baseURL === url
        ? this.profile.protectedKey : undefined;
      if (apiKey) {
        if (typeof apiKey !== "string" || !/^[!-~]{1,4096}$/.test(apiKey)) throw new Error("API 金鑰格式無效。");
        if (!safeStorage.isEncryptionAvailable() || (process.platform === "linux" && safeStorage.getSelectedStorageBackend() === "basic_text")) {
          throw new Error("本機憑證加密服務無法使用。");
        }
        protectedKey = safeStorage.encryptString(apiKey).toString("base64");
      }
      next = { provider, model: model.trim(), baseURL: url, protectedKey };
    }
    if (this.file) {
      mkdirSync(path.dirname(this.file), { recursive: true });
      const temporary = `${this.file}.${randomUUID()}.tmp`;
      try {
        writeFileSync(temporary, JSON.stringify(next), { flag: "wx" });
        renameSync(temporary, this.file);
      } finally {
        rmSync(temporary, { force: true });
      }
    }
    this.profile = next;
    return this.status();
  }

  request() {
    const { provider, model, baseURL, protectedKey } = this.profile;
    if (provider === "school") throw new Error("請先選擇自訂本機或雲端模型。");
    let apiKey = "";
    if (protectedKey) {
      try { apiKey = safeStorage.decryptString(Buffer.from(protectedKey, "base64")); }
      catch { throw new Error("無法解密模型服務金鑰，請在設定重新輸入。"); }
    }
    return { provider, model, baseURL, apiKey };
  }
}
