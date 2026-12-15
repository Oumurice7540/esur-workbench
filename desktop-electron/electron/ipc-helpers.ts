import { app, dialog, type BrowserWindow, type IpcMainInvokeEvent } from "electron";
import { readdir, realpath } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { previewExtensions } from "../shared/local-file-input";
import type { Conversations } from "./conversations";
import type { Explore } from "./explore";
import type { ModelConnections } from "./model-connection";
import type { PreferenceStore } from "./preferences";
import type { PythonBridge } from "./python-bridge";
import type { Training } from "./training";

export const trainingExtensions = ["xlsx", "csv"];

export interface MainContext {
  getWindow(): BrowserWindow | null;
  backend: PythonBridge;
  training: Training;
  explore: Explore;
  preferences: PreferenceStore;
  connections: ModelConnections;
  conversations(): Conversations;
  trusted(event: IpcMainInvokeEvent): void;
  openPath(filename: unknown): Promise<unknown>;
  openDialog(title: string, defaultPath?: string, extensions?: string[]): Promise<string | null>;
  confirm(title: string, detail: string, action: string): Promise<boolean>;
  reportDirectory(): Promise<string>;
}

export function localFilename(filename: unknown, extensions = previewExtensions) {
  if (typeof filename === "string" && /^file:\/{3}/i.test(filename)) {
    try { filename = fileURLToPath(new URL(filename)); }
    catch { throw new Error("本機檔案網址格式無效。"); }
  }
  if (typeof filename !== "string" || !path.isAbsolute(filename) || filename.startsWith("\\\\")
      || filename.startsWith("//") || !extensions.includes(path.extname(filename).slice(1).toLowerCase())) {
    throw new Error(`請選擇本機 ${extensions.map(extension => extension.toUpperCase()).join("、")} 檔。`);
  }
  return filename;
}

export async function pickerFolder(folder: unknown, child: unknown) {
  if (folder === undefined && child === undefined) return undefined;
  if (folder !== "downloads" && folder !== "desktop" && folder !== "documents") {
    throw new Error("請指定下載、桌面或文件。");
  }
  const base = await realpath(app.getPath(folder));
  if (child === undefined) return base;
  if (typeof child !== "string" || !child.trim() || child.length > 255 || /[\\/<>:"|?*]/.test(child)) {
    throw new Error("請提供有效的子資料夾名稱。");
  }
  const query = child.trim().toLocaleLowerCase();
  const entries = (await readdir(base, { withFileTypes: true })).filter(entry => entry.isDirectory());
  const exact = entries.filter(entry => entry.name.toLocaleLowerCase() === query);
  const matches = exact.length ? exact : entries.filter(entry => entry.name.toLocaleLowerCase().includes(query));
  if (matches.length !== 1) throw new Error(matches.length ? "找到多個子資料夾，請提供更完整的名稱。" : "找不到指定的子資料夾。");
  const full = await realpath(path.join(base, matches[0].name));
  if (path.dirname(full).toLocaleLowerCase() !== base.toLocaleLowerCase()) {
    throw new Error("子資料夾指向其他位置，請使用選檔視窗手動確認。");
  }
  return full;
}

export function autonomousId(id: unknown) {
  if (typeof id !== "string" || !/^autonomous-[a-f0-9]{32}$/.test(id)) {
    throw new Error("自主訓練任務代號無效。");
  }
  return id;
}

export function assistantModel(model: unknown) {
  if (typeof model !== "string" || !/^[a-zA-Z0-9_.-]{1,80}$/.test(model)) throw new Error("模型名稱無效。");
  return model;
}

export async function showOpenDialog(
  win: BrowserWindow,
  title: string,
  defaultPath?: string,
  extensions = previewExtensions,
) {
  const picked = await dialog.showOpenDialog(win, {
    title, defaultPath, properties: ["openFile"],
    filters: [{ name: "支援的檔案", extensions }],
  });
  return picked.canceled || picked.filePaths.length !== 1 ? null : localFilename(picked.filePaths[0], extensions);
}

export async function showConfirmDialog(win: BrowserWindow, title: string, detail: string, action: string) {
  const { response } = await dialog.showMessageBox(win, {
    type: "question", message: title, detail, buttons: ["取消", action],
    defaultId: 0, cancelId: 0, noLink: true,
  });
  return response === 1;
}
