import { app, BrowserWindow, dialog, ipcMain, Menu, nativeTheme, screen, session, shell, type IpcMainInvokeEvent } from "electron";
import { mkdir, realpath, stat, statfs } from "node:fs/promises";
import { release } from "node:os";
import path from "node:path";
import { localFileInput } from "../shared/local-file-input";
import type { SystemDetails } from "../shared/preferences";
import { Conversations } from "./conversations";
import { Explore } from "./explore";
import { registerAssistantIpc } from "./ipc-assistant";
import { registerCleaningIpc } from "./ipc-cleaning";
import { localFilename, showConfirmDialog, showOpenDialog, type MainContext } from "./ipc-helpers";
import { registerManualIpc } from "./ipc-manual";
import { registerTrainingIpc } from "./ipc-training";
import { desktopRoot, logsFolder, offlineRelease, privateRoot, pythonExecutable } from "./local-python";
import { ModelConnections } from "./model-connection";
import { PreferenceStore } from "./preferences";
import { PythonBridge } from "./python-bridge";
import { renderHtmlToPdfFile } from "./reply-pdf";
import { Training } from "./training";
import { darkAppearance, desktopMenu, restoreAppearance, setAppearance } from "./window-menu";

let importRevision = 0;
let activePreviewId: string | null = null;
let window: BrowserWindow | null = null;
let closeAfterTraining = false;
let closePrompt = false;
let conversationStore: Conversations | undefined;

const testWithoutWorkspace = process.env.ESUR_ELECTRON_TEST === "1" && !process.env.ESUR_ELECTRON_PRIVATE;
const preferences = new PreferenceStore(testWithoutWorkspace ? undefined : path.join(privateRoot, "preferences.json"));
const connections = new ModelConnections(testWithoutWorkspace ? undefined : path.join(privateRoot, "model-connection.json"), !offlineRelease);
const diagnosticsFolder = path.join(privateRoot, "esur-electron-explore");
const chatFolder = testWithoutWorkspace ? undefined : privateRoot;
const conversations = () => conversationStore ??= new Conversations(chatFolder);

function savePreferences(patch: object, reportFolder?: string) {
  const previous = preferences.current;
  const next = preferences.update({ theme: nativeTheme.themeSource, ...patch }, reportFolder);
  if (window && next.theme !== nativeTheme.themeSource) setAppearance(window, next.theme);
  if (window && next.zoom !== previous.zoom) window.webContents.setZoomFactor(next.zoom / 100);
  window?.webContents.send("desktop:preferences-changed", next);
  return next;
}

async function reportDirectory() {
  const folder = preferences.current.reportFolder;
  return folder && (await stat(folder).catch(() => null))?.isDirectory() ? folder : "";
}

const backend = new PythonBridge((message) => {
  if (message.event === "xlsx_load" && typeof message.previewId === "string" && message.previewId === activePreviewId) {
    window?.webContents.send("workspace:xlsx-load", {
      previewId: message.previewId,
      revision: typeof message.revision === "number" ? message.revision : 0,
      loaded: typeof message.loaded === "number" ? message.loaded : 0,
      done: message.done === true,
      ...(typeof message.error === "string" ? { error: message.error } : {}),
    });
  } else if (message.event === "batch_progress" && typeof message.jobId === "string") {
    window?.webContents.send("workspace:batch-progress", {
      jobId: message.jobId,
      modelId: typeof message.modelId === "string" ? message.modelId : "",
      completed: typeof message.completed === "number" ? message.completed : 0,
      total: typeof message.total === "number" ? message.total : 0,
      done: message.done === true,
    });
  } else if (message.event === "deep_progress" && typeof message.stage === "string") {
    window?.webContents.send("workspace:deep-progress", {
      stage: message.stage,
      detail: typeof message.detail === "string" ? message.detail : "",
    });
  } else if (message.event === "render_pdf" && typeof message.jobId === "string"
    && typeof message.html === "string" && typeof message.outputPath === "string") {
    const jobId = message.jobId;
    const outputPath = path.resolve(message.outputPath);
    const allowedRoot = path.resolve(privateRoot);
    if (!outputPath.startsWith(allowedRoot + path.sep) || path.extname(outputPath).toLowerCase() !== ".pdf") {
      backend.notify("_pdf_done", { jobId, ok: false, error: "INVALID_PATH" });
      return;
    }
    void renderHtmlToPdfFile(message.html, outputPath)
      .then(() => backend.notify("_pdf_done", { jobId, ok: true }))
      .catch(() => backend.notify("_pdf_done", { jobId, ok: false, error: "PRINT_FAILED" }));
  }
});

const training = new Training(
  (method, args) => backend.request(method, args),
  (state) => window?.webContents.send("workspace:training-event", state),
  () => {
    if (closeAfterTraining) window?.close();
  },
);
const explore = new Explore((state) => window?.webContents.send("workspace:explore-event", state));

function trusted(event: IpcMainInvokeEvent) {
  if (!window || event.sender !== window.webContents || event.senderFrame !== window.webContents.mainFrame) {
    throw new Error("來源視窗無法驗證。");
  }
}

async function runImport(task: () => Promise<unknown>, rev = ++importRevision) {
  if (rev !== importRevision) return null;
  let opened: { preview?: { id?: string } } | null;
  try { opened = await task() as typeof opened; }
  catch (error) {
    if (rev !== importRevision) return null;
    throw error;
  }
  if (rev !== importRevision) return null;
  activePreviewId = typeof opened?.preview?.id === "string" ? opened.preview.id : null;
  return opened;
}

async function openPath(filename: unknown) {
  const original = localFilename(filename);
  // File system lookups can finish out of order. Preserve the user's selection order.
  const rev = ++importRevision;
  let resolved;
  try { resolved = await realpath(original); }
  catch {
    if (rev !== importRevision) return null;
    throw new Error("找不到指定的本機檔案，請核對路徑。");
  }
  const validated = localFilename(resolved);
  return runImport(() => backend.request("open", { path: validated }), rev);
}

function selection(method: "row" | "predict", position: unknown) {
  if (typeof position !== "number" || !Number.isSafeInteger(position) || position < 1) {
    throw new Error("資料列編號無效。");
  }
  return backend.request(method, { position });
}

const ctx: MainContext = {
  getWindow: () => window,
  backend,
  training,
  explore,
  preferences,
  connections,
  conversations,
  trusted,
  openPath,
  openDialog: (title, defaultPath, extensions) => showOpenDialog(window!, title, defaultPath, extensions),
  confirm: (title, detail, action) => showConfirmDialog(window!, title, detail, action),
  reportDirectory,
};

ipcMain.handle("desktop:menu", (event, menu: unknown, x: unknown, y: unknown) => {
  trusted(event);
  const current = window!;
  if (menu !== "file" && menu !== "edit" && menu !== "view" && menu !== "help") throw new Error("選單無效。");
  const zoom = current.webContents.zoomFactor;
  const [width, height] = current.getContentSize();
  if (typeof x !== "number" || typeof y !== "number" || !Number.isFinite(x) || !Number.isFinite(y)
      || x < 0 || y < 0 || x * zoom >= width || y * zoom >= height) throw new Error("選單位置無效。");
  return new Promise<void>(resolve => desktopMenu(current, menu, {
    theme: theme => savePreferences({ theme }),
    zoom: step => savePreferences({ zoom: step ? Math.min(150, Math.max(80, preferences.current.zoom + step)) : 100 }),
  }).popup({
    window: current, x: Math.round(x * zoom), y: Math.round(y * zoom), callback: resolve,
  }));
});

ipcMain.handle("desktop:preferences", event => {
  trusted(event);
  return { ...preferences.current, theme: nativeTheme.themeSource };
});

ipcMain.handle("desktop:save-preferences", (event, value: unknown) => {
  trusted(event);
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("設定格式無效。");
  return savePreferences(value);
});

ipcMain.handle("desktop:report-folder", async (event, reset: boolean) => {
  trusted(event);
  if (reset === true) return savePreferences({}, "");
  const picked = await dialog.showOpenDialog(window!, { title: "選擇報告儲存位置", properties: ["openDirectory"] });
  if (picked.canceled || !picked.filePaths[0]) return preferences.current;
  return savePreferences({}, await realpath(picked.filePaths[0]));
});

ipcMain.handle("desktop:system-details", async event => {
  trusted(event);
  const local = await backend.request("system_details") as Pick<SystemDetails, "python" | "cpuThreads" | "gpuAvailable" | "gpuReason">;
  const [disk, diagnostics, logs] = await Promise.all([
    statfs(privateRoot).catch(() => null),
    stat(diagnosticsFolder).catch(() => null),
    stat(logsFolder).catch(() => null),
  ]);
  return {
    ...local,
    pythonPath: pythonExecutable(),
    version: app.getVersion(),
    workspace: privateRoot,
    freeBytes: disk ? disk.bavail * disk.bsize : null,
    diagnostics: diagnostics?.isDirectory() ? diagnosticsFolder : null,
    logs: logs?.isDirectory() ? logsFolder : null,
  };
});

ipcMain.handle("desktop:open-preference-folder", async (event, target: unknown) => {
  trusted(event);
  if (target !== "workspace" && target !== "diagnostics" && target !== "logs") throw new Error("資料夾用途無效。");
  const folder = target === "workspace" ? privateRoot : target === "logs" ? logsFolder : diagnosticsFolder;
  if (target === "workspace" || target === "logs") await mkdir(folder, { recursive: true });
  if (await shell.openPath(folder)) throw new Error("無法開啟資料夾。");
});

ipcMain.handle("workspace:info", (event) => {
  trusted(event);
  return backend.request("refresh");
});
ipcMain.handle("workspace:open", async (event) => {
  trusted(event);
  const picked = await ctx.openDialog("開啟資料或文件");
  return picked ? openPath(picked) : null;
});
ipcMain.handle("workspace:drop", (event, filename: unknown) => {
  trusted(event);
  return openPath(filename);
});
ipcMain.handle("workspace:open-local-path", (event, text: unknown) => {
  trusted(event);
  const filename = typeof text === "string" && text.length <= 4096 ? localFileInput(text) : null;
  if (!filename) throw new Error("請貼上一個完整的本機檔案路徑。");
  return openPath(filename);
});

const previewCommands = {
  grid: (id: string, sheet: number, anchor: number) => ({ id, sheet, anchor }),
  image: (id: string, page: number) => ({ id, page }),
  text: (id: string) => ({ id }),
};
for (const kind of ["grid", "image", "text"] as const) {
  ipcMain.handle(`workspace:preview-${kind}`, (event, id: unknown, first = 0, second = 1) => {
    trusted(event);
    if (typeof id !== "string" || !/^[a-f0-9]{32}$/.test(id) || !Number.isSafeInteger(first)
        || !Number.isSafeInteger(second) || first < (kind === "image" ? 1 : 0) || second < 1) {
      throw new Error("預覽位置無效。");
    }
    return backend.request(`preview_${kind}`, previewCommands[kind](id, first, second));
  });
}

ipcMain.handle("workspace:sample", (event) => {
  trusted(event);
  return runImport(() => backend.request("sample"));
});
ipcMain.handle("workspace:row", (event, position: unknown) => {
  trusted(event);
  return selection("row", position);
});
ipcMain.handle("workspace:model-warm", (event, id: unknown) => {
  trusted(event);
  if (typeof id !== "string" || !id || id.length > 180) throw new Error("模型識別碼無效。");
  return backend.request("model_warm", { id }, 660_000);
});
ipcMain.handle("workspace:predict-explanation", (event, token: unknown) => {
  trusted(event);
  if (typeof token !== "string" || !/^[a-f0-9]{32}$/.test(token)) throw new Error("解釋請求無效。");
  return backend.request("predict_explanation", { token }, 300_000);
});
ipcMain.handle("workspace:predict", (event, position: unknown, deferShap?: unknown) => {
  trusted(event);
  if (typeof position !== "number" || !Number.isSafeInteger(position) || position < 1) {
    throw new Error("資料列編號無效。");
  }
  return backend.request("predict", { position, deferShap: deferShap === true }, 300_000);
});
ipcMain.handle("workspace:predict-manual", (event, fields: unknown, options: unknown) => {
  trusted(event);
  if (!fields || typeof fields !== "object" || Array.isArray(fields)) {
    throw new Error("手動輸入欄位格式無效。");
  }
  const entries = Object.entries(fields as Record<string, unknown>);
  if (entries.length > 2048) throw new Error("手動輸入欄位數量超出上限。");
  const cleaned: Record<string, string> = Object.create(null);
  for (const [key, value] of entries) {
    if (!key) throw new Error("欄位名稱無效。");
    if (typeof value !== "string" || value.length > 32767) throw new Error(`欄位 ${key} 的內容無效。`);
    cleaned[key] = value;
  }
  let sourcePosition: number | null = null;
  let standalone = false, deferShap = false;
  if (options !== undefined) {
    if (!options || typeof options !== "object" || Array.isArray(options)) throw new Error("手動預測設定無效。");
    const opts = options as { sourcePosition?: unknown; standalone?: unknown; deferShap?: unknown };
    if (opts.sourcePosition !== undefined && opts.sourcePosition !== null) {
      if (typeof opts.sourcePosition !== "number" || !Number.isSafeInteger(opts.sourcePosition) || opts.sourcePosition < 1) {
        throw new Error("手動草稿來源列號無效。");
      }
      sourcePosition = opts.sourcePosition;
    }
    standalone = opts.standalone === true;
    deferShap = opts.deferShap === true;
  }
  return backend.request("predict_manual", { fields: cleaned, sourcePosition, standalone, deferShap }, 300_000);
});
ipcMain.handle("workspace:predict-check-compatibility", (event) => {
  trusted(event);
  return backend.request("predict_check_compatibility", {}, 60_000);
});
ipcMain.handle("workspace:predict-batch", (event, jobId: unknown) => {
  trusted(event);
  const safeJobId = typeof jobId === "string" && jobId.length <= 64 ? jobId : undefined;
  return backend.request("predict_batch", safeJobId ? { jobId: safeJobId } : {}, 900_000);
});
ipcMain.handle("workspace:predict-batch-cancel", (event) => {
  trusted(event);
  return backend.request("predict_batch_cancel", {});
});
ipcMain.handle("workspace:export-batch-prediction", async (event) => {
  trusted(event);
  const folder = await reportDirectory();
  const picked = await dialog.showSaveDialog(window!, {
    title: "匯出多筆預測結果",
    defaultPath: folder ? path.join(folder, "ESUR-預測結果.csv") : "ESUR-預測結果.csv",
    filters: [{ name: "CSV 檔案", extensions: ["csv"] }],
  });
  if (picked.canceled || !picked.filePath) return null;
  const outputPath = picked.filePath.toLowerCase().endsWith(".csv") ? picked.filePath : `${picked.filePath}.csv`;
  return backend.request("export_batch_prediction", { path: outputPath }, 120_000);
});
ipcMain.handle("workspace:model", (event, id: unknown) => {
  trusted(event);
  if (typeof id !== "string" || !id || id.length > 180) throw new Error("模型識別碼無效。");
  return backend.request("model", { id });
});
ipcMain.handle("workspace:model-details", (event, id: unknown) => {
  trusted(event);
  if (typeof id !== "string" || !id || id.length > 180) throw new Error("模型識別碼無效。");
  return backend.request("model_details", { id });
});
ipcMain.handle("workspace:model-check-env", (event, id: unknown) => {
  trusted(event);
  if (typeof id !== "string" || !id || id.length > 180) throw new Error("模型識別碼無效。");
  return backend.request("model_check_env", { id });
});
ipcMain.handle("workspace:model-unload", (event, id: unknown) => {
  trusted(event);
  if (typeof id !== "string" || !id || id.length > 180) throw new Error("模型識別碼無效。");
  return backend.request("model_unload", { id });
});
ipcMain.handle("workspace:model-set-context", async (event, id: unknown, clear?: unknown) => {
  trusted(event);
  if (typeof id !== "string" || !id || id.length > 180) throw new Error("模型識別碼無效。");
  if (clear === true) {
    return backend.request("model_set_context", { id, path: null }, 60_000);
  }
  if (!window) throw new Error("請在工作台視窗中選擇推論上下文資料夾。");
  const picked = await dialog.showOpenDialog(window, {
    title: "選擇本機推論上下文資料夾", properties: ["openDirectory"],
  });
  if (picked.canceled || !picked.filePaths[0]) return null;
  return backend.request("model_set_context", { id, path: await realpath(picked.filePaths[0]) }, 60_000);
});
ipcMain.handle("workspace:delete-model", async (event, id: unknown) => {
  trusted(event);
  if (typeof id !== "string" || !id || id.length > 180) throw new Error("模型識別碼無效。");
  if (id === "demo") throw new Error("內建人工示範模型無法刪除。");
  const current = await backend.request("info") as { models: Array<{ id: string; name: string }> };
  const target = current.models.find(item => item.id === id);
  if (!target) throw new Error("找不到指定的本機模型。");
  const detail = target.id.startsWith("autonomous-")
    ? `確定要刪除「${target.name}」嗎？此操作會一併移除該次 AI 自主訓練的模型套件與紀錄，且無法復原。`
    : `確定要刪除「${target.name}」嗎？此操作會從本機工作區永久移除該模型套件，且無法復原。`;
  if (!await ctx.confirm("刪除本機模型", detail, "刪除模型")) return null;
  return backend.request("delete_model", { id });
});
const modelFilters = [{ name: "ESUR 模型套件", extensions: ["esurmodel"] }];
ipcMain.handle("workspace:compose-flow", (event, graph: unknown, save: unknown) => {
  trusted(event);
  if (!graph || typeof graph !== "object" || JSON.stringify(graph).length > 100_000) throw new Error("流程格式或大小無效。");
  return backend.request("compose_flow", { graph, save: save === true }, 900_000);
});
ipcMain.handle("workspace:import-model", async (event, folder?: unknown) => {
  trusted(event);
  if (!window) throw new Error("請使用空白工作台匯入模型。");
  const picked = await dialog.showOpenDialog(window, folder === true ? {
    title: "選擇模型套件資料夾", properties: ["openDirectory"],
  } : {
    title: "匯入 ESUR 模型", properties: ["openFile"], filters: modelFilters,
  });
  if (picked.canceled || !picked.filePaths[0]) return null;
  const source = folder === true ? picked.filePaths[0] : localFilename(picked.filePaths[0], ["esurmodel"]);
  return backend.request(folder === true ? "import_model" : "preview_archive", { path: source }, 900_000);
});
ipcMain.handle("workspace:confirm-archive", (event, token: unknown) => {
  trusted(event);
  if (typeof token !== "string" || !token) throw new Error("請重新預覽模型。");
  return backend.request("confirm_archive", {token}, 900_000);
});
ipcMain.handle("workspace:development-file", async event => {
  trusted(event);
  const picked = await dialog.showOpenDialog(window!, {title:"選擇有標籤的開發或校正資料", properties:["openFile"],
    filters:[{name:"開發資料",extensions:["csv","xlsx"]}]});
  if (picked.canceled || !picked.filePaths[0]) return null;
  return backend.request("calibration_file", {path:localFilename(picked.filePaths[0],["csv","xlsx"])},120_000);
});
ipcMain.handle("workspace:calibration", (event, params: unknown) => {
  trusted(event);
  if (!params || typeof params !== "object" || JSON.stringify(params).length > 50000) throw new Error("門檻設定無效。");
  return backend.request("calibration", params as Record<string,unknown>,900_000);
});
ipcMain.handle("workspace:export-model", async (event, id: unknown, name: unknown) => {
  trusted(event);
  if (!window || typeof id !== "string" || !id || id.length > 180 || typeof name !== "string") {
    throw new Error("模型識別碼無效。");
  }
  const stem = name.replace(/[^\p{L}\p{N} _.-]/gu, "_").trim().slice(0, 100);
  const picked = await dialog.showSaveDialog(window, {
    title: "匯出 ESUR 模型（不含推論上下文）", filters: modelFilters,
    defaultPath: `ESUR-${stem || "model"}.esurmodel`,
  });
  if (picked.canceled || !picked.filePath) return null;
  const target = localFilename(picked.filePath, ["esurmodel"]);
  return backend.request("export_model", { id, path: target }, 900_000);
});
ipcMain.handle("workspace:school-explanation", (event) => {
  trusted(event);
  return backend.request("school_explanation");
});

registerCleaningIpc(ctx);
registerManualIpc({ ...ctx, setActivePreviewId: id => { activePreviewId = id; } });
registerTrainingIpc(ctx);
registerAssistantIpc(ctx);

app.setPath("userData", path.join(privateRoot, "electron-profile"));
if (offlineRelease) app.commandLine.appendSwitch("disable-background-networking");
app.enableSandbox();
app.whenReady().then(() => {
  if (offlineRelease) session.defaultSession.webRequest.onBeforeRequest(
    { urls: ["http://*/*", "https://*/*", "ws://*/*", "wss://*/*"] }, (_details, callback) => callback({ cancel: true }),
  );
  const { x: workX, y: workY, width, height } = screen.getPrimaryDisplay().workArea;
  const mica = process.platform === "win32" && Number(release().split(".")[2]) >= 22621;
  if (preferences.loaded) nativeTheme.themeSource = preferences.current.theme;
  else restoreAppearance();
  const initialZoom = preferences.current.zoom / 100;
  const overlay = () => ({ color: "#00000000", symbolColor: darkAppearance() ? "#e5e5e5" : "#303840", height: 36 });
  Menu.setApplicationMenu(null);
  const winWidth = Math.min(1500, width);
  const winHeight = Math.min(960, height);
  window = new BrowserWindow({
    x: workX + Math.max(0, Math.floor((width - winWidth) / 2)),
    y: workY + Math.max(0, Math.floor((height - winHeight) / 2)),
    width: winWidth,
    height: winHeight,
    minWidth: 880,
    minHeight: 640,
    titleBarStyle: "hidden",
    titleBarOverlay: overlay(),
    backgroundColor: mica ? "#00000000" : darkAppearance() ? "#202124" : "#eef2f7",
    backgroundMaterial: mica ? "mica" : "none",
    title: offlineRelease ? "ESUR 工作台 · 離線研究版" : "ESUR 工作台",
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      zoomFactor: initialZoom,
    },
  });
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.once("did-finish-load", () => {
    window?.webContents.setZoomFactor(preferences.current.zoom / 100);
  });
  nativeTheme.on("updated", () => {
    if (!window) return;
    window.setTitleBarOverlay(overlay());
    window.webContents.send("desktop:appearance", darkAppearance());
  });
  window.webContents.on("will-navigate", (event) => event.preventDefault());
  window.webContents.on("render-process-gone", () => backend.stop());
  window.on("close", (event) => {
    if (!training.attachedTraining) return;
    event.preventDefault();
    if (closePrompt || closeAfterTraining) return;
    closePrompt = true;
    void ctx.confirm("訓練仍在進行", "可保留工作台，或等待訓練停止後關閉。", "停止並關閉")
      .then(async chosen => {
        if (!chosen) return;
        closeAfterTraining = true;
        if (training.active) await training.cancel();
        else window?.close();
      })
      .catch(() => { closeAfterTraining = false; })
      .finally(() => { closePrompt = false; });
  });
  window.on("closed", () => { window = null; });
  window.once("ready-to-show", () => {
    if (!window) return;
    window.webContents.setZoomFactor(preferences.current.zoom / 100);
    if (process.env.ESUR_ELECTRON_TEST !== "1") window.show();
  });
  const query: Record<string, string> = {
    backdrop: mica ? "mica" : "solid",
    appearance: darkAppearance() ? "dark" : "light",
    chatFont: String(preferences.current.chatFont),
  };
  for (const key of ["nav", "assistant", "preview"] as const) {
    const saved = preferences.current.widths[key];
    if (typeof saved === "number") query[`w_${key}`] = String(saved);
  }
  return window.loadFile(path.join(desktopRoot, "dist/index.html"), { query });
}).catch(() => {
  dialog.showErrorBox("ESUR 工作台", "介面載入失敗。請先建置 Electron 介面。");
  app.quit();
});

app.on("window-all-closed", () => app.quit());
app.on("will-quit", () => {
  conversationStore?.close();
  backend.stop();
});
