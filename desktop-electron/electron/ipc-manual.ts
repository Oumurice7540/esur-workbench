import { dialog, ipcMain } from "electron";
import { realpath } from "node:fs/promises";
import path from "node:path";
import { localFilename, trainingExtensions, type MainContext } from "./ipc-helpers";

const allowedEncodings = new Set(["utf-8-sig", "cp950", "latin1"]);

export interface ManualContext extends MainContext {
  setActivePreviewId(id: string | null): void;
}

export function registerManualIpc(ctx: ManualContext) {
  let manualSourcePath: string | null = null;
  let manualCleanDestParent: string | null = null;

  async function inspectCurrent(encoding?: unknown, headerRow?: unknown) {
    if (!manualSourcePath) throw new Error("請先選擇訓練資料檔案。");
    const params: Record<string, unknown> = { path: manualSourcePath };
    if (encoding !== undefined) {
      if (typeof encoding !== "string" || !allowedEncodings.has(encoding)) {
        throw new Error("不支援的檔案編碼。");
      }
      params.encoding = encoding;
    }
    if (headerRow !== undefined && headerRow !== null) {
      if (headerRow !== 1 && headerRow !== 2) throw new Error("表頭列只支援第 1 列或第 2 列。");
      params.headerRow = headerRow;
    }
    const result = await ctx.backend.request("manual_inspect", params, 120_000) as {
      preview?: { id?: string };
    };
    ctx.setActivePreviewId(typeof result?.preview?.id === "string" ? result.preview.id : null);
    return result;
  }

  ipcMain.handle("workspace:manual-choose", async (event) => {
    ctx.trusted(event);
    const picked = await ctx.openDialog("匯入訓練資料（CSV／Excel）", undefined, trainingExtensions);
    if (!picked) return null;
    let resolved: string;
    try { resolved = await realpath(picked); }
    catch { throw new Error("找不到指定的本機檔案，請核對路徑。"); }
    manualSourcePath = localFilename(resolved, trainingExtensions);
    return inspectCurrent();
  });

  ipcMain.handle("workspace:manual-inspect", async (event, encoding: unknown, headerRow: unknown) => {
    ctx.trusted(event);
    return inspectCurrent(encoding, headerRow);
  });

  ipcMain.handle("workspace:manual-clean-choose-destination", async (event) => {
    ctx.trusted(event);
    const picked = await dialog.showOpenDialog(ctx.getWindow()!, {
      title: "選擇清洗結果儲存資料夾",
      defaultPath: manualCleanDestParent ?? undefined,
      properties: ["openDirectory", "createDirectory"],
    });
    if (picked.canceled || picked.filePaths.length !== 1) return null;
    const chosen = picked.filePaths[0];
    if (!path.isAbsolute(chosen) || chosen.startsWith("\\\\") || chosen.startsWith("//")) {
      throw new Error("請選擇本機資料夾。");
    }
    manualCleanDestParent = chosen;
    return chosen;
  });

  ipcMain.handle("workspace:manual-clean-preview", (event, encoding: unknown, headerRow: unknown) => {
    ctx.trusted(event);
    if (!manualSourcePath) throw new Error("請先匯入訓練資料。");
    if (typeof encoding !== "string" || !allowedEncodings.has(encoding) || (headerRow !== 1 && headerRow !== 2)) {
      throw new Error("請選擇支援的編碼與表頭列。");
    }
    return ctx.backend.request("manual_clean_preview", { encoding, headerRow }, 180_000);
  });

  ipcMain.handle("workspace:manual-clean-apply", (event, options: unknown) => {
    ctx.trusted(event);
    if (!manualSourcePath) throw new Error("請先匯入訓練資料。");
    if (!options || typeof options !== "object" || Array.isArray(options)) {
      throw new Error("資料清洗參數無效。");
    }
    const opts = options as Record<string, unknown>;
    const mode = opts.mode;
    if (mode !== "emergency" && mode !== "prepared") throw new Error("清洗模式無效。");
    const payload: Record<string, unknown> = { mode };
    if (opts.encoding !== undefined) {
      if (typeof opts.encoding !== "string" || !allowedEncodings.has(opts.encoding)) {
        throw new Error("不支援的檔案編碼。");
      }
      payload.encoding = opts.encoding;
    }
    if (opts.headerRow !== undefined) {
      if (opts.headerRow !== 1 && opts.headerRow !== 2) throw new Error("表頭列只支援第 1 列或第 2 列。");
      payload.headerRow = opts.headerRow;
    }
    if (opts.mapping !== undefined) payload.mapping = opts.mapping;
    if (typeof opts.destination === "string" && opts.destination.trim()) {
      if (!path.isAbsolute(opts.destination) || opts.destination.startsWith("\\\\") || opts.destination.startsWith("//")) {
        throw new Error("請選擇有效的本機輸出資料夾。");
      }
      payload.destination = opts.destination;
    }
    return ctx.backend.request("manual_clean_apply", payload, 180_000);
  });

  ipcMain.handle("workspace:manual-split", (event, holdoutRatio: unknown, seed: unknown) => {
    ctx.trusted(event);
    if (typeof holdoutRatio !== "number" || !Number.isFinite(holdoutRatio)) {
      throw new Error("保留集比例格式無效。");
    }
    if (typeof seed !== "number" || !Number.isSafeInteger(seed)) {
      throw new Error("亂數種子須為整數。");
    }
    return ctx.backend.request("manual_split", { holdoutRatio, seed }, 120_000);
  });

  ipcMain.handle("workspace:manual-train", (event, config: unknown) => {
    ctx.trusted(event);
    if (!config || typeof config !== "object" || Array.isArray(config)) {
      throw new Error("訓練設定格式無效。");
    }
    return ctx.backend.request("manual_train", config as Record<string, unknown>, 300_000);
  });

  ipcMain.handle("workspace:manual-save", (event, name: unknown, activate = true) => {
    ctx.trusted(event);
    if (typeof name !== "string" || !name.trim() || name.trim().length > 80) {
      throw new Error("請輸入 1 到 80 字的模型名稱。");
    }
    return ctx.backend.request("manual_save", { name: name.trim(), activate: activate === true }, 120_000);
  });
}
