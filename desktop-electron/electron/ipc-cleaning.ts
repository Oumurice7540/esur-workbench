import { dialog, ipcMain } from "electron";
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { realpath } from "node:fs/promises";
import path from "node:path";
import { privateRoot } from "./local-python";
import { localFilename, type MainContext } from "./ipc-helpers";

const cleaningEncodings = new Set(["latin1", "utf-8-sig", "cp950"]);

function newCleaningFolderName() {
  const now = new Date();
  const pad = (value: number) => String(value).padStart(2, "0");
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
  return `cleaned-${stamp}-${randomUUID().replaceAll("-", "").slice(0, 6)}`;
}

function validateCleaningFolderName(value: unknown) {
  if (typeof value !== "string") throw new Error("輸出資料夾名稱無效。");
  const trimmed = value.trim();
  if (!trimmed || trimmed.length > 120 || trimmed === "." || trimmed === ".." || /[\\/<>:"|?*\x00-\x1f]/.test(trimmed)) {
    throw new Error("請輸入有效的本機輸出資料夾名稱（不可含路徑分隔字元）。");
  }
  return trimmed;
}

function validateCleaningOptions(encoding: unknown, headerRecord: unknown) {
  if (typeof encoding !== "string" || !cleaningEncodings.has(encoding) || (headerRecord !== 1 && headerRecord !== 2)) {
    throw new Error("請選擇支援的編碼與表頭列。");
  }
  return { encoding, headerRecord };
}

export function registerCleaningIpc(ctx: MainContext) {
  let cleaningSourcePath: string | null = null;
  let cleaningParentDir: string = privateRoot;
  let cleaningFolderName: string = newCleaningFolderName();
  let lastCleanedPreparedPath: string | null = null;

  ipcMain.handle("workspace:cleaning-default", (event) => {
    ctx.trusted(event);
    return {
      destination: path.join(cleaningParentDir, cleaningFolderName),
      folderName: cleaningFolderName,
    };
  });

  ipcMain.handle("workspace:cleaning-choose-source", async (event) => {
    ctx.trusted(event);
    const picked = await ctx.openDialog("選擇原始 CSV", undefined, ["csv"]);
    if (!picked) return null;
    let resolved: string;
    try { resolved = await realpath(picked); }
    catch { throw new Error("找不到指定的原始 CSV，請核對路徑。"); }
    cleaningSourcePath = localFilename(resolved, ["csv"]);
    lastCleanedPreparedPath = null;
    return {
      name: path.basename(cleaningSourcePath),
      destination: path.join(cleaningParentDir, cleaningFolderName),
      folderName: cleaningFolderName,
    };
  });

  ipcMain.handle("workspace:cleaning-choose-destination", async (event) => {
    ctx.trusted(event);
    const picked = await dialog.showOpenDialog(ctx.getWindow()!, {
      title: "選擇本機輸出父資料夾",
      defaultPath: cleaningParentDir,
      properties: ["openDirectory", "createDirectory"],
    });
    if (picked.canceled || picked.filePaths.length !== 1) return null;
    const chosen = picked.filePaths[0];
    if (!path.isAbsolute(chosen) || chosen.startsWith("\\\\") || chosen.startsWith("//")) {
      throw new Error("請選擇本機輸出資料夾。");
    }
    cleaningParentDir = chosen;
    cleaningFolderName = newCleaningFolderName();
    return {
      destination: path.join(cleaningParentDir, cleaningFolderName),
      folderName: cleaningFolderName,
    };
  });

  ipcMain.handle("workspace:cleaning-preview", (event, encoding: unknown, headerRecord: unknown) => {
    ctx.trusted(event);
    if (!cleaningSourcePath) throw new Error("請先選擇原始 CSV。");
    const opts = validateCleaningOptions(encoding, headerRecord);
    return ctx.backend.request("cleaning_preview", {
      source: cleaningSourcePath,
      encoding: opts.encoding,
      headerRecord: opts.headerRecord,
    });
  });

  ipcMain.handle("workspace:cleaning-export", async (event, encoding: unknown, headerRecord: unknown, folderName?: unknown) => {
    ctx.trusted(event);
    if (!cleaningSourcePath) throw new Error("請先選擇原始 CSV。");
    const opts = validateCleaningOptions(encoding, headerRecord);
    const targetFolder = folderName === undefined ? cleaningFolderName : validateCleaningFolderName(folderName);
    const destination = path.join(cleaningParentDir, targetFolder);
    const exported = await ctx.backend.request("cleaning_export", {
      source: cleaningSourcePath,
      encoding: opts.encoding,
      headerRecord: opts.headerRecord,
      destination,
    }) as {
      report: unknown;
      outputDir: string;
      preparedName: string;
      files: string[];
      canLoadDevelopment: boolean;
    };
    lastCleanedPreparedPath = exported.canLoadDevelopment ? path.join(exported.outputDir, "prepared.csv") : null;
    cleaningFolderName = newCleaningFolderName();
    return {
      ...exported,
      nextDestination: path.join(cleaningParentDir, cleaningFolderName),
      nextFolderName: cleaningFolderName,
    };
  });

  ipcMain.handle("workspace:cleaning-load-training", (event) => {
    ctx.trusted(event);
    const preparedPath = lastCleanedPreparedPath;
    if (!preparedPath || !existsSync(preparedPath)) {
      throw new Error("請先完成資料清洗匯出，並確認有保留候選紀錄（prepared.csv）。");
    }
    return ctx.training.select(async () => ({
      path: preparedPath,
      name: `${path.basename(path.dirname(preparedPath))} / prepared.csv`,
      mode: "prepared",
    }));
  });
}
