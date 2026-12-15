import { app, ipcMain, shell } from "electron";
import { existsSync } from "node:fs";
import { mkdir, unlink } from "node:fs/promises";
import path from "node:path";
import type { TrainingGoal } from "../shared/api";
import { iterationWorker, privateRoot, pythonExecutable, repo, startAutonomousWorker } from "./local-python";
import { autonomousId, trainingExtensions, type MainContext } from "./ipc-helpers";

async function launchAutonomous(id: string) {
  const worker = startAutonomousWorker(id);
  await new Promise<void>((resolve, reject) => {
    worker.once("spawn", resolve);
    worker.once("error", reject);
  });
  worker.unref();
}

export function registerTrainingIpc(ctx: MainContext) {
  let autonomousRequestPending = false;

  async function startConfirmedAutonomous(ref: unknown, chat?: string) {
    if (typeof ref !== "string" || !/^training_draft_[a-f0-9]{12}$/.test(ref)) throw new Error("自主訓練草案代號無效。");
    if (autonomousRequestPending) throw new Error("自主訓練正在等待確認。");
    autonomousRequestPending = true;
    try {
      const draft = await ctx.backend.request("autonomous_draft", { ref, chat }) as {
        mapping: { label: string; group: string };
        budget: { candidates: number; minutes: number; requests: number; min_recall: number | null };
        model: string;
        exclude: string[];
        goal: TrainingGoal;
        planner_mode: "local" | "hybrid" | "cloud";
        parent_id?: string;
      };
      const { budget, mapping } = draft;
      const detail = [
        `結果欄 ${mapping.label} · 分組欄 ${mapping.group}`,
        ...(draft.exclude.length ? [`另排除的欄位 ${draft.exclude.join("、")}`] : []),
        `本機 CPU · 最多 ${budget.candidates} 個候選、${3 * budget.candidates + 2} 次擬合、${budget.minutes} 分鐘`,
        draft.planner_mode === "local" ? "固定本機規劃 · 雲端請求 0 次"
          : `高科 iAI ${draft.model} · 最多 ${budget.requests} 次規劃請求${draft.planner_mode === "hybrid" ? " · 失聯後接本機規劃" : ""}`,
        ...(draft.parent_id ? [`沿用任務 ${draft.parent_id} 的資料快照`] : []),
        `開發 OOF 目標 最大化 ${draft.goal.objective.toUpperCase()}${draft.goal.target === null ? "" : ` · 達標 ${draft.goal.target}`}`,
        ...(draft.goal.max_f1_drop === null ? [] : [`相對基準最佳 F1 最多下降 ${draft.goal.max_f1_drop}`]),
        ...(budget.min_recall === null ? [] : [`最低 Recall ${budget.min_recall}`]),
        "先跑兩個固定基準，再依開發結果繼續。保留集於選定方案後才評估。",
      ].join("\n");
      if (!await ctx.confirm("啟動自主訓練", detail, "開始訓練")) return null;
      const job = await ctx.backend.request("autonomous_start", { ref, chat }, 240_000) as { id: string };
      if (chat) ctx.conversations().linkRun(chat, job.id);
      await launchAutonomous(job.id);
      return job;
    } finally {
      autonomousRequestPending = false;
    }
  }

  ipcMain.handle("workspace:training-choose", (event, mode: unknown = "prepared") => {
    ctx.trusted(event);
    if (mode !== "prepared") throw new Error("請匯入已備妥特徵的開發資料。");
    return ctx.training.select(async () => {
      const picked = await ctx.openDialog("選擇已備妥特徵的開發資料", undefined, trainingExtensions);
      return picked ? { path: picked, name: path.basename(picked), mode } : null;
    });
  });

  ipcMain.handle("workspace:training-sample", (event) => {
    ctx.trusted(event);
    return ctx.training.select(async () => {
      const generated = await ctx.backend.request("training_generate") as { path: string; name: string };
      return { ...generated, mode: "synthetic" };
    });
  });

  ipcMain.handle("workspace:training-inspect", (event, mapping: unknown) => {
    ctx.trusted(event);
    return ctx.training.inspect(mapping);
  });

  ipcMain.handle("workspace:training-start", (event, features: unknown, device: unknown) => {
    ctx.trusted(event);
    if (device !== "cpu" && device !== "gpu") throw new Error("訓練裝置無效。");
    return ctx.training.start(features, device, detail => ctx.confirm("開始 CatBoost 訓練", detail, "開始訓練"));
  });

  ipcMain.handle("workspace:iteration-start", (event, engine: unknown, device: unknown, budget: unknown, features: unknown, types: unknown, rounds: unknown, minutes: unknown) => {
    ctx.trusted(event);
    if (device !== "cpu" && device !== "gpu") throw new Error("訓練裝置無效。");
    return ctx.training.startIteration(engine, device, budget, features, types, detail => ctx.confirm("開始自動迭代", detail, "開始自動迭代"), rounds, minutes);
  });

  ipcMain.handle("workspace:iteration-resume", event => {
    ctx.trusted(event);
    return ctx.training.resumeIteration(detail => ctx.confirm("續跑自動迭代", detail, "續跑"));
  });

  ipcMain.handle("workspace:iteration-login-startup", async (event, enabled: unknown) => {
    ctx.trusted(event);
    if (process.platform !== "win32" || process.env.ESUR_ELECTRON_TEST === "1") return null;
    const folder = path.join(app.getPath("appData"), "Microsoft", "Windows", "Start Menu", "Programs", "Startup");
    const shortcut = path.join(folder, "ESUR 空白工作台背景迭代.lnk");
    if (enabled === undefined) return existsSync(shortcut);
    if (typeof enabled !== "boolean") throw new Error("登入續跑設定無效。");
    if (enabled) {
      const python = path.join(path.dirname(pythonExecutable()), "pythonw.exe");
      if (!existsSync(python)) throw new Error("找不到本機 Python 的無視窗執行檔。");
      await mkdir(folder, { recursive: true });
      if (!shell.writeShortcutLink(shortcut, "create", {
        target: python, args: `"${iterationWorker}" "${privateRoot}"`, cwd: repo, description: "ESUR 已授權的背景迭代",
      })) throw new Error("無法建立 Windows 登入啟動捷徑。");
    } else {
      try { await unlink(shortcut); }
      catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
    }
    return existsSync(shortcut);
  });

  ipcMain.handle("workspace:training-cancel", async (event) => {
    ctx.trusted(event);
    const runId = ctx.training.status.id;
    if (ctx.training.active && ctx.training.status.status === "running"
      && await ctx.confirm("停止訓練", "已完成的檢查點會保留。", "停止訓練")
      && ctx.training.status.id === runId) {
      return ctx.training.cancel();
    }
    return ctx.training.status;
  });

  ipcMain.handle("workspace:training-status", (event) => {
    ctx.trusted(event);
    return ctx.training.status;
  });

  ipcMain.handle("workspace:explore-info", (event) => {
    ctx.trusted(event);
    return ctx.backend.request("explore_info");
  });

  ipcMain.handle("workspace:explore-status", (event) => {
    ctx.trusted(event);
    return ctx.explore.status;
  });

  ipcMain.handle("workspace:explore-start", (event) => {
    ctx.trusted(event);
    throw new Error("請透過 AI 助理建立自主訓練任務。");
  });

  ipcMain.handle("workspace:explore-pause", (event) => {
    ctx.trusted(event);
    return ctx.explore.pause();
  });

  ipcMain.handle("workspace:explore-resume", (event) => {
    ctx.trusted(event);
    return ctx.explore.resume(detail => ctx.confirm("續跑 AI 自主訓練", detail, "續跑"));
  });

  ipcMain.handle("workspace:report-catalog", (event) => {
    ctx.trusted(event);
    return ctx.backend.request("report_catalog");
  });

  ipcMain.handle("workspace:autonomous-start", (event, ref: unknown, conversation?: unknown) => {
    ctx.trusted(event);
    const chat = conversation === undefined ? undefined : ctx.conversations().require(conversation).id;
    return startConfirmedAutonomous(ref, chat);
  });

  ipcMain.handle("workspace:autonomous-branch", (event, id: unknown) => {
    ctx.trusted(event);
    return ctx.backend.request("autonomous_branch", { id: autonomousId(id) });
  });

  ipcMain.handle("workspace:autonomous-wizard", (event, parent: unknown, settings: unknown) => {
    ctx.trusted(event);
    const parent_id = parent === "" ? "" : autonomousId(parent);
    return ctx.backend.request("autonomous_wizard_prepare", {
      parent_id, settings, ...(parent_id ? {} : { path: ctx.training.goalSource() }),
    }, 140_000);
  });

  ipcMain.handle("workspace:autonomous-control", async (event, rawId: unknown, action: unknown, conversation?: unknown) => {
    ctx.trusted(event);
    const id = autonomousId(rawId);
    if (conversation !== undefined && !ctx.conversations().runs(ctx.conversations().require(conversation).id).includes(id)) {
      throw new Error("這項訓練未連結到目前對話。");
    }
    if (action !== "pause" && action !== "resume") throw new Error("未知的自主訓練操作。");
    if (autonomousRequestPending) throw new Error("自主訓練正在等待確認。");
    autonomousRequestPending = true;
    try {
      const title = action === "pause" ? "暫停自主訓練" : "續跑自主訓練";
      const detail = action === "pause" ? "目前擬合結束後，在安全點保留狀態。" : "沿用原資料、候選、檢查點與剩餘預算。";
      if (!await ctx.confirm(title, `任務 ${id}\n${detail}`, title)) return false;
      await ctx.backend.request("autonomous_change", { id, action });
      if (action === "resume") await launchAutonomous(id);
      return true;
    } finally {
      autonomousRequestPending = false;
    }
  });

  ipcMain.handle("workspace:conversation-training", (event, rawId: unknown) => {
    ctx.trusted(event);
    const runs = ctx.conversations().runs(ctx.conversations().require(rawId).id);
    return runs.length ? ctx.backend.request("autonomous_goals", { linkedRuns: runs }) : [];
  });

  ipcMain.handle("workspace:autonomous-goals", event => {
    ctx.trusted(event);
    return ctx.backend.request("autonomous_goals");
  });

  ipcMain.handle("workspace:autonomous-review", (event, rawId: unknown, left: unknown, right: unknown) => {
    ctx.trusted(event);
    for (const ref of [left, right]) {
      if (typeof ref !== "string" || (ref && !/^candidate-[a-f0-9]{16}$/.test(ref))) throw new Error("候選代號無效。");
    }
    return ctx.backend.request("autonomous_review", { id: autonomousId(rawId), left, right }, 180_000);
  });

  ipcMain.handle("workspace:autonomous-bundle", async (event, rawId: unknown) => {
    ctx.trusted(event);
    const folder = await ctx.backend.request("autonomous_bundle", { id: autonomousId(rawId) }) as string;
    const error = await shell.openPath(folder);
    if (error) throw new Error("無法開啟模型套件資料夾。");
  });
}
