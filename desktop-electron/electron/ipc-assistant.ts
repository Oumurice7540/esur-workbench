import { dialog, ipcMain, shell } from "electron";
import { randomUUID } from "node:crypto";
import { copyFile, open as openFile, realpath } from "node:fs/promises";
import path from "node:path";
import { MAX_ASSISTANT_IMAGE_BYTES, type DeepAssistantResponse } from "../shared/api";
import { localFileInput, previewExtensions } from "../shared/local-file-input";
import type { ConversationExchange } from "./conversations";
import { assistantModel, localFilename, pickerFolder, type MainContext } from "./ipc-helpers";
import { exportReplyPdf } from "./reply-pdf";

const imageTypes: Record<string, string> = { png: "png", jpg: "jpeg", jpeg: "jpeg", webp: "webp" };
const inlinePathPattern = /(?:"([A-Za-z]:[\\/][^"\r\n]+?\.(?:csv|xlsx))"|'([A-Za-z]:[\\/][^'\r\n]+?\.(?:csv|xlsx))'|(file:\/\/\/[A-Za-z]:[^\s"'<>]+?\.(?:csv|xlsx))|([A-Za-z]:[\\/][^\s"'<>]+?\.(?:csv|xlsx)))/gi;

export function registerAssistantIpc(ctx: MainContext) {
  let attachment: { token: string; path: string } | null = null;
  let conversationStartup = true;
  let continuation: { token: string; chat: string; exchange: ConversationExchange } | undefined;
  let analysisPending = false;

  async function conversationReply(chat: string, reply: Promise<unknown>) {
    const { exchange, ...result } = await reply as DeepAssistantResponse & { exchange?: ConversationExchange };
    if ("action" in result || !exchange) return result;
    const token = randomUUID();
    continuation = { token, chat, exchange };
    return { ...result, continuationToken: token };
  }

  function deepContext(page: unknown) {
    if (typeof page !== "string" || !["predict", "train", "models"].includes(page)) {
      throw new Error("助理頁面狀態無效。");
    }
    const state = ctx.explore.status;
    return {
      page,
      training: ctx.training.assistantIteration,
      exploration: {
        id: state.id, phase: state.phase, seed: state.seed, resumable: state.resumable,
        maxRounds: state.maxRounds, maxMinutes: state.maxMinutes, maxCloudRequests: state.maxCloudRequests,
        budgetUsed: state.budgetUsed,
        rounds: state.rounds.map(round => ({
          round: round.round, status: round.status, metrics: { pooled: { all: round.metrics?.pooled?.all } },
        })),
      },
    };
  }

  ipcMain.handle("desktop:model-connection", event => {
    ctx.trusted(event);
    return ctx.connections.status();
  });

  ipcMain.handle("desktop:save-model-connection", (event, value: unknown) => {
    ctx.trusted(event);
    return ctx.connections.save(value);
  });

  ipcMain.handle("desktop:test-model-connection", event => {
    ctx.trusted(event);
    return ctx.backend.request("connected_model_chat", { profile: ctx.connections.request(), probe: true }, 60_000);
  });

  ipcMain.handle("desktop:connected-model-chat", (event, text: unknown) => {
    ctx.trusted(event);
    if (typeof text !== "string" || !text.trim() || text.length > 4000) throw new Error("請輸入有效的文字訊息。");
    return ctx.backend.request("connected_model_chat", { profile: ctx.connections.request(), text }, 60_000);
  });

  ipcMain.handle("workspace:assistant-models", event => {
    ctx.trusted(event);
    return ctx.backend.request("assistant_models");
  });

  ipcMain.handle("workspace:assistant-training-analysis", (event, model: unknown) => {
    ctx.trusted(event);
    return ctx.backend.request("assistant_training_analysis", {
      model: assistantModel(model), training_iteration: ctx.training.assistantIteration,
    });
  });

  ipcMain.handle("workspace:export-reply-pdf", async (event, markup: unknown) => {
    ctx.trusted(event);
    if (typeof markup !== "string" || !markup.trim() || markup.length > 750_000) {
      throw new Error("這則回覆沒有可匯出的內容，或內容過長。");
    }
    return exportReplyPdf(ctx.getWindow()!, markup, await ctx.reportDirectory());
  });

  ipcMain.handle("workspace:assistant-image", (event, text: unknown, model: unknown, image: unknown) => {
    ctx.trusted(event);
    if (typeof text !== "string" || text.length > 4000 || localFileInput(text)) throw new Error("請輸入圖片問題。");
    if (typeof image !== "string" || image.length > Math.ceil(MAX_ASSISTANT_IMAGE_BYTES / 3) * 4 + 40) {
      throw new Error("圖片不得超過 8 MB。");
    }
    return ctx.backend.request("assistant_image", { text, model: assistantModel(model), image });
  });

  ipcMain.handle("workspace:assistant-pick-attachment", async event => {
    ctx.trusted(event);
    const picked = await ctx.openDialog("加入對話附件", undefined, [...previewExtensions, ...Object.keys(imageTypes)]);
    if (!picked) return null;
    const name = path.basename(picked);
    const type = imageTypes[path.extname(picked).slice(1).toLowerCase()];
    if (type) {
      const source = await openFile(localFilename(await realpath(picked), Object.keys(imageTypes)), "r");
      try {
        const info = await source.stat();
        if (!info.isFile() || info.size > MAX_ASSISTANT_IMAGE_BYTES) throw new Error("圖片不得超過 8 MB。");
        const buffer = Buffer.alloc(info.size);
        const { bytesRead } = await source.read(buffer, 0, info.size, 0);
        return { kind: "image", name, url: `data:image/${type};base64,${buffer.subarray(0, bytesRead).toString("base64")}` };
      } finally {
        await source.close();
      }
    }
    attachment = { token: randomUUID(), path: picked };
    return { kind: "file", name, token: attachment.token };
  });

  ipcMain.handle("workspace:assistant-open-attachment", (event, token: unknown) => {
    ctx.trusted(event);
    if (!attachment || attachment.token !== token) throw new Error("附件已變更，請重新選擇。");
    return ctx.openPath(attachment.path);
  });

  ipcMain.handle("workspace:assistant-open", async (event, folder: unknown, child: unknown) => {
    ctx.trusted(event);
    const picked = await ctx.openDialog("匯入 ESUR 資料", await pickerFolder(folder, child));
    return picked ? ctx.openPath(picked) : null;
  });

  ipcMain.handle("workspace:conversation-restore", event => {
    ctx.trusted(event);
    const saved = ctx.conversations().restore(conversationStartup && ctx.preferences.current.startupConversation === "new");
    conversationStartup = false;
    return saved;
  });

  ipcMain.handle("workspace:conversation-create", event => {
    ctx.trusted(event);
    return ctx.conversations().create();
  });

  ipcMain.handle("workspace:conversation-open", (event, id: unknown) => {
    ctx.trusted(event);
    return ctx.conversations().open(id);
  });

  ipcMain.handle("workspace:conversation-rename", (event, id: unknown, name: unknown) => {
    ctx.trusted(event);
    return ctx.conversations().rename(id, name);
  });

  ipcMain.handle("workspace:conversation-delete", async (event, id: unknown) => {
    ctx.trusted(event);
    const saved = ctx.conversations().require(id);
    if (!await ctx.confirm("刪除對話", `將刪除本機對話「${saved.title || "新對話"}」及它的訊息。`, "刪除對話")) return null;
    return ctx.conversations().remove(saved.id);
  });

  ipcMain.handle("workspace:conversation-append", (event, id: unknown, message: unknown, token: unknown) => {
    ctx.trusted(event);
    const matched = continuation && continuation.token === token && continuation.chat === id
      && message && typeof message === "object" && "role" in message && message.role === "assistant" ? continuation : undefined;
    const result = ctx.conversations().append(id, message, matched?.exchange);
    if (matched) continuation = undefined;
    return result;
  });

  ipcMain.handle("workspace:deep-workspace", (event) => {
    ctx.trusted(event);
    return ctx.backend.request("deep_workspace");
  });

  ipcMain.handle("workspace:deep-send", async (event, rawText: unknown, model: unknown, attachmentToken: unknown, page: unknown, id: unknown) => {
    ctx.trusted(event);
    if (typeof rawText !== "string" || rawText.length > 4000) throw new Error("請輸入有效的訊息。");
    const chat = ctx.conversations().require(id).id;
    const safeModel = assistantModel(model);
    let text = rawText;
    let fileRef = "";

    if (typeof attachmentToken === "string" && attachmentToken.trim()) {
      if (!attachment || attachment.token !== attachmentToken) throw new Error("附件已變更，請重新選擇。");
      const resolved = await realpath(localFilename(attachment.path, ["csv", "xlsx"]));
      const staged = await ctx.backend.request("deep_stage_file", { path: resolved, importNow: false }) as { fileRef: string };
      fileRef = staged.fileRef;
      attachment = null;
    }

    const directPath = localFileInput(text.trim());
    if (directPath) {
      const resolved = await realpath(localFilename(directPath, ["csv", "xlsx"]));
      const staged = await ctx.backend.request("deep_stage_file", { path: resolved, importNow: false }) as { fileRef: string };
      fileRef = staged.fileRef;
      text = `請先載入並檢視剛附上的檔案（代號 ${staged.fileRef}）。`;
    } else {
      const matches = Array.from(text.matchAll(inlinePathPattern));
      for (const match of matches) {
        const rawCandidate = match[1] || match[2] || match[3] || match[4] || "";
        if (!rawCandidate) continue;
        const resolved = await realpath(localFilename(rawCandidate, ["csv", "xlsx"]));
        const staged = await ctx.backend.request("deep_stage_file", { path: resolved, importNow: false }) as { fileRef: string };
        fileRef = staged.fileRef;
        text = text.replace(match[0], `檔案代號 ${staged.fileRef}`);
      }
    }

    const history = ctx.conversations().context(chat);
    return conversationReply(chat, ctx.backend.request("deep_send", {
      text: text.trim(), model: safeModel, fileRef, chat, history, linkedRuns: ctx.conversations().runs(chat), ...deepContext(page),
    }, 240_000));
  });

  ipcMain.handle("workspace:deep-resume", (event, actionId: unknown, outcome: { page?: unknown; ok?: unknown; cancelled?: unknown }, id: unknown) => {
    ctx.trusted(event);
    if (typeof actionId !== "string" || !/^[a-f0-9]{32}$/.test(actionId) || !outcome) {
      throw new Error("助理操作識別碼無效。");
    }
    const chat = ctx.conversations().require(id).id;
    return conversationReply(chat, ctx.backend.request("deep_resume", {
      actionId, chat, linkedRuns: ctx.conversations().runs(chat),
      ok: outcome.ok === true, cancelled: outcome.cancelled === true, ...deepContext(outcome.page),
    }, 240_000));
  });

  ipcMain.handle("workspace:deep-cancel", (event) => {
    ctx.trusted(event);
    ctx.backend.notify("deep_cancel");
  });

  ipcMain.handle("workspace:deep-open-table", async (event, ref: unknown) => {
    ctx.trusted(event);
    if (typeof ref !== "string" || !/^(att|ds)_[0-9]+$/.test(ref)) throw new Error("檔案代號無效。");
    const filename = await ctx.backend.request("deep_table_path", { ref });
    return ctx.openPath(filename);
  });

  ipcMain.handle("workspace:operations", event => {
    ctx.trusted(event);
    return ctx.backend.request("workspace_tools");
  });

  ipcMain.handle("workspace:index-folder", async event => {
    ctx.trusted(event);
    const selected = await dialog.showOpenDialog(ctx.getWindow()!, { title: "選擇允許搜尋的資料夾", properties: ["openDirectory"] });
    if (selected.canceled || selected.filePaths.length !== 1) return null;
    return ctx.backend.request("workspace_index", { path: selected.filePaths[0] });
  });

  ipcMain.handle("workspace:import-skill", async event => {
    ctx.trusted(event);
    const picked = await ctx.openDialog("匯入本機資料流程技能", undefined, ["json"]);
    return picked ? ctx.backend.request("workspace_import_skill", { path: picked }) : null;
  });

  ipcMain.handle("workspace:run-skill", (event, skill: unknown, dataset: unknown) => {
    ctx.trusted(event);
    if (typeof skill !== "string" || !/^skill_(?:data_quality|[a-f0-9]{16})$/.test(skill)
      || typeof dataset !== "string" || !/^ds_[1-9][0-9]*$/.test(dataset)) throw new Error("技能或資料集代號無效。");
    return ctx.backend.request("workspace_run_skill", { skill_id: skill, dataset_ref: dataset }, 180_000);
  });

  ipcMain.handle("workspace:run-analysis", async (event, files: unknown, code: unknown) => {
    ctx.trusted(event);
    if (analysisPending) throw new Error("目前已有一項分析正在確認或執行。");
    if (!Array.isArray(files) || files.length > 5 || !files.every(ref => typeof ref === "string" && /^(?:att|ds)_[1-9][0-9]*$/.test(ref))
      || typeof code !== "string" || !code.trim() || code.length > 2500
      || /[\x00-\x08\x0B\x0C\x0E-\x1F\u202A-\u202E\u2066-\u2069]/.test(code)) throw new Error("分析腳本或資料代號無效。");
    analysisPending = true;
    let id: string | undefined;
    try {
      const draft = await ctx.backend.request("workspace_prepare_analysis", { files, code }) as { id: string; files: string[] };
      id = draft.id;
      const detail = ["僅提供下列檔案的本機唯讀副本，執行上限 30 秒。",
        ...(draft.files.length ? draft.files : ["此分析不使用資料檔。"]), "", "── Python 腳本 ──", code].join("\n");
      if (!await ctx.confirm("在本機沙箱執行 Python", detail, "執行腳本")) return null;
      return await ctx.backend.request("workspace_run_analysis", { id }, 100_000);
    } finally {
      analysisPending = false;
      if (id) await ctx.backend.request("workspace_cancel_analysis", { id }).catch(() => undefined);
    }
  });

  ipcMain.handle("workspace:open-analysis", async (event, id: unknown) => {
    ctx.trusted(event);
    if (typeof id !== "string" || !/^analysis-[a-f0-9]{32}$/.test(id)) throw new Error("產物代號無效。");
    const folder = await ctx.backend.request("workspace_analysis_folder", { id }) as string;
    if (await shell.openPath(folder)) throw new Error("無法開啟分析產物資料夾。");
  });

  ipcMain.handle("workspace:deep-start-exploration", async (event, ref: unknown) => {
    ctx.trusted(event);
    if (typeof ref !== "string" || !/^draft_[a-f0-9]{12}$/.test(ref)) throw new Error("探索草案代號無效。");
    const draft = await ctx.backend.request("deep_explore_draft", { ref }) as { request: unknown; expectedJobId: string };
    const priorId = ctx.explore.status.id;
    if (draft.expectedJobId !== priorId) throw new Error("目前探索任務已變更，請重新建立草案。");
    const status = await ctx.explore.start(draft.request, detail => ctx.confirm("開始 AI 自主訓練", detail, "開始訓練"));
    return { started: status.id !== priorId, status };
  });

  ipcMain.handle("workspace:deep-control-exploration", (event, jobId: unknown, action: unknown) => {
    ctx.trusted(event);
    if (typeof jobId !== "string" || !jobId || ctx.explore.status.id !== jobId) {
      throw new Error("目前探索任務已變更，請重新查詢進度。");
    }
    if (action === "pause" && ctx.explore.status.phase === "running") return ctx.explore.pause();
    if (action === "resume") return ctx.explore.resume(detail => ctx.confirm("續跑 AI 自主訓練", detail, "續跑訓練"));
    throw new Error("目前狀態無法執行這項操作。");
  });

  ipcMain.handle("workspace:deep-open-artifact", (event, ref: unknown) => {
    ctx.trusted(event);
    if (typeof ref !== "string" || !/^art_[0-9]+$/.test(ref)) throw new Error("產物代號無效。");
    return ctx.backend.request("deep_open_artifact", { ref });
  });

  ipcMain.handle("workspace:deep-save-artifact", async (event, ref: unknown) => {
    ctx.trusted(event);
    if (typeof ref !== "string" || !/^art_[0-9]+$/.test(ref)) throw new Error("產物代號無效。");
    const info = await ctx.backend.request("deep_artifact_path", { ref }) as { pdfPath: string; filename: string };
    const { canceled, filePath } = await dialog.showSaveDialog(ctx.getWindow()!, {
      title: "另存 PDF 報告",
      defaultPath: path.join(await ctx.reportDirectory(), info.filename),
      filters: [{ name: "PDF", extensions: ["pdf"] }],
    });
    if (canceled || !filePath) return null;
    if (path.extname(filePath).toLowerCase() !== ".pdf") throw new Error("請以 .pdf 副檔名儲存。");
    await copyFile(info.pdfPath, filePath);
    return path.basename(filePath);
  });

  ipcMain.handle("workspace:deep-retry-export", (event, checkRef: unknown) => {
    ctx.trusted(event);
    if (typeof checkRef !== "string" || !/^chk_[0-9]+$/.test(checkRef)) throw new Error("健檢代號無效。");
    return ctx.backend.request("deep_retry_export", { checkRef });
  });
}
