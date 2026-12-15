import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { createServer } from "node:http";
import { mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

function answer(content: string, name?: string, args: Record<string, unknown> = {}) {
  return JSON.stringify({ choices: [{ message: {
    role: "assistant", content,
    ...(name ? { tool_calls: [{ id: `call-${name}`, type: "function", function: { name, arguments: JSON.stringify(args) } }] } : {}),
  } }] });
}

test("trains on an unfamiliar table, acts on a new AI candidate and opens the report", async () => {
  test.setTimeout(120_000);
  const temp = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-autonomous-training-"));
  const privateDir = path.join(temp, "private");
  const csv = path.join(temp, "unfamiliar.csv");
  await writeFile(csv, "outcome,party_key,reading,station\n" + Array.from({ length: 120 }, (_, i) =>
    `${i % 2},PRIVATEGROUP${Math.floor(i / 2)},${i % 2 * 10 + i % 11},X${i % 4}`).join("\n"), "utf8");
  let step = 0;
  let requests = 0;
  let releaseProposal: (() => void) | undefined;
  const captured: string[] = [];
  const server = createServer((req, res) => {
    let raw = "";
    req.on("data", chunk => { raw += chunk; });
    req.on("end", () => {
      captured.push(raw);
      try {
        const payload = JSON.parse(raw) as { messages: Array<{ role: string; content: string }> };
        const last = payload.messages.at(-1)!;
        if (req.url === "/planner") {
          requests++;
          const summary = JSON.parse(last.content);
          expect(summary.development_oof).toHaveLength(2);
          expect(summary.holdout).toBeUndefined();
          expect(raw).not.toContain("party_key");
          expect(summary.goal).toEqual({ objective: "recall", target: null, max_f1_drop: 0.005 });
          releaseProposal = () => {
            res.end(answer(JSON.stringify({ action: "fit", engine: "xgboost", trees: 35, depth: 3, l2: 2, weight: 2,
              preprocessing: "missing_flags" })));
          };
          return;
        }
        const result = last.role === "tool" ? JSON.parse(last.content) : {};
        switch (step++) {
          case 0: return res.end(answer("", "import_or_reference_dataset", { file_ref: "att_1" }));
          case 1: return res.end(answer("", "prepare_generic_training", {
            file_ref: result.dataset_ref, label: "outcome", group: "party_key", candidates: 3, minutes: 5, requests: 2,
            objective: "recall", max_f1_drop: 0.005,
          }));
          case 2: return res.end(answer("", "start_generic_training", { draft_ref: result.autonomous_draft.draft_ref }));
          case 3:
            expect(result.ok).toBe(true);
            return res.end(answer("已確認開始，會在背景執行。"));
          case 4: return res.end(answer("", "read_generic_training", {}));
          case 5:
            expect(result.ok).toBe(false);
            expect(result.error_code).toBe("NO_CONVERSATION_TRAINING");
            return res.end(answer("這個對話沒有訓練。"));
          case 6: return res.end(answer("", "read_generic_training", {}));
          case 7:
            expect(result.autonomous_status.phase).toBe("paused");
            expect(result.autonomous_status.candidates).toHaveLength(2);
            expect(result.autonomous_status.resumable).toBe(true);
            expect(result.autonomous_status.pending.engine).toBe("xgboost");
            return res.end(answer("原任務已暫停，已完成兩個候選，可從檢查點續跑。"));
          case 8: return res.end(answer("", "control_generic_training", { operation: "resume" }));
          case 9:
            expect(result.ok).toBe(true);
            return res.end(answer("已確認續跑原任務。"));
          case 10: return res.end(answer("", "read_generic_training", {}));
          case 11:
            expect(result.autonomous_status.phase).toBe("complete");
            expect(result.autonomous_status.holdout.rows).toBe(24);
            return res.end(answer("", "export_generic_training_pdf", { run_id: result.autonomous_status.id }));
          default: return res.end(answer("自主訓練實驗報告已匯出。"));
        }
      } catch (failure) {
        res.writeHead(500);
        res.end(String(failure));
      }
    });
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", () => resolve()));
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("Mock server failed to bind");
  const url = `http://127.0.0.1:${address.port}`;
  const env = {
    ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: privateDir,
    ESUR_WORKBENCH_CLEAN: "1",
    ESUR_DEEP_AGENT_CLOUD_URL: `${url}/assistant`, ESUR_AUTONOMOUS_CLOUD_URL: `${url}/planner`,
    NKUST_IAI_API_KEY: "mock-autonomous-key",
  };
  let desktop: ElectronApplication | undefined;
  try {
    desktop = await electron.launch({ args: [process.cwd()], env });
    await desktop.evaluate(({ ipcMain, dialog }) => {
      ipcMain.removeHandler("workspace:assistant-models");
      ipcMain.handle("workspace:assistant-models", () => ({ models: ["Furen-max"], visionModels: [], live: true }));
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    });
    const page = await desktop.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    const initial = await page.evaluate(() => window.esur.info());
    expect(initial.models).toEqual([]);
    expect(initial.activeModel).toBe("");
    expect((await page.evaluate(() => window.esur.reportCatalog())).rows).toEqual([]);
    expect((await page.evaluate(() => window.esur.exploreInfo())).ready).toBe(false);
    await expect(page.getByLabel("預測模型")).toHaveValue("");
    const input = page.getByLabel("助理訊息");
    await input.fill(`用 "${csv}" 做自主訓練，outcome 是結果欄，party_key 分組，最多三個候選。`);
    await input.press("Enter");
    await expect(page.getByText(/已啟動自主訓練 autonomous-/)).toBeVisible({ timeout: 30_000 });
    const root = path.join(privateDir, "esur-autonomous-training");
    const { id } = JSON.parse(await readFile(path.join(root, "latest.json"), "utf8"));
    const folder = path.join(root, id);
    const readState = async () => JSON.parse(await readFile(path.join(folder, "state.json"), "utf8"));
    await expect.poll(() => Boolean(releaseProposal)).toBe(true);
    const goalPanel = page.getByRole("region", { name: "AI 自主訓練任務" });
    await expect(goalPanel.getByText("RECALL · 預算內最佳化")).toBeVisible();
    await goalPanel.getByRole("button", { name: "暫停目標" }).click();
    await expect(goalPanel.getByRole("status")).toContainText("等待安全暫停");
    releaseProposal!();
    await expect.poll(async () => (await readState()).phase).toBe("paused");
    const paused = await readState();
    expect(paused.pending.engine).toBe("xgboost");
    expect(paused.fits).toBe(6);
    expect(paused.candidates).toHaveLength(2);
    await desktop.close();
    desktop = await electron.launch({ args: [process.cwd()], env });
    await desktop.evaluate(({ ipcMain, dialog }) => {
      ipcMain.removeHandler("workspace:assistant-models");
      ipcMain.handle("workspace:assistant-models", () => ({ models: ["Furen-max"], visionModels: [], live: true }));
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    });
    const resumed = await desktop.firstWindow();
    await expect(resumed.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    const history = resumed.getByRole("region", { name: "對話紀錄" });
    const original = history.locator("button[aria-current=true]").first();
    const originalTitle = await original.innerText();
    const chatInput = resumed.getByLabel("助理訊息");
    const linked = resumed.locator(".conversation-training");
    await expect(linked).toContainText("已暫停 · 候選 2／3");
    await history.getByRole("button", { name: "開始新對話" }).click();
    await expect(linked).toHaveCount(0);
    await chatInput.fill("這個對話的自主訓練跑到哪了？");
    await chatInput.press("Enter");
    await expect(resumed.getByText("這個對話沒有訓練。")).toBeVisible();
    await history.getByRole("button", { name: originalTitle, exact: true }).click();
    await expect(linked).toContainText("已暫停 · 候選 2／3");
    await chatInput.fill("剛才的自主訓練跑到哪裡？");
    await chatInput.press("Enter");
    await expect(resumed.getByText("原任務已暫停，已完成兩個候選，可從檢查點續跑。")).toBeVisible();
    await linked.getByRole("button", { name: "查看任務" }).click();
    const restoredGoal = resumed.getByRole("region", { name: "AI 自主訓練任務" });
    await expect(restoredGoal.getByRole("status")).toContainText("已暫停");
    await expect(restoredGoal.getByText(/已保存的提案.*xgboost.*缺失指示/)).toBeVisible();
    await chatInput.fill("續跑這個對話的自主訓練。");
    await chatInput.press("Enter");
    await expect(resumed.getByText("已確認續跑原任務。")).toBeVisible();
    await expect.poll(async () =>
      JSON.parse(await readFile(path.join(folder, "state.json"), "utf8")).phase, { timeout: 40_000 }).toBe("complete");
    expect(requests).toBe(1);
    const state = JSON.parse(await readFile(path.join(folder, "state.json"), "utf8"));
    expect(state.fits).toBe(10);
    expect(state.candidates[2].recipe.depth).toBe(3);
    expect(state.candidates[2].fold_feature_counts).toEqual([3, 3, 3]);
    expect(state.events.map((event: { kind: string }) => event.kind)).toContain("run_resumed");
    await expect(restoredGoal.getByRole("status")).toContainText("已交付");
    await expect(restoredGoal.getByText("訓練停止原因　達候選上限")).toBeVisible();
    const comparison = restoredGoal.getByRole("region", { name: "實驗審查與重現" });
    await comparison.getByLabel("比較候選").selectOption(state.candidates[2].ref);
    await comparison.getByRole("button", { name: "重現並核對" }).click();
    await expect(comparison.getByRole("status")).toContainText("核對通過 · 3 個候選 OOF");
    await expect(comparison.getByText(/模型　catboost → xgboost/)).toBeVisible();
    const resumedInput = resumed.getByLabel("助理訊息");
    await resumedInput.fill("查詢自主訓練結果，把報告做成 PDF。");
    await resumedInput.press("Enter");
    const artifact = resumed.locator(".deep-artifact-card").filter({ hasText: "自主訓練實驗報告" });
    await expect(artifact).toBeVisible({ timeout: 25_000 });
    await artifact.getByRole("button", { name: "開啟 PDF" }).click();
    await expect(resumed.locator("#dataset-preview")).toBeVisible();
    const trained = await resumed.evaluate(() => window.esur.info());
    expect(trained.models.map(model => model.id)).toEqual([id]);
    expect((await resumed.evaluate(() => window.esur.reportCatalog())).rows[0].scores.all.F1).toBe(state.holdout.f1);
    await desktop.evaluate(({ dialog }, filename) => {
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [filename] })) as typeof dialog.showOpenDialog;
    }, csv);
    await resumed.locator("#nav-models").click();
    await resumed.getByRole("button", { name: "本機模型", exact: true }).click();
    await resumed.getByRole("button", { name: "選用", exact: true }).click();
    await resumed.locator("#nav-predict").click();
    await resumed.getByRole("tab", { name: "CSV／Excel 匯入多筆" }).click();
    await resumed.getByRole("button", { name: "選擇 CSV／Excel 檔案" }).click();
    await resumed.getByRole("button", { name: "執行多筆預測" }).click();
    await expect(resumed.getByTestId("batch-total")).toBeVisible();
    await resumed.getByRole("region", { name: "多筆預測結果" }).getByRole("button", { name: "檢視" }).first().click();
    await expect(resumed.getByRole("heading", { name: "判定依據" })).toBeVisible();
    await expect(resumed.getByTestId("score")).toHaveText(/^\d+\.\d{6}$/);
    await desktop.close();
    desktop = await electron.launch({ args: [process.cwd()], env });
    const reopened = await desktop.firstWindow();
    await expect(reopened.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    expect((await reopened.evaluate(() => window.esur.info())).models.map(model => model.id)).toEqual([id]);
    expect((await reopened.evaluate(() => window.esur.reportCatalog())).rows).toHaveLength(1);
    expect(captured.every(raw => !raw.includes("PRIVATEGROUP") && !raw.includes("unfamiliar.csv"))).toBe(true);
  } finally {
    releaseProposal?.();
    await desktop?.close();
    server.close();
    await rm(temp, { recursive: true, force: true }).catch(() => undefined);
  }
});
