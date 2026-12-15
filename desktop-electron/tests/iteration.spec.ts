import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";

// Continue exercising saved-job compatibility through the internal bridge.
async function showProgress(page: Page) {
  await page.getByRole("button", { name: "任務與結果", exact: true }).click();
  await page.getByRole("button", { name: "訓練進度", exact: true }).click();
}

test("runs bounded K4 iteration, resumes after restart, and compares held-out results", async ({}, testInfo) => {
  test.setTimeout(210_000);
  const folder = testInfo.outputPath("private-synthetic");
  const env = { ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: folder,
    NKUST_IAI_API_KEY: "mock-training-assistant-only" };
  let desktop: ElectronApplication | undefined;
  async function openTraining(resume = false) {
    desktop = await electron.launch({ args: [process.cwd()], env });
    await desktop.evaluate(({ dialog, ipcMain }, resume) => {
      let prompts = 0;
      ipcMain.removeHandler("workspace:assistant-models");
      ipcMain.handle("workspace:assistant-models", () => ({ models: ["Furen-max"], visionModels: [], live: true }));
      ipcMain.removeHandler("workspace:assistant-training-analysis");
      ipcMain.handle("workspace:assistant-training-analysis", () => ({ reply: "人工測試：建議先核對逐折結果。" }));
      dialog.showMessageBox = (async () => ({ response: (++prompts === 1 && !resume) ? 0 : 1,
        checkboxChecked: false })) as typeof dialog.showMessageBox;
    }, resume);
    const page = await desktop.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible();
    await page.getByRole("button", { name: "訓練方案", exact: true }).click();
    return page;
  }

  try {
    const first = await openTraining();
    await first.getByRole("button", { name: "產生人工開發資料" }).click();
    await first.getByRole("button", { name: "檢查資料", exact: true }).click();
    await expect(first.getByText("資料檢查通過", { exact: true })).toBeVisible();
    expect((await first.evaluate(() => window.esur.iterationStart("catboost", "cpu", 7))).status).toBe("idle");
    expect((await first.evaluate(() => window.esur.iterationStart("catboost", "cpu", 7))).status).toBe("running");
    await showProgress(first);
    await expect(first.getByRole("progressbar", { name: "已完成的折級作業" }))
      .toHaveAttribute("value", /^(2[1-9]|[3-9]\d|1\d\d)$/, { timeout: 65_000 });
    await first.getByRole("button", { name: "停止訓練", exact: true }).click();
    await expect(first.getByRole("status").filter({ hasText: "訓練已安全停止。" })).toBeVisible({ timeout: 35_000 });

    const root = path.join(folder, "esur-electron-iterations");
    const saved = JSON.parse(await readFile(path.join(root, "latest.json"), "utf8"));
    const run = path.join(root, saved.id);
    const before = await readdir(path.join(run, "fits"));
    expect(before.length).toBeGreaterThan(0);
    await desktop!.close();
    desktop = undefined;

    const resumed = await openTraining(true);
    expect((await resumed.evaluate(() => window.esur.iterationResume())).status).toBe("running");
    await showProgress(resumed);
    await expect(resumed.getByText("自動迭代完成，可比較基準與搜尋結果。", { exact: true }))
      .toBeVisible({ timeout: 100_000 });
    const report = JSON.parse(await readFile(path.join(run, "evaluation.json"), "utf8"));
    expect(report.completed).toBe(115);
    expect(report.cache).toBeGreaterThanOrEqual(before.length);
    expect(report.folds).toHaveLength(5);
    for (const fold of report.folds) {
      expect(fold.trials).toHaveLength(7);
      const scores: number[] = fold.trials.map((trial: { metrics: { f1: number } }) => trial.metrics.f1);
      expect(fold.tuned.index).toBe(scores.indexOf(Math.max(...scores)) + 1);
      expect(fold.baseline.index).toBe(scores.indexOf(Math.max(...scores.slice(0, 3))) + 1);
    }
    await expect(resumed.getByText("基準政策 · 外折 OOF")).toBeVisible();
    await expect(resumed.getByText("自動搜尋政策 · 外折 OOF")).toBeVisible();
    await expect(resumed.getByRole("button", { name: "試用新模型" })).toHaveCount(0);
    const checkpoints = (await readdir(path.join(run, "fits"))).length;
    await resumed.getByRole("button", { name: "分析下一步", exact: true }).click();
    await expect(resumed.getByText("人工測試：建議先核對逐折結果。")).toBeVisible();
    expect((await readdir(path.join(run, "fits"))).length).toBe(checkpoints);
    await expect(resumed.getByRole("status").filter({ hasText: "自動迭代完成" })).toBeVisible();
  } finally {
    await desktop?.close();
  }
});

test("continues two authorized rounds while the workbench is closed", async ({}, testInfo) => {
  test.setTimeout(180_000);
  const folder = testInfo.outputPath("private-synthetic");
  const env = { ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: folder };
  const root = path.join(folder, "esur-electron-iterations");
  let desktop: ElectronApplication | undefined = await electron.launch({ args: [process.cwd()], env });
  try {
    await desktop.evaluate(({ dialog }) => {
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    });
    const page = await desktop.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible();
    await page.getByRole("button", { name: "訓練方案", exact: true }).click();
    await page.getByRole("button", { name: "產生人工開發資料" }).click();
    await page.getByRole("button", { name: "檢查資料", exact: true }).click();
    await expect(page.getByText("資料檢查通過", { exact: true })).toBeVisible();
    await page.evaluate(() => window.esur.iterationStart("catboost", "cpu", 4, undefined, undefined, 2));
    await showProgress(page);
    await expect(page.getByRole("progressbar")).toHaveAttribute("value", /^([1-5]?[1-9]|[1-6]0|6[1-9])$/, { timeout: 30_000 });
    const { id } = JSON.parse(await readFile(path.join(root, "latest.json"), "utf8"));
    const statePath = path.join(root, id, "background-state.json");
    await desktop.close();
    desktop = undefined;
    const readState = async () => JSON.parse(await readFile(statePath, "utf8"));
    await expect.poll(async () => (await readState()).phase, { timeout: 110_000 }).toBe("complete");
    const state = await readState();
    expect(state.history.map((round: { engine: string }) => round.engine)).toEqual(["catboost", "lightgbm"]);
    for (const round of state.history) {
      const report = JSON.parse(await readFile(path.join(root, round.runId, "evaluation.json"), "utf8"));
      expect(report.completed).toBe(70);
      expect(report.tuned.rows).toBe(120);
    }
    desktop = await electron.launch({ args: [process.cwd()], env });
    const restored = await desktop.firstWindow();
    await expect(restored.getByText("本機 Python 就緒")).toBeVisible();
    await restored.getByRole("button", { name: "訓練方案", exact: true }).click();
    await restored.getByRole("button", { name: "任務與結果", exact: true }).click();
    await restored.getByRole("button", { name: "訓練進度", exact: true }).click();
    await expect(restored.getByText(/背景探索 · 已完成 2／2 輪/)).toBeVisible();
    await expect(restored.getByRole("status").filter({ hasText: "自動迭代完成" })).toBeVisible();
    expect((await readState()).history).toEqual(state.history);
  } finally {
    await desktop?.close();
  }
});

for (const [engine, label] of [["lightgbm", "LightGBM"], ["xgboost", "XGBoost"]] as const) {
  test(`trains and evaluates ${label} through the compatibility worker`, async ({}, testInfo) => {
    const folder = testInfo.outputPath("private-synthetic");
    const desktop = await electron.launch({
      args: [process.cwd()], env: { ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: folder },
    });
    try {
      const page = await desktop.firstWindow();
      await desktop.evaluate(({ dialog }) => {
        dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
      });
      await expect(page.getByText("本機 Python 就緒")).toBeVisible();
      await page.getByRole("button", { name: "訓練方案", exact: true }).click();
      await page.getByRole("button", { name: "產生人工開發資料" }).click();
      await page.getByRole("button", { name: "檢查資料", exact: true }).click();
      await expect(page.getByText("資料檢查通過", { exact: true })).toBeVisible();
      await page.evaluate(engine => window.esur.iterationStart(engine, "cpu", 4), engine);
      await showProgress(page);
      await expect(page.getByRole("status").filter({ hasText: "自動迭代完成" })).toBeVisible({ timeout: 85_000 });
      await expect(page.getByText(new RegExp(`${label} · CPU · 本次新擬合`))).toBeVisible();
      const root = path.join(folder, "esur-electron-iterations");
      const saved = JSON.parse(await readFile(path.join(root, "latest.json"), "utf8"));
      const report = JSON.parse(await readFile(path.join(root, saved.id, "evaluation.json"), "utf8"));
      expect(saved.engine).toBe(engine);
      expect(report.engine).toBe(engine);
      expect(report.device).toBe("cpu");
      expect(report.completed).toBe(70);
      expect(report.folds).toHaveLength(5);
      expect(report.tuned.rows).toBe(120);
      expect(report.tuned.f1).toBeGreaterThan(0);
    } finally {
      await desktop.close();
    }
  });
}

test("imports already derived CSV features and trains only the checked columns", async ({}, testInfo) => {
  const folder = testInfo.outputPath("prepared");
  await mkdir(folder, { recursive: true });
  const source = path.join(folder, "derived.csv");
  const rows = Array.from({ length: 60 }, (_, index) => {
    const label = index % 2;
    const encounter = index === 1 ? 0 : index;
    return [`synthetic-${encounter}`, label ? "轉入" : "未轉入", index + 1, `encounter-${encounter}`,
      index === 2 ? "<0.1" : label * 10 + (index % 7), ["001", "002", "003"][index % 3], index].join(",");
  });
  await writeFile(source, ["person_key,outcome_name,no,visit_key,custom_delta,custom_class,excluded_by_user", ...rows].join("\n"));
  const desktop = await electron.launch({ args: [process.cwd()], env: {
    ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: folder,
  } });
  try {
    await desktop.evaluate(({ dialog }, filename) => {
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [filename] })) as typeof dialog.showOpenDialog;
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    }, source);
    const page = await desktop.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible();
    await page.getByRole("button", { name: "訓練方案", exact: true }).click();
    await page.getByRole("button", { name: "匯入已備妥特徵" }).click();
    await expect(page.getByRole("button", { name: "檢查資料", exact: true })).toBeDisabled();
    await page.getByRole("combobox", { name: "結果欄", exact: true }).selectOption("outcome_name");
    await page.getByRole("combobox", { name: "病患分組欄", exact: true }).selectOption("person_key");
    await page.getByRole("combobox", { name: "就診識別欄（選填）", exact: true }).selectOption("visit_key");
    await page.getByRole("combobox", { name: "標籤編碼" }).selectOption("custom");
    await page.getByRole("textbox", { name: "原表正類值" }).fill("轉入");
    await page.getByRole("textbox", { name: "原表負類值" }).fill("未轉入");
    await page.getByRole("button", { name: "檢查資料", exact: true }).click();
    await expect(page.getByText("資料檢查通過", { exact: true })).toBeVisible();
    await page.getByText("資料品質報告", { exact: true }).click();
    await expect(page.getByText("重複就診候選 1 組")).toBeVisible();
    await page.getByText("重複與標籤衝突", { exact: true }).click();
    await expect(page.getByRole("table", { name: "可疑重複來源列" })).toContainText("2、3");
    await page.getByText("各欄缺失與型態（3 欄）", { exact: true }).click();
    await expect(page.getByRole("table", { name: "欄位缺失與型態" })).toContainText("custom_delta");
    await page.getByRole("button", { name: "特徵清單", exact: true }).click();
    await page.getByText("表內特徵（已選 3／3 欄）", { exact: true }).click();
    await page.getByRole("checkbox", { name: "excluded_by_user" }).uncheck();
    await page.getByRole("combobox", { name: "custom_delta 欄位型態" }).selectOption("numeric");
    await page.getByRole("combobox", { name: "custom_class 欄位型態" }).selectOption("categorical");
    await expect(page.getByText("1 格無法解析為數值，訓練時視為缺值（來源列 4）")).toBeVisible();
    for (const name of ["person_key", "outcome_name", "visit_key"]) {
      await expect(page.getByRole("checkbox", { name, exact: true })).toHaveCount(0);
    }
    await expect(page.getByRole("heading", { name: "CatBoost 交付訓練" })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "交付訓練", exact: true })).toHaveCount(0);
    await page.evaluate(() => window.esur.iterationStart("xgboost", "cpu", 4, ["custom_delta", "custom_class"], [["custom_delta", "numeric"], ["custom_class", "categorical"]]));
    await showProgress(page);
    await expect(page.getByRole("status").filter({ hasText: "自動迭代完成" })).toBeVisible({ timeout: 85_000 });
    const root = path.join(folder, "esur-electron-iterations");
    const saved = JSON.parse(await readFile(path.join(root, "latest.json"), "utf8"));
    const run = path.join(root, saved.id);
    const protocol = JSON.parse(await readFile(path.join(run, "protocol.json"), "utf8"));
    const result = JSON.parse(await readFile(path.join(run, "evaluation.json"), "utf8"));
    expect(protocol.features).toEqual(["custom_delta", "custom_class"]);
    expect(protocol.data_mapping).toEqual({ label: "outcome_name", group: "person_key", encounter: "visit_key",
      positive: "轉入", negative: "未轉入" });
    expect(protocol.feature_types).toEqual({ custom_delta: "numeric", custom_class: "categorical" });
    expect(result.feature_types).toEqual(protocol.feature_types);
    expect(result.tuned.rows).toBe(60);
    expect(result.feature_count).toBe(2);
  } finally {
    await desktop.close();
  }
});
