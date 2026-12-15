import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

test("starts offline from checked data, reopens and branches, ranks and predicts", async () => {
  test.setTimeout(180_000);
  const temp = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-offline-release-"));
  const training = path.join(temp, "train.csv");
  const inference = path.join(temp, "predict.csv");
  const table = (prefix: string) => "outcome,patient_id,reading,category\n" + Array.from({ length: 120 }, (_, i) =>
    `${i % 2},${prefix}${Math.floor(i / 2)},${i % 2 * 100 + i % 5},C${i % 3}`).join("\n");
  await writeFile(training, table("D"), "utf8");
  await writeFile(inference, "reading,category\n102,C1\n2,C0\n104,C2\n", "utf8");
  const privateDir = path.join(temp, "workspace");
  const runs = path.join(privateDir, "esur-autonomous-training");
  const env = {
    ...process.env, LOCALAPPDATA: path.join(temp, "appdata"), NKUST_IAI_API_KEY: "",
    ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: privateDir,
    ESUR_WORKBENCH_PYTHON: process.env.ESUR_WORKBENCH_PYTHON ||
      path.join(process.env.LOCALAPPDATA!, "ESURWorkbench/python-runtime/Scripts/python.exe"),
  };
  let app: ElectronApplication | undefined;
  async function boot(files: string[]) {
    const desktop = await electron.launch({ args: [process.cwd()], env });
    await desktop.evaluate(({ dialog }, paths) => {
      dialog.showOpenDialog = (async () => {
        const next = paths.shift();
        return { canceled: !next, filePaths: next ? [next] : [] };
      }) as typeof dialog.showOpenDialog;
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    }, files);
    return desktop;
  }
  const latest = async () => JSON.parse(await readFile(path.join(runs, "latest.json"), "utf8")).id as string;
  const state = async (id: string) => JSON.parse(await readFile(path.join(runs, id, "state.json"), "utf8"));
  try {
    app = await boot([training]);
    let page = await app.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    expect((await page.evaluate(() => window.esur.info())).schoolConfigured).toBe(false);
    await expect(page.getByRole("region", { name: "開始使用 ESUR" })).toBeVisible();
    await expect(page.getByRole("combobox", { name: "助理模型" })).toHaveCount(0);
    await page.getByRole("group", { name: "本機操作捷徑" }).getByRole("button", { name: "AI 自主訓練", exact: true }).click();
    await expect(page.getByRole("region", { name: "AI 自主訓練任務" })).toBeVisible();
    await expect(page.getByRole("button", { name: "訓練進度", exact: true })).toHaveCount(0);
    await page.locator("#nav-predict").click();
    await page.locator("#nav-train").click();
    const trainNav = page.getByRole("group", { name: "訓練方案子項" });
    await expect(trainNav.getByRole("button")).toHaveText(["手動訓練", "AI 自主訓練"]);
    await trainNav.getByRole("button", { name: "AI 自主訓練", exact: true }).click();
    await page.getByRole("button", { name: "建立新任務", exact: true }).click();
    let wizard = page.getByRole("region", { name: "訓練精靈" });
    await wizard.getByRole("button", { name: "選擇 CSV 或 Excel" }).click();
    await wizard.getByLabel("結果欄", { exact: true }).selectOption("outcome");
    await wizard.getByLabel("病患分組欄", { exact: true }).selectOption("");
    await expect(wizard.getByText("請選擇病患分組欄。", { exact: true })).toBeVisible();
    await wizard.getByLabel("病患分組欄", { exact: true }).selectOption("patient_id");
    await wizard.getByLabel("專案名稱").fill("人工專案");
    await wizard.getByLabel("候選數").fill("2");
    await expect(wizard.getByText("候選數須為 3 到 20 的整數。")).toBeVisible();
    await wizard.getByLabel("候選數").fill("3");
    await wizard.getByRole("button", { name: "檢查資料與分折" }).click();
    await wizard.getByRole("button", { name: "確認並開始訓練" }).click();
    const goal = () => page.getByRole("region", { name: "AI 自主訓練任務" });
    await expect(goal().getByRole("status")).toContainText("已交付", { timeout: 45_000 });
    const baseline = await latest();
    expect((await state(baseline)).requests).toBe(0);
    expect((await state(baseline)).candidates).toHaveLength(3);
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].setSize(900, 700));
    await expect.poll(() => page.evaluate(() => window.innerWidth)).toBeLessThanOrEqual(1000);
    await expect(goal().getByRole("columnheader", { name: "各折欄數" })).toHaveCSS("white-space", "nowrap");
    await expect(page.locator("#assistant-panel")).toHaveCSS("position", "absolute");
    await page.getByRole("button", { name: "選用此模型並前往預測" }).click();
    await expect(page.getByLabel("預測模型")).toHaveValue(baseline);
    expect((await page.evaluate(() => window.esur.info())).defaultModel).toBe("");
    await app.close();

    app = await boot([inference]);
    page = await app.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    await expect(page.getByLabel("預測模型")).toHaveValue(baseline);
    await page.locator("#nav-train").click();
    await page.getByRole("group", { name: "訓練方案子項" }).getByRole("button", { name: "AI 自主訓練", exact: true }).click();
    await goal().getByRole("combobox", { name: "專案", exact: true }).selectOption({ label: "人工專案" });
    await goal().getByRole("button", { name: "從此任務建立分支" }).click();
    wizard = page.getByRole("region", { name: "訓練精靈" });
    await expect(wizard.getByLabel("結果欄")).toBeDisabled();
    await wizard.getByLabel("優先變更").selectOption("median");
    await wizard.getByRole("button", { name: "檢查資料與分折" }).click();
    await wizard.getByRole("button", { name: "確認並開始訓練" }).click();
    await expect(goal().getByRole("button", { name: /查看原任務/ })).toBeVisible();
    await expect(goal().getByRole("status")).toContainText("已交付", { timeout: 45_000 });
    const candidate = await latest();
    const branch = JSON.parse(await readFile(path.join(runs, candidate, "job.json"), "utf8"));
    const childState = await state(candidate);
    expect(branch.parent_id).toBe(baseline);
    expect(childState.requests).toBe(0);
    expect(childState.holdout_reused).toBe(true);
    expect(childState.candidates[2].recipe.preprocessing).toBe("median");
    const rankingRows = (await page.evaluate(() => window.esur.reportCatalog())).rows;
    expect(rankingRows).toHaveLength(2);
    expect(new Set(rankingRows.map(row => row.evaluationSet)).size).toBe(1);
    await page.locator("#nav-models").click();
    await expect(page.getByRole("heading", { name: "已交付模型保留集排行" })).toBeVisible();
    await expect(page.getByLabel("評估資料")).toBeVisible();
    await expect(page.getByText(/隨機種子（Seed）20260914/)).toBeVisible();
    await expect(page.getByRole("cell", { name: "病患分組保留集（重複評估）", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "複驗與升版", exact: true })).toHaveCount(0);
    await page.getByRole("button", { name: "本機模型", exact: true }).click();
    await page.getByRole("region", { name: "本機模型" }).getByRole("button", { name: "選用", exact: true }).click();
    await page.locator("#nav-predict").click();
    await page.getByRole("tab", { name: "手動輸入" }).click();
    await page.getByRole("textbox", { name: /reading/ }).fill("102");
    await page.getByRole("textbox", { name: /category/ }).fill("C1");
    await expect(page.getByLabel("patient_id")).toHaveCount(0);
    await expect(page.getByLabel("outcome")).toHaveCount(0);
    await page.getByRole("button", { name: "執行預測" }).click();
    await expect(page.getByRole("heading", { name: "判定依據" })).toBeVisible();
    const manualScore = await page.getByTestId("score").innerText();
    const manualThreshold = await page.getByTestId("threshold").innerText();
    await page.getByRole("tab", { name: "CSV／Excel 匯入多筆" }).click();
    await page.getByRole("button", { name: "選擇 CSV／Excel 檔案" }).click();
    await page.getByRole("button", { name: "執行多筆預測" }).click();
    await expect(page.getByTestId("batch-total")).toHaveText("3");
    await page.getByRole("region", { name: "多筆預測結果" }).getByRole("button", { name: "檢視" }).first().click();
    await expect(page.getByText("第 1 筆 · 2 個模型特徵")).toBeVisible();
    await expect(page.getByTestId("score")).toHaveText(manualScore);
    await expect(page.getByTestId("threshold")).toHaveText(manualThreshold);
    const unchecked = await page.evaluate(async () => {
      const manual = await window.esur.predictManual({ reading: "102", category: "C1" });
      const file = await window.esur.predict(1);
      return { exactScore: manual.score === file.score, exactClassification: manual.positive === file.positive };
    });
    expect(unchecked).toEqual({ exactScore: true, exactClassification: true });
    await app.close();

    app = await boot([]);
    page = await app.firstWindow();
    await expect(page.getByLabel("預測模型")).toHaveValue(candidate);
  } finally {
    await app?.close();
    await rm(temp, { recursive: true, force: true }).catch(() => undefined);
  }
});
