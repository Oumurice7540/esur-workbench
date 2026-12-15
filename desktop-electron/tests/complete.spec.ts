import { _electron as electron, expect, test } from "@playwright/test";
import { assistantFixture } from "./assistant-fixture";
import { mkdtemp, readdir, readFile, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import type { WorkbenchApi } from "../shared/api";

test("trains the selected features, tests cancellation and runs assistant actions in a clean workspace", async ({}, testInfo) => {
  test.setTimeout(150_000);
  const root = await realpath(os.tmpdir());
  const folder = await mkdtemp(path.join(root, "esur-electron-training-"));
  const desktop = await electron.launch({
    args: [process.cwd()],
    env: { ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: folder, NKUST_IAI_API_KEY: "mock-school-key-test-only" },
  });
  try {
    const page = await desktop.firstWindow();
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    await expect(page.getByText("本機 Python 就緒")).toBeVisible();
    await desktop.evaluate(({ dialog }) => {
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    });
    await page.getByRole("button", { name: "訓練方案", exact: true }).click();
    await page.getByRole("button", { name: "產生人工開發資料" }).click();
    await expect(page.getByText("人工合成開發資料", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "檢查資料", exact: true }).click();
    await expect(page.getByText("資料檢查通過", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "特徵清單", exact: true }).click();
    await page.getByRole("button", { name: "B 143" }).click();
    const search = page.getByPlaceholder("搜尋特徵、群組、原始來源");
    await search.fill("psex");
    await page.locator(".feature-row").filter({ hasText: "psex" }).getByRole("checkbox").uncheck();
    await expect(page.getByText("已選 142／182 欄")).toBeVisible();
    // Keep compatibility coverage for the cached K4 runner without restoring its retired UI.
    const launchLegacyTraining = async () => page.evaluate(async () => {
      const { presets } = await window.esur.info();
      return window.esur.trainingStart(presets.B.filter(field => field !== "psex"), "cpu");
    });
    await page.getByRole("button", { name: "任務與結果", exact: true }).click();
    expect((await launchLegacyTraining()).status).toBe("running");
    await page.getByRole("button", { name: "訓練進度", exact: true }).click();
    await expect(page.getByRole("region", { name: "訓練進度" })).toBeVisible();
    await expect(page.getByRole("button", { name: "試用新模型" })).toBeEnabled({ timeout: 65_000 });
    await expect(page.getByRole("region", { name: "訓練進度" })).toContainText("15／15 組");
    const candidateRoot = path.join(folder, "esur-k4-desktop-candidates");
    const [candidate] = await readdir(candidateRoot);
    const preprocessing = JSON.parse(await readFile(path.join(candidateRoot, candidate, "preprocessing.json"), "utf8"));
    expect(preprocessing.feature_order).toHaveLength(142);
    expect(preprocessing.feature_order).not.toContain("psex");
    await page.screenshot({ path: testInfo.outputPath("training.png"), animations: "disabled" });

    await page.getByRole("button", { name: "試用新模型" }).click();
    await expect(page.getByLabel("預測模型")).toHaveValue(candidate);
    await page.getByRole("button", { name: "任務與結果", exact: true }).click();
    await page.getByRole("button", { name: "訓練進度", exact: true }).click();
    expect((await launchLegacyTraining()).status).toBe("running");
    const stop = page.getByRole("button", { name: "停止訓練", exact: true });
    await expect(stop).toBeVisible();
    await expect(page.getByRole("progressbar", { name: "已完成的折級作業" })).toHaveAttribute("value", /^[1-9]\d*$/);
    await stop.click();
    await expect(page.getByText("訓練已安全停止。", { exact: true })).toBeVisible({ timeout: 35_000 });
    await expect(page.getByRole("region", { name: "訓練進度" })).toContainText(/保留 [1-9]\d* 組檢查點/);
    expect(await readdir(candidateRoot)).toEqual([candidate]);

    await page.getByRole("button", { name: "模型總覽", exact: true }).click();
    await expect(page.getByText("尚無工作區評估結果。完成自主訓練後會顯示保留集指標。")).toBeVisible();
    await expect(page.getByRole("button", { name: "跨分折", exact: true })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "配對比較", exact: true })).toHaveCount(0);

    await desktop.evaluate(({ ipcMain }, fixture) => {
      const actions = [
        { action: { name: "load_sample" } },
        { action: { name: "select_row", position: 2 } },
        { action: { name: "predict" } },
        { action: { name: "highlight", target: "shap" } },
        { ...fixture, reply: "### 已完成第二筆人工預測，並定位 SHAP。\n\n- **欄位**：`hage_y`\n- 已選第二筆\n\n| 指標 | 結果 |\n| --- | --- |\n| 定位 | 已完成 |" },
      ];
      let cursor = 0;
      ipcMain.removeHandler("workspace:deep-send");
      ipcMain.removeHandler("workspace:deep-resume");
      ipcMain.handle("workspace:deep-send", () => actions[cursor++]);
      ipcMain.handle("workspace:deep-resume", () => actions[cursor++]);
    }, assistantFixture);
    const composer = page.getByLabel("助理訊息");
    await composer.fill("載入人工範例");
    await composer.press("Shift+Enter");
    await expect(composer).toHaveValue("載入人工範例\n");
    await composer.fill("載入人工範例\n預測第二筆、定位 SHAP");
    await composer.press("Enter");
    const answer = page.locator(".chat-message.assistant");
    await expect(answer.getByRole("heading", { name: "已完成第二筆人工預測，並定位 SHAP。" })).toBeVisible();
    await expect(answer.locator("strong")).toHaveText("欄位");
    await expect(answer.locator("code")).toHaveText("hage_y");
    await expect(answer.getByRole("listitem")).toHaveCount(2);
    await expect(answer.getByRole("table")).toBeVisible();
    await expect(answer).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
    await expect(page.locator("#shap")).toHaveClass(/highlighted/);
    await page.getByRole("button", { name: "收合操作助理" }).click();
    await expect(answer).toHaveCount(0);
    await page.getByRole("button", { name: "操作助理", exact: true }).click();
    await expect(answer.getByRole("table")).toBeVisible();
    await expect(page.locator("#result")).toContainText("第 2 筆");
    await expect(page.getByTestId("score")).toBeVisible();
    const result = await page.evaluate(() => (window as Window & { esur: WorkbenchApi }).esur.predict(2));
    expect(result.position).toBe(2);
    expect("groups" in result).toBe(true);
    if ("groups" in result) expect(result.raw).toBeCloseTo(result.reconstructed, 12);
    await desktop.evaluate(({ nativeTheme }) => { nativeTheme.themeSource = "dark"; });
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    await page.getByRole("button", { name: "開啟資料預覽" }).click();
    await expect(page.getByRole("complementary", { name: "資料預覽" })).toBeVisible();
    await page.locator(".workspace").evaluate(element => { element.scrollTop = 0; });
    await page.screenshot({ scale: "css", animations: "disabled" });
    const capture = await desktop.evaluate(async ({ BrowserWindow }) =>
      (await BrowserWindow.getAllWindows()[0].webContents.capturePage()).toPNG().toString("base64"));
    await writeFile(testInfo.outputPath("charcoal-assistant.png"), Buffer.from(capture, "base64"));
    expect(errors).toEqual([]);
  } finally {
    await desktop.close();
    const target = await realpath(folder);
    if (path.dirname(target) !== root || !path.basename(target).startsWith("esur-electron-training-")) {
      throw new Error("Unexpected test storage path");
    }
    await rm(target, { recursive: true });
  }
});
