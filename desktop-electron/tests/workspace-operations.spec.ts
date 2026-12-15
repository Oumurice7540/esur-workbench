import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

test("indexes a chosen folder, imports a workflow and runs approved Python locally", async () => {
  const temp = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-tools-"));
  const authorized = path.join(temp, "allowed");
  await mkdir(authorized);
  const source = path.join(authorized, "artificial.csv");
  const skill = path.join(temp, "skill.json");
  await writeFile(source, "value,label\n2,0\n,1\n", "utf8");
  await writeFile(skill, JSON.stringify({ version: 1, title: "人工缺失摘要", steps: ["overview", "missing_summary"] }), "utf8");
  let app: ElectronApplication | undefined;
  try {
    app = await electron.launch({ args: [process.cwd()], env: {
      ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: path.join(temp, "workspace"),
    } });
    await app.evaluate(({ ipcMain, dialog }, paths) => {
      ipcMain.removeHandler("workspace:assistant-models");
      ipcMain.handle("workspace:assistant-models", () => ({ models: [], visionModels: [], live: false }));
      dialog.showOpenDialog = (async (_browser, options) => ({
        canceled: false,
        filePaths: [options.properties?.includes("openDirectory") ? paths.authorized : paths.skill],
      })) as typeof dialog.showOpenDialog;
      let count = 0;
      dialog.showMessageBox = (async () => ({ response: count++ === 0 ? 0 : 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    }, { authorized, skill });
    const page = await app.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    await page.locator("#nav-train").click();
    await page.getByRole("button", { name: "工具與技能", exact: true }).click();
    const panel = page.getByRole("region", { name: "工具與技能" });
    await panel.getByRole("button", { name: "加入搜尋資料夾" }).click();
    await expect(panel.getByRole("cell", { name: "artificial.csv", exact: true })).toBeVisible();
    await panel.getByLabel("搜尋檔名").fill("unrelated");
    await expect(panel.getByText("目前沒有符合的授權檔案。")).toBeVisible();
    await panel.getByLabel("搜尋檔名").clear();
    await panel.getByRole("button", { name: "預覽", exact: true }).click();
    await expect(page.locator("#dataset-preview")).toBeVisible();
    if (!await panel.isVisible()) await page.getByRole("button", { name: "工具與技能", exact: true }).click();
    await panel.getByRole("button", { name: "匯入技能 JSON" }).click();
    await expect(panel.getByText("技能已匯入。")).toBeVisible();
    await panel.getByRole("button", { name: "執行技能", exact: true }).click();
    await expect(panel.getByText(/已完成 資料總覽、缺失統計。 1 列有缺失，共 1 格/)).toBeVisible();
    await panel.getByLabel(/att_1 · artificial.csv/).check();
    await panel.getByLabel("Python 腳本").fill("save_summary({'records': len(INPUTS['att_1'].read_text().splitlines()) - 1})");
    const run = panel.getByRole("button", { name: "檢查並執行腳本" });
    await run.click();
    await expect(run).toBeEnabled();
    await expect(panel.getByRole("region", { name: "本機分析結果" })).toHaveCount(0);
    await run.click();
    const result = panel.getByRole("region", { name: "本機分析結果" });
    await expect(result.getByRole("status")).toContainText("分析完成", { timeout: 75_000 });
    await expect(result.locator("pre")).toContainText('"records": 2');
  } finally {
    await app?.close();
    await rm(temp, { recursive: true, force: true }).catch(() => undefined);
  }
});
