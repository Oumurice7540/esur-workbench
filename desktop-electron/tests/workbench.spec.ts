import { workbenchPython } from "./workbench-python";
import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import type { WorkbenchApi } from "../shared/api";

test("Electron reproduces synthetic K4 prediction and SHAP with the standalone Python service", async () => {
  const repo = path.dirname(process.cwd());
  const python = workbenchPython;
  const folder = await mkdtemp(path.join(os.tmpdir(), "esur-k4-service-"));
  const env = { ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: path.join(folder, "workspace"),
    PYTHONUTF8: "1", PYTHONPATH: [repo, path.join(repo,"backend"), path.join(repo, "python-trainer/src")].join(path.delimiter) };
  let app: ElectronApplication | undefined;
  try {
    const expected = JSON.parse(execFileSync(python, [path.resolve("tests/fixture.py"), folder], { cwd: repo, env, encoding: "utf8" }));
    app = await electron.launch({ args: [process.cwd()], env });
    const page = await app.firstWindow();
    await expect(page.getByLabel("預測模型")).toHaveValue(expected.model);
    await page.getByRole("tab", { name: "手動輸入" }).click();
    await page.getByRole("button", { name: "帶入人工範例欄位" }).click();
    await page.locator("#predict-button").click();
    await expect(page.getByRole("heading", { name: "SHAP 特徵貢獻" })).toBeVisible();
    await expect(page.getByTestId("threshold")).toHaveText(expected.threshold.toFixed(6));
    for (const ext of ["csv", "xlsx"]) {
      const actual = await page.evaluate(async file => {
        await window.esur.openLocalPath(file);
        return window.esur.predict(2);
      }, path.join(folder, "artificial." + ext));
      expect(actual.score).toBeCloseTo(expected.score, 12);
      expect(actual.positive).toBe(expected.positive);
      expect(actual.threshold).toBe(expected.threshold);
      if (!("groups" in actual)) throw new Error("Missing K4 SHAP");
      expect(actual.reconstructed).toBeCloseTo(expected.raw, 12);
      expect(actual.groups).toHaveLength(Object.keys(expected.groups).length);
      for (const group of actual.groups) expect(group.value).toBeCloseTo(expected.groups[group.name], 12);
    }
  } finally {
    await app?.close();
    await rm(folder, { recursive: true, force: true });
  }
});

test("previews imported rows in both panes, preserves reference scores and SHAP, and supports feature selection", async ({}, testInfo) => {
  const appDir = process.cwd();
  const repo = path.dirname(appDir);
  const folder = await mkdtemp(path.join(os.tmpdir(), "esur-electron-"));
  const python = workbenchPython;
  const env = { ...process.env, PYTHONUTF8: "1", PYTHONPATH: [repo, path.join(repo,"backend"), path.join(repo, "python-trainer/src"), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) };
  let desktop: ElectronApplication | undefined;

  try {
    const fixture = JSON.parse(execFileSync(python, [path.join(appDir, "tests/fixture.py"), folder], {
      cwd: repo, env, encoding: "utf8",
    }));
    desktop = await electron.launch({ args: [appDir], env: { ...env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: path.join(folder, "workspace") } });
    const page = await desktop.firstWindow();
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    await expect(page.getByText("本機 Python 就緒")).toBeVisible();
    await expect(page.getByLabel("預測模型")).toHaveValue(fixture.model);
    expect(await page.evaluate(() => "require" in window)).toBe(false);

    await expect(page.getByRole("navigation", { name: "應用程式選單" }).getByRole("button"))
      .toHaveText(["檔案", "編輯", "檢視", "說明"]);
    const assistant = page.getByRole("complementary", { name: "操作助理" });
    await expect(page.locator(".shell > #assistant-panel")).toBeVisible();
    for (const [name, selector] of [["調整導航欄寬度", ".sidebar"], ["調整助理欄寬度", "#assistant-panel"]]) {
      const pane = page.locator(selector);
      const before = await pane.evaluate(element => element.getBoundingClientRect().width);
      const divider = page.getByRole("separator", { name });
      await divider.press("ArrowRight");
      expect(await pane.evaluate(element => element.getBoundingClientRect().width)).toBeGreaterThan(before);
      await divider.press("ArrowLeft");
    }
    const layout = await page.evaluate(() => {
      const box = (selector: string) => document.querySelector(selector)!.getBoundingClientRect();
      return { navRight: box(".sidebar").right, assistantLeft: box("#assistant-panel").left,
        assistantRight: box("#assistant-panel").right, workLeft: box(".workspace-frame").left };
    });
    expect(layout.assistantLeft).toBeCloseTo(layout.navRight, 1);
    expect(layout.assistantRight).toBeCloseTo(layout.workLeft, 1);
    await expect(page.getByText("操作指引", { exact: true })).toHaveCount(0);
    await page.getByRole("button", { name: "收合操作助理" }).click();
    await expect(assistant).toHaveCount(0);
    await expect(page.getByRole("button", { name: "操作助理", exact: true })).toBeFocused();
    await page.getByRole("button", { name: "操作助理", exact: true }).click();
    await desktop.evaluate(({ Menu }) => {
      Menu.prototype.popup = function (options) {
        (globalThis as typeof globalThis & { capturedMenu: Electron.Menu }).capturedMenu = this;
        options?.callback?.();
      };
    });

    await page.evaluate(() => {
      const input = document.createElement("input");
      input.type = "file";
      input.id = "artificial-drop-source";
      input.hidden = true;
      input.addEventListener("change", () => {
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(input.files![0]);
        document.getElementById("import")!.dispatchEvent(
          new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer }),
        );
        input.remove();
      });
      document.body.append(input);
    });
    await page.locator("#artificial-drop-source").setInputFiles(path.join(folder, "artificial.csv"));
    const records = page.locator("#records");
    await expect(records).toContainText("artificial.csv · 3 筆");
    await expect(records.getByRole("tab")).toHaveText(["基本與檢傷", "診斷與檢查", "生命徵象", "檢驗"]);
    await records.getByRole("tab", { name: "診斷與檢查" }).click();
    await expect(records.getByRole("heading", { name: "會診紀錄" })).toBeVisible();
    await records.getByRole("tab", { name: "診斷與檢查" }).press("ArrowRight");
    await expect(records.getByRole("heading", { name: "量測槽位 10" })).toBeAttached();
    await expect(records.getByRole("tabpanel").locator(".field-reading")).toHaveCount(60);
    await expect(records.locator(".field-section").first()).toContainText("血氧飽和度 1");
    await records.getByRole("tab", { name: "基本與檢傷" }).click();
    await expect(records.locator(".field-reading dd.missing").first()).toBeVisible();
    const recent = page.locator(".recent");
    const preview = page.getByRole("complementary", { name: "資料預覽" });
    const fileButton = recent.getByRole("button", { name: "artificial.csv" });
    await fileButton.click();
    await expect(preview).toHaveCount(0);
    await fileButton.dblclick();
    await expect(preview).toBeVisible();
    await expect(page.getByRole("complementary", { name: "操作助理" })).toBeVisible();
    await expect(preview).toContainText("artificial.csv");
    await expect(preview.getByLabel("預覽資料列")).toHaveValue("1");
    await preview.getByRole("button", { name: "預覽第 2 筆" }).click();
    await expect(records.getByLabel("指定資料列")).toHaveValue("2");
    await expect(records.locator('[data-field="hage_y"] dd')).toHaveText("0");
    await expect(records.locator('[data-field="hage_y"] dd')).not.toHaveClass(/missing/);
    await expect(records.locator('[data-field="hage_y"] code')).toHaveText("hage_y");
    await expect(preview.getByRole("columnheader", { name: "hage_y", exact: true })).toBeAttached();
    await expect(preview.getByRole("columnheader", { name: "AA", exact: true })).toBeAttached();
    expect(await preview.locator(".sheet-scroll").evaluate(element => element.scrollWidth > element.clientWidth)).toBe(true);
    await expect(preview.locator('tr[data-current="true"]').getByRole("cell", { name: "0", exact: true }).first()).toBeAttached();
    const initialPreview = await preview.evaluate(element => element.getBoundingClientRect().width);
    const divider = await page.getByRole("separator", { name: "調整預覽欄寬度" }).boundingBox();
    if (!divider) throw new Error("Expected the preview resize handle");
    await page.mouse.move(divider.x + divider.width / 2, divider.y + 120);
    await page.mouse.down();
    await page.mouse.move(divider.x - 60, divider.y + 120, { steps: 5 });
    await page.mouse.up();
    expect(await preview.evaluate(element => element.getBoundingClientRect().width)).toBeGreaterThan(initialPreview + 35);
    await records.getByRole("button", { name: "上一筆" }).click();
    await expect(preview.getByLabel("預覽資料列")).toHaveValue("1");
    await preview.getByLabel("預覽資料列").fill("3");
    await preview.getByLabel("預覽資料列").press("Enter");
    await expect(records.getByLabel("指定資料列")).toHaveValue("3");
    await preview.getByRole("button", { name: "關閉資料預覽" }).press("Escape");
    await expect(preview).toHaveCount(0);
    await expect(fileButton).toBeFocused();
    await recent.getByRole("button", { name: "開啟資料預覽" }).click();
    await records.getByText("鄰近資料列").click();

    for (const format of ["xlsx", "csv"]) {
      const filename = path.join(folder, `artificial.${format}`);
      await desktop.evaluate(({ dialog }, file) => {
        dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [file] })) as typeof dialog.showOpenDialog;
      }, filename);
      if (format === "xlsx") {
        const fileMenu = page.getByRole("button", { name: "檔案", exact: true });
        await fileMenu.click();
        await expect(fileMenu).toHaveAttribute("aria-expanded", "false");
        const menuLabels = await desktop.evaluate(({ BrowserWindow }) => {
          const menu = (globalThis as typeof globalThis & { capturedMenu: Electron.Menu }).capturedMenu;
          const item = menu.getMenuItemById("open")!;
          item.click(item, BrowserWindow.getAllWindows()[0], {});
          return menu.items.filter(entry => entry.type !== "separator").map(entry => entry.label);
        });
        expect(menuLabels).toEqual(["開啟資料或文件", "載入人工範例", "關閉視窗"]);
      } else {
        await page.keyboard.press("Control+o");
      }
      await expect(page.locator("#records")).toContainText(`artificial.${format} · 3 筆`);
      await expect(preview).toContainText(`artificial.${format}`);
      await expect(preview.getByLabel("預覽資料列")).toHaveValue("1");
      await expect(page.locator(".records-table")).not.toContainText("ARTIFICIAL");
      await page.getByRole("button", { name: "選取第 2 筆" }).click();
      await expect(page.getByLabel("指定資料列")).toHaveValue("2");
      await expect(preview.getByLabel("預覽資料列")).toHaveValue("2");
      await expect(page.locator(".records-table tr.selected")).toContainText("0");
      await page.getByRole("button", { name: "前往預測", exact: true }).click();
      await expect(records).toBeHidden();
      await page.getByRole("button", { name: "執行預測", exact: true }).click();
      await expect(page.getByTestId("score")).toHaveText(fixture.score.toFixed(6));
      await expect(page.getByTestId("threshold")).toHaveText(fixture.threshold.toFixed(6));
      await expect(page.getByRole("heading", { name: "SHAP 特徵貢獻" })).toBeVisible();
      const actual = await page.evaluate(() => (window as Window & { esur: WorkbenchApi }).esur.predict(2));
      expect(actual.score).toBeCloseTo(fixture.score, 12);
      expect(actual.threshold).toBe(fixture.threshold);
      expect(actual.raw).toBeCloseTo(fixture.raw, 12);
      expect(actual.positive).toBe(fixture.positive);
      expect(actual.featureOrder).toEqual(fixture.featureOrder);
      expect(actual.reconstructed).toBeCloseTo(actual.raw, 12);
      expect(actual.groups).toHaveLength(Object.keys(fixture.groups).length);
      for (const group of actual.groups) expect(group.value).toBeCloseTo(fixture.groups[group.name], 12);
    }

    await page.getByRole("button", { name: "資料列", exact: true }).click();
    await expect(page.getByTestId("score")).toBeHidden();
    await records.getByText("鄰近資料列").click();
    await expect(preview.getByRole("columnheader", { name: "VS_pulse1", exact: true })).toBeAttached();
    await expect(preview.locator('tr[data-current="true"]').getByRole("cell", { name: "108", exact: true })).toBeAttached();
    await expect(preview.locator('tr[data-current="true"]').getByRole("cell", { name: "98", exact: true })).toBeAttached();
    expect(await preview.evaluate(element => element.getBoundingClientRect().right <= window.innerWidth)).toBe(true);
    expect(await page.locator(".metric-grid strong").evaluateAll(values =>
      values.every(value => value.scrollWidth <= value.clientWidth))).toBe(true);
    await records.evaluate(element => element.scrollIntoView({ block: "start" }));
    for (const [theme, color] of [["light", "rgb(255, 255, 255)"], ["dark", "rgb(25, 25, 25)"]] as const) {
      const viewMenu = page.getByRole("button", { name: "檢視", exact: true });
      await viewMenu.click();
      await expect(viewMenu).toHaveAttribute("aria-expanded", "false");
      const appearance = await desktop.evaluate(({ BrowserWindow }, themeId) => {
        const menu = (globalThis as typeof globalThis & { capturedMenu: Electron.Menu }).capturedMenu;
        const settings = menu.items.find(item => item.label === "外觀")!.submenu!;
        const selectedTheme = settings.getMenuItemById(themeId)!;
        selectedTheme.click(selectedTheme, BrowserWindow.getAllWindows()[0], {});
        return settings.items.map(item => item.label);
      }, theme);
      expect(appearance).toEqual(["跟隨系統", "淺色", "暗色"]);
      await expect(page.locator(".workspace-frame")).toHaveCSS("background-color", color);
      await expect(assistant).toHaveCSS("background-color", theme === "dark" ? "rgb(30, 30, 30)" : "rgb(253, 254, 253)");
      if (theme === "dark") {
        await expect(preview).toHaveCSS("background-color", "rgb(25, 25, 25)");
      }
      await page.screenshot({ scale: "css", animations: "disabled" });
      const capture = await desktop.evaluate(async ({ BrowserWindow }) =>
        (await BrowserWindow.getAllWindows()[0].webContents.capturePage()).toPNG().toString("base64"));
      await writeFile(testInfo.outputPath(`${theme}-preview.png`), Buffer.from(capture, "base64"));
    }
    const initialSize = await desktop.evaluate(({ BrowserWindow }) => {
      const win = BrowserWindow.getAllWindows()[0];
      const size = win.getSize();
      win.setSize(1000, 720);
      return size;
    });
    await expect(preview).toHaveCSS("position", "absolute");
    expect(await preview.evaluate(element => {
      const rightEdge = document.getElementById("assistant-panel")!.getBoundingClientRect().right;
      return element.getBoundingClientRect().left >= rightEdge;
    })).toBe(true);
    await desktop.evaluate(({ BrowserWindow }, size) => BrowserWindow.getAllWindows()[0].setSize(size[0], size[1]), initialSize);
    await preview.getByRole("button", { name: "關閉資料預覽" }).click();
    await page.getByRole("button", { name: "訓練方案", exact: true }).click();
    await recent.getByRole("button", { name: "artificial.csv" }).dblclick();
    await expect(preview).toBeVisible();
    await expect(page.getByRole("heading", { name: "訓練方案", level: 1 })).toBeVisible();
    await preview.getByRole("button", { name: "關閉資料預覽" }).click();
    await expect(page.getByRole("complementary", { name: "操作助理" })).toBeVisible();
    await page.getByRole("button", { name: "特徵清單", exact: true }).click();
    await expect(page.getByText(/請先在「開發資料」匯入並檢查資料/)).toBeVisible();
    await page.getByRole("button", { name: "開發資料", exact: true }).click();
    await page.getByRole("button", { name: "產生人工開發資料" }).click();
    await page.getByRole("button", { name: "特徵清單", exact: true }).click();
    await page.getByRole("button", { name: "I1 146" }).click();
    await expect(page.getByText("已選 146／182 欄")).toBeVisible();
    const search = page.getByPlaceholder("搜尋特徵、群組、原始來源");
    await search.fill("hage_y");
    const age = page.locator(".feature-row").filter({ hasText: "hage_y" });
    await age.getByRole("checkbox").uncheck();
    await expect(page.getByText("已選 145／182 欄")).toBeVisible();
    await page.getByRole("checkbox", { name: "只看已選" }).check();
    await expect(age).toHaveCount(0);

    await page.getByRole("button", { name: "模型總覽", exact: true }).click();
    await page.getByRole("button", { name: "本機模型", exact: true }).click();
    await expect(page.getByRole("heading", { name: "本機模型" })).toBeVisible();
    await expect(page.getByRole("button", { name: "前往預測" })).toBeEnabled();
    await page.getByRole("button", { name: "選用", exact: true }).last().click();
    await page.getByRole("button", { name: "資料列", exact: true }).click();
    await expect(page.getByLabel("預測模型")).toHaveValue("demo");
    await expect(page.getByTestId("score")).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await desktop?.close();
    await rm(folder, { recursive: true, force: true });
  }
});
