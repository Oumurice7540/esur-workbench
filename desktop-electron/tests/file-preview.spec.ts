import { workbenchPython } from "./workbench-python";
import { _electron as electron, expect, test } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

test("opens local paths without cloud requests and previews spreadsheets, PDF, TXT and Word", async ({}, testInfo) => {
  const temp = await realpath(os.tmpdir());
  const directory = await mkdtemp(path.join(temp, "esur-file-preview-"));
  const repo = path.dirname(process.cwd());
  const python = workbenchPython;
  execFileSync(python, [path.join(process.cwd(), "tests", "preview_fixture.py"), directory], { timeout: 45_000 });
  const names = (await readdir(directory)).filter(name => /\.(pdf|xlsx|csv|txt|docx?)$/.test(name));
  const original = await Promise.all(names.map(name => readFile(path.join(directory, name))));
  const app = await electron.launch({ args: [process.cwd()], env: {
    ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: testInfo.outputPath("workspace"),
    NKUST_IAI_API_KEY: "preview-regression-only",
  } });
  try {
    await app.evaluate(({ ipcMain }) => {
      ipcMain.removeHandler("workspace:deep-send");
      ipcMain.handle("workspace:deep-send", () => { throw new Error("unexpected cloud call"); });
      ipcMain.removeHandler("workspace:assistant-models");
      ipcMain.handle("workspace:assistant-models", () => ({
        models: ["Furen-max", "Furen-large", "Furen-omni", "Nkust"],
        visionModels: ["Furen-omni", "Nkust"], live: true,
      }));
      ipcMain.removeHandler("workspace:assistant-image");
      ipcMain.handle("workspace:assistant-image", (_event, text, model, image) => ({
        reply: image.startsWith("data:image/png;base64,") ? `辨識測試 · ${model} · ${text}` : "invalid image payload",
      }));
    });
    const page = await app.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible();
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    const pane = page.getByRole("complementary", { name: "資料預覽" });
    const input = page.getByRole("textbox", { name: "助理訊息" });
    async function open(name: string, url = false) {
      const filename = path.join(directory, name);
      await input.fill(url ? pathToFileURL(filename).href : `"${filename}"`);
      await expect(page.getByRole("button", { name: "送出" })).toBeEnabled();
      await input.press("Enter");
      await expect(pane.getByText(name, { exact: true })).toBeVisible();
    }

    await open("人工 文字.txt", true);
    await expect(pane.locator("pre")).toHaveText(/人工測試文字\s+第二行保持純文字/);
    await open("plain.csv");
    await expect(pane.getByRole("cell", { name: "001" })).toBeVisible();
    await expect(pane.getByRole("cell", { name: "hello, world" })).toBeVisible();
    await open("preview.xlsx");
    await expect(pane.getByRole("columnheader", { name: "code", exact: true })).toBeVisible();
    const sheet = pane.locator(".sheet-scroll");
    const origin = await pane.getByRole("cell", { name: "人工資料-9", exact: true }).boundingBox();
    if (!origin) throw new Error("Expected the ninth row to drag");
    await page.mouse.move(origin.x + 15, origin.y + 12);
    await page.mouse.down();
    await page.mouse.move(origin.x + 15, origin.y - 150, { steps: 5 });
    await page.mouse.up();
    expect(await sheet.evaluate(element => element.scrollTop)).toBeGreaterThan(100);
    await sheet.evaluate(element => { element.scrollTop = element.scrollHeight; });
    await expect(pane.getByRole("cell", { name: "人工資料-85", exact: true })).toBeVisible();
    await expect(pane.getByRole("button", { name: "下一組列" })).toHaveCount(0);
    await pane.getByRole("combobox", { name: "工作表", exact: true }).selectOption("1");
    await expect(pane.getByRole("cell", { name: "跨表測試" })).toBeVisible();
    await open("artificial.pdf");
    async function pageImage(number: number) {
      const image = pane.getByRole("img", { name: `第 ${number} 頁` });
      await expect(image).toBeVisible();
      await expect.poll(() => image.evaluate(element => (element as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
    }
    await pageImage(1);
    await pane.getByRole("button", { name: "下一頁" }).click();
    await pageImage(2);
    if (names.includes("artificial.doc")) {
      for (const name of ["artificial.docx", "artificial.doc"]) {
        await open(name);
        await pageImage(1);
      }
    }
    await expect(page.getByText("unexpected cloud call")).toHaveCount(0);
    expect(errors).toEqual([]);
    for (const [index, name] of names.entries()) {
      expect(await readFile(path.join(directory, name))).toEqual(original[index]);
    }
    await app.evaluate(({ dialog }, filename) => {
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [filename] })) as typeof dialog.showOpenDialog;
    }, path.join(directory, "plain.csv"));
    await page.getByRole("button", { name: "加入附件" }).click();
    await expect(page.locator(".composer-attachment strong")).toHaveText("plain.csv");
    await page.getByRole("button", { name: "送出" }).click();
    await expect(pane.getByText("plain.csv", { exact: true })).toBeVisible();
    await expect(page.getByText("unexpected cloud call")).toHaveCount(0);
    const picker = page.getByRole("combobox", { name: "助理模型" });
    await picker.selectOption("Furen-large");
    const bytes = (await readFile(path.join(directory, "artificial.png"))).toString("base64");
    async function paste() {
      await input.evaluate((element, base64) => {
        const transfer = new DataTransfer();
        transfer.items.add(new File([Uint8Array.from(atob(base64), char => char.charCodeAt(0))], "paste.png", { type: "image/png" }));
        element.dispatchEvent(new ClipboardEvent("paste", { bubbles: true, cancelable: true, clipboardData: transfer }));
      }, bytes);
      await expect(page.getByRole("img", { name: "待送圖片" })).toBeVisible();
      await expect(picker).toHaveValue("Furen-omni");
    }
    await paste();
    await page.getByRole("button", { name: "移除附件" }).click();
    await expect(picker).toHaveValue("Furen-large");
    await paste();
    await input.fill("辨識這張圖");
    await page.getByRole("button", { name: "送出" }).click();
    await expect(page.getByText("辨識測試 · Furen-omni · 辨識這張圖")).toBeVisible();
    await expect(picker).toHaveValue("Furen-large");
    await expect(page.locator(".chat-message.user .user-bubble").last()).not.toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
    await expect(page.locator(".chat-message.assistant").last()).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
    await page.screenshot({ scale: "css", animations: "disabled" });
    const capture = await app.evaluate(async ({ BrowserWindow }) =>
      (await BrowserWindow.getAllWindows()[0].webContents.capturePage()).toPNG().toString("base64"));
    await writeFile(testInfo.outputPath("document-preview.png"), Buffer.from(capture, "base64"));
  } finally {
    await app.close();
    const target = await realpath(directory);
    if (path.dirname(target) !== temp || !path.basename(target).startsWith("esur-file-preview-")) {
      throw new Error("Unexpected temporary directory");
    }
    await rm(target, { recursive: true });
  }
});
