import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdir, mkdtemp, realpath, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { assistantFixture } from "./assistant-fixture";

test("persists workbench preferences and applies them to chat, layout, reports and new training", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-settings-"));
  const reports = path.join(root, "reports");
  await mkdir(reports);
  const env = { ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: path.join(root, "workspace"),
    NKUST_IAI_API_KEY: "settings-test-only" };
  let app: ElectronApplication | undefined;
  async function boot() {
    app = await electron.launch({ args: [process.cwd()], env });
    await app.evaluate(({ ipcMain, dialog }, { reports, fixture }) => {
      ipcMain.removeHandler("workspace:assistant-models");
      ipcMain.handle("workspace:assistant-models", () => ({
        models: ["Furen-max", "Furen-large", "Furen-omni", "Nkust"], visionModels: ["Furen-omni", "Nkust"], live: true,
      }));
      ipcMain.removeHandler("workspace:deep-send");
      ipcMain.handle("workspace:deep-send", (_event, _text, model) => ({ ...fixture, model, reply: "人工設定驗收回覆" }));
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [reports] })) as typeof dialog.showOpenDialog;
      dialog.showSaveDialog = (async (_window, options) => {
        (globalThis as { reportPath?: string }).reportPath = options.defaultPath;
        return { canceled: true, filePath: "" };
      }) as typeof dialog.showSaveDialog;
    }, { reports, fixture: assistantFixture });
    const page = await app.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    return page;
  }
  try {
    let page = await boot();
    const settings = () => page.getByRole("button", { name: "設定", exact: true });
    const tab = (label: string) => page.getByRole("navigation", { name: "設定分類" }).getByRole("button", { name: label, exact: true });
    const form = (label: string) => page.getByRole("region", { name: label, exact: true });
    await settings().click();
    const appearance = () => form("外觀與版面");
    await appearance().getByLabel("外觀", { exact: true }).selectOption("dark");
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    await appearance().getByLabel("聊天字級").selectOption("18");
    await expect(page.getByLabel("助理訊息")).toHaveCSS("font-size", "18px");
    await appearance().getByLabel("介面縮放").selectOption("110");
    await expect.poll(() => app!.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].webContents.zoomFactor))
      .toBeCloseTo(1.1);
    const divider = () => page.getByRole("separator", { name: "調整助理欄寬度" });
    await divider().press("ArrowRight");
    await expect.poll(() => page.evaluate(async () => (await window.esur.preferences()).widths.assistant ?? 0)).toBeGreaterThan(0);
    const savedWidth = await divider().getAttribute("aria-valuenow");

    await tab("AI 助理").click();
    await form("AI 助理").getByLabel("預設文字模型").selectOption("Furen-large");
    await expect(page.getByLabel("助理模型")).toHaveValue("Furen-large");
    await form("AI 助理").getByLabel("貼圖優先模型").selectOption("Nkust");
    const pointer = form("AI 助理").getByLabel("顯示助理操作提示動畫");
    await pointer.click();
    await expect(pointer).not.toBeChecked();
    await form("AI 助理").getByRole("button", { name: "測試連線" }).click();
    await expect(form("AI 助理").getByRole("status")).toContainText("連線成功");
    const input = () => page.getByLabel("助理訊息");
    await input().fill("人工設定驗收對話");
    await input().press("Enter");
    await expect(page.getByText("人工設定驗收回覆")).toBeVisible();

    await tab("對話與工作區").click();
    await form("對話與工作區").getByLabel("啟動時的對話").selectOption("new");
    await form("對話與工作區").getByRole("button", { name: "選擇資料夾" }).click();
    await expect(form("對話與工作區").getByText(reports)).toBeVisible();
    await page.evaluate(() => window.esur.exportReplyPdf("<p>人工報告</p>"));
    expect(await app!.evaluate(() => (globalThis as { reportPath?: string }).reportPath))
      .toBe(path.join(reports, "ESUR-助理回覆.pdf"));

    await tab("訓練預設").click();
    const training = () => form("訓練預設");
    await training().getByLabel("優先指標").selectOption("recall");
    await training().getByLabel("規劃方式").selectOption("hybrid");
    await training().getByLabel("候選數").fill("8");
    await training().getByLabel("時間上限（分鐘）").fill("45");
    await training().getByLabel("混合規劃請求上限").fill("7");
    await training().getByRole("button", { name: "儲存訓練預設" }).click();
    await expect(training().getByRole("status")).toContainText("已儲存");
    await tab("系統資訊").click();
    await form("系統資訊").getByRole("button", { name: "檢查本機環境" }).click();
    await expect(form("系統資訊").getByText(/Python 3/)).toBeVisible();
    await expect(form("系統資訊").getByText("工作區磁碟可用空間")).toBeVisible();
    await app!.close();
    app = undefined;

    page = await boot();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    await expect(input()).toHaveCSS("font-size", "18px");
    await expect(divider()).toHaveAttribute("aria-valuenow", savedWidth!);
    await expect(page.getByLabel("助理模型")).toHaveValue("Furen-large");
    const saved = await page.evaluate(() => window.esur.preferences());
    expect(saved.imageModel).toBe("Nkust");
    expect(saved.showPointer).toBe(false);
    expect(saved.reportFolder).toBe(reports);
    expect(saved.zoom).toBe(110);
    await input().evaluate(element => {
      const data = new DataTransfer();
      const pixel = atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==");
      data.items.add(new File([Uint8Array.from(pixel, letter => letter.charCodeAt(0))], "人工圖.png", { type: "image/png" }));
      element.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
    });
    await expect(page.getByLabel("助理模型")).toHaveValue("Nkust");
    await page.getByRole("button", { name: "移除附件" }).click();
    await expect(page.getByLabel("助理模型")).toHaveValue("Furen-large");
    await expect(page.getByText("人工設定驗收回覆")).toHaveCount(0);
    await page.getByRole("button", { name: "人工設定驗收對話", exact: true }).click();
    await expect(page.getByText("人工設定驗收回覆")).toBeVisible();
    await page.locator("#nav-train").click();
    await page.getByRole("group", { name: "訓練方案子項" }).getByRole("button", { name: "AI 自主訓練", exact: true }).click();
    await page.getByRole("button", { name: "建立新任務", exact: true }).click();
    const wizard = page.getByRole("region", { name: "訓練精靈" });
    await expect(wizard.getByLabel("目標指標")).toHaveValue("recall");
    await expect(wizard.getByLabel("規劃方式")).toHaveValue("hybrid");
    await expect(wizard.getByLabel("候選數")).toHaveValue("8");
    await expect(wizard.getByLabel("分鐘預算")).toHaveValue("45");
    await expect(wizard.getByLabel("iAI 請求數")).toHaveValue("7");
  } finally {
    await app?.close();
    await rm(root, { recursive: true, force: true }).catch(() => undefined);
  }
});
