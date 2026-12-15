import { _electron as electron, expect, test } from "@playwright/test";
import { mkdir, readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { assistantFixture } from "./assistant-fixture";

test("exports the requested Markdown reply locally and leaves cancellation in chat", async ({}, testInfo) => {
  const folder = testInfo.outputPath("reports");
  await mkdir(folder, { recursive: true });
  const app = await electron.launch({ args: [process.cwd()], env: {
    ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: testInfo.outputPath("workspace"),
    NKUST_IAI_API_KEY: "pdf-regression-only",
  } });
  try {
    const page = await app.firstWindow();
    await app.evaluate(({ dialog, ipcMain }, { directory, fixture }) => {
      let replyCount = 0;
      let saveCount = 0;
      ipcMain.removeHandler("workspace:deep-send");
      ipcMain.handle("workspace:deep-send", (_event, message: string) => {
        if (message.includes("PDF")) return { action: { name: "export_last_reply" } };
        replyCount += 1;
        if (replyCount === 1) return {
          ...fixture,
          reply: "# 人工預測摘要\n\n| 行 | 分類 |\n| --- | --- |\n| 1 | 陰性 |\n\n- **人工範例** [1]",
          sources: [{ id: 1, file: "fixture.md", section: "驗證章節", text: "**僅供測試的參考內文**" }],
        };
        return { ...fixture, reply: "已顯示本機結果。", localReplies: ["## 人工第二則"] };
      });
      ipcMain.removeHandler("workspace:deep-resume");
      ipcMain.handle("workspace:deep-resume", () => ({ ...fixture, reply: "已處理匯出要求。" }));
      ipcMain.removeHandler("workspace:assistant-models");
      ipcMain.handle("workspace:assistant-models", () => ({ models: ["Furen-max"], visionModels: [], live: true }));
      dialog.showSaveDialog = (async () => {
        if (saveCount++ === 0) return { canceled: true, filePath: "" };
        const filename = saveCount === 2 ? "latest.pdf" : "earlier.pdf";
        return { canceled: false, filePath: directory + "/" + filename };
      }) as typeof dialog.showSaveDialog;
    }, { directory: folder, fixture: assistantFixture });

    await expect(page.getByText("本機 Python 就緒")).toBeVisible();
    const send = async (text: string) => {
      const composer = page.getByLabel("助理訊息");
      await composer.fill(text);
      await composer.press("Enter");
    };
    await send("請顯示人工範例");
    await expect(page.getByRole("heading", { name: "人工預測摘要" })).toBeVisible();
    await expect(page.getByRole("table", { name: "" }).filter({ hasText: "陰性" })).toBeVisible();
    await expect(page.locator(".chat-log .assistant-markdown")).toHaveCSS("font-size", "15px");
    await expect(page.locator(".user-bubble")).toHaveCSS("font-size", "15px");
    await expect(page.getByLabel("助理訊息")).toHaveCSS("font-size", "15px");
    await page.getByText("參考來源（1）", { exact: true }).click();
    await page.getByText("[1] 驗證章節", { exact: true }).click();
    await expect(page.getByText("fixture.md", { exact: true })).toBeVisible();
    await expect(page.getByText("僅供測試的參考內文", { exact: true })).toBeVisible();
    await page.getByText("參考來源（1）", { exact: true }).click();
    await send("做成 PDF 報告");
    await expect(page.getByText("已取消 PDF 匯出。")).toBeVisible();
    expect(await readdir(folder)).toEqual([]);

    await send("把上一則回覆轉成 PDF");
    await expect(page.getByText("已儲存 PDF：latest.pdf")).toBeVisible();
    expect((await readFile(path.join(folder, "latest.pdf"))).subarray(0, 5).toString()).toBe("%PDF-");
    await expect(page.getByRole("heading", { name: "人工第二則" })).toHaveCount(0);

    await send("顯示另一則人工訊息");
    await expect(page.getByRole("heading", { name: "人工第二則" })).toBeVisible();
    await expect(page.getByText("本機結果", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "匯出這則回覆為 PDF" }).first().click();
    await expect(page.getByText("已儲存 PDF：earlier.pdf")).toBeVisible();
    expect((await readFile(path.join(folder, "earlier.pdf"))).subarray(0, 5).toString()).toBe("%PDF-");
  } finally {
    await app.close();
  }
});
