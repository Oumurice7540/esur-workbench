import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { createServer } from "node:http";
import { mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

test("keeps separate conversations on disk and restores plain-text context without replaying local actions", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-conversations-"));
  const localFile = path.join(root, "private-preview.csv");
  await writeFile(localFile, "number,category\n1,A\n", "utf8");
  const requests: Array<{ messages: Array<{ role: string; content: string }> }> = [];
  const server = createServer((request, response) => {
    let raw = "";
    request.on("data", chunk => { raw += chunk; });
    request.on("end", () => {
      const index = requests.push(JSON.parse(raw));
      response.setHeader("Content-Type", "application/json");
      response.end(JSON.stringify({ choices: [{ finish_reason: "stop", message: {
        role: "assistant", content: `本機模擬回覆 ${index}`,
      } }] }));
    });
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", () => resolve()));
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("Mock server failed to bind");
  const env = { ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: path.join(root, "workspace"),
    ESUR_DEEP_AGENT_CLOUD_URL: `http://127.0.0.1:${address.port}/assistant`,
    NKUST_IAI_API_KEY: "local-conversations-test-key" };
  let app: ElectronApplication | undefined;
  async function boot() {
    app = await electron.launch({ args: [process.cwd()], env });
    await app.evaluate(({ ipcMain, dialog }) => {
      ipcMain.removeHandler("workspace:assistant-models");
      ipcMain.handle("workspace:assistant-models", () => ({ models: ["Furen-max"], visionModels: [], live: true }));
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    });
    const page = await app.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    return page;
  }
  try {
    let page = await boot();
    const sidebar = () => page.getByRole("region", { name: "對話紀錄" });
    const log = () => page.locator('[aria-label="助理對話"]');
    async function send(text: string, expected: string) {
      const input = page.getByLabel("助理訊息");
      await input.fill(text);
      await expect(page.getByRole("button", { name: "送出" })).toBeEnabled();
      await input.press("Enter");
      await expect(log().getByText(expected, { exact: true })).toBeVisible({ timeout: 30_000 });
      await expect(page.getByRole("button", { name: "停止", exact: true })).toHaveCount(0);
    }
    await send("第一個主題叫北極星", "本機模擬回覆 1");
    await expect(sidebar().getByRole("button", { name: "第一個主題叫北極星", exact: true })).toBeVisible();
    await send(localFile, "已在右側開啟本機預覽。");
    expect(requests).toHaveLength(1);
    await sidebar().getByRole("button", { name: "重新命名對話" }).click();
    await sidebar().getByRole("textbox", { name: "對話名稱" }).fill("北極星筆記");
    await sidebar().getByRole("button", { name: "儲存" }).click();

    await sidebar().getByRole("button", { name: "開始新對話" }).click();
    await expect(log()).toHaveCount(0);
    await send("第二個主題叫南十字", "本機模擬回覆 2");
    const secondThread = requests[1].messages.filter(message => message.role !== "system");
    expect(secondThread).toHaveLength(1);
    expect(secondThread[0].content.endsWith("第二個主題叫南十字")).toBe(true);
    await sidebar().getByRole("button", { name: "北極星筆記" }).click();
    await expect(log().getByText("本機模擬回覆 1")).toBeVisible();
    await expect(log().getByText("本機模擬回覆 2")).toHaveCount(0);
    await expect(log().getByText("已在右側開啟本機預覽。")).toBeVisible();
    await app!.close();
    app = undefined;

    page = await boot();
    await expect(log().getByText("本機模擬回覆 1")).toBeVisible();
    expect(requests).toHaveLength(2);
    await expect(page.locator("#dataset-preview")).toHaveCount(0);
    await send("我剛才給這個主題取了什麼名字？", "本機模擬回覆 3");
    expect(requests[2].messages.filter(message => message.role !== "system").map(message => message.content))
      .toEqual(["第一個主題叫北極星", "本機模擬回覆 1", "我剛才給這個主題取了什麼名字？"]);
    expect(JSON.stringify(requests)).not.toContain(path.basename(localFile));
    await sidebar().getByRole("searchbox").fill("北極星");
    await expect(sidebar().getByRole("button", { name: "第二個主題叫南十字", exact: true })).toHaveCount(0);
    await sidebar().getByRole("button", { name: "刪除對話" }).click();
    await expect(sidebar().getByRole("button", { name: "北極星筆記" })).toHaveCount(0);
    await expect(log().getByText("本機模擬回覆 2")).toBeVisible();
    await app!.close();
    app = undefined;

    page = await boot();
    await expect(log().getByText("本機模擬回覆 2")).toBeVisible();
    await expect(sidebar().getByRole("button", { name: "北極星筆記" })).toHaveCount(0);
    expect(requests).toHaveLength(3);
  } finally {
    await app?.close();
    await new Promise<void>(resolve => server.close(() => resolve()));
    await rm(root, { recursive: true, force: true }).catch(() => undefined);
  }
});
