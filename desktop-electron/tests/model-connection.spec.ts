import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { createServer } from "node:http";
import { mkdtemp, readFile, realpath, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

test("custom model settings persist and send only the current text to the configured local service", async () => {
  const root = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-model-profile-"));
  const calls: { url?: string; body: { model: string; messages: { role: string; content: string }[] }; authorized: boolean }[] = [];
  const dummy = "fixture-model-connector-key";
  const server = createServer((req, res) => {
    let body = "";
    req.on("data", chunk => { body += chunk; });
    req.on("end", () => {
      calls.push({ url: req.url, body: JSON.parse(body), authorized: req.headers.authorization === `Bearer ${dummy}` });
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({ choices: [{ message: { content: "本機模型收到文字。" } }] }));
    });
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("Cannot start synthetic endpoint.");
  const base = `http://127.0.0.1:${address.port}/v1`;
  const env = { ...process.env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: root,
    LOCALAPPDATA: path.join(root, "localappdata"), NKUST_IAI_API_KEY: "",
    ESUR_WORKBENCH_PYTHON: process.env.ESUR_WORKBENCH_PYTHON || path.join(process.env.LOCALAPPDATA!, "ESURWorkbench/python-runtime/Scripts/python.exe"),
  };
  let app: ElectronApplication | undefined;
  async function boot() {
    app = await electron.launch({ args: [process.cwd()], env });
    const page = await app.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    return page;
  }
  try {
    let page = await boot();
    await page.getByRole("button", { name: "設定", exact: true }).click();
    await page.getByRole("button", { name: "模型接入", exact: true }).click();
    const panel = page.getByRole("region", { name: "模型接入" });
    await panel.getByLabel("助理模型來源").selectOption("cloud");
    await panel.getByLabel("API 基底網址").fill(base);
    await panel.getByLabel("模型 ID").fill("test:tag");
    await panel.getByRole("button", { name: "儲存並使用" }).click();
    await expect(panel.getByRole("alert")).toContainText("HTTPS");
    expect(calls).toHaveLength(0);
    await panel.getByLabel("助理模型來源").selectOption("local");
    await panel.getByLabel("API 基底網址").fill(base);
    await panel.getByLabel("模型 ID").fill("test:tag");
    await panel.getByLabel("API 金鑰", { exact: true }).fill(dummy);
    await panel.getByRole("button", { name: "儲存並使用" }).click();
    await expect(panel.getByRole("status")).toContainText("已儲存");
    expect(calls).toHaveLength(0);
    expect(await readFile(path.join(root, "model-connection.json"), "utf8")).not.toContain(dummy);
    await panel.getByRole("button", { name: "測試模型連線" }).click();
    await expect(panel.getByRole("status")).toContainText("模型連線成功");
    expect(calls[0]).toMatchObject({ url: "/v1/chat/completions", authorized: true, body: { model: "test:tag" } });
    await app!.close();
    app = undefined;

    page = await boot();
    await expect(page.locator(".composer-model")).toHaveText("test:tag");
    const input = page.getByLabel("助理訊息");
    await input.fill("這是重開後的人工問答。");
    await input.press("Enter");
    await expect(page.getByText("本機模型收到文字。")).toBeVisible();
    expect(calls[1]).toEqual({ url: "/v1/chat/completions", authorized: true,
      body: { model: "test:tag", messages: [{ role: "user", content: "這是重開後的人工問答。" }], stream: false } });
    await input.fill("第二次人工問答。");
    await input.press("Enter");
    await expect.poll(() => calls.length).toBe(3);
    expect(calls[2].body.messages).toEqual([{ role: "user", content: "第二次人工問答。" }]);
  } finally {
    await app?.close();
    await new Promise<void>(resolve => server.close(() => resolve()));
    await rm(root, { recursive: true, force: true }).catch(() => undefined);
  }
});
