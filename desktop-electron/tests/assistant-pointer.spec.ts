import { _electron as electron, expect, test } from "@playwright/test";
import { assistantFixture } from "./assistant-fixture";

test("shows a separate pointer on assistant controls without capturing clicks", async ({}, testInfo) => {
  const desktop = await electron.launch({ args: [process.cwd()], env: {
    ...process.env, ESUR_ELECTRON_TEST: "1", NKUST_IAI_API_KEY: "pointer-test-only",
    ESUR_ELECTRON_PRIVATE: testInfo.outputPath("private"),
  } });
  try {
    await desktop.evaluate(({ ipcMain }, fixture) => {
      const actions = [
        { action: { name: "navigate", page: "train" } },
        { action: { name: "highlight", target: "inspect-training-button" } },
        { ...fixture, reply: "已定位資料檢查。" },
        { action: { name: "start_iteration", engine: "catboost", budget: 4 } },
        { ...fixture, reply: "處理完畢。" },
      ];
      ipcMain.removeHandler("workspace:assistant-models");
      ipcMain.handle("workspace:assistant-models", () => ({ models: ["Furen-max"], visionModels: [], live: true }));
      ipcMain.removeHandler("workspace:deep-send");
      ipcMain.handle("workspace:deep-send", () => actions.shift());
      ipcMain.removeHandler("workspace:deep-resume");
      ipcMain.handle("workspace:deep-resume", () => actions.shift());
    }, assistantFixture);
    const page = await desktop.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible();
    await page.evaluate(() => {
      const pointer = document.querySelector(".assistant-pointer")!;
      const log = document.createElement("output");
      log.id = "cursor-events";
      log.hidden = true;
      document.body.append(log);
      new MutationObserver(() => {
        const target = pointer.getAttribute("data-target");
        if (target) log.textContent += `${target} `;
      }).observe(pointer, { attributeFilter: ["data-target"] });
    });
    const input = page.getByLabel("助理訊息");
    await input.fill("到訓練方案，幫我找資料檢查");
    await input.press("Enter");
    await expect(page.getByText("已定位資料檢查。")).toBeVisible();
    await expect(page.locator("#cursor-events")).toHaveText("nav-train inspect-training-button");
    const cursor = page.locator(".assistant-pointer");
    await expect(cursor).toHaveAttribute("data-target", "inspect-training-button");
    await expect(cursor).toHaveCSS("pointer-events", "none");
    await expect(cursor).toHaveAttribute("aria-hidden", "true");
    await page.locator("#nav-predict").click();
    await expect(page.getByRole("heading", { name: "模型預測", exact: true })).toBeVisible();
    await expect(cursor).toHaveCSS("opacity", "0");
    const training = page.getByRole("group", { name: "訓練方案子項" });
    await expect(page.getByRole("group", { name: "模型預測子項" })).toHaveCount(0);
    await expect(training).toBeVisible();
    await page.getByRole("button", { name: "模型總覽", exact: true }).click();
    await expect(training).toBeVisible();
    await expect(page.getByRole("group", { name: "模型總覽子項" })).toBeVisible();
    const trainingRow = page.getByRole("button", { name: "訓練方案", exact: true });
    await trainingRow.getByText("訓練方案", { exact: true }).click();
    await expect(page.getByRole("heading", { name: "訓練方案", level: 1 })).toBeVisible();
    await expect(trainingRow).toHaveAttribute("aria-expanded", "true");
    await trainingRow.click();
    await expect(trainingRow).toHaveAttribute("aria-expanded", "false");
    await expect(training).toBeHidden();
    await trainingRow.click();
    await training.getByRole("button", { name: "AI 自主訓練", exact: true }).click();
    const wizard = page.getByRole("button", { name: "建立新任務", exact: true });
    await expect(wizard).toBeVisible();
    await expect(page.getByRole("button", { name: /交付訓練|自動迭代/ })).toHaveCount(0);
    await input.fill("開始舊的自動迭代");
    await input.press("Enter");
    await expect(page.getByText("請到「訓練方案 → AI 自主訓練」建立訓練。")).toBeVisible();
    expect((await page.evaluate(() => window.esur.trainingStatus())).status).toBe("idle");
    await expect(page.getByRole("group", { name: "模型總覽子項" })).toBeVisible();
    await trainingRow.click();
    await expect(training).toBeHidden();
    await expect(wizard).toBeVisible();
    await trainingRow.press("Enter");
    await expect(training).toBeVisible();
    await expect(wizard).toBeVisible();
  } finally {
    await desktop.close();
  }
});
