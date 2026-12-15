import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

test("verifies redesigned navigation, 6-step manual training on dirty & clean CSVs, prediction, and AI autonomous training", async () => {
  test.setTimeout(240_000);
  const repo = path.resolve(process.cwd(), "..");
  const dirtyCsv = path.join(repo, "examples", "esur_synthetic_dirty_4000.csv");
  const cleanCsv = path.join(repo, "examples", "esur_synthetic_training_4000.csv");
  const root = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-manual-ai-e2e-"));
  const workspace = path.join(root, "workspace");
  const smallAiCsv = path.join(root, "ai_artificial.csv");
  await writeFile(
    smallAiCsv,
    "outcome,patient_id,reading,category\n" + Array.from({ length: 120 }, (_, i) =>
      `${i % 2},AI${Math.floor(i / 2)},${(i % 2) * 80 + (i % 7)},G${i % 3}`).join("\n"),
    "utf8",
  );

  const env = {
    ...process.env,
    ESUR_ELECTRON_TEST: "1",
    ESUR_ELECTRON_PRIVATE: workspace,
    LOCALAPPDATA: path.join(root, "appdata"),
    NKUST_IAI_API_KEY: "",
    ESUR_WORKBENCH_PYTHON: process.env.ESUR_WORKBENCH_PYTHON ||
      path.join(process.env.LOCALAPPDATA!, "ESURWorkbench/python-runtime/Scripts/python.exe"),
  };

  let app: ElectronApplication | undefined;
  async function boot(dialogFiles: string[]) {
    const desktop = await electron.launch({ args: [process.cwd()], env });
    await desktop.evaluate(({ dialog }, paths) => {
      dialog.showOpenDialog = (async () => {
        const next = paths.shift();
        return { canceled: !next, filePaths: next ? [next] : [] };
      }) as typeof dialog.showOpenDialog;
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    }, dialogFiles);
    const page = await desktop.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible({ timeout: 25_000 });
    return { desktop, page };
  }

  try {
    // 1. Launch app with dialog queue: dirty CSV -> clean CSV -> AI artificial CSV
    const first = await boot([dirtyCsv, cleanCsv, smallAiCsv]);
    app = first.desktop;
    const page = first.page;

    // ---- Acceptance 1: Navigation under 訓練方案 has ONLY 手動訓練 and AI 自主訓練 ----
    await page.locator("#nav-train").click();
    const trainNav = page.getByRole("group", { name: "訓練方案子項" });
    await expect(trainNav.getByRole("button")).toHaveText(["手動訓練", "AI 自主訓練"]);

    // ---- Acceptance 2: Import examples/esur_synthetic_dirty_4000.csv (UTF-8, header row 2) ----
    await page.getByTestId("manual-choose-file").click();
    await expect(page.getByLabel("檔案編碼")).toHaveValue("utf-8-sig");
    await expect(page.getByLabel("表頭列")).toHaveValue("2");
    // Right-hand read-only preview must show original row 1 before header!
    const preview = page.locator("#dataset-preview");
    await expect(preview).toBeVisible();
    await expect(preview).toContainText("SYNTHETIC ONLY - deliberately corrupted ESUR demo");
    await page.getByRole("button", { name: "下一步：資料清洗" }).click();
    await page.locator("#manual-clean-preview").click();
    const cleanReport = page.getByRole("region", { name: "步驟 2：資料清洗" });
    await expect(cleanReport.getByTestId("cleaning-total")).toHaveText("4,000");
    await expect(cleanReport.getByTestId("cleaning-accepted")).toHaveText("2,850");
    await expect(cleanReport.getByTestId("cleaning-quarantined")).toHaveText("1,150");
    await expect(cleanReport).not.toContainText("五折病患分組通過");
    await page.locator("#manual-clean-continue").click();
    // Directly carries retained data into Step 3 without re-picking file
    await expect(page.getByRole("heading", { name: /步驟 3／6 · 資料前處理/ })).toBeVisible({ timeout: 30_000 });

    // ---- Acceptance 3: Import examples/esur_synthetic_training_4000.csv and complete all 6 steps ----
    await page.getByRole("navigation", { name: "手動訓練步驟" }).getByRole("button", { name: /匯入訓練資料/ }).click();
    await page.getByTestId("manual-choose-file").click();
    await expect(page.getByLabel("表頭列")).toHaveValue("1");
    await expect(page.getByLabel("結果欄", { exact: true })).toHaveValue("OPwithin72hr");
    await expect(page.getByLabel("病患分組欄", { exact: true })).toHaveValue("patient_id");
    await page.getByRole("button", { name: "下一步：資料清洗" }).click();
    await expect(page.locator("#manual-basic-continue")).toBeVisible();
    await page.locator("#manual-basic-continue").click();
    await expect(page.getByRole("heading", { name: /步驟 3／6 · 資料前處理/ })).toBeVisible({ timeout: 30_000 });

    // Step 3: Set age_years to categorical and missing strategy to median
    await page.getByLabel("缺值處理規則").selectOption("median");
    await page.getByLabel("age_years 欄位型態").selectOption("categorical");
    await page.getByRole("button", { name: "確認前處理規則並前往資料拆分" }).click();

    // Step 4: Patient-grouped 80/20 split
    await expect(page.getByRole("heading", { name: /步驟 4／6 · 資料拆分/ })).toBeVisible();
    await page.locator("#manual-split-button").click();
    const splitBox = page.getByRole("status", { name: "資料拆分結果" });
    await expect(splitBox).toContainText("病患重疊數：0 位");
    await expect(splitBox).toContainText("開發集");
    await expect(splitBox).toContainText("保留集");
    await page.getByRole("button", { name: "下一步：特徵選取" }).click();

    // Step 5: Feature selection & leakage exclusion
    await expect(page.getByRole("heading", { name: /步驟 5／6 · 特徵選取/ })).toBeVisible();
    await expect(page.getByText(/已排除欄位/)).toContainText("OPwithin72hr");
    await expect(page.getByLabel("選取特徵 OPwithin72hr")).toHaveCount(0);
    await expect(page.getByLabel("選取特徵 patient_id")).toHaveCount(0);
    await expect(page.getByText("手動：類別")).toBeVisible();
    await page.getByRole("button", { name: "下一步：訓練模型" }).click();

    // Step 6: Train CatBoost, verify type override took effect, name & save, and predict!
    await expect(page.getByRole("heading", { name: /步驟 6／6 · 訓練模型/ })).toBeVisible();
    await page.getByLabel("迭代次數").fill("40");
    await page.getByLabel("樹深度").fill("4");
    await page.getByLabel("學習率").fill("0.08");
    await page.getByLabel("陽性類別權重").fill("2");
    await page.locator("#manual-train-button").click();
    const resultCard = page.getByRole("heading", { name: "保留集評估結果" });
    await expect(resultCard).toBeVisible({ timeout: 60_000 });
    await expect(page.getByText(/age_years=類別/)).toBeVisible();
    await expect(page.getByRole("table", { name: "保留集混淆矩陣" })).toBeVisible();

    // Verify upstream change invalidates trained result cleanly!
    await page.getByRole("navigation", { name: "手動訓練步驟" }).getByRole("button", { name: /資料拆分/ }).click();
    await page.getByLabel("亂數種子").fill("20260915");
    await expect(page.getByRole("navigation", { name: "手動訓練步驟" }).getByRole("button", { name: /訓練模型/ }))
      .toContainText("待重新確認");
    await page.locator("#manual-split-button").click();
    await expect(page.getByRole("status", { name: "資料拆分結果" })).toContainText("病患重疊數：0 位");
    await page.getByRole("button", { name: "下一步：特徵選取" }).click();
    await page.getByRole("button", { name: "下一步：訓練模型" }).click();
    await page.locator("#manual-train-button").click();
    await expect(page.getByRole("heading", { name: "保留集評估結果" })).toBeVisible({ timeout: 60_000 });

    // Save model and go to prediction
    await page.getByLabel("模型名稱").fill("人工手動驗收模型");
    await page.locator("#manual-save-predict-button").click();
    await expect(page.locator("#active-model")).toContainText("人工手動驗收模型");

    // Verify saved bundle on disk records manual type override & preprocessing
    const activeId = await page.locator("#active-model").inputValue();
    expect(activeId.startsWith("manual-")).toBe(true);
    const savedBundle = JSON.parse(
      await readFile(path.join(workspace, "manual-models", activeId, "bundle", "bundle.json"), "utf8"),
    );
    expect(savedBundle.feature_types.age_years).toBe("categorical");
    expect(savedBundle.missing_strategy).toBe("median");

    // Run one prediction using manual input on the saved manual model (single-page 模型預測)
    await expect(page.getByRole("tab", { name: "手動輸入" })).toHaveAttribute("aria-selected", "true");
    await page.getByRole("textbox", { name: /age_years/ }).fill("62");
    await page.getByRole("textbox", { name: /sex/ }).fill("M");
    await page.getByRole("textbox", { name: /triage_level/ }).fill("T2");
    await page.getByRole("textbox", { name: /systolic_bp/ }).fill("130");
    await page.getByRole("textbox", { name: /diastolic_bp/ }).fill("80");
    await page.getByRole("textbox", { name: /heart_rate/ }).fill("95");
    await page.getByRole("button", { name: "執行預測" }).click();
    await expect(page.getByRole("heading", { name: "判定依據" })).toBeVisible();
    await expect(page.getByTestId("score")).toBeVisible();
    await expect(page.getByTestId("threshold")).toBeVisible();

    // ---- Acceptance 4: AI 自主訓練 — run a new task on artificial data, then reopen app & view existing task ----
    await page.locator("#nav-train").click();
    await trainNav.getByRole("button", { name: "AI 自主訓練", exact: true }).click();
    await page.getByRole("button", { name: "建立新任務", exact: true }).click();
    const wizard = page.getByRole("region", { name: "訓練精靈" });
    await wizard.getByRole("button", { name: "選擇 CSV 或 Excel" }).click();
    await wizard.getByLabel("結果欄").selectOption("outcome");
    await wizard.getByLabel("病患分組欄").selectOption("patient_id");
    await wizard.getByLabel("候選數").fill("3");
    await wizard.getByRole("button", { name: "檢查資料與分折" }).click();
    await wizard.getByRole("button", { name: "確認並開始訓練" }).click();
    const goal = page.getByRole("region", { name: "AI 自主訓練任務" });
    await expect(goal.getByRole("status")).toContainText("已交付", { timeout: 60_000 });
    await app.close();
    app = undefined;

    // Reopen app and confirm existing AI autonomous training task is viewable inside AI 自主訓練!
    const reopened = await boot([]);
    app = reopened.desktop;
    const page2 = reopened.page;
    await page2.locator("#nav-train").click();
    await page2.getByRole("group", { name: "訓練方案子項" }).getByRole("button", { name: "AI 自主訓練", exact: true }).click();
    const goal2 = page2.getByRole("region", { name: "AI 自主訓練任務" });
    await expect(goal2.getByRole("status")).toContainText("已交付", { timeout: 20_000 });
    const review = page2.getByRole("region", { name: "實驗審查與重現" });
    await review.getByRole("button", { name: "重現並核對" }).click();
    await expect(review.getByRole("status")).toContainText("核對通過 · 3 個候選 OOF");
  } finally {
    await app?.close();
    await rm(root, { recursive: true, force: true }).catch(() => undefined);
  }
});
