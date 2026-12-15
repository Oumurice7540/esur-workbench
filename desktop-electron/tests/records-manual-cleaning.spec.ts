import { workbenchPython } from "./workbench-python";
import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, realpath, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

test("predicts directly from records, supports standalone and row-forked manual drafts, and cleans CSV into development data", async () => {
  test.setTimeout(150_000);
  const appDir = process.cwd();
  const repo = path.dirname(appDir);
  const tmpRoot = await realpath(os.tmpdir());
  const folder = await mkdtemp(path.join(tmpRoot, "esur-electron-e2e-"));
  const cleanOutParent = path.join(folder, "clean-out");
  const rawCsvPath = path.join(folder, "artificial_raw.csv");
  const python = workbenchPython;
  const env = {
    ...process.env,
    PYTHONUTF8: "1",
    PYTHONPATH: [repo, path.join(repo,"backend"), path.join(repo, "python-trainer/src"), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
  };

  // Generate both prediction fixture (3-row artificial.csv + expected row 2 score/threshold) and 64-row raw CSV for cleaning
  const fixture = JSON.parse(execFileSync(python, [path.join(appDir, "tests/fixture.py"), folder], {
    cwd: repo, env, encoding: "utf8",
  }));
  execFileSync(python, [
    "-c",
    `import sys; sys.path.insert(0, ${JSON.stringify(path.join(appDir, "tests"))}); `
    + `from pathlib import Path; from test_manual_and_cleaning import _write_artificial_raw_csv; `
    + `_write_artificial_raw_csv(Path(${JSON.stringify(rawCsvPath)}), valid_rows=60)`,
  ], { cwd: repo, env });

  const originalPredictCsv = await readFile(path.join(folder, "artificial.csv"));
  const originalRawCsv = await readFile(rawCsvPath);
  let desktop: ElectronApplication | undefined;

  try {
    desktop = await electron.launch({
      args: [appDir],
      env: { ...env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: path.join(folder, "workspace") },
    });
    const page = await desktop.firstWindow();
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    await expect(page.getByText("本機 Python 就緒")).toBeVisible();
    await expect(page.getByLabel("預測模型")).toHaveValue(fixture.model);

    // --- Acceptance 2A: Create a standalone manual artificial case BEFORE importing any file ---
    await page.getByRole("button", { name: "手動輸入", exact: true }).click();
    const records = page.locator("#records");
    await expect(records).toHaveAttribute("data-source-mode", "manual");
    await expect(records.locator(".source-banner")).toContainText("手動草稿");
    await expect(records.locator(".field-coverage")).toContainText("已填 0 / 143 欄");

    // Verify blank vs numeric 0 separation
    const ageInput = records.locator('[data-field="hage_y"] input');
    await ageInput.fill("0");
    await expect(records.locator('[data-field="hage_y"] .zero-badge')).toHaveText("已填 0");
    await expect(records.locator(".field-coverage")).toContainText("已填 1 / 143 欄");
    await expect(records.locator(".field-coverage")).toContainText("缺失 142");

    // Fill categorical & binary fields using existing rules
    await records.locator('[data-field="TRI_triageid"] input').fill("2");
    await records.getByRole("tab", { name: "診斷與檢查" }).click();
    await records.locator('[data-field="ER_hicd10_0"] input').fill("K35.80");
    await records.locator('[data-field="IMG_CT"] select').selectOption("1");
    await records.locator('[data-field="consult"] select').selectOption("0");
    await expect(records.locator('[data-field="consult"] .zero-badge')).toHaveText("已填 0");
    await expect(records.locator(".field-coverage")).toContainText("已填 5 / 143 欄");

    // Predict standalone manual case directly from 資料列 -> auto-switches to 預測與解釋
    await page.locator("#records-predict-button").click();
    await expect(records).toBeHidden();
    const resultPanel = page.locator("#result");
    await expect(resultPanel).toBeVisible();
    await expect(resultPanel).toContainText("手動草稿（人工案例）");
    await expect(page.getByTestId("score")).toBeVisible();
    await expect(page.getByTestId("threshold")).toBeVisible();
    await expect(page.getByRole("heading", { name: "SHAP 特徵貢獻" })).toBeVisible();

    // --- Acceptance 1: Import data, select row 2, click 執行預測 directly on 資料列 ---
    const predictCsvPath = path.join(folder, "artificial.csv");
    await desktop.evaluate(({ dialog }, filename) => {
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [filename] })) as typeof dialog.showOpenDialog;
    }, predictCsvPath);
    await page.getByRole("button", { name: "匯入檔案" }).click();
    await expect(records).toBeVisible();
    await expect(records).toHaveAttribute("data-source-mode", "original");
    await expect(records).toContainText("artificial.csv · 3 筆");
    await records.getByRole("button", { name: "下一筆" }).click();
    await expect(records.getByLabel("指定資料列")).toHaveValue("2");
    await records.getByRole("tab", { name: "基本與檢傷" }).click();
    await expect(records.locator('[data-field="hage_y"] dd')).toHaveText("0");

    // Click 執行預測 directly inside 資料列 subpage -> auto-navigates to 預測與解釋 with exact row 2 results
    await page.locator("#records-predict-button").click();
    await expect(records).toBeHidden();
    await expect(resultPanel).toBeVisible();
    await expect(resultPanel).toContainText("第 2 筆");
    await expect(page.getByTestId("score")).toHaveText(fixture.score.toFixed(6));
    await expect(page.getByTestId("threshold")).toHaveText(fixture.threshold.toFixed(6));
    await expect(page.getByRole("heading", { name: "SHAP 特徵貢獻" })).toBeVisible();

    // --- Acceptance 2B: Fork row 2 into manual draft, edit values, run what-if prediction, then switch back to original row 2 ---
    await page.getByRole("button", { name: "資料列", exact: true }).click();
    await expect(records).toBeVisible();
    await page.locator("#edit-row-draft-button").click();
    await expect(records).toHaveAttribute("data-source-mode", "manual");
    await expect(records.locator(".source-banner")).toContainText("以第 2 筆為底稿試算（已修改 0 欄）");

    // Edit age from 0 -> 78 and clear LAB_WBC to blank (verifying 0 vs blank handling)
    await records.locator('[data-field="hage_y"] input').fill("78");
    await records.getByRole("tab", { name: "檢驗" }).click();
    const wbcInput = records.locator('[data-field="LAB_WBC"] input');
    await expect(wbcInput).toHaveValue("19");
    await wbcInput.fill("");
    await expect(records.locator(".source-banner")).toContainText("已修改 2 欄");

    // Predict modified draft directly from 資料列
    await page.locator("#records-predict-button").click();
    await expect(resultPanel).toBeVisible();
    await expect(resultPanel).toContainText("手動草稿（改自第 2 筆）");
    const modifiedScore = await page.getByTestId("score").textContent();
    expect(modifiedScore).not.toBe(fixture.score.toFixed(6));

    // Switch back to original row 2 -> original values remain intact & file on disk unchanged
    await page.getByRole("button", { name: "資料列", exact: true }).click();
    await page.locator("#back-to-original-button").click();
    await expect(records).toHaveAttribute("data-source-mode", "original");
    await records.getByRole("tab", { name: "基本與檢傷" }).click();
    await expect(records.locator('[data-field="hage_y"] dd')).toHaveText("0");
    await records.getByRole("tab", { name: "檢驗" }).click();
    await expect(records.locator('[data-field="LAB_WBC"] dd')).toHaveText("19");
    expect(await readFile(predictCsvPath)).toEqual(originalPredictCsv);

    // --- Acceptance 3: 訓練方案 → 資料清洗 -> 試跑 -> 匯出 -> 帶入開發資料 -> 檢查資料與資料品質報告 ---
    await page.getByRole("button", { name: "訓練方案", exact: true }).click();
    await page.getByRole("button", { name: "資料清洗", exact: true }).click();
    const cleaning = page.locator("#cleaning-panel");
    await expect(cleaning).toBeVisible();

    // Select raw CSV
    await desktop.evaluate(({ dialog }, filename) => {
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [filename] })) as typeof dialog.showOpenDialog;
    }, rawCsvPath);
    await cleaning.locator("#cleaning-choose-source").click();
    await expect(cleaning).toContainText("artificial_raw.csv");

    // Select clean local output parent folder
    await desktop.evaluate(({ dialog }, outDir) => {
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [outDir] })) as typeof dialog.showOpenDialog;
    }, cleanOutParent);
    await cleaning.locator("#cleaning-choose-destination").click();
    await cleaning.getByLabel("輸出子資料夾名稱").fill("e2e-cleaned-run");

    // Configure encoding & header row and dry-run
    await cleaning.getByLabel("來源編碼").selectOption("utf-8-sig");
    await cleaning.getByLabel("欄名所在記錄").selectOption("2");
    await expect(cleaning.locator("#cleaning-export-button")).toBeDisabled();
    await cleaning.locator("#cleaning-preview-button").click();
    await expect(cleaning.getByTestId("cleaning-total")).toHaveText("64");
    await expect(cleaning.getByTestId("cleaning-accepted")).toHaveText("60");
    await expect(cleaning.getByTestId("cleaning-quarantined")).toHaveText("4");
    await expect(cleaning).not.toContainText("五折病患分組通過");
    const reasonTable = cleaning.getByRole("table", { name: "隔離原因統計" });
    await expect(reasonTable).toContainText("PATIENT_ID_MISSING");
    await expect(reasonTable).toContainText("TARGET_MISSING_OR_INVALID");
    await expect(reasonTable).toContainText("SURGERY_INTERVAL_NEGATIVE");
    await expect(reasonTable).toContainText("FEATURE_NUMERIC_UNRESOLVED");

    // Export cleaned bundle to new folder
    await expect(cleaning.locator("#cleaning-export-button")).toBeEnabled();
    await cleaning.locator("#cleaning-export-button").click();
    const exportBanner = cleaning.getByRole("region", { name: "匯出結果" });
    await expect(exportBanner).toBeVisible();
    await expect(exportBanner).toContainText("prepared.csv");
    await expect(exportBanner).toContainText("quarantine.csv");

    // Verify exported files on disk and untouched source CSV
    const exportedDir = path.join(cleanOutParent, "e2e-cleaned-run");
    const preparedLines = (await readFile(path.join(exportedDir, "prepared.csv"), "utf8")).trim().split(/\r?\n/);
    const quarantineLines = (await readFile(path.join(exportedDir, "quarantine.csv"), "utf8")).trim().split(/\r?\n/);
    expect(preparedLines).toHaveLength(61); // header + 60 accepted candidates
    expect(quarantineLines).toHaveLength(5); // header + 4 quarantined records
    expect(quarantineLines.join("\n")).toContain("PATIENT_ID_MISSING");
    expect(quarantineLines.join("\n")).toContain("FEATURE_NUMERIC_UNRESOLVED");
    expect(await readFile(rawCsvPath)).toEqual(originalRawCsv);

    // Load exported prepared.csv into 開發資料 and pass existing inspection + 資料品質報告
    await cleaning.locator("#cleaning-load-dev-button").click();
    await expect(page.getByRole("heading", { name: "開發資料", exact: true })).toBeVisible();
    await expect(page.getByText("e2e-cleaned-run / prepared.csv")).toBeVisible();
    await expect(page.getByRole("combobox", { name: "結果欄", exact: true })).toHaveValue("OPwithin72hr");
    await expect(page.getByRole("combobox", { name: "病患分組欄", exact: true })).toHaveValue("hisnummark");
    await expect(page.getByRole("combobox", { name: "就診識別欄（選填）", exact: true })).toHaveValue("hcaseno");
    await page.getByRole("button", { name: "檢查資料", exact: true }).click();
    await expect(page.getByText("資料檢查通過", { exact: true })).toBeVisible();
    await expect(page.getByText("60 筆 · 30 筆陽性")).toBeVisible();
    await page.getByText("資料品質報告", { exact: true }).click();
    await expect(page.getByText("疑似位移 0 筆")).toBeVisible();
    await expect(page.getByText("重複就診候選 0 組")).toBeVisible();

    expect(errors).toEqual([]);
  } finally {
    await desktop?.close();
    await rm(folder, { recursive: true, force: true });
  }
});
