import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

test("Group D & E E2E: synthetic composite multi-stage, Rescue/Veto score-decision consistency, env error UI, CSV export & delete", async () => {
  test.setTimeout(120_000);
  const temp = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-composite-e2e-"));
  const privateDir = path.join(temp, "workspace");
  const repoRoot = path.resolve(process.cwd(), "..");
  const pyExe = process.env.ESUR_WORKBENCH_PYTHON ||
    path.join(process.env.LOCALAPPDATA!, "ESURWorkbench/python-runtime/Scripts/python.exe");
  const pyPath = [
    repoRoot,
    path.join(repoRoot, "backend"),
    path.join(repoRoot, "desktop-electron", "tests"),
    path.join(repoRoot, "python-trainer", "src"),
  ].join(path.delimiter);

  const seedScript = `
from pathlib import Path
from backend import Workbench
from synthetic_composite_test_adapter import create_synthetic_composite_bundle, register_test_adapters

register_test_adapters()
wb = Workbench()

comp_dir = create_synthetic_composite_bundle(
    Path(r"${temp}") / "comp-routed",
    name="人工複合分流模型",
    version="1.2.0",
    mode="composite_routed",
)
wb.import_model({"path": str(comp_dir)})
comp_id = wb.active_model

cls_dir = create_synthetic_composite_bundle(
    Path(r"${temp}") / "cls-only",
    name="純規則分類模型",
    version="1.0.0",
    mode="classification_only",
    thresholds={},
)
wb.import_model({"path": str(cls_dir)})

bad_env_dir = create_synthetic_composite_bundle(
    Path(r"${temp}") / "bad-env",
    name="套件版本不符模型",
    version="1.0.0",
    mode="single_stage",
    runtime={"runtime_id": "default", "gpu_required": False, "python_packages": ["numpy>=9999"]},
)
wb.import_model({"path": str(bad_env_dir)})

# Keep composite routed model active at startup
wb.model({"id": comp_id})
`;

  execFileSync(pyExe, ["-c", seedScript], {
    env: {
      ...process.env,
      PYTHONPATH: pyPath,
      ESUR_ELECTRON_TEST: "1",
      ESUR_ENABLE_TEST_COMPOSITE_ADAPTER: "1",
      ESUR_ELECTRON_PRIVATE: privateDir,
    },
    stdio: "pipe",
  });

  const batchCsv = path.join(temp, "composite_batch.csv");
  await writeFile(
    batchCsv,
    "case_id,age_years,lab_wbc,dx_block\n"
      + "C_RESCUE,45,9,RESCUE_CASE\n"
      + "C_VETO,45,9,VETO_CASE\n"
      + "C_LAB_MINUS,60,,S00\n"
      + "C_LAB_NEG,35,8,J06\n",
    "utf8",
  );
  const exportCsv = path.join(temp, "exported_composite.csv");

  const env = {
    ...process.env,
    NKUST_IAI_API_KEY: "",
    ESUR_ELECTRON_TEST: "1",
    ESUR_ENABLE_TEST_COMPOSITE_ADAPTER: "1",
    ESUR_ELECTRON_PRIVATE: privateDir,
    ESUR_WORKBENCH_PYTHON: pyExe,
  };

  let app: ElectronApplication | undefined;
  try {
    app = await electron.launch({ args: [process.cwd()], env });
    const page = await app.firstWindow();
    await page.setViewportSize({ width: 1360, height: 860 });

    // 1. Dynamic Input Schema for composite model (age_years, lab_wbc, dx_block dropdown)
    await expect(page.locator("#active-model")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText("人工複合分流模型 · 3 個特徵")).toBeVisible();
    await expect(page.getByText("多組門檻")).toBeVisible();

    // 2. D01 in real Electron UI: score = 0.32 < threshold = 0.50, final decision = 陽性 (Stage 2 Rescue)
    await page.locator("label.control", { hasText: "年齡" }).locator("input").fill("45");
    await page.locator("label.control", { hasText: "白血球" }).locator("input").fill("9");
    await page.locator("label.control", { hasText: "主診斷碼" }).locator("select").selectOption("RESCUE_CASE");
    await page.locator("#predict-button").click();

    await expect(page.getByTestId("score")).toHaveText("0.320000", { timeout: 15_000 });
    await expect(page.getByTestId("threshold")).toHaveText("0.500000");
    await expect(page.getByTestId("prediction-label")).toHaveText("陽性");
    await expect(page.getByTestId("result-route")).toContainText("LAB+ 第二階段救援");
    await expect(page.getByTestId("result-final-stage")).toHaveText("Stage 2 Rescue");
    await expect(page.getByTestId("decision-reason")).toContainText("Rescue");
    await expect(page.getByTestId("decision-reason")).not.toContainText("分數達到門檻");
    // Multi-stage table renders both stages
    await expect(page.locator("#stages tbody tr")).toHaveCount(2);

    // 3. D02 in real Electron UI: score = 0.80 > threshold = 0.50, final decision = 陰性 (Safety Veto)
    await page.locator("label.control", { hasText: "主診斷碼" }).locator("select").selectOption("VETO_CASE");
    await page.locator("#predict-button").click();
    await expect(page.getByTestId("score")).toHaveText("0.800000", { timeout: 15_000 });
    await expect(page.getByTestId("prediction-label")).toHaveText("陰性");
    await expect(page.getByTestId("result-route")).toContainText("安全排除覆寫");
    await expect(page.getByTestId("decision-reason")).toContainText("排除規則");

    // 4. Batch prediction + CSV export verifying Adapter classification preserved
    await page.locator("#predict-tab-batch").click();
    await app.evaluate(({ dialog }, targetPath) => {
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [targetPath] })) as typeof dialog.showOpenDialog;
    }, batchCsv);
    await page.locator("#import-file-button").click();
    await expect(page.getByText("欄位相容")).toBeVisible({ timeout: 15_000 });
    await page.locator("#batch-predict-button").click();

    await expect(page.getByTestId("batch-total")).toHaveText("4", { timeout: 15_000 });
    await expect(page.getByTestId("batch-positives")).toContainText("2");
    await expect(page.getByTestId("batch-negatives")).toContainText("2");
    await expect(page.getByTestId("batch-threshold")).toHaveText("多組門檻");

    // Inspect row 1 (RESCUE_CASE) from batch table -> preserves score=0.32, positive=陽性, stages & decision reason
    await page.locator(".batch-results tbody tr").first().getByRole("button", { name: "檢視" }).click();
    await expect(page.getByTestId("score")).toHaveText("0.320000");
    await expect(page.getByTestId("prediction-label")).toHaveText("陽性");
    await expect(page.getByTestId("decision-reason")).toContainText("Rescue");

    // Export CSV and verify exact file contents
    await app.evaluate(({ dialog }, outPath) => {
      dialog.showSaveDialog = (async () => ({ canceled: false, filePath: outPath })) as typeof dialog.showSaveDialog;
    }, exportCsv);
    await page.getByRole("button", { name: "匯出結果 CSV" }).click();
    await expect(page.getByText("已匯出 4 筆預測結果")).toBeVisible({ timeout: 15_000 });

    const csvText = await readFile(exportCsv, "utf8");
    const lines = csvText.replace(/^\uFEFF/, "").trim().split(/\r?\n/);
    expect(lines.length).toBe(5);
    expect(lines[1]).toContain("C_RESCUE");
    expect(lines[1]).toContain(",1,陽性");
    expect(lines[2]).toContain("C_VETO");
    expect(lines[2]).toContain(",0,陰性");

    // 5. Switch to classification-only model -> clears stale results, shows 無固定門檻, predicts without score
    const clsVal = await page.locator("#active-model option", { hasText: "純規則分類模型" }).getAttribute("value");
    expect(clsVal).toBeTruthy();
    await page.locator("#active-model").selectOption(clsVal!);
    await expect(page.getByTestId("batch-total")).toHaveCount(0);
    await page.locator("#predict-tab-manual").click();
    await page.locator("label.control", { hasText: "年齡" }).locator("input").fill("72");
    await page.locator("#predict-button").click();
    await expect(page.getByTestId("score")).toHaveText("—", { timeout: 15_000 });
    await expect(page.getByTestId("threshold")).toHaveText("無固定門檻");
    await expect(page.getByTestId("prediction-label")).toHaveText("陽性");

    // 6. Model Overview: verify bad-env model shows 套件版本不相容, disabled select button, and model deletion works
    await page.getByRole("button", { name: "模型總覽" }).click();
    await page.getByRole("button", { name: "本機模型" }).click();
    const badCard = page.locator("article.model-card", { hasText: "套件版本不符模型" });
    await expect(badCard).toBeVisible();
    await expect(badCard.getByText("套件版本不相容", { exact: true })).toBeVisible();
    await expect(badCard.getByRole("button", { name: "選用" })).toBeDisabled();

    // Delete the incompatible model with confirmation
    await app.evaluate(({ dialog }) => {
      dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox;
    });
    await badCard.getByRole("button", { name: "刪除 套件版本不符模型" }).click();
    await expect(page.locator("article.model-card", { hasText: "套件版本不符模型" })).toHaveCount(0, { timeout: 15_000 });
  } finally {
    await app?.close();
    await rm(temp, { recursive: true, force: true });
  }
});
