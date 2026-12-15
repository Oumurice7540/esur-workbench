import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

test("unified model interface E2E: Model Overview, dynamic schema, compatibility check, and batch prediction", async () => {
  test.setTimeout(120_000);
  const temp = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-umi-e2e-"));
  const privateDir = path.join(temp, "workspace");
  const repoRoot = path.resolve(process.cwd(), "..");
  const pyExe = process.env.ESUR_WORKBENCH_PYTHON ||
    path.join(process.env.LOCALAPPDATA!, "ESURWorkbench/python-runtime/Scripts/python.exe");
  const pyPath = [
    repoRoot,
    path.join(repoRoot, "backend"),
    path.join(repoRoot, "python-trainer", "src"),
  ].join(path.delimiter);

  // Seed one real manual tabular model, one real imported K4 model, and one broken model via Python.
  const seedScript = `
import json
from pathlib import Path
import catboost
from backend import Workbench
from esur_desktop import contract, demo

wb = Workbench()
train_csv = Path(r"${temp}") / "train_seed.csv"
rows = [
    f"{(i // 2) % 2},P{i // 2},{100 + ((i // 2) % 2) * 40 + (i % 5)},{'A' if i % 3 else 'B'}"
    for i in range(120)
]
train_csv.write_text("outcome,patient_id,reading,category\\n" + "\\n".join(rows) + "\\n", encoding="utf-8")
wb.manual_inspect({"path": str(train_csv), "encoding": "utf-8-sig", "headerRow": 1})
wb.manual_clean_apply({
    "mode": "prepared",
    "mapping": {"label": "outcome", "group": "patient_id", "encounter": "", "positive": "1", "negative": "0"},
})
wb.manual_split({"holdoutRatio": 0.2, "seed": 20260914})
wb.manual_train({
    "features": ["reading", "category"],
    "featureTypes": {"reading": "numeric", "category": "categorical"},
    "missingStrategy": "native",
    "hyperparams": {"iterations": 25, "depth": 4, "learningRate": 0.1, "classWeight": 1, "optimizeThreshold": True, "fixedThreshold": 0.5},
})
manual_saved = wb.manual_save({"name": "手動表格模型 A", "activate": True})

# Build and import a synthetic K4 bundle
k4_dir = Path(r"${temp}") / "k4-bundle"
k4_dir.mkdir(parents=True, exist_ok=True)
loaded = demo.load_demo()
loaded.model.save_model(str(k4_dir / "model.cbm"))
model_sha = contract.record.digest(k4_dir / "model.cbm")
fit_id = "b" * 64
prep = {
    "fit_id": fit_id, "model_sha256": model_sha,
    "feature_order": list(loaded.feature_order),
    "categorical_features": list(contract.selected_categories(loaded.feature_order)),
    "icd_reference_sha256": dict(contract.REFERENCE_HASHES),
    "known_icd_levels": {k: sorted(v) for k, v in loaded.known_levels.items()},
}
(k4_dir / "preprocessing.json").write_text(json.dumps(prep, ensure_ascii=False), encoding="utf-8")
thr = {
    "fit_id": fit_id, "model_sha256": model_sha,
    "threshold": float(loaded.provenance.threshold), "comparison": ">=",
    "source": "人工 K4 驗收門檻", "selection_scope": "delivery_oof",
}
(k4_dir / "threshold.json").write_text(json.dumps(thr, ensure_ascii=False), encoding="utf-8")
manifest = {
    "contract": contract.CONTRACT_VERSION, "kind": "delivery",
    "catboost_version": catboost.__version__, "fit_id": fit_id,
    "model_version": "K4-人工相容套件", "is_synthetic": True,
    "sha256": {
        "model.cbm": model_sha,
        "preprocessing.json": contract.record.digest(k4_dir / "preprocessing.json"),
        "threshold.json": contract.record.digest(k4_dir / "threshold.json"),
    },
}
(k4_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
wb.import_model({"path": str(k4_dir)})

# Re-select manual model as active
wb.model({"id": manual_saved["saved"]["id"]})

# Seed one broken model (missing weight file) to verify status display
broken_dir = wb._manual_models_root / "manual-deadbeefdeadbeefdeadbeefdeadbeef"
(broken_dir / "bundle").mkdir(parents=True, exist_ok=True)
(broken_dir / "meta.json").write_text(json.dumps({"id": "manual-deadbeefdeadbeefdeadbeefdeadbeef", "name": "損壞套件展示"}, ensure_ascii=False), encoding="utf-8")
(broken_dir / "bundle" / "bundle.json").write_text(json.dumps({
    "format": 1, "features": ["x1"], "threshold": 0.5,
    "members": [{"engine": "catboost", "categorical": []}],
}, ensure_ascii=False), encoding="utf-8")
`;

  execFileSync(pyExe, ["-c", seedScript], {
    env: {
      ...process.env,
      PYTHONPATH: pyPath,
      ESUR_ELECTRON_TEST: "1",
      ESUR_ELECTRON_PRIVATE: privateDir,
    },
    stdio: "pipe",
  });

  // Batch CSV for the tabular model
  const batchCsv = path.join(temp, "batch_cases.csv");
  await writeFile(batchCsv, "case_id,reading,category\nC1,142,A\nC2,102,B\nC3,,A\n", "utf8");

  const screenshotDir = process.env.ESUR_SCREENSHOT_DIR || "";
  if (screenshotDir) await mkdir(screenshotDir, { recursive: true });

  const env = {
    ...process.env,
    NKUST_IAI_API_KEY: "",
    ESUR_ELECTRON_TEST: "1",
    ESUR_ELECTRON_PRIVATE: privateDir,
    ESUR_WORKBENCH_PYTHON: pyExe,
  };

  let app: ElectronApplication | undefined;
  try {
    app = await electron.launch({ args: [process.cwd()], env });
    const page = await app.firstWindow();
    await page.setViewportSize({ width: 1360, height: 860 });

    // 1. Model Prediction page starts with manual tabular model -> dynamic 2-field form
    await expect(page.locator("#active-model")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText("手動表格模型 A · 2 個特徵")).toBeVisible();

    // Fill manual input & run single prediction
    const readingInput = page.locator("label.control", { hasText: "reading" }).locator("input");
    const categoryInput = page.locator("label.control", { hasText: "category" }).locator("input");
    await readingInput.fill("142");
    await categoryInput.fill("A");
    await page.locator("#predict-button").click();
    await expect(page.getByTestId("score")).toBeVisible({ timeout: 20_000 });
    if (screenshotDir) {
      await page.screenshot({ path: path.join(screenshotDir, "umi_01_predict_manual_tabular.png") });
    }

    // 2. Switch to Batch tab, load batch CSV -> compatibility banner reports compatible with 1 null cell
    await page.locator("#predict-tab-batch").click();
    await app.evaluate(({ dialog }, targetPath) => {
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [targetPath] })) as typeof dialog.showOpenDialog;
    }, batchCsv);
    await page.locator("#import-file-button").click();
    await expect(page.getByText("欄位相容")).toBeVisible({ timeout: 20_000 });
    await expect(page.getByText("含 1 格空值")).toBeVisible();

    await page.locator("#batch-predict-button").click();
    await expect(page.getByTestId("batch-total")).toHaveText("3", { timeout: 20_000 });
    if (screenshotDir) {
      await page.screenshot({ path: path.join(screenshotDir, "umi_02_predict_batch.png") });
    }

    // 3. Switch to imported K4 model -> preserves loaded CSV, clears stale batch results, shows missing K4 columns!
    const k4Option = await page.locator("#active-model option", { hasText: "K4-人工相容套件" }).getAttribute("value");
    expect(k4Option).toBeTruthy();
    await page.locator("#active-model").selectOption(k4Option!);
    await expect(page.getByTestId("batch-total")).toHaveCount(0);
    await expect(page.getByText("檔案缺少必要欄位")).toBeVisible({ timeout: 15_000 });
    await expect(page.locator("#batch-predict-button")).toBeDisabled();

    // Switch back to Manual tab under K4 model -> shows 77+ K4 grouped form & SHAP prediction works
    await page.locator("#predict-tab-manual").click();
    await page.getByRole("button", { name: "帶入人工範例欄位" }).click();
    await page.locator("#predict-button").click();
    await expect(page.getByText("SHAP 特徵貢獻")).toBeVisible({ timeout: 20_000 });
    await page.locator("#result").scrollIntoViewIfNeeded();
    if (screenshotDir) {
      await page.screenshot({ path: path.join(screenshotDir, "umi_03_predict_k4_shap.png") });
    }

    // 4. Open Model Overview -> Installed Models -> verify status badges, source tags, details drawer, broken model badge
    const closePreview = page.getByRole("button", { name: "收合右側預覽" });
    if (await closePreview.isVisible()) await closePreview.click();
    await page.getByRole("button", { name: "模型總覽" }).click();
    await page.getByRole("button", { name: "本機模型" }).click();
    const modelList = page.locator("section.model-list");
    await expect(modelList.getByRole("heading", { name: "手動表格模型 A" })).toBeVisible();
    await expect(modelList.getByRole("heading", { name: "K4-人工相容套件" })).toBeVisible();
    await expect(modelList.getByRole("heading", { name: "損壞套件展示" })).toBeVisible();
    await expect(modelList.getByText("缺少必要檔案").first()).toBeVisible();
    await expect(modelList.getByText("手動訓練").first()).toBeVisible();
    await expect(modelList.getByText("外部匯入").first()).toBeVisible();

    // Expand details drawer on manual model to inspect Input Schema table & environment check
    const manualCard = page.locator("article.model-card", { hasText: "手動表格模型 A" });
    await manualCard.locator("summary").click();
    await expect(manualCard.getByText("輸入欄位規格（2 欄）")).toBeVisible();
    await expect(manualCard.getByRole("button", { name: "檢查環境" })).toBeVisible();
    if (screenshotDir) {
      await page.screenshot({ path: path.join(screenshotDir, "umi_04_model_overview.png") });
    }
  } finally {
    await app?.close();
    await rm(temp, { recursive: true, force: true });
  }
});
