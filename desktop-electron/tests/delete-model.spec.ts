import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

async function seedManualModel(privateDir: string, hex: string, name: string) {
  const id = `manual-${hex}`;
  const root = path.join(privateDir, "manual-models", id);
  const bundle = path.join(root, "bundle");
  await mkdir(bundle, { recursive: true });
  await writeFile(path.join(root, "meta.json"), JSON.stringify({
    id,
    name,
    holdout: {
      f1: 0.44, ap: 0.41, precision: 0.46, recall: 0.42,
      rows: 40, positives: 10,
      confusion_matrix: { tp: 4, fp: 5, fn: 6, tn: 25 },
    },
    split: { seed: 20260914, holdout_ratio: 0.2 },
  }), "utf8");
  await writeFile(path.join(bundle, "bundle.json"), JSON.stringify({
    format: 1,
    features: ["x1", "x2"],
    threshold: 0.3,
    feature_types: { x1: "numeric", x2: "categorical" },
    members: [{ engine: "catboost", categorical: ["feature_2"] }],
  }), "utf8");
  await writeFile(path.join(bundle, "model-0.cbm"), "placeholder-model", "utf8");
  return id;
}

async function seedAutonomousModel(privateDir: string, hex: string) {
  const id = `autonomous-${hex}`;
  const runs = path.join(privateDir, "esur-autonomous-training");
  const root = path.join(runs, id);
  const bundle = path.join(root, "bundle");
  await mkdir(bundle, { recursive: true });
  await writeFile(path.join(root, "job.json"), JSON.stringify({
    id,
    created: 1700000000,
    seed: 20260914,
    data_sha: "b".repeat(64),
    data_identity: "id-auto-test",
    project_title: "刪除驗收專案",
    mapping: { label: "y", group: "pid", encounter: "", positive: "1", negative: "0" },
    budget: { candidates: 3, minutes: 5, requests: 0, min_recall: null },
    goal: { objective: "f1", target: null, max_f1_drop: null },
  }), "utf8");
  await writeFile(path.join(root, "state.json"), JSON.stringify({
    id,
    phase: "complete",
    stage: "done",
    elapsed: 1.5,
    fits: 3,
    requests: 0,
    winner: "candidate-1",
    candidates: [],
    holdout: {
      f1: 0.52, ap: 0.49, precision: 0.54, recall: 0.50,
      rows: 50, positives: 12,
      confusion_matrix: { tp: 6, fp: 5, fn: 6, tn: 33 },
    },
    holdout_reused: false,
    split_id: "split-1",
    budget: { candidates: 3, minutes: 5, requests: 0, min_recall: null },
  }), "utf8");
  await writeFile(path.join(bundle, "bundle.json"), JSON.stringify({
    format: 1,
    features: ["x1", "x2"],
    threshold: 0.25,
    members: [{ engine: "catboost", categorical: [] }],
  }), "utf8");
  await writeFile(path.join(bundle, "model-0.cbm"), "placeholder-model", "utf8");
  await writeFile(path.join(runs, "latest.json"), JSON.stringify({ id }), "utf8");
  return id;
}

test("deletes local models from Model Overview with confirmation", async () => {
  test.setTimeout(90_000);
  const temp = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-delete-model-"));
  const privateDir = path.join(temp, "workspace");
  const manualId = await seedManualModel(privateDir, "11111111111111111111111111111111", "手動刪除測試模型");
  const autoId = await seedAutonomousModel(privateDir, "22222222222222222222222222222222");
  await writeFile(path.join(privateDir, "selected-prediction-model.json"), JSON.stringify({ model: autoId }), "utf8");

  const env = {
    ...process.env,
    LOCALAPPDATA: path.join(temp, "appdata"),
    NKUST_IAI_API_KEY: "",
    ESUR_ELECTRON_TEST: "1",
    ESUR_ELECTRON_PRIVATE: privateDir,
    ESUR_WORKBENCH_PYTHON: process.env.ESUR_WORKBENCH_PYTHON ||
      path.join(process.env.LOCALAPPDATA!, "ESURWorkbench/python-runtime/Scripts/python.exe"),
  };

  let app: ElectronApplication | undefined;
  try {
    app = await electron.launch({ args: [process.cwd()], env });
    // First dialog cancels (0), next two confirm (1).
    await app.evaluate(({ dialog }) => {
      const answers = [0, 1, 1];
      dialog.showMessageBox = (async () => ({
        response: answers.shift() ?? 0,
        checkboxChecked: false,
      })) as typeof dialog.showMessageBox;
    });

    const page = await app.firstWindow();
    await expect(page.getByText("本機 Python 就緒")).toBeVisible({ timeout: 20_000 });
    await page.locator("#nav-models").click();
    const modelsNav = page.getByRole("group", { name: "模型總覽子項" });
    await expect(modelsNav.getByRole("button")).toHaveText(["指標排行", "本機模型", "流程編輯器", "門檻最佳化"]);
    await modelsNav.getByRole("button", { name: "本機模型", exact: true }).click();

    const list = page.getByRole("region", { name: "本機模型" });
    await expect(list.getByText("2 個模型")).toBeVisible();
    await expect(list.getByRole("heading", { name: "手動刪除測試模型" })).toBeVisible();
    await expect(list.getByRole("heading", { name: "catboost · 22222222" })).toBeVisible();

    // Cancel deletion: model must remain.
    await list.getByRole("button", { name: "刪除 catboost · 22222222" }).click();
    await expect(list.getByText("2 個模型")).toBeVisible();
    await expect(list.getByRole("heading", { name: "catboost · 22222222" })).toBeVisible();

    // Confirm deletion of active autonomous model: active model falls back to manual model.
    await list.getByRole("button", { name: "刪除 catboost · 22222222" }).click();
    await expect(list.getByText("1 個模型")).toBeVisible();
    await expect(list.getByRole("heading", { name: "catboost · 22222222" })).toHaveCount(0);
    await expect(list.getByRole("heading", { name: "手動刪除測試模型" })).toBeVisible();
    expect((await page.evaluate(() => window.esur.info())).activeModel).toBe(manualId);

    // Confirm deletion of remaining manual model: empty state is shown.
    await list.getByRole("button", { name: "刪除 手動刪除測試模型" }).click();
    await expect(list.getByText("0 個模型")).toBeVisible();
    await expect(list.getByText(/尚無本機模型/)).toBeVisible();
    expect((await page.evaluate(() => window.esur.info())).activeModel).toBe("");
    expect((await page.evaluate(() => window.esur.reportCatalog())).rows).toHaveLength(0);
  } finally {
    await app?.close();
    await rm(temp, { recursive: true, force: true });
  }
});
