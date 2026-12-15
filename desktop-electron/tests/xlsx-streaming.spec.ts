import { workbenchPython } from "./workbench-python";
import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtemp, realpath, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

test("streams large XLSX progressively for preview and prediction, and keeps only the latest file when switching", async () => {
  test.setTimeout(150_000);
  const appDir = process.cwd();
  const repo = path.dirname(appDir);
  const tmpRoot = await realpath(os.tmpdir());
  const folder = await mkdtemp(path.join(tmpRoot, "esur-xlsx-stream-"));
  const largeXlsx = path.join(folder, "large_a.xlsx");
  const finalXlsx = path.join(folder, "final_b.xlsx");
  const python = workbenchPython;
  const env = {
    ...process.env,
    PYTHONUTF8: "1",
    PYTHONPATH: [repo, path.join(repo,"backend"), path.join(repo, "python-trainer/src"), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
  };

  execFileSync(python, [
    "-c",
    `import sys; sys.path.insert(0, ${JSON.stringify(path.join(appDir, "tests"))}); `
    + `from pathlib import Path; from test_xlsx_streaming import _make_esur_xlsx; `
    + `_make_esur_xlsx(Path(${JSON.stringify(largeXlsx)}), rows=2000, tag="A", age_offset=10); `
    + `_make_esur_xlsx(Path(${JSON.stringify(finalXlsx)}), rows=5, tag="B", age_offset=40)`,
  ], { cwd: repo, env });

  execFileSync(python, [path.join(appDir, "tests/fixture.py"), folder], { cwd: repo, env });
  let desktop: ElectronApplication | undefined;
  try {
    desktop = await electron.launch({ args: [appDir], env: { ...env, ESUR_ELECTRON_TEST: "1", ESUR_ELECTRON_PRIVATE: path.join(folder, "workspace") } });
    const page = await desktop.firstWindow();
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    await expect(page.getByText("本機 Python 就緒")).toBeVisible();


    // Observe the same stream as the renderer, including events arriving before open resolves.
    await page.evaluate(() => {
      const completed = new Set<string>();
      window.esur.onXlsxLoad(e => { if (e.done && e.loaded === 2000) completed.add(e.previewId); });
      Object.assign(window, { completed });
    });
    const start = Date.now();
    const first = await page.evaluate(f => window.esur.openLocalPath(f), largeXlsx);
    expect(first.data?.row.fields.find(f => f.name === "hage_y")?.value).toBe("0");
    expect(Date.now() - start).toBeLessThan(10_000);
    if (first.data?.dataset.loading) {
      await page.waitForFunction(id => (window as Window & { completed: Set<string> }).completed.has(id), first.preview.id);
    } else {
      expect(first.data?.dataset.count).toBe(2000);
    }
    const row = await page.evaluate(() => window.esur.row(2000));
    expect(row.fields.find(f => f.name === "hage_y")?.value).toBe("30");
    const result = await page.evaluate(() => window.esur.predict(2000));
    expect("groups" in result && result.groups.length > 0).toBe(true);
    expect(result.score).toEqual(expect.any(Number));

    for (let i = 0; i < 3; i++) {
      const latest = await page.evaluate(async ([a, b]) => {
        const [, current] = await Promise.all([window.esur.openLocalPath(a), window.esur.openLocalPath(b)]);
        return current;
      }, [largeXlsx, finalXlsx]);
      expect(latest.data?.dataset).toMatchObject({ name: "final_b.xlsx", count: 5 });
      const second = await page.evaluate(() => window.esur.row(2));
      expect(second.fields.find(f => f.name === "hage_y")?.value).toBe("42");
    }
    expect(errors).toEqual([]);
  } finally {
    await desktop?.close();
    await rm(folder, { recursive: true, force: true });
  }
});
