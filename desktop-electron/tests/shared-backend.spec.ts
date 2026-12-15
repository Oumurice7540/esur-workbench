import { _electron as electron, expect, test } from "@playwright/test";
import path from "node:path";
import { workbenchPython } from "./workbench-python";

test("fresh Electron profile uses the shared backend for synthetic predictions", async ({}, info) => {
  const root = info.outputPath("isolated");
  const app = await electron.launch({
    args: [process.cwd(), "--user-data-dir=" + path.join(root, "user")],
    env: { ...process.env, LOCALAPPDATA: root, ESUR_ELECTRON_TEST: "1",
      ESUR_ELECTRON_PRIVATE: path.join(root, "workspace"),
      ESUR_WORKBENCH_PYTHON: workbenchPython, NKUST_IAI_API_KEY: "" },
  });
  try {
    const page = await app.firstWindow();
    await page.waitForFunction(() => !!window.esur);
    const scores = await page.evaluate(async () => {
      await window.esur.info();
      await window.esur.sample();
      await window.esur.model("demo");
      const scores = [];
      for (const id of [1, 2, 3]) {
        const result = await window.esur.predict(id);
        scores.push({score: result.score, threshold: result.threshold, positive: result.positive});
      }
      return scores;
    });
    const expected = [0.9526630907933296, 0.9989934337154612, 0.014748806950285576];
    for (const [i, result] of scores.entries()) {
      expect(result.score).toBeCloseTo(expected[i], 7);
      expect(result.threshold).toBe(0.55);
      expect(result.positive).toBe(expected[i] >= 0.55);
    }
  } finally {
    await app.close();
  }
});
