import { _electron as electron, expect, test } from "@playwright/test";
import { mkdtemp, rm, realpath } from "node:fs/promises";
import path from "node:path";
import os from "node:os";

test("inspect portable model, compare duplicates and calibrate R4",async()=>{
  test.setTimeout(180000);
  const privateDir = await mkdtemp(path.join(await realpath(os.tmpdir()),"esur-tune-"));
  const env = {...process.env, ESUR_ELECTRON_PRIVATE:privateDir, ESUR_ELECTRON_TEST:"1", NKUST_IAI_API_KEY:"",
    ESUR_WORKBENCH_PYTHON:process.env.ESUR_WORKBENCH_PYTHON || path.join(process.env.LOCALAPPDATA!,"ESURWorkbench/python-runtime/Scripts/python.exe")};
  const app = await electron.launch({args:[process.cwd()],env});
  try {
    const page = await app.firstWindow();
    await page.setViewportSize({width:1536,height:1050});
    const button = (name:string)=>page.getByRole("button",{name,exact:true});
    await expect(page.locator("#active-model")).toBeVisible({timeout:30000});
    await button("模型總覽").click();
    await button("本機模型").click();
    await app.evaluate(({dialog},files)=>{
      dialog.showOpenDialog=(async()=>({canceled:false,filePaths:[files.shift()!]})) as typeof dialog.showOpenDialog;
    },["R4-A1-Optimized-Synthetic.esurmodel","R4-A1-Optimized-Synthetic.esurmodel","R4-Calibration-Synthetic.csv"].map(n=>path.resolve("../examples",n)));
    await button("匯入模型 (.esurmodel)").click();
    const preview=page.getByRole("dialog",{name:"模型匯入預覽"});
    await expect(preview).toContainText("SHA-256");
    await preview.screenshot({path:test.info().outputPath("preview.png")});
    await preview.getByText("查看推論結構").click();
    await expect(page.getByRole("dialog",{name:"查看推論結構"})).toContainText("0.52");
    await page.keyboard.press("Escape");
    await button("確認匯入").click();
    await expect(page.locator(".model-card")).toHaveCount(1);
    await button("匯入模型 (.esurmodel)").click();
    await expect(preview).toContainText("已安裝相同內容");
    await expect(button("確認匯入")).toBeDisabled();
    await preview.getByText("取消").click();
    await button("門檻最佳化").click();
    await button("選擇開發資料").click();
    await expect(button("計算分數")).toBeDisabled();
    await page.getByRole("checkbox",{name:/使用開發或校正/}).check();
    await button("計算分數").click();
    const metric = page.getByTestId("metric-f1");
    await expect(metric).toBeVisible({timeout:30000});
    const baseline = await metric.innerText();
    const limit = page.getByLabel("LAB+ · L2 融合數值");
    await limit.fill("0.99");
    await expect(metric).not.toHaveText(baseline);
    await button("還原").click();
    await expect(metric).toHaveText(baseline);
    await button("搜尋全部門檻").click();
    await expect(page.getByText(/逐一調整完成/)).toBeVisible();
    expect(Number(await metric.innerText())).toBeGreaterThanOrEqual(Number(baseline));
    await expect(metric).toHaveText("0.6078");
    await page.locator(".tune").screenshot({path:test.info().outputPath("thresholds.png")});
    await page.getByLabel("新版本名稱").fill("人工門檻實驗");
    await button("另存新版本").click();
    await button("查看本機模型").click({timeout:30000});
    await expect(page.locator(".model-card")).toHaveCount(2);
    const card=page.locator(".model-card",{hasText:"人工門檻實驗"});
    await card.locator("summary").first().click();
    await expect(card.getByText("門檻調整來源")).toBeVisible();
  } finally {
    await app.close();
    await rm(privateDir,{recursive:true,force:true});
  }
});
