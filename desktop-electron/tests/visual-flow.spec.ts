import { _electron as electron, expect, test } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtemp, rm, realpath } from "node:fs/promises";
import path from "node:path";
import os from "node:os";

test("edit, wire, validate, save, predict and inspect visual flow", async () => {
  test.setTimeout(150000);
  const temp = await mkdtemp(path.join(await realpath(os.tmpdir()), "esur-graph-"));
  const python = process.env.ESUR_WORKBENCH_PYTHON ||
    path.join(process.env.LOCALAPPDATA!, "ESURWorkbench/python-runtime/Scripts/python.exe");
  const env = {...process.env, ESUR_ELECTRON_PRIVATE:path.join(temp,"ws"), ESUR_ELECTRON_TEST:"1",
    NKUST_IAI_API_KEY:"", ESUR_WORKBENCH_PYTHON:python};
  const root = path.resolve("..");
  execFileSync(python, ["-c", `
from pathlib import Path
from test_model_runtime import _train_manual_model
from backend import Workbench
w = Workbench()
for name in ("人工模型 A", "人工模型 B"):
    _train_manual_model(w,Path(r"${temp}"),name)
`], {env:{...env,PYTHONPATH:[root, path.join(root,"backend"), process.cwd(),path.resolve("tests"),path.join(root,"python-trainer/src")].join(path.delimiter)}});
  const app = await electron.launch({args:[process.cwd()],env});
  try {
    const p = await app.firstWindow();
    await p.setViewportSize({width:1360,height:940});
    const button = (name:string) => p.getByRole("button",{name,exact:true});
    await expect(p.locator("#active-model")).toBeVisible({timeout:30000});
    await button("模型總覽").click();
    await button("流程編輯器").click();
    await p.getByLabel("套用流程範本").selectOption("blend");
    await p.getByLabel("流程名稱").fill("雙模型加權實驗");
    const card = (id:string) => p.locator('[data-node="'+id+'"] .flow-grab');
    const before = (await card("n2").boundingBox())!;
    await p.mouse.move(before.x+30,before.y+20);
    await p.mouse.down();
    await p.mouse.move(before.x+64,before.y+34,{steps:8});
    await p.mouse.up();
    expect((await card("n2").boundingBox())!.x).toBeGreaterThan(before.x+10);
    await button("自動排列").click();
    await button("新增陰性救援").click();
    await expect(p.locator(".flow-card")).toHaveCount(7);
    await button("復原").click();
    await card("n4").click();
    await p.getByLabel("第一路權重").fill("0.65");
    await p.getByLabel("第一路來源").selectOption("");
    await button("n2 連出").click();
    await button("n4 第一路").click();
    await expect(p.getByLabel("第一路來源")).toHaveValue("n2");
    await button("驗證流程").click();
    await expect(p.getByText(/結構驗證通過/)).toBeVisible();
    await p.screenshot({path:test.info().outputPath("editor.png")});
    await button("另存為模型").click();
    await button("選用並預測").click({timeout:25000});
    await p.locator("label.control", {hasText:"reading"}).locator("input").fill("142");
    await p.locator("label.control", {hasText:"category"}).locator("input").fill("A");
    await p.locator("#predict-button").click();
    await button("查看本次路徑").click();
    await expect(p.locator("dialog [data-used=true]")).toHaveCount(6);
    await card("n4").click();
    await expect(p.locator("dialog .flow-board p")).toContainText("65% / 35%");
    await p.getByRole("dialog").screenshot({path:test.info().outputPath("trace.png")});
    await p.keyboard.press("Escape");
    await button("模型總覽").click();
    await button("流程編輯器").click();
    await expect(p.getByLabel("流程名稱")).toHaveValue("雙模型加權實驗");
    await p.getByLabel("從既有流程建立副本").selectOption({index:1});
    await expect(p.getByLabel("流程名稱")).toHaveValue("雙模型加權實驗 副本");
    await button("驗證流程").click();
    await expect(p.getByText(/結構驗證通過/)).toBeVisible();
  } finally {
    await app.close();
    await rm(temp, {recursive:true, force:true});
  }
});
