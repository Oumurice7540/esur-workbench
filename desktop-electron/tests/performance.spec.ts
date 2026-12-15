import { _electron as electron, expect, test } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { workbenchPython } from "./workbench-python";

test("synthetic cold start, IPC, first decision and SHAP parity", async () => {
  test.setTimeout(150000);
  const folder = await mkdtemp(path.join(os.tmpdir(),"esur-speed-"));
  const root = path.resolve("..");
  const env = {...process.env, ESUR_ELECTRON_PRIVATE:path.join(folder,"workspace"), ESUR_ELECTRON_TEST:"1",
    ESUR_WORKBENCH_PYTHON:workbenchPython, NKUST_IAI_API_KEY:"", PYTHONUTF8:"1",
    PYTHONPATH:[root,path.join(root,"backend"),path.join(root,"python-trainer/src")].join(path.delimiter)};
  const expected = JSON.parse(execFileSync(workbenchPython,[path.resolve("tests/fixture.py"),folder],{env,cwd:root,encoding:"utf8"}));
  const start = performance.now();
  const app = await electron.launch({args:[process.cwd()],env});
  try {
    const page = await app.firstWindow();
    await expect(page.locator("#active-model")).toHaveValue(expected.model,{timeout:30000});
    const coldMs = performance.now()-start;
    const timings = await page.evaluate(async file => {
      await window.esur.openLocalPath(file);
      const ipc:number[]=[], first:number[]=[], full:number[]=[];
      for (let n=0;n<21;n++) {
        const start=performance.now();
        await window.esur.row(2);
        const queried=performance.now();
        const p=await window.esur.predict(2,true);
        const decided=performance.now();
        const s=p.explanationToken ? await window.esur.predictExplanation(p.explanationToken) : p;
        const done=performance.now();
        if (!("groups" in s) || p.prediction!==s.prediction || p.score!==s.score || p.threshold!==s.threshold ||
            p.route!==s.route || !s.groups.length || Math.abs(s.raw-s.reconstructed)>1e-10) throw Error("SHAP mismatch");
        ipc.push(queried-start);
        first.push(decided-queried);
        full.push(done-queried);
      }
      return {ipc,first,full};
    },path.join(folder,"artificial.csv"));
    const summarize = (values:number[])=>{
      const warm=values.slice(1).sort((a,b)=>a-b);
      return {first:values[0],n:warm.length,p50:(warm[9]+warm[10])/2,p95:warm[18]*.95+warm[19]*.05};
    };
    const report={coldMs,rowIPC:summarize(timings.ipc),decision:summarize(timings.first),explained:summarize(timings.full)};
    await writeFile(test.info().outputPath("electron.json"),JSON.stringify(report,null,2));
    console.log(JSON.stringify(report));
    if (process.env.ESUR_SPEED_BASELINE!=="1") {
      const stale = await page.evaluate(async () => {
        const p=await window.esur.predict(2,true);
        if (!p.explanationToken || "groups" in p) return false;
        await window.esur.row(1);
        return await window.esur.predictExplanation(p.explanationToken).then(()=>false,()=>true);
      });
      expect(stale).toBe(true);
      await page.getByRole("button",{name:"預熱模型",exact:true}).click();
      await expect(page.getByRole("button",{name:"已載入",exact:true})).toBeVisible();
    }
  } finally {
    await app.close();
    await rm(folder,{recursive:true,force:true});
  }
});

test("development replay edits a blend weight and saves a separate flow", async () => {
  test.setTimeout(120000);
  const folder = await mkdtemp(path.join(os.tmpdir(),"esur-mix-"));
  const root = path.resolve("..");
  const env = {...process.env, ESUR_ELECTRON_PRIVATE:path.join(folder,"workspace"), ESUR_ELECTRON_TEST:"1",
    ESUR_WORKBENCH_PYTHON:workbenchPython, NKUST_IAI_API_KEY:"", PYTHONUTF8:"1",
    PYTHONPATH:[root,path.join(root,"backend"),process.cwd(),path.join(root,"python-trainer/src")].join(path.delimiter)};
  const dev = path.join(folder,"development.csv");
  execFileSync(workbenchPython,["-c",[
    "from backend import Workbench",
    "import pandas as pd, sys",
    "Workbench().import_model({'path':'examples/Visual-Flow-Synthetic.esurmodel'})",
    "df=pd.read_csv('examples/Visual-Flow-Synthetic.csv')",
    "df.assign(truth=df.index%2).to_csv(sys.argv[1],index=False)",
  ].join("\n"),dev],{env,cwd:root});
  const app = await electron.launch({args:[process.cwd()],env});
  try {
    const page = await app.firstWindow();
    await page.setViewportSize({width:1440,height:1000});
    const button=(name:string)=>page.getByRole("button",{name,exact:true});
    await expect(page.locator("#active-model")).toBeVisible({timeout:30000});
    await button("模型總覽").click();
    await button("門檻最佳化").click();
    await app.evaluate(({dialog},file)=>{
      dialog.showOpenDialog=(async()=>({canceled:false,filePaths:[file]})) as typeof dialog.showOpenDialog;
    },dev);
    await button("選擇開發資料").click();
    await page.getByRole("checkbox",{name:/使用開發或校正/}).check();
    await button("計算分數").click();
    const blend=page.getByLabel("n4 · 融合第一路權重");
    await expect(blend).toHaveValue("0.65");
    await blend.fill("0.1");
    await blend.fill("0.88");
    await page.getByLabel("n5 · 分類門檻數值").fill("0.33");
    await expect(page.locator(".tune-grid")).toHaveAttribute("aria-busy","false");
    await expect(blend).toHaveValue("0.88");
    await page.getByLabel("新版本名稱").fill("人工權重調整");
    await button("另存新版本").click();
    await expect(button("查看本機模型")).toBeVisible({timeout:30000});
    const weights=await page.evaluate(async ()=>(await window.esur.info()).models.map(m=>
      m.inferenceStructure?.kind==="visual_flow_v1" ?
        m.inferenceStructure.nodes.find(n=>n.id==="n4")?.weight : null));
    expect(weights.sort()).toEqual([.65,.88]);
  } finally {
    await app.close();
    await rm(folder,{recursive:true,force:true});
  }
});
