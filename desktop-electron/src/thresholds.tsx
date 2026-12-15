import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { FileCheck2, FileSpreadsheet, RotateCcw, Save, Search, X } from "lucide-react";
import type { ArchivePreview, DevelopmentFile, ModelInfo, ThresholdState } from "../shared/api";
import { InferenceDiagram } from "./inference-diagram";
import "./thresholds.css";

function show(dialog: HTMLDialogElement | null) { dialog?.showModal(); }

export function ArchiveDialog({preview, confirm, close}: {
  preview: ArchivePreview; confirm(): void; close(): void;
}) {
  const {model, matches} = preview;
  const duplicate = matches.some(m => m.exact);
  return createPortal(<dialog className="inference-map archive-dialog" ref={show} aria-label="模型匯入預覽"
    onCancel={event=>{if (event.target === event.currentTarget) close();}}>
    <header><strong>模型匯入預覽</strong><button aria-label="關閉預覽" onClick={close}><X size={16}/></button></header>
    <section>
      <h2>{model.name}</h2>
      <p>{preview.filename} · {(preview.size/1048576).toLocaleString(undefined,{maximumFractionDigits:3})} MB</p>
      <dl>
        <dt>版本與引擎</dt><dd>{model.version} · {model.engine}</dd>
        <dt>預測目標</dt><dd>{model.targetName || "未標示"} · {model.features} 個欄位</dd>
        <dt>執行環境</dt><dd>{model.runtime?.runtimeId} · {model.environmentStatusLabel}
          {model.runtime?.contextRequired && " · 匯入後需綁定推論上下文"}</dd>
        {model.calibration && <><dt>來源版本</dt><dd>{model.calibration.parent} · {model.calibration.parentVersion}</dd></>}
        {Object.keys(model.thresholds || {}).length>0 && <><dt>門檻</dt><dd>{Object.entries(model.thresholds!).map(([k,v])=>k+" = "+v).join(" · ")}</dd></>}
        <dt>推論流程</dt><dd><InferenceDiagram model={model}/></dd>
        <dt>完整性</dt><dd><FileCheck2 size={14}/> {preview.fileCount} 個檔案通過驗證</dd>
        <dt>檔案 SHA-256</dt><dd><code>{preview.sha256}</code></dd>
      </dl>
      {matches.map(m => <p className="archive-match" key={m.id}>{m.exact ? "已安裝相同內容" :
        m.changedThresholds ? "模型權重相同，門檻設定不同" : "模型權重相同，套件內容不同"} · {m.name}</p>)}
      <p>雜湊可核對檔案完整性，無法確認發行者。請只匯入來源可信的模型。</p>
      <footer><button onClick={close}>取消</button><button className="primary" disabled={duplicate} onClick={confirm}>確認匯入</button></footer>
    </section>
  </dialog>,document.body);
}

const objectives: Record<string,string> = { f1:"F1", f2:"F2", precision:"Precision 精確率", recall:"Recall 召回率",
  balanced:"平衡準確率", minRecall:"最低 Recall 下最大化 Precision",
  minPrecision:"最低 Precision 下最大化 Recall", cost:"最低誤判成本" };
const titles: Record<string,string> = { f1:"F1", precision:"Precision", recall:"Recall", f2:"F2", balanced:"平衡準確率", specificity:"特異度" };
const series = ["f1","precision","recall"] as const;
const fmt = (v:number) => v.toFixed(4);
function Curve({state,value,change}: {state:ThresholdState;value:number;change(v:number):void}) {
  const [hover,set] = useState<number>();
  const cursor = (e:React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    return Math.min(100,Math.max(0,Math.round(((e.clientX-box.left)/box.width*560-38)/5)));
  };
  return <div className="tune-curve">
    <div>{series.map(k => <span key={k} className={k}>{titles[k]} {hover != null ? fmt(state.curve[k][hover]) : ""}</span>)}</div>
    <svg viewBox="0 0 560 230" aria-label="門檻與評估指標曲線" onMouseMove={e=>set(cursor(e))}
      onMouseLeave={()=>set(undefined)} onClick={e=>change(cursor(e)/100)}>
      {[0,.25,.5,.75,1].map(v => <g key={v}>
        <line x1={38} x2={538} y1={200-v*180} y2={200-v*180}/>
        <text x={30} y={204-v*180} textAnchor="end">{v}</text>
        <text x={38+500*v} y={222} textAnchor="middle">{v}</text>
      </g>)}
      {series.map(k => <polyline key={k} className={k} points={state.curve[k].map((v,i)=>[38+5*i,200-180*v].join(",")).join(" ")}/>)}
      <line className="marker" x1={38+500*value} x2={38+500*value} y1={16} y2={200}/>
      {hover!=null && <g><line className="cursor" x1={38+5*hover} x2={38+5*hover} y1={20} y2={200}/>
        <text x={38+5*hover} y={13} textAnchor="middle">{(hover/100).toFixed(2)}</text></g>}
    </svg>
    <p>點曲線可設定門檻。圖上每 0.01 取樣，搜尋使用實際分數切點。</p>
  </div>;
}

function Compare({state,fp,fn,cost}: {state:ThresholdState;fp:number;fn:number;cost:boolean}) {
  const {current:c,baseline:b} = state;
  return <div className="tune-compare">
    <table><thead><tr><th>指標</th><th>原始</th><th>目前</th><th>差異</th></tr></thead>
      <tbody>{Object.entries(titles).map(([k,title]) => <tr key={k}>
        <td>{title}</td><td>{fmt(b[k])}</td><td data-testid={"metric-"+k}>{fmt(c[k])}</td>
        <td className={c[k]>b[k]?"text-teal":c[k]<b[k]?"text-warm":""}>{c[k]>b[k]?"+":""}{fmt(c[k]-b[k])}</td>
      </tr>)}</tbody>
    </table>
    {cost && <p>總成本 {fmt(b.fp*fp+b.fn*fn)} → {fmt(c.fp*fp+c.fn*fn)}</p>}
    <table className="tune-matrix"><thead><tr><th>原始 → 目前</th><th>預測陽性</th><th>預測陰性</th></tr></thead>
      <tbody>{[["實際陽性","tp","fn"],["實際陰性","fp","tn"]].map(([label,a,d])=>
        <tr key={a}><td>{label}</td>{[a,d].map(k=><td key={k} className={k[0]==="t"?"ok":"err"}>
          {k.toUpperCase()} {b[k]} → <b>{c[k]}</b></td>)}</tr>)}</tbody>
    </table>
  </div>;
}

export function ThresholdPanel({models,active,disabled,refresh,predict}: {
  models:ModelInfo[]; active:string; disabled:boolean; refresh():Promise<void>; predict(id:string):void;
}) {
  const available = models.filter(m=>m.id!=="demo" && m.usable && (m.engine?.startsWith("tabular") ||
    m.engine==="k4_catboost" || m.engine==="r4_a1_optimized" ||
    (m.inferenceStructure?.kind==="visual_flow_v1" && m.inferenceStructure.nodes.some(n=>["threshold","vote"].includes(n.type)))));
  const [id,select] = useState(available.find(m=>m.id===active)?.id || available[0]?.id || "");
  const model = available.find(m=>m.id===id);
  const [file,load] = useState<DevelopmentFile>();
  const [label,setLabel] = useState("");
  const [positive,pos] = useState("1"), [negative,neg] = useState("0");
  const [dev,ack] = useState(false);
  const [state,set] = useState<ThresholdState>();
  const [weights,mix] = useState<Record<string,number>>({});
  const [limits,adjust] = useState<Record<string,number>>({});
  const [objective,goal] = useState("f1"), [minimum,floor] = useState(.9);
  const [fpCost,fp] = useState(1), [fnCost,fn] = useState(1);
  const [name,rename] = useState(""), [saved,saveId] = useState("");
  const [error,fail] = useState(""), [notice,showNotice] = useState("");
  const [busy,lock] = useState(""), [pending,wait] = useState(false);
  const revision = useRef(0);
  const timer = useRef<number|undefined>(undefined);
  const token = state?.token;
  useEffect(()=>()=> {
    window.clearTimeout(timer.current);
    revision.current++;
    if (token) void window.esur.calibration({action:"clear",token}).catch(()=>undefined);
  },[token]);
  function reset() { set(undefined); saveId(""); showNotice(""); fail(""); wait(false); }
  async function task(text:string, action:()=>Promise<void>) {
    fail(""); showNotice(""); lock(text);
    try { await action(); } catch(e) { fail(e instanceof Error ? e.message : String(e)); }
    finally { lock(""); }
  }
  const pick = () => task("讀取資料中",async()=>{
    const data = await window.esur.developmentFile();
    if (data) {
      reset(); load(data); ack(false);
      setLabel(data.columns.find(c=>c===model?.targetName) || data.columns.find(c=>/^(truth|label|outcome|target)$/i.test(c)) || "");
    }
  });
  const start = () => task("計算開發資料分數中",async()=>{
    reset();
    const result = await window.esur.calibration({action:"start",id,file:file!.token,label,positive,negative,development:dev});
    set(result); mix(result.weights); adjust(result.limits); rename((model!.name+" · 門檻調整").slice(0,100));
  });
  const params = {token,limits,weights,objective,minimum,fpCost,fnCost,selected:state?.selected};
  function replay(next:Record<string,number>,selected:string, blend=weights) {
    mix(blend);
    const rev=++revision.current;
    window.clearTimeout(timer.current);
    adjust(next); wait(true); saveId(""); fail(""); showNotice("");
    timer.current = window.setTimeout(async()=>{
      try {
        const result = await window.esur.calibration({token,limits:next,selected,weights:blend});
        if (rev===revision.current) set(result);
      } catch(e) { if (rev===revision.current) {fail(String(e)); adjust(state!.limits); mix(state!.weights);} }
      finally { if (rev===revision.current) wait(false); }
    },24);
  }
  function change(key:string,v:number) {
    if (Number.isFinite(v) && v>=0 && v<=1) replay({...limits,[key]:v},key);
  }
  const optimize = (all:boolean)=>task("搜尋門檻中",async()=>{
    const result = await window.esur.calibration({...params,optimize:all?"all":"one"});
    set(result); mix(result.weights); adjust(result.limits); saveId("");
    showNotice((all?"逐一調整完成":"目前門檻搜尋完成")+" · "+objectives[objective]);
  });
  const save = ()=>task("另存新版本中",async()=>{
    const result = await window.esur.saveThresholds({token,limits,name,weights});
    await refresh(); saveId(result.id); showNotice("新版本已加入本機模型，原模型保持不變。");
  });
  const multi = Object.keys(limits).length>1;
  return <section className="panel tune" aria-label="互動式門檻最佳化">
    <h2>門檻最佳化</h2>
    <p>使用有標籤的開發或校正資料。以下指標與門檻使用同一份資料，不能代表獨立測試成績。</p>
    <fieldset disabled={!!busy || disabled}>
      <div className="tune-row">
        <label>校正模型<select value={id} onChange={e=>{reset();select(e.target.value);ack(false);}}>
          {!model && <option value="">請選擇可用模型</option>}
          {available.map(m=><option key={m.id} value={m.id}>{m.name}</option>)}</select></label>
        <button onClick={pick}><FileSpreadsheet size={15}/>選擇開發資料</button>
        {file && <p>{file.filename} · {file.rows} 筆</p>}
      </div>
      {!available.length && <p>請先匯入可用的分類模型，或在流程編輯器加入分類門檻或投票節點。</p>}
      {file && <>
        <div className="tune-row">
          <label>標籤欄<select value={label} onChange={e=>{reset();setLabel(e.target.value);}}>
            <option value="">請選擇</option>{file.columns.map(c=><option key={c}>{c}</option>)}</select></label>
          <label>陽性值<input value={positive} onChange={e=>{reset();pos(e.target.value);}}/></label>
          <label>陰性值<input value={negative} onChange={e=>{reset();neg(e.target.value);}}/></label>
          <button className="primary" disabled={!model||!dev||!label||!positive||!negative} onClick={start}>計算分數</button>
        </div>
        <label className="tune-check"><input type="checkbox" checked={dev} onChange={e=>{reset();ack(e.target.checked);}}/>
          我確認使用開發或校正資料，未使用正式測試集</label>
      </>}
      {state && <>
        {Object.entries(weights).map(([k,v])=><div className="tune-row" key={k}>
          <label>{k} · 融合第一路權重<input type="number" min={0} max={1} step="any" value={v}
            onChange={e=>{const w=e.currentTarget.valueAsNumber;
              if(w>=0 && w<=1) replay(limits,state.selected,{...weights,[k]:w});}}/></label>
          <span>第二路 {fmt(1-v)} · 原始第一路 {fmt(state.originalWeights[k])}</span>
        </div>)}
        <div className="tune-limits">
          {Object.keys(limits).map(k=><div key={k} data-current={state.selected===k}>
            <button title="切換曲線與搜尋對象" onClick={()=>replay(limits,k)}>{state.labels[k]}</button>
            <input aria-label={state.labels[k]+"滑桿"} type="range" min={0} max={1} step={0.001} value={limits[k]} onChange={e=>change(k,+e.target.value)}/>
            <input aria-label={state.labels[k]+"數值"} title={String(limits[k])} type="number" min={0} max={1} step="any" value={limits[k]}
              onChange={e=>change(k,e.currentTarget.valueAsNumber)}/>
            <small>原始 {state.original[k]}</small>
          </div>)}
        </div>
        <div className="tune-row">
          <label>最佳化目標<select value={objective} onChange={e=>{goal(e.target.value);showNotice("");}}>
            {Object.entries(objectives).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
          {objective.startsWith("min") && <label>最低值<input type="number" min={0} max={1} step={.01} value={minimum} onChange={e=>floor(+e.target.value)}/></label>}
          {objective==="cost" && <><label>FP 成本<input type="number" min={0} value={fpCost} onChange={e=>fp(+e.target.value)}/></label>
            <label>FN 成本<input type="number" min={0} value={fnCost} onChange={e=>fn(+e.target.value)}/></label></>}
          <button disabled={pending} onClick={()=>optimize(false)}><Search size={14}/>搜尋目前門檻</button>
          {multi && <button disabled={pending} onClick={()=>optimize(true)}>搜尋全部門檻</button>}
          <button onClick={()=>replay(state.original,state.selected,state.originalWeights)}><RotateCcw size={14}/>還原</button>
        </div>
        {multi && <p>點門檻名稱可切換曲線。搜尋全部時依序固定其他門檻、最佳化其中一項，最多 8 輪，無法保證全域最佳。</p>}
        <div className="tune-grid" aria-busy={pending}>
          <div><h3>{state.labels[state.selected]} · {state.rows} 筆</h3>
            <Curve state={state} value={limits[state.selected]} change={v=>change(state.selected,v)}/></div>
          <Compare state={state} fp={fpCost} fn={fnCost} cost={objective==="cost"}/>
        </div>
        <div className="tune-row"><label>新版本名稱<input maxLength={100} value={name} onChange={e=>rename(e.target.value)}/></label>
          <button className="primary" disabled={pending||!name.trim()} onClick={save}><Save size={14}/>另存新版本</button>
          {saved && <button onClick={()=>predict(saved)}>查看本機模型</button>}</div>
      </>}
    </fieldset>
    {error && <p role="alert" className="field-error">{error}</p>}
    <p role="status">{busy || (pending?"重新計算中":notice)}</p>
  </section>;
}
