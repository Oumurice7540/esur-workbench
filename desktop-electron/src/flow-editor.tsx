import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  ArrowDownToLine, Box, Check, Database, GitBranch, GitMerge, GripVertical,
  Maximize2, Minus, Network, Plus, Redo2, Save, ShieldPlus, SlidersHorizontal,
  Trash2, Undo2, Vote, X,
} from "lucide-react";
import type { FlowDraft, FlowKind, FlowNode, FlowSummary, ModelInfo, Result } from "../shared/api";
import "./flow-editor.css";

const labels = { input: "輸入資料", model: "模型", blend: "加權融合", vote: "投票",
  threshold: "分類門檻", switch: "條件分流", rescue: "陰性救援", output: "最終輸出" };
const icons = { input: Database, model: Box, blend: GitMerge, vote: Vote, threshold: SlidersHorizontal,
  switch: GitBranch, rescue: ShieldPlus, output: ArrowDownToLine };
const ports = { input: [], model: ["資料"], blend: ["第一路", "第二路"], vote: ["第一路", "第二路"],
  threshold: ["機率"], switch: ["符合", "不符合"], rescue: ["主判定", "救援判定"], output: ["判定"] };
const ops: Record<string,string> = { present: "欄位有值", eq: "等於", in: "屬於清單", gte: "大於或等於", lt: "小於", lab: "任一 LAB_ 為有效數字" };
const templates = { single: "單一模型", blend: "雙模型融合", vote: "雙模型投票", switch: "條件分流", rescue: "陰性救援" };
const parts: FlowKind[] = ["model", "blend", "vote", "threshold", "switch", "rescue"];
const W = 192, H = 68;
const draftKey = "esur.visual-flow.v1";
function makeNode(type: FlowKind, id: string, x: number, y: number, inputs?: string[]): FlowNode {
  return { type, id, x, y, inputs: inputs ?? ports[type].map(() => ""),
    ...(type === "blend" ? {weight: .5} : {}),
    ...(type === "threshold" || type === "vote" ? {threshold: .5} : {}),
    ...(type === "switch" ? {op: "present", field: "", value: ""} : {}) };
}
function starter(template: keyof typeof templates, models: ModelInfo[]): FlowDraft {
  const dual = template !== "single";
  const nodes = [makeNode("input", "n1", 192, 26),
    {...makeNode("model", "n2", dual ? 56 : 192, 144, ["n1"]), modelId: models[0]?.id ?? ""}];
  if (dual) {
    nodes.push({...makeNode("model", "n3", 328, 144, ["n1"]), modelId: models[1]?.id ?? ""});
    nodes.push(makeNode(template, "n4", 192, 262, ["n2","n3"]));
    if (template === "blend") nodes.push(makeNode("threshold", "n5", 192, 380, ["n4"]));
  }
  const tail = nodes[nodes.length-1];
  nodes.push(makeNode("output", "n6", 192, tail.y+118, [tail.id]));
  return {name: templates[template] + "流程", nodes};
}
function describe(n: FlowNode, models: ModelInfo[]) {
  switch(n.type) {
    case "input": return "沿用子模型前處理";
    case "model": return n.name || models.find(m => m.id === n.modelId)?.name || "請選擇本機模型";
    case "blend": return n.weight == null ? "請設定權重" : [n.weight,1-n.weight].map(w => +(100*w).toFixed(3) + "%").join("  /  ");
    case "vote": return "陽性票占比 ≥ " + (n.threshold ?? "？");
    case "threshold": return "機率 ≥ " + (n.threshold ?? "？");
    case "switch": return n.op === "lab" ? ops.lab : [n.field || "請選欄位", ops[n.op!], n.op === "present" ? "" : n.value].join(" ");
    case "rescue": return "主判陰性才執行第二路";
    case "output": return "沿用上游分類結果";
  }
}
function portX(n: FlowNode, i: number) { return n.x + W*(i+1)/(n.inputs.length+1); }

type Edits = {
  selected: string; pending: string; select(id: string): void; wire(id: string): void;
  connect(id: string, i: number, source: string): void;
  move(id: string, x: number, y: number): void;
  add(kind: FlowKind, x: number, y: number): void;
};

function Board({nodes, models, edit, result}: {
  nodes: FlowNode[]; models: ModelInfo[]; edit?: Edits; result?: Result;
}) {
  const outer = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  const [zoom, setZoom] = useState(0);
  const [inspect, inspectNode] = useState("");
  const [drag, setDrag] = useState<{id: string; startX: number; startY: number; x: number; y: number}>();
  useEffect(() => {
    const observer = new ResizeObserver(([e]) => setWidth(e.contentRect.width));
    observer.observe(outer.current!);
    return () => observer.disconnect();
  }, []);
  const displayed = nodes.map(n => drag?.id === n.id ? {...n,x:drag.x,y:drag.y} : n);
  const w = Math.max(576,...nodes.map(n => n.x+W+25));
  const h = Math.max(460,...nodes.map(n => n.y+H+32));
  const scale = zoom || Math.max(.35, Math.min(1,(width-18)/w));
  const stages = result?.stages?.filter(s => s.status === "executed");
  const stage = (id: string) => stages?.find(s => s.stageId === id);
  const clamp = (v: number) => Math.min(5000, Math.max(12, Math.round(v)));
  const pending = edit?.pending;
  return <div className="flow-board">
    <div className="flow-tools">
      <span>{pending ? pending + " → 點選下一個節點的上方接點" : result ? "✓ 本次執行" : edit ? "拖曳移動 · 下方接點連至上方接點" : "推論順序由連線決定"}</span>
      {pending && <button onClick={() => edit?.wire("")}>取消連線</button>}
      <button aria-label="縮小畫布" onClick={() => setZoom(Math.max(.35,scale-.1))}><Minus size={14}/></button>
      {Math.round(scale*100)}%
      <button aria-label="放大畫布" onClick={() => setZoom(Math.min(1.6,scale+.1))}><Plus size={14}/></button>
      <button aria-label="符合寬度" onClick={() => setZoom(0)}><Maximize2 size={14}/></button>
    </div>
    <div className="flow-scroll" ref={outer} onDragOver={e => e.preventDefault()} onDrop={e => {
      e.preventDefault();
      const type = e.dataTransfer.getData("application/x-flow-kind") as FlowKind;
      const rect = e.currentTarget.querySelector(".flow-sheet")!.getBoundingClientRect();
      if (parts.includes(type)) edit?.add(type,clamp((e.clientX-rect.left)/scale-W/2),clamp((e.clientY-rect.top)/scale-H/2));
    }}>
      <div style={{width:w*scale,height:h*scale,margin:"0 auto"}}>
        <div className="flow-sheet" style={{width:w,height:h,transform:"scale("+scale+")"}}>
          <svg width={w} height={h} aria-hidden="true">
            {displayed.flatMap(n => n.inputs.map((link,i) => {
              const from = displayed.find(f => f.id === link);
              if (!from) return null;
              const x = from.x+W/2, y = from.y+H, end = portX(n,i), d = Math.max(25,Math.abs(n.y-y)*.55);
              const target = stage(n.id);
              const used = stage(link) && target && (!target.route || target.route === link || target.route === "both");
              return <g key={n.id+i} className={used ? "used" : ""}>
                <path d={`M${x},${y} C${x},${y+d} ${end},${n.y-d} ${end},${n.y-7}`}/>
                <path d={`M${end-4},${n.y-13} l4,5 4,-5`}/>
              </g>;
            }))}
          </svg>
          {displayed.map(n => {
            const Icon = icons[n.type], s = stage(n.id);
            const caption = describe(n,models);
            const detail = s?.score != null ? `分數 ${s.score.toFixed(5)}${s.threshold != null ? " · 門檻 "+s.threshold : ""}` : caption;
            return <div className="flow-card" key={n.id} data-node={n.id} data-kind={n.type}
              data-selected={(edit?.selected ?? inspect) === n.id} data-used={!!s} data-muted={!!result && !s}
              style={{left:n.x,top:n.y,width:W,height:H}}>
              <button className="flow-grab" title={caption} onClick={() => edit ? edit.select(n.id) : inspectNode(n.id)}
                onPointerDown={e => {
                  if (!edit || e.button !== 0) return;
                  e.currentTarget.setPointerCapture(e.pointerId);
                  edit.select(n.id);
                  setDrag({id:n.id,x:n.x,y:n.y,startX:e.clientX-n.x*scale,startY:e.clientY-n.y*scale});
                }}
                onPointerMove={e => {
                  if (drag?.id === n.id) setDrag({...drag,x:clamp((e.clientX-drag.startX)/scale),y:clamp((e.clientY-drag.startY)/scale)});
                }}
                onPointerCancel={() => setDrag(undefined)}
                onPointerUp={() => {
                  if (drag?.id === n.id) edit?.move(n.id,drag.x,drag.y);
                  setDrag(undefined);
                }}>
                <span><Icon size={16}/> {labels[n.type]} <small>{n.id}</small>{s ? <Check size={15}/> : edit && <GripVertical size={14}/>}</span>
                <span className="truncate">{s?.score != null && n.type === "model" ? s.score.toFixed(5)+" · "+caption :
                  s?.score != null && n.type === "blend" ? s.score.toFixed(5)+" · "+caption : detail}</span>
              </button>
              {n.inputs.map((link,i) => <button key={i} className="flow-port" data-wired={!!link}
                disabled={!edit} style={{left:portX(n,i)-n.x}} title={ports[n.type][i]}
                aria-label={n.id+" "+ports[n.type][i]} onClick={() => {
                  if (pending) edit?.connect(n.id,i,pending);
                  else edit?.select(n.id);
                }} onDragOver={e => e.preventDefault()} onDrop={e => {
                  const source = e.dataTransfer.getData("application/x-flow-link");
                  if (source) { e.preventDefault(); e.stopPropagation(); edit?.connect(n.id,i,source); }
                }}>{n.inputs.length>1 && <small>{ports[n.type][i]}</small>}</button>)}
              {n.type !== "output" && <button className="flow-port out" data-wired={pending===n.id} disabled={!edit}
                draggable={!!edit} onDragStart={e => e.dataTransfer.setData("application/x-flow-link",n.id)}
                aria-label={n.id+" 連出"} onClick={() => edit?.wire(n.id===pending?"":n.id)}/>}
            </div>;
          })}
        </div>
      </div>
    </div>
    {!edit && nodes.filter(n => n.id === inspect).map(n => {
      const s = stage(n.id);
      return <p key={n.id}>{n.id} · {labels[n.type]} · {describe(n,models)}
        {result && !s && " · 本次未執行"}
        {s?.score != null && " · 分數 "+s.score}
        {s?.threshold != null && " · 門檻 "+s.threshold}
        {s?.prediction != null && (s.prediction ? " · 陽性" : " · 陰性")}
        {s?.reason && " · "+s.reason}</p>;
    })}
  </div>;
}

export function FlowViewer({model, nodes, result}: {model: ModelInfo; nodes: FlowNode[]; result?: Result}) {
  const [open,setOpen] = useState(false);
  const action = result ? "查看本次路徑" : "查看推論結構";
  return <><button onClick={() => setOpen(true)}><Network size={15}/>{action}</button>
    {open && createPortal(<dialog className="inference-map flow-viewer" aria-label={action}
      ref={showDialog} onClose={() => setOpen(false)}>
      <header><strong>{model.name} · {action}</strong><form method="dialog"><button aria-label="關閉流程"><X size={16}/></button></form></header>
      <Board nodes={nodes} models={[]} result={result}/>
      {result && <p>最終分類 · {result.label}　分數 {result.score}　門檻 {result.threshold ?? "—"}</p>}
    </dialog>,document.body)}
  </>;
}
function showDialog(dialog: HTMLDialogElement | null) { dialog?.showModal(); }

type Props = {
  models: ModelInfo[]; disabled: boolean;
  submit(graph: FlowDraft, save: boolean): Promise<FlowSummary | undefined>;
  predict(id: string): void;
};
export function FlowEditor({models,disabled,submit,predict}: Props) {
  const leaves = models.filter(m => m.id !== "demo" && m.validation?.valid && m.engine !== "visual_flow_v1");
  const saved = models.filter(m => m.inferenceStructure?.kind === "visual_flow_v1");
  const [draft,setDraft] = useState<FlowDraft>(() => {
    try {
      const data = JSON.parse(localStorage.getItem(draftKey) || "null");
      if (Array.isArray(data?.nodes) && data.nodes.length) return data;
    } catch { /* Fresh workspace. */ }
    return starter(leaves.length > 1 ? "blend" : "single", leaves);
  });
  const [past,history] = useState<FlowDraft[]>([]);
  const [future,forward] = useState<FlowDraft[]>([]);
  const [selected,select] = useState("n2");
  const [pending,wire] = useState("");
  const [notice,message] = useState("");
  const [savedId,setSaved] = useState("");
  const [persisted,persist] = useState(true);
  useEffect(() => {
    try { localStorage.setItem(draftKey, JSON.stringify(draft)); persist(true); }
    catch { persist(false); }
  },[draft]);
  const {nodes} = draft;
  const current = nodes.find(n => n.id === selected) ?? nodes[0];
  const origin = saved.find(m => m.id === draft.sourceId);
  const embedded = origin?.inferenceStructure?.kind === "visual_flow_v1" ?
    origin.inferenceStructure.nodes.filter(n => n.type === "model") : [];
  const first = nodes.find(n => n.type === "model" && n.modelId);
  const schema = first?.modelId?.startsWith("@") ? origin?.inputSchema :
    leaves.find(m => m.id === first?.modelId)?.inputSchema;
  function change(next: FlowDraft, back = false) {
    if (!back) { history([...past.slice(-39),draft]); forward([]); }
    setDraft(next); message(""); setSaved(""); wire("");
  }
  function patch(id: string, values: Partial<FlowNode>) {
    change({...draft,nodes:nodes.map(n => n.id === id ? {...n,...values} : n)});
  }
  function connect(id: string, i: number, source: string) {
    const n = nodes.find(item => item.id === id)!;
    const visited = new Set<string>();
    function cycle(key: string): boolean {
      if (key === id) return true;
      if (visited.has(key)) return false;
      visited.add(key);
      return !!nodes.find(v => v.id===key)?.inputs.some(cycle);
    }
    if (source && (cycle(source) || (n.type === "model") !== (nodes.find(v => v.id===source)?.type === "input"))) {
      message("無法連接，請檢查是否形成循環，或將資料輸入接到模型以外的節點。"); wire(""); return;
    }
    patch(id,{inputs:n.inputs.map((v,j) => j===i ? source : v)}); select(id);
  }
  function add(type: FlowKind, x?: number, y?: number) {
    if (nodes.length >= 40) { message("每個流程最多 40 個節點。"); return; }
    const id = "n"+(1+Math.max(...nodes.map(n => +n.id.slice(1))));
    let top = y ?? 26;
    if (y == null) while (nodes.some(n => n.x < W+45 && Math.abs(n.y-top)<H+20)) top+=110;
    const item = makeNode(type,id,x??18,top);
    if (type === "model") item.inputs = [nodes.find(n => n.type==="input")!.id];
    else if (!["input","output"].includes(current.type)) item.inputs[0] = current.id;
    change({...draft,nodes:[...nodes,item]}); select(id);
  }
  function remove() {
    change({...draft,nodes:nodes.filter(n => n.id!==current.id).map(n => ({
      ...n,inputs:n.inputs.map(i => i===current.id ? "" : i),
    }))}); select("n1");
  }
  function arrange() {
    const levels = new Map<string,number>();
    function level(n: FlowNode): number {
      if (!levels.has(n.id)) {
        levels.set(n.id,0);
        levels.set(n.id,Math.max(-1,...nodes.filter(v => n.inputs.includes(v.id)).map(level))+1);
      }
      return levels.get(n.id)!;
    }
    const groups = nodes.map(level);
    const width = Math.max(576,...groups.map(g => groups.filter(v => v===g).length*220));
    change({...draft,nodes:nodes.map((n,i) => {
      const row = nodes.filter((_,j) => groups[i]===groups[j]);
      return {...n,x:(width-220*row.length)/2+220*row.indexOf(n)+14,y:26+groups[i]*118};
    })});
  }
  async function run(save: boolean) {
    message(""); setSaved("");
    const info = await submit(draft,save);
    if (info) {
      setSaved(info.id ?? "");
      message((save ? "已加入本機模型" : "結構驗證通過") + " · " + info.models + " 個模型節點 · " + info.fields + " 欄" +
        (info.target ? " · 目標 "+info.target : ""));
    }
  }
  const set = (v: Partial<FlowNode>) => patch(current.id,v);
  const edits = {selected,pending,select,wire,connect,add,move:(id:string,x:number,y:number) => {
    if (!nodes.some(n => n.id===id && n.x===x && n.y===y)) patch(id,{x,y});
  }};
  const op = current.op || "present";
  return <section className="graph-editor panel" aria-label="流程編輯器">
    <div className="ge-row">
      <h2>流程編輯器</h2>
      <input aria-label="流程名稱" maxLength={80} value={draft.name} onChange={e => change({...draft,name:e.target.value})}/>
      <button disabled={disabled} onClick={() => void run(false)}><Check size={15}/>驗證流程</button>
      <button className="primary" disabled={disabled || !draft.name.trim()} onClick={() => void run(true)}><Save size={15}/>另存為模型</button>
    </div>
    <div className="ge-row">
      <select aria-label="套用流程範本" value="" onChange={e => {
        if (!e.target.value) return;
        change(starter(e.target.value as keyof typeof templates,leaves)); select("n2");
      }}><option value="">套用範本</option>{Object.entries(templates).map(([key,label]) =>
        <option key={key} value={key}>{label}</option>)}</select>
      <select aria-label="從既有流程建立副本" value="" disabled={!saved.length} onChange={e => {
        const model = saved.find(m => m.id===e.target.value);
        if (model?.inferenceStructure?.kind === "visual_flow_v1") {
          change({name:(model.name+" 副本").slice(0,80),sourceId:model.id,nodes:model.inferenceStructure.nodes});
          select("n2");
        }
      }}><option value="">開啟流程副本</option>{saved.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</select>
      <button aria-label="復原" disabled={!past.length} onClick={() => {
        forward([draft,...future]); history(past.slice(0,-1)); change(past[past.length-1],true);
      }}><Undo2 size={15}/></button>
      <button aria-label="重做" disabled={!future.length} onClick={() => {
        history([...past,draft]); forward(future.slice(1)); change(future[0],true);
      }}><Redo2 size={15}/></button>
      <button onClick={arrange}><Network size={15}/>自動排列</button>
      <small>{persisted ? "草稿已存於本機" : "草稿未儲存"}</small>
    </div>
    <div className="ge-row ge-palette">
      {parts.map(type => {
        const Icon = icons[type];
        return <button key={type} draggable title={"拖曳或按一下新增"+labels[type]} aria-label={"新增"+labels[type]}
          onDragStart={e => e.dataTransfer.setData("application/x-flow-kind",type)} onClick={() => add(type)}>
          <Icon size={15}/>{labels[type]}</button>;
      })}
    </div>
    <div className="ge-layout">
      <Board nodes={nodes} models={leaves} edit={edits}/>
      <aside className="ge-settings" key={current.id}>
        <div className="ge-row"><h3>{labels[current.type]} · {current.id}</h3>
          {!["input","output"].includes(current.type) && <button aria-label="刪除節點" onClick={remove}><Trash2 size={15}/></button>}
        </div>
        {current.type === "model" && <>
          <label>本機模型<select aria-label="節點模型" value={current.modelId ?? ""} onChange={e =>
            set({modelId:e.target.value,name:embedded.find(n => n.modelId===e.target.value)?.name})}>
            <option value="">選擇模型</option>{embedded.map(m => <option key={m.id} value={m.modelId}>內嵌 · {m.name}</option>)}
            {leaves.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select></label>
          {!leaves.length && !embedded.length && <p>請先匯入或訓練一個模型。</p>}
          <p>{describe(current,leaves)}</p>
        </>}
        {current.inputs.map((link,i) => <label key={i}>{ports[current.type][i]}來源
          <select aria-label={ports[current.type][i]+"來源"} value={link} onChange={e => connect(current.id,i,e.target.value)}>
            <option value="">尚未連線</option>
            {nodes.filter(n => n.id!==current.id && n.type!=="output" && (current.type==="model")===(n.type==="input"))
              .map(n => <option key={n.id} value={n.id}>{n.id} · {n.type==="model" ? describe(n,leaves) : labels[n.type]}</option>)}
          </select></label>)}
        {current.type==="blend" && <>
          <label>第一路權重<input type="number" min="0" max="1" step="any" value={current.weight ?? ""}
            onChange={e => set({weight:e.target.value==="" ? undefined : +e.target.value})}/></label>
          <p>{describe(current,leaves)}。第二路自動補足至 100%。融合後請連接分類門檻。</p>
        </>}
        {(current.type==="threshold" || current.type==="vote") && <>
          <label>陽性門檻<input type="number" min="0" max="1" step="any" value={current.threshold ?? ""}
            onChange={e => set({threshold:e.target.value==="" ? undefined : +e.target.value})}/></label>
          <p>{current.type==="vote" ? "兩路各一票。陽性占比達門檻即為陽性，0.5 表示平票判為陽性。" : "機率大於或等於門檻時判為陽性。"}</p>
        </>}
        {current.type==="switch" && <>
          <label>分流條件<select value={op} onChange={e => set({op:e.target.value})}>
            {Object.entries(ops).map(([key,label]) => <option key={key} value={key}>{label}</option>)}
          </select></label>
          {op!=="lab" && <label>比較欄位<select value={current.field} onChange={e => set({field:e.target.value})}>
            <option value="">選擇欄位</option>{schema?.fields.map(f => <option key={f.name}>{f.name}</option>)}
          </select></label>}
          {!["lab","present"].includes(op) && <label>比較值<input value={current.value} maxLength={512}
            placeholder={op==="in" ? "多項用半形逗號分隔" : ""} onChange={e => set({value:e.target.value})}/></label>}
          <p>根據原始輸入選擇一路執行。空白視為不符合。</p>
        </>}
        {current.type==="rescue" && <p>主判陽性直接保留。主判陰性時才呼叫第二路，僅在救援陽性時改判。</p>}
        <div className="ge-guide"><b>組合規則</b>
          <p>子模型須使用相同欄位與目標。請確認陽性定義一致。多門檻模型可用於投票、分流和救援。</p>
          <p>另存時會封裝子模型，保留原模型。推論上下文需另行綁定。</p>
        </div>
      </aside>
    </div>
    <div className="ge-row" role="status">
      {notice || `${nodes.length} 個節點 · 點選節點以設定來源與參數`}
      {savedId && <button onClick={() => predict(savedId)} disabled={disabled || !models.find(m=>m.id===savedId)?.usable}>選用並預測</button>}
    </div>
  </section>;
}
