import { useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { ArrowDown, GitFork, X } from "lucide-react";
import type { ModelInfo, Result, StageDecision } from "../shared/api";
import "./inference-diagram.css";
import { FlowViewer } from "./flow-editor";

function Step({ id, active, children }: { id: string; active: boolean; children: ReactNode }) {
  return <div className="flow-step" data-step={id} data-active={active}>
    {active && <span className="flow-check" aria-label="本次路徑">✓</span>}
    {children}
  </div>;
}

function Values({ stage, threshold, weight }: {
  stage?: StageDecision; threshold?: number; weight?: number;
}) {
  const limit = stage?.threshold ?? threshold;
  const share = stage?.weight ?? weight;
  return <>
    {share != null && <span>融合權重 {share * 100}%</span>}
    {stage?.score != null && <span>分數 {stage.score}</span>}
    {limit != null && <span>陽性門檻 ≥ {limit}</span>}
  </>;
}

export function InferenceDiagram({ model, result }: { model: ModelInfo; result?: Result }) {
  const [open, setOpen] = useState(false);
  const graph = model.inferenceStructure;
  if (graph?.kind === "visual_flow_v1") return <FlowViewer model={model} nodes={graph.nodes} result={result}/>;
  const limits = model.thresholds;
  if (graph?.kind !== "r4_a1_optimized" || !graph.labCount || !graph.rescueBlocks?.length ||
      !Number.isFinite(graph.weights?.catboost_k4) || !Number.isFinite(graph.weights?.tabpfn_fast_k2) ||
      !limits || !Number.isFinite(limits.l2) || !Number.isFinite(limits.lab_minus_causilo)) {
    return result ? null : <span className="flow-empty">此模型尚無可用的推論結構圖</span>;
  }
  const executed = (id: string) => result?.stages?.find(s => s.stageId === id && s.status === "executed");
  const routing = executed("lab_routing");
  const minus = executed("lab_minus_causilo");
  const cb = executed("stage1_catboost_k4");
  const tp = executed("stage1_tabpfn_k2");
  const blend = executed("stage1_l2_blend");
  const rescue = executed("stage2_rescue");
  const check = result?.stages?.find(s => s.stageId === "stage2_rescue");
  const component = (name: string, fallback: string) =>
    model.components?.find(c => c.name?.toLowerCase().includes(name))?.name ?? fallback;
  const causilo = component("causilo", "Causilo 1.5.1 K2");
  const action = result ? "查看本次路徑" : "查看推論結構";
  const arrow = <ArrowDown size={17} aria-hidden="true" />;
  return <>
    <button type="button" onClick={() => setOpen(true)}>
      <GitFork size={15} aria-hidden="true" /> {action}
    </button>
    {open && createPortal(<dialog ref={showDiagram} onClose={() => setOpen(false)} className="inference-map" aria-label={action}>
      <header>
        <div><strong>{result ? "本次推論路徑" : "推論結構"} · {model.name}</strong>
          <div>{result ? "✓ 標示本次經過的步驟與實際分數" : "依模型套件顯示分流規則與分類門檻"}</div>
        </div>
        <form method="dialog"><button aria-label="關閉結構圖"><X size={17} /></button></form>
      </header>
      <div className="flow-body">
        <Step id="lab_routing" active={!!routing}>
          <b>資料前處理 → LAB 分流</b>
          <span>解析欄位與缺失值、對應主診斷區塊。{graph.labCount} 項 LAB 中是否至少一項有有效值？（含 0）</span>
        </Step>
        <div className="flow-branches">
          <div className="flow-lane" data-current={routing?.route === "LAB_MINUS"}>
            <b>{arrow} 否 · LAB−</b>
            <Step id="lab_minus_causilo" active={!!minus}>
              <b>{causilo}</b>
              <Values stage={minus} threshold={limits.lab_minus_causilo} />
              <span>直接分類，不進入救援</span>
            </Step>
            <div className="flow-line" />
            {arrow}
          </div>
          <div className="flow-lane" data-current={routing?.route === "LAB_PLUS"}>
            <b>{arrow} 是 · LAB+</b>
            <div className="flow-pair">
              <Step id="stage1_catboost_k4" active={!!cb}>
                <b>{component("catboost", "CatBoost K4")}</b>
                <Values stage={cb} weight={graph.weights.catboost_k4} />
              </Step>
              <Step id="stage1_tabpfn_k2" active={!!tp}>
                <b>{component("tabpfn", "TabPFN-3.5-Fast K2")}</b>
                <Values stage={tp} weight={graph.weights.tabpfn_fast_k2} />
              </Step>
            </div>
            {arrow}
            <Step id="stage1_l2_blend" active={!!blend}>
              <b>第一階段 · L2 加權融合</b>
              <Values stage={blend} threshold={limits.l2} />
              <span>陽性直接保留，陰性檢查救援資格</span>
            </Step>
            <div className="flow-decision">
              <div className="flow-lane" data-current={blend?.prediction === 1}>
                <b>{arrow} 陽性</b>
                <Step id="retain" active={blend?.prediction === 1}>保留陽性</Step>
                <div className="flow-line" />
                {arrow}
              </div>
              <div className="flow-lane" data-current={blend?.prediction === 0}>
                <b>{arrow} 陰性</b>
                <Step id="eligibility" active={blend?.prediction === 0}>
                  <b>主診斷屬於 {graph.rescueBlocks.join("、")}？</b>
                  <span data-exit={blend?.prediction === 0 && check?.status === "not_applicable"}>否 → 維持陰性，直接輸出</span>
                </Step>
                <b data-current={!!rescue}>{arrow} 是</b>
                <Step id="stage2_rescue" active={!!rescue}>
                  <b>第二階段 · {causilo} 救援</b>
                  {limits.rescue_causilo == null ? <span>套件未設定救援門檻，略過救援</span> :
                    <><Values stage={rescue} threshold={limits.rescue_causilo} />
                      <span>達門檻才改判陽性（0 → 1），否則維持陰性</span></>}
                </Step>
                {arrow}
              </div>
            </div>
          </div>
        </div>
        <Step id="final" active={!!result}>
          <b>最終分類 · {result ? result.label || (result.positive ? "陽性" : "陰性") : "陰性（0）／陽性（1）"}</b>
          {result && <span>{result.routeLabel || result.route} · 分數 {result.score} · 實際採用門檻 {result.threshold}</span>}
        </Step>
        {check && <p>第二階段{check.statusLabel} · {check.reason || check.note}</p>}
      </div>
    </dialog>, document.body)}
  </>;
}

function showDiagram(dialog: HTMLDialogElement | null) {
  dialog?.showModal();
}
