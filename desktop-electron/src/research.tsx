import { useState } from "react";
import type { ReportCatalog, ResearchModel, Scores } from "../shared/api";
import type { RankingSection } from "./workspace-sections";

const scoreMeasures = ["F1", "AP", "Precision", "Recall"] as const;
const measures = ["F1", "AP", "ROC-AUC", "Precision", "Recall"] as const;
type Measure = typeof measures[number];
const scoreText = (value: number | null | undefined) => value?.toFixed(5) ?? "—";
const signed = (value: number) => `${value >= 0 ? "+" : ""}${value.toFixed(5)}`;

export function ScoreDetails({ scores }: { scores: Scores }) {
  return <table className="score-table"><thead><tr>{scoreMeasures.map(metric => <th key={metric}>{metric}</th>)}</tr></thead>
    <tbody><tr>{scoreMeasures.map(metric => <td key={metric}>{scoreText(scores[metric])}</td>)}</tr></tbody>
  </table>;
}

export function FoldChart({ values }: { values: number[] }) {
  if (!values.length) return <p className="muted">此方案未提供逐折指標。</p>;
  return <div className="fold-chart" aria-label="逐折 F1">
    {values.map((value, index) => <div key={index}><span>第 {index + 1} 折</span><progress value={value} max={1} /><b>{value.toFixed(5)}</b></div>)}
  </div>;
}

function Matrix({ scores }: { scores: Scores }) {
  return <table className="confusion" aria-label="混淆矩陣">
    <thead><tr><th>實際＼預測</th><th>陽性</th><th>陰性</th></tr></thead>
    <tbody><tr><th>陽性</th><td className="correct"><span>TP</span>{scores.TP.toLocaleString()}</td>
      <td className="wrong"><span>FN</span>{scores.FN.toLocaleString()}</td></tr>
    <tr><th>陰性</th><td className="wrong"><span>FP</span>{scores.FP.toLocaleString()}</td>
      <td className="correct"><span>TN</span>{scores.TN.toLocaleString()}</td></tr></tbody>
  </table>;
}

function ErrorChart({ rows, active, select }: {
  rows: Array<{ model: ResearchModel; score: Scores }>; active: string; select(name: string): void;
}) {
  const lowX = Math.min(...rows.map(row => row.score.FP));
  const highX = Math.max(...rows.map(row => row.score.FP));
  const lowY = Math.min(...rows.map(row => row.score.FN));
  const highY = Math.max(...rows.map(row => row.score.FN));
  return <svg className="scatter" viewBox="0 0 470 250" role="group" aria-label="誤報 FP 與漏判 FN 散點圖">
    <path d="M52 22V205H440" className="scatter-axis" />
    <text x="55" y="16">FN　{highY}</text><text x="7" y="204">{lowY}</text>
    <text x="53" y="226">{lowX}</text><text x="377" y="226">FP　{highX}</text>
    {rows.map(({ model, score }) => {
      const x = 61 + ((score.FP - lowX) / Math.max(1, highX - lowX)) * 368;
      const y = 195 - ((score.FN - lowY) / Math.max(1, highY - lowY)) * 161;
      return <circle key={model.name} cx={x} cy={y} r={active === model.name ? 7 : 4}
        className={active === model.name ? "scatter-active" : ""} tabIndex={0} role="button"
        aria-label={`${model.name}，FP ${score.FP}，FN ${score.FN}`} onClick={() => select(model.name)}
        onKeyDown={event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(model.name); } }}>
        <title>{model.name} · FP {score.FP} · FN {score.FN}</title>
      </circle>;
    })}
  </svg>;
}

export function Rankings({ catalog, view }: { catalog: ReportCatalog; view: RankingSection }) {
  const [seed, setSeed] = useState(catalog.seeds[0]);
  const [evaluation, setEvaluation] = useState("");
  const [scope, setScope] = useState("all");
  const [metric, setMetric] = useState<Measure>("F1");
  const [family, setFamily] = useState("");
  const [query, setQuery] = useState("");
  const [active, setActive] = useState("");
  const [pairScope, setPairScope] = useState("all");
  const [baseline, setBaseline] = useState("");
  const holdout = catalog.protocol === "病患分組保留集";
  const evaluations = new Map(catalog.rows.flatMap(model => model.evaluationSet
    ? [[model.evaluationSet, model.projectTitle ?? "未命名專案"] as const] : []));
  const currentEvaluation = evaluations.has(evaluation) ? evaluation : evaluations.keys().next().value;
  const comparable = holdout ? catalog.rows.filter(model => model.evaluationSet === currentEvaluation) : catalog.rows;
  const activeSeed = catalog.seeds.includes(seed) ? seed : catalog.seeds[0];
  const families = [...new Set(comparable.map(model => model.family))].sort();
  const matches = comparable.filter(model => (holdout || model.seed === activeSeed) && model.scores[scope]
    && (!family || model.family === family) && model.name.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()))
    .map(model => ({ model, score: model.scores[scope] }));
  const rows = matches.filter(row => metric !== "ROC-AUC" || row.score[metric] != null)
    .sort((a, b) => (b.score[metric] ?? -1) - (a.score[metric] ?? -1) || a.model.name.localeCompare(b.model.name));
  const current = rows.find(row => row.model.name === active) ?? rows[0];
  const best = rows[0]?.score[metric] ?? 0;
  const top = rows.filter(row => row.score[metric] != null).slice(0, 12);
  const maxGap = Math.max(.0001, ...top.map(row => best - row.score[metric]!));
  const paired = catalog.pairs.filter(pair => pair.scope === pairScope && (!baseline || baseline === pair.baseline));
  const repeated = [...new Set(catalog.rows.map(row => row.name))]
    .map(name => ({ name, scores: catalog.seeds.map(id => catalog.rows.find(row => row.name === name && row.seed === id)?.scores.all.F1) }))
    .filter(item => item.scores.every(score => score !== null && score !== undefined))
    .map(item => {
      const scores = item.scores as number[];
      return { ...item, scores, mean: scores.reduce((total, value) => total + value, 0) / scores.length, low: Math.min(...scores) };
    }).sort((a, b) => b.low - a.low || b.mean - a.mean);

  return <section className="panel" id="ranking">
    <div className="section-head"><div><h2>{{ rank: holdout ? "已交付模型保留集排行" : "開發集模型排行", seeds: "跨分折比較", pairs: "配對比較" }[view]}</h2>
      <p>{catalog.protocol ?? "病患分組外折 OOF"}</p></div></div>
    {view === "rank" && <>
      <div className="rank-filters">
        {holdout ? <label className="control">評估資料<select value={currentEvaluation ?? ""} onChange={event => {
          setEvaluation(event.target.value);
          setActive("");
        }}>{[...evaluations].map(([id, title]) => <option value={id} key={id}>{title} · 資料與分折 {id}</option>)}</select></label>
          : <label className="control">隨機種子（Seed）<select value={activeSeed} onChange={event => setSeed(event.target.value)}>{catalog.seeds.map(id => <option key={id}>{id}</option>)}</select></label>}
        <label className="control">族群<select aria-label="族群" value={scope} onChange={event => setScope(event.target.value)}>{Object.entries(catalog.cohorts).map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select></label>
        <label className="control">排序指標<select value={metric} onChange={event => setMetric(event.target.value as Measure)}>{measures.map(name => <option key={name}>{name}</option>)}</select></label>
        <label className="control">家族<select value={family} onChange={event => setFamily(event.target.value)}><option value="">全部</option>{families.map(name => <option key={name}>{name}</option>)}</select></label>
        <label className="control">搜尋模型<input value={query} onChange={event => setQuery(event.target.value)} /></label>
      </div>
      {holdout && comparable[0] && <p className="muted">隨機種子（Seed）{comparable[0].seed}</p>}
      {metric === "ROC-AUC" && <p className="muted">{holdout ? "保留集" : "合併外折"} ROC-AUC · {rows.length}／{matches.length} 個模型有分數</p>}
      {current ? <>
        <div className="chart-pair">
          <div className="chart-card">
            <h3>{metric} 距首位（百分點）</h3>
            {top.map(({ model, score }) => {
              const value = score[metric]!;
              const gap = best - value;
              const label = `${model.name} · ${metric} ${scoreText(value)} · 差 ${(100 * gap).toFixed(3)} 個百分點`;
              return <button className="rank-item" key={model.name} title={label} aria-label={label}
                aria-pressed={current.model.name === model.name} onClick={() => setActive(model.name)}>
                <span>{model.name}</span><progress aria-hidden="true" value={gap} max={maxGap} /><b>{(100 * gap).toFixed(3)}</b>
              </button>;
            })}
          </div>
          <div className="chart-card"><h3>誤報與漏判</h3><ErrorChart rows={rows} active={current.model.name} select={setActive} /></div>
        </div>
        <div className="records-scroll research-table"><table>
          <thead><tr><th>模型</th>{holdout && <th>評估來源</th>}{measures.map(name => <th key={name}>{name}</th>)}<th>FP</th><th>FN</th></tr></thead>
          <tbody>{rows.map(({ model, score }) => <tr key={model.name} className={model.name === current.model.name ? "selected" : ""}>
            <td><button className="row-link" onClick={() => setActive(model.name)}>{model.name}</button></td>
            {holdout && <td>{model.evidence}</td>}
            {measures.map(name => <td key={name}>{scoreText(score[name])}</td>)}
            <td>{score.FP}</td><td>{score.FN}</td>
          </tr>)}</tbody>
        </table></div>
        <div className="section-head research-detail"><div><h3>{current.model.name}</h3><p>{current.model.evidence} · {current.model.source}</p></div></div>
        <div className="chart-pair">
          <div className="chart-card"><h3>混淆矩陣</h3><Matrix scores={current.score} /></div>
          {!holdout && <div className="chart-card"><h3>逐折 F1（整體）</h3><FoldChart values={current.model.folds} /></div>}
        </div>
      </> : <p className="catalog-empty">{metric === "ROC-AUC" ? "目前篩選條件沒有可核對的 ROC-AUC。" : "查無符合條件的彙總結果。"}</p>}
    </>}
    {view === "seeds" && <div className="records-scroll research-table"><table>
      <thead><tr><th>模型</th>{catalog.seeds.map(id => <th key={id}>{id}</th>)}<th>最低 F1</th><th>平均 F1</th></tr></thead>
      <tbody>{repeated.map(item => <tr key={item.name}><td>{item.name}</td>{item.scores.map((score, i) => <td key={i}>{scoreText(score)}</td>)}<td>{scoreText(item.low)}</td><td>{scoreText(item.mean)}</td></tr>)}</tbody>
    </table>{!repeated.length && <p>目前沒有完整三分折資料。</p>}</div>}
    {view === "pairs" && <>
      <div className="rank-filters">
        <label className="control">配對族群<select value={pairScope} onChange={event => setPairScope(event.target.value)}>
          {[...new Set(catalog.pairs.map(pair => pair.scope))].map(id => <option key={id} value={id}>
            {catalog.cohorts[id] ?? ({ LAB_plus: "LAB+ 有有效檢驗", LAB_minus: "LAB− 無有效檢驗", LAB_plus_three_blocks: "LAB+ 三區聯集", LAB_plus_non_target: "LAB+ 非目標區塊", persistent_162: "162 筆持續漏判" } as Record<string, string>)[id] ?? id}
          </option>)}
        </select></label>
        <label className="control">配對基線<select value={baseline} onChange={event => setBaseline(event.target.value)}>
          <option value="">全部</option>{[...new Set(catalog.pairs.map(pair => pair.baseline))].map(name => <option key={name}>{name}</option>)}
        </select></label>
      </div>
      <div className="records-scroll research-table"><table>
        <thead><tr><th>方案</th><th>基線</th><th>ΔF1</th><th>配對 95% CI</th><th>錯誤變化</th></tr></thead>
        <tbody>{paired.map(pair => <tr key={`${pair.name}-${pair.baseline}`}><td>{pair.name}</td><td>{pair.baseline}</td>
          <td>{signed(pair.delta)}</td><td>[{signed(pair.lower)}, {signed(pair.upper)}]</td>
          <td>{Object.entries(pair.errorChanges).map(([label, count]) => `${label} ${count}`).join(" · ")}</td></tr>)}</tbody>
      </table>{!paired.length && <p>目前沒有符合的配對結果。</p>}</div>
    </>}
    {catalog.issues.length > 0 && <details className="raw-fields"><summary>報告來源狀態</summary>
      <ul>{catalog.issues.map(([file, reason]) => <li key={file}>{file} · {reason}</li>)}</ul></details>}
  </section>;
}
