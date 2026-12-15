import { Activity, Check, ClipboardCheck, FlaskConical, FolderOpen, Sparkles, Square } from "lucide-react";
import { TRAINING_ENGINES } from "../shared/api";
import type { Inspection, PreparedFeatureType, PreparedMapping, PreparedTypeOverride, TrainStatus, TrainingSource } from "../shared/api";
import { FoldChart, ScoreDetails } from "./research";
import { PreparedQualityReport } from "./prepared-quality";

export function TrainingPanel({ section, source, inspection, status, busy, onChoose, onChooseK4, onSample,
  onInspect, onCreateGoal, onCancel, onTry, onAnalyze, preparedFeatures, onPreparedFeatures,
  preparedTypes, onPreparedType, preparedMapping, onPreparedMapping }: {
  section: string; source: TrainingSource | null; inspection: Inspection | null; status: TrainStatus | null;
  busy: boolean;
  onChoose(): void; onChooseK4?(): void; onSample(): void; onInspect(): void;
  onCancel(): void; onTry(id: string): void;
  onCreateGoal(): void;
  onAnalyze?(): void;
  preparedFeatures: string[];
  onPreparedFeatures(features: string[]): void;
  preparedTypes: PreparedTypeOverride[];
  onPreparedType(name: string, type: PreparedFeatureType): void;
  preparedMapping?: PreparedMapping;
  onPreparedMapping(mapping: PreparedMapping): void;
}) {
  const active = status?.status === "running" || status?.status === "cancelling";
  const prepared = source?.mode === "prepared";
  const customValues = preparedMapping?.positive != null || preparedMapping?.negative != null;
  const roles = [preparedMapping?.label, preparedMapping?.group, preparedMapping?.encounter].filter(Boolean);
  const mappingProblem = !preparedMapping?.label ? "請選擇結果欄。"
    : !preparedMapping.group ? "請選擇病患分組欄。"
      : new Set(roles).size !== roles.length ? "每個欄位只能擔任一種角色。"
        : customValues && (!preparedMapping.positive?.trim() || !preparedMapping.negative?.trim()
          || preparedMapping.positive.trim() === preparedMapping.negative.trim()) ? "請填入不同的正類與負類值。" : "";
  const iteration = status?.iteration;
  const profileByName = new Map(inspection?.preparedQuality?.columns.map(profile => [profile.name, profile]));
  const overrides = new Map(preparedTypes);
  const selected = new Set(preparedFeatures);
  const best = iteration?.trials.filter(trial => trial.fold === iteration.fold)
    .reduce<(typeof iteration.trials)[number] | null>((best, trial) => !best || trial.f1 > best.f1 ? trial : best, null);
  return (
    <>
      <section className="panel" hidden={section !== "development"}>
        <div className="section-head"><div><h2>開發資料</h2><p>{source?.name ?? "選擇開發資料，或建立人工驗收資料。"}</p></div>
          {source && <span className="dimension">{prepared ? "表內特徵" : source.mode === "formal" ? "原版 K4" : "人工驗收"}</span>}
        </div>
        <div className="training-actions">
          <button disabled={busy || active} onClick={onChoose}><FolderOpen size={16} /> 匯入已備妥特徵</button>
          {onChooseK4 && <button disabled={busy || active} onClick={onChooseK4}>選擇原版 K4 資料</button>}
          <button disabled={busy || active} onClick={onSample}><FlaskConical size={16} /> 產生人工開發資料</button>
          <button id="inspect-training-button" disabled={busy || active || !source || (prepared && !!mappingProblem)}
            aria-describedby={prepared && mappingProblem ? "training-mapping-help" : undefined} onClick={onInspect}><ClipboardCheck size={16} /> 檢查資料</button>
        </div>
        {prepared && source.schema && preparedMapping && <fieldset className="prepared-mapping" disabled={busy || active}>
          <legend>欄位對應</legend>
          <div className="training-actions">
            {([["label", "結果欄"], ["group", "病患分組欄"], ["encounter", "就診識別欄（選填）"]] as const)
              .map(([key, label]) => <label className="control" key={key}>{label}
                <select aria-label={label} value={preparedMapping[key]} required={key !== "encounter"}
                  onChange={event => onPreparedMapping({ ...preparedMapping, [key]: event.target.value })}>
                  <option value="">{key === "encounter" ? "不指定" : "選擇欄位"}</option>
                  {source.schema!.columns.map(name => <option key={name} value={name}>{name}</option>)}
                </select>
              </label>)}
          </div>
          <div className="training-actions">
            <label className="control">標籤編碼
              <select value={customValues ? "custom" : "binary"} onChange={event => {
                const value = event.target.value === "custom" ? "" : null;
                onPreparedMapping({ ...preparedMapping, positive: value, negative: value });
              }}>
                <option value="binary">1 正類／0 負類</option>
                <option value="custom">自訂正負類值</option>
              </select>
            </label>
            {customValues && (["positive", "negative"] as const).map(key => <label className="control" key={key}>
              {key === "positive" ? "原表正類值" : "原表負類值"}
              <input value={preparedMapping[key] ?? ""} maxLength={100}
                onChange={event => onPreparedMapping({ ...preparedMapping, [key]: event.target.value })} />
            </label>)}
          </div>
        </fieldset>}
        {prepared && mappingProblem && <p id="training-mapping-help" className="text-warm" role="status">{mappingProblem}</p>}
        {inspection && <div className="inspection">
          <strong className={inspection.ok ? "text-teal" : "text-warm"}>{inspection.ok ? "資料檢查通過" : "資料檢查未通過"}</strong>
          <span>{inspection.rows.toLocaleString()} 筆 · {inspection.positives.toLocaleString()} 筆陽性</span>
          <details><summary>查看核對明細</summary>
            <ul>{inspection.checks.map(item => <li key={item.name}>
              <strong>{item.passed ? "通過" : "阻擋"} · {item.name}</strong><span>{item.detail}</span>
            </li>)}</ul>
          </details>
        </div>}
        {inspection?.preparedQuality && <PreparedQualityReport report={inspection.preparedQuality} rows={inspection.rows} />}
        {prepared && inspection?.ok && <button type="button" className="primary" disabled={busy || active}
          onClick={onCreateGoal}>用此開發資料建立目標</button>}
      </section>
      {prepared && <section className="panel" id="feature-catalog" hidden={section !== "features"}>
        <h2>特徵清單</h2>
        {inspection?.preparedFeatures ? <details className="prepared-features">
          <summary>表內特徵（已選 {preparedFeatures.length}／{inspection.preparedFeatures.length} 欄）</summary>
          <p>已排除 {inspection.excludedColumns?.join("、")}。請取消勾選其他識別或由結果衍生的欄位。</p>
          <p>「自動」依當折訓練資料判定。指定型態會套用到所有折。</p>
          <div className="training-actions">
            <button disabled={busy || active} onClick={() => onPreparedFeatures(inspection.preparedFeatures!)}>全選</button>
            <button disabled={busy || active} onClick={() => onPreparedFeatures([])}>清除選取</button>
          </div>
          <div className="prepared-feature-list">
            {inspection.preparedFeatures.map(name => {
              const type = overrides.get(name) ?? "auto";
              const profile = profileByName.get(name);
              const checked = selected.has(name);
              return <div key={name} className="prepared-feature">
                <label><input type="checkbox" checked={checked} disabled={busy || active}
                  onChange={event => onPreparedFeatures(event.target.checked
                    ? [...preparedFeatures, name] : preparedFeatures.filter(feature => feature !== name))} />
                  {name}
                </label>
                <select aria-label={`${name} 欄位型態`} value={type} disabled={!checked || busy || active}
                  onChange={event => onPreparedType(name, event.target.value as PreparedFeatureType)}>
                  <option value="auto">自動</option>
                  <option value="numeric">數值</option>
                  <option value="categorical">類別</option>
                </select>
                {checked && type === "numeric" && !!profile?.text && <small className="text-warm">
                  {profile.text.toLocaleString()} 格無法解析為數值，訓練時視為缺值
                  {profile.numericErrorRows.length > 0 && `（來源列 ${profile.numericErrorRows.slice(0, 5).join("、")}${profile.text > 5 ? "…" : ""}）`}
                </small>}
              </div>;
            })}
          </div>
        </details> : <p>請先在「開發資料」完成資料檢查。</p>}
      </section>}
      {section === "progress" && (!status || status.status === "idle") && <p>目前沒有訓練紀錄。</p>}
      {status && status.status !== "idle" && <section className="panel train-progress" aria-label="訓練進度" hidden={section !== "progress"}>
        <div className="section-head">
          <div><h2>{status.status === "accepted" || status.status === "evaluated" ? <Check size={18} /> : <Activity size={18} />} {iteration ? "自動迭代進度" : "訓練進度"}</h2><p role="status">{status.message}</p></div>
          {active && <button id="stop-training-button" disabled={busy || status.status === "cancelling"} onClick={onCancel}><Square size={14} /> 停止訓練</button>}
          {status.candidate && <button className="primary" disabled={busy} onClick={() => onTry(status.candidate!)}>試用新模型</button>}
        </div>
        <progress max={status.total} value={status.completed} aria-label="已完成的折級作業" />
        <div className="train-counts">
          <span>{status.completed}／{status.total} 組 · 重用 {status.cacheHits} 組</span>
          <span>{Math.round(status.elapsed)} 秒{status.eta !== null && active ? ` · 估計剩 ${Math.ceil(status.eta / 60)} 分鐘` : ""}</span>
        </div>
        {status.queue && <div className="training-result">
          <p>背景探索 · 已完成 {status.queue.history.length}／{status.queue.rounds} 輪 ·
            已用 {(status.queue.seconds / 60).toFixed(1)}／{status.queue.minutes} 分鐘</p>
          {status.queue.phase === "running" && <p>正在處理第 {status.queue.round} 輪</p>}
          {status.queue.decision && <p>後續輪來源 · {status.queue.decision}</p>}
          {status.queue.history.length > 0 && <ul>{status.queue.history.map(round =>
            <li key={round.engine}>{TRAINING_ENGINES[round.engine]} · 外折 F1 {round.f1.toFixed(5)} · 基準 {round.baselineF1.toFixed(5)}</li>)}</ul>}
        </div>}
        {onAnalyze && (status.metrics || !!iteration?.trials.length) && <div className="training-actions">
          <button disabled={busy} onClick={onAnalyze}><Sparkles size={15} /> 分析下一步</button>
        </div>}
        {status.saved !== null && <p>保留 {status.saved} 組檢查點</p>}
        {iteration && <div className="training-result">
          <p>{TRAINING_ENGINES[iteration.engine]} · {iteration.device.toUpperCase()} · 本次新擬合 {iteration.newFits} 次
            {iteration.dataMode === "prepared" && ` · 表內特徵 ${iteration.featureCount} 欄`}</p>
          {best && <p>第 {best.fold} 外折目前最佳內層 F1 <strong>{best.f1.toFixed(5)}</strong> · 候選 {best.index}</p>}
          {!!iteration.trials.length && <details>
            <summary>查看候選紀錄（{iteration.trials.length}）</summary>
            <div className="markdown-table">
              <table aria-label="內層候選結果">
                <thead><tr>{["外折", "候選", "內層 F1", "樹數上限", "深度", "L2", "陽性權重"].map(name => <th key={name}>{name}</th>)}</tr></thead>
                <tbody>{iteration.trials.map(row => <tr key={`${row.fold}-${row.index}`}>
                  <td>{row.fold}</td><td>{row.index}{row.control && "（基準）"}</td><td>{row.f1.toFixed(5)}</td>
                  <td>{row.iterations}</td><td>{row.depth}</td><td>{row.l2.toFixed(2)}</td><td>{row.weight}</td>
                </tr>)}</tbody>
              </table>
            </div>
          </details>}
        </div>}
        {iteration?.baseline && <div className="training-result">
          <p>基準政策 · 外折 OOF</p>
          <ScoreDetails scores={iteration.baseline} />
        </div>}
        {status.metrics && <div className="training-result">
          <p>{iteration ? "自動搜尋政策 · 外折 OOF" : "交付設定選擇 OOF"}</p>
          {iteration?.baseline?.F1 != null && status.metrics.F1 != null &&
            <p>相對基準 ΔF1 {(status.metrics.F1 - iteration.baseline.F1).toFixed(5)}</p>}
          <ScoreDetails scores={status.metrics} />
          <FoldChart values={status.folds} />
        </div>}
      </section>}
    </>
  );
}
