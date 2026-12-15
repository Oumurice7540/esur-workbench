import { useState } from "react";
import { InferenceDiagram } from "./inference-diagram";
import { FolderKey, RefreshCw, Search, SlidersHorizontal, Trash2, Unplug, X } from "lucide-react";
import type { AppInfo, ModelInfo } from "../shared/api";

function statusTone(model: ModelInfo, isCurrent: boolean): "active" | "ok" | "warn" | "bad" {
  if (isCurrent) return "active";
  if (model.usable !== false && (!model.status || model.status === "ready" || model.status === "not_loaded" || model.status === "unloaded")) {
    return "ok";
  }
  if (model.status === "env_not_ready" || model.status === "loading" || model.status === "predicting") {
    return "warn";
  }
  return "bad";
}

function formatThresholdSummary(model: ModelInfo): string {
  if (model.capabilities?.multipleThresholds) return "多組門檻";
  if (model.threshold === null || model.threshold === undefined) return "無固定門檻";
  return `門檻 ${model.threshold.toFixed(5)}`;
}

function statusDisplay(model: ModelInfo, isCurrent: boolean): string {
  if (isCurrent && model.usable !== false) return "使用中";
  return model.statusLabel ?? (model.usable === false ? "模型驗證失敗" : "可使用");
}

function fieldTypeLabel(type: string): string {
  switch (type) {
    case "numeric": return "數值";
    case "categorical": return "類別";
    case "binary": return "二元 (0/1)";
    case "mixed": return "混合";
    default: return "文字";
  }
}

function capabilityTags(model: ModelInfo): string[] {
  const caps = model.capabilities;
  if (!caps) return [];
  const tags: string[] = [];
  if (caps.singlePrediction) tags.push("單筆預測");
  if (caps.batchPrediction) tags.push("批次預測");
  if (caps.probability) tags.push("機率分數");
  if (caps.explanation) tags.push(caps.explanationKind === "shap" ? "SHAP 解釋" : "決策路徑");
  if (caps.ensemble) tags.push("多模型融合");
  if (caps.routing) tags.push("條件分流");
  if (caps.multipleThresholds) tags.push("多組門檻");
  return tags;
}

function ModelDetailDrawer({
  model, disabled, onCheckEnv, onUnload, onSetContext, onExport,
}: {
  model: ModelInfo;
  onExport(id: string, name: string): void;
  disabled: boolean;
  onCheckEnv?: (id: string) => void;
  onUnload?: (id: string) => void;
  onSetContext?: (id: string, clear?: boolean) => void;
}) {
  const [schemaQuery, setSchemaQuery] = useState("");
  const fields = model.inputSchema?.fields ?? [];
  const needle = schemaQuery.trim().toLowerCase();
  const visibleFields = needle
    ? fields.filter(f => f.name.toLowerCase().includes(needle) || f.displayName.toLowerCase().includes(needle))
    : fields;
  const tags = capabilityTags(model);
  const env = model.environment;
  const thresholdEntries = model.thresholds ? Object.entries(model.thresholds) : [];
  const components = model.components ?? [];

  return (
    <details className="model-details">
      <summary>詳細資訊與輸入欄位（{fields.length} 欄）</summary>
      <div className="model-detail-body">
        <dl className="model-meta-grid">
          <dt>模型識別碼</dt><dd><code>{model.id}</code></dd>
          <dt>版本 / 格式</dt><dd>{model.version ?? "1.0.0"} · {model.bundleFormat ?? "legacy"}（介面 v{model.interfaceVersion ?? "1.0"}）</dd>
          <dt>模型來源</dt><dd>{model.sourceLabel ?? "本機"}</dd>
          {model.calibration && <><dt>門檻調整來源</dt><dd title={model.calibration.parentFingerprint}>
            {model.calibration.parent} · {model.calibration.parentVersion} · {model.calibration.created?.slice(0,10)}
            <br/>開發資料調整，尚未獨立評估</dd></>}
          <dt>模型引擎</dt><dd><code>{model.engine ?? "—"}</code>{model.modelType ? ` · ${model.modelType}` : ""}</dd>
          {components.length > 0 && (
            <>
              <dt>模型組成</dt>
              <dd data-testid="model-components">
                {components.map(c => `${c.name}${c.panel ? `（${c.panel}）` : ""}${c.role ? `：${c.role}` : ""}`).join("；")}
              </dd>
            </>
          )}
          {thresholdEntries.length > 0 && (
            <>
              <dt>多組門檻</dt>
              <dd data-testid="model-thresholds">
                {thresholdEntries.map(([k, v]) => `${k}: ${Number(v).toFixed(6)}`).join(" · ")}
              </dd>
            </>
          )}
          {model.targetName && <><dt>預測目標</dt><dd>{model.targetName}{model.targetDescription ? `（${model.targetDescription}）` : ""}</dd></>}
          <dt>評估來源</dt><dd>{model.protocol || "—"}{model.precision != null || model.recall != null
            ? ` · Precision ${model.precision?.toFixed(4) ?? "—"} · Recall ${model.recall?.toFixed(4) ?? "—"}` : ""}</dd>
          <dt>執行環境</dt>
          <dd>
            {env ? (
              env.ready
                ? `${env.statusLabel || "執行環境就緒"}（${env.runtimeId}${env.pythonVersion ? ` · Python ${env.pythonVersion}` : ""}${env.effectiveDevice ? ` · 裝置 ${env.effectiveDevice.toUpperCase()}` : ""}）`
                : `${env.statusLabel || "環境未就緒"}：${env.issues.join("；")}`
            ) : "預設環境"}
          </dd>
          {env?.gpu?.required && (
            <>
              <dt>GPU 需求</dt>
              <dd>
                {env.gpu.name ? `${env.gpu.name}` : "未偵測到裝置"}
                {env.gpu.totalMemoryGb != null ? ` · 總記憶體 ${env.gpu.totalMemoryGb} GB` : ""}
                {env.gpu.minMemoryGb != null ? `（需求 ≥ ${env.gpu.minMemoryGb} GB）` : ""}
                {` · ${env.gpu.statusLabel}`}
                {env.gpu.cpuFallbackUsed && env.gpu.cpuFallbackReason ? `（${env.gpu.cpuFallbackReason}）` : ""}
              </dd>
            </>
          )}
          {env?.context && env.context.status !== "not_required" && (
            <>
              <dt>推論上下文</dt>
              <dd data-testid="model-context-status">
                {env.context.statusLabel}{env.context.detail ? `：${env.context.detail}` : ""}
                {model.contextPath ? `（已綁定：${model.contextPath}）` : ""}
              </dd>
            </>
          )}
          {tags.length > 0 && <>
            <dt>支援能力</dt>
            <dd className="capability-tags">{tags.map(tag => <span key={tag} className="cap-tag">{tag}</span>)}</dd>
          </>}
        </dl>

        <div className="model-detail-actions">
          <InferenceDiagram key={model.id} model={model} />
          {model.id !== "demo" && model.validation?.valid &&
            <button type="button" disabled={disabled} title="不含推論上下文"
              onClick={() => onExport(model.id, model.name)}>匯出模型 (.esurmodel)</button>}
          {onCheckEnv && (
            <button type="button" disabled={disabled} onClick={() => onCheckEnv(model.id)}>
              <RefreshCw size={14} aria-hidden="true" /> 檢查環境
            </button>
          )}
          {onSetContext && model.runtime?.contextRequired && (
            <>
              <button type="button" disabled={disabled} onClick={() => onSetContext(model.id, false)}>
                <FolderKey size={14} aria-hidden="true" /> {model.contextPath ? "更換上下文資料夾" : "綁定上下文資料夾"}
              </button>
              {model.contextPath && (
                <button type="button" disabled={disabled} onClick={() => onSetContext(model.id, true)}>
                  <X size={14} aria-hidden="true" /> 清除上下文綁定
                </button>
              )}
            </>
          )}
          {onUnload && model.loaded && (
            <button type="button" disabled={disabled} onClick={() => onUnload(model.id)}>
              <Unplug size={14} aria-hidden="true" /> 卸載釋放資源
            </button>
          )}
        </div>

        {fields.length > 0 && (
          <div className="schema-section">
            <div className="schema-toolbar">
              <strong>輸入欄位規格（{fields.length} 欄）</strong>
              {fields.length > 8 && (
                <input
                  type="search"
                  value={schemaQuery}
                  placeholder="搜尋欄位名稱"
                  aria-label={`搜尋 ${model.name} 的輸入欄位`}
                  onChange={event => setSchemaQuery(event.target.value)}
                />
              )}
            </div>
            <div className="records-scroll schema-scroll">
              <table className="records-table schema-table">
                <thead>
                  <tr>
                    <th>欄位名稱</th>
                    <th>顯示名稱</th>
                    <th>型態</th>
                    <th>單位</th>
                    <th>缺值規則</th>
                    <th>選項／範圍</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleFields.slice(0, 150).map(field => {
                    const rangeParts: string[] = [];
                    if (field.options?.length) rangeParts.push(field.options.join(" / "));
                    if (field.minValue != null || field.maxValue != null) {
                      rangeParts.push(`${field.minValue ?? "−∞"} ~ ${field.maxValue ?? "+∞"}`);
                    }
                    return (
                      <tr key={field.name}>
                        <td><code>{field.name}</code></td>
                        <td>{field.displayName}</td>
                        <td>{fieldTypeLabel(field.type)}</td>
                        <td>{field.unit || "—"}</td>
                        <td>{field.required ? (field.allowMissing ? "必填欄（可空值）" : "必填且不可空") : "選填"}</td>
                        <td>{rangeParts.join(" · ") || "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              {visibleFields.length === 0 && <p className="muted">找不到符合的欄位。</p>}
            </div>
          </div>
        )}
      </div>
    </details>
  );
}

export function Models({
  models, current, choose, remove, onPredict, onCheckEnv, onUnload, onSetContext, disabled, onExport,
}: {
  models: ModelInfo[];
  onExport(id: string, name: string): void;
  current: string;
  choose(id: string): void;
  remove(id: string): void;
  onPredict(): void;
  onCheckEnv?(id: string): void;
  onUnload?(id: string): void;
  onSetContext?(id: string, clear?: boolean): void;
  disabled: boolean;
}) {
  return (
    <section className="panel model-list" aria-label="本機模型">
      <div className="section-head"><h2>本機模型</h2><span className="muted">{models.length} 個模型</span></div>
      {models.length === 0 && <p className="muted">尚無本機模型。</p>}
      {models.map(model => {
        const isCurrent = model.id === current;
        const tone = statusTone(model, isCurrent);
        const usable = model.usable !== false;
        return (
          <article key={model.id} className="model-card">
            <div className="model-row">
              <div className="min-width">
                <div className="model-title-row">
                  <h3>{model.name}</h3>
                  <span className={`status-badge tone-${tone}`}>{statusDisplay(model, isCurrent)}</span>
                  {model.sourceLabel && <span className="source-badge">{model.sourceLabel}</span>}
                  {model.version && model.version !== model.name && <span className="version-badge">v{model.version}</span>}
                </div>
                <p>
                  {model.features} 欄 · {formatThresholdSummary(model)}
                  {model.isDefault ? " · 本機預設" : ""}
                </p>
                <small>{model.protocol}</small>
                {!usable && model.statusDetail && (
                  <p className="field-error" role="status">{model.statusDetail}</p>
                )}
              </div>
              <div className="model-scores">
                <span>F1 <b>{model.f1?.toFixed(5) ?? "—"}</b></span>
                <span>AP <b>{model.ap?.toFixed(5) ?? "—"}</b></span>
              </div>
              <div className="model-actions">
                {isCurrent
                  ? <button type="button" disabled={disabled || !usable} onClick={onPredict}>前往預測</button>
                  : <button type="button" disabled={disabled || !usable} onClick={() => choose(model.id)}>選用</button>}
                {model.deletable !== false && model.id !== "demo" && (
                  <button
                    type="button"
                    className="danger-button"
                    disabled={disabled}
                    aria-label={`刪除 ${model.name}`}
                    title={`刪除 ${model.name}`}
                    onClick={() => remove(model.id)}
                  >
                    <Trash2 size={15} aria-hidden="true" /> 刪除
                  </button>
                )}
              </div>
            </div>
            <ModelDetailDrawer model={model} disabled={disabled} onExport={onExport} onCheckEnv={onCheckEnv} onUnload={onUnload} onSetContext={onSetContext} />
          </article>
        );
      })}
    </section>
  );
}

export function FeatureCatalog({ info, selection, select, disabled }: {
  info: AppInfo; selection: string[]; select(fields: string[]): void; disabled: boolean;
}) {
  const [query, setQuery] = useState("");
  const [onlySelected, setOnlySelected] = useState(false);
  const selected = new Set(selection);
  const current = Object.entries(info.presets).find(([, names]) =>
    names.length === selected.size && names.every(name => selected.has(name)))?.[0] ?? "自訂";
  const needle = query.trim().toLocaleLowerCase();
  const fields = info.features.filter(feature =>
    (!onlySelected || selected.has(feature.name)) &&
    [feature.name, feature.label, feature.group, ...feature.sources].some(label => label.toLocaleLowerCase().includes(needle)));
  return (
    <section className="panel catalog" id="feature-catalog">
      <div className="section-head">
        <div><h2><SlidersHorizontal size={18} /> 特徵清單</h2><p>已選 {selection.length}／{info.features.length} 欄</p></div>
        <div className="preset-buttons" aria-label="特徵預設">
          {Object.entries(info.presets).map(([name, names]) =>
            <button key={name} id={`preset-${name}`} disabled={disabled} aria-pressed={current === name} onClick={() => select(names)}>{name} <span>{names.length}</span></button>)}
        </div>
      </div>
      <div className="catalog-tools">
        <label className="search"><Search size={17} /><input value={query}
          placeholder="搜尋特徵、群組、原始來源" onChange={event => setQuery(event.target.value)} /></label>
        <label className="checkbox"><input type="checkbox" checked={onlySelected}
          onChange={event => setOnlySelected(event.target.checked)} />只看已選</label>
      </div>
      <div className="catalog-list">
        {fields.map(feature => (
          <label className="feature-row" key={feature.name}>
            <input type="checkbox" disabled={disabled} checked={selected.has(feature.name)} onChange={event => {
              if (event.target.checked) selected.add(feature.name);
              else selected.delete(feature.name);
              select(info.features.map(item => item.name).filter(name => selected.has(name)));
            }} />
            <span><b>{feature.label}</b><code>{feature.name === feature.label ? "" : feature.name}</code></span>
            <span className="feature-group">{feature.group}</span>
            <small title={feature.sources.join("、")}>{feature.sources.join("、")}</small>
          </label>
        ))}
        {fields.length === 0 && <p className="catalog-empty">找不到符合的特徵。</p>}
      </div>
    </section>
  );
}
