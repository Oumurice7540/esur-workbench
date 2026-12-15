import { useState, type DragEvent } from "react";
import {
  AlertTriangle, ArrowUpRight, CheckCircle2, ChevronLeft, ChevronRight, CircleAlert,
  Download, Eraser, FileSpreadsheet, FlaskConical, FolderOpen, PanelRightOpen,
  PencilLine, Play, Square,
} from "lucide-react";
import type {
  AppInfo, BatchPredictionResult, BatchPredictionRow, BatchProgressEvent,
  DataView, FieldSchema, InputCompatibilityReport, ModelInfo, PreviewInfo, Result,
} from "../shared/api";
import { buildManualRow, RecordFields } from "./record-fields";
import { InferenceDiagram } from "./inference-diagram";

export type PredictMode = "manual" | "batch";

function signed(value: number) {
  return `${value > 0 ? "+" : ""}${value.toFixed(4)}`;
}

function validateSchemaField(field: FieldSchema, raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) {
    return field.allowMissing ? "" : "此欄位不可為空值";
  }
  if (trimmed.startsWith("=")) return "不可包含試算表公式";
  if (field.type === "numeric") {
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return "請輸入有效數值";
    if (field.minValue !== undefined && parsed < field.minValue) return `不可小於 ${field.minValue}`;
    if (field.maxValue !== undefined && parsed > field.maxValue) return `不可大於 ${field.maxValue}`;
  } else if (field.type === "binary") {
    if (trimmed !== "0" && trimmed !== "1") return "請選擇 0 或 1";
  }
  return "";
}

export function ResultPanel({ result, model, sourceLabel, disabled, predict, allowPredict = true }: {
  result: Result | null; model: ModelInfo | undefined; sourceLabel: string; disabled: boolean; predict(): void; allowPredict?: boolean;
}) {
  const shap = result && "groups" in result ? result : null;
  const stages = result?.stages ?? [];
  const max = shap && Math.max(...shap.groups.map(group => Math.abs(group.value)), 0.00001);
  const headingSource = result?.sourceLabel ?? sourceLabel;
  const hasScore = result?.score !== null && result?.score !== undefined && result?.scoreType !== "none";
  const scoreLabel = result?.scoreTypeLabel || (
    result?.scoreType === "probability" ? "機率分數"
      : result?.scoreType === "rescue_score" ? "救援分數"
      : result?.scoreType === "raw_score" ? "原始分數"
      : result?.scoreType === "logit" ? "Logit 分數"
      : result?.scoreType === "risk_score" ? "風險分數"
      : result?.scoreType === "custom_score" ? "自訂分數"
      : "模型分數"
  );
  const thresholdLabel = model?.capabilities?.multipleThresholds ? "實際採用門檻" : "分類門檻";
  const decisionReason = result?.decisionReason || result?.explanation?.summary || "";
  const routeDisplay = result?.routeLabel && result?.route && result.routeLabel !== result.route
    ? `${result.routeLabel} (${result.route})`
    : (result?.routeLabel || result?.route || "");

  return (
    <section className="panel result-panel" id="result" aria-label="預測結果">
      <div className="section-head">
        <div>
          <h2>預測結果</h2>
          <p>
            {headingSource}
            {result ? ` · ${shap?.featureOrder.length ?? model?.features ?? 0} 個模型特徵` : " · 等待執行"}
            {result?.modelVersion ? ` · v${result.modelVersion}` : ""}
            {result?.elapsedMs != null ? ` · ${result.elapsedMs.toFixed(1)} ms` : ""}
          </p>
        </div>
        {allowPredict && <button id="predict-button" className="primary" onClick={predict} disabled={disabled}>
          <Play size={15} /> {result ? "重新預測" : "執行預測"}
        </button>}
      </div>
      {!result && <div className="pending-result"><CircleAlert size={18} /> {model?.name ?? "請選擇模型"}</div>}
      {result && <>
        <div className="metric-grid">
          <div className="metric emph">
            <span>{scoreLabel}</span>
            <strong data-testid="score">{hasScore ? result.score!.toFixed(6) : "—"}</strong>
          </div>
          <div className="metric">
            <span>{thresholdLabel}</span>
            <strong data-testid="threshold">{result.threshold !== null ? result.threshold.toFixed(6) : "無固定門檻"}</strong>
          </div>
          <div className="metric">
            <span>最終判定</span>
            <strong className={result.positive ? "text-warm" : "text-teal"} data-testid="prediction-label">
              {result.label || (result.positive ? "陽性" : "陰性")}
            </strong>
          </div>
        </div>

        {model && result.modelId === model.id && stages.length > 0 &&
          <InferenceDiagram key={model.id} model={model} result={result} />}
        {(routeDisplay || result.finalStage || !!result.selectedEngines?.length) && (
          <dl className="result-meta-strip">
            {routeDisplay && <><dt>實際分流</dt><dd data-testid="result-route">{routeDisplay}</dd></>}
            {result.finalStage && <><dt>最終判定階段</dt><dd data-testid="result-final-stage">{result.finalStage}</dd></>}
            {!!result.selectedEngines?.length && (
              <><dt>採用引擎</dt><dd data-testid="result-engines"><code>{result.selectedEngines.join(" + ")}</code></dd></>
            )}
          </dl>
        )}

        {!!result.warnings?.length && (
          <div className="compat-banner warn">
            <AlertTriangle size={15} />
            <span>{result.warnings.join("；")}</span>
          </div>
        )}

        {stages.length > 0 && (
          <div className="shap" id="stages">
            <h3>判定流程</h3>
            <div className="records-scroll">
              <table className="records-table stage-table">
                <thead>
                  <tr>
                    <th>階段</th>
                    <th>狀態</th>
                    <th>分數</th>
                    <th>門檻</th>
                    <th>結果</th>
                    <th>說明</th>
                  </tr>
                </thead>
                <tbody>
                  {stages.map((stage, idx) => {
                    const detailParts: string[] = [];
                    if (stage.selectedEngine) detailParts.push(stage.selectedEngine);
                    if (stage.weight != null) detailParts.push(`權重 ${(stage.weight * 100).toFixed(1)}%`);
                    if (stage.reason) detailParts.push(stage.reason);
                    else if (stage.note) detailParts.push(stage.note);
                    return (
                      <tr key={`${stage.stageId ?? stage.name}-${idx}`}>
                        <td>{stage.stageName || stage.name}{stage.route ? ` (${stage.route})` : ""}</td>
                        <td>{stage.statusLabel || "已執行"}</td>
                        <td>{stage.score != null ? stage.score.toFixed(6) : "—"}</td>
                        <td>{stage.threshold != null ? stage.threshold.toFixed(6) : "—"}</td>
                        <td>
                          {stage.prediction != null ? (
                            <strong className={stage.prediction === 1 ? "text-warm" : "text-teal"}>
                              {stage.prediction === 1 ? "陽性" : "陰性"}
                            </strong>
                          ) : "—"}
                        </td>
                        <td>{detailParts.join(" · ") || "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {decisionReason && <div className="shap" id="decision-reason">
          <h3>判定依據</h3>
          <p data-testid="decision-reason">{decisionReason}</p>
        </div>}

        {result.explanationToken && <p role="status">正在計算 SHAP 解釋…</p>}
        {shap && <div className="shap" id="shap">
          <div className="shap-heading">
            <h3>SHAP 特徵貢獻</h3><span className="muted">log-odds</span>
          </div>
          <div className="legend"><span><i className="down" /> 拉低</span><span><i className="up" /> 推高</span></div>
          <div className="shap-rows">{shap.groups.map(group => (
            <details className="shap-row" key={group.name}>
              <summary>
                <span><ArrowUpRight size={13} />{group.name}</span>
                <div className="paired-bars" aria-hidden="true">
                  <progress className="negative-bar" max={max ?? 1} value={Math.max(0, -group.value)} />
                  <progress className="positive-bar" max={max ?? 1} value={Math.max(0, group.value)} />
                </div>
                <b className={group.value > 0 ? "text-warm" : group.value < 0 ? "text-teal" : ""}>{signed(group.value)}</b>
              </summary>
              <div className="terms">{group.terms.map(term => (
                <div key={term.feature}><code>{term.feature}</code><span>{signed(term.value)}</span></div>
              ))}</div>
            </details>
          ))}</div>
          <p className="shap-note">起點 {signed(shap.reference)}　·　加總後 {signed(shap.reconstructed)}</p>
          <p className="shap-note">{shap.narrative}</p>
        </div>}
      </>}
    </section>
  );
}

function SchemaManualForm({
  model, disabled, onPredict,
}: {
  model: ModelInfo;
  disabled: boolean;
  onPredict(fields: Record<string, string>): void;
}) {
  const schemaFields: FieldSchema[] = model.inputSchema?.fields
    ?? (model.inputContract?.fields ?? []).map(f => ({
      name: f.name,
      displayName: f.name,
      type: f.type,
      unit: "",
      required: true,
      allowMissing: true,
      role: "feature",
    }));

  const [fields, setFields] = useState<Record<string, string>>({});
  const [query, setQuery] = useState("");
  const needle = query.trim().toLowerCase();
  const visible = needle
    ? schemaFields.filter(field =>
      field.name.toLowerCase().includes(needle) || field.displayName.toLowerCase().includes(needle))
    : schemaFields;

  const fieldErrors: Record<string, string> = {};
  for (const field of schemaFields) {
    const val = Object.hasOwn(fields, field.name) ? fields[field.name] : "";
    const msg = validateSchemaField(field, val);
    if (msg) fieldErrors[field.name] = msg;
  }
  const hasErrors = Object.keys(fieldErrors).length > 0;

  return (
    <section className="panel" aria-label="手動輸入模型特徵">
      <div className="section-head">
        <div>
          <h2>手動輸入</h2>
          <p>{model.name} · {schemaFields.length} 個特徵</p>
        </div>
      </div>
      <form onSubmit={event => {
        event.preventDefault();
        if (!hasErrors) onPredict(fields);
      }}>
        {schemaFields.length > 12 && (
          <label className="control predict-search">搜尋欄位
            <input value={query} placeholder="輸入特徵名稱篩選" onChange={event => setQuery(event.target.value)} />
          </label>
        )}
        <div className="tabular-input-grid">
          {visible.map(field => {
            const val = Object.hasOwn(fields, field.name) ? fields[field.name] : "";
            const err = fieldErrors[field.name];
            const showCode = field.displayName !== field.name;
            const hasOptions = (field.type === "binary" || field.type === "categorical") && !!field.options?.length;
            const hintParts: string[] = [];
            hintParts.push(
              field.type === "numeric" ? "數值"
                : field.type === "categorical" ? "類別"
                : field.type === "binary" ? "0 / 1"
                : field.type === "mixed" ? "依成員模型解析"
                : "文字",
            );
            if (field.unit) hintParts.push(field.unit);
            if (!field.allowMissing) hintParts.push("必填");
            if (field.description) hintParts.push(field.description);

            return (
              <label key={field.name} className={`control${err ? " has-error" : ""}`}>
                <span>
                  {field.displayName}
                  {showCode && <code className="field-code"> {field.name}</code>}
                </span>
                {hasOptions ? (
                  <select
                    value={val}
                    disabled={disabled}
                    aria-invalid={!!err}
                    onChange={event => setFields(previous => ({ ...previous, [field.name]: event.target.value }))}
                  >
                    <option value="">{field.allowMissing ? "（未填）" : "請選擇"}</option>
                    {field.options!.map(opt => <option key={opt} value={opt}>{opt}</option>)}
                  </select>
                ) : (
                  <input
                    value={val}
                    maxLength={32767}
                    inputMode={field.type === "numeric" ? "decimal" : "text"}
                    aria-invalid={!!err}
                    disabled={disabled}
                    onChange={event => setFields(previous => ({ ...previous, [field.name]: event.target.value }))}
                  />
                )}
                <small className={err ? "field-error" : undefined}>{err || hintParts.join(" · ")}</small>
              </label>
            );
          })}
        </div>
        {visible.length === 0 && <p className="muted">找不到符合「{query}」的特徵欄位。</p>}
        <div className="training-actions">
          <button type="submit" id="predict-button" className="primary" disabled={disabled || hasErrors}>
            <Play size={15} /> 執行預測
          </button>
          <button type="button" disabled={disabled || !Object.keys(fields).length} onClick={() => setFields({})}>
            <Eraser size={14} /> 清空欄位
          </button>
        </div>
      </form>
    </section>
  );
}

function LegacyManualForm({
  info, model, disabled, onPredict,
}: {
  info: AppInfo;
  model: ModelInfo;
  disabled: boolean;
  onPredict(fields: Record<string, string>): void;
}) {
  const emptyFields = () => Object.fromEntries(info.rawFields.map(field => [field.name, ""]));
  const [fields, setFields] = useState<Record<string, string>>(emptyFields);
  const evaluated = buildManualRow(info.rawFields, fields, null);
  const hasInvalid = evaluated.coverage.invalid > 0;

  return (
    <section className="panel" aria-label="手動輸入模型特徵">
      <div className="section-head">
        <div>
          <h2>手動輸入</h2>
          <p>{model.name} · {info.rawFields.length} 個特徵</p>
        </div>
        <div className="training-actions">
          <button type="button" disabled={disabled} onClick={() => setFields({ ...emptyFields(), ...info.manualSample })}>
            <FlaskConical size={14} /> 帶入人工範例欄位
          </button>
          <button type="button" disabled={disabled} onClick={() => setFields(emptyFields())}>
            <Eraser size={14} /> 清空欄位
          </button>
          <button
            type="button"
            id="predict-button"
            className="primary"
            disabled={disabled || hasInvalid}
            onClick={() => onPredict(fields)}
          >
            <Play size={15} /> 執行預測
          </button>
        </div>
      </div>
      <RecordFields
        editable
        disabled={disabled}
        manualFields={evaluated.fields}
        manualCoverage={evaluated.coverage}
        onChange={(name, value) => setFields(previous => ({ ...previous, [name]: value }))}
      />
    </section>
  );
}

const PAGE_SIZE = 50;

function BatchResultsPanel({
  batch, exportNotice, disabled, onExport, onInspectRow, selectedPosition,
}: {
  batch: BatchPredictionResult;
  exportNotice: string;
  disabled: boolean;
  onExport(): void;
  onInspectRow(row: BatchPredictionRow): void;
  selectedPosition: number | null;
}) {
  const [filter, setFilter] = useState<"all" | "positive" | "negative">("all");
  const [pageIndex, setPageIndex] = useState(0);

  const filtered = batch.rows.filter(row =>
    filter === "all" ? true : filter === "positive" ? row.positive : !row.positive,
  );
  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(pageIndex, totalPages - 1);
  const slice = filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);
  const positivePct = batch.total ? ((batch.positives / batch.total) * 100).toFixed(1) : "0.0";
  const negativePct = batch.total ? ((batch.negatives / batch.total) * 100).toFixed(1) : "0.0";
  const hasRoutes = batch.rows.some(row => !!row.route && row.route !== "single" && row.route !== "k4_catboost");

  return (
    <section className="panel batch-results" aria-label="多筆預測結果">
      <div className="section-head">
        <div>
          <h2>多筆預測結果</h2>
          <p>
            {batch.filename} · {batch.model}
            {batch.elapsedMs != null ? ` · ${(batch.elapsedMs / 1000).toFixed(2)} 秒` : ""}
          </p>
        </div>
        <button type="button" disabled={disabled} onClick={onExport}>
          <Download size={15} /> 匯出結果 CSV
        </button>
      </div>

      <div className="metric-grid four-col">
        <div className="metric">
          <span>預測總筆數</span>
          <strong data-testid="batch-total">{batch.total.toLocaleString()}</strong>
        </div>
        <div className="metric">
          <span>預測陽性</span>
          <strong className="text-warm" data-testid="batch-positives">
            {batch.positives.toLocaleString()} <small>({positivePct}%)</small>
          </strong>
        </div>
        <div className="metric">
          <span>預測陰性</span>
          <strong className="text-teal" data-testid="batch-negatives">
            {batch.negatives.toLocaleString()} <small>({negativePct}%)</small>
          </strong>
        </div>
        <div className="metric">
          <span>分類門檻</span>
          <strong data-testid="batch-threshold">
            {batch.multipleThresholds ? "多組門檻" : batch.threshold !== null ? batch.threshold.toFixed(6) : "無固定門檻"}
          </strong>
        </div>
      </div>

      {!!batch.warnings?.length && (
        <div className="compat-banner warn">
          <AlertTriangle size={15} />
          <span>{batch.warnings.join("；")}</span>
        </div>
      )}

      {batch.metadata && (batch.metadata.routeCounts || batch.metadata.rescueTriggeredCount !== undefined) && (
        <dl className="result-meta-strip" data-testid="batch-route-summary">
          {batch.metadata.routeCounts && (
            <>
              <dt>分支統計（分母：{batch.total.toLocaleString()} 筆）</dt>
              <dd>
                {Object.entries(batch.metadata.routeCounts)
                  .map(([route, count]) => `${route}: ${count.toLocaleString()} 筆`)
                  .join(" · ")}
              </dd>
            </>
          )}
          {batch.metadata.rescueTriggeredCount !== undefined && (
            <>
              <dt>Stage-2 救援觸發</dt>
              <dd>
                {batch.metadata.rescueTriggeredCount.toLocaleString()} 筆
                {batch.metadata.rescueEligibleCount !== undefined
                  ? `（合資格 ${batch.metadata.rescueEligibleCount.toLocaleString()} 筆）`
                  : ""}
              </dd>
            </>
          )}
        </dl>
      )}

      {exportNotice && <p className="batch-notice" role="status">{exportNotice}</p>}
      {batch.truncated && (
        <p className="muted">
          表格預覽前 {batch.shown.toLocaleString()} 筆（共 {batch.total.toLocaleString()} 筆），按「匯出結果 CSV」可儲存完整結果。
        </p>
      )}

      <div className="batch-toolbar">
        <div className="batch-filters" role="group" aria-label="篩選預測結果">
          <button type="button" aria-pressed={filter === "all"} onClick={() => { setFilter("all"); setPageIndex(0); }}>
            全部（{batch.rows.length.toLocaleString()}）
          </button>
          <button type="button" aria-pressed={filter === "positive"} onClick={() => { setFilter("positive"); setPageIndex(0); }}>
            僅陽性（{batch.rows.filter(r => r.positive).length.toLocaleString()}）
          </button>
          <button type="button" aria-pressed={filter === "negative"} onClick={() => { setFilter("negative"); setPageIndex(0); }}>
            僅陰性（{batch.rows.filter(r => !r.positive).length.toLocaleString()}）
          </button>
        </div>
        {totalPages > 1 && (
          <div className="batch-pager">
            <button type="button" className="icon-button" aria-label="上一頁" disabled={safePage <= 0}
              onClick={() => setPageIndex(safePage - 1)}><ChevronLeft size={16} /></button>
            <span className="muted">第 {safePage + 1}／{totalPages} 頁</span>
            <button type="button" className="icon-button" aria-label="下一頁" disabled={safePage >= totalPages - 1}
              onClick={() => setPageIndex(safePage + 1)}><ChevronRight size={16} /></button>
          </div>
        )}
      </div>

      <div className="records-scroll research-table">
        <table className="records-table">
          <thead>
            <tr>
              <th>列號</th>
              <th>模型分數</th>
              {batch.multipleThresholds && <th>採用門檻</th>}
              <th>判定</th>
              {hasRoutes && <th>分流</th>}
              {batch.previewColumns.map(col => <th key={col}>{col}</th>)}
              <th>詳情</th>
            </tr>
          </thead>
          <tbody>
            {slice.map(row => (
              <tr key={row.position} className={selectedPosition === row.position ? "selected" : ""}>
                <td>{row.position}</td>
                <td>{row.score !== null ? row.score.toFixed(6) : "—"}</td>
                {batch.multipleThresholds && <td>{row.threshold != null ? row.threshold.toFixed(6) : "—"}</td>}
                <td>
                  <span className={row.positive ? "text-warm" : "text-teal"}>
                    <strong>{row.label || (row.positive ? "陽性" : "陰性")}</strong>
                  </span>
                </td>
                {hasRoutes && <td><code>{row.routeLabel || row.route || "—"}</code></td>}
                {batch.previewColumns.map(col => (
                  <td key={col}>{row.values[col] || "—"}</td>
                ))}
                <td>
                  <button
                    type="button"
                    className="row-link"
                    disabled={disabled}
                    onClick={() => onInspectRow(row)}
                  >
                    檢視
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {slice.length === 0 && <p className="catalog-empty muted">此篩選條件下沒有符合的資料列。</p>}
      </div>
    </section>
  );
}

export function PredictionWorkspace({
  info, model, mode, onModeChange, preview, data, hasTable, disabled,
  compatibility, batchRunning, batchProgress,
  result, batchResult, batchExportNotice,
  onOpenFile, onDropFile, onOpenPreview,
  onPredictManual, onPredictBatch, onCancelBatch, onExportBatch, onInspectBatchRow,
}: {
  info: AppInfo;
  model: ModelInfo | undefined;
  mode: PredictMode;
  onModeChange(mode: PredictMode): void;
  preview: PreviewInfo | null;
  data: DataView | null;
  hasTable: boolean;
  disabled: boolean;
  compatibility: InputCompatibilityReport | null;
  batchRunning: boolean;
  batchProgress: BatchProgressEvent | null;
  result: Result | null;
  batchResult: BatchPredictionResult | null;
  batchExportNotice: string;
  onOpenFile(): void;
  onDropFile(file: File): void;
  onOpenPreview(): void;
  onPredictManual(fields: Record<string, string>): void;
  onPredictBatch(): void;
  onCancelBatch(): void;
  onExportBatch(): void;
  onInspectBatchRow(row: BatchPredictionRow): void;
}) {
  const [dragging, setDragging] = useState(false);

  function handleDrop(event: DragEvent) {
    event.preventDefault();
    event.stopPropagation();
    setDragging(false);
    if (!disabled && event.dataTransfer.files.length === 1) onDropFile(event.dataTransfer.files[0]);
  }

  const modelUsable = !!model && model.usable !== false;
  const usesLegacyK4Form = model?.inputSchema ? model.inputSchema.usesLegacyK4Form : !model?.inputContract;
  const supportsSingle = model?.capabilities?.singlePrediction !== false;
  const supportsBatch = model?.capabilities?.batchPrediction !== false;
  const compatBlocked = !!compatibility && compatibility.hasFile && !compatibility.compatible;

  return (
    <>
      {model && !modelUsable && (
        <div className="compat-banner bad" role="alert">
          <AlertTriangle size={16} />
          <span>目前模型無法執行預測（{model.statusLabel}）：{model.statusDetail || "請檢查模型環境或套件檔案。"}</span>
        </div>
      )}

      <div className="predict-mode-tabs" role="tablist" aria-label="預測方式">
        <button
          type="button"
          role="tab"
          id="predict-tab-manual"
          aria-selected={mode === "manual"}
          disabled={!supportsSingle}
          onClick={() => onModeChange("manual")}
        >
          <PencilLine size={15} aria-hidden="true" /> 手動輸入
        </button>
        <button
          type="button"
          role="tab"
          id="predict-tab-batch"
          aria-selected={mode === "batch"}
          disabled={!supportsBatch}
          onClick={() => onModeChange("batch")}
        >
          <FileSpreadsheet size={15} aria-hidden="true" /> CSV／Excel 匯入多筆
        </button>
      </div>

      {mode === "manual" && (
        <>
          {!model ? (
            <section className="panel" aria-label="手動輸入模型特徵">
              <p className="muted">請先選擇預測模型。</p>
            </section>
          ) : !supportsSingle ? (
            <section className="panel" aria-label="手動輸入模型特徵">
              <p className="muted">此模型不支援單筆手動預測。</p>
            </section>
          ) : usesLegacyK4Form ? (
            <LegacyManualForm
              key={model.id}
              info={info}
              model={model}
              disabled={disabled || !modelUsable}
              onPredict={onPredictManual}
            />
          ) : (
            <SchemaManualForm
              key={model.id}
              model={model}
              disabled={disabled || !modelUsable}
              onPredict={onPredictManual}
            />
          )}
          {model && result?.manual && (
            <ResultPanel
              result={result}
              model={model}
              sourceLabel="手動輸入"
              disabled={disabled}
              predict={() => undefined}
              allowPredict={false}
            />
          )}
        </>
      )}

      {mode === "batch" && (
        <>
          <section
            id="import"
            aria-label="CSV／Excel 匯入多筆"
            className={`panel batch-import ${dragging ? "dragging" : ""}`}
            onDragOver={event => {
              if (!event.dataTransfer.types.includes("Files")) return;
              event.preventDefault();
              event.dataTransfer.dropEffect = disabled ? "none" : "copy";
              if (!disabled) setDragging(true);
            }}
            onDragLeave={event => {
              if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
            }}
            onDrop={handleDrop}
          >
            <div className="section-head">
              <h2>CSV／Excel 匯入多筆</h2>
            </div>
            <div className="training-actions">
              <button
                type="button"
                id="import-file-button"
                className={hasTable ? undefined : "primary"}
                disabled={disabled || batchRunning}
                onClick={onOpenFile}
              >
                <FolderOpen size={16} /> {hasTable ? "更換 CSV／Excel" : "選擇 CSV／Excel 檔案"}
              </button>
              {batchRunning ? (
                <button type="button" className="danger-button" onClick={onCancelBatch}>
                  <Square size={14} /> 取消預測
                </button>
              ) : (
                <button
                  type="button"
                  id="batch-predict-button"
                  className="primary"
                  disabled={disabled || !modelUsable || !supportsBatch || !hasTable || compatBlocked}
                  onClick={onPredictBatch}
                >
                  <Play size={15} /> 執行多筆預測
                </button>
              )}
              {preview && (
                <button type="button" disabled={disabled} onClick={onOpenPreview}>
                  <PanelRightOpen size={15} /> 開啟右側預覽
                </button>
              )}
            </div>

            {batchRunning && batchProgress && (
              <div className="batch-progress-bar" role="status">
                <progress max={Math.max(1, batchProgress.total)} value={batchProgress.completed} />
                <span>
                  預測中：{batchProgress.completed.toLocaleString()}／{batchProgress.total.toLocaleString()} 筆
                </span>
              </div>
            )}

            {hasTable && preview ? (
              <p className="batch-file-meta">
                已載入：<strong>{preview.name}</strong>
                {data
                  ? ` · ${data.dataset.loading ? `已載入 ${data.dataset.count.toLocaleString()} 筆（載入中…）` : `共 ${data.dataset.count.toLocaleString()} 筆`}`
                  : preview.loadedRows
                    ? ` · 已載入 ${preview.loadedRows.toLocaleString()} 筆`
                    : ""}
              </p>
            ) : (
              <p className="muted batch-file-meta">尚未選擇檔案</p>
            )}

            {compatibility && compatibility.hasFile && model && compatibility.modelId === model.id && (
              <div className={`compat-banner ${compatibility.compatible ? "ok" : "bad"}`} role="status">
                {compatibility.compatible ? <CheckCircle2 size={15} /> : <AlertTriangle size={15} />}
                <div>
                  {compatibility.compatible ? (
                    <span>
                      欄位相容（已對應 {Object.keys(compatibility.mappedColumns).length} 欄 · 共 {compatibility.totalRows.toLocaleString()} 筆）
                      {compatibility.missingValueCells > 0
                        ? `，含 ${compatibility.missingValueCells.toLocaleString()} 格空值（模型允許缺值）`
                        : ""}
                    </span>
                  ) : (
                    <>
                      {compatibility.missingColumns.length > 0 && (
                        <div>
                          <strong>檔案缺少必要欄位（{compatibility.missingColumns.length} 欄）：</strong>
                          {compatibility.missingColumns.slice(0, 12).join("、")}
                          {compatibility.missingColumns.length > 12 ? "…" : ""}
                        </div>
                      )}
                      {compatibility.errors.filter(e => e.code !== "missing_column").slice(0, 3).map((issue, idx) => (
                        <div key={idx}>{issue.row ? `第 ${issue.row} 列：` : ""}{issue.message}</div>
                      ))}
                    </>
                  )}
                </div>
              </div>
            )}
          </section>

          {batchResult && (
            <BatchResultsPanel
              key={`${batchResult.modelId}-${batchResult.filename}-${batchResult.total}`}
              batch={batchResult}
              exportNotice={batchExportNotice}
              disabled={disabled}
              onExport={onExportBatch}
              onInspectRow={onInspectBatchRow}
              selectedPosition={result && !result.manual ? result.position : null}
            />
          )}

          {model && result && !result.manual && (
            <ResultPanel
              result={result}
              model={model}
              sourceLabel={`第 ${result.position} 筆`}
              disabled={disabled}
              predict={() => undefined}
              allowPredict={false}
            />
          )}
        </>
      )}
    </>
  );
}
