import { useMemo, useState } from "react";
import {
  AlertTriangle, ArrowLeft, ArrowRight, CheckCircle2, ClipboardCheck,
  FolderOpen, Play, Save, Search, SlidersHorizontal,
} from "lucide-react";
import type {
  AppInfo,
  CleaningEncoding,
  CleaningHeaderRecord,
  CleaningReport,
  ManualCleanResult,
  ManualHyperparams,
  ManualSaveResult,
  ManualSourceInfo,
  ManualSplitSummary,
  ManualTrainSummary,
  PreparedFeatureType,
  PreparedMapping,
  PreviewInfo,
} from "../shared/api";
import { PreparedQualityReport } from "./prepared-quality";

const STEPS = [
  { id: 1, key: "import", label: "匯入訓練資料" },
  { id: 2, key: "clean", label: "資料清洗" },
  { id: 3, key: "preprocess", label: "資料前處理" },
  { id: 4, key: "split", label: "資料拆分" },
  { id: 5, key: "features", label: "特徵選取" },
  { id: 6, key: "train", label: "訓練模型" },
] as const;

type StepNumber = (typeof STEPS)[number]["id"];

const emptyMapping: PreparedMapping = {
  label: "", group: "", encounter: "", positive: null, negative: null,
};

function formatError(error: unknown) {
  if (!(error instanceof Error)) return "操作失敗，請再試一次。";
  return error.message.replace(/^Error invoking remote method '[^']+':\s*(?:Error:\s*)?/, "");
}

export interface ManualTrainingPanelProps {
  disabled: boolean;
  onPreviewOpened(preview: PreviewInfo): void;
  onModelSaved(info: AppInfo, modelId: string, goToPredict: boolean): void;
}

export function ManualTrainingPanel({ disabled, onPreviewOpened, onModelSaved }: ManualTrainingPanelProps) {
  const [step, setStep] = useState<StepNumber>(1);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  // Step 1: Import & Role mapping
  const [source, setSource] = useState<ManualSourceInfo | null>(null);
  const [encoding, setEncoding] = useState<CleaningEncoding>("utf-8-sig");
  const [headerRow, setHeaderRow] = useState<CleaningHeaderRecord>(1);
  const [mapping, setMapping] = useState<PreparedMapping>(emptyMapping);

  // Step 2: Cleaning
  const [cleanMode, setCleanMode] = useState<"emergency" | "prepared">("prepared");
  const [cleanPreview, setCleanPreview] = useState<CleaningReport | null>(null);
  const [cleanDestination, setCleanDestination] = useState<string>("");
  const [cleanResult, setCleanResult] = useState<ManualCleanResult | null>(null);
  const [cleanStale, setCleanStale] = useState(false);

  // Step 3: Preprocessing
  const [missingStrategy, setMissingStrategy] = useState<"native" | "median">("native");
  const [featureTypes, setFeatureTypes] = useState<Record<string, PreparedFeatureType>>({});
  const [preprocessSearch, setPreprocessSearch] = useState("");
  const [preprocessDone, setPreprocessDone] = useState(false);
  const [preprocessStale, setPreprocessStale] = useState(false);

  // Step 4: Split
  const [holdoutPercent, setHoldoutPercent] = useState("20");
  const [seedText, setSeedText] = useState("20260914");
  const [splitSummary, setSplitSummary] = useState<ManualSplitSummary | null>(null);
  const [splitStale, setSplitStale] = useState(false);

  // Step 5: Feature selection
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [featureSearch, setFeatureSearch] = useState("");
  const [featuresDone, setFeaturesDone] = useState(false);
  const [featuresStale, setFeaturesStale] = useState(false);

  // Step 6: Train & Save
  const [iterations, setIterations] = useState("100");
  const [depth, setDepth] = useState("5");
  const [learningRate, setLearningRate] = useState("0.05");
  const [classWeight, setClassWeight] = useState("1");
  const [optimizeThreshold, setOptimizeThreshold] = useState(true);
  const [fixedThreshold, setFixedThreshold] = useState("0.5");
  const [trainResult, setTrainResult] = useState<ManualTrainSummary | null>(null);
  const [trainStale, setTrainStale] = useState(false);
  const [modelName, setModelName] = useState("");
  const [savedReceipt, setSavedReceipt] = useState<ManualSaveResult["saved"] | null>(null);

  const locked = disabled || !!busy;

  function markDownstreamStale(fromStep: 2 | 3 | 4 | 5 | 6) {
    if (fromStep <= 2) {
      setCleanStale(!!cleanResult);
      setCleanPreview(null);
    }
    if (fromStep <= 3) setPreprocessStale(preprocessDone);
    if (fromStep <= 4) setSplitStale(!!splitSummary);
    if (fromStep <= 5) setFeaturesStale(featuresDone);
    if (fromStep <= 6) {
      setTrainStale(!!trainResult);
      setSavedReceipt(null);
    }
  }

  async function run<T>(label: string, task: () => Promise<T>): Promise<T | undefined> {
    if (busy) return;
    setBusy(label);
    setError("");
    try {
      return await task();
    } catch (failure) {
      setError(formatError(failure));
    } finally {
      setBusy("");
    }
  }

  function applySourceInfo(next: ManualSourceInfo) {
    setSource(next);
    setEncoding(next.encoding);
    setHeaderRow(next.headerRow);
    setMapping(next.suggestedMapping);
    setCleanMode(next.isEmergencyCsv ? "emergency" : "prepared");
    setCleanPreview(null);
    setCleanResult(null);
    setCleanStale(false);
    setFeatureTypes({});
    setPreprocessDone(false);
    setPreprocessStale(false);
    setSplitSummary(null);
    setSplitStale(false);
    setSelectedFeatures([]);
    setFeaturesDone(false);
    setFeaturesStale(false);
    setTrainResult(null);
    setTrainStale(false);
    setSavedReceipt(null);
    const stem = next.name.replace(/\.(csv|xlsx)$/i, "");
    setModelName(`${stem} · CatBoost`);
    onPreviewOpened(next.preview);
  }

  const handleChooseFile = () => run("正在匯入並預覽訓練資料", async () => {
    const picked = await window.esur.manualChoose();
    if (picked) applySourceInfo(picked);
  });

  const handleReinspect = (nextEncoding: CleaningEncoding, nextHeader: CleaningHeaderRecord) =>
    run("正在依新設定讀取表頭與預覽", async () => {
      setEncoding(nextEncoding);
      setHeaderRow(nextHeader);
      if (!source) return;
      const updated = await window.esur.manualInspect(nextEncoding, nextHeader);
      setSource(updated);
      setMapping(updated.suggestedMapping);
      setCleanMode(updated.isEmergencyCsv ? "emergency" : "prepared");
      markDownstreamStale(2);
      onPreviewOpened(updated.preview);
    });

  const customValues = mapping.positive != null || mapping.negative != null;
  const roles = [mapping.label, mapping.group, mapping.encounter].filter(Boolean);
  const mappingIssue = !source ? "請先選擇訓練資料檔案。"
    : source.hasDuplicateColumns ? "選定的表頭列包含重複欄名，請確認表頭列或修正來源檔。"
      : !mapping.label ? "請選擇結果欄。"
        : !mapping.group ? "請選擇病患分組欄。"
          : new Set(roles).size !== roles.length ? "每個欄位只能擔任一種角色。"
            : customValues && (!mapping.positive?.trim() || !mapping.negative?.trim()
              || mapping.positive.trim() === mapping.negative.trim()) ? "請填入不同的正類與負類值。" : "";

  const handleCleanPreview = () => run("正在試跑急診資料清洗檢查", async () => {
    const report = await window.esur.manualCleanPreview(encoding, headerRow);
    setCleanPreview(report);
  });

  const handleChooseCleanDest = () => run("正在選擇清洗輸出資料夾", async () => {
    const folder = await window.esur.manualCleanChooseDestination();
    if (folder) setCleanDestination(folder);
  });

  const handleCleanApply = (advance: boolean) => run(
    cleanMode === "emergency" ? "正在執行資料清洗並帶入下一步" : "正在執行基本資料檢查",
    async () => {
      const normalizedMapping: PreparedMapping = {
        ...mapping,
        positive: mapping.positive?.trim() || null,
        negative: mapping.negative?.trim() || null,
      };
      const result = await window.esur.manualCleanApply({
        mode: cleanMode,
        encoding,
        headerRow,
        mapping: normalizedMapping,
        destination: cleanMode === "emergency" && cleanDestination ? cleanDestination : undefined,
      });
      setCleanResult(result);
      if (result.report) setCleanPreview(result.report);
      setCleanStale(false);
      // Preserve still-valid type overrides & feature selections, or initialize all features
      const availableNames = result.features.map(item => item.name);
      const availableSet = new Set(availableNames);
      setFeatureTypes(prev => {
        const next: Record<string, PreparedFeatureType> = {};
        for (const name of availableNames) {
          if (prev[name]) next[name] = prev[name];
        }
        return next;
      });
      setSelectedFeatures(prev => {
        const kept = prev.filter(name => availableSet.has(name));
        return kept.length ? kept : availableNames;
      });
      setPreprocessStale(preprocessDone);
      setSplitSummary(null);
      setSplitStale(false);
      setFeaturesStale(featuresDone);
      setTrainResult(null);
      setTrainStale(false);
      setSavedReceipt(null);
      if (advance) setStep(3);
    },
  );

  const handleSplit = (advance: boolean) => run("正在執行病患分組資料拆分", async () => {
    const ratio = Number(holdoutPercent) / 100;
    const seed = Number(seedText);
    const summary = await window.esur.manualSplit(ratio, seed);
    setSplitSummary(summary);
    setSplitStale(false);
    setTrainResult(null);
    setTrainStale(false);
    setSavedReceipt(null);
    if (advance) setStep(5);
  });

  const handleTrain = () => run("正在訓練 CatBoost 模型並評估保留集", async () => {
    const hyperparams: ManualHyperparams = {
      iterations: Number(iterations),
      depth: Number(depth),
      learningRate: Number(learningRate),
      classWeight: Number(classWeight),
      optimizeThreshold,
      fixedThreshold: Number(fixedThreshold),
    };
    const summary = await window.esur.manualTrain({
      features: selectedFeatures,
      featureTypes,
      missingStrategy,
      hyperparams,
    });
    setTrainResult(summary);
    setTrainStale(false);
    setSavedReceipt(null);
  });

  const handleSave = (goToPredict: boolean) => run("正在儲存手動訓練模型套件", async () => {
    const res = await window.esur.manualSave(modelName, goToPredict);
    setSavedReceipt(res.saved);
    onModelSaved(res.info, res.saved.id, goToPredict);
  });

  const filteredPreprocessFeatures = useMemo(() => {
    const q = preprocessSearch.trim().toLowerCase();
    const list = cleanResult?.features ?? [];
    return q ? list.filter(f => f.name.toLowerCase().includes(q)) : list;
  }, [cleanResult, preprocessSearch]);

  const filteredSelectFeatures = useMemo(() => {
    const q = featureSearch.trim().toLowerCase();
    const list = cleanResult?.features ?? [];
    return q ? list.filter(f => f.name.toLowerCase().includes(q)) : list;
  }, [cleanResult, featureSearch]);

  const stepStatus = (id: StepNumber): "done" | "stale" | "pending" => {
    switch (id) {
      case 1: return source && !mappingIssue ? "done" : "pending";
      case 2: return cleanStale ? "stale" : cleanResult ? "done" : "pending";
      case 3: return preprocessStale ? "stale" : preprocessDone ? "done" : "pending";
      case 4: return splitStale ? "stale" : splitSummary ? "done" : "pending";
      case 5: return featuresStale ? "stale" : (featuresDone && selectedFeatures.length > 0) ? "done" : "pending";
      case 6: return trainStale ? "stale" : trainResult ? "done" : "pending";
    }
  };

  const canEnterStep = (id: StepNumber): boolean => {
    if (id === 1) return true;
    if (id === 2) return !!source && !mappingIssue;
    if (id === 3) return !!cleanResult && !cleanStale;
    if (id === 4) return !!cleanResult && !cleanStale;
    if (id === 5) return !!cleanResult && !cleanStale && !!splitSummary && !splitStale;
    return !!cleanResult && !cleanStale && !!splitSummary && !splitStale && selectedFeatures.length > 0;
  };

  const hasUpstreamStale = cleanStale || splitStale;
  const effectiveTypeLabel = (name: string, autoType: "numeric" | "categorical") => {
    const chosen = featureTypes[name] ?? "auto";
    if (chosen === "auto") return `自動（${autoType === "numeric" ? "數值" : "類別"}）`;
    return chosen === "numeric" ? "手動：數值" : "手動：類別";
  };

  const currentStepMeta = STEPS.find(item => item.id === step)!;

  return (
    <section className="manual-flow" aria-label="手動訓練流程">
      <nav className="manual-stepper" aria-label="手動訓練步驟">
        {STEPS.map(item => {
          const st = stepStatus(item.id);
          const reachable = canEnterStep(item.id);
          return (
            <button
              key={item.id}
              type="button"
              className={`manual-step ${step === item.id ? "is-current" : ""} status-${st}`}
              aria-current={step === item.id ? "step" : undefined}
              disabled={locked || (!reachable && item.id > step)}
              onClick={() => setStep(item.id)}
            >
              <span className="manual-step-index">{item.id}</span>
              <span className="manual-step-title">{item.label}</span>
              {st === "stale" && <span className="manual-step-badge stale">待重新確認</span>}
              {st === "done" && step !== item.id && <span className="manual-step-badge done">已完成</span>}
            </button>
          );
        })}
      </nav>

      <section className="panel manual-step-panel" aria-label={`步驟 ${step}：${currentStepMeta.label}`}>
        <div className="section-head">
          <div>
            <h2>步驟 {step}／6 · {currentStepMeta.label}</h2>
            {source && <p className="muted">{source.name}</p>}
          </div>
          {busy && <span className="dimension" role="status">{busy}</span>}
        </div>

        {error && <div className="error-banner" role="alert"><span>{error}</span></div>}

        {step === 1 && (
          <div className="manual-step-body">
            <div className="training-actions">
              <button type="button" id="inspect-training-button" data-testid="manual-choose-file" className="primary" disabled={locked} onClick={handleChooseFile}>
                <FolderOpen size={16} /> 選擇 CSV 或 Excel
              </button>
              {source && <span className="dimension">{source.isEmergencyCsv ? "急診原始 CSV" : "一般表格"}</span>}
            </div>

            {source && (
              <>
                <div className="training-actions">
                  {source.suffix === ".csv" && (
                    <label className="control">檔案編碼
                      <select aria-label="檔案編碼" value={encoding} disabled={locked}
                        onChange={event => void handleReinspect(event.target.value as CleaningEncoding, headerRow)}>
                        <option value="utf-8-sig">UTF-8</option>
                        <option value="cp950">Big5</option>
                        <option value="latin1">Latin-1</option>
                      </select>
                    </label>
                  )}
                  <label className="control">表頭列
                    <select aria-label="表頭列" value={String(headerRow)} disabled={locked}
                      onChange={event => void handleReinspect(encoding, Number(event.target.value) as CleaningHeaderRecord)}>
                      <option value="1">第 1 列</option>
                      <option value="2">第 2 列</option>
                    </select>
                  </label>
                </div>

                <fieldset className="prepared-mapping" disabled={locked}>
                  <legend>欄位角色（{source.columns.length} 欄）</legend>
                  <div className="training-actions">
                    {([["label", "結果欄"], ["group", "病患分組欄"], ["encounter", "就診識別欄（選用）"]] as const).map(([key, label]) => (
                      <label className="control" key={key}>{label}
                        <select aria-label={label} value={mapping[key]} required={key !== "encounter"}
                          onChange={event => {
                            setMapping({ ...mapping, [key]: event.target.value });
                            markDownstreamStale(2);
                          }}>
                          <option value="">{key === "encounter" ? "不指定" : "請選擇欄位"}</option>
                          {source.columns.map(name => <option key={name} value={name}>{name}</option>)}
                        </select>
                      </label>
                    ))}
                  </div>
                  <div className="training-actions">
                    <label className="control">標籤編碼
                      <select aria-label="標籤編碼" value={customValues ? "custom" : "binary"}
                        onChange={event => {
                          const value = event.target.value === "custom" ? "" : null;
                          setMapping({ ...mapping, positive: value, negative: value });
                          markDownstreamStale(2);
                        }}>
                        <option value="binary">1 正類／0 負類</option>
                        <option value="custom">自訂正負類值</option>
                      </select>
                    </label>
                    {customValues && (["positive", "negative"] as const).map(key => (
                      <label className="control" key={key}>
                        {key === "positive" ? "原表正類值" : "原表負類值"}
                        <input value={mapping[key] ?? ""} maxLength={100}
                          onChange={event => {
                            setMapping({ ...mapping, [key]: event.target.value });
                            markDownstreamStale(2);
                          }} />
                      </label>
                    ))}
                  </div>
                </fieldset>
              </>
            )}

            {source && mappingIssue && <p className="text-warm" role="status">{mappingIssue}</p>}

            <div className="manual-footer">
              <span />
              <button type="button" className="primary" disabled={locked || !source || !!mappingIssue}
                onClick={() => setStep(2)}>
                下一步：資料清洗 <ArrowRight size={15} />
              </button>
            </div>
          </div>
        )}

        {step === 2 && source && (
          <div className="manual-step-body">
            {cleanStale && (
              <p className="manual-stale-banner" role="alert">
                <AlertTriangle size={15} /> 前一步資料或欄位設定已變更，請重新確認清洗／檢查結果。
              </p>
            )}

            {source.suffix === ".csv" && (
              <div className="training-actions">
                <label className="control">清洗處理方式
                  <select aria-label="清洗處理方式" value={cleanMode} disabled={locked}
                    onChange={event => {
                      setCleanMode(event.target.value as "emergency" | "prepared");
                      markDownstreamStale(2);
                    }}>
                    <option value="emergency" disabled={!source.isEmergencyCsv}>急診原始 CSV 清洗規則</option>
                    <option value="prepared">已備妥表格（基本檢查）</option>
                  </select>
                </label>
              </div>
            )}

            {cleanMode === "emergency" ? (
              <>
                <div className="training-actions">
                  <button type="button" id="manual-clean-preview" disabled={locked} onClick={handleCleanPreview}>
                    <ClipboardCheck size={16} /> 試跑清洗檢查
                  </button>
                  <button type="button" disabled={locked} onClick={handleChooseCleanDest}>
                    <FolderOpen size={15} /> {cleanDestination ? "變更儲存資料夾" : "儲存資料夾（選用）"}
                  </button>
                  <button type="button" id="manual-clean-continue" className="primary" disabled={locked}
                    onClick={() => void handleCleanApply(true)}>
                    <ArrowRight size={15} /> 將清洗結果帶入下一步
                  </button>
                </div>
                {cleanDestination && <p className="muted">輸出目錄：{cleanDestination}</p>}

                {cleanPreview && (
                  <div className="cleaning-report" aria-label="資料清洗檢查結果">
                    <div className="metric-grid cleaning-metrics">
                      <div className="metric">
                        <span>原始筆數</span>
                        <strong data-testid="cleaning-total">{cleanPreview.records.total.toLocaleString()}</strong>
                      </div>
                      <div className="metric emph">
                        <span>保留候選</span>
                        <strong data-testid="cleaning-accepted">{cleanPreview.records.acceptedCandidates.toLocaleString()}</strong>
                        <small>陰性 {cleanPreview.records.acceptedNegative.toLocaleString()} · 陽性 {cleanPreview.records.acceptedPositive.toLocaleString()}</small>
                      </div>
                      <div className="metric">
                        <span>隔離筆數</span>
                        <strong data-testid="cleaning-quarantined" className={cleanPreview.records.quarantined > 0 ? "text-warm" : ""}>
                          {cleanPreview.records.quarantined.toLocaleString()}
                        </strong>
                      </div>
                    </div>

                    <div className="cleaning-subsection">
                      <h3>隔離原因統計</h3>
                      {cleanPreview.quarantineReasons.length > 0 ? (
                        <div className="quality-table markdown-table">
                          <table aria-label="隔離原因統計">
                            <thead><tr><th>原因說明</th><th>代碼</th><th>筆數</th></tr></thead>
                            <tbody>{cleanPreview.quarantineReasons.map(item => (
                              <tr key={item.code}>
                                <td>{item.label}</td>
                                <td><code>{item.code}</code></td>
                                <td>{item.count.toLocaleString()}</td>
                              </tr>
                            ))}</tbody>
                          </table>
                        </div>
                      ) : <p>本次檢查無隔離紀錄。</p>}
                    </div>

                    {cleanPreview.featureFormats.length > 0 && (
                      <details className="cleaning-formats">
                        <summary>各欄缺值與待處理格式彙總（{cleanPreview.featureFormats.length} 欄）</summary>
                        <div className="quality-table markdown-table">
                          <table aria-label="清洗欄位格式彙總">
                            <thead><tr><th>欄名</th><th>缺值儲存格</th><th>待處理格式儲存格</th></tr></thead>
                            <tbody>{cleanPreview.featureFormats.map(item => (
                              <tr key={item.name}>
                                <td><code>{item.name}</code></td>
                                <td>{item.missing.toLocaleString()}</td>
                                <td className={item.unresolved > 0 ? "text-warm" : undefined}>{item.unresolved.toLocaleString()}</td>
                              </tr>
                            ))}</tbody>
                          </table>
                        </div>
                      </details>
                    )}
                  </div>
                )}
              </>
            ) : (
              <>
                <div className="training-actions">
                  <button type="button" id="manual-basic-check" disabled={locked} onClick={() => void handleCleanApply(false)}>
                    <ClipboardCheck size={16} /> 執行基本資料檢查
                  </button>
                  <button type="button" id="manual-basic-continue" className="primary" disabled={locked}
                    onClick={() => void handleCleanApply(true)}>
                    檢查並前往下一步 <ArrowRight size={15} />
                  </button>
                </div>
              </>
            )}

            {cleanResult && !cleanStale && (
              <div className="manual-summary-box" role="status">
                <strong><CheckCircle2 size={15} /> 已備妥後續步驟資料</strong>
                <p>
                  共 {cleanResult.rows.toLocaleString()} 筆 · {cleanResult.patients.toLocaleString()} 位病患 ·
                  陽性 {cleanResult.positives.toLocaleString()} · 陰性 {cleanResult.negatives.toLocaleString()} ·
                  可用特徵 {cleanResult.features.length} 欄
                </p>
                {cleanResult.outputDir && <p className="muted">清洗產物目錄：{cleanResult.outputDir}</p>}
                <PreparedQualityReport report={cleanResult.quality} rows={cleanResult.rows} />
              </div>
            )}

            <div className="manual-footer">
              <button type="button" disabled={locked} onClick={() => setStep(1)}>
                <ArrowLeft size={15} /> 上一步：匯入訓練資料
              </button>
              <button type="button" className="primary" disabled={locked || !cleanResult || cleanStale}
                onClick={() => setStep(3)}>
                下一步：資料前處理 <ArrowRight size={15} />
              </button>
            </div>
          </div>
        )}

        {step === 3 && cleanResult && (
          <div className="manual-step-body">
            {preprocessStale && (
              <p className="manual-stale-banner" role="alert">
                <AlertTriangle size={15} /> 上游資料已更新，請重新檢視欄位型態與缺值處理規則。
              </p>
            )}
            <div className="training-actions">
              <label className="control">缺值處理規則
                <select aria-label="缺值處理規則" value={missingStrategy} disabled={locked}
                  onChange={event => {
                    setMissingStrategy(event.target.value as "native" | "median");
                    markDownstreamStale(6);
                  }}>
                  <option value="native">保留缺值</option>
                  <option value="median">數值中位數補值</option>
                </select>
              </label>
              <label className="control">搜尋欄位
                <input type="search" aria-label="搜尋前處理欄位" placeholder="輸入欄名篩選"
                  value={preprocessSearch} onChange={event => setPreprocessSearch(event.target.value)} />
              </label>
            </div>

            <div className="records-scroll manual-table-scroll">
              <table aria-label="逐欄型態與前處理設定">
                <thead>
                  <tr><th>欄名</th><th>自動推斷</th><th>缺值筆數</th><th>型態設定</th></tr>
                </thead>
                <tbody>
                  {filteredPreprocessFeatures.map(col => {
                    const chosen = featureTypes[col.name] ?? "auto";
                    return (
                      <tr key={col.name}>
                        <td><code>{col.name}</code></td>
                        <td>{col.autoType === "numeric" ? "數值" : "類別"}</td>
                        <td>{col.missing.toLocaleString()}</td>
                        <td>
                          <select aria-label={`${col.name} 欄位型態`} value={chosen} disabled={locked}
                            onChange={event => {
                              const nextVal = event.target.value as PreparedFeatureType;
                              setFeatureTypes(prev => ({ ...prev, [col.name]: nextVal }));
                              markDownstreamStale(6);
                            }}>
                            <option value="auto">自動</option>
                            <option value="numeric">數值</option>
                            <option value="categorical">類別</option>
                          </select>
                          {chosen === "numeric" && col.text > 0 && (
                            <small className="text-warm"> {col.text} 格非數值將視為缺值</small>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="manual-footer">
              <button type="button" disabled={locked} onClick={() => setStep(2)}>
                <ArrowLeft size={15} /> 上一步：資料清洗
              </button>
              <button type="button" className="primary" disabled={locked} onClick={() => {
                setPreprocessDone(true);
                setPreprocessStale(false);
                setStep(4);
              }}>
                確認前處理規則並前往資料拆分 <ArrowRight size={15} />
              </button>
            </div>
          </div>
        )}

        {step === 4 && cleanResult && (
          <div className="manual-step-body">
            {splitStale && (
              <p className="manual-stale-banner" role="alert">
                <AlertTriangle size={15} /> 資料或拆分設定已變更，請重新計算資料拆分。
              </p>
            )}
            <div className="training-actions">
              <label className="control">保留集比例（%）
                <input type="number" aria-label="保留集比例（%）" min={5} max={50} step={1}
                  value={holdoutPercent} disabled={locked}
                  onChange={event => {
                    setHoldoutPercent(event.target.value);
                    markDownstreamStale(4);
                  }} />
              </label>
              <span className="dimension">開發 {Math.max(0, 100 - (Number(holdoutPercent) || 0))}% ／ 保留 {Number(holdoutPercent) || 0}%</span>
              <label className="control">亂數種子
                <input type="number" aria-label="亂數種子" min={0} max={2147483647} step={1}
                  value={seedText} disabled={locked}
                  onChange={event => {
                    setSeedText(event.target.value);
                    markDownstreamStale(4);
                  }} />
              </label>
              <button type="button" id="manual-split-button" className="primary" disabled={locked}
                onClick={() => void handleSplit(false)}>
                計算病患分組拆分
              </button>
            </div>

            {splitSummary && !splitStale && (
              <div className="manual-summary-box" role="status" aria-label="資料拆分結果">
                <strong><CheckCircle2 size={15} /> 拆分成立 · 開發與保留集病患重疊數：{splitSummary.overlapPatients} 位</strong>
                <div className="metric-grid">
                  <div className="metric">
                    <span>開發集（約 {((1 - splitSummary.actualHoldoutRatio) * 100).toFixed(1)}%）</span>
                    <strong>{splitSummary.dev.rows.toLocaleString()} 筆</strong>
                    <small>病患 {splitSummary.dev.patients.toLocaleString()} 位 · 陽性 {splitSummary.dev.positives.toLocaleString()} · 陰性 {splitSummary.dev.negatives.toLocaleString()}</small>
                  </div>
                  <div className="metric emph">
                    <span>保留集（約 {(splitSummary.actualHoldoutRatio * 100).toFixed(1)}%）</span>
                    <strong>{splitSummary.holdout.rows.toLocaleString()} 筆</strong>
                    <small>病患 {splitSummary.holdout.patients.toLocaleString()} 位 · 陽性 {splitSummary.holdout.positives.toLocaleString()} · 陰性 {splitSummary.holdout.negatives.toLocaleString()}</small>
                  </div>
                </div>
              </div>
            )}

            <div className="manual-footer">
              <button type="button" disabled={locked} onClick={() => setStep(3)}>
                <ArrowLeft size={15} /> 上一步：資料前處理
              </button>
              <button type="button" className="primary" disabled={locked || !splitSummary || splitStale}
                onClick={() => setStep(5)}>
                下一步：特徵選取 <ArrowRight size={15} />
              </button>
            </div>
          </div>
        )}

        {step === 5 && cleanResult && (
          <div className="manual-step-body">
            {featuresStale && (
              <p className="manual-stale-banner" role="alert">
                <AlertTriangle size={15} /> 上游資料已變動，請確認目前勾選的特徵清單。
              </p>
            )}
            <p className="muted">
              已排除欄位：<code>{cleanResult.excluded.join("、") || "無"}</code>
            </p>
            <div className="training-actions">
              <label className="control">搜尋特徵
                <input type="search" aria-label="搜尋特徵" placeholder="輸入欄名搜尋"
                  value={featureSearch} onChange={event => setFeatureSearch(event.target.value)} />
              </label>
              <button type="button" disabled={locked} onClick={() => {
                setSelectedFeatures(cleanResult.features.map(f => f.name));
                markDownstreamStale(6);
              }}>全選</button>
              <button type="button" disabled={locked} onClick={() => {
                setSelectedFeatures([]);
                markDownstreamStale(6);
              }}>清除選取</button>
              <span className="dimension" role="status">
                <Search size={13} /> 已選 {selectedFeatures.length}／{cleanResult.features.length} 欄
              </span>
            </div>

            <div className="records-scroll manual-table-scroll">
              <table aria-label="特徵選取清單">
                <thead>
                  <tr><th>選取</th><th>特徵欄名</th><th>生效型態</th><th>缺值筆數</th></tr>
                </thead>
                <tbody>
                  {filteredSelectFeatures.map(col => {
                    const checked = selectedFeatures.includes(col.name);
                    return (
                      <tr key={col.name}>
                        <td>
                          <input type="checkbox" aria-label={`選取特徵 ${col.name}`} checked={checked} disabled={locked}
                            onChange={event => {
                              setSelectedFeatures(prev => event.target.checked
                                ? [...prev, col.name]
                                : prev.filter(item => item !== col.name));
                              markDownstreamStale(6);
                            }} />
                        </td>
                        <td><code>{col.name}</code></td>
                        <td>{effectiveTypeLabel(col.name, col.autoType)}</td>
                        <td>{col.missing.toLocaleString()}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="manual-footer">
              <button type="button" disabled={locked} onClick={() => setStep(4)}>
                <ArrowLeft size={15} /> 上一步：資料拆分
              </button>
              <button type="button" className="primary" disabled={locked || selectedFeatures.length === 0}
                onClick={() => {
                  setFeaturesDone(true);
                  setFeaturesStale(false);
                  setStep(6);
                }}>
                下一步：訓練模型 <ArrowRight size={15} />
              </button>
            </div>
          </div>
        )}

        {step === 6 && cleanResult && splitSummary && (
          <div className="manual-step-body">
            {(trainStale || hasUpstreamStale) && (
              <p className="manual-stale-banner" role="alert">
                <AlertTriangle size={15} /> 前述步驟設定已修改，目前的訓練結果標記為待重新確認，請重新訓練。
              </p>
            )}
            <div className="manual-config-strip">
              <span><SlidersHorizontal size={14} /> 演算法：<strong>CatBoost</strong></span>
              <span>已選特徵：<strong>{selectedFeatures.length} 欄</strong></span>
              <span>缺值處理：<strong>{missingStrategy === "median" ? "數值中位數補值" : "保留缺值"}</strong></span>
              <span>拆分：開發 {splitSummary.dev.rows}／保留 {splitSummary.holdout.rows} 筆</span>
            </div>

            <fieldset disabled={locked}>
              <legend>CatBoost 參數與門檻</legend>
              <div className="training-actions">
                <label className="control">迭代次數
                  <input type="number" aria-label="迭代次數" min={10} max={2000} step={10}
                    value={iterations} onChange={event => { setIterations(event.target.value); markDownstreamStale(6); }} />
                </label>
                <label className="control">樹深度
                  <input type="number" aria-label="樹深度" min={2} max={10} step={1}
                    value={depth} onChange={event => { setDepth(event.target.value); markDownstreamStale(6); }} />
                </label>
                <label className="control">學習率
                  <input type="number" aria-label="學習率" min={0.001} max={0.5} step="any"
                    value={learningRate} onChange={event => { setLearningRate(event.target.value); markDownstreamStale(6); }} />
                </label>
                <label className="control">陽性類別權重
                  <input type="number" aria-label="陽性類別權重" min={0.1} max={50} step="any"
                    value={classWeight} onChange={event => { setClassWeight(event.target.value); markDownstreamStale(6); }} />
                </label>
                <label className="control">分類門檻方式
                  <select aria-label="分類門檻方式" value={optimizeThreshold ? "optimize" : "fixed"}
                    onChange={event => { setOptimizeThreshold(event.target.value === "optimize"); markDownstreamStale(6); }}>
                    <option value="optimize">最佳化 F1 門檻</option>
                    <option value="fixed">固定門檻</option>
                  </select>
                </label>
                {!optimizeThreshold && (
                  <label className="control">固定門檻
                    <input type="number" aria-label="固定門檻" min={0} max={1} step="any"
                      value={fixedThreshold} onChange={event => { setFixedThreshold(event.target.value); markDownstreamStale(6); }} />
                  </label>
                )}
              </div>
            </fieldset>

            <div className="training-actions">
              <button type="button" id="manual-train-button" className="primary"
                disabled={locked || hasUpstreamStale || selectedFeatures.length === 0}
                onClick={handleTrain}>
                <Play size={15} /> 開始訓練模型
              </button>
            </div>

            {trainResult && !trainStale && (
              <div className="manual-result-card" aria-label="手動訓練結果">
                <h3>保留集評估結果</h3>
                <p className="muted">
                  門檻 {trainResult.threshold.toFixed(5)}（{trainResult.thresholdSource}）
                  {trainResult.devMetrics && ` · 開發集內部驗證 F1 ${trainResult.devMetrics.f1.toFixed(5)}`}
                </p>
                <div className="metric-grid">
                  <div className="metric emph"><span>Precision</span><strong>{trainResult.holdoutMetrics.precision.toFixed(5)}</strong></div>
                  <div className="metric emph"><span>Recall</span><strong>{trainResult.holdoutMetrics.recall.toFixed(5)}</strong></div>
                  <div className="metric emph"><span>F1</span><strong>{trainResult.holdoutMetrics.f1.toFixed(5)}</strong></div>
                  <div className="metric"><span>AP</span><strong>{trainResult.holdoutMetrics.ap.toFixed(5)}</strong></div>
                </div>
                <div className="markdown-table">
                  <table aria-label="保留集混淆矩陣">
                    <thead><tr><th>指標</th><th>TP（真陽性）</th><th>FP（偽陽性）</th><th>FN（偽陰性）</th><th>TN（真陰性）</th></tr></thead>
                    <tbody>
                      <tr>
                        <td>保留集筆數（{trainResult.holdoutMetrics.rows}）</td>
                        <td>{trainResult.holdoutMetrics.confusion_matrix.tp}</td>
                        <td>{trainResult.holdoutMetrics.confusion_matrix.fp}</td>
                        <td>{trainResult.holdoutMetrics.confusion_matrix.fn}</td>
                        <td>{trainResult.holdoutMetrics.confusion_matrix.tn}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
                <p className="muted">
                  生效型態：{Object.values(trainResult.resolvedTypes).filter(t => t === "numeric").length} 數值 ·
                  {" "}{Object.values(trainResult.resolvedTypes).filter(t => t === "categorical").length} 類別
                  {Object.keys(trainResult.typeOverrides).length > 0 && (
                    <> · 手動指定：{Object.entries(trainResult.typeOverrides).map(([k, v]) => `${k}=${v === "numeric" ? "數值" : "類別"}`).join("、")}</>
                  )}
                  {trainResult.missingStrategy === "median" && ` · 訓練集計算中位數 ${trainResult.computedMediansCount} 欄`}
                </p>

                <div className="manual-save-box">
                  <label className="control">模型名稱
                    <input type="text" aria-label="模型名稱" maxLength={80} value={modelName} disabled={locked}
                      onChange={event => setModelName(event.target.value)} />
                  </label>
                  <div className="training-actions">
                    <button type="button" id="manual-save-button" disabled={locked || !modelName.trim()}
                      onClick={() => void handleSave(false)}>
                      <Save size={15} /> 儲存模型
                    </button>
                    <button type="button" id="manual-save-predict-button" className="primary"
                      disabled={locked || !modelName.trim()}
                      onClick={() => void handleSave(true)}>
                      <Save size={15} /> 儲存並前往預測
                    </button>
                  </div>
                  {savedReceipt && (
                    <p role="status" className="text-teal">
                      已儲存模型「{savedReceipt.name}」（{savedReceipt.features} 個特徵 · 門檻 {savedReceipt.threshold.toFixed(5)}）
                    </p>
                  )}
                </div>
              </div>
            )}

            <div className="manual-footer">
              <button type="button" disabled={locked} onClick={() => setStep(5)}>
                <ArrowLeft size={15} /> 上一步：特徵選取
              </button>
              <span />
            </div>
          </div>
        )}
      </section>
    </section>
  );
}
