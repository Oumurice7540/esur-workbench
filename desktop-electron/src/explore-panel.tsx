import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Cloud, Compass, HeartPulse, LoaderCircle, Pause, Play, RefreshCw, ShieldCheck } from "lucide-react";
import type {
  ExploreInfo,
  ExploreMetricRow,
  ExploreMetricsBundle,
  ExplorePairedScope,
  ExploreRoundRecord,
  ExploreStartRequest,
  ExploreStatus,
  ExploreStructuredGoal,
  ExploreThresholdBranchCheck,
  ExploreWorkerHealth,
} from "../shared/api";

const SCOPE_LABELS: Record<string, string> = {
  all: "全體",
  lab_plus: "LAB+",
  lab_minus: "LAB−",
  trauma: "外傷族群",
  outside_trauma: "LAB+ 非目標區塊",
};

const PHASE_LABELS: Record<ExploreStatus["phase"], string> = {
  idle: "尚未開始",
  running: "探索執行中",
  pausing: "正在安全暫停",
  paused: "已暫停（可續跑）",
  complete: "探索完成",
  failed: "執行失敗",
};

const STAGE_LABELS: Record<string, string> = {
  idle: "待命",
  initializing: "初始化與核對指紋",
  cloud_request: "等待高科 iAI 雲端回應",
  proposal_validation: "本機驗證提案",
  local_evaluation: "本機 OOF 評估計算",
  persisting_result: "寫入檢查點",
  paused: "已暫停",
  complete: "已完成",
  failed: "已中止",
};

const HEALTH_LABELS: Record<ExploreWorkerHealth, string> = {
  idle: "待命",
  active: "工作者正常運算",
  waiting_cloud: "正常等待雲端回應",
  paused_manual: "手動暫停",
  timeout: "雲端請求逾時",
  exited: "程序已意外退出",
  heartbeat_lost: "工作者心跳失聯",
};

const ROUND_STATUS_LABELS: Record<ExploreRoundRecord["status"], string> = {
  executed: "已驗證執行",
  rejected: "本機驗證攔截",
  stopped: "AI 判定停止",
};

function fmtMetric(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

function fmtSigned(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;
}

function fmtSignedInt(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${value >= 0 ? "+" : ""}${value}`;
}

function fmtElapsed(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) return `${hrs} 小時 ${mins} 分 ${secs} 秒`;
  return mins > 0 ? `${mins} 分 ${secs} 秒` : `${secs} 秒`;
}

function fmtTimestamp(epochSec: number): string {
  if (!epochSec || !Number.isFinite(epochSec)) return "—";
  try {
    return new Date(epochSec * 1000).toLocaleTimeString("zh-TW", { hour12: false });
  } catch {
    return "—";
  }
}

function parseOptionalFloat(raw: string): number | null | "invalid" {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const num = Number(trimmed);
  if (!Number.isFinite(num) || num < 0 || num > 1) return "invalid";
  return Math.round(num * 10000) / 10000;
}

function parseOptionalInt(raw: string): number | null | "invalid" {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const num = Number(trimmed);
  if (!Number.isInteger(num) || num < 0 || num > 5000) return "invalid";
  return num;
}

function ComparisonTable({
  baseline,
  candidate,
}: {
  baseline: ExploreMetricsBundle | null;
  candidate: ExploreMetricsBundle;
}) {
  const scopes = Object.keys(candidate.pooled);
  return (
    <div className="explore-table-wrap">
      <table className="explore-table">
        <thead>
          <tr>
            <th>族群</th>
            <th>R1 F1</th>
            <th>候選 F1</th>
            <th>R1 AP</th>
            <th>候選 AP</th>
            <th>R1 Precision</th>
            <th>候選 Precision</th>
            <th>R1 Recall</th>
            <th>候選 Recall</th>
            <th>FP（R1 → 候選）</th>
            <th>FN（R1 → 候選）</th>
          </tr>
        </thead>
        <tbody>
          {scopes.map(scope => {
            const b: ExploreMetricRow | undefined = baseline?.pooled[scope];
            const c = candidate.pooled[scope];
            return (
              <tr key={scope}>
                <td><strong>{SCOPE_LABELS[scope] ?? scope}</strong></td>
                <td>{fmtMetric(b?.f1)}</td>
                <td><strong>{fmtMetric(c.f1)}</strong></td>
                <td>{fmtMetric(b?.ap)}</td>
                <td>{fmtMetric(c.ap)}</td>
                <td>{fmtMetric(b?.precision)}</td>
                <td>{fmtMetric(c.precision)}</td>
                <td>{fmtMetric(b?.recall)}</td>
                <td>{fmtMetric(c.recall)}</td>
                <td>{b ? `${b.fp} → ${c.fp}` : c.fp}</td>
                <td>{b ? `${b.fn} → ${c.fn}` : c.fn}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {Object.keys(candidate.folds).length > 0 && (
        <div className="explore-fold-strip">
          <span>各外折 F1：</span>
          {Object.entries(candidate.folds).map(([fold, row]) => {
            const baseFold = baseline?.folds[fold];
            return (
              <span key={fold} className="explore-chip">
                F{fold}：{fmtMetric(row.f1, 4)}
                {baseFold ? ` (${fmtSigned(row.f1 - baseFold.f1, 4)})` : ""}
              </span>
            );
          })}
        </div>
      )}
    </div>
  );
}

function ThresholdCheckTable({ checks }: { checks: Record<string, ExploreThresholdBranchCheck> }) {
  const entries = Object.entries(checks);
  if (!entries.length) return null;
  return (
    <div className="explore-threshold-checks">
      {entries.map(([branch, item]) => (
        <div key={branch} className="explore-table-wrap">
          <p className="explore-sub-caption">
            分支 <strong>{SCOPE_LABELS[branch] ?? branch}</strong>：內層限制達標 {item.inner_satisfied_folds}／{item.inner_total_folds} 折（畫面四捨五入至 4 位，分類判定使用完整浮點精度）
          </p>
          <table className="explore-table">
            <thead>
              <tr>
                <th>外折</th>
                <th>內層限制</th>
                <th>門檻（顯示）</th>
                <th>內層 Precision</th>
                <th>內層 Recall</th>
                <th>內層 F1</th>
                <th>外折 Precision</th>
                <th>外折 Recall</th>
                <th>外折 F1</th>
                <th>外折 FP</th>
                <th>外折 FN</th>
              </tr>
            </thead>
            <tbody>
              {item.folds.map(f => (
                <tr key={f.fold}>
                  <td><strong>F{f.fold}</strong></td>
                  <td>{f.inner_feasible ? "達標" : "無解"}</td>
                  <td title={String(f.threshold)}>{fmtMetric(f.threshold, 4)}</td>
                  <td>{fmtMetric(f.inner_precision)}</td>
                  <td>{fmtMetric(f.inner_recall)}</td>
                  <td>{fmtMetric(f.inner_f1)}</td>
                  <td><strong>{fmtMetric(f.outer_precision)}</strong></td>
                  <td><strong>{fmtMetric(f.outer_recall)}</strong></td>
                  <td>{fmtMetric(f.outer_f1)}</td>
                  <td>{f.outer_fp}</td>
                  <td>{f.outer_fn}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  );
}

function PairedTable({ paired }: { paired: Record<string, ExplorePairedScope> }) {
  const entries = Object.entries(paired);
  if (!entries.length) return null;
  return (
    <div className="explore-table-wrap">
      <table className="explore-table">
        <thead>
          <tr>
            <th>族群</th>
            <th>ΔF1</th>
            <th>ΔF1 95% CI</th>
            <th>ΔRecall</th>
            <th>ΔPrecision</th>
            <th>修正誤報</th>
            <th>增加誤報</th>
            <th>救回陽性</th>
            <th>新增漏判</th>
          </tr>
        </thead>
        <tbody>
          {entries.map(([scope, item]) => (
            <tr key={scope}>
              <td><strong>{SCOPE_LABELS[scope] ?? scope}</strong></td>
              <td><strong>{fmtSigned(item.delta_f1)}</strong></td>
              <td>{item.ci95 ? `[${fmtSigned(item.ci95[0])}, ${fmtSigned(item.ci95[1])}]` : "—"}</td>
              <td>{fmtSigned(item.delta_recall)}</td>
              <td>{fmtSigned(item.delta_precision)}</td>
              <td>{item.corrected_fp}</td>
              <td>{item.added_fp}</td>
              <td>{item.rescued_positive}</td>
              <td>{item.added_fn}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ExplorePanel({
  info,
  infoError,
  status,
  cloudModels,
  schoolConfigured,
  busy,
  onReloadInfo,
  onStart,
  onPause,
  onResume,
}: {
  info: ExploreInfo | null;
  infoError: string;
  status: ExploreStatus | null;
  cloudModels: string[];
  schoolConfigured: boolean;
  busy: boolean;
  onReloadInfo(): void;
  onStart(request: ExploreStartRequest): void;
  onPause(): void;
  onResume(): void;
}) {
  const availableModels = cloudModels.length > 0 ? cloudModels : ["Furen-max"];
  const [model, setModel] = useState(availableModels[0]);

  // Structured goal fields (ONLY these structured values are sent to cloud!)
  const [primaryMetric, setPrimaryMetric] = useState<ExploreStructuredGoal["primary_metric"]>("f1");
  const [secondaryMetric, setSecondaryMetric] = useState<ExploreStructuredGoal["secondary_metric"]>("recall");
  const [targetScope, setTargetScope] = useState<ExploreStructuredGoal["target_scope"]>("lab_plus");
  const [direction, setDirection] = useState<ExploreStructuredGoal["direction"]>("reduce_fp_keep_recall");
  const [keepLabMinus, setKeepLabMinus] = useState(true);
  const [minRecallText, setMinRecallText] = useState("");
  const [minPrecisionText, setMinPrecisionText] = useState("");
  const [maxAddedFnText, setMaxAddedFnText] = useState("5");
  const [minCorrectedFpText, setMinCorrectedFpText] = useState("");

  // Local-only free-text memo (NEVER sent to cloud!)
  const [localNote, setLocalNote] = useState("");

  // Long-running finite budgets (>= 24h supported)
  const [maxRounds, setMaxRounds] = useState("4");
  const [maxMinutes, setMaxMinutes] = useState("60");
  const [maxCloudRequests, setMaxCloudRequests] = useState("12");
  const [maxConsecutiveFailures, setMaxConsecutiveFailures] = useState("3");
  const [autoRecover, setAutoRecover] = useState(true);
  const [maxAutoRecoveries, setMaxAutoRecoveries] = useState("2");

  useEffect(() => {
    if (!availableModels.includes(model)) {
      setModel(availableModels[0]);
    }
  }, [availableModels, model]);

  const phase = status?.phase ?? "idle";
  const active = phase === "running" || phase === "pausing";
  const roundsNum = Number(maxRounds);
  const minutesNum = Number(maxMinutes);
  const cloudReqNum = Number(maxCloudRequests);
  const failNum = Number(maxConsecutiveFailures);
  const recoverNum = Number(maxAutoRecoveries);

  const minRecallVal = parseOptionalFloat(minRecallText);
  const minPrecisionVal = parseOptionalFloat(minPrecisionText);
  const maxAddedFnVal = parseOptionalInt(maxAddedFnText);
  const minCorrectedFpVal = parseOptionalInt(minCorrectedFpText);

  const validBudgets =
    Number.isInteger(roundsNum) && roundsNum >= 1 && roundsNum <= 50 &&
    Number.isInteger(minutesNum) && minutesNum >= 1 && minutesNum <= 2880 &&
    Number.isInteger(cloudReqNum) && cloudReqNum >= 1 && cloudReqNum <= 200 &&
    Number.isInteger(failNum) && failNum >= 1 && failNum <= 10 &&
    Number.isInteger(recoverNum) && recoverNum >= 0 && recoverNum <= 5;
  const validConstraints =
    minRecallVal !== "invalid" &&
    minPrecisionVal !== "invalid" &&
    maxAddedFnVal !== "invalid" &&
    minCorrectedFpVal !== "invalid";
  const canStart = !!info?.ready && schoolConfigured && !active && !busy && validBudgets && validConstraints && !!model;

  const baselineMetrics = status?.baselineMetrics ?? info?.baseline?.metrics ?? null;
  const executedCount = status?.budgetUsed?.roundsExecuted ?? status?.rounds.filter(item => item.status === "executed").length ?? 0;

  function buildStartRequest(): ExploreStartRequest {
    const keepBranches: string[] = [];
    if (keepLabMinus && targetScope !== "lab_minus") keepBranches.push("lab_minus");
    return {
      baseline: "R1",
      structuredGoal: {
        primary_metric: primaryMetric,
        secondary_metric: secondaryMetric,
        target_scope: targetScope,
        direction,
        keep_r1_branches: keepBranches,
        constraints: {
          min_recall: minRecallVal === "invalid" ? null : minRecallVal,
          min_precision: minPrecisionVal === "invalid" ? null : minPrecisionVal,
          max_added_fn: maxAddedFnVal === "invalid" ? null : maxAddedFnVal,
          min_corrected_fp: minCorrectedFpVal === "invalid" ? null : minCorrectedFpVal,
        },
      },
      localNote: localNote.trim(),
      model,
      maxRounds: roundsNum,
      maxMinutes: minutesNum,
      maxCloudRequests: cloudReqNum,
      maxConsecutiveFailures: failNum,
      autoRecover,
      maxAutoRecoveries: recoverNum,
    };
  }

  return (
    <div className="explore-stack" id="auto-explore-panel">
      <section className="panel">
        <div className="section-head">
          <div>
            <h2>R1 快取探索</h2>
            <p>由高科 iAI 雲端模型依結構化目標與核准彙總規劃候選實驗，交由本機驗證並於凍結 OOF 快取執行。</p>
          </div>
          <span className="explore-source-badge">
            <Cloud size={14} aria-hidden="true" />
            高科 iAI 雲端規劃 · 本機執行
          </span>
        </div>

        <div className="explore-outbound-notice" role="note">
          <ShieldCheck size={16} aria-hidden="true" />
          <div>
            <strong>嚴格雲端外送邊界（高科 iAI 雲端規劃）</strong>
            <p>
              雲端請求僅由白名單欄位重組：結構化目標（指標／族群／數值限制）、核准工具定義、公開模型代號、群組彙總、驗證後操作參數與固定錯誤碼。
              自由文字備註、模型假設原文、逐筆病例、病患識別、逐筆機率、OOF 陣列、本機路徑與憑證皆留在本機；正式測試檔與答案完全排除。
            </p>
          </div>
        </div>

        {!schoolConfigured && (
          <div className="error-banner" role="alert">
            <span>尚未偵測到高科 iAI API 金鑰（NKUST_IAI_API_KEY），無法啟動雲端規劃器。</span>
          </div>
        )}

        {infoError && (
          <div className="error-banner" role="alert">
            <span>讀取本機 OOF 基準失敗：{infoError}</span>
            <button type="button" onClick={onReloadInfo} disabled={busy}>重新讀取</button>
          </div>
        )}

        {!info && !infoError && (
          <div className="boot"><LoaderCircle className="spinner" size={18} /> 正在檢查 R1 開發集 OOF 快取與對齊狀態…</div>
        )}

        {info && !info.ready && (
          <div className="error-banner" role="alert">
            <span>本機 R1 OOF 基準未就緒：{info.error ?? "請確認開發集 OOF 快取存在。"}</span>
            <button type="button" onClick={onReloadInfo} disabled={busy}>重新檢查</button>
          </div>
        )}

        <fieldset className="explore-form" disabled={active || busy}>
          <div className="explore-form-grid">
            <label className="control">
              <span>凍結基準</span>
              <select aria-label="探索基準" value="R1" onChange={() => undefined}>
                <option value="R1">
                  R1｜原分流（主分折 {info?.baseline?.seed ?? "20260914"} · 0 次基礎模型重訓）
                </option>
              </select>
            </label>
            <label className="control">
              <span>規劃模型（高科 iAI）</span>
              <select aria-label="規劃模型" value={model} onChange={event => setModel(event.target.value)}>
                {availableModels.map(item => <option key={item} value={item}>{item}</option>)}
              </select>
            </label>
            <label className="control">
              <span>主要指標（送雲端）</span>
              <select aria-label="主要指標" value={primaryMetric} onChange={event => setPrimaryMetric(event.target.value as ExploreStructuredGoal["primary_metric"])}>
                <option value="f1">F1</option>
                <option value="precision">Precision</option>
                <option value="recall">Recall</option>
                <option value="ap">AP</option>
              </select>
            </label>
            <label className="control">
              <span>次要指標（送雲端）</span>
              <select aria-label="次要指標" value={secondaryMetric} onChange={event => setSecondaryMetric(event.target.value as ExploreStructuredGoal["secondary_metric"])}>
                <option value="recall">Recall</option>
                <option value="precision">Precision</option>
                <option value="f1">F1</option>
                <option value="ap">AP</option>
                <option value="none">無</option>
              </select>
            </label>
            <label className="control">
              <span>目標族群（送雲端）</span>
              <select aria-label="目標族群" value={targetScope} onChange={event => setTargetScope(event.target.value as ExploreStructuredGoal["target_scope"])}>
                {(info?.scopes ?? [
                  { id: "lab_plus", label: "LAB+" },
                  { id: "all", label: "全體" },
                  { id: "lab_minus", label: "LAB−" },
                ]).map(sc => (
                  <option key={sc.id} value={sc.id}>{SCOPE_LABELS[sc.id] ?? sc.label}</option>
                ))}
              </select>
            </label>
            <label className="control">
              <span>優化方向（送雲端）</span>
              <select aria-label="優化方向" value={direction} onChange={event => setDirection(event.target.value as ExploreStructuredGoal["direction"])}>
                <option value="reduce_fp_keep_recall">減少誤報並盡量維持 Recall</option>
                <option value="maximize">最大化主要指標</option>
              </select>
            </label>
          </div>

          <div className="explore-form-grid">
            <label className="control">
              <span>最低 Recall（選填 0–1）</span>
              <input type="text" inputMode="decimal" aria-label="最低 Recall" value={minRecallText} onChange={event => setMinRecallText(event.target.value)} placeholder="例：0.84" />
            </label>
            <label className="control">
              <span>最低 Precision（選填 0–1）</span>
              <input type="text" inputMode="decimal" aria-label="最低 Precision" value={minPrecisionText} onChange={event => setMinPrecisionText(event.target.value)} placeholder="例：0.85" />
            </label>
            <label className="control">
              <span>最多可增加 FN（選填）</span>
              <input type="text" inputMode="numeric" aria-label="最多增加 FN" value={maxAddedFnText} onChange={event => setMaxAddedFnText(event.target.value)} placeholder="例：5" />
            </label>
            <label className="control">
              <span>最少修正 FP（選填）</span>
              <input type="text" inputMode="numeric" aria-label="最少修正 FP" value={minCorrectedFpText} onChange={event => setMinCorrectedFpText(event.target.value)} placeholder="例：10" />
            </label>
          </div>

          <div className="explore-inline-options">
            <label className="explore-checkbox">
              <input type="checkbox" checked={keepLabMinus} onChange={event => setKeepLabMinus(event.target.checked)} disabled={targetScope === "lab_minus"} />
              <span>維持 LAB− 分支沿用凍結 R1</span>
            </label>
            <label className="explore-checkbox">
              <input type="checkbox" checked={autoRecover} onChange={event => setAutoRecover(event.target.checked)} />
              <span>意外中斷時有限度自動復原</span>
            </label>
          </div>

          <div className="explore-form-grid">
            <label className="control">
              <span>輪數上限（1–50）</span>
              <input type="number" aria-label="探索輪數上限" min={1} max={50} value={maxRounds} onChange={event => setMaxRounds(event.target.value)} />
            </label>
            <label className="control">
              <span>總時間上限（分鐘，1–2880）</span>
              <input type="number" aria-label="探索時間上限" min={1} max={2880} value={maxMinutes} onChange={event => setMaxMinutes(event.target.value)} />
            </label>
            <label className="control">
              <span>雲端請求上限（1–200）</span>
              <input type="number" aria-label="雲端請求上限" min={1} max={200} value={maxCloudRequests} onChange={event => setMaxCloudRequests(event.target.value)} />
            </label>
            <label className="control">
              <span>連續失敗上限（1–10）</span>
              <input type="number" aria-label="連續失敗上限" min={1} max={10} value={maxConsecutiveFailures} onChange={event => setMaxConsecutiveFailures(event.target.value)} />
            </label>
            <label className="control">
              <span>自動復原上限（0–5）</span>
              <input type="number" aria-label="自動復原上限" min={0} max={5} value={maxAutoRecoveries} onChange={event => setMaxAutoRecoveries(event.target.value)} disabled={!autoRecover} />
            </label>
          </div>

          <div className="explore-time-presets">
            <span>常用時間預算：</span>
            {([["15 分", "15"], ["1 小時", "60"], ["12 小時", "720"], ["24 小時", "1440"]] as const).map(([label, val]) => (
              <button key={val} type="button" className={maxMinutes === val ? "active-preset" : ""} onClick={() => setMaxMinutes(val)}>
                {label}
              </button>
            ))}
          </div>

          <label className="control explore-goal-control">
            <span>本機備註（僅留存本機，絕不外送雲端）</span>
            <textarea
              aria-label="本機備註"
              rows={2}
              maxLength={1200}
              value={localNote}
              onChange={event => setLocalNote(event.target.value)}
              placeholder="可記錄本次實驗背景或觀察備忘；此欄位僅存本機，絕不送往高科 iAI。"
            />
          </label>
        </fieldset>

        {!validConstraints && (
          <div className="error-banner" role="alert">
            <span>目標限制數值格式有誤：Recall／Precision 須介於 0 至 1，FN／FP 須為 0 至 5000 的整數。</span>
          </div>
        )}

        <div className="training-actions">
          <button
            type="button"
            id="explore-start-button"
            className="primary"
            disabled={!canStart}
            onClick={() => onStart(buildStartRequest())}
          >
            <Compass size={16} /> 開始探索
          </button>
          {active && (
            <button
              type="button"
              id="explore-pause-button"
              disabled={phase === "pausing" || busy}
              onClick={onPause}
            >
              <Pause size={16} /> {phase === "pausing" ? "暫停中…" : "暫停"}
            </button>
          )}
          {!active && status?.resumable && (
            <button
              type="button"
              id="explore-resume-button"
              disabled={busy || !schoolConfigured}
              onClick={onResume}
            >
              <Play size={16} /> 續跑上次探索
            </button>
          )}
          <button type="button" disabled={active || busy} onClick={onReloadInfo}>
            <RefreshCw size={15} /> 重檢本機快取
          </button>
        </div>

        {info?.ready && info.baseline && (
          <details className="explore-cache-details">
            <summary>
              本機 OOF 基準與快取清單：{info.baseline.name}（{info.baseline.rows.toLocaleString()} 筆 / {info.baseline.positives.toLocaleString()} 陽性，{info.models.length} 個可用模型快取，{info.tools.length} 個可組合工具）
            </summary>
            <div className="explore-cache-body">
              <div className="explore-kv-grid">
                <div><small>資料指紋</small><code>{info.baseline.dataFingerprint}</code></div>
                <div><small>分折指紋</small><code>{info.baseline.splitFingerprint}</code></div>
                <div><small>快取指紋</small><code>{info.baseline.cacheFingerprint ?? "—"}</code></div>
                <div><small>規則指紋</small><code>{info.baseline.rulesFingerprint ?? "—"}</code></div>
                <div><small>基礎模型重訓預算</small><strong>{info.retrainingBudget} 次</strong></div>
                <div><small>正式測試檔隔離</small><strong>{info.formalTestExcluded ? "已強制排除" : "未確認"}</strong></div>
              </div>

              <h4>可用本機 OOF 快取（主分折 {info.baseline.seed}）</h4>
              <div className="explore-table-wrap">
                <table className="explore-table">
                  <thead>
                    <tr>
                      <th>模型代號</th>
                      <th>名稱</th>
                      <th>家族</th>
                      <th>內折 OOF 範圍</th>
                      <th>外折 OOF 範圍</th>
                      <th>校準隔離證據</th>
                    </tr>
                  </thead>
                  <tbody>
                    {info.models.map(item => (
                      <tr key={item.id}>
                        <td><code>{item.id}</code></td>
                        <td>{item.name}</td>
                        <td>{item.family}</td>
                        <td>{item.inner_scopes.join(", ") || "無"}</td>
                        <td>{item.outer_scopes.join(", ") || "無"}</td>
                        <td>{item.supports_calibration ? "完整隔離（可用校準）" : "缺少雙層隔離（僅未校準）"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <h4>可用本機可組合工具</h4>
              <ul className="explore-tool-list">
                {info.tools.map(tool => (
                  <li key={tool.name}>
                    <code>{tool.name}</code>：{tool.description}
                  </li>
                ))}
              </ul>

              {Object.keys(info.replicationStatus).length > 0 && (
                <>
                  <h4>複現分折快取狀態（保留供凍結後複驗，不自動啟動複驗或補訓）</h4>
                  <ul className="explore-tool-list">
                    {Object.entries(info.replicationStatus).map(([seed, item]) => (
                      <li key={seed}>
                        <strong>{seed}</strong>（{item.role}）：已有快取 [{item.availableModels.join(", ") || "無"}]；
                        缺少快取：{item.missingCaches.length > 0 ? item.missingCaches.join("；") : "無"}
                      </li>
                    ))}
                  </ul>
                </>
              )}

              {info.cacheIssues.length > 0 && (
                <>
                  <h4>本機快取提醒</h4>
                  <ul className="explore-tool-list">
                    {info.cacheIssues.map((issue, idx) => (
                      <li key={idx}><code>{issue.cache}</code>：{issue.detail}</li>
                    ))}
                  </ul>
                </>
              )}
            </div>
          </details>
        )}
      </section>

      {status && phase !== "idle" && (
        <section className="panel" aria-label="探索進度">
          <div className="section-head">
            <div>
              <h2>探索進度與狀態</h2>
              <p>任務 {status.id} · 鎖定模型：高科 iAI（{status.model}） · 基準：{status.baseline}（{status.seed}）</p>
            </div>
            <div className="explore-pill-group">
              <span className={`explore-phase-pill phase-${phase}`}>
                {active && <LoaderCircle size={13} className="spinner" />}
                {phase === "complete" && <CheckCircle2 size={13} />}
                {(phase === "paused" || phase === "failed") && <AlertTriangle size={13} />}
                {PHASE_LABELS[phase]}
              </span>
              <span className={`explore-health-pill health-${status.workerHealth}`}>
                <HeartPulse size={13} aria-hidden="true" />
                {HEALTH_LABELS[status.workerHealth] ?? status.workerHealth}
              </span>
            </div>
          </div>

          <div className="explore-progress-grid">
            <div className="explore-stat">
              <small>輪次與雲端請求預算</small>
              <strong>已執行 {executedCount}／{status.maxRounds} 輪 · 雲端 {status.budgetUsed?.cloudRequestsUsed ?? 0}／{status.maxCloudRequests} 次</strong>
            </div>
            <div className="explore-stat">
              <small>已消耗時間（續跑不重置）</small>
              <strong>{fmtElapsed(status.budgetUsed?.elapsedSeconds ?? status.elapsedSeconds)}／{status.maxMinutes} 分鐘</strong>
            </div>
            <div className="explore-stat">
              <small>失敗／復原配額</small>
              <strong>連續失敗 {status.budgetUsed?.consecutiveFailures ?? 0}／{status.maxConsecutiveFailures} · 復原 {status.budgetUsed?.autoRecoveriesUsed ?? 0}／{status.maxAutoRecoveries}</strong>
            </div>
            <div className="explore-stat">
              <small>工作者心跳與階段</small>
              <strong>{STAGE_LABELS[status.stage] ?? status.stage}（PID {status.workerPid ?? "—"} · 心跳 {fmtTimestamp(status.lastHeartbeat)}）</strong>
            </div>
            <div className="explore-stat">
              <small>目前步驟</small>
              <strong>{status.currentStep || "—"}</strong>
            </div>
            <div className="explore-stat">
              <small>下一步決定</small>
              <strong>{status.nextDecision || "—"}</strong>
            </div>
          </div>

          {status.lastRequestNotice && (
            <div className="explore-status-note phase-paused" role="note">
              <strong>中斷請求紀錄（狀態不明 {status.budgetUsed?.unknownOutcomeRequests ?? 0} 次）：</strong>
              <span>{status.lastRequestNotice}</span>
            </div>
          )}

          {status.localNote && (
            <div className="explore-callout">
              <small>本機備註（僅留存本機，未外送雲端）</small>
              <p>{status.localNote}</p>
            </div>
          )}

          {status.currentHypothesis && (
            <div className="explore-callout">
              <small>目前 AI 假設</small>
              <p>{status.currentHypothesis}</p>
            </div>
          )}

          {status.stopDetail && (
            <div className={`explore-status-note phase-${phase}`} role="status">
              <strong>{status.reason ? `[${status.reason}] ` : ""}狀態說明：</strong>
              <span>{status.stopDetail}</span>
            </div>
          )}
        </section>
      )}

      {status && status.rounds.length > 0 && (
        <section className="panel" aria-label="每輪探索紀錄">
          <div className="section-head">
            <div>
              <h2>每輪候選紀錄與 R1 比較</h2>
              <p>主分折結果均標示為「探索」，同時呈現內層門檻達標狀態與外折實際結果，保留完整精度參數以利重建與複核。</p>
            </div>
            <span className="dimension">共 {status.rounds.length} 筆紀錄</span>
          </div>

          <div className="explore-rounds">
            {status.rounds.map((record, index) => {
              const allPaired = record.paired?.all;
              const isLatest = index === status.rounds.length - 1;
              return (
                <details
                  key={`${record.round}-${record.attempt}-${index}`}
                  className={`explore-round-card status-${record.status}`}
                  open={isLatest}
                >
                  <summary>
                    <span className="explore-round-title">
                      <strong>第 {record.round} 輪</strong>
                      <span className={`explore-tag tag-${record.status}`}>{ROUND_STATUS_LABELS[record.status]}</span>
                      <span className="explore-tag tag-exploratory">{record.evidenceTag || "探索"}</span>
                      <span className="explore-tag">{record.model}</span>
                    </span>
                    <span className="explore-round-summary-text">
                      {record.proposal.hypothesis || record.stopReason || record.errorMessage || "無摘要"}
                    </span>
                    {allPaired && (
                      <span className="explore-round-delta">
                        All ΔF1 {fmtSigned(allPaired.delta_f1)} · FP {fmtSignedInt(allPaired.delta_fp)} · FN {fmtSignedInt(allPaired.delta_fn)}
                      </span>
                    )}
                  </summary>

                  <div className="explore-round-body">
                    <div className="explore-meta-grid">
                      <div><small>依據證據</small><p>{record.proposal.evidence || "—"}</p></div>
                      <div><small>可驗證假設</small><p>{record.proposal.hypothesis || "—"}</p></div>
                      <div><small>目標族群</small><p>{SCOPE_LABELS[record.proposal.target_cohort] ?? record.proposal.target_cohort ?? "—"}</p></div>
                      <div><small>維持 R1 分支</small><p>{record.proposal.keep_r1_branches.length ? record.proposal.keep_r1_branches.map(b => SCOPE_LABELS[b] ?? b).join("、") : "無"}</p></div>
                      <div><small>成功標準</small><p>{record.proposal.success_criteria || "—"}</p></div>
                      <div><small>預期代價 / 風險</small><p>{record.proposal.tradeoffs || "—"}</p></div>
                    </div>

                    {record.decisionNote && (
                      <p className="explore-decision-note"><strong>本輪決策摘要：</strong>{record.decisionNote}</p>
                    )}

                    {record.status === "rejected" && (
                      <div className="error-banner" role="alert">
                        <span>本機驗證攔截 [{record.errorCode}]：{record.errorMessage}</span>
                      </div>
                    )}

                    {record.status === "stopped" && (
                      <div className="explore-status-note phase-complete">
                        <strong>AI 停止原因：</strong><span>{record.stopReason || record.proposal.stop_reason || "已完成探索。"}</span>
                      </div>
                    )}

                    {record.toolTrace.length > 0 && (
                      <div>
                        <h4>工具執行順序與紀錄</h4>
                        <ol className="explore-trace-list">
                          {record.toolTrace.map((step, stepIdx) => (
                            <li key={stepIdx}>
                              <code>{step.tool}</code> — {step.summary}
                              <details className="explore-params-inline">
                                <summary>參數</summary>
                                <pre>{JSON.stringify(step.params, null, 2)}</pre>
                              </details>
                            </li>
                          ))}
                        </ol>
                      </div>
                    )}

                    {record.thresholdCheck && Object.keys(record.thresholdCheck).length > 0 && (
                      <div>
                        <h4>內層門檻達標與外折實際結果</h4>
                        <ThresholdCheckTable checks={record.thresholdCheck} />
                      </div>
                    )}

                    {record.metrics && (
                      <div>
                        <h4>基準 R1 vs 本輪候選（外折 OOF）</h4>
                        <ComparisonTable baseline={baselineMetrics} candidate={record.metrics} />
                      </div>
                    )}

                    {record.paired && (
                      <div>
                        <h4>配對誤差變化（相對凍結基準 R1）</h4>
                        <PairedTable paired={record.paired} />
                      </div>
                    )}

                    {Object.keys(record.actualParams).length > 0 && (
                      <details className="explore-params-inline">
                        <summary>可重建候選參數與指紋（{record.fingerprint.slice(0, 12)}）</summary>
                        <pre>{JSON.stringify(record.actualParams, null, 2)}</pre>
                      </details>
                    )}
                  </div>
                </details>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
