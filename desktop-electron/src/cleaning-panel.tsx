import { useEffect, useState } from "react";
import { ArrowRight, CheckCircle2, ClipboardCheck, Download, FolderOpen } from "lucide-react";
import type {
  CleaningEncoding,
  CleaningExportResult,
  CleaningHeaderRecord,
  CleaningReport,
} from "../shared/api";

export interface CleaningPanelProps {
  busy: boolean;
  sourceName: string;
  destination: string;
  folderName: string;
  encoding: CleaningEncoding;
  headerRecord: CleaningHeaderRecord;
  previewValid: boolean;
  report: CleaningReport | null;
  exported: CleaningExportResult | null;
  statusMessage: string;
  onChooseSource(): void;
  onChooseDestination(): void;
  onFolderNameChange(name: string): void;
  onEncodingChange(encoding: CleaningEncoding): void;
  onHeaderRecordChange(headerRecord: CleaningHeaderRecord): void;
  onPreview(): void;
  onExport(): void;
  onLoadIntoDevelopment(): void;
}

export function CleaningPanel({
  busy,
  sourceName,
  destination,
  folderName,
  encoding,
  headerRecord,
  previewValid,
  report,
  exported,
  statusMessage,
  onChooseSource,
  onChooseDestination,
  onFolderNameChange,
  onEncodingChange,
  onHeaderRecordChange,
  onPreview,
  onExport,
  onLoadIntoDevelopment,
}: CleaningPanelProps) {
  const [localFolder, setLocalFolder] = useState(folderName);
  useEffect(() => { setLocalFolder(folderName); }, [folderName]);

  const parentPreview = destination && folderName && destination.endsWith(folderName)
    ? destination.slice(0, destination.length - folderName.length) + localFolder
    : destination;

  return (
    <section className="panel" id="cleaning-panel" aria-label="資料清洗">
      <div className="section-head">
        <div className="min-width">
          <h2>資料清洗</h2>
          <p>將急診原始 CSV 依固定規格試跑檢查、隔離異常列並匯出候選資料（不修改原始 CSV）。</p>
        </div>
        {report && <span className="dimension">
          {report.ruleSummary.numericalCount} 數值 · {report.ruleSummary.categoricalCount} 類別
        </span>}
      </div>

      <div className="cleaning-grid">
        <div className="cleaning-row">
          <div className="min-width">
            <span className="cleaning-label">1. 原始 CSV 來源</span>
            <p className="truncate" title={sourceName || "尚未選擇原始 CSV"}>
              {sourceName || "尚未選擇原始 CSV（來源檔全程唯讀）"}
            </p>
          </div>
          <button type="button" id="cleaning-choose-source" disabled={busy} onClick={onChooseSource}>
            <FolderOpen size={16} /> 選擇原始 CSV
          </button>
        </div>

        <div className="cleaning-options">
          <label className="control">來源編碼
            <select aria-label="來源編碼" value={encoding} disabled={busy}
              onChange={event => onEncodingChange(event.target.value as CleaningEncoding)}>
              <option value="utf-8-sig">UTF-8（utf-8-sig）</option>
              <option value="cp950">Big5（cp950）</option>
              <option value="latin1">Latin-1（僅結構／ASCII 檢查）</option>
            </select>
          </label>
          <label className="control">欄名所在記錄
            <select aria-label="欄名所在記錄" value={String(headerRecord)} disabled={busy}
              onChange={event => onHeaderRecordChange(Number(event.target.value) as CleaningHeaderRecord)}>
              <option value="2">第 2 列（含說明列＋英文欄名）</option>
              <option value="1">第 1 列（直接為英文欄名）</option>
            </select>
          </label>
        </div>

        <div className="cleaning-row">
          <div className="cleaning-dest min-width">
            <span className="cleaning-label">2. 新的本機輸出目錄（非 OneDrive、專案外）</span>
            <p className="truncate" title={parentPreview}>{parentPreview || "預設本機資料夾"}</p>
            <label className="control cleaning-folder-input">輸出子資料夾名稱
              <input type="text" aria-label="輸出子資料夾名稱" value={localFolder} disabled={busy} maxLength={120}
                onChange={event => {
                  setLocalFolder(event.target.value);
                  onFolderNameChange(event.target.value);
                }} />
            </label>
          </div>
          <button type="button" id="cleaning-choose-destination" disabled={busy} onClick={onChooseDestination}>
            <FolderOpen size={16} /> 選擇輸出位置
          </button>
        </div>
      </div>

      <details className="cleaning-rules">
        <summary>清洗與隔離規則說明</summary>
        <ul>
          <li>保留既有急診固定欄位規格與英文欄碼；GCS 分項（<code>etgcse</code>／<code>etgcsv</code>／<code>etgcsm</code>）保留原碼，不猜測分數。</li>
          <li>缺值記號包含空白、<code>NA</code>、<code>N/A</code>、<code>NULL</code>、<code>NONE</code>、<code>NaN</code>、<code>.</code>；數值留空，類別轉 <code>__MISSING__</code>。</li>
          <li>未解析數值格式、非法標籤、缺病患／就醫識別值、手術時間差異常及衝突紀錄先隔離至 <code>quarantine.csv</code>，不修改來源檔。</li>
          <li>匯出目錄會產生 <code>prepared.csv</code>、<code>quarantine.csv</code>、<code>fold_assignments.csv</code>、<code>preparation_schema.json</code>、<code>summary.json</code>。</li>
        </ul>
      </details>

      <div className="training-actions cleaning-actions">
        <button type="button" id="cleaning-preview-button" className="primary"
          disabled={busy || !sourceName} onClick={onPreview}>
          <ClipboardCheck size={16} /> 1. 試跑檢查
        </button>
        <button type="button" id="cleaning-export-button"
          disabled={busy || !sourceName || !previewValid || !localFolder.trim()} onClick={onExport}>
          <Download size={16} /> 2. 匯出清洗結果
        </button>
      </div>

      {statusMessage && <p className="cleaning-status" role="status">{statusMessage}</p>}

      {exported && (
        <div className="cleaning-export-banner" role="region" aria-label="匯出結果">
          <div className="cleaning-export-head">
            <CheckCircle2 size={17} />
            <strong>匯出完成（來源檔保持原樣）</strong>
          </div>
          <p className="truncate" title={exported.outputDir}>輸出目錄：{exported.outputDir}</p>
          <p>產出檔案：{exported.files.join("、")}</p>
          {exported.canLoadDevelopment ? (
            <div className="training-actions">
              <button type="button" id="cleaning-load-dev-button" className="primary" disabled={busy} onClick={onLoadIntoDevelopment}>
                <ArrowRight size={15} /> 將清洗結果帶入下一步
              </button>
            </div>
          ) : (
            <p className="text-warm">本次清洗保留候選為 0 筆，無法帶入開發資料。</p>
          )}
        </div>
      )}

      {report && (
        <div className="cleaning-report" aria-label="資料清洗檢查結果">
          <div className="metric-grid cleaning-metrics">
            <div className="metric">
              <span>原始筆數</span>
              <strong data-testid="cleaning-total">{report.records.total.toLocaleString()}</strong>
            </div>
            <div className="metric emph">
              <span>保留候選</span>
              <strong data-testid="cleaning-accepted">{report.records.acceptedCandidates.toLocaleString()}</strong>
              <small>陰性 {report.records.acceptedNegative.toLocaleString()} · 陽性 {report.records.acceptedPositive.toLocaleString()}</small>
            </div>
            <div className="metric">
              <span>隔離筆數</span>
              <strong data-testid="cleaning-quarantined" className={report.records.quarantined > 0 ? "text-warm" : ""}>
                {report.records.quarantined.toLocaleString()}
              </strong>
            </div>
          </div>
          {report.cv.status !== "verified" && <p className="text-warm">保留資料：{report.cv.label}</p>}

          <div className="cleaning-subsection">
            <h3>隔離原因統計</h3>
            <p className="muted">單筆紀錄可能同時符合多項隔離原因（計數可重疊）；畫面僅呈現彙總，不顯示病患逐筆資料。</p>
            {report.quarantineReasons.length > 0 ? (
              <div className="quality-table markdown-table">
                <table aria-label="隔離原因統計">
                  <thead><tr><th>原因說明</th><th>代碼</th><th>筆數</th></tr></thead>
                  <tbody>{report.quarantineReasons.map(item => (
                    <tr key={item.code}>
                      <td>{item.label}</td>
                      <td><code>{item.code}</code></td>
                      <td>{item.count.toLocaleString()}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            ) : (
              <p>本次檢查無隔離紀錄。</p>
            )}
          </div>

          {report.featureFormats.length > 0 && (
            <details className="cleaning-formats">
              <summary>各欄缺值與待處理格式彙總（{report.featureFormats.length} 欄）</summary>
              <div className="quality-table markdown-table">
                <table aria-label="清洗欄位格式彙總">
                  <thead><tr><th>欄名</th><th>缺值儲存格</th><th>待處理格式儲存格</th></tr></thead>
                  <tbody>{report.featureFormats.map(item => (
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
    </section>
  );
}
