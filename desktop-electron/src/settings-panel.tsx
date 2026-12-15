import { useState } from "react";
import { FolderOpen, RefreshCw } from "lucide-react";
import type { AssistantModels, ModelInfo } from "../shared/api";
import type { Preferences, PreferenceUpdate, SystemDetails, Theme } from "../shared/preferences";
import type { ModelConnection } from "../shared/model-connection";
import { ModelConnectionPanel } from "./model-connection-panel";

const sections = ["外觀與版面", "AI 助理", "模型接入", "對話與工作區", "訓練預設", "系統資訊"] as const;
const percent = [80, 90, 100, 110, 120, 130, 140, 150];

export function SettingsPanel({ value, models, school, schoolAvailable, connection, connectionBusy, onConnection, predictionModel, defaultPrediction, change, onModels, onManage, onPrediction, onInstalled }: {
  value: Preferences;
  models: AssistantModels | null;
  school: boolean;
  schoolAvailable: boolean;
  connection: ModelConnection;
  connectionBusy: boolean;
  onConnection(value: ModelConnection): void;
  predictionModel?: ModelInfo;
  defaultPrediction?: string;
  change(patch: PreferenceUpdate): Promise<Preferences>;
  onModels(models: AssistantModels): void;
  onManage(): void;
  onPrediction(): void;
  onInstalled(): void;
}) {
  const [section, setSection] = useState<(typeof sections)[number]>(sections[0]);
  const [training, setTraining] = useState(value.training);
  const [status, setStatus] = useState("");
  const [problem, setProblem] = useState("");
  const [pending, setPending] = useState(false);
  const [system, setSystem] = useState<SystemDetails>();
  const selectModels = (list: string[], selected: string) => [...new Set([selected, ...list])];
  async function run(action: () => Promise<unknown>, success = "") {
    setPending(true);
    setStatus("");
    setProblem("");
    try { await action(); if (success) setStatus(success); }
    catch { setProblem("無法完成此操作，請再試一次。"); }
    finally { setPending(false); }
  }
  const save = (patch: PreferenceUpdate) => void run(() => change(patch), "已儲存");
  const open = (target: "workspace" | "diagnostics" | "logs") => void run(() => window.esur.openPreferenceFolder(target));

  return <div className="content settings-content">
    <div className="page-heading"><h1>設定</h1></div>
    <nav className="settings-tabs" aria-label="設定分類">
      {sections.map(label => <button key={label} type="button" aria-current={label === section ? "page" : undefined}
        onClick={() => { setStatus(""); setProblem(""); setSection(label); }}>{label}</button>)}
    </nav>
    <section className="settings-body" aria-label={section} aria-busy={pending}>
      <h2>{section}</h2>
      {section === "外觀與版面" && <>
        <label className="settings-row">外觀
          <select aria-label="外觀" value={value.theme} disabled={pending} onChange={event => save({ theme: event.target.value as Theme })}>
            <option value="system">跟隨系統</option><option value="light">淺色</option><option value="dark">暗色</option>
          </select>
        </label>
        <label className="settings-row">介面縮放
          <select value={value.zoom} disabled={pending} onChange={event => save({ zoom: Number(event.target.value) })}>
            {[...new Set([...percent, value.zoom])].sort((a, b) => a - b).map(scale => <option key={scale} value={scale}>{scale}%</option>)}
          </select>
        </label>
        <label className="settings-row">聊天字級
          <select value={value.chatFont} disabled={pending} onChange={event => save({ chatFont: Number(event.target.value) })}>
            {Array.from({ length: 13 }, (_, k) => k + 12).map(size => <option key={size} value={size}>{size} px</option>)}
          </select>
        </label>
        <div className="settings-row"><span>欄寬設定</span>
          <button type="button" disabled={pending} onClick={() => save({ widths: {} })}>還原欄寬</button>
        </div>
      </>}
      {section === "模型接入" && <ModelConnectionPanel connection={connection} school={schoolAvailable}
        disabled={connectionBusy} onSaved={onConnection} onModels={onInstalled} />}
      {section === "AI 助理" && connection.provider !== "school" &&
        <p className="muted">目前使用 {connection.model}</p>}
      {section === "AI 助理" && connection.provider === "school" && <>
        <label className="settings-row">預設文字模型
          <select value={value.textModel} disabled={pending} onChange={event => save({ textModel: event.target.value })}>
            {selectModels(models?.models ?? [], value.textModel).map(model => <option key={model}>{model}</option>)}
          </select>
        </label>
        <label className="settings-row">貼圖優先模型
          <select value={value.imageModel} disabled={pending} onChange={event => save({ imageModel: event.target.value })}>
            {selectModels(models?.visionModels ?? [], value.imageModel).map(model => <option key={model}>{model}</option>)}
          </select>
        </label>
        <div className="settings-row"><div>高科 iAI <small>{!school ? "尚未設定連線" : models?.live ? "模型清單已取得" : "等待驗證"}</small></div>
          <button type="button" disabled={!school || pending} onClick={() => void run(async () => {
            const result = await window.esur.assistantModels();
            onModels(result);
            if (result.live) setStatus(`連線成功，可用模型 ${result.models.length} 個。`);
            else setProblem("目前無法取得即時模型清單。");
          })}><RefreshCw size={14} /> 測試連線</button>
        </div>
      </>}
      {section === "AI 助理" && <label className="settings-row">顯示助理操作提示動畫
        <input type="checkbox" checked={value.showPointer} disabled={pending}
          onChange={event => save({ showPointer: event.target.checked })} />
      </label>}
      {section === "對話與工作區" && <>
        <label className="settings-row">啟動時的對話
          <select value={value.startupConversation} disabled={pending}
            onChange={event => save({ startupConversation: event.target.value === "new" ? "new" : "restore" })}>
            <option value="restore">回到上次對話</option><option value="new">開啟新對話</option>
          </select>
        </label>
        <div className="settings-row"><span>本機工作區</span>
          <button onClick={() => open("workspace")} disabled={pending}><FolderOpen size={14} /> 開啟工作區</button>
        </div>
        <div className="settings-row"><span>已保存的對話</span><button onClick={onManage}>管理對話</button></div>
        <div className="settings-row"><div>報告預設儲存位置 <small>{value.reportFolder || "使用系統預設位置"}</small></div>
          <div className="training-actions">
            <button disabled={pending} onClick={() => void run(() => window.esur.reportFolder(false))}>選擇資料夾</button>
            {value.reportFolder && <button disabled={pending} onClick={() => void run(() => window.esur.reportFolder(true))}>還原位置</button>}
          </div>
        </div>
        <div className="settings-row"><div>預測模型
          <small>目前 {predictionModel
            ? `${predictionModel.name} · ${predictionModel.capabilities?.multipleThresholds
              ? "多組門檻"
              : predictionModel.threshold !== null
                ? `門檻 ${predictionModel.threshold.toFixed(4)}`
                : "無固定門檻"}`
            : "尚未選定"}</small>
          <small>預設 {defaultPrediction || "尚未設定"}</small>
        </div>
          <button onClick={onPrediction}>前往模型總覽</button>
        </div>
      </>}
      {section === "訓練預設" && <form onSubmit={event => {
        event.preventDefault();
        save({ training });
      }}>
        <label className="settings-row">規劃方式
          <select value={training.mode} onChange={event => setTraining({ ...training, mode: event.target.value === "hybrid" ? "hybrid" : "local" })}>
            <option value="local">本機規劃</option><option value="hybrid">iAI 混合規劃</option>
          </select>
        </label>
        <label className="settings-row">優先指標
          <select value={training.objective} onChange={event => setTraining({ ...training, objective: event.target.value === "recall" ? "recall" : "f1" })}>
            <option value="f1">F1</option><option value="recall">Recall</option>
          </select>
        </label>
        {([{ key: "candidates", label: "候選數", min: 3, max: 20 },
          { key: "minutes", label: "時間上限（分鐘）", min: 1, max: 1440 },
          { key: "requests", label: "混合規劃請求上限", min: 1, max: 40 }] as const).map(({ key, label, min, max }) =>
          <label key={key} className="settings-row">{label}
            <input type="number" min={min} max={max} required value={Number.isFinite(training[key]) ? training[key] : ""}
              onChange={event => setTraining({ ...training, [key]: event.currentTarget.valueAsNumber })} />
          </label>)}
        {training.objective === "recall" && <label className="settings-row">最大 F1 降幅
          <input type="number" min={0} max={1} step="any" required value={Number.isFinite(training.maxF1Drop) ? training.maxF1Drop : ""}
            onChange={event => setTraining({ ...training, maxF1Drop: event.currentTarget.valueAsNumber })} />
        </label>}
        <button type="submit" className="primary" disabled={pending}>儲存訓練預設</button>
      </form>}
      {section === "系統資訊" && <>
        <button type="button" disabled={pending} onClick={() => void run(async () => setSystem(await window.esur.systemDetails()))}>
          <RefreshCw size={14} /> 檢查本機環境
        </button>
        {system && <dl>
          <dt>工作台版本</dt><dd>{system.version}</dd>
          <dt>Python {system.python}</dt><dd>{system.pythonPath}</dd>
          <dt>CPU</dt><dd>{system.cpuThreads} 個邏輯執行緒</dd>
          <dt>GPU</dt><dd>{system.gpuAvailable ? "可用" : "未通過 CUDA 偵測"} · {system.gpuReason}</dd>
          <dt>本機工作區</dt><dd>{system.workspace}</dd>
          <dt>工作區磁碟可用空間</dt><dd>{system.freeBytes == null ? "無法取得" : `${(system.freeBytes / 1024 ** 3).toFixed(1)} GiB`}</dd>
        </dl>}
        <div className="training-actions">
          {system?.diagnostics && <button onClick={() => open("diagnostics")} disabled={pending}>開啟診斷紀錄資料夾</button>}
          {system && <button onClick={() => open("logs")} disabled={pending}>開啟日誌資料夾</button>}
        </div>
      </>}
      {status && <p role="status">{status}</p>}
      {problem && <p className="error-banner" role="alert">{problem}</p>}
    </section>
  </div>;
}
