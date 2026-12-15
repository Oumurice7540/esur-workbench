import { useState } from "react";
import type { ModelConnection, ModelProvider } from "../shared/model-connection";

const localExample = "http://127.0.0.1:11434/v1";

export function ModelConnectionPanel({ connection, disabled, school, onSaved, onModels }: {
  connection: ModelConnection;
  disabled: boolean;
  school: boolean;
  onSaved(value: ModelConnection): void;
  onModels(): void;
}) {
  const [provider, setProvider] = useState(connection.provider);
  const [baseURL, setBaseURL] = useState(connection.baseURL);
  const [model, setModel] = useState(connection.model);
  const [apiKey, setKey] = useState("");
  const [clearKey, setClearKey] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const changed = provider !== connection.provider || baseURL.trim() !== connection.baseURL || model.trim() !== connection.model
    || !!apiKey || clearKey;

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setStatus("");
    setError("");
    try { await action(); }
    catch (failure) {
      setError(failure instanceof Error ? failure.message.replace(/^Error invoking remote method '[^']+':\s*(?:Error:\s*)?/, "") : "模型接入失敗。");
    } finally { setBusy(false); }
  }

  function choose(value: ModelProvider) {
    setProvider(value);
    setBaseURL(value === connection.provider ? connection.baseURL : value === "local" ? localExample : "");
    setModel(value === connection.provider ? connection.model : "");
    setKey("");
    setClearKey(false);
    setStatus("");
    setError("");
  }

  return <>
    <form onSubmit={event => {
      event.preventDefault();
      void run(async () => {
        const saved = await window.esur.saveModelConnection({ provider, baseURL, model, apiKey, clearKey });
        setBaseURL(saved.baseURL);
        setModel(saved.model);
        setKey("");
        setClearKey(false);
        onSaved(saved);
        setStatus("已儲存模型接入設定。");
      });
    }}>
      <label className="settings-row">助理模型來源
        <select aria-label="助理模型來源" value={provider} disabled={disabled || busy}
          onChange={event => choose(event.target.value as ModelProvider)}>
          <option value="school">{connection.cloudAllowed ? "高科 iAI／本機導覽" : "本機導覽"}</option>
          <option value="local">本機相容服務</option>
          <option value="cloud" disabled={!connection.cloudAllowed}>雲端相容服務</option>
        </select>
      </label>
      {provider !== "school" && <>
        <label className="settings-row">API 基底網址
          <input aria-label="API 基底網址" placeholder={provider === "local" ? localExample : "https://你的服務/v1"}
            value={baseURL} maxLength={500} required disabled={disabled || busy} onChange={event => setBaseURL(event.target.value)} />
        </label>
        <label className="settings-row">模型 ID
          <input aria-label="模型 ID" value={model} maxLength={160} required disabled={disabled || busy}
            onChange={event => setModel(event.target.value)} />
        </label>
        <label className="settings-row">API 金鑰（選填）
          <input aria-label="API 金鑰" type="password" autoComplete="new-password" maxLength={4096} value={apiKey}
            placeholder={connection.hasKey && provider === connection.provider ? "已有金鑰，留空保留" : undefined}
            disabled={disabled || busy || clearKey} onChange={event => setKey(event.target.value)} />
        </label>
        {connection.hasKey && provider === connection.provider && <label className="settings-row">移除已保存的金鑰
          <input type="checkbox" checked={clearKey} disabled={disabled || busy}
            onChange={event => { setClearKey(event.target.checked); setKey(""); }} />
        </label>}
      </>}
      <div className="training-actions">
        <button type="submit" className="primary" disabled={disabled || busy || !changed}>儲存並使用</button>
        <button type="button" disabled={disabled || busy || changed || provider === "school" && !school}
          onClick={() => void run(async () => {
            if (provider === "school") {
              const result = await window.esur.assistantModels();
              if (!result.live) throw new Error("目前無法取得高科 iAI 模型清單。");
            } else await window.esur.testModelConnection();
            setStatus("模型連線成功。");
          })}>測試模型連線</button>
      </div>
    </form>
    {status && <p role="status">{status}</p>}
    {error && <p role="alert" className="error-banner">{error}</p>}
    <div className="settings-row"><span>表格預測模型</span>
      <button type="button" onClick={onModels}>開啟模型總覽</button>
    </div>
  </>;
}
