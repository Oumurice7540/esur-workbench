import { memo, useEffect, useRef, useState, type FormEvent } from "react";
import { ArrowUp, Bot, Download, FileText, LoaderCircle, PanelLeftClose, Paperclip, Plus, RefreshCw, Sparkles, X } from "lucide-react";
import type {
  AssistantAttachment,
  AssistantModels,
  ConversationMessage,
  DeepArtifactInfo,
  DeepExplorationDraft,
  DeepExplorationStatus,
  DeepProgressEvent,
  DeepToolStep,
  ExploreStatus,
  KnowledgeSource,
  Result,
} from "../shared/api";
import type { ModelConnection } from "../shared/model-connection";
import { AssistantMarkdown } from "./assistant-markdown";
import { ConversationTraining } from "./conversation-training";

export type AssistantChatMessage = ConversationMessage & {
  engine?: "classic" | "deepagents";
  sources?: KnowledgeSource[];
  toolSteps?: DeepToolStep[];
  artifacts?: DeepArtifactInfo[];
  explorationDrafts?: DeepExplorationDraft[];
  explorationStatus?: DeepExplorationStatus | null;
  lastErrorCode?: string;
  retainedCheckRef?: string | null;
};

export interface AssistantPaneProps {
  ready: boolean;
  schoolEnabled: boolean;
  connectedModel?: string;
  modelConnection: ModelConnection | null;
  deepSdkVersion: string;
  deepProgress: DeepProgressEvent | null;
  conversation: string;
  busy: string;
  disabled: boolean;
  chatRunning: boolean;
  result: Result | null;
  schoolText: string;
  messages: AssistantChatMessage[];
  exploreStatus: ExploreStatus | null;
  attachment: AssistantAttachment | null;
  attachmentError: string;
  hasImage: boolean;
  availableModels: string[];
  requestModel?: string;
  languageModels: AssistantModels | null;
  prefill: { id: number; text: string } | null;
  isLocalRequest(text: string, file: AssistantAttachment | null): boolean;
  onClose(): void;
  onOpenLocalGuide(destination: "manual" | "ai" | "settings"): void;
  onOpenGoal(id: string): void;
  onAskSchool(): void;
  onExportReply(index: number): void;
  onStartExploration(draft: DeepExplorationDraft): void;
  onViewExplore(): void;
  onControlExploration(jobId: string, action: "pause" | "resume"): void;
  onOpenArtifact(ref: string): void;
  onSaveArtifact(ref: string): void;
  onRetryExport(checkRef: string): void;
  onClearAttachment(): void;
  onChooseAttachment(): void;
  onPasteImage(file: File): void;
  onSelectModel(model: string): void;
  onSend(text: string): Promise<void>;
  onStop(): void;
}

export const AssistantPane = memo(function AssistantPane(props: AssistantPaneProps) {
  const {
    ready, schoolEnabled, connectedModel, modelConnection, deepSdkVersion, deepProgress,
    conversation, busy, disabled, chatRunning, result, schoolText, messages,
    exploreStatus, attachment, attachmentError, hasImage, availableModels, requestModel,
    languageModels, prefill, isLocalRequest,
    onClose, onOpenLocalGuide, onOpenGoal, onAskSchool, onExportReply, onStartExploration,
    onViewExplore, onControlExploration, onOpenArtifact, onSaveArtifact, onRetryExport,
    onClearAttachment, onChooseAttachment, onPasteImage, onSelectModel, onSend, onStop,
  } = props;

  const [command, setCommand] = useState("");
  const assistantBody = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (prefill) setCommand(prefill.text);
  }, [prefill]);

  useEffect(() => {
    if (assistantBody.current && (messages.length || schoolText)) {
      assistantBody.current.scrollTop = assistantBody.current.scrollHeight;
    }
  }, [messages, schoolText]);

  const willOpenLocally = isLocalRequest(command.trim(), attachment);
  const canSend = !disabled && !!conversation && (!!command.trim() || !!attachment) &&
    (willOpenLocally || (!!requestModel && (schoolEnabled || !!connectedModel && !attachment)));

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const text = command;
    if (!canSend) return;
    setCommand("");
    void onSend(text);
  }

  return (
    <aside className="assistant-pane" id="assistant-panel" aria-label="操作助理">
      <div className="assistant-head">
        <Bot size={18} />
        <div>
          <h2>AI 助理</h2>
          <span title={schoolEnabled && deepSdkVersion ? `Deep Agents ${deepSdkVersion}` : undefined}>
            {!ready ? "正在載入…" : connectedModel ? modelConnection?.provider === "local" ? "自訂本機模型" : "自訂雲端模型" : schoolEnabled ? "高科 iAI" : "本機導覽"}
          </span>
        </div>
        <button className="icon-button" aria-label="收合操作助理" title="收合操作助理" onClick={onClose}>
          <PanelLeftClose size={16} />
        </button>
      </div>
      {ready && !schoolEnabled && !connectedModel && <div className="local-guide">
        <div className="training-actions" role="group" aria-label="本機操作捷徑">
          <button type="button" onClick={() => onOpenLocalGuide("manual")}>手動訓練</button>
          <button type="button" onClick={() => onOpenLocalGuide("ai")}>AI 自主訓練</button>
          <button type="button" onClick={() => onOpenLocalGuide("settings")}>前往模型設定</button>
        </div>
      </div>}
      {conversation && <ConversationTraining key={conversation} id={conversation} busy={!!busy} onOpen={onOpenGoal} />}
      <div className="assistant-body" ref={assistantBody}>
        {result && "groups" in result && <div className="school-explanation">
          <button disabled={disabled || !schoolEnabled} onClick={onAskSchool}><Sparkles size={15} /> 解釋這筆預測</button>
          {schoolText && <AssistantMarkdown text={schoolText} />}
        </div>}
        {messages.length > 0 && <div className="chat-log" aria-label="助理對話" aria-live="polite">
          {messages.map((message, index) => <article key={index} id={message.model ? `reply-${index}` : undefined}
            className={`chat-message ${message.role}`}>
            <div className="chat-message-header">
              <span className="chat-author">{message.role === "user" ? "你" : (message.model ?? "AI 助理")}</span>
              {message.model && <button type="button" className="reply-export" disabled={disabled}
                aria-label="匯出這則回覆為 PDF" title="匯出 PDF" onClick={() => onExportReply(index)}><Download size={14} /></button>}
            </div>
            {message.role === "assistant" ? <>
              {!!message.toolSteps?.length && (
                <div className="deep-steps-strip" aria-label="已執行工具步驟">
                  {message.toolSteps.map((st, sIdx) => (
                    <span key={sIdx} className={`deep-step-chip ${st.ok ? "ok" : "err"}`} title={st.tool}>
                      {st.stage}{!st.ok && st.errorCode ? ` (${st.errorCode})` : ""}
                    </span>
                  ))}
                </div>
              )}
              <AssistantMarkdown text={message.text} sources={message.sources} />
              {!!message.explorationDrafts?.length && (
                <div className="deep-artifacts" aria-label="探索草案">
                  {message.explorationDrafts.map(draft => {
                    const request = draft.request;
                    const stale = !!exploreStatus && exploreStatus.id !== draft.expectedJobId;
                    return <div className="deep-job-card" key={draft.draftRef}>
                      <div className="deep-artifact-meta">
                        <strong>AI 自主訓練草案</strong>
                        <small>{request.baseline} · {request.structuredGoal.target_scope} · {request.structuredGoal.primary_metric.toUpperCase()}</small>
                        <small>最多 {request.maxRounds} 輪 · {request.maxMinutes} 分鐘 · {request.maxCloudRequests} 次雲端請求</small>
                      </div>
                      <div className="deep-artifact-actions">
                        <button type="button" disabled={disabled || stale || exploreStatus?.phase === "running" || exploreStatus?.phase === "pausing"}
                          onClick={() => onStartExploration(draft)}>{stale ? "草案已失效" : "確認啟動探索"}</button>
                      </div>
                    </div>;
                  })}
                </div>
              )}
              {message.explorationStatus?.job_id && (() => {
                const snapshot = message.explorationStatus;
                const current = exploreStatus?.id === snapshot.job_id ? exploreStatus : null;
                const phase = current?.phase ?? snapshot.phase;
                const used = current?.budgetUsed ?? snapshot.used;
                const budget = current ?? snapshot.budget;
                const phases = { idle: "未啟動", running: "執行中", pausing: "暫停處理中", paused: "已暫停", complete: "已完成", failed: "失敗" };
                return <div className="deep-job-card" aria-label="探索任務狀態">
                  <div className="deep-artifact-meta">
                    <strong>AI 自主訓練 · {phases[phase]}</strong>
                    <small>{used.roundsExecuted ?? 0}／{budget.maxRounds ?? "—"} 輪 · 雲端 {used.cloudRequestsUsed ?? 0}／{budget.maxCloudRequests ?? "—"} 次</small>
                  </div>
                  <div className="deep-artifact-actions">
                    <button type="button" onClick={onViewExplore}>查看探索</button>
                    {current?.phase === "running" && <button type="button" disabled={disabled} onClick={() => onControlExploration(current.id, "pause")}>暫停</button>}
                    {current?.resumable && <button type="button" disabled={disabled} onClick={() => onControlExploration(current.id, "resume")}>續跑</button>}
                  </div>
                </div>;
              })()}
              {!!message.artifacts?.length && (
                <div className="deep-artifacts">
                  {message.artifacts.map(art => (
                    <div key={art.ref} className="deep-artifact-card">
                      <FileText size={16} aria-hidden="true" />
                      <div className="deep-artifact-meta">
                        <strong>{art.title}</strong>
                        <small>{art.filename} · {art.pages} 頁{art.checkRef ? ` · 健檢 ${art.checkRef}（${art.datasetRef}）` : ""}</small>
                      </div>
                      <div className="deep-artifact-actions">
                        <button type="button" disabled={disabled} onClick={() => onOpenArtifact(art.ref)}>開啟 PDF</button>
                        <button type="button" disabled={disabled} onClick={() => onSaveArtifact(art.ref)}>另存</button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
              {message.lastErrorCode === "PDF_EXPORT_FAILED" && message.retainedCheckRef && (
                <div className="deep-retry-bar">
                  <button type="button" disabled={disabled} onClick={() => onRetryExport(message.retainedCheckRef!)}>
                    <RefreshCw size={13} /> 僅重試匯出 PDF（沿用 {message.retainedCheckRef}）
                  </button>
                </div>
              )}
            </> :
              <div className="user-bubble">
                {message.text && <p>{message.text}</p>}
                {message.attachment && <span><Paperclip size={13} />{message.attachment}</span>}
              </div>}
          </article>)}
        </div>}
        {deepProgress && chatRunning && (
          <div className="deep-progress-pill" role="status" aria-live="polite">
            <LoaderCircle size={14} className="spinner" />
            <strong>{deepProgress.stage}</strong>
            {deepProgress.detail && <span>：{deepProgress.detail}</span>}
          </div>
        )}
      </div>
      <form className="chat-form" onSubmit={handleSubmit}>
        {attachment && <div className="composer-attachment">
          {attachment.kind === "image" ? <img src={attachment.url} alt="待送圖片" /> : <Paperclip size={16} />}
          <div>
            <strong title={attachment.name}>{attachment.name}</strong>
          </div>
          <button type="button" className="icon-button" aria-label="移除附件" disabled={disabled}
            onClick={onClearAttachment}><X size={15} /></button>
        </div>}
        {attachmentError && <p className="composer-note" role="alert">{attachmentError}</p>}
        {!schoolEnabled && !connectedModel && command.trim() && !willOpenLocally && !attachment &&
          <p className="composer-note" role="status">請先接入文字模型，或使用上方的本機操作捷徑。</p>}
        {hasImage && !requestModel && <p className="composer-note" role="status">
          {connectedModel ? "自訂模型支援文字問答。請移除圖片，或切換到高科 iAI 讀圖。"
            : !schoolEnabled ? "需設定高科 iAI 金鑰才能辨識圖片。"
            : languageModels ? "目前無可用的讀圖模型。" : "正在查詢讀圖模型…"}
        </p>}
        <textarea rows={2} aria-label="助理訊息" value={command} maxLength={4000}
          placeholder={schoolEnabled || connectedModel ? "輸入訊息或貼上本機路徑" : "貼上本機檔案路徑"}
          onChange={event => setCommand(event.target.value)}
          onPaste={event => {
            const image = Array.from(event.clipboardData.files).find(file => file.type.startsWith("image/"));
            if (image) {
              event.preventDefault();
              onPasteImage(image);
            }
          }}
          onKeyDown={event => {
            if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing || event.keyCode === 229) return;
            event.preventDefault();
            if (!chatRunning) event.currentTarget.form?.requestSubmit();
          }} />
        <div className="chat-actions">
          <button className="icon-button attach-button" type="button" aria-label="加入附件" title="加入附件"
            disabled={disabled} onClick={onChooseAttachment}><Plus size={17} /></button>
          {schoolEnabled && <select aria-label="助理模型" value={requestModel ?? ""} disabled={disabled || !requestModel}
            onChange={event => onSelectModel(event.target.value)}>
            {!requestModel && <option value="">無可用模型</option>}
            {availableModels.map(model => <option value={model} key={model}>{model}{hasImage ? "・讀圖" : ""}</option>)}
          </select>}
          {!schoolEnabled && connectedModel && <span className="composer-model">{connectedModel}</span>}
          {chatRunning ? <button type="button" id="assistant-composer-action" onClick={onStop}>停止</button>
            : <button type="submit" id="assistant-composer-action" className="primary chat-send" aria-label="送出" title="送出"
              disabled={!canSend}><ArrowUp size={17} /></button>}
        </div>
      </form>
    </aside>
  );
});
