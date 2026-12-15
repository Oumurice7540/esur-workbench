import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import {
  Activity, BarChart3, Bot, ChevronDown, ChevronRight, Database,
  LoaderCircle, PanelRightClose, PanelRightOpen, Settings, SlidersHorizontal, X,
} from "lucide-react";
import { MAX_ASSISTANT_IMAGE_BYTES } from "../shared/api";
import type {
  AppInfo, AssistantAttachment, AssistantModels, BatchPredictionResult, BatchPredictionRow,
  BatchProgressEvent, ConversationSummary, ConversationView, DataView,
  DeepExplorationDraft, DeepProgressEvent, DesktopMenu,
  ExploreStatus, GoalBranch, InputCompatibilityReport, Inspection, OpenedFile, Page,
  PreparedMapping, PreviewInfo, ReportCatalog, Result, TrainStatus,
  TrainingSource, WorkbenchApi, WorkspaceAnalysis,
} from "../shared/api";
import { localFileInput } from "../shared/local-file-input";
import { defaultPreferences, type PreferenceUpdate } from "../shared/preferences";
import { schoolConnection, type ModelConnection } from "../shared/model-connection";
import { AssistantPane, type AssistantChatMessage } from "./assistant-pane";
import { AssistantPointer, guidePage, pointerTarget } from "./assistant-pointer";
import { Models } from "./catalog";
import { ConversationList } from "./conversations";
import { FilePreview } from "./file-preview";
import { GoalPanel } from "./goal-panel";
import { GoalWizard } from "./goal-wizard";
import { ManualTrainingPanel } from "./manual-training-panel";
import { OperationsPanel } from "./operations-panel";
import { FlowEditor } from "./flow-editor";
import { ArchiveDialog, ThresholdPanel } from "./thresholds";
import type { ArchivePreview } from "../shared/api";
import { PaneDivider, type Pane } from "./pane-divider";
import { PredictionWorkspace, type PredictMode } from "./prediction";
import { Rankings } from "./research";
import { SettingsPanel } from "./settings-panel";
import { sectionForTargets, trainingGroup, trainingNavigation, workspaceSections } from "./workspace-sections";
import type { WorkspaceSection } from "./workspace-sections";

declare global {
  interface Window { esur: WorkbenchApi }
}

const pages = {
  predict: { label: "模型預測", icon: Activity },
  train: { label: "訓練方案", icon: SlidersHorizontal },
  models: { label: "模型總覽", icon: BarChart3 },
} as const;
const menuNames = { file: "檔案", edit: "編輯", view: "檢視", help: "說明" } as const;
const launchParams = new URLSearchParams(window.location.search);
const mica = launchParams.get("backdrop") === "mica";
const initialPaneWidths: Partial<Record<Pane, number>> = {};
for (const key of ["nav", "assistant", "preview"] as const) {
  const parsed = Number(launchParams.get(`w_${key}`));
  if (Number.isFinite(parsed) && parsed > 0) initialPaneWidths[key] = parsed;
}
const initialChatFont = Number(launchParams.get("chatFont"));
const initialPreferences = {
  ...defaultPreferences,
  ...(Number.isFinite(initialChatFont) && initialChatFont >= 12 && initialChatFont <= 24 ? { chatFont: initialChatFont } : {}),
  widths: initialPaneWidths,
};
const defaultModel = defaultPreferences.textModel;
const pdfCommand = /^(?:請(?:幫我)?\s*)?(?:把(?:剛才|上(?:一)?則)(?:的)?(?:回覆|報告|表格|Markdown)?\s*)?(?:匯出(?:成|為)?|存成|另存(?:成|為)?|轉成|做成|產生)\s*PDF(?:\s*報告)?[。！!]?$/i;

function formatError(error: unknown) {
  if (!(error instanceof Error)) return "操作失敗，請再試一次。";
  return error.message.replace(/^Error invoking remote method '[^']+':\s*(?:Error:\s*)?/, "");
}

export function Workbench() {
  const [{ page, section }, setRoute] = useState<{ page: Page; section: WorkspaceSection }>({ page: "predict", section: "predict" });
  const [expandedNav, setExpandedNav] = useState<Record<Page, boolean>>({ predict: false, train: false, models: false });
  const workspace = useRef<HTMLElement>(null);
  const [info, setInfo] = useState<AppInfo | null>(null);
  const [predictMode, setPredictMode] = useState<PredictMode>("manual");
  const [data, setData] = useState<DataView | null>(null);
  const [preview, setPreview] = useState<PreviewInfo | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictionResult | null>(null);
  const [batchExportNotice, setBatchExportNotice] = useState("");
  const [modelNotice, setModelNotice] = useState("");
  const [archive, setArchive] = useState<{preview:ArchivePreview; predict:boolean}>();
  const [batchRunning, setBatchRunning] = useState(false);
  const [batchProgress, setBatchProgress] = useState<BatchProgressEvent | null>(null);
  const [compatibility, setCompatibility] = useState<InputCompatibilityReport | null>(null);
  const [assistantOpen, setAssistantOpen] = useState(() => !window.matchMedia("(max-width: 1000px)").matches);
  const [previewOpen, setPreviewOpen] = useState(false);
  const [paneWidths, setPaneWidths] = useState<Partial<Record<Pane, number>>>(initialPaneWidths);
  const [preferences, setPreferences] = useState(initialPreferences);
  const [modelConnection, setModelConnection] = useState<ModelConnection | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [openMenu, setOpenMenu] = useState<DesktopMenu | null>(null);
  const [schoolText, setSchoolText] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [target, setTarget] = useState<{ id: string; page: Page } | null>(null);
  const [catalog, setCatalog] = useState<ReportCatalog | null>(null);
  const [catalogError, setCatalogError] = useState("");
  const [source, setSource] = useState<TrainingSource | null>(null);
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [preparedFeatures, setPreparedFeatures] = useState<string[]>([]);
  const [preparedMapping, setPreparedMapping] = useState<PreparedMapping>();
  const [training, setTraining] = useState<TrainStatus | null>(null);
  const [selectedGoal, setSelectedGoal] = useState("");
  const [goalRefresh, setGoalRefresh] = useState(0);
  const [goalJump, setGoalJump] = useState(0);
  const [showGoalWizard, setShowGoalWizard] = useState(false);
  const [goalBranch, setGoalBranch] = useState<GoalBranch | null>(null);
  const [localAnalysis, setLocalAnalysis] = useState<WorkspaceAnalysis | null>(null);
  const [exploreStatus, setExploreStatus] = useState<ExploreStatus | null>(null);
  const [prefill, setPrefill] = useState<{ id: number; text: string } | null>(null);
  const [deepSdkVersion, setDeepSdkVersion] = useState("");
  const [deepProgress, setDeepProgress] = useState<DeepProgressEvent | null>(null);
  const [messages, setMessages] = useState<AssistantChatMessage[]>([]);
  const [conversation, setConversation] = useState("");
  const [conversationItems, setConversationItems] = useState<ConversationSummary[]>([]);
  const [conversationError, setConversationError] = useState("");
  const [attachment, setAttachment] = useState<AssistantAttachment | null>(null);
  const [attachmentError, setAttachmentError] = useState("");
  const [languageModels, setLanguageModels] = useState<AssistantModels | null>(null);
  const [languageModel, setLanguageModel] = useState("");
  const [imageModel, setImageModel] = useState("");
  const [chatRunning, setChatRunning] = useState(false);
  const [pointerIds, setPointerIds] = useState<string[] | null>(null);
  const chatRevision = useRef(0);
  const importRevision = useRef(0);
  const predictRevision = useRef(0);
  const compatRevision = useRef(0);
  const activePreviewId = useRef<string | null>(null);
  const locked = useRef(false);
  const datasetButton = useRef<HTMLButtonElement>(null);
  const assistantToggle = useRef<HTMLButtonElement>(null);
  const attachmentRevision = useRef(0);
  const prefillSeq = useRef(0);

  const setCommandText = useCallback((text: string) => {
    setPrefill({ id: ++prefillSeq.current, text });
  }, []);

  const hasImage = attachment?.kind === "image";
  const schoolEnabled = modelConnection?.provider === "school" && !!info?.schoolConfigured;
  const connectedModel = modelConnection?.provider !== "school" ? modelConnection?.model : undefined;
  const availableModels = connectedModel ? (hasImage ? [] : [connectedModel])
    : hasImage ? languageModels?.visionModels ?? [] : languageModels?.models ?? [defaultModel];
  const selectedModel = hasImage ? imageModel || preferences.imageModel : languageModel || preferences.textModel;
  const requestModel = availableModels.includes(selectedModel) ? selectedModel : availableModels[0];

  const setPage = useCallback((destination: Page, child: WorkspaceSection = workspaceSections[destination][0][0]) => {
    setSettingsOpen(false);
    setRoute({ page: destination, section: child });
    setExpandedNav(previous => previous[destination] ? previous : { ...previous, [destination]: true });
    setTarget(null);
  }, []);

  const openLocalGuide = useCallback((destination: "manual" | "ai" | "settings") => {
    if (destination === "settings") setSettingsOpen(true);
    else setPage("train", destination);
    if (window.matchMedia("(max-width: 1000px)").matches) setAssistantOpen(false);
  }, [setPage]);

  useLayoutEffect(() => {
    if (workspace.current) workspace.current.scrollTop = 0;
  }, [page, section]);

  const perform = useCallback(async <T,>(message: string, task: () => Promise<T>): Promise<T | undefined> => {
    if (locked.current) return;
    locked.current = true;
    setBusy(message);
    setError("");
    try {
      return await task();
    } catch (failure) {
      setError(formatError(failure));
    } finally {
      locked.current = false;
      setBusy("");
    }
  }, []);

  useEffect(() => {
    let current = true;
    window.esur.conversationRestore().then(saved => {
      if (!current) return;
      setConversation(saved.id);
      setConversationItems(saved.conversations);
      setMessages(saved.messages);
    }).catch(() => {
      if (current) setConversationError("無法開啟本機對話紀錄。");
    });
    return () => { current = false; };
  }, []);

  function appendMessage(message: AssistantChatMessage, continuationToken?: string) {
    setMessages(previous => [...previous, message]);
    if (!conversation) {
      setConversationError("本機對話紀錄尚未就緒，這則訊息未儲存。");
      return Promise.resolve();
    }
    const { role, text, model, attachment: attached } = message;
    return window.esur.conversationAppend(conversation, { role, text, model, attachment: attached }, continuationToken)
      .then(setConversationItems, () => setConversationError("部分訊息未能儲存，請在關閉前保留需要的內容。"));
  }

  const switchConversation = (load: () => Promise<ConversationView | null>) =>
    perform("正在讀取對話", async () => {
      const saved = await load();
      if (!saved) return;
      setConversation(saved.id);
      setConversationItems(saved.conversations);
      setMessages(saved.messages);
      setCommandText("");
      stageAttachment(null);
      setSchoolText("");
      setAssistantOpen(true);
    });

  const renameConversation = async (id: string, title: string) => !!await perform("正在儲存對話名稱", async () => {
    setConversationItems(await window.esur.conversationRename(id, title));
    return true;
  });

  const loadInfo = useCallback(() => {
    return perform("正在載入本機模型", async () => {
      const current = await window.esur.info();
      setInfo(current);
    });
  }, [perform]);

  useEffect(() => { void loadInfo(); }, [loadInfo]);
  useEffect(() => {
    let live = true;
    const unsubscribe = window.esur.onPreferencesChanged(setPreferences);
    void window.esur.modelConnection().then(saved => { if (live) setModelConnection(saved); }).catch(() => {
      if (live) setError("無法讀取模型接入設定。");
    });
    void window.esur.preferences().then(saved => { if (live) setPreferences(saved); }).catch(() => {
      if (live) setError("無法讀取本機設定。");
    });
    return () => { live = false; unsubscribe(); };
  }, []);
  useEffect(() => { setPaneWidths(preferences.widths); }, [preferences.widths]);

  async function updatePreferences(patch: PreferenceUpdate) {
    setPreferences(previous => ({ ...previous, ...patch }));
    try {
      const next = await window.esur.savePreferences(patch);
      if (patch.textModel) setLanguageModel("");
      if (patch.imageModel) setImageModel("");
      return next;
    } catch (err) {
      setPreferences(await window.esur.preferences().catch(() => preferences));
      throw err;
    }
  }

  useEffect(() => {
    const needsModels = settingsOpen || assistantOpen || (page === "train" && section === "ai");
    if (!schoolEnabled || !needsModels || languageModels) return;
    let disposed = false;
    window.esur.assistantModels().then(models => {
      if (!disposed) setLanguageModels(models);
    }).catch(() => {
      if (!disposed) setLanguageModels({ models: [defaultModel], visionModels: [], live: false });
    });
    return () => { disposed = true; };
  }, [schoolEnabled, settingsOpen, assistantOpen, page, section, languageModels]);

  useEffect(() => window.esur.onDesktopAppearance(dark => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  }), []);
  useEffect(() => window.esur.onDeepProgress(event => {
    setDeepProgress(event);
  }), []);
  useEffect(() => {
    if (!assistantOpen || !info) return;
    void window.esur.deepWorkspace().then(res => {
      setDeepSdkVersion(res.sdkVersion);
    }).catch(() => undefined);
  }, [assistantOpen, info]);
  useEffect(() => window.esur.onXlsxLoad(event => {
    if (event.previewId !== activePreviewId.current) return;
    if (event.error) setError(event.error);
    setPreview(previous => previous && previous.id === event.previewId
      ? { ...previous, loading: !event.done, loadedRows: event.loaded }
      : previous);
    setData(previous => previous
      ? { ...previous, dataset: { ...previous.dataset, count: event.loaded, loading: !event.done } }
      : previous);
  }), []);
  useEffect(() => window.esur.onBatchProgress(event => {
    setBatchProgress(event.done ? null : event);
  }), []);

  useEffect(() => {
    const unsubscribe = window.esur.onTraining(state => {
      setTraining(state);
      if (state.status === "accepted") {
        void window.esur.info().then(setInfo).catch(err => setError(formatError(err)));
      }
    });
    const unsubscribeExplore = window.esur.onExplore(state => {
      setExploreStatus(state);
    });
    void window.esur.trainingStatus().then(setTraining).catch(err => setError(formatError(err)));
    void window.esur.exploreStatus().then(setExploreStatus).catch(err => setError(formatError(err)));
    return () => {
      unsubscribe();
      unsubscribeExplore();
    };
  }, []);

  useEffect(() => {
    if (page !== "models" || catalog || catalogError) return;
    void window.esur.reportCatalog().then(setCatalog).catch(err => setCatalogError(formatError(err)));
  }, [page, catalog, catalogError]);

  const hasInfo = !!info;
  useEffect(() => {
    if (page !== "models" || !hasInfo) return;
    let disposed = false;
    void Promise.all([window.esur.info(), window.esur.reportCatalog()]).then(([current, report]) => {
      if (!disposed) {
        setInfo(current);
        setCatalog(report);
      }
    }).catch(err => { if (!disposed) setError(formatError(err)); });
    return () => { disposed = true; };
  }, [page, hasInfo]);

  useEffect(() => {
    if (!target || target.page !== page) return;
    const node = document.getElementById(target.id);
    if (!node?.getClientRects().length) return;
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const burst = document.createElement("span");
    const visibility = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        burst.classList.add("is-visible");
        visibility.disconnect();
      }
    });
    burst.className = "location-burst";
    burst.setAttribute("aria-hidden", "true");
    if (!reducedMotion) {
      for (let index = 0; index < 8; index += 1) {
        const spark = document.createElement("span");
        spark.style.setProperty("--spark-angle", `${index * 45}deg`);
        burst.append(spark);
      }
      node.append(burst);
      visibility.observe(burst);
    }
    node.classList.add("highlighted");
    node.scrollIntoView({
      behavior: reducedMotion ? "instant" : "smooth",
      block: node.matches("button") ? "nearest" : "start",
    });
    const timer = window.setTimeout(() => setTarget(null), 4500);
    return () => {
      window.clearTimeout(timer);
      visibility.disconnect();
      node.classList.remove("highlighted");
      burst.remove();
    };
  }, [target, page, section, catalog]);

  const resetResult = useCallback(() => {
    ++predictRevision.current;
    setResult(null);
    setSchoolText("");
    setBatchExportNotice("");
  }, []);

  const resetAllPredictions = useCallback(() => {
    ++predictRevision.current;
    setResult(null);
    setBatchResult(null);
    setBatchRunning(false);
    setBatchProgress(null);
    setSchoolText("");
    setBatchExportNotice("");
  }, []);

  const refreshCompatibility = useCallback(async () => {
    const rev = ++compatRevision.current;
    try {
      const report = await window.esur.predictCheckCompatibility();
      if (rev === compatRevision.current) setCompatibility(report);
    } catch {
      if (rev === compatRevision.current) setCompatibility(null);
    }
  }, []);

  function showFile(opened: OpenedFile, reveal = false) {
    activePreviewId.current = opened.preview.id;
    setPreview(opened.preview);
    if (reveal || !opened.data) setPreviewOpen(true);
    resetAllPredictions();
    if (opened.preview.kind === "grid") setPredictMode("batch");
    if (opened.preview.kind === "grid") setData(opened.data ?? null);
    if (opened.data) {
      setPage("predict");
    }
    void window.esur.deepWorkspace().then(res => {
      setDeepSdkVersion(res.sdkVersion);
    }).catch(() => undefined);
  }

  async function loadDataset(message: string, task: () => Promise<OpenedFile | null>) {
    if (locked.current) return;
    const rev = ++importRevision.current;
    setBusy(message);
    setError("");
    try {
      const next = await task();
      if (rev !== importRevision.current) return;
      if (next) {
        showFile(next);
        setInfo(await window.esur.info());
      }
    } catch (failure) {
      if (rev === importRevision.current) setError(formatError(failure));
    } finally {
      if (rev === importRevision.current) setBusy("");
    }
  }
  const open = () => loadDataset("正在匯入資料", window.esur.open);
  const sample = () => loadDataset("正在準備人工範例", window.esur.sample);
  const drop = (file: File) => loadDataset("正在匯入資料", () => window.esur.drop(file));

  useEffect(() => {
    const unsubscribe = window.esur.onDesktopCommand(command => {
      switch (command) {
        case "open": void open(); break;
        case "sample": void sample(); break;
        case "assistant": setAssistantOpen(previous => !previous); break;
        default: setPage(command);
      }
    });
    function shortcut(event: KeyboardEvent) {
      if (!event.repeat && (event.ctrlKey || event.metaKey) && !event.altKey
          && !event.shiftKey && event.key.toLowerCase() === "o") {
        event.preventDefault();
        void open();
      }
    }
    window.addEventListener("keydown", shortcut);
    return () => {
      unsubscribe();
      window.removeEventListener("keydown", shortcut);
    };
  });

  const pickRow = (position: number) => perform("正在選取資料列", async () => {
    if (!data) return;
    if (data.row.position === position) return;
    const row = await window.esur.row(position);
    setData({ ...data, row });
    resetResult();
  });

  function showDecision(res: Result, rev: number) {
    if (rev !== predictRevision.current) return;
    setResult(res);
    const token = res.explanationToken;
    if (!token) return;
    void window.esur.predictExplanation(token).then(full => {
      if (rev === predictRevision.current) setResult(current =>
        current?.explanationToken === token ? full : current);
    }).catch(error => {
      if (rev !== predictRevision.current) return;
      setResult(current => current?.explanationToken === token ? { ...current, explanationToken: undefined } : current);
      setError("預測已完成，SHAP 解釋未完成。" + formatError(error));
    });
  }

  const predictManual = (fields: Record<string, string>) => perform("正在執行本機預測", async () => {
    resetResult();
    const rev = predictRevision.current;
    const res = await window.esur.predictManual(fields, { standalone: true, deferShap: true });
    showDecision(res, rev);
  });
  const predictBatch = async () => {
    if (locked.current || batchRunning) return;
    resetResult();
    const rev = predictRevision.current;
    const activeAtStart = info?.activeModel ?? "";
    setError("");
    setBatchRunning(true);
    setBatchProgress(null);
    try {
      const jobId = `batch-${rev}-${Date.now()}`;
      const res = await window.esur.predictBatch(jobId);
      if (rev === predictRevision.current && (!activeAtStart || res.modelId === activeAtStart)) {
        setBatchResult(res);
      }
    } catch (failure) {
      if (rev === predictRevision.current) setError(formatError(failure));
    } finally {
      if (rev === predictRevision.current) {
        setBatchRunning(false);
        setBatchProgress(null);
      }
    }
  };
  const cancelBatch = async () => {
    ++predictRevision.current;
    setBatchRunning(false);
    setBatchProgress(null);
    try {
      await window.esur.predictBatchCancel();
    } catch {
      // Ignore cancel errors if job already completed
    }
  };
  const exportBatch = () => perform("正在匯出預測結果", async () => {
    const saved = await window.esur.exportBatchPrediction();
    if (saved) setBatchExportNotice(`已匯出 ${saved.rows.toLocaleString()} 筆預測結果至：${saved.path}`);
  });
  const inspectBatchRow = (row: BatchPredictionRow) => {
    if (!batchResult) return;
    if (batchResult.supportsShap) {
      const rev = ++predictRevision.current;
      void perform("正在計算單筆 SHAP 解釋", async () => {
        setSchoolText("");
        const res = await window.esur.predict(row.position, true);
        showDecision(res, rev);
      });
      return;
    }
    ++predictRevision.current;
    setSchoolText("");
    setResult({
      position: row.position,
      rowId: row.rowId ?? row.position,
      model: batchResult.model,
      modelId: batchResult.modelId,
      modelVersion: batchResult.modelVersion,
      score: row.score,
      scoreType: row.scoreType,
      scoreTypeLabel: row.scoreTypeLabel,
      threshold: row.threshold !== undefined ? row.threshold : batchResult.threshold,
      prediction: row.prediction,
      label: row.label,
      positive: row.positive,
      route: row.route,
      routeLabel: row.routeLabel,
      decisionMethod: row.decisionMethod,
      decisionReason: row.decisionReason,
      finalStage: row.finalStage,
      selectedEngines: row.selectedEngines,
      stages: row.stages,
      warnings: row.warnings,
      sourceLabel: `第 ${row.position} 筆`,
      decision: row.decision,
    });
  };

  const pickModel = (id: string, goToPrediction = false) => perform("正在選用模型", async () => {
    if (batchRunning) {
      await window.esur.predictBatchCancel().catch(() => undefined);
    }
    resetAllPredictions();
    await window.esur.model(id);
    setInfo(await window.esur.info());
    if (goToPrediction) setPage("predict");
  });
  const checkModelEnv = (id: string) => perform("正在檢查模型環境", async () => {
    const checked = await window.esur.modelCheckEnv(id);
    setInfo(await window.esur.info());
    if (!checked.usable && checked.statusDetail) {
      setError(`${checked.statusLabel}：${checked.statusDetail}`);
    }
  });
  const unloadModel = (id: string) => perform("正在卸載模型資源", async () => {
    if (info?.activeModel === id) resetAllPredictions();
    await window.esur.modelUnload(id);
    setInfo(await window.esur.info());
  });
  const setModelContext = (id: string, clear = false) => perform(clear ? "正在清除推論上下文綁定" : "正在綁定推論上下文", async () => {
    const updated = await window.esur.modelSetContext(id, clear);
    if (updated) {
      setInfo(await window.esur.info());
      resetAllPredictions();
      if (updated.usable === false && updated.statusDetail) {
        setError(`${updated.statusLabel ?? "上下文驗證未通過"}：${updated.statusDetail}`);
      }
    }
  });
  const exportModel = (id: string, name: string) => perform("正在封裝模型與驗證檔案", async () => {
    setModelNotice("");
    const saved = await window.esur.exportModel(id, name);
    if (saved) setModelNotice(`已匯出模型至 ${saved.path}（不含推論上下文）`);
  });
  const importModel = (goToPrediction = false, folder = false) => perform("正在核對模型套件", async () => {
    setModelNotice("");
    const current = await window.esur.importModel(folder);
    if (current && "matches" in current) {
      setArchive({preview:current, predict:goToPrediction});
      return;
    }
    if (current) {
      setModelNotice("已匯入模型套件。可在本機模型中查看詳細資訊。");
      setInfo(current);
      resetAllPredictions();
      setCatalog(await window.esur.reportCatalog());
      if (goToPrediction) setPage("predict");
    }
  });
  const reloadWorkspaceModels = () => perform("正在更新工作區模型", async () => {
    const current = await window.esur.info();
    setInfo(current);
    setCatalog(await window.esur.reportCatalog());
  });
  const deleteModel = (id: string) => perform("正在刪除本機模型", async () => {
    const updated = await window.esur.deleteModel(id);
    if (!updated) return;
    setInfo(updated);
    resetAllPredictions();
    setCatalog(await window.esur.reportCatalog());
    if (id.startsWith("autonomous-")) {
      setGoalRefresh(previous => previous + 1);
      if (selectedGoal === id) setSelectedGoal("");
    }
  });
  const askSchool = () => perform("正在取得校內 AI 解釋", async () => {
    setSchoolText((await window.esur.schoolExplanation()).text);
  });
  const guide = (id: string, destination: Page = "predict") => {
    setPage(destination, sectionForTargets([id]));
    setTarget({ id, page: destination });
  };

  function chooseTraining(task: () => Promise<TrainingSource | null>) {
    return perform("正在準備開發資料", async () => {
      const file = await task();
      if (!file) return;
      setSource(file);
      setPreparedMapping(file.schema?.mapping);
      setInspection(null);
      setPreparedFeatures([]);
      return file;
    });
  }
  async function inspectTraining() {
    setInspection(null);
    const checked = await window.esur.trainingInspect(preparedMapping);
    setInspection(checked);
    setPreparedFeatures(checked.preparedFeatures ?? []);
    return checked;
  }

  async function stopLegacyTraining() {
    const before = await window.esur.trainingStatus();
    if (before.status === "cancelling") return { text: "正在安全停止，等待目前的作業結束。", ok: true, cancelled: false };
    if (before.status !== "running") return { text: "工作台目前沒有正在執行的訓練。", ok: false, cancelled: false };
    const updated = await window.esur.trainingCancel();
    setTraining(updated);
    if (updated.status === "cancelling" || updated.status === "cancelled") return { text: updated.message, ok: true, cancelled: false };
    if (updated.status === "running" && updated.id === before.id) return { text: "已取消停止要求，訓練繼續執行。", ok: false, cancelled: true };
    return { text: "確認時原本的訓練已結束。", ok: false, cancelled: false };
  }

  const trainingActive = training?.status === "running" || training?.status === "cancelling";
  const exploreActive = exploreStatus?.phase === "running" || exploreStatus?.phase === "pausing";

  function stageAttachment(next: AssistantAttachment | null) {
    ++attachmentRevision.current;
    setImageModel("");
    setAttachment(next);
    setAttachmentError("");
  }

  async function chooseAttachment() {
    const picked = await perform("正在選擇對話附件", window.esur.pickAssistantAttachment);
    if (picked) stageAttachment(picked);
  }

  function pasteImage(file: File) {
    if (locked.current) return;
    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type) || file.size > MAX_ASSISTANT_IMAGE_BYTES) {
      setAttachmentError("圖片請使用 8 MB 以下的 PNG、JPG 或 WebP。");
      return;
    }
    const revision = ++attachmentRevision.current;
    const reader = new FileReader();
    reader.onload = () => {
      if (revision === attachmentRevision.current && typeof reader.result === "string") {
        stageAttachment({ kind: "image", name: "貼上的圖片", url: reader.result });
      }
    };
    reader.onerror = () => {
      if (revision === attachmentRevision.current) setAttachmentError("無法讀取剪貼簿圖片。");
    };
    reader.readAsDataURL(file);
  }

  function lastReplyIndex() {
    let index = messages.length - 1;
    while (index >= 0 && !messages[index].model) index -= 1;
    return index;
  }

  async function saveReply(index: number) {
    const content = document.getElementById(`reply-${index}`)?.querySelector(".assistant-markdown");
    if (!content) throw new Error("目前沒有可匯出的助理回覆。");
    const copy = content.cloneNode(true) as HTMLElement;
    copy.querySelectorAll("details").forEach(details => { details.open = true; });
    const name = await window.esur.exportReplyPdf(copy.outerHTML);
    const text = name ? `已儲存 PDF：${name}` : "已取消 PDF 匯出。";
    await appendMessage({ role: "assistant", text });
    return !!name;
  }

  async function exportReply(index: number) {
    await perform("正在匯出 PDF", async () => {
      try {
        await saveReply(index);
      } catch (failure) {
        await appendMessage({ role: "assistant", text: formatError(failure) });
      }
    });
  }

  async function openDeepArtifact(ref: string) {
    await perform("正在開啟 PDF 報告", async () => {
      const opened = await window.esur.deepOpenArtifact(ref);
      showFile(opened, true);
    });
  }

  async function saveDeepArtifact(ref: string) {
    await perform("正在另存 PDF 報告", async () => {
      const savedName = await window.esur.deepSaveArtifact(ref);
      if (savedName) {
        await appendMessage({ role: "assistant", text: `已另存 PDF 報告：${savedName}` });
      }
    });
  }

  async function retryDeepExport(checkRef: string) {
    await perform("正在重新匯出 PDF 報告", async () => {
      try {
        const res = await window.esur.deepRetryExport(checkRef);
        await appendMessage({
          role: "assistant",
          text: `已使用保留的健檢結果 \`${checkRef}\` 重新匯出 PDF 報告（產物代號 \`${res.artifact.ref}\`）。`,
          model: requestModel,
          engine: "deepagents",
          artifacts: [res.artifact],
          retainedCheckRef: checkRef,
        });
      } catch (failure) {
        await appendMessage({
          role: "assistant",
          text: `PDF 重新匯出失敗：${formatError(failure)}（健檢結果 \`${checkRef}\` 仍已保留）`,
          engine: "deepagents",
          retainedCheckRef: checkRef,
          lastErrorCode: "PDF_EXPORT_FAILED",
        });
      }
    });
  }

  function startDeepExploration(draft: DeepExplorationDraft) {
    return perform("等待 AI 自主訓練確認", async () => {
      const res = await window.esur.deepStartExploration(draft.draftRef);
      setExploreStatus(res.status);
      await appendMessage({
        role: "assistant", engine: "deepagents",
        text: res.started ? "已啟動背景探索。點下方可查看進度。" : "已取消啟動，草案仍可使用。",
        explorationStatus: res.started ? {
          job_id: res.status.id, phase: res.status.phase, seed: res.status.seed,
          resumable: res.status.resumable, used: res.status.budgetUsed, budget: res.status,
        } : null,
      });
    });
  }

  function controlDeepExploration(jobId: string, action: "pause" | "resume") {
    return perform(action === "pause" ? "正在要求暫停探索" : "等待續跑確認", async () => {
      setExploreStatus(await window.esur.deepControlExploration(jobId, action));
    });
  }

  const localRequest = useCallback((text: string, file: AssistantAttachment | null) => {
    if (localFileInput(text)) return true;
    if (file?.kind === "file") {
      return !text || !schoolEnabled || !/\.(csv|xlsx)$/i.test(file.name);
    }
    return !file && !schoolEnabled && pdfCommand.test(text);
  }, [schoolEnabled]);

  async function sendCommand(rawCommand: string) {
    const text = rawCommand.trim();
    const localPath = localFileInput(text);
    if (locked.current || !conversation || (!text && !attachment)) return;
    const file = attachment?.kind === "file" ? attachment : null;
    if (localRequest(text, attachment)) {
      if (!attachment && !localPath) {
        const index = lastReplyIndex();
        void appendMessage({ role: "user", text });
        await exportReply(index);
        return;
      }
      await perform("正在開啟本機檔案", async () => {
        await appendMessage({ role: "user", text: "開啟本機檔案", attachment: file?.name });
        const rev = ++importRevision.current;
        const opened = file ? await window.esur.openAssistantAttachment(file.token) : await window.esur.openLocalPath(localPath!);
        if (rev !== importRevision.current || !opened) return;
        showFile(opened, true);
        if (file) stageAttachment(null);
        await appendMessage({ role: "assistant", text: "已在右側開啟本機預覽。" });
      });
      return;
    }
    if (!info || !requestModel || !(schoolEnabled || connectedModel && !attachment)) return;
    const revision = ++chatRevision.current;
    let currentPage = page;
    let currentData = data;
    setChatRunning(true);
    try {
      await perform("AI 助理正在處理", async () => {
        try {
          await appendMessage({ role: "user", text: text || "請檢查附加檔案", attachment: attachment?.name });
          if (revision !== chatRevision.current) return;
          if (connectedModel) {
            const answer = await window.esur.connectedModelChat(text);
            if (revision === chatRevision.current) await appendMessage({ role: "assistant", text: answer.reply, model: answer.model });
            return;
          }
          if (attachment?.kind === "image") {
            const answer = await window.esur.assistantImage(text, requestModel, attachment.url);
            if (revision !== chatRevision.current) return;
            stageAttachment(null);
            await appendMessage({ role: "assistant", text: answer.reply, model: requestModel });
            return;
          }

          let reply = await window.esur.deepSend(text, requestModel, file?.token, currentPage, conversation);
          if (file && revision === chatRevision.current) stageAttachment(null);
          while (revision === chatRevision.current && "action" in reply) {
            const { action, actionId } = reply;
            const pointing = pointerTarget(action);
            if (pointing) {
              if (pointing.page) {
                currentPage = pointing.page;
                setPage(currentPage, sectionForTargets(pointing.ids));
              }
              setPointerIds(pointing.ids);
              await new Promise(resolve => window.setTimeout(resolve, 220));
              if (revision !== chatRevision.current) return;
            }
            let ok = true;
            let cancelled = false;
            try {
              switch (action.name) {
                case "start_iteration":
                case "resume_iteration":
                  ok = false;
                  await appendMessage({ role: "assistant", text: "請到「訓練方案 → AI 自主訓練」建立訓練。" });
                  break;
                case "stop_training": {
                  const receipt = await stopLegacyTraining();
                  ok = receipt.ok;
                  cancelled = receipt.cancelled;
                  await appendMessage({ role: "assistant", text: receipt.text });
                  break;
                }
                case "navigate":
                  currentPage = action.page;
                  setPage(currentPage);
                  break;
                case "open_data":
                case "open_workspace_file": {
                  const opened = action.name === "open_data"
                    ? await window.esur.assistantOpenData(action.folder, action.child)
                    : await window.esur.deepOpenTable(action.file_ref);
                  if (!opened) { cancelled = true; break; }
                  showFile(opened, action.name === "open_workspace_file");
                  if (opened.data) {
                    currentData = opened.data;
                    currentPage = "predict";
                  }
                  break;
                }
                case "load_sample": {
                  const example = await window.esur.sample();
                  showFile(example);
                  setInfo(await window.esur.info());
                  currentData = example.data;
                  currentPage = "predict";
                  break;
                }
                case "select_row":
                  if (!currentData) throw new Error("請先匯入預測資料。");
                  currentData = { ...currentData, row: await window.esur.row(action.position) };
                  setData(currentData);
                  resetResult();
                  break;
                case "predict":
                  if (!currentData) throw new Error("請先匯入預測資料。");
                  setSchoolText("");
                  setResult(null);
                  { const rev = ++predictRevision.current; showDecision(await window.esur.predict(currentData.row.position, true), rev); }
                  currentPage = "predict";
                  setPredictMode("batch");
                  setPage(currentPage);
                  break;
                case "highlight":
                  currentPage = guidePage(action.target);
                  guide(action.target, currentPage);
                  break;
                case "select_preset":
                  if (trainingActive) throw new Error("請待目前訓練完成後再切換特徵方案。");
                  currentPage = "train";
                  setPage(currentPage, "manual");
                  break;
                case "compare_models":
                  currentPage = "models";
                  guide("ranking", currentPage);
                  break;
                case "inspect_training":
                  if (!source) throw new Error("請先在手動訓練頁選擇開發資料。");
                  await inspectTraining();
                  currentPage = "train";
                  setPage(currentPage, "manual");
                  break;
                case "export_last_reply": {
                  const index = lastReplyIndex();
                  if (index < 0) throw new Error("目前還沒有可以匯出的助理回覆。");
                  cancelled = !await saveReply(index);
                  break;
                }
                case "start_generic_training": {
                  const job = await window.esur.autonomousStart(action.draft_ref, conversation);
                  cancelled = !job;
                  if (job) {
                    currentPage = "train";
                    setSelectedGoal(job.id);
                    setShowGoalWizard(false);
                    setPage("train", "ai");
                    await appendMessage({ role: "assistant", text: `已啟動自主訓練 ${job.id}。可以在「AI 自主訓練」查進度。` });
                  }
                  break;
                }
                case "control_generic_training":
                  cancelled = !await window.esur.autonomousControl(action.run_id, action.operation, conversation);
                  if (!cancelled) setGoalRefresh(previous => previous + 1);
                  break;
                case "run_workspace_analysis": {
                  const analysisResult = await window.esur.runWorkspaceAnalysis(action.files, action.code);
                  cancelled = analysisResult === null;
                  ok = analysisResult?.ok ?? false;
                  if (analysisResult) {
                    setLocalAnalysis(analysisResult);
                    currentPage = "train";
                    setPage(currentPage, "ai");
                  }
                  break;
                }
                case "open_generic_training_bundle":
                  await window.esur.autonomousOpenBundle(action.run_id);
                  break;
              }
            } catch (err) {
              ok = false;
              if (revision === chatRevision.current) {
                await appendMessage({ role: "assistant", text: formatError(err) });
              }
            }
            if (revision !== chatRevision.current) return;
            reply = await window.esur.deepResume(actionId, { ok: ok && !cancelled, page: currentPage, cancelled }, conversation);
          }
          if (revision !== chatRevision.current || "action" in reply) return;
          setDeepSdkVersion(reply.sdkVersion);
          await appendMessage({
            role: "assistant", text: [...reply.localReplies, reply.reply].join("\n\n"),
            model: reply.localReplies.length ? "本機結果" : reply.model,
            toolSteps: reply.toolSteps, artifacts: reply.artifacts,
            explorationDrafts: reply.explorationDrafts, explorationStatus: reply.explorationStatus,
            lastErrorCode: reply.lastErrorCode, retainedCheckRef: reply.retainedCheckRef, sources: reply.sources,
          }, reply.continuationToken);
        } catch (failure) {
          if (revision === chatRevision.current) {
            await appendMessage({ role: "assistant", text: formatError(failure) });
          }
        }
      });
    } finally {
      setChatRunning(false);
      setDeepProgress(null);
    }
  }

  const disabled = !!busy || !info;
  const model = info?.models.find(item => item.id === info.activeModel);
  const showRankings = section === "rank" || section === "seeds" || section === "pairs";
  const trainingSection = section === "ai" ? "ai" : "manual";
  const currentTrainingGroup = trainingGroup(trainingSection);
  const hasPredictionTable = preview?.kind === "grid" && /\.(csv|xlsx)$/i.test(preview.name);
  const activeModelId = info?.activeModel ?? "";
  const previewId = preview?.id ?? "";
  const previewLoading = !!preview?.loading;
  useEffect(() => {
    if (!activeModelId || !(hasPredictionTable || data) || previewLoading) {
      setCompatibility(null);
      return;
    }
    void refreshCompatibility();
  }, [activeModelId, previewId, hasPredictionTable, data, previewLoading, refreshCompatibility]);
  const showPreview = previewOpen && !!preview;
  const showAssistant = assistantOpen;
  const movePane = (pane: Pane, width: number) => setPaneWidths(previous => ({ ...previous, [pane]: width }));
  const savePane = (pane: Pane, width: number) => {
    void updatePreferences({ widths: { ...paneWidths, [pane]: width } }).catch(() => setError("無法儲存欄寬。"));
  };
  const paneStyle = {
    ...Object.fromEntries(Object.entries(paneWidths).map(([pane, width]) => [`--drag-${pane}`, `${width}px`])),
    "--chat-font-size": `${preferences.chatFont}px`,
  } as CSSProperties;

  return (
    <div className={`shell${showAssistant ? " with-assistant" : ""}${showPreview ? " with-preview" : ""}${mica ? " with-mica" : ""}`}
      style={paneStyle} onDragOver={event => event.preventDefault()} onDrop={event => {
        event.preventDefault();
        if (info && !locked.current && event.dataTransfer.files.length === 1) void drop(event.dataTransfer.files[0]);
      }}>
      <div className="desktop-titlebar">
        <nav aria-label="應用程式選單">
          {(Object.keys(menuNames) as DesktopMenu[]).map(menu => <button key={menu} type="button" id={`desktop-menu-${menu}`}
            aria-haspopup="menu" aria-expanded={openMenu === menu}
            onClick={async event => {
              const { left, bottom } = event.currentTarget.getBoundingClientRect();
              setOpenMenu(menu);
              try {
                await window.esur.showDesktopMenu(menu, left, bottom);
              } catch (failure) {
                setError(formatError(failure));
              } finally {
                setOpenMenu(null);
              }
            }}>{menuNames[menu]}</button>)}
        </nav>
      </div>
      <aside className="sidebar" aria-label="左側工作欄">
        <div className="brand">
          <Activity size={20} strokeWidth={2.1} />
          <strong>ESUR</strong>
        </div>
        <nav aria-label="主要導覽" className="primary-nav">
          {(Object.keys(pages) as Page[]).map(key => {
            const { icon: Icon, label } = pages[key];
            const children = key === "predict" ? []
              : key === "train" ? trainingNavigation.map(({ entry, label: navLabel }) => [entry, navLabel] as const)
                : workspaceSections[key].filter(([child]) => !["seeds", "pairs"].includes(child));
            const hasChildren = children.length > 0;
            const expanded = hasChildren && expandedNav[key];
            const groupId = `nav-${key}-children`;
            const ToggleIcon = expanded ? ChevronDown : ChevronRight;
            return <div className="nav-group" key={key}>
              <button type="button" className="nav-parent" id={`nav-${key}`} data-current={!settingsOpen && page === key}
                title={hasChildren ? `${expanded ? "收合" : "展開"}${label}子項` : label}
                aria-expanded={hasChildren ? expanded : undefined}
                aria-controls={hasChildren ? groupId : undefined}
                onClick={() => {
                  if (!hasChildren || settingsOpen || page !== key) setPage(key);
                  else setExpandedNav(previous => ({ ...previous, [key]: !previous[key] }));
                }}>
                <Icon size={18} aria-hidden="true" /><span>{label}</span>
                {hasChildren && <ToggleIcon className="nav-chevron" size={14} aria-hidden="true" />}
              </button>
              {hasChildren && <div id={groupId} className="nav-children" role="group" aria-label={`${label}子項`} hidden={!expanded}>
                {children.map(([child, title]) => <button key={child} type="button"
                  aria-current={!settingsOpen && page === key && (key === "train" ? currentTrainingGroup?.entry === child : section === child) ? "page" : undefined}
                  onClick={() => setPage(key, child)}><span>{title}</span>
                  {child === "ai" && trainingActive && <i className="live-dot" aria-hidden="true" />}
                </button>)}
              </div>}
            </div>;
          })}
        </nav>
        {preview && <div className="recent">
          <h2>目前資料</h2>
          <div className="recent-entry" data-open={showPreview}>
            <button type="button" ref={datasetButton} aria-expanded={showPreview}
              aria-controls={showPreview ? "dataset-preview" : undefined}
              title={`${preview.name}｜雙擊開啟資料預覽`}
              onClick={event => { if (event.detail === 0) setPreviewOpen(true); }}
              onDoubleClick={() => setPreviewOpen(true)}>
              <Database size={16} /><span>{preview.name}</span>
            </button>
            <button type="button" className="icon-button" aria-label="開啟資料預覽" title="開啟資料預覽"
              aria-expanded={showPreview} aria-controls={showPreview ? "dataset-preview" : undefined}
              onClick={() => setPreviewOpen(true)}><PanelRightOpen size={15} /></button>
          </div>
        </div>}
        <button className="assistant-toggle" type="button" ref={assistantToggle} aria-expanded={showAssistant}
          aria-controls={showAssistant ? "assistant-panel" : undefined}
          onClick={() => setAssistantOpen(!showAssistant)}><Bot size={16} /> 操作助理</button>
        <ConversationList items={conversationItems} active={conversation} disabled={disabled || chatRunning || !conversation}
          onNew={() => { void switchConversation(window.esur.conversationCreate); }}
          onOpen={id => {
            if (id === conversation) setAssistantOpen(true);
            else void switchConversation(() => window.esur.conversationOpen(id));
          }}
          onRename={renameConversation}
          onDelete={id => { void switchConversation(() => window.esur.conversationDelete(id)); }} />
        {conversationError && <p className="conversation-notice" role="status">{conversationError}</p>}
        {!conversation && conversationError && <button type="button" disabled={disabled}
          onClick={() => { setConversationError(""); void switchConversation(window.esur.conversationRestore); }}>重試讀取對話</button>}
        <button className="settings-entry" type="button" aria-current={settingsOpen ? "page" : undefined}
          onClick={() => { setSettingsOpen(!settingsOpen); if (workspace.current) workspace.current.scrollTop = 0; }}>
          <Settings size={17} /> 設定
        </button>
      </aside>
      {showAssistant && <AssistantPane
        ready={!!info && !!modelConnection}
        schoolEnabled={schoolEnabled}
        connectedModel={connectedModel}
        modelConnection={modelConnection}
        deepSdkVersion={deepSdkVersion}
        deepProgress={deepProgress}
        conversation={conversation}
        busy={busy}
        disabled={disabled}
        chatRunning={chatRunning}
        result={result}
        schoolText={schoolText}
        messages={messages}
        exploreStatus={exploreStatus}
        attachment={attachment}
        attachmentError={attachmentError}
        hasImage={hasImage}
        availableModels={availableModels}
        requestModel={requestModel}
        languageModels={languageModels}
        prefill={prefill}
        isLocalRequest={localRequest}
        onClose={() => {
          setAssistantOpen(false);
          assistantToggle.current?.focus();
        }}
        onOpenLocalGuide={openLocalGuide}
        onOpenGoal={id => {
          setSelectedGoal(id);
          setGoalJump(previous => previous + 1);
          setShowGoalWizard(false);
          setPage("train", "ai");
        }}
        onAskSchool={askSchool}
        onExportReply={index => { void exportReply(index); }}
        onStartExploration={draft => { void startDeepExploration(draft); }}
        onViewExplore={() => setPage("train", "ai")}
        onControlExploration={(jobId, action) => { void controlDeepExploration(jobId, action); }}
        onOpenArtifact={ref => { void openDeepArtifact(ref); }}
        onSaveArtifact={ref => { void saveDeepArtifact(ref); }}
        onRetryExport={checkRef => { void retryDeepExport(checkRef); }}
        onClearAttachment={() => stageAttachment(null)}
        onChooseAttachment={() => { void chooseAttachment(); }}
        onPasteImage={pasteImage}
        onSelectModel={next => hasImage ? setImageModel(next) : setLanguageModel(next)}
        onSend={sendCommand}
        onStop={() => {
          ++chatRevision.current;
          setPointerIds(null);
          void window.esur.deepCancel().catch(() => undefined);
          void appendMessage({ role: "assistant", text: "已停止後續助理操作。" });
        }}
      />}
      <div className="workspace-frame">
        <main ref={workspace} className="workspace" aria-busy={!!busy}>
          {settingsOpen && <SettingsPanel value={preferences} change={updatePreferences} models={languageModels}
            school={schoolEnabled} schoolAvailable={!!info?.schoolConfigured} onModels={setLanguageModels}
            connection={modelConnection ?? schoolConnection} connectionBusy={disabled || !modelConnection}
            onConnection={setModelConnection}
            predictionModel={model} defaultPrediction={info?.models.find(item => item.id === info.defaultModel)?.name}
            onPrediction={() => setPage("models", "installed")} onInstalled={() => setPage("models", "installed")}
            onManage={() => document.querySelector<HTMLInputElement>('[aria-label="搜尋對話標題"]')?.focus()} />}
          <div className="content" hidden={settingsOpen}>
            <div className="page-heading">
              <h1>{pages[page].label}</h1>
              {preview && <button className="icon-button" type="button" aria-expanded={showPreview}
                aria-label={showPreview ? "收合右側預覽" : "顯示右側預覽"}
                title={showPreview ? "收合右側預覽" : "顯示右側預覽"}
                onClick={() => setPreviewOpen(!showPreview)}>{showPreview ? <PanelRightClose size={17} /> : <PanelRightOpen size={17} />}</button>}
            </div>
            {error && <div className="error-banner" role="alert">
              <span>{error}</span>
              {!info && <button onClick={() => void loadInfo()} disabled={!!busy}>重試連線</button>}
              <button className="icon-button" aria-label="關閉錯誤" onClick={() => setError("")}><X size={16} /></button>
            </div>}
            {!info && !error && <div className="panel boot"><LoaderCircle className="spinner" size={20} /> 正在載入本機模型</div>}
            {page === "predict" && info && <>
              {!info.models.some(item => !item.demo) && !model &&
                <section className="panel" aria-label="開始使用 ESUR">
                  <h2>先準備一個模型</h2>
                  <div className="training-actions">
                    <button type="button" className="primary" disabled={disabled} onClick={() => setPage("train", "manual")}>手動訓練</button>
                    <button type="button" disabled={disabled} onClick={() => setPage("train", "ai")}>AI 自主訓練</button>
                    <button type="button" disabled={disabled} onClick={() => void importModel(true)}>匯入模型 (.esurmodel)</button>
                    <button type="button" disabled={disabled} onClick={() => void importModel(true, true)}>匯入資料夾</button>
                  </div>
                </section>}
              <section className="model-picker">
                <label htmlFor="active-model">預測模型</label>
                <select id="active-model" value={info.activeModel} onChange={event => void pickModel(event.target.value)} disabled={disabled}>
                  {!info.activeModel && <option value="" disabled>{info.models.length ? "請選擇模型" : "尚無模型"}</option>}
                  {info.models.map(item => (
                    <option key={item.id} value={item.id} disabled={item.usable === false}>
                      {item.name}{item.usable === false ? `（${item.statusLabel ?? "不可用"}）` : ""}
                    </option>
                  ))}
                </select>
                {model && model.usable !== false && model.inferenceStructure?.kind !== "visual_flow_v1" &&
                  <button disabled={disabled || batchRunning} title="預先載入目前模型，減少第一次預測等待"
                    onClick={() => void perform("正在預熱目前模型", async () => {
                      await window.esur.modelWarm(model.id);
                      setInfo(await window.esur.info());
                    })}>{model.loaded ? "已載入" : "預熱模型"}</button>}
                {model && (
                  <span className="dimension">
                    {model.features} 個特徵 · {model.capabilities?.multipleThresholds
                      ? "多組門檻"
                      : model.threshold !== null
                        ? `門檻 ${model.threshold.toFixed(5)}`
                        : "無固定門檻"}
                    {model.sourceLabel ? ` · ${model.sourceLabel}` : ""}
                  </span>
                )}
              </section>
              <PredictionWorkspace
                info={info}
                model={model}
                mode={predictMode}
                onModeChange={mode => { if (mode !== predictMode) resetResult(); setPredictMode(mode); }}
                preview={preview}
                data={data}
                hasTable={hasPredictionTable || !!data}
                disabled={disabled}
                compatibility={compatibility}
                batchRunning={batchRunning}
                batchProgress={batchProgress}
                result={result}
                batchResult={batchResult}
                batchExportNotice={batchExportNotice}
                onOpenFile={() => void open()}
                onDropFile={file => void drop(file)}
                onOpenPreview={() => setPreviewOpen(true)}
                onPredictManual={fields => void predictManual(fields)}
                onPredictBatch={() => void predictBatch()}
                onCancelBatch={() => void cancelBatch()}
                onExportBatch={() => void exportBatch()}
                onInspectBatchRow={inspectBatchRow}
              />
            </>}
            {page === "models" && info && section === "flow" && <FlowEditor models={info.models} disabled={disabled}
              predict={id => void pickModel(id, true)}
              submit={(graph, save) => perform(save ? "正在封裝流程與子模型" : "正在驗證推論流程", async () => {
                const summary = await window.esur.composeFlow(graph, save);
                if (save) setInfo(await window.esur.info());
                return summary;
              })}/>}
            {archive && <ArchiveDialog preview={archive.preview} close={()=>setArchive(undefined)} confirm={()=>{
              setArchive(undefined);
              void perform("正在安裝已驗證的模型",async()=>{
                const current = await window.esur.confirmArchive(archive.preview.token);
                setInfo(current);
                resetAllPredictions();
                setModelNotice("已匯入模型套件。可在本機模型中查看詳細資訊。");
                setCatalog(await window.esur.reportCatalog());
                if (archive.predict) setPage("predict");
              });
            }}/>}
            {page === "models" && info && section === "thresholds" &&
              <ThresholdPanel models={info.models} active={info.activeModel} disabled={disabled}
                refresh={async()=>setInfo(await window.esur.info())} predict={()=>setPage("models","installed")}/>}
            {page === "models" && info && section !== "flow" && section !== "thresholds" && <>
              <div className="training-actions">
                <button disabled={disabled} onClick={reloadWorkspaceModels}>重新整理工作區模型</button>
                <button disabled={disabled} onClick={() => void importModel()}>匯入模型 (.esurmodel)</button>
                <button disabled={disabled} onClick={() => void importModel(false, true)}>匯入資料夾</button>
              </div>
              {modelNotice && <p className="batch-notice" role="status">{modelNotice}</p>}
              <div hidden={section !== "installed"}><Models models={info.models} current={info.activeModel} choose={pickModel}
                remove={deleteModel} onPredict={() => setPage("predict")} onExport={exportModel}
                onCheckEnv={checkModelEnv} onUnload={unloadModel} onSetContext={setModelContext} disabled={disabled} /></div>
              <div hidden={!showRankings}>{catalog ? (catalog.rows.length
                ? <Rankings catalog={catalog} view={showRankings ? section : "rank"} />
                : <p className="muted">尚無評估結果。</p>)
                : catalogError ? <div className="panel">{catalogError} <button onClick={() => setCatalogError("")}>重試讀取</button></div>
                : <div className="panel boot"><LoaderCircle className="spinner" size={18} /> 正在讀取彙總報告</div>}</div>
            </>}
            {page === "train" && info && <>
              <div hidden={trainingSection !== "manual"}>
                <ManualTrainingPanel
                  disabled={disabled}
                  onPreviewOpened={nextPreview => {
                    activePreviewId.current = nextPreview.id;
                    setPreview(nextPreview);
                    setPreviewOpen(true);
                  }}
                  onModelSaved={(nextInfo, _modelId, goToPredict) => {
                    setInfo(nextInfo);
                    resetAllPredictions();
                    if (goToPredict) setPage("predict");
                  }}
                />
              </div>
              {trainingSection === "ai" && <>
                {showGoalWizard ? (
                  <GoalWizard key={goalBranch?.id ?? "new-goal"}
                    source={source} mapping={preparedMapping} excluded={(inspection?.preparedFeatures ?? []).filter(name => !preparedFeatures.includes(name))}
                    prechecked={!!inspection?.ok}
                    branch={goalBranch} school={schoolEnabled} defaults={preferences.training}
                    onPick={async () => await chooseTraining(() => window.esur.trainingChoose("prepared")) ?? null}
                    onClose={() => setShowGoalWizard(false)} onStarted={id => {
                      setSelectedGoal(id);
                      setShowGoalWizard(false);
                      setGoalRefresh(previous => previous + 1);
                      setGoalJump(previous => previous + 1);
                    }} />
                ) : (
                  <section className="panel ai-header-panel" aria-label="建立 AI 自主訓練">
                    <div className="section-head">
                      <h2>AI 自主訓練</h2>
                      <div className="training-actions">
                        <button className="primary" type="button" onClick={() => {
                          setGoalBranch(null);
                          setShowGoalWizard(true);
                        }}>建立新任務</button>
                        {schoolEnabled && <button type="button" onClick={() => {
                          setAssistantOpen(true);
                          setCommandText("用這份訓練資料建立目標。先核對結果欄、分組欄、目標指標與預算。");
                        }}>用 AI 助理建立任務</button>}
                      </div>
                    </div>
                  </section>
                )}
                <GoalPanel key={goalJump}
                  selected={selectedGoal} select={setSelectedGoal} refreshToken={goalRefresh}
                  onPredict={id => pickModel(id, true)}
                  onBranch={id => perform("正在開啟實驗分支", async () => {
                    setGoalBranch(await window.esur.autonomousBranch(id));
                    setShowGoalWizard(true);
                  })} />
                {localAnalysis && (
                  <OperationsPanel analysis={localAnalysis} setAnalysis={setLocalAnalysis}
                    openFile={async ref => { showFile(await window.esur.deepOpenTable(ref), true); }}
                    openReport={async ref => { showFile(await window.esur.deepOpenArtifact(ref), true); }} />
                )}
              </>}
            </>}
          </div>
        </main>

        <footer className="statusbar">
          <span><span className={`live-dot ${info ? "" : "inactive"}`} />{info ? "本機 Python 就緒" : "本機 Python"}</span>
          <span className="status-model" title={model?.name}>{model?.name ?? "—"}</span>
          {data && <span>{data.dataset.count.toLocaleString()} 筆</span>}
          <span className="footer-right" role="status">{busy ? <><LoaderCircle size={14} className="spinner" /> {busy}</>
            : trainingActive ? `訓練中 · ${training?.completed ?? 0}／15`
            : exploreActive ? `AI 探索中 · 第 ${exploreStatus?.round ?? 0}／${exploreStatus?.maxRounds ?? 0} 輪`
            : "課程研究展示"}</span>
        </footer>
      </div>
      {showPreview && preview && <FilePreview file={preview} activeRow={data?.row.position ?? 1} disabled={disabled} select={pickRow} close={() => {
        setPreviewOpen(false);
        datasetButton.current?.focus();
      }} />}
      <PaneDivider pane="nav" value={paneWidths.nav} resize={movePane} commit={savePane} />
      {showAssistant && <PaneDivider pane="assistant" value={paneWidths.assistant} resize={movePane} commit={savePane} />}
      {showPreview && <PaneDivider pane="preview" value={paneWidths.preview} resize={movePane} commit={savePane} />}
      {preferences.showPointer && <AssistantPointer ids={pointerIds} />}
    </div>
  );
}
