import { contextBridge, ipcRenderer, webUtils } from "electron";
import type { WorkbenchApi } from "../shared/api";

const api: WorkbenchApi = {
  modelConnection: () => ipcRenderer.invoke("desktop:model-connection"),
  saveModelConnection: value => ipcRenderer.invoke("desktop:save-model-connection", value),
  testModelConnection: () => ipcRenderer.invoke("desktop:test-model-connection"),
  connectedModelChat: text => ipcRenderer.invoke("desktop:connected-model-chat", text),
  preferences: () => ipcRenderer.invoke("desktop:preferences"),
  savePreferences: value => ipcRenderer.invoke("desktop:save-preferences", value),
  onPreferencesChanged: listener => {
    const receive = (_event: Electron.IpcRendererEvent, value: import("../shared/preferences").Preferences) => listener(value);
    ipcRenderer.on("desktop:preferences-changed", receive);
    return () => { ipcRenderer.removeListener("desktop:preferences-changed", receive); };
  },
  reportFolder: reset => ipcRenderer.invoke("desktop:report-folder", reset),
  systemDetails: () => ipcRenderer.invoke("desktop:system-details"),
  openPreferenceFolder: target => ipcRenderer.invoke("desktop:open-preference-folder", target),
  showDesktopMenu: (menu, x, y) => ipcRenderer.invoke("desktop:menu", menu, x, y),
  onDesktopCommand: listener => {
    const receive = (_event: Electron.IpcRendererEvent, command: import("../shared/api").DesktopCommand) => listener(command);
    ipcRenderer.on("desktop:command", receive);
    return () => { ipcRenderer.removeListener("desktop:command", receive); };
  },
  onDesktopAppearance: listener => {
    const receive = (_event: Electron.IpcRendererEvent, dark: boolean) => listener(dark);
    ipcRenderer.on("desktop:appearance", receive);
    return () => { ipcRenderer.removeListener("desktop:appearance", receive); };
  },
  onXlsxLoad: listener => {
    const receive = (_event: Electron.IpcRendererEvent, payload: import("../shared/api").XlsxLoadEvent) => listener(payload);
    ipcRenderer.on("workspace:xlsx-load", receive);
    return () => { ipcRenderer.removeListener("workspace:xlsx-load", receive); };
  },
  onBatchProgress: listener => {
    const receive = (_event: Electron.IpcRendererEvent, payload: import("../shared/api").BatchProgressEvent) => listener(payload);
    ipcRenderer.on("workspace:batch-progress", receive);
    return () => { ipcRenderer.removeListener("workspace:batch-progress", receive); };
  },
  info: () => ipcRenderer.invoke("workspace:info"),
  open: () => ipcRenderer.invoke("workspace:open"),
  drop: (file) => ipcRenderer.invoke("workspace:drop", webUtils.getPathForFile(file)),
  openLocalPath: (filePath) => ipcRenderer.invoke("workspace:open-local-path", filePath),
  previewGrid: (id, sheet, anchor) => ipcRenderer.invoke("workspace:preview-grid", id, sheet, anchor),
  previewImage: (id, page) => ipcRenderer.invoke("workspace:preview-image", id, page),
  previewText: id => ipcRenderer.invoke("workspace:preview-text", id),
  sample: () => ipcRenderer.invoke("workspace:sample"),
  row: (position) => ipcRenderer.invoke("workspace:row", position),
  model: (id) => ipcRenderer.invoke("workspace:model", id),
  modelDetails: (id) => ipcRenderer.invoke("workspace:model-details", id),
  modelCheckEnv: (id) => ipcRenderer.invoke("workspace:model-check-env", id),
  modelUnload: (id) => ipcRenderer.invoke("workspace:model-unload", id),
  modelSetContext: (id, clear) => ipcRenderer.invoke("workspace:model-set-context", id, clear),
  deleteModel: (id) => ipcRenderer.invoke("workspace:delete-model", id),
  importModel: folder => ipcRenderer.invoke("workspace:import-model", folder),
  confirmArchive: token => ipcRenderer.invoke("workspace:confirm-archive", token),
  developmentFile: () => ipcRenderer.invoke("workspace:development-file"),
  calibration: params => ipcRenderer.invoke("workspace:calibration", params),
  saveThresholds: params => ipcRenderer.invoke("workspace:calibration", {...params,action:"save"}),
  composeFlow: (graph, save) => ipcRenderer.invoke("workspace:compose-flow", graph, save),
  exportModel: (id, name) => ipcRenderer.invoke("workspace:export-model", id, name),
  predict: (position, deferShap) => ipcRenderer.invoke("workspace:predict", position, deferShap),
  predictExplanation: token => ipcRenderer.invoke("workspace:predict-explanation", token),
  modelWarm: id => ipcRenderer.invoke("workspace:model-warm", id),
  predictManual: (fields, options) => ipcRenderer.invoke("workspace:predict-manual", fields, options),
  predictCheckCompatibility: () => ipcRenderer.invoke("workspace:predict-check-compatibility"),
  predictBatch: (jobId) => ipcRenderer.invoke("workspace:predict-batch", jobId),
  predictBatchCancel: () => ipcRenderer.invoke("workspace:predict-batch-cancel"),
  exportBatchPrediction: () => ipcRenderer.invoke("workspace:export-batch-prediction"),
  schoolExplanation: () => ipcRenderer.invoke("workspace:school-explanation"),
  cleaningDefault: () => ipcRenderer.invoke("workspace:cleaning-default"),
  cleaningChooseSource: () => ipcRenderer.invoke("workspace:cleaning-choose-source"),
  cleaningChooseDestination: () => ipcRenderer.invoke("workspace:cleaning-choose-destination"),
  cleaningPreview: (encoding, headerRecord) => ipcRenderer.invoke("workspace:cleaning-preview", encoding, headerRecord),
  cleaningExport: (encoding, headerRecord, folderName) => ipcRenderer.invoke("workspace:cleaning-export", encoding, headerRecord, folderName),
  cleaningLoadIntoTraining: () => ipcRenderer.invoke("workspace:cleaning-load-training"),
  manualChoose: () => ipcRenderer.invoke("workspace:manual-choose"),
  manualInspect: (encoding, headerRow) => ipcRenderer.invoke("workspace:manual-inspect", encoding, headerRow),
  manualCleanChooseDestination: () => ipcRenderer.invoke("workspace:manual-clean-choose-destination"),
  manualCleanPreview: (encoding, headerRow) => ipcRenderer.invoke("workspace:manual-clean-preview", encoding, headerRow),
  manualCleanApply: options => ipcRenderer.invoke("workspace:manual-clean-apply", options),
  manualSplit: (holdoutRatio, seed) => ipcRenderer.invoke("workspace:manual-split", holdoutRatio, seed),
  manualTrain: config => ipcRenderer.invoke("workspace:manual-train", config),
  manualSave: (name, activate) => ipcRenderer.invoke("workspace:manual-save", name, activate),
  trainingChoose: mode => ipcRenderer.invoke("workspace:training-choose", mode),
  trainingSample: () => ipcRenderer.invoke("workspace:training-sample"),
  trainingInspect: mapping => ipcRenderer.invoke("workspace:training-inspect", mapping),
  trainingStart: (features, device) => ipcRenderer.invoke("workspace:training-start", features, device),
  iterationStart: (engine, device, budget, features, types, rounds, minutes) =>
    ipcRenderer.invoke("workspace:iteration-start", engine, device, budget, features, types, rounds, minutes),
  iterationResume: () => ipcRenderer.invoke("workspace:iteration-resume"),
  iterationLoginStartup: enabled => ipcRenderer.invoke("workspace:iteration-login-startup", enabled),
  trainingCancel: () => ipcRenderer.invoke("workspace:training-cancel"),
  trainingStatus: () => ipcRenderer.invoke("workspace:training-status"),
  onTraining: (listener) => {
    const receive = (_event: Electron.IpcRendererEvent, state: import("../shared/api").TrainStatus) => listener(state);
    ipcRenderer.on("workspace:training-event", receive);
    return () => { ipcRenderer.removeListener("workspace:training-event", receive); };
  },
  exploreInfo: () => ipcRenderer.invoke("workspace:explore-info"),
  exploreStatus: () => ipcRenderer.invoke("workspace:explore-status"),
  exploreStart: (request) => ipcRenderer.invoke("workspace:explore-start", request),
  explorePause: () => ipcRenderer.invoke("workspace:explore-pause"),
  exploreResume: () => ipcRenderer.invoke("workspace:explore-resume"),
  onExplore: (listener) => {
    const receive = (_event: Electron.IpcRendererEvent, state: import("../shared/api").ExploreStatus) => listener(state);
    ipcRenderer.on("workspace:explore-event", receive);
    return () => { ipcRenderer.removeListener("workspace:explore-event", receive); };
  },
  reportCatalog: () => ipcRenderer.invoke("workspace:report-catalog"),
  assistantTrainingAnalysis: model => ipcRenderer.invoke("workspace:assistant-training-analysis", model),
  assistantModels: () => ipcRenderer.invoke("workspace:assistant-models"),
  exportReplyPdf: markup => ipcRenderer.invoke("workspace:export-reply-pdf", markup),
  assistantImage: (text, model, image) => ipcRenderer.invoke("workspace:assistant-image", text, model, image),
  pickAssistantAttachment: () => ipcRenderer.invoke("workspace:assistant-pick-attachment"),
  openAssistantAttachment: token => ipcRenderer.invoke("workspace:assistant-open-attachment", token),
  assistantOpenData: (folder, child) => ipcRenderer.invoke("workspace:assistant-open", folder, child),
  deepWorkspace: () => ipcRenderer.invoke("workspace:deep-workspace"),
  deepSend: (text, model, attachmentToken, page, conversation) => ipcRenderer.invoke("workspace:deep-send", text, model, attachmentToken, page, conversation),
  deepResume: (actionId, outcome, conversation) => ipcRenderer.invoke("workspace:deep-resume", actionId, outcome, conversation),
  deepCancel: () => ipcRenderer.invoke("workspace:deep-cancel"),
  conversationRestore: () => ipcRenderer.invoke("workspace:conversation-restore"),
  conversationCreate: () => ipcRenderer.invoke("workspace:conversation-create"),
  conversationOpen: id => ipcRenderer.invoke("workspace:conversation-open", id),
  conversationRename: (id, title) => ipcRenderer.invoke("workspace:conversation-rename", id, title),
  conversationDelete: id => ipcRenderer.invoke("workspace:conversation-delete", id),
  conversationAppend: (id, message, continuationToken) => ipcRenderer.invoke("workspace:conversation-append", id, message, continuationToken),
  conversationTraining: id => ipcRenderer.invoke("workspace:conversation-training", id),
  deepOpenTable: (ref) => ipcRenderer.invoke("workspace:deep-open-table", ref),
  autonomousStart: (ref, conversation) => ipcRenderer.invoke("workspace:autonomous-start", ref, conversation),
  autonomousControl: (id, action, conversation) => ipcRenderer.invoke("workspace:autonomous-control", id, action, conversation),
  autonomousGoals: () => ipcRenderer.invoke("workspace:autonomous-goals"),
  autonomousBranch: id => ipcRenderer.invoke("workspace:autonomous-branch", id),
  autonomousWizard: (parent, settings) => ipcRenderer.invoke("workspace:autonomous-wizard", parent, settings),
  autonomousReview: (id, left, right) => ipcRenderer.invoke("workspace:autonomous-review", id, left, right),
  workspaceOperations: () => ipcRenderer.invoke("workspace:operations"),
  indexWorkspaceFolder: () => ipcRenderer.invoke("workspace:index-folder"),
  importWorkspaceSkill: () => ipcRenderer.invoke("workspace:import-skill"),
  runWorkspaceSkill: (skill, dataset) => ipcRenderer.invoke("workspace:run-skill", skill, dataset),
  runWorkspaceAnalysis: (files, code) => ipcRenderer.invoke("workspace:run-analysis", files, code),
  openWorkspaceAnalysis: (id) => ipcRenderer.invoke("workspace:open-analysis", id),
  autonomousOpenBundle: (id) => ipcRenderer.invoke("workspace:autonomous-bundle", id),
  deepStartExploration: (ref) => ipcRenderer.invoke("workspace:deep-start-exploration", ref),
  deepControlExploration: (jobId, action) => ipcRenderer.invoke("workspace:deep-control-exploration", jobId, action),
  deepOpenArtifact: (ref) => ipcRenderer.invoke("workspace:deep-open-artifact", ref),
  deepSaveArtifact: (ref) => ipcRenderer.invoke("workspace:deep-save-artifact", ref),
  deepRetryExport: (checkRef) => ipcRenderer.invoke("workspace:deep-retry-export", checkRef),
  onDeepProgress: (listener) => {
    const receive = (_event: Electron.IpcRendererEvent, payload: import("../shared/api").DeepProgressEvent) => listener(payload);
    ipcRenderer.on("workspace:deep-progress", receive);
    return () => { ipcRenderer.removeListener("workspace:deep-progress", receive); };
  },
};

contextBridge.exposeInMainWorld("esur", api);
