import type { Preferences, PreferenceUpdate, SystemDetails } from "./preferences";
import type { ModelConnection, ModelConnectionInput } from "./model-connection";

export interface TrainingGoal {
  objective: "f1" | "recall";
  target: number | null;
  max_f1_drop: number | null;
}

export type GoalRecipe =
  | { action: "fit"; engine: string; trees?: number; depth?: number; l2: number; weight: number;
      preprocessing?: string; typing?: string; ablation?: string }
  | { action: "blend" | "route"; members: string[] };

export interface GoalMetrics {
  f1: number;
  recall: number;
  precision: number;
  ap: number;
  rows: number;
  confusion_matrix: { tp: number; fp: number; fn: number; tn: number };
}

export interface TrainingGoalRecord {
  id: string;
  created: number;
  phase: string;
  stage: string;
  goal: TrainingGoal;
  budget: { candidates: number; minutes: number; requests: number; min_recall: number | null };
  fits: number;
  requests: number;
  elapsed: number;
  resumable: boolean;
  pause_requested: boolean;
  winner: string | null;
  candidates: { ref: string; recipe: GoalRecipe; metrics: GoalMetrics | null; threshold: number | null;
    fold_feature_counts?: number[]; groups?: Record<string, GoalMetrics>; unavailable_code?: string }[];
  holdout?: GoalMetrics;
  holdout_reused?: boolean;
  goal_status?: "met" | "unmet" | "no_target";
  goal_reference_f1?: number;
  stop_code?: string;
  reason?: string;
  planner_mode?: "local" | "hybrid" | "cloud";
  local_proposals?: number;
  local_fallback?: boolean;
  project_id?: string;
  project_title?: string | null;
  focus?: string;
  parent_id?: string | null;
  dataset_summary?: { rows: number; groups: number; positives: number; features: number };
  quality_summary?: WizardQuality | null;
  pending?: GoalRecipe | null;
  events?: { kind: string; elapsed: number; request: number; ref?: string | null }[];
}

export interface GoalWizardSettings {
  mapping: PreparedMapping;
  exclude: string[];
  project_title: string;
  planner_mode: "local" | "hybrid";
  focus?: string;
  goal: TrainingGoal;
  budget: TrainingGoalRecord["budget"];
}

export interface GoalBranch extends Omit<GoalWizardSettings, "planner_mode"> {
  id: string;
  columns: string[];
  planner_mode: TrainingGoalRecord["planner_mode"];
}

export interface GoalWizardResult {
  ref: string;
  rows: number;
  positives: number;
  features: number;
  dev_rows: number;
  holdout_rows: number;
  folds: number;
  auto_excluded: string[];
  max_fits: number;
  quality: WizardQuality;
}

export interface WizardQuality {
  missing_cells: number; mixed_columns: number; suspected_shift_rows: number; duplicate_rows: number;
}

export interface ExperimentReview {
  run_id: string;
  winner: string;
  seed: number;
  split_verified: boolean;
  sealed_files: number | null;
  candidates_verified: number;
  runtime_matches: boolean;
  source_matches: boolean;
  left: TrainingGoalRecord["candidates"][number];
  right: TrainingGoalRecord["candidates"][number];
  recipe_changes: Record<string, [unknown, unknown]>;
  deltas: Record<"f1" | "recall" | "precision" | "ap", number>;
  paired: { rescued: number; added_fn: number; corrected_fp: number; added_fp: number };
  holdout: GoalMetrics;
}

export interface WorkspaceOperationsInfo {
  files: { file_ref: string; name: string; format: string }[];
  skills: { id: string; title: string; steps: string[] }[];
  datasets: { dataset_ref: string; format: string; rows: number; column_count: number; is_active: boolean }[];
}

export interface WorkspaceAnalysis {
  id: string;
  ok: boolean;
  status: string;
  elapsed_ms: number;
  summary: Record<string, unknown>;
  stdout: string;
  error: string;
  artifacts: string[];
}

export type ModelLifecycleStatus =
  | "not_loaded"
  | "env_not_ready"
  | "loading"
  | "ready"
  | "predicting"
  | "load_failed"
  | "unloaded"
  | "missing_files"
  | "version_incompatible"
  | "validation_failed";

export type ModelSourceKind =
  | "manual_training"
  | "autonomous_training"
  | "imported"
  | "builtin";

export interface ModelCapabilities {
  singlePrediction: boolean;
  batchPrediction: boolean;
  probability: boolean;
  explanation: boolean;
  explanationKind: "none" | "decision" | "shap";
  routing: boolean;
  ensemble: boolean;
  multipleThresholds: boolean;
}

export type EnvironmentStatus =
  | "ready"
  | "missing_runtime"
  | "invalid_runtime"
  | "unsupported_runtime"
  | "missing_package"
  | "version_mismatch"
  | "invalid_requirement"
  | "gpu_unavailable"
  | "insufficient_gpu_memory"
  | "gpu_unverifiable"
  | "unsupported_device"
  | "context_missing"
  | "context_invalid"
  | "context_unverified"
  | "check_failed";

export type ContextStatus = "not_required" | "ready" | "missing" | "invalid" | "unverified";

export type StageStatus = "executed" | "skipped" | "not_triggered" | "not_applicable" | "failed";

export interface RuntimeRequirement {
  runtimeId: string;
  gpuRequired: boolean;
  minGpuMemoryGb: number | null;
  gpuFrameworks?: string[];
  allowCpuFallback?: boolean;
  pythonPackages: string[];
  contextRequired: boolean;
  notes: string;
}

export interface PackageCheckItem {
  spec: string;
  name: string;
  installedVersion: string | null;
  status: EnvironmentStatus;
  statusLabel: string;
  detail: string;
}

export interface GpuCheckInfo {
  present: boolean;
  available: boolean;
  name: string;
  totalMemoryGb: number | null;
  freeMemoryGb: number | null;
  required: boolean;
  minMemoryGb: number | null;
  allowCpuFallback: boolean;
  adapterGpuSupported?: boolean;
  effectiveDevice?: "cpu" | "gpu" | "unsupported";
  cpuFallbackUsed?: boolean;
  cpuFallbackReason?: string;
  frameworkSupport: Record<string, boolean>;
  status: EnvironmentStatus;
  statusLabel: string;
  reason: string;
}

export interface ContextCheckResult {
  status: ContextStatus;
  statusLabel: string;
  ready: boolean;
  detail: string;
  requiredKeys: string[];
}

export interface FieldSchema {
  name: string;
  displayName: string;
  type: "numeric" | "categorical" | "binary" | "mixed" | "text";
  unit: string;
  required: boolean;
  allowMissing: boolean;
  options?: string[];
  minValue?: number;
  maxValue?: number;
  description?: string;
  aliases?: string[];
  role: string;
  group?: string;
}

export interface InputSchema {
  schemaVersion: string;
  usesLegacyK4Form: boolean;
  fields: FieldSchema[];
}

export interface EnvironmentReport {
  ready: boolean;
  status?: EnvironmentStatus;
  statusLabel?: string;
  runtimeId: string;
  environmentCompatible?: boolean;
  executionSupported?: boolean;
  effectiveDevice?: "cpu" | "gpu" | "unsupported";
  pythonVersion?: string;
  gpuRequired: boolean;
  gpuAvailable: boolean;
  gpuReason: string;
  gpu?: GpuCheckInfo;
  packages?: PackageCheckItem[];
  missingPackages: string[];
  context?: ContextCheckResult;
  issues: string[];
  warnings: string[];
}

export interface ValidationReport {
  valid: boolean;
  status: ModelLifecycleStatus;
  statusLabel: string;
  bundleFormat: string;
  interfaceVersion: string;
  missingFiles: string[];
  errors: string[];
  warnings: string[];
  verifiedHashes: number;
}

export type FlowKind = "input" | "model" | "blend" | "vote" | "threshold" | "switch" | "rescue" | "output";
export interface FlowNode {
  id: string; type: FlowKind; x: number; y: number; inputs: string[];
  modelId?: string; name?: string; weight?: number; threshold?: number;
  op?: string; field?: string; value?: string;
}
export interface FlowDraft { name: string; nodes: FlowNode[]; sourceId?: string }
export interface FlowSummary { fields: number; models: number; target: string; id?: string }

export interface ArchivePreview {
  token: string; model: ModelInfo; sha256: string; filename: string; size: number; fileCount: number;
  matches: {name: string; id: string; exact: boolean; changedThresholds: boolean}[];
}
export interface DevelopmentFile { token: string; filename: string; columns: string[]; rows: number }
export interface ThresholdState {
  weights: Record<string,number>; originalWeights: Record<string,number>;
  token: string; original: Record<string, number>; limits: Record<string, number>; labels: Record<string,string>;
  rows: number; selected: string; baseline: Record<string,number>; current: Record<string,number>;
  curve: Record<"f1" | "precision" | "recall", number[]>;
}
export interface ModelInfo {
  calibration?: {parent?: string; parentVersion?: string; parentFingerprint?: string; created?: string};
  id: string;
  name: string;
  features: number;
  threshold: number | null;
  isDefault: boolean;
  demo: boolean;
  f1: number | null;
  ap: number | null;
  protocol: string;
  version?: string;
  source?: ModelSourceKind;
  sourceLabel?: string;
  modelType?: "single" | "ensemble" | "routed" | "composite";
  engine?: string;
  bundleFormat?: string;
  interfaceVersion?: string;
  task?: string;
  targetName?: string;
  targetDescription?: string;
  createdAt?: string;
  status?: ModelLifecycleStatus;
  statusLabel?: string;
  statusDetail?: string;
  environmentStatus?: EnvironmentStatus;
  environmentStatusLabel?: string;
  usable?: boolean;
  loaded?: boolean;
  deletable?: boolean;
  precision?: number | null;
  recall?: number | null;
  thresholds?: Record<string, number>;
  inferenceStructure?: { kind: "visual_flow_v1"; nodes: FlowNode[] } | {
    kind: "r4_a1_optimized";
    labCount: number;
    rescueBlocks: string[];
    weights: { catboost_k4: number; tabpfn_fast_k2: number };
  };
  components?: Array<{ name: string; version?: string; panel?: string; device?: string; role?: string }>;
  contextPath?: string | null;
  capabilities?: ModelCapabilities;
  runtime?: RuntimeRequirement;
  environment?: EnvironmentReport;
  validation?: ValidationReport;
  inputSchema?: InputSchema;
  inputContract?: {
    fields: Array<{ name: string; type: "numeric" | "categorical" | "binary" | "mixed" | "text" }>;
    explanation: "decision" | "shap" | "none";
  };
}

export interface ModelDetails extends ModelInfo {
  metrics?: Record<string, unknown> | null;
  bundlePath?: string;
}

export interface ModelEnvironmentCheckResult {
  modelId: string;
  status: ModelLifecycleStatus;
  statusLabel: string;
  statusDetail: string;
  usable: boolean;
  environment: EnvironmentReport;
  validation: ValidationReport;
}

export interface InputValidationIssue {
  field: string;
  code: string;
  message: string;
  row?: number;
  value?: string;
}

export interface InputCompatibilityReport {
  hasFile: boolean;
  filename: string;
  modelId: string;
  compatible: boolean;
  totalRows: number;
  missingColumns: string[];
  optionalMissingColumns: string[];
  mappedColumns: Record<string, string>;
  missingValueCells: number;
  missingValueColumns: Record<string, number>;
  errors: InputValidationIssue[];
  warnings: string[];
}

export interface BatchProgressEvent {
  jobId: string;
  modelId: string;
  completed: number;
  total: number;
  done: boolean;
}

export interface Feature {
  name: string;
  label: string;
  group: string;
  sources: string[];
}

export type RawFieldKind = "numeric" | "binary" | "categorical";

export interface RawFieldSpec {
  name: string;
  label: string;
  group: string;
  kind: RawFieldKind;
  options?: string[];
}

export interface AppInfo {
  defaultModel?: string;
  cleanWorkspace?: boolean;
  models: ModelInfo[];
  activeModel: string;
  schoolConfigured: boolean;
  features: Feature[];
  presets: Record<string, string[]>;
  rawFields: RawFieldSpec[];
  manualSample: Record<string, string>;
}

export interface DatasetInfo {
  name: string;
  count: number;
  columns: number;
  synthetic: boolean;
  loading?: boolean;
}

export interface RowInfo {
  position: number;
  coverage: { filled: number; missing: number; invalid: number };
  fields: Array<{ name: string; label: string; group: string; value: string; missing: boolean; invalid: boolean }>;
  preview: Array<{ position: number; age: string; triage: string; diagnosis: string }>;
}

export interface DataView {
  dataset: DatasetInfo;
  row: RowInfo;
}

export interface PreviewInfo {
  notice?: string;
  id: string;
  name: string;
  kind: "grid" | "pages" | "text";
  sheets: string[];
  pages: number;
  linked: boolean;
  loading?: boolean;
  loadedRows?: number;
}

export interface XlsxLoadEvent {
  previewId: string;
  revision: number;
  loaded: number;
  done: boolean;
  error?: string;
}

export interface OpenedFile {
  preview: PreviewInfo;
  data: DataView | null;
}

export interface GridWindow {
  headers: string[];
  headerRow: number;
  rowBeforeHeader: string[] | null;
  total: number;
  first: number;
  linked: boolean;
  loading?: boolean;
  rows: Array<{ number: number; cells: string[] }>;
}

export interface StageDecision {
  stageId?: string;
  name: string;
  stageName?: string;
  status?: StageStatus;
  statusLabel?: string;
  route?: string;
  score?: number;
  scoreType?: string;
  scoreTypeLabel?: string;
  threshold?: number;
  prediction?: number;
  selectedEngine?: string;
  weight?: number;
  reason?: string;
  note?: string;
}

interface PredictionResult {
  explanationToken?: string;
  position: number;
  rowId?: number | string;
  manual?: boolean;
  sourceLabel?: string;
  model: string;
  modelId?: string;
  modelVersion?: string;
  score: number | null;
  scoreType?: string;
  scoreTypeLabel?: string;
  threshold: number | null;
  prediction?: number;
  label?: string;
  positive: boolean;
  route?: string | null;
  routeLabel?: string;
  decisionMethod?: string;
  decisionReason?: string;
  finalStage?: string;
  selectedEngines?: string[];
  stages?: StageDecision[];
  explanation?: {
    kind: "none" | "decision" | "shap";
    summary?: string;
    method?: string;
    branch?: string | null;
    engines?: string[];
  };
  warnings?: string[];
  errors?: string[];
  elapsedMs?: number;
}

export interface TabularResult extends PredictionResult {
  decision?: {
    method: string;
    branch: string | null;
    engines: string[];
  };
}

export interface ShapResult extends PredictionResult {
  raw: number;
  reference: number;
  reconstructed: number;
  featureOrder: string[];
  narrative: string;
  groups: Array<{
    name: string;
    value: number;
    terms: Array<{ feature: string; value: number }>;
  }>;
}

export type Result = ShapResult | TabularResult;

export interface BatchPredictionRow {
  position: number;
  rowId?: number | string;
  score: number | null;
  scoreType?: string;
  scoreTypeLabel?: string;
  threshold?: number | null;
  prediction?: number;
  label?: string;
  positive: boolean;
  route?: string | null;
  routeLabel?: string;
  decisionMethod?: string;
  decisionReason?: string;
  finalStage?: string;
  selectedEngines?: string[];
  stages?: StageDecision[];
  warnings?: string[];
  values: Record<string, string>;
  decision?: TabularResult["decision"];
}

export interface BatchPredictionResult {
  jobId?: string;
  model: string;
  modelId: string;
  modelVersion?: string;
  filename: string;
  threshold: number | null;
  multipleThresholds?: boolean;
  supportsProbability?: boolean;
  total: number;
  positives: number;
  negatives: number;
  truncated: boolean;
  shown: number;
  previewColumns: string[];
  supportsShap: boolean;
  elapsedMs?: number;
  warnings?: string[];
  metadata?: {
    routeCounts?: Record<string, number>;
    labPlusCount?: number;
    labMinusCount?: number;
    rescueEligibleCount?: number;
    rescueTriggeredCount?: number;
    workerInfo?: Record<string, unknown>;
    [key: string]: unknown;
  };
  rows: BatchPredictionRow[];
}

export type CleaningEncoding = "latin1" | "utf-8-sig" | "cp950";
export type CleaningHeaderRecord = 1 | 2;

export interface CleaningDestinationInfo {
  destination: string;
  folderName: string;
}

export interface CleaningSourceInfo extends CleaningDestinationInfo {
  name: string;
}

export interface CleaningReport {
  records: {
    total: number;
    acceptedCandidates: number;
    quarantined: number;
    acceptedNegative: number;
    acceptedPositive: number;
  };
  cv: { status: string; label: string };
  encoding: CleaningEncoding;
  headerRecord: CleaningHeaderRecord;
  textDecodingVerified: boolean;
  quarantineReasons: Array<{ code: string; label: string; count: number }>;
  featureFormats: Array<{ name: string; missing: number; unresolved: number }>;
  ruleSummary: { numericalCount: number; categoricalCount: number };
  candidateSucceeded: boolean;
}

export interface CleaningExportResult {
  report: CleaningReport;
  outputDir: string;
  nextDestination: string;
  nextFolderName: string;
  preparedName: string;
  files: string[];
  canLoadDevelopment: boolean;
}

export type Page = "predict" | "train" | "models";
export type DesktopMenu = "file" | "edit" | "view" | "help";
export type DesktopCommand = Page | "open" | "sample" | "assistant";
export type TrainingMode = "formal" | "synthetic" | "prepared";
export type TrainingDevice = "gpu" | "cpu";
export const TRAINING_ENGINES = { catboost: "CatBoost", lightgbm: "LightGBM", xgboost: "XGBoost" } as const;
export type TrainingEngine = keyof typeof TRAINING_ENGINES;
export type PreparedFeatureType = "auto" | "numeric" | "categorical";
export type PreparedTypeOverride = [name: string, type: Exclude<PreparedFeatureType, "auto">];
export interface PreparedMapping {
  label: string;
  group: string;
  encounter: string;
  positive: string | null;
  negative: string | null;
}

export interface TrainingSource {
  name: string;
  mode: TrainingMode;
  schema?: { columns: string[]; mapping: PreparedMapping };
}

export interface Inspection {
  ok: boolean;
  rows: number;
  positives: number;
  checks: Array<{ name: string; passed: boolean; detail: string }>;
  gpu: boolean;
  gpuReason: string;
  reusable: number;
  preparedFeatures?: string[];
  excludedColumns?: string[];
  preparedQuality?: PreparedQuality;
  preparedMapping?: PreparedMapping;
}

export interface PreparedQuality {
  columns: Array<{
    name: string; missing: number; numeric: number; text: number; mixed: boolean; invalid: number;
    expected: "unknown" | "binary" | "numeric" | "text"; exampleRows: number[]; numericErrorRows: number[];
  }>;
  missingCells: number;
  mixedColumns: number;
  emptyColumns: number;
  shift: { count: number; examples: Array<{
    row: number; shift: "left" | "right"; netImprovement: number; columns: string[];
  }> };
  duplicates: {
    method: "encounter" | "identical_features"; encounterColumn: string | null; withoutEncounterId: number;
    groups: number; extraRows: number; conflictingGroups: number;
    examples: Array<{ rows: number[]; size: number; conflictingLabels: boolean }>;
  };
}

export interface TrainStatus {
  id: string;
  status: "idle" | "running" | "cancelling" | "accepted" | "evaluated" | "cancelled" | "failed";
  message: string;
  completed: number;
  total: number;
  cacheHits: number;
  elapsed: number;
  eta: number | null;
  candidate: string | null;
  saved: number | null;
  metrics: Scores | null;
  folds: number[];
  iteration?: IterationStatus;
  queue?: {
    round: number; rounds: number; minutes: number; seconds: number; phase: string; decision?: string; reason?: string;
    history: Array<{ engine: TrainingEngine; f1: number; baselineF1: number }>;
  };
}

export interface IterationTrial {
  fold: number;
  index: number;
  control: boolean;
  weight: number;
  iterations: number;
  depth: number;
  l2: number;
  f1: number;
}

export interface IterationStatus {
  featureCount?: number;
  dataMode?: TrainingMode;
  engine: TrainingEngine;
  device: TrainingDevice;
  budget: number;
  fold: number;
  trials: IterationTrial[];
  newFits: number;
  baseline: Scores | null;
  resumable: boolean;
}

export interface Scores {
  F1: number | null;
  AP: number | null;
  "ROC-AUC"?: number | null;
  Precision: number | null;
  Recall: number | null;
  TP: number;
  FP: number;
  FN: number;
  TN: number;
  rows: number;
  positives: number;
}

export interface ResearchModel {
  name: string;
  family: string;
  seed: string;
  evidence: string;
  source: string;
  evaluationSet?: string;
  projectTitle?: string;
  scores: Record<string, Scores>;
  folds: number[];
}

export interface ReportCatalog {
  protocol?: string;
  rows: ResearchModel[];
  cohorts: Record<string, string>;
  seeds: string[];
  issues: Array<[string, string]>;
  pairs: Array<{
    name: string; baseline: string; scope: string; delta: number; lower: number; upper: number;
    errorChanges: Record<string, number>;
  }>;
}

export interface ExploreMetricRow {
  rows: number;
  positives: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  f1: number;
  precision: number;
  recall: number;
  ap: number | null;
  roc_auc: number | null;
}

export interface ExploreMetricsBundle {
  pooled: Record<string, ExploreMetricRow>;
  folds: Record<string, ExploreMetricRow>;
}

export interface ExplorePairedScope {
  delta_f1: number;
  delta_recall: number;
  delta_precision: number;
  delta_fp: number;
  delta_fn: number;
  corrected_fp: number;
  added_fp: number;
  rescued_positive: number;
  added_fn: number;
  ci95: [number, number] | null;
}

export interface ExploreModelCacheInfo {
  id: string;
  name: string;
  family: string;
  seed: string;
  inner_scopes: string[];
  outer_scopes: string[];
  supports_calibration: boolean;
  calibration_provenance: string;
  calibration_unavailable_code: string;
  source: string;
}

export interface ExploreStructuredGoal {
  primary_metric: "f1" | "precision" | "recall" | "ap";
  secondary_metric: "recall" | "precision" | "f1" | "ap" | "none";
  target_scope: "all" | "lab_plus" | "lab_minus" | "trauma" | "outside_trauma";
  direction: "maximize" | "reduce_fp_keep_recall";
  keep_r1_branches: string[];
  constraints: {
    min_recall: number | null;
    min_precision: number | null;
    max_added_fn: number | null;
    min_corrected_fp: number | null;
  };
}

export interface ExploreBudgetUsed {
  elapsedSeconds: number;
  roundsExecuted: number;
  cloudRequestsUsed: number;
  consecutiveFailures: number;
  autoRecoveriesUsed: number;
  unknownOutcomeRequests: number;
}

export interface ExploreThresholdFoldCheck {
  fold: number;
  objective: string;
  constraint_floor: number | null;
  search_mode: string;
  inner_feasible: boolean;
  threshold: number;
  inner_precision: number;
  inner_recall: number;
  inner_f1: number;
  outer_precision: number;
  outer_recall: number;
  outer_f1: number;
  outer_fp: number;
  outer_fn: number;
}

export interface ExploreThresholdBranchCheck {
  inner_satisfied_folds: number;
  inner_total_folds: number;
  folds: ExploreThresholdFoldCheck[];
}

export interface ExploreToolSpec {
  name: string;
  description: string;
  params: Record<string, string>;
}

export interface ExploreInfo {
  ready: boolean;
  error?: string;
  baseline?: {
    id: string;
    name: string;
    seed: string;
    sourceKind: "real_r1" | "synthetic";
    rows: number;
    positives: number;
    dataFingerprint: string;
    splitFingerprint: string;
    cacheFingerprint?: string;
    rulesFingerprint?: string;
    metrics: ExploreMetricsBundle;
  };
  scopes: Array<{ id: string; label: string; rows: number; positives: number }>;
  models: ExploreModelCacheInfo[];
  cacheIssues: Array<{ cache: string; detail: string }>;
  replicationStatus: Record<string, { seed: string; role: string; availableModels: string[]; missingCaches: string[] }>;
  tools: ExploreToolSpec[];
  retrainingBudget: number;
  formalTestExcluded: boolean;
}

export interface ExploreProposal {
  decision: "execute" | "stop";
  stop_reason?: string;
  evidence: string;
  hypothesis: string;
  target_cohort: string;
  required_caches: string[];
  keep_r1_branches: string[];
  steps: Array<{ tool: string; params: Record<string, unknown> }>;
  success_criteria: string;
  tradeoffs: string;
  estimated_compute: string;
}

export interface ExploreRoundRecord {
  round: number;
  attempt: number;
  model: string;
  fingerprint: string;
  status: "executed" | "rejected" | "stopped";
  proposal: ExploreProposal;
  actualParams: Record<string, unknown>;
  toolTrace: Array<{ tool: string; params: Record<string, unknown>; summary: string }>;
  diagnostics: Record<string, unknown> | null;
  metrics: ExploreMetricsBundle | null;
  paired: Record<string, ExplorePairedScope> | null;
  thresholdCheck?: Record<string, ExploreThresholdBranchCheck> | null;
  errorCode: string;
  errorMessage: string;
  errorSummary?: Record<string, unknown> | null;
  stopReason?: string;
  decisionNote?: string;
  evidenceTag: string;
  timestamp: string;
}

export type ExploreWorkerHealth =
  | "idle"
  | "active"
  | "waiting_cloud"
  | "paused_manual"
  | "timeout"
  | "exited"
  | "heartbeat_lost";

export interface ExploreStatus {
  id: string;
  phase: "idle" | "running" | "pausing" | "paused" | "complete" | "failed";
  stage: string;
  reason: string;
  stopDetail: string;
  resumable: boolean;
  model: string;
  baseline: string;
  seed: string;
  structuredGoal: ExploreStructuredGoal;
  localNote: string;
  maxRounds: number;
  maxMinutes: number;
  maxCloudRequests: number;
  maxConsecutiveFailures: number;
  autoRecover: boolean;
  maxAutoRecoveries: number;
  budgetUsed: ExploreBudgetUsed;
  elapsedSeconds: number;
  round: number;
  currentHypothesis: string;
  currentStep: string;
  nextDecision: string;
  workerPid: number | null;
  workerInstanceId: string;
  lastHeartbeat: number;
  lastActivityAt: number;
  workerHealth: ExploreWorkerHealth;
  lastRequestNotice: string;
  baselineMetrics: ExploreMetricsBundle | null;
  rounds: ExploreRoundRecord[];
  updated: number;
}

export interface ExploreStartRequest {
  baseline: string;
  structuredGoal: ExploreStructuredGoal;
  localNote: string;
  model: string;
  maxRounds: number;
  maxMinutes: number;
  maxCloudRequests: number;
  maxConsecutiveFailures: number;
  autoRecover: boolean;
  maxAutoRecoveries: number;
}

export type AssistantAction =
  | { name: "get_state" }
  | { name: "get_training_result" }
  | { name: "start_iteration"; engine: TrainingEngine; budget: number; device?: TrainingDevice }
  | { name: "stop_training" }
  | { name: "resume_iteration" }
  | { name: "navigate"; page: Page }
  | { name: "open_data"; folder?: "downloads" | "desktop" | "documents"; child?: string }
  | { name: "load_sample" }
  | { name: "select_row"; position: number }
  | { name: "predict" }
  | { name: "highlight"; target: "import" | "predict-button" | "shap" | "feature-catalog" | "inspect-training-button" | "ranking" }
  | { name: "select_preset"; preset: "B" | "I1" | "K4" }
  | { name: "compare_models" }
  | { name: "inspect_training" };

export type UnifiedDesktopAction = AssistantAction
  | { name: "open_workspace_file"; file_ref: string }
  | { name: "export_last_reply" }
  | { name: "start_generic_training"; draft_ref: string }
  | { name: "control_generic_training"; run_id: string; operation: "pause" | "resume" }
  | { name: "run_workspace_analysis"; files: string[]; code: string }
  | { name: "open_generic_training_bundle"; run_id: string };

export type KnowledgeSource = { id: number; file: string; section: string; text: string };
export const MAX_ASSISTANT_IMAGE_BYTES = 8 * 1024 * 1024;
export type AssistantAttachment =
  | { kind: "file"; name: string; token: string }
  | { kind: "image"; name: string; url: string };
export interface AssistantModels { models: string[]; visionModels: string[]; live: boolean }

export interface DeepProgressEvent {
  stage: string;
  detail: string;
}

export interface DeepToolStep {
  tool: string;
  stage: string;
  label: string;
  ok: boolean;
  errorCode: string;
}

export interface DeepArtifactInfo {
  ref: string;
  kind: string;
  title: string;
  filename: string;
  pages: number;
  sizeBytes: number;
  checkRef: string;
  datasetRef: string;
}

export interface DeepWorkspaceSummary {
  active_dataset_ref: string | null;
  active_check_ref: string | null;
  staged_file_refs: string[];
  datasets: Array<{ dataset_ref: string; format: string; rows: number; column_count: number; is_active: boolean; latest_check_ref: string | null }>;
  checks: Array<{ check_ref: string; dataset_ref: string; is_latest_for_active: boolean }>;
  artifacts: Array<{ artifact_ref: string; kind: string; check_ref: string; dataset_ref: string; pages: number }>;
}

export interface DeepAssistantReply {
  reply: string;
  model: string;
  engine: "deepagents";
  sdkVersion: string;
  toolSteps: DeepToolStep[];
  workspace: DeepWorkspaceSummary;
  artifacts: DeepArtifactInfo[];
  needsConfirmation: boolean;
  lastErrorCode: string;
  retainedCheckRef: string | null;
  explorationDrafts: DeepExplorationDraft[];
  explorationStatus: DeepExplorationStatus | null;
  localReplies: string[];
  sources: KnowledgeSource[];
  continuationToken?: string;
}

export type DeepAssistantResponse = DeepAssistantReply | { actionId: string; action: UnifiedDesktopAction };

export interface ConversationMessage {
  role: "user" | "assistant";
  text: string;
  model?: string | null;
  attachment?: string | null;
}

export interface ConversationSummary {
  id: string;
  title: string;
  updatedAt: number;
}

export interface ConversationView {
  id: string;
  conversations: ConversationSummary[];
  messages: ConversationMessage[];
}

export interface DeepExplorationDraft {
  draftRef: string;
  comparisonRef: string;
  expectedJobId: string;
  request: Omit<ExploreStartRequest, "localNote">;
}

export interface DeepExplorationStatus {
  job_id: string;
  phase: ExploreStatus["phase"];
  seed: string;
  resumable: boolean;
  used: Partial<ExploreBudgetUsed>;
  budget: Partial<Pick<ExploreStatus, "maxRounds" | "maxMinutes" | "maxCloudRequests">>;
}

export interface ManualSourceInfo {
  name: string;
  suffix: string;
  encoding: CleaningEncoding;
  headerRow: CleaningHeaderRecord;
  rowBeforeHeader: string;
  columns: string[];
  hasDuplicateColumns: boolean;
  suggestedMapping: PreparedMapping;
  isEmergencyCsv: boolean;
  preview: PreviewInfo;
}

export interface ManualFeatureInfo {
  name: string;
  autoType: "numeric" | "categorical";
  missing: number;
  numeric: number;
  text: number;
  mixed: boolean;
  numericErrorRows: number[];
}

export interface ManualCleanResult {
  mode: "emergency" | "prepared";
  report: CleaningReport | null;
  outputDir: string | null;
  files: string[];
  rows: number;
  positives: number;
  negatives: number;
  patients: number;
  mapping: PreparedMapping;
  excluded: string[];
  features: ManualFeatureInfo[];
  quality: PreparedQuality;
}

export interface ManualSplitGroupStats {
  rows: number;
  patients: number;
  positives: number;
  negatives: number;
}

export interface ManualSplitSummary {
  holdoutRatio: number;
  actualHoldoutRatio: number;
  seed: number;
  overlapPatients: number;
  dev: ManualSplitGroupStats;
  holdout: ManualSplitGroupStats;
}

export interface ManualHyperparams {
  iterations: number;
  depth: number;
  learningRate: number;
  classWeight: number;
  optimizeThreshold: boolean;
  fixedThreshold: number;
}

export interface ManualTrainSummary {
  threshold: number;
  thresholdSource: string;
  devMetrics: GoalMetrics | null;
  holdoutMetrics: GoalMetrics;
  featureCount: number;
  resolvedTypes: Record<string, "numeric" | "categorical">;
  typeOverrides: Record<string, "numeric" | "categorical">;
  missingStrategy: "native" | "median";
  computedMediansCount: number;
  hyperparameters: {
    iterations: number;
    depth: number;
    learning_rate: number;
    class_weight: number;
    optimize_threshold: boolean;
    fixed_threshold: number;
  };
}

export interface ManualSaveResult {
  saved: {
    id: string;
    name: string;
    threshold: number;
    features: number;
    holdout: GoalMetrics;
  };
  info: AppInfo;
}

export interface WorkbenchApi {
  modelConnection(): Promise<ModelConnection>;
  saveModelConnection(value: ModelConnectionInput): Promise<ModelConnection>;
  testModelConnection(): Promise<{ reply: string; model: string }>;
  connectedModelChat(text: string): Promise<{ reply: string; model: string }>;
  preferences(): Promise<Preferences>;
  savePreferences(value: PreferenceUpdate): Promise<Preferences>;
  onPreferencesChanged(listener: (value: Preferences) => void): () => void;
  reportFolder(reset: boolean): Promise<Preferences>;
  systemDetails(): Promise<SystemDetails>;
  openPreferenceFolder(target: "workspace" | "diagnostics" | "logs"): Promise<void>;
  showDesktopMenu(menu: DesktopMenu, x: number, y: number): Promise<void>;
  onDesktopCommand(listener: (command: DesktopCommand) => void): () => void;
  onDesktopAppearance(listener: (dark: boolean) => void): () => void;
  onXlsxLoad(listener: (event: XlsxLoadEvent) => void): () => void;
  onBatchProgress(listener: (event: BatchProgressEvent) => void): () => void;
  info(): Promise<AppInfo>;
  open(): Promise<OpenedFile | null>;
  drop(file: File): Promise<OpenedFile>;
  sample(): Promise<OpenedFile>;
  openLocalPath(filePath: string): Promise<OpenedFile>;
  previewGrid(id: string, sheet: number, anchor: number): Promise<GridWindow>;
  previewImage(id: string, page: number): Promise<string>;
  previewText(id: string): Promise<string>;
  row(position: number): Promise<RowInfo>;
  model(id: string): Promise<ModelInfo>;
  modelDetails(id: string): Promise<ModelDetails>;
  modelCheckEnv(id: string): Promise<ModelEnvironmentCheckResult>;
  modelUnload(id: string): Promise<ModelInfo>;
  modelSetContext(id: string, clear?: boolean): Promise<ModelInfo | null>;
  deleteModel(id: string): Promise<AppInfo | null>;
  importModel(folder?: boolean): Promise<AppInfo | ArchivePreview | null>;
  confirmArchive(token: string): Promise<AppInfo>;
  developmentFile(): Promise<DevelopmentFile | null>;
  calibration(params: Record<string,unknown>): Promise<ThresholdState>;
  saveThresholds(params: Record<string,unknown>): Promise<{id: string}>;
  composeFlow(graph: FlowDraft, save: boolean): Promise<FlowSummary>;
  exportModel(id: string, name: string): Promise<{ path: string } | null>;
  predict(position: number, deferShap?: boolean): Promise<Result>;
  predictExplanation(token: string): Promise<Result>;
  modelWarm(id: string): Promise<{ id: string; loaded: boolean }>;
  predictManual(
    fields: Record<string, string>,
    options?: { sourcePosition?: number | null; standalone?: boolean; deferShap?: boolean },
  ): Promise<Result>;
  predictCheckCompatibility(): Promise<InputCompatibilityReport>;
  predictBatch(jobId?: string): Promise<BatchPredictionResult>;
  predictBatchCancel(): Promise<{ cancelled: boolean }>;
  exportBatchPrediction(): Promise<{ path: string; rows: number } | null>;
  schoolExplanation(): Promise<{ text: string }>;
  cleaningDefault(): Promise<CleaningDestinationInfo>;
  cleaningChooseSource(): Promise<CleaningSourceInfo | null>;
  cleaningChooseDestination(): Promise<CleaningDestinationInfo | null>;
  cleaningPreview(encoding: CleaningEncoding, headerRecord: CleaningHeaderRecord): Promise<CleaningReport>;
  cleaningExport(
    encoding: CleaningEncoding,
    headerRecord: CleaningHeaderRecord,
    folderName?: string,
  ): Promise<CleaningExportResult>;
  cleaningLoadIntoTraining(): Promise<TrainingSource>;
  manualChoose(): Promise<ManualSourceInfo | null>;
  manualInspect(encoding: CleaningEncoding, headerRow: CleaningHeaderRecord): Promise<ManualSourceInfo>;
  manualCleanChooseDestination(): Promise<string | null>;
  manualCleanPreview(encoding: CleaningEncoding, headerRow: CleaningHeaderRecord): Promise<CleaningReport>;
  manualCleanApply(options: {
    mode: "emergency" | "prepared";
    encoding?: CleaningEncoding;
    headerRow?: CleaningHeaderRecord;
    mapping?: PreparedMapping;
    destination?: string;
  }): Promise<ManualCleanResult>;
  manualSplit(holdoutRatio: number, seed: number): Promise<ManualSplitSummary>;
  manualTrain(config: {
    features: string[];
    featureTypes: Record<string, PreparedFeatureType>;
    missingStrategy: "native" | "median";
    hyperparams: ManualHyperparams;
  }): Promise<ManualTrainSummary>;
  manualSave(name: string, activate?: boolean): Promise<ManualSaveResult>;
  trainingChoose(mode?: "formal" | "prepared"): Promise<TrainingSource | null>;
  trainingSample(): Promise<TrainingSource>;
  trainingInspect(mapping?: PreparedMapping): Promise<Inspection>;
  trainingStart(features: string[], device: TrainingDevice): Promise<TrainStatus>;
  iterationStart(engine: TrainingEngine, device: TrainingDevice, budget: number, features?: string[],
    types?: PreparedTypeOverride[], rounds?: number, minutes?: number): Promise<TrainStatus>;
  iterationResume(): Promise<TrainStatus>;
  iterationLoginStartup(enabled?: boolean): Promise<boolean | null>;
  trainingCancel(): Promise<TrainStatus>;
  trainingStatus(): Promise<TrainStatus>;
  onTraining(listener: (state: TrainStatus) => void): () => void;
  exploreInfo(): Promise<ExploreInfo>;
  exploreStatus(): Promise<ExploreStatus>;
  exploreStart(request: ExploreStartRequest): Promise<ExploreStatus>;
  explorePause(): Promise<ExploreStatus>;
  exploreResume(): Promise<ExploreStatus>;
  onExplore(listener: (state: ExploreStatus) => void): () => void;
  reportCatalog(): Promise<ReportCatalog>;
  assistantTrainingAnalysis(model: string): Promise<{ reply: string }>;
  assistantModels(): Promise<AssistantModels>;
  exportReplyPdf(markup: string): Promise<string | null>;
  assistantImage(text: string, model: string, image: string): Promise<{ reply: string }>;
  pickAssistantAttachment(): Promise<AssistantAttachment | null>;
  openAssistantAttachment(token: string): Promise<OpenedFile>;
  assistantOpenData(folder?: string, child?: string): Promise<OpenedFile | null>;
  deepWorkspace(): Promise<{ workspace: DeepWorkspaceSummary; sdkVersion: string }>;
  deepSend(text: string, model: string, attachmentToken: string | undefined, page: Page, conversation: string): Promise<DeepAssistantResponse>;
  deepResume(actionId: string, outcome: { page: Page; ok: boolean; cancelled: boolean }, conversation: string): Promise<DeepAssistantResponse>;
  deepCancel(): Promise<void>;
  conversationRestore(): Promise<ConversationView>;
  conversationCreate(): Promise<ConversationView>;
  conversationOpen(id: string): Promise<ConversationView>;
  conversationRename(id: string, title: string): Promise<ConversationSummary[]>;
  conversationDelete(id: string): Promise<ConversationView | null>;
  conversationAppend(id: string, message: ConversationMessage, continuationToken?: string): Promise<ConversationSummary[]>;
  conversationTraining(id: string): Promise<TrainingGoalRecord[]>;
  deepOpenTable(ref: string): Promise<OpenedFile>;
  autonomousStart(ref: string, conversation?: string): Promise<{ id: string } | null>;
  autonomousControl(id: string, action: "pause" | "resume", conversation?: string): Promise<boolean>;
  autonomousGoals(): Promise<TrainingGoalRecord[]>;
  autonomousBranch(id: string): Promise<GoalBranch>;
  autonomousWizard(parent: string, settings: GoalWizardSettings): Promise<GoalWizardResult>;
  autonomousReview(id: string, left: string, right: string): Promise<ExperimentReview>;
  workspaceOperations(): Promise<WorkspaceOperationsInfo>;
  indexWorkspaceFolder(): Promise<{ indexed: number; limited: boolean } | null>;
  importWorkspaceSkill(): Promise<WorkspaceOperationsInfo["skills"][number] | null>;
  runWorkspaceSkill(skill: string, dataset: string): Promise<{ completed_steps: string[]; artifact_ref?: string;
    rows_with_missing?: number; total_missing_cells?: number }>;
  runWorkspaceAnalysis(files: string[], code: string): Promise<WorkspaceAnalysis | null>;
  openWorkspaceAnalysis(id: string): Promise<void>;
  autonomousOpenBundle(id: string): Promise<void>;
  deepStartExploration(ref: string): Promise<{ started: boolean; status: ExploreStatus }>;
  deepControlExploration(jobId: string, action: "pause" | "resume"): Promise<ExploreStatus>;
  deepOpenArtifact(ref: string): Promise<OpenedFile & { artifact: DeepArtifactInfo }>;
  deepSaveArtifact(ref: string): Promise<string | null>;
  deepRetryExport(checkRef: string): Promise<{ artifact: DeepArtifactInfo; workspace: DeepWorkspaceSummary }>;
  onDeepProgress(listener: (event: DeepProgressEvent) => void): () => void;
}
