import { randomUUID, createHash } from "node:crypto";
import { createReadStream, readFileSync } from "node:fs";
import { mkdir, rename, writeFile } from "node:fs/promises";
import path from "node:path";
import { createInterface } from "node:readline";
import type { ChildProcess } from "node:child_process";
import { TRAINING_ENGINES } from "../shared/api";
import type { Inspection, IterationTrial, PreparedMapping, PreparedTypeOverride, Scores, TrainStatus, TrainingDevice, TrainingEngine, TrainingSource } from "../shared/api";
import { privateRoot, startIterationWorker, startPython } from "./local-python";

type Bridge = (method: string, args?: Record<string, unknown>) => Promise<unknown>;
type Source = TrainingSource & { path: string };
type Checked = Inspection & { digest: string };
type IterationRun = {
  id: string; source: Source; digest: string; engine: TrainingEngine; device: TrainingDevice; budget: number;
  features?: string[];
  types?: PreparedTypeOverride[];
  mapping?: PreparedMapping;
  rounds?: number;
  minutes?: number;
};
type TrialEvent = Omit<IterationTrial, "f1" | "fold"> & { metrics: { f1: number } };
type IterationReport = {
  total: number; completed: number; cache: number; new_fits: number;
  baseline: Record<string, unknown>; tuned: Record<string, unknown>;
  folds: Array<{ fold: number; trials: TrialEvent[]; baseline: FoldSelection; tuned: FoldSelection }>;
};
type FoldSelection = { index: number; metrics: { f1: number; threshold: number } };
type Background = {
  runId: string; engine: TrainingEngine; device: TrainingDevice; offset: number; seconds: number;
  phase: "running" | "paused" | "complete" | "failed" | "time" | "disk";
  updated: number; session: string; decision?: string; reason?: string;
  history: Array<{ engine: TrainingEngine; f1: number; baselineF1: number }>;
};
const iterationRoot = path.join(privateRoot, "esur-electron-iterations");
const iterationPointer = path.join(iterationRoot, "latest.json");
const validBudget = (value: unknown): value is number =>
  typeof value === "number" && Number.isInteger(value) && value >= 4 && value <= 30;
const validEngine = (engine: unknown): engine is TrainingEngine =>
  typeof engine === "string" && Object.hasOwn(TRAINING_ENGINES, engine);

function validateTypes(value: unknown, selected: ReadonlySet<string>): PreparedTypeOverride[] {
  if (value === undefined) return [];
  if (!Array.isArray(value) || value.length > selected.size) throw new Error("指定的欄位型態無效。");
  const types: PreparedTypeOverride[] = [];
  const seen = new Set<string>();
  for (const entry of value) {
    if (!Array.isArray(entry) || entry.length !== 2 || typeof entry[0] !== "string" || !selected.has(entry[0])
      || seen.has(entry[0]) || (entry[1] !== "numeric" && entry[1] !== "categorical")) {
      throw new Error("指定的欄位型態無效。");
    }
    seen.add(entry[0]);
    types.push([entry[0], entry[1]]);
  }
  return types;
}

const EMPTY: TrainStatus = {
  id: "", status: "idle", message: "", completed: 0, total: 15, cacheHits: 0,
  elapsed: 0, eta: null, candidate: null, saved: null, metrics: null, folds: [],
};

const stageText: Record<string, string> = {
  iteration_data: "正在核對開發資料、分折及續跑設定",
  inspect_data: "正在檢查開發資料",
  oof_crossfit: "正在跑病患分組五折",
  select_weight_threshold: "正在選擇陽性權重與門檻",
  full_refit: "正在擬合全量模型",
  bundle_validate: "正在驗收套件、重載和 SHAP",
};
const noCandidate = { candidate: null, saved: null, metrics: null, folds: [] };

async function shaFile(filename: string) {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(filename)) hash.update(chunk);
  return hash.digest("hex");
}

function toScores(data: Record<string, unknown>): Scores | null {
  const cm = data.confusion_matrix as Record<string, number> | undefined;
  if (!cm || ["tp", "fp", "tn", "fn"].some(key => !Number.isSafeInteger(cm[key]) || cm[key] < 0)) return null;
  const metric = (key: string) => typeof data[key] === "number" && Number.isFinite(data[key]) ? data[key] as number : null;
  return {
    F1: metric("f1"), AP: metric("ap"), Precision: metric("precision"), Recall: metric("recall"),
    TP: cm.tp, FP: cm.fp, FN: cm.fn, TN: cm.tn,
    rows: cm.tp + cm.fp + cm.fn + cm.tn, positives: cm.tp + cm.fn,
  };
}

export class Training {
  private source: Source | null = null;
  private checked: Checked | null = null;
  private child: ChildProcess | null = null;
  private pending = false;
  private state: TrainStatus = { ...EMPTY };
  private runDir: string | null = null;
  private cancelMarker = ".cancel_requested";
  private iterationRun: IterationRun | null = null;
  private background: Background | null = null;
  private backgroundSession: string | null = null;
  private backgroundActive = false;
  private backgroundLaunchAt = 0;
  private eventPosition = 0;
  private outerSelections: IterationReport["folds"] = [];
  private terminal: Partial<TrainStatus> & Pick<TrainStatus, "status" | "message"> | null = null;
  private pollTimer: NodeJS.Timeout | null = null;

  constructor(
    private readonly bridge: Bridge,
    private readonly publish: (state: TrainStatus) => void,
    private readonly closed: () => void,
  ) {
    this.restoreIteration();
    this.refreshBackground();
    if (this.backgroundActive || this.backgroundLaunchAt > 0) this.startPolling();
  }

  private startPolling() {
    if (this.pollTimer !== null) return;
    this.pollTimer = setInterval(() => this.refreshBackground(), 500);
    this.pollTimer.unref();
  }

  private stopPolling() {
    if (this.pollTimer === null) return;
    clearInterval(this.pollTimer);
    this.pollTimer = null;
  }

  get attachedTraining() { return this.child !== null; }
  get active() { return this.attachedTraining || this.backgroundActive; }
  get status() { return this.state; }
  get assistantIteration() {
    const { iteration, status, completed, total, metrics, folds } = this.state;
    if (!iteration) return { status, completed, total, delivery_oof: metrics };
    const byFold = Array.from({ length: iteration.fold }, (_, index) => index + 1).flatMap(fold => {
      const ranked = iteration.trials.filter(trial => trial.fold === fold).sort((a, b) => b.f1 - a.f1);
      return ranked.length ? [{ fold, candidates_completed: ranked.length,
        best_inner_candidate: ranked[0], best_control_inner_candidate: ranked.find(trial => trial.control) ?? null }] : [];
    });
    return {
      status, completed, total, algorithm: TRAINING_ENGINES[iteration.engine], device: iteration.device,
      data_mode: iteration.dataMode, feature_count: iteration.featureCount,
      budget_per_outer_fold: iteration.budget, outer_fold: iteration.fold,
      observed_inner_results: byFold,
      baseline_outer_oof: iteration.baseline, tuned_outer_oof: metrics, outer_fold_f1: folds,
      outer_evaluation_protocol: "每個完成的外折各自以該折內層三折合併 OOF 選候選和門檻，再在對應保留外折評分；搜尋包含控制候選。",
      actual_outer_selections: this.outerSelections.map(({ fold, baseline, tuned }) => ({ fold, baseline, tuned })),
    };
  }

  private restoreIteration() {
    try {
      const run = JSON.parse(readFileSync(iterationPointer, "utf8")) as IterationRun;
      run.engine ??= "catboost";
      if (!/^iteration-[a-f0-9-]{36}$/.test(run.id) || !validBudget(run.budget)
        || !validEngine(run.engine)
        || !/^[a-f0-9]{64}$/.test(run.digest) || !["cpu", "gpu"].includes(run.device)
        || !["formal", "synthetic", "prepared"].includes(run.source?.mode) || !path.isAbsolute(run.source.path)
        || (run.source.mode === "prepared" && (!Array.isArray(run.features) || !run.features.length
          || run.features.some(name => typeof name !== "string")))
        || typeof run.source.name !== "string") return;
      this.iterationRun = run;
      const initial = this.iterationState(run, "cancelled", "可續跑上次的自動迭代。");
      this.state = initial;
      try {
        const report = JSON.parse(readFileSync(path.join(iterationRoot, run.id, "evaluation.json"), "utf8"));
        this.state = { ...initial, ...this.iterationResult(report, initial.iteration!) };
      } catch {
        // An unfinished run has no completed evaluation report.
      }
    } catch {
      // No valid saved iteration.
    }
  }

  private iterationState(run: IterationRun, status: TrainStatus["status"], message: string): TrainStatus {
    return {
      ...EMPTY, id: run.id, status, message, total: 5 * (3 * run.budget + 2),
      queue: undefined,
      iteration: { engine: run.engine, device: run.device, budget: run.budget, fold: 0, trials: [],
        featureCount: run.features?.length ?? 182, dataMode: run.source.mode,
        newFits: 0, baseline: null, resumable: status !== "running" },
    };
  }

  private iterationResult(report: IterationReport, iteration: NonNullable<TrainStatus["iteration"]>): Partial<TrainStatus> & Pick<TrainStatus, "status" | "message"> {
    this.outerSelections = report.folds;
    return {
      status: "evaluated", message: "自動迭代完成，可比較基準與搜尋結果。",
      completed: report.completed, total: report.total, cacheHits: report.cache,
      metrics: toScores(report.tuned), folds: report.folds.map(item => item.tuned.metrics.f1),
      iteration: {
        ...iteration, fold: 5, newFits: report.new_fits, baseline: toScores(report.baseline), resumable: false,
        trials: report.folds.flatMap(item => item.trials.map(({ metrics, ...trial }) =>
          ({ ...trial, fold: item.fold, f1: metrics.f1 }))),
      },
    };
  }

  private update(patch: Partial<TrainStatus>) {
    this.state = { ...this.state, ...patch };
    this.publish(this.state);
  }

  async select(pick: () => Promise<Source | null>) {
    return this.exclusive(async () => {
      const file = await pick();
      if (!file) return null;
      if (file.mode === "prepared") {
        file.schema = await this.bridge("training_schema", { path: file.path }) as TrainingSource["schema"];
      }
      this.source = file;
      this.checked = null;
      return { name: file.name, mode: file.mode, schema: file.schema };
    });
  }

  async inspect(mapping?: unknown) {
    return this.exclusive(async () => {
      if (!this.source) throw new Error("請先選擇開發資料。");
      this.checked = null;
      const { digest, ...summary } = await this.bridge("training_inspect", {
        path: this.source.path, mode: this.source.mode,
        ...(this.source.mode === "prepared" ? { mapping: mapping ?? this.source.schema?.mapping } : {}),
      }) as Checked;
      this.checked = { ...summary, digest };
      return summary;
    });
  }

  goalSource() {
    if (this.active || this.pending || this.source?.mode !== "prepared") {
      throw new Error("請先選擇可用的 CSV 或 Excel 開發資料。");
    }
    return this.source.path;
  }

  private async exclusive<T>(operation: () => Promise<T>) {
    if (this.active || this.pending) throw new Error("已有訓練或資料操作正在進行。");
    this.pending = true;
    try {
      return await operation();
    } finally {
      this.pending = false;
    }
  }

  async start(features: unknown, device: TrainingDevice, confirm: (detail: string) => Promise<boolean>) {
    return this.exclusive(async () => {
      if (!Array.isArray(features) || features.length > 182 || features.some(name => typeof name !== "string" || name.length > 200)) {
        throw new Error("特徵清單無效。");
      }
      if (!this.source || !this.checked?.ok) throw new Error("請先完成資料檢查。");
      if (this.source.mode === "prepared") throw new Error("表內特徵請從自動迭代啟動。");
      if (this.source.mode === "formal" && device !== "gpu") throw new Error("正式模式需使用 CUDA GPU。");
      if (device === "gpu" && !this.checked.gpu) throw new Error("資料檢查未發現可用的 CUDA GPU。");
      const plan = await this.bridge("training_features", { features }) as { name: string; order: string[]; full: boolean };
      const cached = this.source.mode === "formal" && plan.full ? this.checked.reusable : 0;
      const detail = [
        this.source.name,
        `CatBoost ${plan.name} · ${plan.order.length} 欄 · ${device.toUpperCase()}`,
        `最多 15 組折級作業（預估可重用 ${cached} 組）及 1 次全量擬合。`,
      ].join("\n");
      if (!await confirm(detail)) return this.state;
      if (await shaFile(this.source.path) !== this.checked.digest) {
        this.checked = null;
        throw new Error("開發檔在確認後已變更，請重新檢查。");
      }
      const id = `electron-${this.source.mode}-${randomUUID()}`;
      const runDir = path.join(privateRoot, "esur-k4-desktop-runs", id);
      await mkdir(runDir, { recursive: true });
      const args = [
        "-m", "esur_desktop.k4_runner", "--mode", this.source.mode, "--data", this.source.path,
        "--run-dir", runDir, "--candidate-root", path.join(privateRoot, "esur-k4-desktop-candidates"),
        "--private-dir", privateRoot, "--device", device, "--run-id", id, "--features", JSON.stringify(plan.order),
      ];
      if (this.source.mode === "synthetic" && process.env.ESUR_ELECTRON_TEST === "1") args.push("--synthetic-iterations", "8");
      return this.launch(args, runDir, id, { ...EMPTY, id, status: "running", message: "正在啟動訓練" });
    });
  }

  async startIteration(engine: unknown, device: TrainingDevice, budget: unknown, features: unknown, types: unknown,
    confirm: (detail: string) => Promise<boolean>, rounds: unknown = 1, minutes: unknown = 120) {
    return this.exclusive(async () => {
      if (!validBudget(budget)) throw new Error("每外折請選擇 4 到 30 組候選。");
      if (!validEngine(engine)) throw new Error("訓練演算法無效。");
      if (typeof rounds !== "number" || !Number.isInteger(rounds) || rounds < 1 || rounds > 3
        || typeof minutes !== "number" || !Number.isInteger(minutes) || minutes < 1 || minutes > 1440) {
        throw new Error("請設定 1 到 3 輪及 1 到 1440 分鐘。");
      }
      if (!this.source || !this.checked?.ok) throw new Error("請先完成開發資料檢查。");
      if (engine !== "catboost" && device !== "cpu") throw new Error("此演算法使用 CPU。");
      if (engine === "catboost" && device === "cpu" && this.source.mode === "formal") {
        throw new Error("正式 CatBoost 自動迭代需使用 CUDA GPU。");
      }
      if (device === "gpu" && !this.checked.gpu) throw new Error("資料檢查未發現可用的 CUDA GPU。");
      const run: IterationRun = { id: `iteration-${randomUUID()}`, source: this.source, digest: this.checked.digest, engine, device, budget, rounds, minutes };
      if (this.source.mode === "prepared") {
        const allowed = this.checked.preparedFeatures ?? [];
        if (!Array.isArray(features) || !features.length || features.length > allowed.length
          || features.some(name => typeof name !== "string" || !allowed.includes(name))
          || new Set(features).size !== features.length) throw new Error("請選擇至少一個已檢查的表內特徵欄。");
        const selected = new Set(features);
        run.features = allowed.filter(name => selected.has(name));
        run.types = validateTypes(types, selected);
        if (!this.checked.preparedMapping) throw new Error("請確認欄位對應後重新檢查資料。");
        run.mapping = this.checked.preparedMapping;
      }
      return this.beginIteration(run, false, confirm);
    });
  }

  async resumeIteration(confirm: (detail: string) => Promise<boolean>) {
    return this.exclusive(async () => {
      if (!this.iterationRun) throw new Error("目前沒有可續跑的自動迭代。");
      if (this.backgroundSession) {
        if (this.background && !["paused", "failed", "disk"].includes(this.background.phase)) {
          throw new Error("這次背景迭代已結束。");
        }
        return this.beginIteration(this.iterationRun, true, confirm);
      }
      const report = path.join(iterationRoot, this.iterationRun.id, "evaluation.json");
      try {
        readFileSync(report, "utf8");
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
        return this.beginIteration(this.iterationRun, true, confirm);
      }
      throw new Error("這次自動迭代已完成。");
    });
  }

  private async beginIteration(run: IterationRun, resume: boolean, confirm: (detail: string) => Promise<boolean>) {
    const rounds = run.rounds ?? 1;
    const minutes = run.minutes ?? 120;
    const engines = [run.engine, ...Object.keys(TRAINING_ENGINES).filter(engine => engine !== run.engine
      && (run.source.mode !== "formal" || engine !== "catboost"))] as TrainingEngine[];
    if (rounds > engines.length) throw new Error("此裝置與資料模式可選的後續演算法不足。");
    const detail = [
      run.source.name,
      `${TRAINING_ENGINES[run.engine]} · ${run.features ? `表內特徵 ${run.features.length} 欄` : "K4 182 欄"} · ${run.device.toUpperCase()} · 病患分組外五內三`,
      `每外折 ${run.budget} 組（含 3 組基準），最多 ${5 * (3 * run.budget + 2)} 次擬合。`,
      `背景最多 ${rounds} 輪／${minutes} 分鐘（在擬合之間檢查）· 可用 ${engines.map(engine => TRAINING_ENGINES[engine]).join("、")}`,
      ...(rounds > 1 ? ["後續輪只用本機 AI 分析外折彙總供探索；後續模型使用 CPU。"] : []),
      ...(run.types?.length ? [`手動指定型態 ${run.types.length} 欄，其餘依訓練折推斷。`] : []),
      resume ? "沿用上次的設定和檢查點。" : "完成後比較基準與搜尋結果。",
    ].join("\n");
    if (!await confirm(detail)) return this.state;
    if (await shaFile(run.source.path) !== run.digest) throw new Error("開發檔內容已變更，請重新檢查。");
    const runDir = path.join(iterationRoot, run.id);
    await mkdir(runDir, { recursive: true });
    if (!resume) {
      if (run.features) await writeFile(path.join(runDir, "selected-features.json"), JSON.stringify(run.features), { flag: "wx" });
      if (run.types?.length) await writeFile(path.join(runDir, "feature-types.json"), JSON.stringify(Object.fromEntries(run.types)), { flag: "wx" });
      if (run.mapping) await writeFile(path.join(runDir, "data-mapping.json"), JSON.stringify(run.mapping), { flag: "wx" });
    }
    if (!resume || !this.backgroundSession) {
      await writeFile(path.join(runDir, "background-job.json"), JSON.stringify({
        ...run, source: { path: run.source.path, mode: run.source.mode },
        rounds, minutes, engines, test: process.env.ESUR_ELECTRON_TEST === "1",
        smokeTest: run.source.mode === "prepared" && process.env.ESUR_ELECTRON_TEST === "1",
      }), { flag: "wx" });
    }
    const session = randomUUID();
    const request = path.join(runDir, "background-request.json");
    const temp = `${request}.${session}.tmp`;
    await writeFile(temp, JSON.stringify({ session }));
    await rename(temp, request);
    if (!resume) {
      const temporary = path.join(iterationRoot, `${run.id}.tmp`);
      await writeFile(temporary, JSON.stringify(run), "utf8");
      await rename(temporary, iterationPointer);
      this.iterationRun = run;
    }
    this.backgroundActive = true;
    this.backgroundSession = session;
    this.background = null;
    this.eventPosition = 0;
    this.outerSelections = [];
    this.update(this.iterationState(run, "running", "正在啟動背景迭代"));
    this.spawnBackground();
    return this.state;
  }

  private spawnBackground() {
    this.backgroundLaunchAt = Date.now();
    this.startPolling();
    try {
      const worker = startIterationWorker();
      worker.once("error", () => {
        this.backgroundFailure("無法啟動背景迭代程序。");
      });
      worker.unref();
    } catch {
      this.backgroundFailure("找不到背景迭代的 Python 環境。");
    }
  }

  private backgroundFailure(message: string) {
    this.backgroundActive = false;
    this.backgroundLaunchAt = 0;
    this.stopPolling();
    const iteration = this.state.iteration;
    this.update({ status: "failed", message, iteration: iteration && { ...iteration, resumable: true } });
  }

  private refreshBackground() {
    const run = this.iterationRun;
    if (!run || this.child || this.pending) return;
    const folder = path.join(iterationRoot, run.id);
    try {
      const request = JSON.parse(readFileSync(path.join(folder, "background-request.json"), "utf8"));
      this.backgroundSession = request.session;
      let snapshot: Background | null = null;
      try { snapshot = JSON.parse(readFileSync(path.join(folder, "background-state.json"), "utf8")); }
      catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
      if (!snapshot || snapshot.session !== this.backgroundSession) {
        if (this.backgroundLaunchAt && Date.now() - this.backgroundLaunchAt > 45000) {
          if (this.state.status !== "failed") this.backgroundFailure("背景程序尚未回報啟動，可重新續跑。");
          return;
        }
        if (this.state.status === "failed") return;
        if (!this.backgroundActive) {
          this.backgroundActive = true;
          this.update(this.iterationState(run, "running", "正在啟動背景迭代"));
        }
        if (!this.backgroundLaunchAt) this.spawnBackground();
        return;
      }
      if (!/^iteration-[a-f0-9-]{36}$/.test(snapshot.runId)) return;
      const previous = this.background;
      if (previous?.updated === snapshot.updated && previous.session === snapshot.session
        && snapshot.phase !== "running") return;
      this.background = snapshot;
      const current = { ...run, id: snapshot.runId, engine: snapshot.engine, device: snapshot.device };
      this.backgroundActive = snapshot.phase === "running";
      if (previous?.runId !== snapshot.runId || previous.offset !== snapshot.offset || previous.session !== snapshot.session) {
        this.eventPosition = snapshot.offset;
        this.outerSelections = [];
        this.terminal = null;
        this.update(this.iterationState(current, "running", "背景迭代進行中"));
      }
      const runDir = path.join(iterationRoot, snapshot.runId);
      try {
        const events = readFileSync(path.join(runDir, "events.jsonl"));
        const tail = events.subarray(this.eventPosition);
        const lastLine = tail.lastIndexOf(10);
        if (lastLine >= 0) {
          this.eventPosition += lastLine + 1;
          for (const line of tail.subarray(0, lastLine).toString("utf8").split("\n")) this.receive(line, current.id);
        }
      } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
      const iteration = this.state.iteration!;
      const queue = { round: Math.min(snapshot.history.length + (this.backgroundActive ? 1 : 0), run.rounds ?? 1),
        rounds: run.rounds ?? 1, minutes: run.minutes ?? 120, seconds: snapshot.seconds, phase: snapshot.phase,
        history: snapshot.history, decision: snapshot.decision, reason: snapshot.reason };
      if (snapshot.phase === "complete") {
        this.backgroundLaunchAt = 0;
        this.stopPolling();
        const report = JSON.parse(readFileSync(path.join(runDir, "evaluation.json"), "utf8"));
        this.update({ ...this.iterationResult(report, iteration), queue,
          ...(snapshot.reason === "no_gain" ? { message: "自動迭代完成，連續兩輪改善不足，佇列已停止。" } : {}) });
      } else if (snapshot.phase === "running") {
        this.startPolling();
        this.update({ queue });
        if (Date.now() - snapshot.updated * 1000 > 8000 && Date.now() - this.backgroundLaunchAt > 10000) this.spawnBackground();
      } else {
        this.backgroundLaunchAt = 0;
        this.stopPolling();
        const detail = { paused: "訓練已安全停止。",
          failed: snapshot.reason === "interrupted" ? "背景程序多次中斷，已停止自動重試。" : this.terminal?.message ?? "背景迭代失敗，可續跑檢查點。",
          time: "已達背景運算時間上限。", disk: "剩餘磁碟不足 1 GiB，背景迭代已停止。" }[snapshot.phase];
        this.update({ ...this.terminal, queue, status: snapshot.phase === "failed" ? "failed" : "cancelled", message: detail,
          iteration: { ...iteration, resumable: snapshot.phase !== "time" } });
      }
    } catch {
      // State may be replaced while the workbench polls. The next snapshot will retry.
    }
  }

  private launch(args: string[], runDir: string, id: string, initial: TrainStatus, cancelMarker = ".cancel_requested") {
    const child = startPython(args);
    this.child = child;
    this.runDir = runDir;
    this.cancelMarker = cancelMarker;
    this.terminal = null;
    this.update({ ...initial, iteration: initial.iteration });
    const reader = createInterface({ input: child.stdout! });
    reader.on("line", line => this.receive(line, id));
    child.once("error", () => {
      this.terminal = { ...noCandidate, status: "failed", message: "無法啟動本機訓練程序。" };
    });
    child.once("close", (code) => {
      reader.close();
      const terminal = this.terminal;
      this.child = null;
      this.runDir = null;
      const succeeded = terminal?.status === "accepted" || terminal?.status === "evaluated";
      if (terminal && (!succeeded || code === 0)) this.update(terminal);
      else this.update({ status: "failed", message: `訓練程序未完成（退出碼 ${code ?? "未知"}）。` });
      if (this.state.iteration && this.state.status !== "evaluated") {
        this.update({ iteration: { ...this.state.iteration, resumable: true } });
      }
      this.closed();
    });
    return this.state;
  }

  async cancel() {
    if (this.backgroundActive && this.iterationRun && this.backgroundSession) {
      await writeFile(path.join(iterationRoot, this.iterationRun.id, `pause-${this.backgroundSession.replaceAll("-", "")}`), "");
      if (this.backgroundActive) this.update({ status: "cancelling", message: "已要求停止，等待目前作業安全結束。" });
      return this.state;
    }
    if (this.runDir && this.state.status === "running") {
      const id = this.state.id;
      await writeFile(path.join(this.runDir, this.cancelMarker), "");
      if (this.child && this.state.id === id) {
        this.update({ status: "cancelling", message: "已要求停止，等待目前作業安全結束。" });
      }
    }
    return this.state;
  }

  private receive(line: string, id: string) {
    try {
      const event = JSON.parse(line);
      if (event.run_id !== id) return;
      const patch: Partial<TrainStatus> = { elapsed: Number(event.elapsed_sec) || this.state.elapsed };
      if (event.event === "stage" && event.stage in stageText && this.state.status === "running") {
        patch.message = stageText[event.stage];
      }
      if (event.event === "fold_progress") {
        patch.completed = event.completed_folds;
        patch.cacheHits = event.cache_hits;
        patch.eta = typeof event.eta_sec === "number" ? event.eta_sec : null;
        if (this.state.iteration) patch.iteration = { ...this.state.iteration, newFits: event.new_fits };
      }
      const iteration = this.state.iteration;
      if (iteration && event.event === "iteration_scope") {
        patch.iteration = { ...iteration, fold: event.fold };
        patch.message = `正在評估第 ${event.fold}／5 外折`;
      }
      if (iteration && event.event === "iteration_trial") {
        const { metrics, ...trial } = event.trial as TrialEvent;
        patch.iteration = { ...iteration, trials: [...iteration.trials, { ...trial, fold: event.fold, f1: metrics.f1 }] };
      }
      if (iteration && event.event === "iteration_completed") {
        this.terminal = this.iterationResult(event.summary, iteration);
      }
      if (event.event === "completed" && event.status === "accepted" && typeof event.candidate_id === "string") {
        const summary = event.summary ?? {};
        this.terminal = {
          status: "accepted", message: "訓練完成，可試用新模型。", candidate: event.candidate_id,
          saved: null, metrics: toScores(summary.oof_metrics ?? {}),
          folds: (Array.isArray(summary.fold_metrics) ? summary.fold_metrics : []).map((fold: { f1: number }) => fold.f1),
        };
      }
      if (event.event === "cancelled") {
        this.terminal = { ...noCandidate, status: "cancelled", message: "訓練已安全停止。", saved: event.saved_checkpoints ?? 0 };
        patch.completed = event.completed_folds ?? this.state.completed;
      }
      if (event.event === "failed") {
        const reason = String(event.error_code ?? "").replace(/[^A-Za-z0-9_]/g, "").slice(0, 40);
        this.terminal = { ...noCandidate, status: "failed", message: `訓練失敗${reason ? `（${reason}）` : ""}，請查看本機任務紀錄。` };
      }
      this.update(patch);
    } catch {
      // The runner can write auxiliary diagnostics between its JSON events.
    }
  }
}
