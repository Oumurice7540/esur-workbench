import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { mkdir, rename, writeFile } from "node:fs/promises";
import path from "node:path";
import type {
  ExploreBudgetUsed,
  ExploreStartRequest,
  ExploreStatus,
  ExploreStructuredGoal,
  ExploreWorkerHealth,
} from "../shared/api";
import { privateRoot, startExploreWorker } from "./local-python";

type ExploreJob = ExploreStartRequest & {
  id: string;
  seed: string;
  sourceMode: "real_r1" | "synthetic";
  syntheticPath?: string;
  testCloudEndpoint?: string;
};

type HeartbeatFile = {
  id?: string;
  session?: string;
  workerInstanceId?: string;
  workerPid?: number;
  phase?: string;
  stage?: string;
  round?: number;
  lastHeartbeat?: number;
  lastActivityAt?: number;
};

const exploreRoot = path.join(privateRoot, "esur-electron-explore");
const latestPointer = path.join(exploreRoot, "latest.json");

const ALLOWED_PRIMARY = new Set(["f1", "precision", "recall", "ap"]);
const ALLOWED_SECONDARY = new Set(["recall", "precision", "f1", "ap", "none"]);
const ALLOWED_SCOPES = new Set(["all", "lab_plus", "lab_minus", "trauma", "outside_trauma"]);
const ALLOWED_DIRECTIONS = new Set(["maximize", "reduce_fp_keep_recall"]);
const NON_RECOVERABLE_REASONS = new Set([
  "user",
  "CLOUD_AUTH",
  "CLOUD_QUOTA",
  "CLOUD_KEY_MISSING",
  "FINGERPRINT_MISMATCH",
  "CACHE_LOAD_ERROR",
  "OUTBOUND_SCHEMA_BLOCKED",
  "OUTBOUND_FIREWALL_BLOCKED",
]);

const DEFAULT_GOAL: ExploreStructuredGoal = {
  primary_metric: "f1",
  secondary_metric: "recall",
  target_scope: "lab_plus",
  direction: "reduce_fp_keep_recall",
  keep_r1_branches: ["lab_minus"],
  constraints: {
    min_recall: null,
    min_precision: null,
    max_added_fn: 5,
    min_corrected_fp: null,
  },
};

const EMPTY_BUDGET: ExploreBudgetUsed = {
  elapsedSeconds: 0,
  roundsExecuted: 0,
  cloudRequestsUsed: 0,
  consecutiveFailures: 0,
  autoRecoveriesUsed: 0,
  unknownOutcomeRequests: 0,
};

const EMPTY: ExploreStatus = {
  id: "",
  phase: "idle",
  stage: "idle",
  reason: "",
  stopDetail: "",
  resumable: false,
  model: "Furen-max",
  baseline: "R1",
  seed: "20260914",
  structuredGoal: DEFAULT_GOAL,
  localNote: "",
  maxRounds: 4,
  maxMinutes: 60,
  maxCloudRequests: 12,
  maxConsecutiveFailures: 3,
  autoRecover: true,
  maxAutoRecoveries: 2,
  budgetUsed: { ...EMPTY_BUDGET },
  elapsedSeconds: 0,
  round: 0,
  currentHypothesis: "",
  currentStep: "",
  nextDecision: "",
  workerPid: null,
  workerInstanceId: "",
  lastHeartbeat: 0,
  lastActivityAt: 0,
  workerHealth: "idle",
  lastRequestNotice: "",
  baselineMetrics: null,
  rounds: [],
  updated: 0,
};

function isPidAlive(pid: number | null | undefined): boolean {
  if (typeof pid !== "number" || !Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    return code === "EPERM";
  }
}

function validateStructuredGoal(raw: unknown): ExploreStructuredGoal {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("請提供有效的結構化探索目標。");
  }
  const obj = raw as Record<string, unknown>;
  const primary = typeof obj.primary_metric === "string" && ALLOWED_PRIMARY.has(obj.primary_metric)
    ? obj.primary_metric as ExploreStructuredGoal["primary_metric"] : null;
  const secondary = typeof obj.secondary_metric === "string" && ALLOWED_SECONDARY.has(obj.secondary_metric)
    ? obj.secondary_metric as ExploreStructuredGoal["secondary_metric"] : null;
  const scope = typeof obj.target_scope === "string" && ALLOWED_SCOPES.has(obj.target_scope)
    ? obj.target_scope as ExploreStructuredGoal["target_scope"] : null;
  const direction = typeof obj.direction === "string" && ALLOWED_DIRECTIONS.has(obj.direction)
    ? obj.direction as ExploreStructuredGoal["direction"] : null;
  if (!primary || !secondary || !scope || !direction) {
    throw new Error("結構化目標的指標、族群或方向設定無效。");
  }
  const keepRaw = Array.isArray(obj.keep_r1_branches) ? obj.keep_r1_branches : [];
  if (keepRaw.some(item => typeof item !== "string" || !ALLOWED_SCOPES.has(item))) {
    throw new Error("沿用 R1 的分支代號無效。");
  }
  const cRaw = obj.constraints && typeof obj.constraints === "object" && !Array.isArray(obj.constraints)
    ? obj.constraints as Record<string, unknown>
    : {};

  const parseUnitFloat = (val: unknown, label: string): number | null => {
    if (val === null || val === undefined || val === "") return null;
    if (typeof val !== "number" || !Number.isFinite(val) || val < 0 || val > 1) {
      throw new Error(`${label} 須為 0 到 1 之間的有限數值。`);
    }
    return Math.round(val * 10000) / 10000;
  };
  const parseBoundInt = (val: unknown, label: string): number | null => {
    if (val === null || val === undefined || val === "") return null;
    if (typeof val !== "number" || !Number.isInteger(val) || val < 0 || val > 5000) {
      throw new Error(`${label} 須為 0 到 5000 之間的整數。`);
    }
    return val;
  };

  return {
    primary_metric: primary,
    secondary_metric: secondary,
    target_scope: scope,
    direction,
    keep_r1_branches: Array.from(new Set(keepRaw as string[])).sort(),
    constraints: {
      min_recall: parseUnitFloat(cRaw.min_recall, "最低 Recall"),
      min_precision: parseUnitFloat(cRaw.min_precision, "最低 Precision"),
      max_added_fn: parseBoundInt(cRaw.max_added_fn, "最多增加 FN"),
      min_corrected_fp: parseBoundInt(cRaw.min_corrected_fp, "最少修正 FP"),
    },
  };
}

function summarizeGoalText(goal: ExploreStructuredGoal): string {
  const parts = [
    `主要=${goal.primary_metric.toUpperCase()}`,
    goal.secondary_metric !== "none" ? `次要=${goal.secondary_metric.toUpperCase()}` : "",
    `族群=${goal.target_scope}`,
    `方向=${goal.direction === "reduce_fp_keep_recall" ? "減少誤報並維持 Recall" : "最大化主要指標"}`,
  ].filter(Boolean);
  if (goal.keep_r1_branches.length) parts.push(`保留 R1=[${goal.keep_r1_branches.join(",")}]`);
  if (goal.constraints.min_recall !== null) parts.push(`Recall>=${goal.constraints.min_recall}`);
  if (goal.constraints.min_precision !== null) parts.push(`Precision>=${goal.constraints.min_precision}`);
  if (goal.constraints.max_added_fn !== null) parts.push(`新增FN<=${goal.constraints.max_added_fn}`);
  if (goal.constraints.min_corrected_fp !== null) parts.push(`修正FP>=${goal.constraints.min_corrected_fp}`);
  return parts.join(" · ");
}

function staleTimeoutSec(): number {
  if (process.env.ESUR_ELECTRON_TEST === "1" && process.env.ESUR_EXPLORE_STALE_SEC) {
    const parsed = Number(process.env.ESUR_EXPLORE_STALE_SEC);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  return 20;
}

function startupGraceMs(): number {
  if (process.env.ESUR_ELECTRON_TEST === "1" && process.env.ESUR_EXPLORE_STARTUP_GRACE_MS) {
    const parsed = Number(process.env.ESUR_EXPLORE_STARTUP_GRACE_MS);
    if (Number.isFinite(parsed) && parsed >= 500) return parsed;
  }
  return 12_000;
}

export class Explore {
  private currentJob: ExploreJob | null = null;
  private currentSession: string | null = null;
  private state: ExploreStatus = { ...EMPTY, budgetUsed: { ...EMPTY_BUDGET } };
  private lastUpdated = -1;
  private lastHealth: ExploreWorkerHealth = "idle";
  private launchAt = 0;
  private pending = false;
  private recovering = false;
  private pollTimer: NodeJS.Timeout | null = null;

  constructor(private readonly publish: (state: ExploreStatus) => void) {
    this.restore();
    this.refresh();
    if (this.active) this.startPolling();
  }

  private startPolling() {
    if (this.pollTimer !== null) return;
    this.pollTimer = setInterval(() => this.refresh(), 400);
    this.pollTimer.unref();
  }

  private stopPolling() {
    if (this.pollTimer === null) return;
    clearInterval(this.pollTimer);
    this.pollTimer = null;
  }

  get status(): ExploreStatus {
    return this.state;
  }

  get active(): boolean {
    return this.state.phase === "running" || this.state.phase === "pausing";
  }

  private update(next: ExploreStatus) {
    this.state = next;
    this.lastHealth = next.workerHealth;
    if (this.active) this.startPolling();
    else this.stopPolling();
    this.publish(this.state);
  }

  private computeHealth(saved: ExploreStatus, hb: HeartbeatFile | null): {
    health: ExploreWorkerHealth;
    pidDead: boolean;
    stale: boolean;
    lastHb: number;
    lastAct: number;
  } {
    const pid = hb?.workerPid ?? saved.workerPid;
    const lastHb = Math.max(hb?.lastHeartbeat ?? 0, saved.lastHeartbeat ?? 0);
    const lastAct = Math.max(hb?.lastActivityAt ?? 0, saved.lastActivityAt ?? 0);
    if (saved.phase === "idle" || saved.phase === "complete") {
      return { health: "idle", pidDead: false, stale: false, lastHb, lastAct };
    }
    if (saved.phase === "paused") {
      if (saved.reason === "user") return { health: "paused_manual", pidDead: false, stale: false, lastHb, lastAct };
      if (saved.reason === "CLOUD_TIMEOUT") return { health: "timeout", pidDead: false, stale: false, lastHb, lastAct };
      if (saved.reason === "WORKER_EXITED_UNEXPECTEDLY") return { health: "exited", pidDead: true, stale: false, lastHb, lastAct };
      if (saved.reason === "WORKER_HEARTBEAT_LOST") return { health: "heartbeat_lost", pidDead: false, stale: true, lastHb, lastAct };
      return { health: "idle", pidDead: false, stale: false, lastHb, lastAct };
    }
    if (saved.phase === "failed") {
      return { health: "exited", pidDead: true, stale: false, lastHb, lastAct };
    }
    // running or pausing
    const nowSec = Date.now() / 1000;
    const inGrace = this.launchAt > 0 && (Date.now() - this.launchAt) < startupGraceMs();
    const pidAlive = isPidAlive(pid);
    const pidDead = !inGrace && pid !== null && !pidAlive;
    const stale = !inGrace && lastHb > 0 && (nowSec - lastHb) > staleTimeoutSec();
    if (pidDead) return { health: "exited", pidDead: true, stale, lastHb, lastAct };
    if (stale) return { health: "heartbeat_lost", pidDead: false, stale: true, lastHb, lastAct };
    const stage = hb?.stage ?? saved.stage;
    return {
      health: stage === "cloud_request" ? "waiting_cloud" : "active",
      pidDead: false,
      stale: false,
      lastHb,
      lastAct,
    };
  }

  private restore() {
    try {
      const latest = JSON.parse(readFileSync(latestPointer, "utf8")) as { id?: string };
      if (!latest.id || !/^explore-[a-f0-9-]{36}$/.test(latest.id)) return;
      const folder = path.join(exploreRoot, latest.id);
      const job = JSON.parse(readFileSync(path.join(folder, "job.json"), "utf8")) as ExploreJob;
      if (job.id !== latest.id || !job.model) return;
      this.currentJob = job;
      try {
        const req = JSON.parse(readFileSync(path.join(folder, "request.json"), "utf8")) as { session?: string };
        this.currentSession = req.session ?? null;
      } catch {
        this.currentSession = null;
      }
      try {
        const saved = JSON.parse(readFileSync(path.join(folder, "state.json"), "utf8")) as ExploreStatus;
        const merged: ExploreStatus = {
          ...EMPTY,
          ...saved,
          structuredGoal: saved.structuredGoal ?? job.structuredGoal ?? DEFAULT_GOAL,
          localNote: saved.localNote ?? job.localNote ?? "",
          budgetUsed: { ...EMPTY_BUDGET, ...(saved.budgetUsed ?? {}) },
        };
        const hb = this.readHeartbeat(folder);
        const info = this.computeHealth(merged, hb);
        this.state = {
          ...merged,
          lastHeartbeat: info.lastHb,
          lastActivityAt: info.lastAct,
          workerHealth: info.health,
        };
        this.lastUpdated = saved.updated ?? 0;
        this.lastHealth = info.health;
      } catch {
        this.state = {
          ...EMPTY,
          id: job.id,
          phase: "paused",
          stage: "paused",
          resumable: true,
          model: job.model,
          baseline: job.baseline,
          seed: job.seed,
          structuredGoal: job.structuredGoal ?? DEFAULT_GOAL,
          localNote: job.localNote ?? "",
          maxRounds: job.maxRounds,
          maxMinutes: job.maxMinutes,
          maxCloudRequests: job.maxCloudRequests ?? job.maxRounds * 3,
          maxConsecutiveFailures: job.maxConsecutiveFailures ?? 3,
          autoRecover: job.autoRecover ?? true,
          maxAutoRecoveries: job.maxAutoRecoveries ?? 2,
          budgetUsed: { ...EMPTY_BUDGET },
          stopDetail: "上次探索尚未寫入狀態，可按「續跑」繼續。",
        };
      }
    } catch {
      // No prior exploration saved yet.
    }
  }

  private readHeartbeat(folder: string): HeartbeatFile | null {
    try {
      return JSON.parse(readFileSync(path.join(folder, "heartbeat.json"), "utf8")) as HeartbeatFile;
    } catch {
      return null;
    }
  }

  private spawnWorker() {
    this.launchAt = Date.now();
    this.startPolling();
    try {
      const worker = startExploreWorker();
      worker.once("error", () => {
        this.update({
          ...this.state,
          phase: "failed",
          stage: "failed",
          reason: "WORKER_SPAWN_ERROR",
          stopDetail: "無法啟動背景探索程序。",
          resumable: true,
          workerHealth: "exited",
        });
      });
      worker.unref();
    } catch {
      this.update({
        ...this.state,
        phase: "failed",
        stage: "failed",
        reason: "PYTHON_NOT_FOUND",
        stopDetail: "找不到本機 Python 環境。",
        resumable: true,
        workerHealth: "exited",
      });
    }
  }

  private async handleWorkerLost(job: ExploreJob, folder: string, saved: ExploreStatus, pidDead: boolean) {
    if (this.recovering || this.pending) return;
    this.recovering = true;
    try {
      const used = { ...EMPTY_BUDGET, ...(saved.budgetUsed ?? {}) };
      const canAutoRecover =
        job.autoRecover === true &&
        saved.phase === "running" &&
        !NON_RECOVERABLE_REASONS.has(saved.reason) &&
        used.autoRecoveriesUsed < (job.maxAutoRecoveries ?? 2) &&
        used.roundsExecuted < job.maxRounds &&
        used.elapsedSeconds < job.maxMinutes * 60 &&
        used.cloudRequestsUsed < (job.maxCloudRequests ?? job.maxRounds * 3);

      if (canAutoRecover) {
        const session = randomUUID();
        const tmpReq = path.join(folder, `request-${session}.tmp`);
        await writeFile(tmpReq, JSON.stringify({ session, recovery: true }), "utf8");
        await rename(tmpReq, path.join(folder, "request.json"));
        this.currentSession = session;
        this.lastUpdated = -1;
        this.update({
          ...saved,
          phase: "running",
          stage: "initializing",
          reason: "",
          stopDetail: "",
          resumable: false,
          workerHealth: "active",
          currentStep: `偵測到背景程序意外中斷，正在進行第 ${used.autoRecoveriesUsed + 1}／${job.maxAutoRecoveries} 次有限自動復原…`,
        });
        this.spawnWorker();
        return;
      }

      const reason = pidDead ? "WORKER_EXITED_UNEXPECTEDLY" : "WORKER_HEARTBEAT_LOST";
      const hasBudget =
        used.roundsExecuted < job.maxRounds &&
        used.elapsedSeconds < job.maxMinutes * 60 &&
        used.cloudRequestsUsed < (job.maxCloudRequests ?? job.maxRounds * 3);
      const nextState: ExploreStatus & { session?: string } = {
        ...saved,
        phase: "paused",
        stage: "paused",
        reason,
        stopDetail: pidDead
          ? "背景探索程序已意外退出（未獲准或已用罄自動復原配額），已完成輪次與已消耗預算已保留，可檢視後手動續跑。"
          : "背景探索程序心跳超時失聯，已完成輪次與已消耗預算已保留，可檢視後手動續跑。",
        resumable: hasBudget,
        workerHealth: pidDead ? "exited" : "heartbeat_lost",
        currentStep: pidDead ? "工作者已意外退出" : "工作者心跳失聯",
        nextDecision: hasBudget ? "確認原因後可按「續跑上次探索」，不會重置已消耗預算。" : "預算已用罄，請檢視已完成候選。",
        updated: Date.now() / 1000,
      };
      const tmpState = path.join(folder, `state-lost-${randomUUID()}.tmp`);
      await writeFile(tmpState, JSON.stringify({ ...nextState, session: this.currentSession }, null, 2), "utf8");
      await rename(tmpState, path.join(folder, "state.json"));
      this.lastUpdated = nextState.updated;
      this.update(nextState);
    } catch {
      // Best-effort recovery state update
    } finally {
      this.recovering = false;
    }
  }

  private refresh() {
    const job = this.currentJob;
    if (!job || this.pending || this.recovering) return;
    const folder = path.join(exploreRoot, job.id);
    try {
      const saved = JSON.parse(readFileSync(path.join(folder, "state.json"), "utf8")) as ExploreStatus & { session?: string };
      if (this.currentSession && saved.session !== this.currentSession) {
        if (this.launchAt && Date.now() - this.launchAt > Math.max(startupGraceMs() * 2, 25_000) && this.state.phase === "running") {
          this.update({
            ...this.state,
            phase: "paused",
            stage: "paused",
            reason: "WORKER_START_TIMEOUT",
            stopDetail: "背景探索程序尚未回報啟動，可點擊「續跑」重試。",
            resumable: true,
            workerHealth: "heartbeat_lost",
          });
        }
        return;
      }
      const hb = this.readHeartbeat(folder);
      const nextPhase = this.state.phase === "pausing" && saved.phase === "running" ? "pausing" : saved.phase;
      const { session: _ignored, ...clean } = saved;
      const merged: ExploreStatus = {
        ...EMPTY,
        ...clean,
        phase: nextPhase,
        stage: hb?.stage && nextPhase === "running" ? hb.stage : (clean.stage ?? "idle"),
        structuredGoal: clean.structuredGoal ?? job.structuredGoal ?? DEFAULT_GOAL,
        localNote: clean.localNote ?? job.localNote ?? "",
        budgetUsed: { ...EMPTY_BUDGET, ...(clean.budgetUsed ?? {}) },
      };
      const healthInfo = this.computeHealth(merged, hb);
      merged.lastHeartbeat = healthInfo.lastHb;
      merged.lastActivityAt = healthInfo.lastAct;
      merged.workerHealth = healthInfo.health;

      if ((nextPhase === "running" || nextPhase === "pausing") && (healthInfo.pidDead || healthInfo.stale)) {
        void this.handleWorkerLost(job, folder, merged, healthInfo.pidDead);
        return;
      }

      if (saved.updated === this.lastUpdated && nextPhase === this.state.phase && healthInfo.health === this.lastHealth) {
        return;
      }
      this.lastUpdated = saved.updated ?? Date.now() / 1000;
      this.update(merged);
    } catch {
      // state.json may not be written yet on first tick.
    }
  }

  async start(raw: unknown, confirm: (detail: string) => Promise<boolean>): Promise<ExploreStatus> {
    if (this.pending || this.active || this.recovering) {
      throw new Error("已有進行中的 AI 自主訓練，請先暫停或等待完成。");
    }
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("探索設定格式無效。");
    const input = raw as Record<string, unknown>;
    const baseline = input.baseline === "R1" ? "R1" : "";
    const structuredGoal = validateStructuredGoal(input.structuredGoal);
    const localNote = typeof input.localNote === "string" ? input.localNote.trim() : "";
    if (localNote.length > 1200) throw new Error("本機備註不得超過 1,200 字。");
    const model = typeof input.model === "string" ? input.model.trim() : "";
    const maxRounds = input.maxRounds;
    const maxMinutes = input.maxMinutes;
    const maxCloudRequests = input.maxCloudRequests;
    const maxConsecutiveFailures = input.maxConsecutiveFailures;
    const autoRecover = input.autoRecover === true;
    const maxAutoRecoveries = input.maxAutoRecoveries;

    if (!baseline) throw new Error("第一版僅支援以凍結基準 R1 開始探索。");
    if (!/^[a-zA-Z0-9_.-]{1,80}$/.test(model)) throw new Error("請選擇有效的高科 iAI 規劃模型。");
    if (typeof maxRounds !== "number" || !Number.isInteger(maxRounds) || maxRounds < 1 || maxRounds > 50) {
      throw new Error("輪數上限須為 1 到 50 輪。");
    }
    if (typeof maxMinutes !== "number" || !Number.isInteger(maxMinutes) || maxMinutes < 1 || maxMinutes > 2880) {
      throw new Error("總時間上限須為 1 到 2,880 分鐘（最高 48 小時，支援 24 小時長跑）。");
    }
    if (typeof maxCloudRequests !== "number" || !Number.isInteger(maxCloudRequests) || maxCloudRequests < 1 || maxCloudRequests > 200) {
      throw new Error("雲端請求上限須為 1 到 200 次。");
    }
    if (typeof maxConsecutiveFailures !== "number" || !Number.isInteger(maxConsecutiveFailures) || maxConsecutiveFailures < 1 || maxConsecutiveFailures > 10) {
      throw new Error("連續失敗上限須為 1 到 10 次。");
    }
    if (typeof maxAutoRecoveries !== "number" || !Number.isInteger(maxAutoRecoveries) || maxAutoRecoveries < 0 || maxAutoRecoveries > 5) {
      throw new Error("意外中斷自動復原上限須為 0 到 5 次。");
    }

    this.pending = true;
    try {
      const detail = [
        `基準：R1（主分折 20260914 凍結開發集 OOF，0 次基礎模型重訓）`,
        `規劃模型：高科 iAI（${model}）`,
        `預算：最多 ${maxRounds} 輪 · 最多 ${maxMinutes} 分鐘（${(maxMinutes / 60).toFixed(1)} 小時）· 雲端請求上限 ${maxCloudRequests} 次 · 連續失敗上限 ${maxConsecutiveFailures} 次`,
        `意外中斷自動復原：${autoRecover ? `允許（最多 ${maxAutoRecoveries} 次）` : "停用（中斷即停待人工續跑）"}`,
        `外送範圍：僅送出結構化目標、核准工具規格、模型代號、群組彙總與固定錯誤碼；本機備註、逐筆病例、病患識別、OOF 快取與本機路徑皆留在本機。`,
        `結構化目標：${summarizeGoalText(structuredGoal)}`,
      ].join("\n");
      if (!await confirm(detail)) return this.state;

      const id = `explore-${randomUUID()}`;
      const folder = path.join(exploreRoot, id);
      await mkdir(folder, { recursive: true });
      const syntheticPath = process.env.ESUR_ELECTRON_TEST === "1" ? process.env.ESUR_EXPLORE_SYNTHETIC_OOF : undefined;
      const testCloudEndpoint = process.env.ESUR_ELECTRON_TEST === "1" ? process.env.ESUR_EXPLORE_CLOUD_URL : undefined;
      const job: ExploreJob = {
        id,
        baseline,
        seed: "20260914",
        structuredGoal,
        localNote,
        model,
        maxRounds,
        maxMinutes,
        maxCloudRequests,
        maxConsecutiveFailures,
        autoRecover,
        maxAutoRecoveries,
        sourceMode: syntheticPath ? "synthetic" : "real_r1",
        ...(syntheticPath ? { syntheticPath } : {}),
        ...(testCloudEndpoint ? { testCloudEndpoint } : {}),
      };
      const session = randomUUID();
      await writeFile(path.join(folder, "job.json"), JSON.stringify(job, null, 2), { encoding: "utf8", flag: "wx" });
      await writeFile(path.join(folder, "request.json"), JSON.stringify({ session }), "utf8");
      const tmpLatest = path.join(exploreRoot, `latest-${session}.tmp`);
      await writeFile(tmpLatest, JSON.stringify({ id }), "utf8");
      await rename(tmpLatest, latestPointer);

      this.currentJob = job;
      this.currentSession = session;
      this.lastUpdated = -1;
      this.update({
        ...EMPTY,
        id,
        phase: "running",
        stage: "initializing",
        model,
        baseline,
        seed: job.seed,
        structuredGoal,
        localNote,
        maxRounds,
        maxMinutes,
        maxCloudRequests,
        maxConsecutiveFailures,
        autoRecover,
        maxAutoRecoveries,
        budgetUsed: { ...EMPTY_BUDGET },
        workerHealth: "active",
        currentStep: "正在啟動背景探索程序…",
      });
      this.spawnWorker();
      return this.state;
    } finally {
      this.pending = false;
    }
  }

  async pause(): Promise<ExploreStatus> {
    if (!this.currentJob || !this.currentSession || !this.active) return this.state;
    const folder = path.join(exploreRoot, this.currentJob.id);
    const marker = path.join(folder, `pause-${this.currentSession.replaceAll("-", "")}`);
    await writeFile(marker, "", "utf8");
    if (this.state.phase === "running") {
      this.update({ ...this.state, phase: "pausing", currentStep: "已要求暫停，待本步完成後停下…" });
    }
    return this.state;
  }

  async resume(confirm: (detail: string) => Promise<boolean>): Promise<ExploreStatus> {
    if (this.pending || this.active || this.recovering) {
      throw new Error("目前探索正在執行或復原中，不可重複啟動第二個工作者。");
    }
    const job = this.currentJob;
    if (!job || !this.state.resumable) throw new Error("目前沒有可續跑的 AI 自主訓練任務。");
    if (isPidAlive(this.state.workerPid)) {
      throw new Error("前一個背景探索工作者仍在執行中，請稍候再試。");
    }

    this.pending = true;
    try {
      const used = this.state.budgetUsed;
      const detail = [
        `接續任務：${job.id}（不會重置已消耗預算，並於啟動前核對資料／分折／快取／規則／設定指紋）`,
        `鎖定模型：高科 iAI（${job.model}） · 基準：${job.baseline}（${job.seed}）`,
        `已消耗預算：輪數 ${used.roundsExecuted}／${job.maxRounds} · 時間 ${Math.round(used.elapsedSeconds)} 秒／${job.maxMinutes} 分鐘 · 雲端請求 ${used.cloudRequestsUsed}／${job.maxCloudRequests} 次`,
        `結構化目標：${summarizeGoalText(job.structuredGoal)}`,
      ].join("\n");
      if (!await confirm(detail)) return this.state;

      const folder = path.join(exploreRoot, job.id);
      const session = randomUUID();
      const tmpReq = path.join(folder, `request-${session}.tmp`);
      await writeFile(tmpReq, JSON.stringify({ session, recovery: false }), "utf8");
      await rename(tmpReq, path.join(folder, "request.json"));

      this.currentSession = session;
      this.lastUpdated = -1;
      this.update({
        ...this.state,
        phase: "running",
        stage: "initializing",
        reason: "",
        stopDetail: "",
        resumable: false,
        workerHealth: "active",
        currentStep: "正在核對指紋並續跑 AI 自主訓練…",
      });
      this.spawnWorker();
      return this.state;
    } finally {
      this.pending = false;
    }
  }
}
