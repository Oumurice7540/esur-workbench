import { useEffect, useState } from "react";
import type { GoalRecipe, TrainingGoalRecord } from "../shared/api";
import { ExperimentReviewPanel } from "./experiment-review";
import { shortReference as short } from "./workspace-sections";

const phases: Record<string, string> = {
  ready: "待啟動", running: "執行中", paused: "已暫停", interrupted: "背景程序中斷",
  planner_failed: "規劃請求失敗", complete: "已交付", failed: "執行失敗",
  no_feasible_model: "沒有符合限制的候選", time_limit: "時間用盡", fit_limit: "擬合預算用盡",
};
export const goalPhase = (job: TrainingGoalRecord) => job.pause_requested ? "等待安全暫停" : phases[job.phase] ?? job.phase;
const stages: Record<string, string> = {
  split: "固定病患分組", baseline: "訓練固定基準", planning: "規劃下一輪",
  candidate: "評估候選", delivery: "產出模型與保留集評估", done: "交付完成",
};
const events: Record<string, string> = {
  run_started: "任務啟動", run_resumed: "從檢查點接續", baseline_evaluated: "基準已評估",
  baseline_frozen: "凍結 F1 參考值", request_started: "向規劃器請求新方案",
  proposal_saved: "已保存提案", proposal_rejected: "提案無效或重複", request_interrupted: "規劃請求中斷，已計入預算",
  request_failed: "規劃請求失敗", candidate_evaluated: "候選已評估", target_reached: "開發 OOF 達標",
  candidate_budget: "達候選上限", request_budget: "達規劃請求上限", planner_stop: "規劃器結束探索",
  winner_frozen: "凍結交付方案", run_completed: "保留集驗收及模型交付完成",
  paused: "在檢查點暫停", run_failed: "執行失敗", time_limit: "達時間上限", fit_limit: "達擬合上限",
  no_feasible_model: "沒有候選符合指標限制",
  candidate_unavailable: "候選不適用於這份資料",
  local_fallback: "改用本機規劃", local_proposal: "已保存本機提案",
};
const score = (value?: number | null) => value == null ? "—" : value.toFixed(5);
const elapsed = (seconds: number) => `${Math.floor(seconds / 60)} 分 ${Math.floor(seconds % 60)} 秒`;

function recipeText(recipe: GoalRecipe) {
  if (recipe.action !== "fit") {
    const [first, second] = recipe.members.map(short);
    return recipe.action === "route" ? `完整列 ${first}／有缺失列 ${second}` : `等權融合 ${first} ＋ ${second}`;
  }
  const labels: Record<string, string> = {
    median: "數值中位數補值", missing_flags: "缺失指示與缺失比例", protect_codes: "保留前導零代碼",
    signed_log: "帶符號對數衍生",
    numeric_only: "只用數值欄", categorical_only: "只用類別欄", drop_sparse: "排除高缺失欄",
  };
  const settings = [recipe.engine === "logistic" ? "邏輯迴歸" : recipe.engine];
  if (recipe.trees != null) settings.push(`${recipe.trees} 棵樹`, `深度 ${recipe.depth}`);
  settings.push(`L2 ${recipe.l2}`, `陽性權重 ${recipe.weight}`);
  for (const option of [recipe.preprocessing, recipe.typing, recipe.ablation]) {
    if (option && labels[option]) settings.push(labels[option]);
  }
  return settings.join(" · ");
}

export function GoalPanel({ selected, select, refreshToken, onBranch, onPredict }: {
  selected: string; select(id: string): void; refreshToken: number; onBranch(id: string): void;
  onPredict(id: string): Promise<unknown>;
}) {
  const [records, setRecords] = useState<TrainingGoalRecord[] | null>(null);
  const [problem, setProblem] = useState("");
  const [pending, setPending] = useState(false);
  const [revision, setRevision] = useState(0);
  const [project, setProject] = useState("");

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    let hasActive = false;
    const schedule = () => {
      if (cancelled || !hasActive || document.hidden) return;
      window.clearTimeout(timer);
      timer = window.setTimeout(refresh, 1800);
    };
    const refresh = async () => {
      try {
        const rows = await window.esur.autonomousGoals();
        if (!cancelled) {
          setRecords(rows);
          setProblem("");
          hasActive = rows.some(row => ["ready", "running"].includes(row.phase));
          schedule();
        }
      } catch {
        if (!cancelled) setProblem("無法讀取任務紀錄，請重新整理。");
      }
    };
    const onVisibility = () => {
      if (document.hidden) window.clearTimeout(timer);
      else if (hasActive) void refresh();
    };
    document.addEventListener("visibilitychange", onVisibility);
    void refresh();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [revision, selected, refreshToken]);

  const projects = new Map(records?.map(row => [row.project_id, row.project_title || row.project_id]) ?? []);
  const visible = records?.filter(row => !project || row.project_id === project);
  const job = visible?.find(row => row.id === selected)
    ?? visible?.find(row => ["ready", "running"].includes(row.phase)) ?? visible?.[0];
  const best = job?.candidates.reduce<NonNullable<typeof job>["candidates"][number] | undefined>(
    (lead, row) => !row.metrics || (lead?.metrics &&
      row.metrics[job.goal.objective] <= lead.metrics[job.goal.objective]) ? lead : row, undefined);
  async function run(action: () => Promise<unknown>) {
    setPending(true);
    setProblem("");
    try {
      await action();
      setRevision(value => value + 1);
    } catch (failure) {
      setProblem(failure instanceof Error ? failure.message : "操作失敗。");
    } finally {
      setPending(false);
    }
  }

  return <section className="panel" aria-label="AI 自主訓練任務">
    <div className="section-head">
      <h2>AI 自主訓練任務</h2>
      <button type="button" onClick={() => setRevision(value => value + 1)}>重新整理</button>
    </div>
    {!!visible?.length && <div className="training-actions">
      {!!projects.size && <label className="control">專案
        <select aria-label="專案" value={project} onChange={event => setProject(event.target.value)}>
          <option value="">全部專案</option>
          {[...projects].map(([id, title]) => <option key={id} value={id}>{title}</option>)}
        </select>
      </label>}
      <label className="control">任務紀錄
        <select value={job?.id ?? ""} onChange={event => select(event.target.value)}>
          {visible.map(row => <option key={row.id} value={row.id}>
            {new Date(row.created * 1000).toLocaleString("zh-TW")} · {row.goal.objective.toUpperCase()} · {short(row.id)}
          </option>)}
        </select>
      </label>
    </div>}
    {problem && <p role="alert">{problem}</p>}
    {records && !job && <p className="muted">尚無任務。</p>}
    {job && <>
      <div className="goal-header-bar">
        <h3>{job.goal.objective.toUpperCase()} · {job.goal.target == null ? "預算內最佳化" : `目標 ${score(job.goal.target)}`}</h3>
        <span className="goal-status-badge" role="status">
          {goalPhase(job)}
          {job.phase !== "complete" && stages[job.stage] ? ` · ${stages[job.stage]}` : ""}
          {job.goal_status === "met" ? " · 已達標" : job.goal_status === "unmet" ? " · 未達標" : ""}
        </span>
      </div>

      <div className="metric-grid four-col">
        <div className="metric emph">
          <span>最佳開發 OOF {job.goal.objective.toUpperCase()}</span>
          <strong>{score(best?.metrics?.[job.goal.objective])}</strong>
        </div>
        <div className="metric">
          <span>候選進度</span>
          <strong>{job.candidates.length}／{job.budget.candidates}</strong>
        </div>
        <div className="metric">
          <span>已用時間</span>
          <strong>{elapsed(job.elapsed)}</strong>
        </div>
        <div className="metric">
          <span>保留集 F1</span>
          <strong>{job.holdout ? score(job.holdout.f1) : "—"}</strong>
        </div>
      </div>

      <div className="training-actions goal-actions">
        {job.phase === "complete" && <button type="button" className="primary" disabled={pending}
          onClick={() => run(() => onPredict(job.id))}>選用此模型並前往預測</button>}
        {job.phase === "running" && !job.pause_requested &&
          <button type="button" disabled={pending} onClick={() => run(() => window.esur.autonomousControl(job.id, "pause"))}>暫停目標</button>}
        {job.resumable &&
          <button type="button" disabled={pending} onClick={() => run(() => window.esur.autonomousControl(job.id, "resume"))}>續跑目標</button>}
        {job.phase === "complete" &&
          <button type="button" disabled={pending} onClick={() => run(() => window.esur.autonomousOpenBundle(job.id))}>開啟模型套件</button>}
        {job.phase === "complete" &&
          <button type="button" disabled={pending} onClick={() => onBranch(job.id)}>從此任務建立分支</button>}
        {job.parent_id && <button type="button" onClick={() => select(job.parent_id!)}>查看原任務 {short(job.parent_id)}</button>}
      </div>

      {job.reason && job.reason !== job.phase && <p className="goal-meta-note">{job.reason}</p>}
      {job.stop_code && <p className="goal-meta-note">訓練停止原因　{events[job.stop_code] ?? job.stop_code}</p>}
      {job.pending && <p className="goal-meta-note">已保存的提案　{recipeText(job.pending)}</p>}

      <details className="goal-details">
        <summary>任務與資料細節</summary>
        {job.dataset_summary && <p>{job.project_title || job.project_id} · {job.dataset_summary.rows} 筆
          {" · "}{job.dataset_summary.groups} 個病患分組 · {job.dataset_summary.features} 個輸入</p>}
        <p>擬合 {job.fits}／{3 * job.budget.candidates + 2} · 規劃請求 {job.requests}／{job.budget.requests} · 時間上限 {job.budget.minutes} 分鐘
          {(job.planner_mode === "local" || job.local_fallback) ? ` · 本機規劃 ${job.local_proposals ?? 0} 個提案` : ""}
          {job.budget.min_recall == null ? "" : ` · Recall 下限 ${score(job.budget.min_recall)}`}
          {job.goal.max_f1_drop == null ? "" : ` · 基準 F1 ${score(job.goal_reference_f1)} · 最大 F1 降幅 ${score(job.goal.max_f1_drop)}`}
        </p>
        {job.quality_summary && <p>開發集健檢　缺失 {job.quality_summary.missing_cells} 格 · 混合型態 {job.quality_summary.mixed_columns} 欄
          {" · "}疑似位移 {job.quality_summary.suspected_shift_rows} 列 · 重複 {job.quality_summary.duplicate_rows} 列</p>}
      </details>
      {job.candidates.length > 0 && <div className="records-scroll research-table">
        <table><caption>開發 OOF 候選</caption>
          <thead><tr><th>候選</th><th>設定</th><th>各折欄數</th><th>F1</th><th>Recall</th><th>AP</th><th>選擇結果</th></tr></thead>
          <tbody>{job.candidates.map((row, index) => <tr key={row.ref}>
            <td>{index < 2 ? "基準 " : "候選 "}{short(row.ref)}</td><td>{recipeText(row.recipe)}</td>
            <td>{row.fold_feature_counts?.join("／") || "—"}</td>
            <td>{score(row.metrics?.f1)}</td><td>{score(row.metrics?.recall)}</td><td>{score(row.metrics?.ap)}</td>
            <td>{job.winner === row.ref ? "選定交付" : row.unavailable_code === "NO_FEATURES_AFTER_ABLATION"
              ? "此折沒有可用特徵" : row.unavailable_code === "ROUTING_GROUP_TOO_SMALL"
              ? "缺失分群筆數不足" : !row.metrics ? "未符合限制" : job.winner ? "未選定" : "已評估"}</td>
          </tr>)}</tbody>
        </table>
      </div>}
      {job.candidates.some(row => row.groups) && <details>
        <summary>開發 OOF 缺失分群</summary>
        <ul>{job.candidates.flatMap(row => Object.entries(row.groups ?? {}).map(([group, value]) =>
          <li key={`${row.ref}-${group}`}>{short(row.ref)} · {group === "complete" ? "完整列" : "有缺失列"}
            {" · "}{value.rows} 筆 · F1 {score(value.f1)} · Recall {score(value.recall)}</li>))}</ul>
      </details>}
      {job.holdout && <div>
        <h3>病患分組保留集{job.holdout_reused ? "（重複評估）" : ""}</h3>
        <p>F1 {score(job.holdout.f1)} · Recall {score(job.holdout.recall)} · AP {score(job.holdout.ap)}
          {" · "}誤報 {job.holdout.confusion_matrix.fp} · 漏判 {job.holdout.confusion_matrix.fn}</p>
      </div>}
      {job.phase === "complete" && <ExperimentReviewPanel key={job.id} job={job} />}
      {!!job.events?.length && <details>
        <summary>實驗時間線（{job.events.length}）</summary>
        <ol>{job.events.map(({ kind, elapsed: seconds, ref }, index) =>
          <li key={index}>{elapsed(seconds)} · {events[kind] ?? kind}{ref && ` · ${short(ref)}`}</li>)}</ol>
      </details>}
    </>}
  </section>;
}
