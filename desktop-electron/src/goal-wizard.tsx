import { useState } from "react";
import type { GoalBranch, GoalWizardResult, GoalWizardSettings, PreparedMapping, TrainingSource } from "../shared/api";
import type { TrainingDefaults } from "../shared/preferences";

const emptyMapping: PreparedMapping = { label: "", group: "", encounter: "", positive: null, negative: null };
const optionalNumber = (value: string) => value.trim() ? Number(value) : null;

export function GoalWizard({ source, mapping, excluded, branch, school, defaults, prechecked, onPick, onClose, onStarted }: {
  source: TrainingSource | null; mapping?: PreparedMapping; excluded: string[]; prechecked: boolean;
  branch: GoalBranch | null; school: boolean;
  defaults: TrainingDefaults;
  onPick(): Promise<TrainingSource | null>; onClose(): void; onStarted(id: string): void;
}) {
  const [file, setFile] = useState(source?.mode === "prepared" ? source : null);
  const [role, setRole] = useState(branch?.mapping ?? mapping ?? file?.schema?.mapping ?? emptyMapping);
  const [omit, setOmit] = useState(branch?.exclude ?? excluded);
  const [title, setTitle] = useState(branch?.project_title ?? "");
  const [mode, setMode] = useState<"local" | "hybrid">((branch ? branch.planner_mode : defaults.mode) === "hybrid" && school ? "hybrid" : "local");
  const [focus, setFocus] = useState("");
  const [objective, setObjective] = useState<"f1" | "recall">(branch?.goal.objective ?? defaults.objective);
  const [target, setTarget] = useState(String(branch?.goal.target ?? ""));
  const [drop, setDrop] = useState(String(branch ? branch.goal.max_f1_drop ?? "" : defaults.objective === "recall" ? defaults.maxF1Drop : ""));
  const [floor, setFloor] = useState(String(branch?.budget.min_recall ?? ""));
  const [candidateCount, setCandidateCount] = useState(String(branch?.budget.candidates ?? defaults.candidates));
  const [minutes, setMinutes] = useState(String(branch?.budget.minutes ?? defaults.minutes));
  const [requests, setRequests] = useState(String(branch?.budget.requests || defaults.requests));
  const [preview, setPreview] = useState<GoalWizardResult>();
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const [hasPriorCheck, setHasPriorCheck] = useState(prechecked && !branch && !!file);

  const columns = branch?.columns ?? file?.schema?.columns ?? [];
  const mapped = [role.label, role.group, role.encounter].filter(Boolean);
  const settings: GoalWizardSettings = {
    mapping: { ...role, positive: role.positive?.trim() || null, negative: role.negative?.trim() || null },
    exclude: omit.filter(name => !mapped.includes(name)), project_title: title,
    planner_mode: mode, focus,
    goal: { objective, target: optionalNumber(target), max_f1_drop: optionalNumber(drop) },
    budget: { candidates: Number(candidateCount), minutes: Number(minutes), requests: mode === "local" ? 0 : Number(requests),
      min_recall: optionalNumber(floor) },
  };
  const validFractions = [settings.goal.target, settings.goal.max_f1_drop, settings.budget.min_recall]
    .every(value => value === null || (Number.isFinite(value) && value >= 0 && value <= 1));
  const within = (value: number, min: number, max: number) => Number.isInteger(value) && min <= value && value <= max;
  const issues = [
    !file && !branch && "請先選擇 CSV 或 Excel。",
    !role.label && "請選擇結果欄。",
    !role.group && "請選擇病患分組欄。",
    mapped.length !== new Set(mapped).size && "每個欄位只能擔任一種角色。",
    (settings.mapping.positive !== null || settings.mapping.negative !== null)
      && (!settings.mapping.positive || !settings.mapping.negative || settings.mapping.positive === settings.mapping.negative)
      && "請填入不同的正類與負類值。",
    !validFractions && "達標值、最大 F1 降幅與最低 Recall 須介於 0 和 1。",
    objective === "recall" && settings.goal.max_f1_drop === null && "以 Recall 為目標時，請填最大 F1 降幅。",
    !within(settings.budget.candidates, 3, 20) && "候選數須為 3 到 20 的整數。",
    !within(settings.budget.minutes, 1, 1440) && "分鐘預算須為 1 到 1,440 的整數。",
    mode === "hybrid" && !within(settings.budget.requests, 1, 40) && "iAI 請求數須為 1 到 40 的整數。",
  ].filter(Boolean);
  const canCheck = !issues.length;

  function change(action: () => void) {
    action();
    setPreview(undefined);
    setProblem("");
  }
  async function run(action: () => Promise<void>) {
    setBusy(true);
    setProblem("");
    try { await action(); }
    catch (error) { setProblem(error instanceof Error ? error.message : "處理失敗。"); }
    finally { setBusy(false); }
  }

  return <section className="panel" aria-label="訓練精靈">
    <div className="section-head"><h2>{branch ? "建立實驗分支" : "訓練精靈"}</h2>
      <button type="button" disabled={busy} onClick={onClose}>關閉精靈</button></div>
    {problem && <p role="alert">{problem}</p>}
    <fieldset disabled={busy}>
      <legend>開發資料</legend>
      {!branch && <button type="button" onClick={() => run(async () => {
        const picked = await onPick();
        if (picked) change(() => { setFile(picked); setRole(picked.schema?.mapping ?? emptyMapping); setOmit([]); setHasPriorCheck(false); });
      })}>選擇 CSV 或 Excel</button>}
      <p className="muted">{branch ? `原任務 ${branch.id}` : file?.name ?? "尚未選擇資料"}</p>
      <label className="control">專案名稱<input maxLength={64} value={title} disabled={!!branch?.project_title}
        onChange={event => change(() => setTitle(event.target.value))} /></label>
      {!!columns.length && <>
        <div className="training-actions">
          {([["結果欄", "label"], ["病患分組欄", "group"], ["就診識別欄（選用）", "encounter"]] as const).map(([label, field]) =>
            <label className="control" key={field}>{label}
              <select aria-label={label} value={role[field]} required={field !== "encounter"} disabled={!!branch} onChange={event => change(() => {
                setHasPriorCheck(false);
                setRole({ ...role, [field]: event.target.value });
              })}>
                <option value="">請選擇</option>
                {columns.map(name => <option value={name} key={name}>{name}</option>)}
              </select>
            </label>)}
          <label className="control">自訂正類<input value={role.positive ?? ""} disabled={!!branch} placeholder="預設 1"
            onChange={event => change(() => { setHasPriorCheck(false); setRole({ ...role, positive: event.target.value }); })} /></label>
          <label className="control">自訂負類<input value={role.negative ?? ""} disabled={!!branch} placeholder="預設 0"
            onChange={event => change(() => { setHasPriorCheck(false); setRole({ ...role, negative: event.target.value }); })} /></label>
        </div>
        <details><summary>排除特徵（{settings.exclude.length} 欄）</summary>
          <div className="records-scroll">
            {columns.filter(name => !mapped.includes(name)).map(name => <label className="training-actions" key={name}>
              <input type="checkbox" checked={omit.includes(name)} onChange={event => change(() =>
                setOmit(event.target.checked ? [...omit, name] : omit.filter(item => item !== name)))} />{name}</label>)}
          </div>
        </details>
      </>}
    </fieldset>
    <fieldset disabled={busy}>
      <legend>目標與預算</legend>
      <div className="training-actions">
        <label className="control">規劃方式<select value={mode} onChange={event => change(() => setMode(event.target.value as typeof mode))}>
          <option value="local">本機規劃</option><option value="hybrid" disabled={!school}>iAI 混合規劃</option>
        </select></label>
        <label className="control">目標指標<select value={objective}
          onChange={event => change(() => setObjective(event.target.value as typeof objective))}>
          <option value="f1">F1</option><option value="recall">Recall</option>
        </select></label>
        <label className="control">優先變更<select value={focus} onChange={event => change(() => setFocus(event.target.value))}>
          <option value="">由規劃器選擇</option><option value="median">中位數補值</option>
          <option value="missing_flags">增加缺失指示</option><option value="signed_log">對數衍生欄</option>
          <option value="protect_codes">保留前導零代碼</option><option value="numeric_only">只用數值</option>
          <option value="categorical_only">只用類別</option><option value="drop_sparse">排除高缺失欄</option>
        </select></label>
        {([
          ["達標值", target, setTarget, 0, 1, "any"], ["最大 F1 降幅", drop, setDrop, 0, 1, "any"],
          ["最低 Recall", floor, setFloor, 0, 1, "any"], ["候選數", candidateCount, setCandidateCount, 3, 20, "1"],
          ["分鐘預算", minutes, setMinutes, 1, 1440, "1"],
          ...(mode === "hybrid" ? [["iAI 請求數", requests, setRequests, 1, 40, "1"] as const] : []),
        ] as const).map(([label, value, set, min, max, step]) =>
          <label className="control" key={label}>{label}<input type="number" min={min} max={max} step={step} value={value}
            onChange={event => change(() => set(event.target.value))} /></label>)}
      </div>
    </fieldset>
    {(file || branch) && !!issues.length && <ul className="form-issues" id="goal-form-issues" aria-live="polite">
      {issues.map(issue => <li key={String(issue)}>{issue}</li>)}
    </ul>}
    <div className="training-actions">
      <button type="button" disabled={!canCheck || busy} onClick={() => run(async () => {
        setPreview(await window.esur.autonomousWizard(branch?.id ?? "", settings));
      })} aria-describedby={issues.length ? "goal-form-issues" : undefined}>{hasPriorCheck ? "預覽本次分折" : "檢查資料與分折"}</button>
      {(preview || hasPriorCheck) && <button type="button" className="primary" disabled={!canCheck || busy} onClick={() => run(async () => {
        const checked = preview ?? await window.esur.autonomousWizard(branch?.id ?? "", settings);
        setPreview(checked);
        const result = await window.esur.autonomousStart(checked.ref);
        if (result) onStarted(result.id);
      })}>確認並開始訓練</button>}
    </div>
    {preview && <div role="status">
      <p>{preview.rows} 筆 · 陽性 {preview.positives} · 保留 {preview.features} 個特徵 · 擬合上限 {preview.max_fits}</p>
      <p>開發 {preview.dev_rows} 筆／{preview.folds} 折 · 病患分組保留集 {preview.holdout_rows} 筆</p>
      <p>自動排除欄位 {preview.auto_excluded.join("、")}</p>
      <p>開發集健檢　缺失 {preview.quality.missing_cells} 格 · 混合型態 {preview.quality.mixed_columns} 欄
        {" · "}疑似位移 {preview.quality.suspected_shift_rows} 列 · 重複 {preview.quality.duplicate_rows} 列</p>
    </div>}
  </section>;
}
