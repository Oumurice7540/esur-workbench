import { useState } from "react";
import type { ExperimentReview, TrainingGoalRecord } from "../shared/api";
import { shortReference } from "./workspace-sections";

const measures = { f1: "F1", recall: "Recall", precision: "Precision", ap: "AP" } as const;
const display = (value: unknown) => value == null ? "預設" : Array.isArray(value) ? value.join("、") : String(value);
const options: Record<string, string> = {
  engine: "模型", action: "組合方式", members: "成員", trees: "樹數", depth: "深度", l2: "L2", weight: "陽性權重",
  typing: "型態", ablation: "消融", preprocessing: "前處理",
};

export function ExperimentReviewPanel({ job }: { job: TrainingGoalRecord }) {
  const candidates = job.candidates.filter(candidate => candidate.metrics !== null);
  const [left, setLeft] = useState(candidates[0]?.ref ?? "");
  const [right, setRight] = useState(job.winner ?? "");
  const [review, setReview] = useState<ExperimentReview>();
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);

  async function replay() {
    setBusy(true);
    setReview(undefined);
    setProblem("");
    try {
      setReview(await window.esur.autonomousReview(job.id, left, right));
    } catch (failure) {
      setProblem(failure instanceof Error ? failure.message : "無法重現實驗。");
    } finally {
      setBusy(false);
    }
  }

  return <section aria-label="實驗審查與重現">
    <h3>實驗審查與重現</h3>
    <div className="training-actions">
      {([["基準候選", left, setLeft], ["比較候選", right, setRight]] as const).map(([label, value, select]) =>
        <label className="control" key={label}>{label}
          <select value={value} disabled={busy} onChange={event => { select(event.target.value); setReview(undefined); }}>
            {candidates.map((row, index) =>
              <option key={row.ref} value={row.ref}>{index + 1} · {row.recipe.action === "fit" ? row.recipe.engine : row.recipe.action} · {shortReference(row.ref)}</option>)}
          </select>
        </label>)}
      <button type="button" disabled={busy || !left || !right} onClick={replay}>{busy ? "正在重現" : "重現並核對"}</button>
    </div>
    {problem && <p role="alert">{problem}</p>}
    {review && <>
      <p role="status">核對通過 · {review.candidates_verified} 個候選 OOF · 病患分折、選模與保留集重載一致</p>
      <p>{review.sealed_files == null ? "此任務完成時尚未產生檔案封存清單。" : `已核對 ${review.sealed_files} 個封存檔案指紋。`}
        {" · "}{review.runtime_matches && review.source_matches ? "原執行版本一致" : "目前環境或程式版本與原執行不同"}</p>
      <div className="records-scroll research-table">
        <table>
          <caption>開發 OOF 比較</caption>
          <thead><tr><th>指標</th><th>基準候選</th><th>比較候選</th><th>差值</th></tr></thead>
          <tbody>{Object.entries(measures).map(([key, label]) => {
            const metric = key as keyof typeof measures;
            return <tr key={key}><td>{label}</td><td>{review.left.metrics?.[metric].toFixed(5)}</td>
              <td>{review.right.metrics?.[metric].toFixed(5)}</td>
              <td>{review.deltas[metric] >= 0 ? "+" : ""}{review.deltas[metric].toFixed(5)}</td></tr>;
          })}</tbody>
        </table>
      </div>
      <p>救回 {review.paired.rescued} 筆 · 新增漏判 {review.paired.added_fn} 筆
        {" · "}修正誤報 {review.paired.corrected_fp} 筆 · 新增誤報 {review.paired.added_fp} 筆</p>
      <h4>設定差異</h4>
      <p>門檻 {review.left.threshold?.toFixed(6)} → {review.right.threshold?.toFixed(6)}</p>
      {Object.keys(review.recipe_changes).length ?
        <ul>{Object.entries(review.recipe_changes).map(([key, [a, b]]) =>
          <li key={key}>{options[key] ?? key}　{display(a)} → {display(b)}</li>)}</ul> : <p>候選設定相同。</p>}
    </>}
  </section>;
}
