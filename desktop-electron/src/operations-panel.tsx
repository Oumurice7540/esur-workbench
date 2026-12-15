import { useEffect, useState } from "react";
import type { WorkspaceAnalysis, WorkspaceOperationsInfo } from "../shared/api";

const steps: Record<string, string> = {
  overview: "資料總覽", missing_summary: "缺失統計", quality_check: "資料健檢",
  role_mapping: "欄位角色建議", quality_pdf: "健檢 PDF",
};

export function OperationsPanel({ analysis, setAnalysis, openFile, openReport }: {
  analysis: WorkspaceAnalysis | null;
  setAnalysis(value: WorkspaceAnalysis): void;
  openFile(ref: string): Promise<void>;
  openReport(ref: string): Promise<void>;
}) {
  const [info, setInfo] = useState<WorkspaceOperationsInfo>();
  const [query, setQuery] = useState("");
  const [dataset, setDataset] = useState("");
  const [skill, setSkill] = useState("skill_data_quality");
  const [files, setFiles] = useState<string[]>([]);
  const [code, setCode] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [report, setReport] = useState("");
  const [busy, setBusy] = useState(false);

  const refresh = async () => setInfo(await window.esur.workspaceOperations());
  useEffect(() => { void refresh().catch(() => setError("無法讀取工作區工具。")); }, []);

  const activeDataset = dataset || info?.datasets.find(item => item.is_active)?.dataset_ref || "";
  const selectedSkill = info?.skills.find(item => item.id === skill);
  const matches = info?.files.filter(file => file.name.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase())) ?? [];

  async function perform(task: () => Promise<void>) {
    setBusy(true);
    setError("");
    try { await task(); }
    catch (failure) { setError(failure instanceof Error ? failure.message : "操作失敗。"); }
    finally { setBusy(false); }
  }

  return <section className="panel" aria-label="工具與技能">
    <div className="section-head"><h2>工具與技能</h2></div>
    {error && <p role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
    <h3>工作區檔案</h3>
    <div className="training-actions">
      <button type="button" disabled={busy} onClick={() => perform(async () => {
        const result = await window.esur.indexWorkspaceFolder();
        if (result) {
          setNotice(`已索引 ${result.indexed} 個檔案${result.limited ? "（達單次上限）" : ""}。`);
          await refresh();
        }
      })}>加入搜尋資料夾</button>
      <label className="control">搜尋檔名<input value={query} onChange={event => setQuery(event.target.value)} /></label>
    </div>
    {matches.length ? <div className="records-scroll research-table">
      <table>
        <thead><tr><th>檔案代號</th><th>本機檔名</th><th>操作</th></tr></thead>
        <tbody>{matches.map(file => <tr key={file.file_ref}><td>{file.file_ref}</td><td>{file.name}</td>
          <td>{file.format !== "json" && <button type="button" disabled={busy}
            onClick={() => perform(async () => { await openFile(file.file_ref); await refresh(); })}>預覽</button>}</td>
        </tr>)}</tbody>
      </table>
    </div> : <p>目前沒有符合的授權檔案。</p>}
    <h3>資料流程技能</h3>
    <div className="training-actions">
      <button type="button" disabled={busy} onClick={() => perform(async () => {
        const imported = await window.esur.importWorkspaceSkill();
        if (imported) { await refresh(); setSkill(imported.id); setNotice("技能已匯入。"); }
      })}>匯入技能 JSON</button>
      <label className="control">技能<select value={skill} onChange={event => setSkill(event.target.value)}>
        {info?.skills.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}
      </select></label>
      <label className="control">資料集<select value={activeDataset} onChange={event => setDataset(event.target.value)}>
        <option value="">選取已匯入資料</option>
        {info?.datasets.map(item => <option key={item.dataset_ref} value={item.dataset_ref}>{item.dataset_ref} · {item.rows} 筆</option>)}
      </select></label>
      <button type="button" disabled={busy || !selectedSkill || !activeDataset} onClick={() => perform(async () => {
        const result = await window.esur.runWorkspaceSkill(skill, activeDataset);
        const missing = result.rows_with_missing === undefined ? "" :
          ` ${result.rows_with_missing} 列有缺失，共 ${result.total_missing_cells} 格。`;
        setNotice(`已完成 ${result.completed_steps.map(step => steps[step]).join("、")}。${missing}`);
        setReport(result.artifact_ref ?? "");
      })}>執行技能</button>
      {report && <button type="button" onClick={() => perform(() => openReport(report))}>開啟健檢 PDF</button>}
    </div>
    {selectedSkill && <p>{selectedSkill.steps.map(step => steps[step]).join(" → ")}</p>}
    <h3>本機 Python 沙箱</h3>
    {info?.files.filter(file => ["csv", "xlsx", "json"].includes(file.format)).length ? <fieldset disabled={busy}>
      <legend>輸入檔案（最多五個）</legend>
      {info.files.filter(file => ["csv", "xlsx", "json"].includes(file.format)).map(file =>
        <label key={file.file_ref} className="training-actions"><input type="checkbox" checked={files.includes(file.file_ref)}
          disabled={files.length >= 5 && !files.includes(file.file_ref)}
          onChange={event => setFiles(previous => event.target.checked ? [...previous, file.file_ref]
            : previous.filter(ref => ref !== file.file_ref))} />{file.file_ref} · {file.name}</label>)}
    </fieldset> : null}
    <label className="control">Python 腳本<textarea rows={5} maxLength={2500} value={code} disabled={busy}
      placeholder={'save_summary({"結果": 2 + 2})'} onChange={event => setCode(event.target.value)} /></label>
    <button type="button" disabled={busy || !code.trim()} onClick={() => perform(async () => {
      const result = await window.esur.runWorkspaceAnalysis(files, code);
      if (result) setAnalysis(result);
    })}>檢查並執行腳本</button>
    {analysis && <section aria-label="本機分析結果">
      <h4>本機分析結果</h4>
      <p role="status">{analysis.ok ? "分析完成" : "分析未完成"} · {(analysis.elapsed_ms / 1000).toFixed(1)} 秒</p>
      {analysis.error && <pre>{analysis.error}</pre>}
      {Object.keys(analysis.summary).length > 0 && <pre>{JSON.stringify(analysis.summary, null, 2)}</pre>}
      {analysis.stdout && <pre>{analysis.stdout}</pre>}
      {analysis.artifacts.length > 0 && <button type="button"
        onClick={() => perform(() => window.esur.openWorkspaceAnalysis(analysis.id))}>開啟本機產物資料夾</button>}
    </section>}
  </section>;
}
