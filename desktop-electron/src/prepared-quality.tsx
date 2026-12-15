import type { PreparedQuality } from "../shared/api";

const expectedLabel = { binary: "0／1", numeric: "數值", text: "文字", unknown: "未固定" } as const;
const number = (value: number) => value.toLocaleString();

export function PreparedQualityReport({ report, rows }: { report: PreparedQuality; rows: number }) {
  const { shift, duplicates } = report;
  const profiles = [...report.columns].sort((a, b) =>
    Number(b.mixed || b.invalid > 0) - Number(a.mixed || a.invalid > 0) || b.missing - a.missing);
  const duplicateLabel = duplicates.method === "encounter" ? "重複就診候選" : "同病患、同特徵值疑似重複";
  return <details className="prepared-quality">
    <summary>資料品質報告</summary>
    <ul className="quality-counts">
      <li>疑似位移 {number(shift.count)} 筆</li>
      <li>{duplicateLabel} {number(duplicates.groups)} 組</li>
      <li>標籤衝突 {number(duplicates.conflictingGroups)} 組</li>
      <li>混合型態 {number(report.mixedColumns)} 欄</li>
      <li>整欄缺失 {number(report.emptyColumns)} 欄 · 共 {number(report.missingCells)} 個缺失儲存格</li>
    </ul>
    <details>
      <summary>疑似位移</summary>
      {shift.examples.length > 0 && <div className="quality-table markdown-table">
        <table aria-label="疑似位移來源列">
          <thead><tr><th>來源列</th><th>疑似位移</th><th>型態證據</th></tr></thead>
          <tbody>{shift.examples.map(item => <tr key={item.row}>
            <td>{item.row}</td><td>{item.shift === "left" ? "左移一欄" : "右移一欄"}</td>
            <td>{item.columns.join("、")} · 型態淨改善 {item.netImprovement} 格</td>
          </tr>)}</tbody>
        </table>
      </div>}
      {shift.count > shift.examples.length && <p>顯示前 {shift.examples.length} 筆。</p>}
    </details>
    <details>
      <summary>重複與標籤衝突</summary>
      {duplicates.method === "encounter" && (
        <p className="muted">重複 {number(duplicates.extraRows)} 筆 · 缺識別值 {number(duplicates.withoutEncounterId)} 筆</p>
      )}
      {duplicates.examples.length > 0 && <div className="quality-table markdown-table">
        <table aria-label="可疑重複來源列">
          <thead><tr><th>來源列</th><th>組內筆數</th><th>標籤</th></tr></thead>
          <tbody>{duplicates.examples.map(item => <tr key={item.rows[0]}>
            <td>{item.rows.join("、")}{item.size > item.rows.length && "… "}</td>
            <td>{number(item.size)}</td><td>{item.conflictingLabels ? "衝突" : "一致"}</td>
          </tr>)}</tbody>
        </table>
      </div>}
      {duplicates.groups > duplicates.examples.length && <p>顯示前 {duplicates.examples.length} 組。</p>}
    </details>
    <details>
      <summary>各欄缺失與型態（{report.columns.length} 欄）</summary>
      <div className="quality-table markdown-table">
        <table aria-label="欄位缺失與型態">
          <thead><tr><th>欄名</th><th>缺失</th><th>數值／文字</th><th>型態提示</th><th>來源列範例</th></tr></thead>
          <tbody>{profiles.map(item => <tr key={item.name}>
            <th scope="row">{item.name}</th>
            <td>{number(item.missing)}（{(100 * item.missing / rows).toFixed(1)}%）</td>
            <td>{number(item.numeric)}／{number(item.text)}</td>
            <td>{expectedLabel[item.expected]}{item.mixed && " · 混合"}
              {item.invalid > 0 && ` · ${number(item.invalid)} 格待核對`}</td>
            <td>{item.exampleRows.join("、") || "—"}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </details>
  </details>;
}
