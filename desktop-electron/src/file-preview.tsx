import { useEffect, useLayoutEffect, useRef, useState, type FormEvent } from "react";
import { ChevronLeft, ChevronRight, FileSpreadsheet, FileText, X } from "lucide-react";
import type { GridWindow, PreviewInfo } from "../shared/api";

function columnLabel(index: number) {
  let label = "";
  for (let value = index + 1; value > 0; value = Math.floor((value - 1) / 26)) {
    label = String.fromCharCode(65 + (value - 1) % 26) + label;
  }
  return label;
}

function errorMessage(error: unknown) {
  return error instanceof Error
    ? error.message.replace(/^Error invoking remote method '[^']+':\s*(?:Error:\s*)?/, "")
    : "無法載入預覽。";
}

function PositionPicker({ value, maximum, label, previous, next, change, disabled }: {
  value: number; maximum: number; label: string; previous: string; next: string;
  change(value: number): void; disabled: boolean;
}) {
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const position = Number(new FormData(event.currentTarget).get("position"));
    if (Number.isSafeInteger(position) && position >= 1 && position <= maximum) change(position);
  }
  return <div className="row-controls">
    <button type="button" className="icon-button" aria-label={previous} title={previous}
      disabled={disabled || value <= 1} onClick={() => change(value - 1)}><ChevronLeft size={16} /></button>
    <form onSubmit={submit} className="row-jump">
      <input key={value} name="position" type="number" aria-label={label} min={1} max={maximum}
        required defaultValue={value} disabled={disabled || !maximum} />
      <span>／{maximum.toLocaleString()}</span>
    </form>
    <button type="button" className="icon-button" aria-label={next} title={next}
      disabled={disabled || value >= maximum} onClick={() => change(value + 1)}><ChevronRight size={16} /></button>
  </div>;
}

function SheetPreview({ file, activeRow, disabled, select }: {
  file: PreviewInfo; activeRow: number; disabled: boolean; select(position: number): void;
}) {
  const [sheet, setSheet] = useState(0);
  const [localRow, setLocalRow] = useState(1);
  const [block, setBlock] = useState<GridWindow | null>(null);
  const [error, setError] = useState("");
  const [firstVisible, setFirstVisible] = useState(0);
  const [viewportHeight, setViewportHeight] = useState(640);
  const scrolling = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null);
  const linked = file.linked && sheet === 0;
  const position = linked ? activeRow : localRow;
  const loadedSheet = useRef(-1);
  const rowHeight = 28;
  const from = Math.max(0, firstVisible - 4);
  const anchor = Math.floor(from / 24) * 24 + 1;

  const loadedVersion = sheet === 0 ? `${file.loadedRows ?? 0}:${file.loading ? 1 : 0}` : "static";

  useEffect(() => {
    let cancelled = false;
    setError("");
    window.esur.previewGrid(file.id, sheet, anchor).then(next => {
      if (cancelled) return;
      loadedSheet.current = sheet;
      setBlock(next);
    }).catch(failure => {
      if (!cancelled) setError(errorMessage(failure));
    });
    return () => { cancelled = true; };
  }, [file.id, sheet, anchor, loadedVersion]);

  const current = loadedSheet.current === sheet ? block : null;
  const total = current?.total ?? 0;
  const rowBeforeHeader = current?.rowBeforeHeader;
  const headerHeight = (rowBeforeHeader ? 3 : 2) * rowHeight;
  useLayoutEffect(() => {
    const viewport = scrolling.current;
    if (!viewport) return;
    const measure = () => setViewportHeight(viewport.clientHeight);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(viewport);
    return () => observer.disconnect();
  }, [sheet, total]);
  useLayoutEffect(() => {
    const viewport = scrolling.current;
    if (!viewport || total === 0) return;
    const desired = (position - 1) * rowHeight;
    if (desired < viewport.scrollTop || desired + headerHeight + rowHeight > viewport.scrollTop + viewport.clientHeight) {
      viewport.scrollTop = Math.max(0, desired - 2 * rowHeight);
    }
  }, [position, sheet, total, headerHeight]);

  const change = (target: number) => linked ? select(target) : setLocalRow(target);
  const to = Math.min(total, firstVisible + Math.ceil(viewportHeight / rowHeight) + 4);

  return <>
    <div className="preview-tools">
      {file.sheets.length > 1 && <label className="control">工作表
        <select aria-label="工作表" value={sheet} onChange={event => {
          setSheet(Number(event.target.value));
          setLocalRow(1);
          setFirstVisible(0);
          if (scrolling.current) scrolling.current.scrollLeft = 0;
        }}>{file.sheets.map((name, index) => <option key={name} value={index}>{name}</option>)}</select>
      </label>}
      {current && <div className="sheet-controls">
        <form className="row-jump" onSubmit={event => {
          event.preventDefault();
          const row = Number(new FormData(event.currentTarget).get("position"));
          if (Number.isSafeInteger(row) && row >= 1 && row <= total) {
            if (row === position && scrolling.current) scrolling.current.scrollTop = (row - 1) * rowHeight;
            change(row);
          }
        }}>
          <span>跳到列</span>
          <input key={`${sheet}-${position}`} name="position" type="number" aria-label="預覽資料列"
            min={1} max={total} required defaultValue={position} disabled={disabled || !total} />
        </form>
        <span>
          {current.total.toLocaleString()} 筆{current.loading || (sheet === 0 && file.loading) ? "（載入中…）" : ""} · {current.headers.length.toLocaleString()} 欄
        </span>
      </div>}
      {current && current.headers.length > 3 && <small>可左右捲動查看其餘欄位</small>}
    </div>
    {error ? <p className="preview-feedback" role="alert">{error}</p>
      : !current ? <p className="preview-feedback" role="status">載入工作表…</p>
      : <div className="sheet-scroll" ref={scrolling} tabIndex={0} aria-label="工作表，可上下左右拖曳"
        onScroll={event => setFirstVisible(Math.floor(event.currentTarget.scrollTop / rowHeight))}
        onPointerDown={event => {
          if ((event.button !== 0 && event.button !== 1) || event.shiftKey
              || !(event.target instanceof Element) || !event.target.closest("td")) return;
          event.preventDefault();
          const viewport = event.currentTarget;
          drag.current = { x: event.clientX, y: event.clientY, left: viewport.scrollLeft, top: viewport.scrollTop };
          viewport.setPointerCapture(event.pointerId);
        }}
        onPointerMove={event => {
          if (!drag.current) return;
          event.currentTarget.scrollLeft = drag.current.left + drag.current.x - event.clientX;
          event.currentTarget.scrollTop = drag.current.top + drag.current.y - event.clientY;
        }}
        onLostPointerCapture={() => { drag.current = null; }}>
        <table className="sheet-grid" aria-label="工作表內容">
          <thead>
            <tr><th aria-label="列號" />{current.headers.map((_, index) =>
              <th scope="col" key={index}>{columnLabel(index)}</th>)}</tr>
            {rowBeforeHeader && <tr>
              <th scope="row">1</th>
              {current.headers.map((_, index) =>
                <td key={index} title={rowBeforeHeader[index] || undefined}>{rowBeforeHeader[index] ?? ""}</td>)}
            </tr>}
            <tr><th>{current.headerRow}</th>{current.headers.map((name, index) =>
              <th scope="col" key={index} title={name}>{name || columnLabel(index)}</th>)}</tr>
          </thead>
          <tbody>
            {from > 0 && <tr className="sheet-spacer" aria-hidden="true">
              <td colSpan={current.headers.length + 1} style={{ height: from * rowHeight }} /></tr>}
            {Array.from({ length: Math.max(0, to - from) }, (_, offset) => {
            const row = from + offset + 1;
            const source = current.rows[row - current.first];
            if (!source) return <tr key={row} aria-hidden="true"><td colSpan={current.headers.length + 1} /></tr>;
            const { number, cells } = source;
            return <tr key={row} data-current={position === row}>
              <th scope="row"><button type="button" aria-label={`預覽第 ${row} 筆`} aria-pressed={position === row}
                disabled={disabled} onClick={() => change(row)}>{number}</button></th>
              {current.headers.map((_, column) => <td key={column} title={cells[column] || undefined}>
                {cells[column] ?? ""}
              </td>)}
            </tr>;
            })}
            {to < total && <tr className="sheet-spacer" aria-hidden="true">
              <td colSpan={current.headers.length + 1} style={{ height: (total - to) * rowHeight }} /></tr>}
          </tbody>
        </table>
      </div>}
  </>;
}

function DocumentPreview({ file }: { file: PreviewInfo }) {
  const [page, setPage] = useState(1);
  const [fit, setFit] = useState(true);
  const [content, setContent] = useState<string | null>(null);
  const [error, setError] = useState("");
  const scrolling = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let cancelled = false;
    setContent(null);
    setError("");
    const request = file.kind === "text" ? window.esur.previewText(file.id) : window.esur.previewImage(file.id, page);
    request.then(value => {
      if (!cancelled) setContent(value);
    }).catch(failure => {
      if (!cancelled) setError(errorMessage(failure));
    });
    return () => { cancelled = true; };
  }, [file.id, file.kind, page]);
  return <>
    {file.kind === "pages" && <div className="preview-tools sheet-controls">
      <PositionPicker value={page} maximum={file.pages} label="預覽頁碼" previous="上一頁" next="下一頁"
        change={next => { setPage(next); if (scrolling.current) scrolling.current.scrollTop = 0; }} disabled={false} />
      <button type="button" className="preview-zoom" aria-pressed={!fit}
        onClick={() => setFit(!fit)}>{fit ? "放大" : "適合寬度"}</button>
    </div>}
    <div className="document-scroll" ref={scrolling}>
      {error ? <p className="preview-feedback" role="alert">{error}</p>
        : content === null ? <p className="preview-feedback" role="status">載入文件…</p>
        : file.kind === "text" ? <pre>{content}</pre>
        : <img className={fit ? "page-fit" : undefined} src={content} alt={`第 ${page} 頁`} />}
    </div>
  </>;
}

export function FilePreview({ file, activeRow, disabled, select, close }: {
  file: PreviewInfo; activeRow: number; disabled: boolean; select(position: number): void; close(): void;
}) {
  const Icon = file.kind === "grid" ? FileSpreadsheet : FileText;
  return <aside className="dataset-preview" id="dataset-preview" aria-label="資料預覽"
    onKeyDown={event => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      close();
    }}>
    <header className="preview-header">
      <Icon size={19} />
      <h2>資料預覽</h2>
      <button type="button" className="icon-button" aria-label="關閉資料預覽" title="關閉資料預覽"
        autoFocus onClick={close}><X size={17} /></button>
    </header>
    <div className="preview-file">
      <strong title={file.name}>{file.name}</strong>
      <span>唯讀</span>
    </div>
    {file.notice && <p className="preview-feedback">{file.notice}</p>}
    {file.kind === "grid"
      ? <SheetPreview key={file.id} file={file} activeRow={activeRow} disabled={disabled} select={select} />
      : <DocumentPreview key={file.id} file={file} />}
  </aside>;
}
