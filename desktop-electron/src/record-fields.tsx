import { useId, useState } from "react";
import type { RawFieldKind, RawFieldSpec, RowInfo } from "../shared/api";

const tabs = [
  { label: "基本與檢傷", groups: ["基本與檢傷"] },
  { label: "診斷與檢查", groups: ["診斷資訊", "影像與檢查", "處置紀錄", "會診紀錄"] },
  { label: "生命徵象", groups: ["生命徵象"] },
  { label: "檢驗", groups: ["檢驗結果"] },
];

const MISSING_MARKERS = new Set(["", "na", "n/a", "null", "none", "nan", "."]);
const NUMBER_RE = /^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/;
const BOUND_RE = /^(?:<=|>=|<|>|≤|≥)\s*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/;
const FLOAT32_MAX = 3.4028234663852886e38;
const KIND_LABEL: Record<RawFieldKind, string> = {
  numeric: "數值",
  binary: "0／1",
  categorical: "類別",
};

export interface EvaluatedField {
  name: string;
  label: string;
  group: string;
  kind: RawFieldKind;
  options?: string[];
  value: string;
  missing: boolean;
  invalid: boolean;
  error: string;
  modified: boolean;
}

export function evaluateFieldValue(kind: RawFieldKind, rawValue: string): { missing: boolean; invalid: boolean; error: string } {
  const trimmed = rawValue.trim();
  if (MISSING_MARKERS.has(trimmed.toLowerCase())) {
    return { missing: true, invalid: false, error: "" };
  }
  if (kind === "numeric") {
    if (BOUND_RE.test(trimmed)) return { missing: false, invalid: true, error: "請輸入確切數值，或留白。" };
    if (!NUMBER_RE.test(trimmed)) return { missing: false, invalid: true, error: "請輸入數值。" };
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed) || Math.abs(parsed) > FLOAT32_MAX) {
      return { missing: false, invalid: true, error: "數值超出模型支援範圍。" };
    }
    return { missing: false, invalid: false, error: "" };
  }
  if (trimmed === "__MISSING__") return { missing: true, invalid: false, error: "" };
  if (kind === "binary") {
    if (!NUMBER_RE.test(trimmed)) return { missing: false, invalid: true, error: "請輸入 0、1 或留白。" };
    const parsed = Number(trimmed);
    if (parsed !== 0 && parsed !== 1) return { missing: false, invalid: true, error: "請輸入 0、1 或留白。" };
    return { missing: false, invalid: false, error: "" };
  }
  if (trimmed === "__UNKNOWN__" || trimmed.startsWith("=") || /[\x00-\x1f]/.test(trimmed)) {
    return { missing: false, invalid: true, error: "請輸入來源代碼。" };
  }
  return { missing: false, invalid: false, error: "" };
}

export function buildManualRow(
  specs: RawFieldSpec[],
  values: Record<string, string>,
  baseline: Record<string, string> | null,
): {
  coverage: { filled: number; missing: number; invalid: number };
  fields: EvaluatedField[];
  modifiedCount: number;
} {
  let filled = 0;
  let missing = 0;
  let invalid = 0;
  let modifiedCount = 0;
  const fields: EvaluatedField[] = specs.map(spec => {
    const value = values[spec.name] ?? "";
    const status = evaluateFieldValue(spec.kind, value);
    if (status.invalid) invalid += 1;
    else if (status.missing) missing += 1;
    else filled += 1;
    const modified = baseline !== null && value !== (baseline[spec.name] ?? "");
    if (modified) modifiedCount += 1;
    return { ...spec, value, ...status, modified };
  });
  return { coverage: { filled, missing, invalid }, fields, modifiedCount };
}

function vitalSections<T extends { group: string }>(fields: T[]) {
  const vitals = fields.filter(field => field.group === "生命徵象");
  return Array.from({ length: Math.ceil(vitals.length / 6) }, (_, index) => ({
    title: `量測槽位 ${index + 1}`,
    fields: vitals.slice(index * 6, (index + 1) * 6),
  }));
}

export function RecordFields({ row, manualFields, manualCoverage, editable = false, disabled = false, onChange }: {
  row?: RowInfo;
  manualFields?: EvaluatedField[];
  manualCoverage?: { filled: number; missing: number; invalid: number };
  editable?: boolean;
  disabled?: boolean;
  onChange?(name: string, value: string): void;
}) {
  const id = useId();
  const [active, setActive] = useState(0);

  const coverage = editable && manualCoverage ? manualCoverage : row!.coverage;
  const totalCount = editable && manualFields ? manualFields.length : row!.fields.length;
  const { filled, missing, invalid } = coverage;

  const readOnlySections = !editable && row
    ? (tabs[active].label === "生命徵象"
      ? vitalSections(row.fields)
      : tabs[active].groups.map(title => ({ title, fields: row.fields.filter(field => field.group === title) })))
    : [];

  const editableSections = editable && manualFields
    ? (tabs[active].label === "生命徵象"
      ? vitalSections(manualFields)
      : tabs[active].groups.map(title => ({ title, fields: manualFields.filter(field => field.group === title) })))
    : [];

  return <div className="record-fields">
    <div className="field-coverage" aria-label="欄位完整性">
      <span>已填 <b>{filled} / {totalCount}</b> 欄</span>
      <span>缺失 <b>{missing}</b></span>
      {invalid > 0 && <span className="invalid-count">格式錯誤 <b>{invalid}</b></span>}
    </div>
    <div className="field-tabs" role="tablist" aria-label="輸入欄位分類">
      {tabs.map(({ label }, index) => <button key={label} type="button" role="tab" id={`${id}-tab-${index}`}
        aria-selected={active === index} aria-controls={`${id}-fields-${index}`} tabIndex={active === index ? 0 : -1}
        onClick={() => setActive(index)}
        onKeyDown={event => {
          const keys: Partial<Record<string, number>> = { ArrowLeft: (index + tabs.length - 1) % tabs.length,
            ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1 };
          const next = keys[event.key];
          if (next === undefined) return;
          event.preventDefault();
          setActive(next);
          event.currentTarget.parentElement?.querySelectorAll("button")[next]?.focus();
        }}>{label}</button>)}
    </div>
    {tabs.map(({ label }, index) => <div key={label} className="field-content" role="tabpanel"
      id={`${id}-fields-${index}`} aria-labelledby={`${id}-tab-${index}`} tabIndex={active === index ? 0 : -1}
      hidden={active !== index}>
      {active === index && !editable && readOnlySections.filter(section => section.fields.length).map(({ title, fields }) =>
        <section className="field-section" key={title}>
          <h3>{title}</h3>
          <dl>{fields.map(field => <div className="field-reading" key={field.name} data-field={field.name}>
            <dt>{field.label !== field.name && <span>{field.label}</span>}<code>{field.name}</code></dt>
            <dd className={field.invalid ? "invalid" : field.missing ? "missing" : undefined}>
              <span>{field.value || "—"}</span>
              {field.invalid && <small>格式錯誤</small>}
              {field.missing && field.value && <small>缺值</small>}
            </dd>
          </div>)}</dl>
        </section>)}
      {active === index && editable && editableSections.filter(section => section.fields.length).map(({ title, fields }) =>
        <section className="field-section" key={title}>
          <h3>{title}</h3>
          <dl>{fields.map(field => {
            const inputId = `${id}-input-${field.name}`;
            const listId = field.options?.length ? `${id}-list-${field.name}` : undefined;
            const trimmed = field.value.trim();
            const isZero = !field.missing && !field.invalid
              && (field.kind === "numeric" || field.kind === "binary")
              && NUMBER_RE.test(trimmed) && Number(trimmed) === 0;
            const binaryOptions = field.kind === "binary"
              ? (field.value && !["0", "1"].includes(field.value) ? ["0", "1", field.value] : ["0", "1"])
              : [];
            return <div className={`field-reading editable${field.modified ? " modified" : ""}`}
              key={field.name} data-field={field.name} data-modified={field.modified ? "true" : undefined}>
              <dt>
                <label htmlFor={inputId}>
                  {field.label !== field.name && <span>{field.label}</span>}
                  <span className="field-meta-row">
                    <code>{field.name}</code>
                    <span className="field-kind">{KIND_LABEL[field.kind]}</span>
                    {field.modified && <span className="field-modified-tag">已改</span>}
                  </span>
                </label>
              </dt>
              <dd className={field.invalid ? "invalid" : field.missing ? "missing" : undefined}>
                {field.kind === "binary" ? (
                  <select id={inputId} className="field-input" aria-label={`${field.label} (${field.name})`}
                    value={field.value} disabled={disabled}
                    onChange={event => onChange?.(field.name, event.target.value)}>
                    <option value="">空白（缺失）</option>
                    {binaryOptions.map(option => <option key={option} value={option}>{option}</option>)}
                  </select>
                ) : (
                  <>
                    <input id={inputId} className="field-input" type="text"
                      inputMode={field.kind === "numeric" ? "decimal" : "text"}
                      aria-label={`${field.label} (${field.name})`}
                      placeholder="空白（缺失）"
                      list={listId}
                      value={field.value}
                      disabled={disabled}
                      onChange={event => onChange?.(field.name, event.target.value)} />
                    {listId && field.options && <datalist id={listId}>
                      {field.options.map(option => <option key={option} value={option} />)}
                    </datalist>}
                  </>
                )}
                {field.invalid && <small role="alert">{field.error || "格式錯誤"}</small>}
                {!field.invalid && isZero && <small className="zero-badge">已填 0</small>}
              </dd>
            </div>;
          })}</dl>
        </section>)}
    </div>)}
  </div>;
}
