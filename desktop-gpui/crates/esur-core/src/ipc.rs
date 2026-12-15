//! Strictly typed IPC contract parsers for Python backend JSON responses.
//!
//! Guarantees:
//! 1. Reads authoritative `positives`, `negatives`, `total`, `shown`, `truncated` from backend.
//! 2. Verifies `positives + negatives == total` and `shown == rows.len()`.
//! 3. NEVER recomputes full-dataset positive/negative counts from truncated preview rows.
//! 4. NEVER fabricates `0.0`, `0.5`, or `false` when formal inference fields are missing.
//! 5. Reports structured `IpcContractError` on missing required fields or arithmetic mismatch.

use crate::types::{
    BatchPredictionResult, BatchPredictionRow, FieldSchema, ModelCapabilities, ModelComponent,
    ModelSummary, PredictionProvenance, PredictionResult, PredictionTiming, ShapGroup,
    StageDecision,
};
use serde_json::Value;
use std::{collections::BTreeMap, fmt};

#[derive(Clone, Debug, PartialEq)]
pub enum IpcContractError {
    MissingRequiredField {
        context: &'static str,
        field: &'static str,
    },
    InvalidFieldType {
        context: &'static str,
        field: &'static str,
        expected: &'static str,
    },
    NonFiniteNumber {
        context: &'static str,
        field: &'static str,
    },
    InconsistentBatchCounts {
        total: usize,
        positives: usize,
        negatives: usize,
    },
    ShownRowsMismatch {
        shown: usize,
        rows_len: usize,
    },
    TruncationFlagMismatch {
        total: usize,
        shown: usize,
        truncated: bool,
    },
    RowError {
        row_index: usize,
        message: String,
    },
}

impl fmt::Display for IpcContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRequiredField { context, field } => {
                write!(f, "後端回應契約錯誤（{context}）：缺少必要欄位 `{field}`")
            }
            Self::InvalidFieldType {
                context,
                field,
                expected,
            } => write!(
                f,
                "後端回應契約錯誤（{context}）：欄位 `{field}` 型態不符，預期 {expected}"
            ),
            Self::NonFiniteNumber { context, field } => {
                write!(
                    f,
                    "後端回應契約錯誤（{context}）：欄位 `{field}` 包含非有限數值"
                )
            }
            Self::InconsistentBatchCounts {
                total,
                positives,
                negatives,
            } => write!(
                f,
                "後端批次統計不一致：positives ({positives}) + negatives ({negatives}) != total ({total})"
            ),
            Self::ShownRowsMismatch { shown, rows_len } => write!(
                f,
                "後端預覽筆數不一致：shown ({shown}) != rows.len() ({rows_len})"
            ),
            Self::TruncationFlagMismatch {
                total,
                shown,
                truncated,
            } => write!(
                f,
                "後端截斷標記不一致：total={total}, shown={shown}, truncated={truncated}"
            ),
            Self::RowError { row_index, message } => {
                write!(f, "第 {} 列預測契約錯誤：{message}", row_index + 1)
            }
        }
    }
}

impl std::error::Error for IpcContractError {}

fn req_usize(
    obj: &Value,
    context: &'static str,
    field: &'static str,
) -> Result<usize, IpcContractError> {
    let val = obj
        .get(field)
        .ok_or(IpcContractError::MissingRequiredField { context, field })?;
    let n = val.as_u64().ok_or(IpcContractError::InvalidFieldType {
        context,
        field,
        expected: "non-negative integer",
    })?;
    usize::try_from(n).map_err(|_| IpcContractError::InvalidFieldType {
        context,
        field,
        expected: "usize",
    })
}

fn req_bool(
    obj: &Value,
    context: &'static str,
    field: &'static str,
) -> Result<bool, IpcContractError> {
    let val = obj
        .get(field)
        .ok_or(IpcContractError::MissingRequiredField { context, field })?;
    val.as_bool().ok_or(IpcContractError::InvalidFieldType {
        context,
        field,
        expected: "boolean",
    })
}

fn opt_finite_f64(
    obj: &Value,
    context: &'static str,
    field: &'static str,
) -> Result<Option<f64>, IpcContractError> {
    match obj.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v.as_f64().ok_or(IpcContractError::InvalidFieldType {
                context,
                field,
                expected: "finite number or null",
            })?;
            if !n.is_finite() {
                return Err(IpcContractError::NonFiniteNumber { context, field });
            }
            Ok(Some(n))
        }
    }
}

fn opt_str(obj: &Value, field: &str) -> Option<String> {
    obj.get(field)
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
}

fn value_to_id_string(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn parse_string_vec(obj: &Value, field: &str) -> Vec<String> {
    obj.get(field)
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn parse_stages(obj: &Value) -> Vec<StageDecision> {
    obj.get("stages")
        .and_then(|s| serde_json::from_value::<Vec<StageDecision>>(s.clone()).ok())
        .unwrap_or_default()
}

/// Strictly parses `desktop-electron/backend.py:predict_batch()` JSON output.
///
/// Rejects missing authoritative counts (`total`, `positives`, `negatives`), arithmetic
/// mismatches (`positives + negatives != total`), or preview count mismatches (`shown != rows.len()`).
pub fn parse_batch_prediction_result(v: &Value) -> Result<BatchPredictionResult, IpcContractError> {
    const CTX: &str = "predict_batch";
    if !v.is_object() {
        return Err(IpcContractError::InvalidFieldType {
            context: CTX,
            field: "<root>",
            expected: "JSON object",
        });
    }

    let total_rows = req_usize(v, CTX, "total")?;
    let positive_count = req_usize(v, CTX, "positives")?;
    let negative_count = req_usize(v, CTX, "negatives")?;

    if positive_count.checked_add(negative_count) != Some(total_rows) {
        return Err(IpcContractError::InconsistentBatchCounts {
            total: total_rows,
            positives: positive_count,
            negatives: negative_count,
        });
    }

    let rows_arr = v
        .get("rows")
        .ok_or(IpcContractError::MissingRequiredField {
            context: CTX,
            field: "rows",
        })?
        .as_array()
        .ok_or(IpcContractError::InvalidFieldType {
            context: CTX,
            field: "rows",
            expected: "JSON array",
        })?;

    let shown_rows = match v.get("shown") {
        Some(_) => req_usize(v, CTX, "shown")?,
        None => {
            // If truncated is true, `shown` MUST be explicitly provided by backend.
            if v.get("truncated").and_then(|x| x.as_bool()) == Some(true) {
                return Err(IpcContractError::MissingRequiredField {
                    context: CTX,
                    field: "shown",
                });
            }
            rows_arr.len()
        }
    };

    if shown_rows != rows_arr.len() {
        return Err(IpcContractError::ShownRowsMismatch {
            shown: shown_rows,
            rows_len: rows_arr.len(),
        });
    }

    if shown_rows > total_rows {
        return Err(IpcContractError::ShownRowsMismatch {
            shown: shown_rows,
            rows_len: total_rows,
        });
    }

    let truncated = match v.get("truncated") {
        Some(_) => req_bool(v, CTX, "truncated")?,
        None => total_rows > shown_rows,
    };

    if truncated != (total_rows > shown_rows) {
        return Err(IpcContractError::TruncationFlagMismatch {
            total: total_rows,
            shown: shown_rows,
            truncated,
        });
    }

    let model_id = opt_str(v, "modelId").ok_or(IpcContractError::MissingRequiredField {
        context: CTX,
        field: "modelId",
    })?;
    let model_name = opt_str(v, "model")
        .or_else(|| opt_str(v, "modelName"))
        .unwrap_or_else(|| model_id.clone());
    let model_version = opt_str(v, "modelVersion");
    let filename = opt_str(v, "filename").unwrap_or_default();
    let threshold = opt_finite_f64(v, CTX, "threshold")?;
    let multiple_thresholds = v
        .get("multipleThresholds")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let supports_probability = v.get("supportsProbability").and_then(|x| x.as_bool());
    let supports_shap = v
        .get("supportsShap")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let preview_columns = parse_string_vec(v, "previewColumns");
    let warnings = parse_string_vec(v, "warnings");

    let mut metadata = BTreeMap::new();
    if let Some(obj) = v.get("metadata").and_then(|x| x.as_object()) {
        for (k, val) in obj {
            metadata.insert(k.clone(), val.clone());
        }
    }

    let mut route_counts = BTreeMap::new();
    if let Some(rc) = v
        .get("routeCounts")
        .or_else(|| v.get("metadata").and_then(|m| m.get("routeCounts")))
        .and_then(|x| x.as_object())
    {
        for (k, val) in rc {
            if let Some(n) = val.as_u64() {
                route_counts.insert(k.clone(), n as usize);
            }
        }
    }

    let rescue_triggered_count = v
        .get("rescueTriggeredCount")
        .or_else(|| {
            v.get("metadata")
                .and_then(|m| m.get("rescueTriggeredCount"))
        })
        .and_then(|x| x.as_u64())
        .map(|n| n as usize);
    let rescue_eligible_count = v
        .get("rescueEligibleCount")
        .or_else(|| v.get("metadata").and_then(|m| m.get("rescueEligibleCount")))
        .and_then(|x| x.as_u64())
        .map(|n| n as usize);

    let elapsed_ms = opt_finite_f64(v, CTX, "elapsedMs")?.unwrap_or(0.0);

    let mut rows = Vec::with_capacity(rows_arr.len());
    for (idx, r) in rows_arr.iter().enumerate() {
        if !r.is_object() {
            return Err(IpcContractError::RowError {
                row_index: idx,
                message: "row must be JSON object".into(),
            });
        }
        let position =
            req_usize(r, "batch_row", "position").map_err(|e| IpcContractError::RowError {
                row_index: idx,
                message: e.to_string(),
            })?;
        let positive =
            req_bool(r, "batch_row", "positive").map_err(|e| IpcContractError::RowError {
                row_index: idx,
                message: e.to_string(),
            })?;
        let score =
            opt_finite_f64(r, "batch_row", "score").map_err(|e| IpcContractError::RowError {
                row_index: idx,
                message: e.to_string(),
            })?;
        let row_threshold = opt_finite_f64(r, "batch_row", "threshold").map_err(|e| {
            IpcContractError::RowError {
                row_index: idx,
                message: e.to_string(),
            }
        })?;

        let mut preview = BTreeMap::new();
        if let Some(vals) = r
            .get("values")
            .or_else(|| r.get("preview"))
            .and_then(|x| x.as_object())
        {
            for (k, val) in vals {
                let s = match val {
                    Value::String(s) => s.clone(),
                    Value::Null => String::new(),
                    other => other.to_string(),
                };
                preview.insert(k.clone(), s);
            }
        }

        let stable_row_id = r
            .get("stableRowId")
            .and_then(|x| x.as_u64())
            .or_else(|| r.get("rowId").and_then(|x| x.as_u64()));

        rows.push(BatchPredictionRow {
            position,
            row_id: r.get("rowId").and_then(value_to_id_string),
            stable_row_id,
            score,
            score_type: opt_str(r, "scoreType"),
            score_type_label: opt_str(r, "scoreTypeLabel"),
            threshold: row_threshold,
            prediction: r
                .get("prediction")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32),
            label: opt_str(r, "label"),
            positive,
            route: opt_str(r, "route"),
            route_label: opt_str(r, "routeLabel"),
            decision_method: opt_str(r, "decisionMethod"),
            decision_reason: opt_str(r, "decisionReason"),
            final_stage: opt_str(r, "finalStage"),
            selected_engines: parse_string_vec(r, "selectedEngines"),
            stages: parse_stages(r),
            warnings: parse_string_vec(r, "warnings"),
            preview,
        });
    }

    Ok(BatchPredictionResult {
        job_id: opt_str(v, "jobId"),
        model_id,
        model_name,
        model_version,
        filename,
        total_rows,
        positive_count,
        negative_count,
        shown_rows,
        truncated,
        threshold,
        multiple_thresholds,
        supports_probability,
        supports_shap,
        preview_columns,
        warnings,
        metadata,
        route_counts,
        rescue_triggered_count,
        rescue_eligible_count,
        elapsed_ms,
        request_id: String::new(),
        dataset_id: None,
        dataset_revision: None,
        rows,
    })
}

/// Strictly parses single-record predictions (`predict`, `predict_manual`, `predict_demo_case`, `predict_explanation`).
/// Never substitutes `0.0` or `0.5` for absent `score` / `threshold`!
pub fn parse_single_prediction_result(v: &Value) -> Result<PredictionResult, IpcContractError> {
    const CTX: &str = "predict_single";
    if !v.is_object() {
        return Err(IpcContractError::InvalidFieldType {
            context: CTX,
            field: "<root>",
            expected: "JSON object",
        });
    }

    let positive = req_bool(v, CTX, "positive")?;
    let score = opt_finite_f64(v, CTX, "score")?;
    let threshold = opt_finite_f64(v, CTX, "threshold")?;

    let model_id = opt_str(v, "modelId").unwrap_or_default();
    let model_name = opt_str(v, "model")
        .or_else(|| opt_str(v, "modelName"))
        .unwrap_or_else(|| model_id.clone());
    let model_version = opt_str(v, "modelVersion").unwrap_or_default();

    let groups = v
        .get("groups")
        .and_then(|g| serde_json::from_value::<Vec<ShapGroup>>(g.clone()).ok())
        .unwrap_or_default();

    let decision_reason = opt_str(v, "decisionReason").or_else(|| {
        v.get("explanation")
            .and_then(|e| e.get("summary"))
            .and_then(|s| s.as_str())
            .map(ToOwned::to_owned)
    });

    Ok(PredictionResult {
        position: v
            .get("position")
            .and_then(|x| x.as_u64())
            .map(|n| n as usize),
        row_id: v.get("rowId").and_then(value_to_id_string),
        manual: v.get("manual").and_then(|x| x.as_bool()).unwrap_or(false),
        source_label: opt_str(v, "sourceLabel"),
        model_id,
        model_name,
        model_version,
        score,
        score_type: opt_str(v, "scoreType").unwrap_or_default(),
        score_type_label: opt_str(v, "scoreTypeLabel").unwrap_or_default(),
        threshold,
        prediction: v
            .get("prediction")
            .and_then(|x| x.as_i64())
            .map(|x| x as i32),
        positive,
        label: opt_str(v, "label").unwrap_or_else(|| {
            if positive {
                "陽性".into()
            } else {
                "陰性".into()
            }
        }),
        route: opt_str(v, "route"),
        route_label: opt_str(v, "routeLabel"),
        decision_method: opt_str(v, "decisionMethod"),
        decision_reason,
        final_stage: opt_str(v, "finalStage"),
        selected_engines: parse_string_vec(v, "selectedEngines"),
        stages: parse_stages(v),
        groups,
        base_value: opt_finite_f64(v, CTX, "reference")?.or(opt_finite_f64(v, CTX, "baseValue")?),
        reconstructed: opt_finite_f64(v, CTX, "reconstructed")?,
        narrative: opt_str(v, "narrative"),
        explanation_token: opt_str(v, "explanationToken"),
        warnings: parse_string_vec(v, "warnings"),
        elapsed_ms: opt_finite_f64(v, CTX, "elapsedMs")?.unwrap_or(0.0),
        timing: PredictionTiming::default(),
        provenance: PredictionProvenance::default(),
    })
}

/// Parses a `ModelInfo` entry returned by `backend.py:info()` / `refresh()`.
pub fn parse_backend_model_summary(
    v: &Value,
    active_model_id: Option<&str>,
) -> Option<ModelSummary> {
    let id = v.get("id")?.as_str()?.to_owned();
    let name = opt_str(v, "name").unwrap_or_else(|| id.clone());
    let mut thresholds = BTreeMap::new();
    if let Some(obj) = v.get("thresholds").and_then(|x| x.as_object()) {
        for (k, val) in obj {
            if let Some(n) = val.as_f64().filter(|x| x.is_finite()) {
                thresholds.insert(k.clone(), n);
            }
        }
    }
    let env = v.get("environment");
    let ctx = env.and_then(|e| e.get("context"));
    let cal = v.get("calibration");
    let input_schema = v.get("inputSchema");
    let uses_legacy_k4_form = input_schema
        .and_then(|s| s.get("usesLegacyK4Form"))
        .and_then(|x| x.as_bool())
        .unwrap_or_else(|| v.get("inputContract").is_none());

    let mut fields: Vec<FieldSchema> = input_schema
        .and_then(|s| s.get("fields"))
        .and_then(|f| serde_json::from_value(f.clone()).ok())
        .unwrap_or_default();
    if fields.is_empty()
        && let Some(contract_fields) = v
            .get("inputContract")
            .and_then(|c| c.get("fields"))
            .and_then(|f| f.as_array())
    {
        for cf in contract_fields {
            if let Some(fname) = cf.get("name").and_then(|x| x.as_str()) {
                fields.push(FieldSchema {
                    name: fname.to_owned(),
                    display_name: fname.to_owned(),
                    field_type: opt_str(cf, "type").unwrap_or_else(|| "text".into()),
                    unit: String::new(),
                    required: true,
                    allow_missing: true,
                    options: Vec::new(),
                    group: String::new(),
                    description: String::new(),
                    role: "feature".into(),
                    min_value: None,
                    max_value: None,
                });
            }
        }
    }

    let is_active = v
        .get("active")
        .and_then(|x| x.as_bool())
        .unwrap_or_else(|| active_model_id == Some(id.as_str()));

    Some(ModelSummary {
        id,
        name,
        version: opt_str(v, "version").unwrap_or_default(),
        source_label: opt_str(v, "sourceLabel").unwrap_or_default(),
        engine: opt_str(v, "engine").unwrap_or_default(),
        model_type: opt_str(v, "modelType").unwrap_or_else(|| "single".into()),
        bundle_format: opt_str(v, "bundleFormat").unwrap_or_default(),
        interface_version: opt_str(v, "interfaceVersion").unwrap_or_else(|| "1.0".into()),
        target_name: opt_str(v, "targetName").unwrap_or_default(),
        target_description: opt_str(v, "targetDescription").unwrap_or_default(),
        protocol: opt_str(v, "protocol").unwrap_or_default(),
        features: v.get("features").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        threshold: v
            .get("threshold")
            .and_then(|x| x.as_f64())
            .filter(|x| x.is_finite()),
        thresholds,
        is_default: v
            .get("isDefault")
            .and_then(|x| x.as_bool())
            .unwrap_or(false),
        demo: v.get("demo").and_then(|x| x.as_bool()).unwrap_or(false),
        active: is_active,
        usable: v.get("usable").and_then(|x| x.as_bool()).unwrap_or(true),
        deletable: v.get("deletable").and_then(|x| x.as_bool()).unwrap_or(true),
        loaded: v.get("loaded").and_then(|x| x.as_bool()).unwrap_or(false),
        status: opt_str(v, "status").unwrap_or_else(|| "ready".into()),
        status_label: opt_str(v, "statusLabel").unwrap_or_else(|| "可使用".into()),
        status_detail: opt_str(v, "statusDetail").unwrap_or_default(),
        environment_status: opt_str(v, "environmentStatus").unwrap_or_default(),
        environment_status_label: opt_str(v, "environmentStatusLabel").unwrap_or_default(),
        effective_device: env.and_then(|e| opt_str(e, "effectiveDevice")),
        gpu_name: env.and_then(|e| e.get("gpu")).and_then(|g| opt_str(g, "name")),
        python_version: env.and_then(|e| opt_str(e, "pythonVersion")),
        validation_valid: v
            .get("validation")
            .and_then(|x| x.get("valid"))
            .and_then(|x| x.as_bool())
            .unwrap_or(true),
        f1: v
            .get("f1")
            .and_then(|x| x.as_f64())
            .filter(|x| x.is_finite()),
        ap: v
            .get("ap")
            .and_then(|x| x.as_f64())
            .filter(|x| x.is_finite()),
        precision: v
            .get("precision")
            .and_then(|x| x.as_f64())
            .filter(|x| x.is_finite()),
        recall: v
            .get("recall")
            .and_then(|x| x.as_f64())
            .filter(|x| x.is_finite()),
        capabilities: v
            .get("capabilities")
            .and_then(|x| serde_json::from_value::<ModelCapabilities>(x.clone()).ok())
            .unwrap_or_default(),
        components: v
            .get("components")
            .and_then(|x| serde_json::from_value::<Vec<ModelComponent>>(x.clone()).ok())
            .unwrap_or_default(),
        context_required: v
            .get("runtime")
            .and_then(|r| r.get("contextRequired"))
            .and_then(|x| x.as_bool())
            .unwrap_or(false),
        context_bound: ctx
            .and_then(|c| c.get("ready"))
            .and_then(|x| x.as_bool())
            .unwrap_or(false),
        context_path: opt_str(v, "contextPath"),
        context_status_label: ctx
            .and_then(|c| opt_str(c, "statusLabel"))
            .unwrap_or_else(|| "不需要推論上下文".into()),
        context_detail: ctx.and_then(|c| opt_str(c, "detail")).unwrap_or_default(),
        gpu_required: v
            .get("runtime")
            .and_then(|r| r.get("gpuRequired"))
            .and_then(|x| x.as_bool())
            .unwrap_or(false),
        gpu_reason: env
            .and_then(|e| e.get("gpu"))
            .and_then(|g| opt_str(g, "reason"))
            .unwrap_or_default(),
        runtime_id: v
            .get("runtime")
            .and_then(|r| opt_str(r, "runtimeId"))
            .unwrap_or_else(|| "default".into()),
        python_packages: v
            .get("runtime")
            .and_then(|r| r.get("pythonPackages"))
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|i| i.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default(),
        calibration_parent: cal.and_then(|c| opt_str(c, "parent")),
        calibration_parent_version: cal.and_then(|c| opt_str(c, "parentVersion")),
        calibration_created: cal.and_then(|c| opt_str(c, "created")),
        inference_structure: v.get("inferenceStructure").cloned(),
        uses_legacy_k4_form,
        fields,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_batch_payload(
        total: usize,
        positives: usize,
        shown: usize,
        preview_positives: usize,
        multi_threshold: bool,
    ) -> Value {
        let mut rows = Vec::with_capacity(shown);
        for i in 0..shown {
            let pos = i < preview_positives;
            rows.push(json!({
                "position": i + 1,
                "rowId": i + 1,
                "score": if pos { 0.952663 } else { 0.014749 },
                "scoreType": "probability",
                "scoreTypeLabel": "機率分數",
                "threshold": if multi_threshold { if i % 2 == 0 { 0.474551 } else { 0.474726 } } else { 0.55 },
                "prediction": if pos { 1 } else { 0 },
                "label": if pos { "陽性" } else { "陰性" },
                "positive": pos,
                "route": if multi_threshold { if i % 2 == 0 { "LAB_PLUS_L2" } else { "LAB_MINUS_CAUSILO" } } else { "k4_catboost" },
                "values": { "hage_y": "39" }
            }));
        }
        json!({
            "jobId": "job-test",
            "model": "人工示範模型",
            "modelId": "demo",
            "modelVersion": "1.0",
            "filename": "synthetic.csv",
            "threshold": if multi_threshold { Value::Null } else { json!(0.55) },
            "multipleThresholds": multi_threshold,
            "supportsProbability": true,
            "total": total,
            "positives": positives,
            "negatives": total.saturating_sub(positives),
            "truncated": total > shown,
            "shown": shown,
            "previewColumns": ["hage_y"],
            "supportsShap": !multi_threshold,
            "elapsedMs": 42.5,
            "warnings": [],
            "metadata": {
                "routeCounts": if multi_threshold { json!({ "LAB_PLUS_L2": total / 2, "LAB_MINUS_CAUSILO": total - total / 2 }) } else { json!({}) }
            },
            "rows": rows
        })
    }

    #[test]
    fn codex_2001_last_row_positive_authoritative_totals() {
        // Exact Codex Phase 2 reproduction: 2000 A03 negative in preview + 2001st row A01 positive truncated!
        let payload = make_batch_payload(2001, 1, 2000, 0, false);
        let parsed =
            parse_batch_prediction_result(&payload).expect("must parse valid 2001 payload");
        assert_eq!(parsed.total_rows, 2001);
        assert_eq!(parsed.positive_count, 1);
        assert_eq!(parsed.negative_count, 2000);
        assert_eq!(parsed.shown_rows, 2000);
        assert!(parsed.truncated);
        // Preview counts are strictly separated from authoritative full-dataset totals!
        assert_eq!(parsed.preview_positive_count(), 0);
        assert_eq!(parsed.preview_negative_count(), 2000);
        assert!(parsed.is_consistent());
    }

    #[test]
    fn batch_regression_matrix_sizes_and_distributions() {
        let cases = [
            // (total, positives, shown, preview_positives)
            (0, 0, 0, 0),
            (1, 1, 1, 1),
            (1, 0, 1, 0),
            (1999, 1999, 1999, 1999),
            (1999, 0, 1999, 0),
            (2000, 1, 2000, 1),
            (2000, 2000, 2000, 2000),
            (2001, 2000, 2000, 2000), // only last row negative!
            (2001, 1, 2000, 0),       // only last row positive!
            (5000, 2500, 2000, 1000), // interleaved
            (10000, 10000, 2000, 2000),
            (10000, 0, 2000, 0),
        ];
        for (total, pos, shown, prev_pos) in cases {
            let payload = make_batch_payload(total, pos, shown, prev_pos, false);
            let res = parse_batch_prediction_result(&payload).unwrap();
            assert_eq!(res.total_rows, total);
            assert_eq!(res.positive_count, pos);
            assert_eq!(res.negative_count, total - pos);
            assert_eq!(res.shown_rows, shown);
            assert_eq!(res.truncated, total > shown);
            assert_eq!(res.preview_positive_count(), prev_pos);
            assert!(res.is_consistent());
        }
    }

    #[test]
    fn multi_threshold_and_null_score_never_fabricated() {
        let payload = make_batch_payload(2500, 312, 2000, 250, true);
        let res = parse_batch_prediction_result(&payload).unwrap();
        assert!(res.multiple_thresholds);
        assert_eq!(res.threshold, None);
        assert_eq!(res.route_counts.get("LAB_PLUS_L2"), Some(&1250));
        assert_eq!(res.route_counts.get("LAB_MINUS_CAUSILO"), Some(&1250));

        // Model without probability score or threshold
        let no_prob = json!({
            "model": "RuleModel",
            "modelId": "rule-1",
            "total": 1,
            "positives": 1,
            "negatives": 0,
            "shown": 1,
            "truncated": false,
            "threshold": null,
            "supportsProbability": false,
            "rows": [{
                "position": 1,
                "score": null,
                "threshold": null,
                "positive": true
            }]
        });
        let parsed = parse_batch_prediction_result(&no_prob).unwrap();
        assert_eq!(parsed.threshold, None);
        assert_eq!(parsed.rows[0].score, None);
        assert_eq!(parsed.rows[0].threshold, None);
        assert!(parsed.rows[0].positive);
    }

    #[test]
    fn missing_authoritative_fields_and_inconsistent_counts_rejected() {
        // Missing `positives` when truncated MUST fail — never recount preview rows!
        let missing_pos = json!({
            "modelId": "demo",
            "total": 2001,
            "negatives": 2000,
            "shown": 2000,
            "truncated": true,
            "rows": []
        });
        assert!(matches!(
            parse_batch_prediction_result(&missing_pos),
            Err(IpcContractError::MissingRequiredField {
                field: "positives",
                ..
            })
        ));

        // Inconsistent total != positives + negatives MUST fail
        let bad_sum = json!({
            "modelId": "demo",
            "total": 100,
            "positives": 40,
            "negatives": 55,
            "shown": 0,
            "truncated": true,
            "rows": []
        });
        assert!(matches!(
            parse_batch_prediction_result(&bad_sum),
            Err(IpcContractError::InconsistentBatchCounts {
                total: 100,
                positives: 40,
                negatives: 55
            })
        ));

        // Shown != rows.len() MUST fail
        let bad_shown = json!({
            "modelId": "demo",
            "total": 2,
            "positives": 1,
            "negatives": 1,
            "shown": 2,
            "truncated": false,
            "rows": [{ "position": 1, "positive": true }]
        });
        assert!(matches!(
            parse_batch_prediction_result(&bad_shown),
            Err(IpcContractError::ShownRowsMismatch {
                shown: 2,
                rows_len: 1
            })
        ));
    }

    #[test]
    fn single_prediction_preserves_none_score_and_rejects_missing_positive() {
        let valid = json!({
            "modelId": "m1",
            "model": "M1",
            "score": null,
            "threshold": null,
            "positive": false,
            "label": "陰性"
        });
        let p = parse_single_prediction_result(&valid).unwrap();
        assert_eq!(p.score, None);
        assert_eq!(p.threshold, None);
        assert!(!p.positive);

        let missing = json!({
            "modelId": "m1",
            "score": 0.4
        });
        assert!(matches!(
            parse_single_prediction_result(&missing),
            Err(IpcContractError::MissingRequiredField {
                field: "positive",
                ..
            })
        ));
    }

    #[test]
    fn parses_real_codex_batch_json_if_present() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../test-results/gpui-phase2/codex-review2/batch.json");
        if path.is_file() {
            let raw: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let parsed =
                parse_batch_prediction_result(&raw).expect("must parse real Codex batch.json");
            assert_eq!(parsed.total_rows, 2001);
            assert_eq!(parsed.positive_count, 1);
            assert_eq!(parsed.negative_count, 2000);
            assert_eq!(parsed.shown_rows, 2000);
            assert!(parsed.truncated);
            assert_eq!(parsed.preview_positive_count(), 0);
            assert_eq!(parsed.preview_negative_count(), 2000);
        }
    }
}
