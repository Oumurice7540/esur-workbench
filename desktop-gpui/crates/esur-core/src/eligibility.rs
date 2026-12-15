//! Unified Prediction Eligibility & Manual Form Input Validation (Phase 4 P0-3 & P0-4).
//!
//! Guarantees:
//! - Single authoritative eligibility contract shared across Rust UI, keyboard shortcuts,
//!   AI Assistant, and Python Worker backend.
//! - NEVER sets `compatible = true` on validation failure or pending checks.
//! - NEVER allows blank manual form to implicitly trigger demo case A01.
//! - NEVER confuses valid numeric `0` with missing input.
//! - Strictly separates `DemoOnly` / `SyntheticTestMode` from formal model execution.

use crate::types::{FieldSchema, ModelSummary};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EligibilityStatus {
    Ready,
    ReadyWithWarnings,
    SchemaCompatible,
    MissingRequiredFields,
    MissingOptionalFields,
    InvalidDataTypes,
    UnsupportedModel,
    MissingContext,
    MissingRuntime,
    InvalidModelPackage,
    ModelNotReady,
    DemoOnly,
    SyntheticTestMode,
    ValidationFailed,
    #[default]
    Unknown,
}

impl EligibilityStatus {
    pub fn allows_prediction(self) -> bool {
        matches!(
            self,
            Self::Ready
                | Self::ReadyWithWarnings
                | Self::SchemaCompatible
                | Self::MissingOptionalFields
                | Self::SyntheticTestMode
        )
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Ready => "驗證通過，可執行推論",
            Self::ReadyWithWarnings => "相容（含注意事項）",
            Self::SchemaCompatible => "欄位相容",
            Self::MissingRequiredFields => "缺少模型必要欄位",
            Self::MissingOptionalFields => "缺少可選欄位（可依模型缺值規則推論）",
            Self::InvalidDataTypes => "資料型態不符合模型規格",
            Self::UnsupportedModel => "不支援的模型格式",
            Self::MissingContext => "缺少必要推論上下文",
            Self::MissingRuntime => "缺少模型執行環境或套件",
            Self::InvalidModelPackage => "模型套件無效或損毀",
            Self::ModelNotReady => "模型尚未就緒",
            Self::DemoOnly => "示範模型不可預測一般匯入資料",
            Self::SyntheticTestMode => "人工驗收測試模式（已授權）",
            Self::ValidationFailed => "相容性預檢失敗",
            Self::Unknown => "尚未完成相容性驗證",
        }
    }

    pub fn from_wire(s: &str) -> Self {
        match s {
            "ready" => Self::Ready,
            "ready_with_warnings" => Self::ReadyWithWarnings,
            "schema_compatible" => Self::SchemaCompatible,
            "missing_required_fields" => Self::MissingRequiredFields,
            "missing_optional_fields" => Self::MissingOptionalFields,
            "invalid_data_types" => Self::InvalidDataTypes,
            "unsupported_model" => Self::UnsupportedModel,
            "missing_context" => Self::MissingContext,
            "missing_runtime" => Self::MissingRuntime,
            "invalid_model_package" => Self::InvalidModelPackage,
            "model_not_ready" => Self::ModelNotReady,
            "demo_only" => Self::DemoOnly,
            "synthetic_test_mode" => Self::SyntheticTestMode,
            "validation_failed" => Self::ValidationFailed,
            _ => Self::Unknown,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PredictionEligibility {
    pub status: EligibilityStatus,
    pub can_predict: bool,
    pub compatible: bool,
    pub model_id: String,
    pub total_rows: usize,
    pub missing_required_fields: Vec<String>,
    pub missing_optional_fields: Vec<String>,
    pub invalid_type_fields: Vec<String>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
    pub reason: String,
    pub synthetic_authorized: bool,
}

impl PredictionEligibility {
    pub fn pending(model_id: impl Into<String>) -> Self {
        Self {
            status: EligibilityStatus::Unknown,
            can_predict: false,
            compatible: false,
            model_id: model_id.into(),
            reason: "正在向 Python 後端驗證資料相容性與推論資格…".into(),
            ..Default::default()
        }
    }

    pub fn validation_failed(model_id: impl Into<String>, err: impl Into<String>) -> Self {
        let msg = err.into();
        Self {
            status: EligibilityStatus::ValidationFailed,
            can_predict: false,
            compatible: false,
            model_id: model_id.into(),
            errors: vec![msg.clone()],
            reason: format!("相容性預檢失敗：{msg}"),
            ..Default::default()
        }
    }

    pub fn parse_from_backend(v: &Value, fallback_model_id: &str) -> Self {
        let status_str = v
            .get("status")
            .and_then(|x| x.as_str())
            .unwrap_or("unknown");
        let status = EligibilityStatus::from_wire(status_str);
        let compatible = v
            .get("compatible")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let can_predict = v
            .get("canPredict")
            .and_then(|x| x.as_bool())
            .unwrap_or(false)
            && status.allows_prediction();

        let str_list = |key: &str| -> Vec<String> {
            v.get(key)
                .and_then(|x| x.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|i| i.as_str().map(ToOwned::to_owned))
                        .collect()
                })
                .unwrap_or_default()
        };

        let missing_required_fields = str_list("missingRequiredFields");
        let missing_optional_fields = str_list("missingOptionalFields");
        let invalid_type_fields = str_list("invalidTypeFields");
        let warnings = str_list("warnings");
        let errors = str_list("errors");
        let reason = v
            .get("reason")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| status.label_zh().to_owned());

        Self {
            status,
            can_predict,
            compatible,
            model_id: v
                .get("modelId")
                .and_then(|x| x.as_str())
                .unwrap_or(fallback_model_id)
                .to_owned(),
            total_rows: v.get("totalRows").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
            missing_required_fields,
            missing_optional_fields,
            invalid_type_fields,
            warnings,
            errors,
            reason,
            synthetic_authorized: v
                .get("syntheticAuthorized")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
        }
    }

    pub fn summary_banner(&self) -> String {
        if !self.reason.is_empty() {
            self.reason.clone()
        } else {
            self.status.label_zh().to_owned()
        }
    }
}

/// Validates a single manual field value using exact Electron `record-fields.tsx` rules.
/// Preserves valid numeric `0` (`"0"`, `"0.0"`) as non-missing!
pub fn validate_single_field_value(f: &FieldSchema, raw: &str) -> Result<bool, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return if f.required && !f.allow_missing {
            Err("此欄位為必填，不可留白".into())
        } else {
            Ok(false) // missing (not filled)
        };
    }
    let low = trimmed.to_ascii_lowercase();
    if matches!(
        low.as_str(),
        "na" | "n/a" | "null" | "none" | "__missing__" | "."
    ) {
        return if f.required && !f.allow_missing {
            Err("此欄位為必填，不可為缺失標記".into())
        } else {
            Ok(false)
        };
    }
    if trimmed.starts_with('=') || trimmed.chars().any(|c| c.is_control()) {
        return Err("不可包含試算表公式或控制字元".into());
    }
    if low == "nan"
        || low == "inf"
        || low == "-inf"
        || low == "+inf"
        || low == "infinity"
        || low == "-infinity"
        || low == "+infinity"
    {
        return Err("不可輸入 NaN 或 Infinity，請輸入有效數值或留白".into());
    }

    match f.field_type.as_str() {
        "numeric" | "number" => {
            if trimmed.starts_with("<=")
                || trimmed.starts_with(">=")
                || trimmed.starts_with('<')
                || trimmed.starts_with('>')
                || trimmed.starts_with('≤')
                || trimmed.starts_with('≥')
            {
                return Err("請輸入確切數值，不可包含比較符號".into());
            }
            match trimmed.parse::<f64>() {
                Ok(v) if v.is_finite() && v.abs() <= (f32::MAX as f64) => {
                    if let Some(min_v) = f.min_value
                        && v < min_v
                    {
                        return Err(format!("不可小於 {min_v}"));
                    }
                    if let Some(max_v) = f.max_value
                        && v > max_v
                    {
                        return Err(format!("不可大於 {max_v}"));
                    }
                    Ok(true) // valid filled numeric (including 0!)
                }
                _ => Err("請輸入有效有限數值".into()),
            }
        }
        "binary" => match trimmed.parse::<f64>() {
            Ok(v) if v == 0.0 || v == 1.0 => Ok(true),
            _ => Err("二元欄位僅接受 0、1 或留白".into()),
        },
        _ => {
            if trimmed == "__UNKNOWN__" {
                return Err("請輸入有效的類別代碼".into());
            }
            Ok(true)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManualValidationSummary {
    pub filled_count: usize,
    pub missing_count: usize,
    pub invalid_fields: Vec<(String, String)>,
    pub has_zero_value: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ManualPredictionGateError {
    ModelUnavailable(String),
    EmptyFormRequiresInput,
    InvalidFields(Vec<(String, String)>),
}

impl ManualPredictionGateError {
    pub fn message_zh(&self) -> String {
        match self {
            Self::ModelUnavailable(reason) => reason.clone(),
            Self::EmptyFormRequiresInput => {
                "目前手動輸入表單為空白（已填 0 欄）。請先輸入至少一項欄位數值，或明確點選「帶入人工範例欄位」後再執行預測；若需刻意提交全缺失案例，請先勾選「允許提交全缺失案例」。".into()
            }
            Self::InvalidFields(errs) => {
                let preview: Vec<String> = errs
                    .iter()
                    .take(4)
                    .map(|(k, msg)| format!("{k}：{msg}"))
                    .collect();
                format!(
                    "表單共有 {} 項欄位格式錯誤，請修正後再預測（{}）",
                    errs.len(),
                    preview.join("；")
                )
            }
        }
    }
}

/// Evaluates manual form coverage & field validity.
pub fn evaluate_manual_form(
    fields_spec: &[FieldSchema],
    values: &BTreeMap<String, String>,
) -> ManualValidationSummary {
    let mut filled_count = 0usize;
    let mut missing_count = 0usize;
    let mut invalid_fields = Vec::new();
    let mut has_zero_value = false;

    for f in fields_spec {
        let raw = values.get(&f.name).map(String::as_str).unwrap_or("");
        match validate_single_field_value(f, raw) {
            Ok(true) => {
                filled_count += 1;
                if raw.trim().parse::<f64>().is_ok_and(|v| v == 0.0) {
                    has_zero_value = true;
                }
            }
            Ok(false) => {
                missing_count += 1;
            }
            Err(msg) => {
                invalid_fields.push((f.name.clone(), msg));
            }
        }
    }

    // Also catch any extra keys present in `values` if model has dynamic/empty spec
    if fields_spec.is_empty() {
        for (k, raw) in values {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let low = trimmed.to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "nan" | "inf" | "-inf" | "infinity" | "-infinity"
            ) {
                invalid_fields.push((k.clone(), "不可輸入 NaN 或 Infinity".into()));
            } else {
                filled_count += 1;
                if trimmed.parse::<f64>().is_ok_and(|v| v == 0.0) {
                    has_zero_value = true;
                }
            }
        }
    }

    ManualValidationSummary {
        filled_count,
        missing_count,
        invalid_fields,
        has_zero_value,
    }
}

/// Authoritative gate checked BEFORE spawning any Python inference for Manual Form submission!
/// Guarantees P0-3: blank form NEVER triggers Python inference or silently substitutes A01.
pub fn validate_manual_prediction_request(
    model: &ModelSummary,
    values: &BTreeMap<String, String>,
    explicit_all_missing_confirmed: bool,
) -> Result<ManualValidationSummary, ManualPredictionGateError> {
    if !model.usable {
        return Err(ManualPredictionGateError::ModelUnavailable(format!(
            "目前模型「{}」不可執行推論：{}",
            model.name,
            if model.status_detail.is_empty() {
                &model.status_label
            } else {
                &model.status_detail
            }
        )));
    }
    if model.context_required && !model.context_bound {
        return Err(ManualPredictionGateError::ModelUnavailable(format!(
            "模型「{}」缺少必要推論上下文（{}），請先於本機模型頁綁定上下文。",
            model.name, model.context_status_label
        )));
    }

    let summary = evaluate_manual_form(&model.fields, values);
    if !summary.invalid_fields.is_empty() {
        return Err(ManualPredictionGateError::InvalidFields(
            summary.invalid_fields,
        ));
    }
    if summary.filled_count == 0 && !explicit_all_missing_confirmed {
        return Err(ManualPredictionGateError::EmptyFormRequiresInput);
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{demo_manual_sample, demo_model_snapshot};
    use serde_json::json;

    #[test]
    fn p0_3_blank_and_whitespace_forms_blocked_before_python() {
        let model = demo_model_snapshot();
        // 1. Completely blank
        let empty = BTreeMap::new();
        assert_eq!(
            validate_manual_prediction_request(&model, &empty, false),
            Err(ManualPredictionGateError::EmptyFormRequiresInput)
        );
        // 2. Whitespace-only values
        let mut ws = BTreeMap::new();
        ws.insert("hage_y".into(), "   \t  ".into());
        ws.insert("psex".into(), "  ".into());
        assert_eq!(
            validate_manual_prediction_request(&model, &ws, false),
            Err(ManualPredictionGateError::EmptyFormRequiresInput)
        );
        // 3. Explicit all-missing confirmation allowed when required=false
        let confirmed = validate_manual_prediction_request(&model, &empty, true).unwrap();
        assert_eq!(confirmed.filled_count, 0);
        assert_eq!(confirmed.missing_count, model.fields.len());
    }

    #[test]
    fn p0_3_valid_zero_never_treated_as_missing_and_nan_inf_rejected() {
        let model = demo_model_snapshot();
        // All zeros on numeric/binary fields MUST count as filled!
        let mut zeros = BTreeMap::new();
        zeros.insert("hage_y".into(), "0".into());
        zeros.insert("LAB_BAND".into(), "0".into());
        zeros.insert("IMG_CT".into(), "0".into());
        let ok = validate_manual_prediction_request(&model, &zeros, false).unwrap();
        assert_eq!(ok.filled_count, 3);
        assert!(ok.has_zero_value);

        // NaN / Infinity / invalid numeric rejected
        for bad in [
            "NaN",
            "nan",
            "Infinity",
            "-Infinity",
            "inf",
            "abc",
            ">=10",
            "=SUM(A1)",
        ] {
            let mut m = BTreeMap::new();
            m.insert("hage_y".into(), bad.into());
            let err = validate_manual_prediction_request(&model, &m, false).unwrap_err();
            assert!(
                matches!(err, ManualPredictionGateError::InvalidFields(_)),
                "must reject {bad}"
            );
        }

        // Demo manual sample passes cleanly
        let sample = demo_manual_sample();
        let res = validate_manual_prediction_request(&model, &sample, false).unwrap();
        assert_eq!(res.filled_count, 17);
        assert!(res.has_zero_value);
    }

    #[test]
    fn p0_4_eligibility_parsing_never_coerces_failed_check_to_compatible() {
        let failed = PredictionEligibility::validation_failed("demo", "network timeout");
        assert!(!failed.can_predict);
        assert!(!failed.compatible);
        assert_eq!(failed.status, EligibilityStatus::ValidationFailed);

        let demo_blocked = PredictionEligibility::parse_from_backend(
            &json!({
                "status": "demo_only",
                "canPredict": false,
                "compatible": true,
                "modelId": "demo",
                "totalRows": 2001,
                "reason": "請選擇已驗收的模型來預測匯入的資料。"
            }),
            "demo",
        );
        assert_eq!(demo_blocked.status, EligibilityStatus::DemoOnly);
        assert!(!demo_blocked.can_predict);

        let missing_req = PredictionEligibility::parse_from_backend(
            &json!({
                "status": "missing_required_fields",
                "canPredict": true, // even if wire bugs out, status overrides to false!
                "compatible": false,
                "modelId": "custom-1",
                "missingRequiredFields": ["hage_y", "psex"]
            }),
            "custom-1",
        );
        assert!(!missing_req.can_predict);
        assert_eq!(missing_req.missing_required_fields.len(), 2);
    }
}
