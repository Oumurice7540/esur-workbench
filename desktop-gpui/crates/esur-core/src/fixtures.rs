//! Embedded synthetic demo fixtures and golden verification constants.
//! Strictly synthetic artificial cases ONLY (zero real patient data).

use crate::types::{ModelSummary, SyntheticCase};
use std::collections::BTreeMap;

pub const GOLDEN_A01_SCORE: f64 = 0.9526630907933296;
pub const GOLDEN_A02_SCORE: f64 = 0.9989934337154612;
pub const GOLDEN_A03_SCORE: f64 = 0.014748806950285576;
pub const GOLDEN_DEMO_THRESHOLD: f64 = 0.55;

pub const GOLDEN_SEED: u64 = 20261213;
pub const GOLDEN_10K_CJK_MATCHES: usize = 1227;
pub const GOLDEN_100K_TP: u32 = 17_522;
pub const GOLDEN_100K_FP: u32 = 10_132;
pub const GOLDEN_100K_FN: u32 = 4_349;
pub const GOLDEN_100K_TN: u32 = 67_997;
pub const GOLDEN_100K_BEST_F1_THRESHOLD: f64 = 0.697;
pub const GOLDEN_100K_BEST_F1: f64 = 0.744864;

pub fn synthetic_cases() -> Vec<SyntheticCase> {
    vec![
        SyntheticCase {
            id: 1,
            label: "A01".into(),
            age: "39".into(),
            triage: "3".into(),
            wbc: String::new(),
        },
        SyntheticCase {
            id: 2,
            label: "A02".into(),
            age: "61".into(),
            triage: "2".into(),
            wbc: "19".into(),
        },
        SyntheticCase {
            id: 3,
            label: "A03".into(),
            age: "0".into(),
            triage: "4".into(),
            wbc: String::new(),
        },
    ]
}

/// Offline copy of `esur_desktop/demo.py:example_fields()` for instant manual form demo fill.
pub fn demo_manual_sample() -> BTreeMap<String, String> {
    [
        ("hage_y", "52"),
        ("psex", "2"),
        ("TRI_triageid", "2"),
        ("ER_hicd10_0", "K35.80"),
        ("consult", "1"),
        ("IMG_CT", "1"),
        ("IMG_Xray", "0"),
        ("IMG_chestXray", "0"),
        ("IMG_MRI", "0"),
        ("VS_hbp1", "117"),
        ("VS_lbp1", "75"),
        ("VS_pulse1", "91"),
        ("VS_breathe1", "18"),
        ("VS_breathe3", "0"),
        ("VS_spo21", "98"),
        ("LAB_WBC", "8"),
        ("LAB_BAND", "0"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect()
}

/// Offline bootstrap metadata snapshot for the built-in synthetic demo model so the desktop UI
/// launches cleanly with 0 Python processes until the user invokes prediction or model inspection.
pub fn demo_model_snapshot() -> ModelSummary {
    let raw: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/model_snapshot.json"))
            .expect("embedded demo snapshot");
    let fields = raw
        .get("fields")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let capabilities = raw
        .get("capabilities")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    ModelSummary {
        id: "demo".into(),
        name: "人工示範模型".into(),
        version: "合成 CatBoost K4 欄位展示 v1".into(),
        source_label: "系統內建".into(),
        engine: "k4_demo".into(),
        model_type: "single".into(),
        bundle_format: "builtin_demo".into(),
        interface_version: "1.0".into(),
        target_name: "OPwithin72hr".into(),
        target_description: "人工資料展示用預測目標".into(),
        protocol: "人工資料展示".into(),
        features: 182,
        threshold: Some(0.55),
        thresholds: [("default".into(), 0.55)].into_iter().collect(),
        is_default: true,
        demo: true,
        active: true,
        usable: true,
        deletable: false,
        loaded: false,
        status: "ready".into(),
        status_label: "可使用".into(),
        status_detail: "閒置不載入模型，執行預測時按需啟動 Python Worker。".into(),
        environment_status: "ready".into(),
        environment_status_label: "本機環境就緒".into(),
        effective_device: Some("CPU".into()),
        gpu_name: None,
        python_version: None,
        validation_valid: true,
        f1: None,
        ap: None,
        precision: None,
        recall: None,
        capabilities,
        components: vec![],
        context_required: false,
        context_bound: false,
        context_path: None,
        context_status_label: "不需要推論上下文".into(),
        context_detail: "此模型不需要額外推論上下文。".into(),
        gpu_required: false,
        gpu_reason: "此模型不要求 GPU。".into(),
        runtime_id: "default".into(),
        python_packages: vec!["catboost".into()],
        calibration_parent: None,
        calibration_parent_version: None,
        calibration_created: None,
        inference_structure: None,
        uses_legacy_k4_form: true,
        fields,
    }
}
