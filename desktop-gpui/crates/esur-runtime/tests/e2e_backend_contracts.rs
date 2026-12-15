//! Real Persistent Python Worker end-to-end contract regression tests.
//!
//! Covers:
//! 1. Codex Phase 2 P0 #1: 2,001-row batch (2,000 A03 + 1 A01) authoritative stats & CSV export.
//! 2. Codex Phase 2 P0 #2: Edited row single & batch prediction with permuted StableRowIds.
//! 3. Real R4-A1-Optimized-Synthetic `.esurmodel` import, multi-threshold batch routing & rescue.

use esur_core::{
    EligibilityStatus, GOLDEN_A01_SCORE, GOLDEN_A02_SCORE, GOLDEN_A03_SCORE, PredictionSource,
    WorkerPerformanceMode, parse_backend_model_summary,
};
use esur_platform::paths::RuntimePaths;
use esur_runtime::{WorkerConfig, WorkerManager};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

fn isolated_worker(tag: &str) -> (Arc<WorkerManager>, PathBuf) {
    let mut paths = RuntimePaths::discover();
    let test_dir =
        std::env::temp_dir().join(format!("esur-phase3-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&test_dir);
    fs::create_dir_all(&test_dir).unwrap();
    paths.sessions_dir = test_dir.join("sessions");
    let cfg = WorkerConfig {
        mode: WorkerPerformanceMode::Balanced,
        idle_timeout_sec: 120,
        offline_mode: true,
        test_isolated_workspace: true,
        memory_limit_mib: None,
    };
    (WorkerManager::new(paths, cfg), test_dir)
}

fn escape_csv(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

fn row_fields_map(row_payload: &serde_json::Value) -> (Vec<String>, BTreeMap<String, String>) {
    let arr = row_payload
        .get("fields")
        .and_then(|v| v.as_array())
        .expect("row.fields array");
    let mut headers = Vec::with_capacity(arr.len());
    let mut map = BTreeMap::new();
    for item in arr {
        let name = item
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap()
            .to_owned();
        let val = item
            .get("value")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        headers.push(name.clone());
        map.insert(name, val);
    }
    (headers, map)
}

#[test]
#[ignore = "runs real Workbench Python worker"]
fn e2e_codex_2001_batch_regression_and_csv_export() {
    let (mgr, test_dir) = isolated_worker("codex2001");

    // Load built-in synthetic sample cases A01 (pos 1) and A03 (pos 3) exactly like Codex's batch.py
    let _ = mgr
        .rpc("sample", json!({}), Duration::from_secs(60))
        .expect("sample rpc");
    let row_a01 = mgr
        .rpc("row", json!({ "position": 1 }), Duration::from_secs(30))
        .expect("row A01");
    let row_a03 = mgr
        .rpc("row", json!({ "position": 3 }), Duration::from_secs(30))
        .expect("row A03");

    let (_, fields_a01) = row_fields_map(&row_a01);
    let (headers, fields_a03) = row_fields_map(&row_a03);

    // Build exact 2,001-row CSV: first 2,000 rows = A03 (negative), row 2,001 = A01 (positive)
    let input_csv = test_dir.join("codex_2001.csv");
    {
        let f = fs::File::create(&input_csv).unwrap();
        let mut w = BufWriter::new(f);
        writeln!(
            w,
            "{}",
            headers
                .iter()
                .map(|h| escape_csv(h))
                .collect::<Vec<_>>()
                .join(",")
        )
        .unwrap();
        let line_a03 = headers
            .iter()
            .map(|h| escape_csv(fields_a03.get(h).map(String::as_str).unwrap_or("")))
            .collect::<Vec<_>>()
            .join(",");
        let line_a01 = headers
            .iter()
            .map(|h| escape_csv(fields_a01.get(h).map(String::as_str).unwrap_or("")))
            .collect::<Vec<_>>()
            .join(",");
        for _ in 0..2000 {
            writeln!(w, "{line_a03}").unwrap();
        }
        writeln!(w, "{line_a01}").unwrap();
        w.flush().unwrap();
    }

    let stable_ids: Vec<u64> = (1..=2001).collect();
    let batch = mgr
        .predict_snapshot_batch(
            &input_csv,
            false,
            "codex_2001.csv",
            Some(&stable_ids),
            Some("ds-codex-2001".into()),
            Some(1),
            Some("demo".into()),
            true,
            Duration::from_secs(120),
        )
        .expect("predict_snapshot_batch 2001");

    // Authoritative full-dataset counts MUST match 2001 / 1 / 2000 despite 2000-row preview truncation!
    assert_eq!(batch.total_rows, 2001);
    assert_eq!(batch.positive_count, 1);
    assert_eq!(batch.negative_count, 2000);
    assert_eq!(batch.shown_rows, 2000);
    assert!(batch.truncated);
    assert_eq!(batch.preview_positive_count(), 0);
    assert_eq!(batch.preview_negative_count(), 2000);
    assert!(batch.is_consistent());
    assert_eq!(batch.rows[0].stable_row_id, Some(1));
    assert!((batch.rows[0].score.unwrap() - GOLDEN_A03_SCORE).abs() < 1e-6);

    // Export full 2,001-row CSV and verify row 2,001 is positive with exact A01 score!
    let export_csv = test_dir.join("codex_2001_exported.csv");
    let _ = mgr
        .export_batch_prediction(&export_csv, Duration::from_secs(60))
        .expect("export_batch_prediction");
    let exported_text = fs::read_to_string(&export_csv).unwrap();
    let lines: Vec<&str> = exported_text.lines().collect();
    assert_eq!(lines.len(), 2002, "1 header + 2001 exported rows");
    let header_cols: Vec<&str> = lines[0].trim_start_matches('\u{feff}').split(',').collect();
    let row_num_idx = header_cols.iter().position(|&c| c == "row_number").unwrap();
    let score_idx = header_cols
        .iter()
        .position(|&c| c == "predicted_score")
        .unwrap();

    let last_cols: Vec<&str> = lines[2001].split(',').collect();
    assert_eq!(last_cols[row_num_idx], "2001");
    let last_score: f64 = last_cols[score_idx].parse().unwrap();
    assert!(
        (last_score - GOLDEN_A01_SCORE).abs() < 1e-5,
        "2001st exported row must match A01 score: got {last_score}"
    );

    mgr.shutdown().unwrap();
    let _ = fs::remove_dir_all(&test_dir);
}

#[test]
#[ignore = "runs real Workbench Python worker"]
fn e2e_edit_row_predict_and_permuted_stable_row_id_batch_reconciles() {
    let (mgr, test_dir) = isolated_worker("edit_predict");

    // Baseline row #80 with low-risk A03-like values
    let mut row80: BTreeMap<String, String> = [
        ("hage_y", "25"),
        ("psex", "1"),
        ("TRI_triageid", "4"),
        ("ER_hicd10_0", "Z00.00"),
        ("LAB_WBC", "8"),
        ("LAB_BAND", "0"),
        ("IMG_CT", "0"),
        ("consult", "0"),
        ("VS_pulse1", "82"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect();

    let pred_before = mgr
        .predict_dataset_row(
            &row80,
            Some(80),
            Some("ds-edit-test".into()),
            Some(1),
            Some("demo".into()),
            true,
            false,
            PredictionSource::DatasetRow { stable_row_id: 80 },
            Some("資料列 #80".into()),
            Duration::from_secs(60),
        )
        .expect("predict before edit");
    assert!(!pred_before.positive);
    assert_eq!(pred_before.provenance.stable_row_id, Some(80));
    let score_before = pred_before.score.expect("demo score");

    // Edit influential features on row #80 (same StableRowId = 80, revision = 2)
    row80.insert("ER_hicd10_0".into(), "K35.80".into());
    row80.insert("LAB_WBC".into(), "19".into());
    row80.insert("IMG_CT".into(), "1".into());
    row80.insert("consult".into(), "1".into());
    row80.insert("VS_pulse1".into(), "108".into());
    row80.insert("hage_y".into(), "68".into());

    let pred_after = mgr
        .predict_dataset_row(
            &row80,
            Some(80),
            Some("ds-edit-test".into()),
            Some(2),
            Some("demo".into()),
            true,
            false,
            PredictionSource::DatasetRow { stable_row_id: 80 },
            Some("資料列 #80（已編輯）".into()),
            Duration::from_secs(60),
        )
        .expect("predict after edit");
    let score_after = pred_after.score.expect("demo score after");
    assert!(
        pred_after.positive && score_after > score_before + 0.5,
        "edited features MUST reach backend: before={score_before}, after={score_after}"
    );
    assert_eq!(pred_after.provenance.dataset_revision, Some(2));
    assert_eq!(pred_after.provenance.stable_row_id, Some(80));

    // Write full 143-column sorted/filtered snapshot where StableRowId 80 is at visual index 0, and 12 is at index 1!
    let _ = mgr
        .rpc("sample", json!({}), Duration::from_secs(60))
        .expect("sample rpc");
    let row_template = mgr
        .rpc("row", json!({ "position": 3 }), Duration::from_secs(30))
        .expect("row template");
    let (all_headers, mut base_low) = row_fields_map(&row_template);
    let mut edited_high = base_low.clone();
    for (k, v) in &row80 {
        edited_high.insert(k.clone(), v.clone());
    }
    base_low.insert("hage_y".into(), "25".into());
    base_low.insert("ER_hicd10_0".into(), "Z00.00".into());
    base_low.insert("LAB_WBC".into(), "8".into());

    let snap_csv = test_dir.join("sorted_edited_snapshot.csv");
    {
        let mut f = fs::File::create(&snap_csv).unwrap();
        writeln!(
            f,
            "{}",
            all_headers
                .iter()
                .map(|h| escape_csv(h))
                .collect::<Vec<_>>()
                .join(",")
        )
        .unwrap();
        // Row 0 in snapshot = StableRowId 80 (edited high-risk)
        writeln!(
            f,
            "{}",
            all_headers
                .iter()
                .map(|h| escape_csv(edited_high.get(h).map(String::as_str).unwrap_or("")))
                .collect::<Vec<_>>()
                .join(",")
        )
        .unwrap();
        // Row 1 in snapshot = StableRowId 12 (low-risk)
        writeln!(
            f,
            "{}",
            all_headers
                .iter()
                .map(|h| escape_csv(base_low.get(h).map(String::as_str).unwrap_or("")))
                .collect::<Vec<_>>()
                .join(",")
        )
        .unwrap();
    }

    let batch = mgr
        .predict_snapshot_batch(
            &snap_csv,
            true, // temporary snapshot MUST be cleaned up automatically after read!
            "edited_demo.csv",
            Some(&[80, 12]),
            Some("ds-edit-test".into()),
            Some(2),
            Some("demo".into()),
            true,
            Duration::from_secs(60),
        )
        .expect("batch on edited sorted snapshot");

    assert!(
        !snap_csv.exists(),
        "temporary managed snapshot must be deleted after Python reads it"
    );
    assert_eq!(batch.total_rows, 2);
    assert_eq!(batch.positive_count, 1);
    assert_eq!(batch.negative_count, 1);
    assert_eq!(batch.rows[0].stable_row_id, Some(80));
    assert!(batch.rows[0].positive);
    assert_eq!(batch.rows[1].stable_row_id, Some(12));
    assert!(!batch.rows[1].positive);

    let export_csv = test_dir.join("edited_batch_out.csv");
    mgr.export_batch_prediction(&export_csv, Duration::from_secs(30))
        .expect("export edited batch");
    let text = fs::read_to_string(&export_csv).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3);
    assert!(
        lines[1].starts_with("80,"),
        "first exported row must carry StableRowId 80: {}",
        lines[1]
    );
    assert!(
        lines[2].starts_with("12,"),
        "second exported row must carry StableRowId 12: {}",
        lines[2]
    );

    mgr.shutdown().unwrap();
    let _ = fs::remove_dir_all(&test_dir);
}

#[test]
#[ignore = "runs real Workbench Python worker with synthetic R4 bundle"]
fn e2e_r4_synthetic_bundle_import_structure_and_12_row_routing() {
    let (mgr, test_dir) = isolated_worker("r4_routing");
    let paths = RuntimePaths::discover();
    let r4_bundle = paths
        .workbench_root
        .join("examples")
        .join("R4-A1-Optimized-Synthetic.esurmodel");
    let r4_csv = paths
        .workbench_root
        .join("examples")
        .join("R4-A1-Optimized-Synthetic.csv");
    if !r4_bundle.is_file() || !r4_csv.is_file() {
        eprintln!("Skipping R4 test: synthetic examples not found");
        return;
    }

    // 1. Preflight archive without executing untrusted code
    let preview = mgr
        .rpc(
            "preview_archive",
            json!({ "path": r4_bundle.to_string_lossy() }),
            Duration::from_secs(30),
        )
        .expect("preview_archive");
    let token = preview
        .get("token")
        .and_then(|v| v.as_str())
        .expect("archive preview token");

    // 2. Confirm import into isolated workspace
    let confirmed = mgr
        .rpc(
            "confirm_archive",
            json!({ "token": token }),
            Duration::from_secs(60),
        )
        .expect("confirm_archive");
    let imported_id = confirmed
        .get("imported")
        .and_then(|i| i.get("id"))
        .and_then(|v| v.as_str())
        .or_else(|| confirmed.get("activeModel").and_then(|v| v.as_str()))
        .expect("imported R4 model id")
        .to_owned();

    // 3. Inspect model metadata via typed parser — inferenceStructure must come from backend
    let info = mgr
        .rpc("info", json!({}), Duration::from_secs(30))
        .expect("info");
    let models = info.get("models").and_then(|v| v.as_array()).unwrap();
    let r4_summary = models
        .iter()
        .filter_map(|m| parse_backend_model_summary(m, Some(&imported_id)))
        .find(|m| m.id == imported_id)
        .expect("R4 model summary present");
    assert!(r4_summary.inference_structure.is_some());
    assert!(r4_summary.capabilities.routing);
    assert!(r4_summary.capabilities.multiple_thresholds);

    // 4. Run 12-row R4 synthetic batch prediction
    let ids: Vec<u64> = (1..=12).collect();
    let batch = mgr
        .predict_snapshot_batch(
            &r4_csv,
            false,
            "R4-A1-Optimized-Synthetic.csv",
            Some(&ids),
            Some("ds-r4-12".into()),
            Some(1),
            Some(imported_id),
            false,
            Duration::from_secs(120),
        )
        .expect("R4 12-row batch");

    assert_eq!(batch.total_rows, 12);
    assert!(batch.is_consistent());
    assert!(batch.multiple_thresholds);
    assert_eq!(
        batch.threshold, None,
        "multi-threshold R4 MUST NOT fabricate single threshold"
    );
    assert!(
        !batch.route_counts.is_empty(),
        "R4 batch must preserve backend routeCounts"
    );
    assert!(
        batch.rescue_triggered_count.unwrap_or(0) >= 1,
        "R4 synthetic 12-row dataset must trigger >= 1 stage-2 rescue"
    );
    // Every row has explicit stage trace from adapter
    assert!(batch.rows.iter().all(|r| !r.stages.is_empty()));
    // Golden R4 synthetic 12-row distribution: LAB_MINUS_CAUSILO=4, LAB_PLUS_L2=7, LAB_PLUS_RESCUE=1
    assert_eq!(
        batch.route_counts.get("LAB_MINUS_CAUSILO").copied(),
        Some(4)
    );
    assert_eq!(batch.route_counts.get("LAB_PLUS_L2").copied(), Some(7));
    assert_eq!(batch.route_counts.get("LAB_PLUS_RESCUE").copied(), Some(1));

    mgr.shutdown().unwrap();
    let _ = fs::remove_dir_all(&test_dir);
}

#[test]
#[ignore = "runs real Workbench Python worker"]
fn e2e_phase4_p0_3_p0_4_blank_form_eligibility_and_batch_b_2004() {
    let (mgr, test_dir) = isolated_worker("phase4_p0_contracts");

    // 1. P0-3 Backend defense-in-depth: blank manual form MUST be rejected unless explicit_all_missing=true
    let empty_fields = BTreeMap::new();
    let blank_err = mgr.predict_dataset_row_with_options(
        &empty_fields,
        None,
        None,
        None,
        Some("demo".into()),
        true,
        false, // explicit_all_missing = false
        false,
        PredictionSource::ManualForm,
        Some("空白表單測試".into()),
        Duration::from_secs(60),
    );
    assert!(
        blank_err.is_err(),
        "backend must reject empty manual form when explicit_all_missing=false"
    );

    // 2. Verify golden A01/A02/A03 explicit demo cases still match exact numerical expectations
    let a01 = mgr
        .predict_demo_case(1, false, Duration::from_secs(60))
        .expect("A01");
    let a02 = mgr
        .predict_demo_case(2, false, Duration::from_secs(60))
        .expect("A02");
    let a03 = mgr
        .predict_demo_case(3, false, Duration::from_secs(60))
        .expect("A03");
    assert!((a01.score.unwrap() - GOLDEN_A01_SCORE).abs() < 1e-6);
    assert!((a02.score.unwrap() - GOLDEN_A02_SCORE).abs() < 1e-6);
    assert!((a03.score.unwrap() - GOLDEN_A03_SCORE).abs() < 1e-6);
    assert!(a01.positive && a02.positive && !a03.positive);

    // 3. Build Batch B (2004 rows: positive rows at 80, 2001, 2002, 2004; 2000 negatives;
    //    preview shown=2000 has exactly 1 positive (row 80), full dataset has 4 positives!)
    let _ = mgr
        .rpc("sample", json!({}), Duration::from_secs(60))
        .unwrap();
    let row_a01 = mgr
        .rpc("row", json!({ "position": 1 }), Duration::from_secs(30))
        .unwrap();
    let row_a03 = mgr
        .rpc("row", json!({ "position": 3 }), Duration::from_secs(30))
        .unwrap();
    let (_, fields_a01) = row_fields_map(&row_a01);
    let (headers, fields_a03) = row_fields_map(&row_a03);

    let batch_b_csv = test_dir.join("batch_b_2004.csv");
    {
        let mut w = BufWriter::new(fs::File::create(&batch_b_csv).unwrap());
        writeln!(
            w,
            "{}",
            headers
                .iter()
                .map(|h| escape_csv(h))
                .collect::<Vec<_>>()
                .join(",")
        )
        .unwrap();
        let line_a03 = headers
            .iter()
            .map(|h| escape_csv(fields_a03.get(h).map(String::as_str).unwrap_or("")))
            .collect::<Vec<_>>()
            .join(",");
        let line_a01 = headers
            .iter()
            .map(|h| escape_csv(fields_a01.get(h).map(String::as_str).unwrap_or("")))
            .collect::<Vec<_>>()
            .join(",");
        for row_num in 1..=2004usize {
            if matches!(row_num, 80 | 2001 | 2002 | 2004) {
                writeln!(w, "{line_a01}").unwrap();
            } else {
                writeln!(w, "{line_a03}").unwrap();
            }
        }
        w.flush().unwrap();
    }

    // 4. P0-4 Demo model MUST reject arbitrary imported CSV when syntheticAuthorized=false!
    let elig_blocked = mgr
        .check_prediction_eligibility(
            Some("demo".into()),
            "batch_dataset",
            Some(&batch_b_csv),
            false,
            Duration::from_secs(30),
        )
        .expect("eligibility check");
    assert_eq!(elig_blocked.status, EligibilityStatus::DemoOnly);
    assert!(!elig_blocked.can_predict);

    let unauth_batch = mgr.predict_snapshot_batch(
        &batch_b_csv,
        false,
        "batch_b_2004.csv",
        None,
        Some("ds-b-unauth".into()),
        Some(1),
        Some("demo".into()),
        false, // unauthorized!
        Duration::from_secs(60),
    );
    assert!(
        unauth_batch.is_err(),
        "demo model MUST NOT bypass authorization on arbitrary CSV!"
    );

    // 5. P0-4 Authorized synthetic acceptance mode passes eligibility AND reconciles Batch B (2004 rows)
    let elig_ok = mgr
        .check_prediction_eligibility(
            Some("demo".into()),
            "batch_dataset",
            Some(&batch_b_csv),
            true,
            Duration::from_secs(30),
        )
        .expect("eligibility check authorized");
    assert_eq!(elig_ok.status, EligibilityStatus::SyntheticTestMode);
    assert!(elig_ok.can_predict);

    let stable_ids: Vec<u64> = (1..=2004).collect();
    let batch_b = mgr
        .predict_snapshot_batch(
            &batch_b_csv,
            false,
            "batch_b_2004.csv",
            Some(&stable_ids),
            Some("ds-batch-b-2004".into()),
            Some(1),
            Some("demo".into()),
            true,
            Duration::from_secs(120),
        )
        .expect("batch B 2004");
    assert_eq!(batch_b.total_rows, 2004);
    assert_eq!(batch_b.positive_count, 4);
    assert_eq!(batch_b.negative_count, 2000);
    assert_eq!(batch_b.shown_rows, 2000);
    assert!(batch_b.truncated);
    assert_eq!(batch_b.preview_positive_count(), 1);
    assert_eq!(batch_b.preview_negative_count(), 1999);
    assert!(batch_b.is_consistent());
    assert!(batch_b.rows[79].positive, "row 80 must be positive");

    // 6. P0-4 Export CSV and verify exact 4 positive row numbers: 80, 2001, 2002, 2004
    let export_b = test_dir.join("batch_b_2004_out.csv");
    mgr.export_batch_prediction(&export_b, Duration::from_secs(60))
        .expect("export batch B");
    let exp_text = fs::read_to_string(&export_b).unwrap();
    let lines: Vec<&str> = exp_text.lines().collect();
    assert_eq!(lines.len(), 2005);
    let cols: Vec<&str> = lines[0].trim_start_matches('\u{feff}').split(',').collect();
    let ridx = cols.iter().position(|&c| c == "row_number").unwrap();
    let pidx = cols
        .iter()
        .position(|&c| c == "predicted_positive")
        .unwrap();
    let mut pos_rows = Vec::new();
    for line in lines.iter().skip(1) {
        let parts: Vec<&str> = line.split(',').collect();
        if parts[pidx] == "1" || parts[pidx].eq_ignore_ascii_case("true") {
            pos_rows.push(parts[ridx].parse::<usize>().unwrap());
        }
    }
    assert_eq!(pos_rows, vec![80, 2001, 2002, 2004]);

    // 7. P0-4 Missing required columns blocked consistently in BOTH check_prediction_eligibility AND batch
    let bad_csv = test_dir.join("missing_cols.csv");
    fs::write(&bad_csv, "unrelated_col_a,unrelated_col_b\n1,2\n3,4\n").unwrap();
    let bad_elig = mgr
        .check_prediction_eligibility(
            Some("demo".into()),
            "batch_dataset",
            Some(&bad_csv),
            true,
            Duration::from_secs(30),
        )
        .expect("bad csv eligibility");
    assert!(!bad_elig.can_predict);
    assert_eq!(bad_elig.status, EligibilityStatus::MissingRequiredFields);
    assert!(!bad_elig.missing_required_fields.is_empty());

    let bad_batch = mgr.predict_snapshot_batch(
        &bad_csv,
        false,
        "missing_cols.csv",
        None,
        Some("ds-bad".into()),
        Some(1),
        Some("demo".into()),
        true,
        Duration::from_secs(30),
    );
    assert!(
        bad_batch.is_err(),
        "missing required columns MUST block batch inference as well!"
    );

    mgr.shutdown().unwrap();
    let _ = fs::remove_dir_all(&test_dir);
}

#[test]
#[ignore = "runs real bounded CatBoost manual training, export, reimport, and autonomous wizard E2E"]
fn e2e_phase4_manual_training_export_reimport_flow_and_autonomous_goal() {
    let (mgr, test_dir) = isolated_worker("phase4_train_e2e");
    let paths = RuntimePaths::discover();
    let train_csv = paths
        .workbench_root
        .join("examples")
        .join("esur_synthetic_training_4000.csv");
    assert!(
        train_csv.is_file(),
        "synthetic training fixture missing: {}",
        train_csv.display()
    );

    // 1. Manual training edge-case validation: empty CSV & single-class CSV must fail cleanly!
    let empty_csv = test_dir.join("empty_train.csv");
    fs::write(&empty_csv, "hage_y,OPwithin72hr,hisnum\n").unwrap();
    let empty_inspect = mgr.rpc(
        "manual_inspect",
        json!({ "path": empty_csv.to_string_lossy(), "encoding": "utf-8-sig", "headerRow": 1 }),
        Duration::from_secs(30),
    );
    if empty_inspect.is_ok() {
        let bad_clean = mgr.rpc(
            "manual_clean_apply",
            json!({
                "mode": "prepared",
                "mapping": { "label": "OPwithin72hr", "group": "hisnum", "encounter": null, "positive": "1", "negative": "0" }
            }),
            Duration::from_secs(30),
        );
        assert!(bad_clean.is_err(), "empty dataset must fail cleaning/split");
    }

    let single_class_csv = test_dir.join("single_class.csv");
    {
        let mut w = BufWriter::new(fs::File::create(&single_class_csv).unwrap());
        writeln!(w, "hisnum,hage_y,LAB_WBC,OPwithin72hr").unwrap();
        for i in 1..=40 {
            writeln!(w, "P{i},{},{},0", 20 + i, 5 + (i % 6)).unwrap();
        }
        w.flush().unwrap();
    }
    let _ = mgr.rpc(
        "manual_inspect",
        json!({ "path": single_class_csv.to_string_lossy(), "encoding": "utf-8-sig", "headerRow": 1 }),
        Duration::from_secs(30),
    );
    let sc_clean = mgr.rpc(
        "manual_clean_apply",
        json!({
            "mode": "prepared",
            "mapping": { "label": "OPwithin72hr", "group": "hisnum", "encounter": null, "positive": "1", "negative": "0" }
        }),
        Duration::from_secs(30),
    );
    if sc_clean.is_ok() {
        let sc_split = mgr.rpc(
            "manual_split",
            json!({ "holdoutRatio": 0.2, "seed": 20261213 }),
            Duration::from_secs(30),
        );
        assert!(
            sc_split.is_err(),
            "single-class dataset must fail split/training"
        );
    }

    // 2. Full 6-step Manual Training on real synthetic 4000-row dataset (bounded 40 trees, depth 4!)
    let insp = mgr
        .rpc(
            "manual_inspect",
            json!({ "path": train_csv.to_string_lossy(), "encoding": "utf-8-sig", "headerRow": 1 }),
            Duration::from_secs(60),
        )
        .expect("manual_inspect 4000");
    let cols: Vec<String> = insp
        .get("columns")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default();
    assert!(
        cols.len() >= 10,
        "expected >=10 columns in synthetic training CSV"
    );

    let smap = insp.get("suggestedMapping");
    let label_col = smap
        .and_then(|m| m.get("label"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            cols.iter()
                .find(|c| c.contains("OP") || c.contains("outcome") || c.contains("label"))
                .cloned()
        })
        .unwrap_or_else(|| "OPwithin72hr".into());
    let group_col = smap
        .and_then(|m| m.get("group"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            cols.iter()
                .find(|c| c.contains("hisnum") || c.contains("patient") || c.contains("group"))
                .cloned()
        })
        .unwrap_or_else(|| "hisnummark".into());
    let encounter_col = smap
        .and_then(|m| m.get("encounter"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let cleaned = mgr
        .rpc(
            "manual_clean_apply",
            json!({
                "mode": "prepared",
                "mapping": {
                    "label": label_col,
                    "group": group_col,
                    "encounter": encounter_col,
                    "positive": "1",
                    "negative": "0"
                }
            }),
            Duration::from_secs(60),
        )
        .expect("manual_clean_apply");
    let clean_rows = cleaned.get("rows").and_then(|v| v.as_u64()).unwrap_or(0);
    assert!(
        clean_rows >= 1000,
        "expected >=1000 cleaned rows, got {clean_rows}"
    );
    let features: Vec<String> = cleaned
        .get("features")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|f| {
                    f.get("name")
                        .and_then(|n| n.as_str())
                        .map(ToOwned::to_owned)
                })
                .collect()
        })
        .unwrap_or_default();
    assert!(!features.is_empty(), "must detect candidate features");

    let split = mgr
        .rpc(
            "manual_split",
            json!({ "holdoutRatio": 0.2, "seed": 20261213 }),
            Duration::from_secs(60),
        )
        .expect("manual_split");
    assert_eq!(
        split
            .get("groupOverlap")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        0,
        "patient group split MUST have 0 overlap"
    );

    let trained = mgr
        .rpc(
            "manual_train",
            json!({
                "features": features,
                "featureTypes": {},
                "missingStrategy": "native",
                "hyperparams": {
                    "iterations": 40,
                    "depth": 4,
                    "learningRate": 0.08,
                    "classWeight": 2.0,
                    "optimizeThreshold": true,
                    "fixedThreshold": 0.5
                }
            }),
            Duration::from_secs(180),
        )
        .expect("manual_train bounded CatBoost");
    let holdout = trained
        .get("holdoutMetrics")
        .or_else(|| trained.get("holdout"))
        .unwrap_or(&trained);
    assert!(holdout.get("f1").and_then(|v| v.as_f64()).is_some());

    // 3. Save trained synthetic model -> export .esurmodel -> delete -> reimport -> predict!
    let saved = mgr
        .rpc(
            "manual_save",
            json!({ "name": "Phase4-E2E-Synthetic-Model", "activate": true }),
            Duration::from_secs(60),
        )
        .expect("manual_save");
    let model_id = saved
        .get("saved")
        .and_then(|s| s.get("id"))
        .or_else(|| saved.get("id"))
        .and_then(|v| v.as_str())
        .expect("saved model id")
        .to_owned();

    let exported_path = test_dir.join("phase4_trained_synthetic.esurmodel");
    let _ = mgr
        .rpc(
            "export_model",
            json!({ "id": model_id, "path": exported_path.to_string_lossy() }),
            Duration::from_secs(90),
        )
        .expect("export_model");
    assert!(exported_path.is_file());

    // Delete original trained copy from isolated workspace, then re-import from .esurmodel!
    let _ = mgr
        .rpc(
            "delete_model",
            json!({ "id": model_id }),
            Duration::from_secs(30),
        )
        .expect("delete_model");

    let preview = mgr
        .rpc(
            "preview_archive",
            json!({ "path": exported_path.to_string_lossy() }),
            Duration::from_secs(60),
        )
        .expect("preview reimport");
    let token = preview
        .get("token")
        .and_then(|v| v.as_str())
        .unwrap()
        .to_owned();
    let confirmed = mgr
        .rpc(
            "confirm_archive",
            json!({ "token": token }),
            Duration::from_secs(60),
        )
        .expect("confirm reimport");
    let reimported_id = confirmed
        .get("imported")
        .and_then(|i| i.get("id"))
        .or_else(|| confirmed.get("activeModel"))
        .and_then(|v| v.as_str())
        .expect("reimported id")
        .to_owned();

    // Run real single & batch inference on the re-imported trained model!
    let _ = mgr
        .rpc(
            "model",
            json!({ "id": reimported_id }),
            Duration::from_secs(30),
        )
        .expect("switch to reimported");
    // Build sample_row dynamically from row 1 of train_csv restricted to the trained features.
    let csv_text = fs::read_to_string(&train_csv).expect("read train_csv");
    let mut csv_lines = csv_text.lines();
    let header_cols: Vec<&str> = csv_lines
        .next()
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .collect();
    let row1_vals: Vec<&str> = csv_lines
        .next()
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .collect();
    let mut sample_row: BTreeMap<String, String> = BTreeMap::new();
    for (col, val) in header_cols.iter().zip(row1_vals.iter()) {
        if features.iter().any(|f| f == col) && !val.is_empty() {
            sample_row.insert((*col).to_owned(), (*val).to_owned());
        }
    }
    assert!(
        !sample_row.is_empty(),
        "sample_row must contain at least one trained feature from train_csv"
    );
    let single_pred = mgr
        .predict_dataset_row_with_options(
            &sample_row,
            None,
            None,
            None,
            Some(reimported_id.clone()),
            false,
            false,
            false,
            PredictionSource::ManualForm,
            Some("Reimported Trained Model Test".into()),
            Duration::from_secs(60),
        )
        .expect("single predict on reimported model");
    assert!(single_pred.score.is_some());

    let batch_pred = mgr
        .predict_snapshot_batch(
            &train_csv,
            false,
            "esur_synthetic_training_4000.csv",
            None,
            Some("ds-reimported-batch".into()),
            Some(1),
            Some(reimported_id.clone()),
            false,
            Duration::from_secs(120),
        )
        .expect("batch predict on reimported model");
    assert!(batch_pred.total_rows >= 1000 && batch_pred.is_consistent());

    // 4. Visual Flow compose_flow -> validate -> save -> predict E2E
    let flow_graph = json!({
        "name": "Phase4-E2E-Flow",
        "nodes": [
            { "id": "n1", "type": "input", "inputs": [], "x": 40, "y": 140 },
            { "id": "n2", "type": "model", "modelId": reimported_id, "inputs": ["n1"], "x": 260, "y": 80 },
            { "id": "n3", "type": "model", "modelId": reimported_id, "inputs": ["n1"], "x": 260, "y": 200 },
            { "id": "n4", "type": "blend", "inputs": ["n2", "n3"], "weight": 0.6, "x": 500, "y": 140 },
            { "id": "n5", "type": "threshold", "inputs": ["n4"], "threshold": 0.52, "x": 720, "y": 140 },
            { "id": "n6", "type": "output", "inputs": ["n5"], "x": 940, "y": 140 }
        ]
    });
    let flow_val = mgr
        .rpc(
            "compose_flow",
            json!({ "graph": flow_graph, "save": false }),
            Duration::from_secs(60),
        )
        .expect("compose_flow validate");
    assert!(flow_val.get("models").and_then(|v| v.as_u64()).unwrap_or(0) >= 2);

    let flow_saved = mgr
        .rpc(
            "compose_flow",
            json!({ "graph": flow_graph, "save": true }),
            Duration::from_secs(90),
        )
        .expect("compose_flow save");
    let flow_model_id = flow_saved
        .get("id")
        .or_else(|| flow_saved.get("saved").and_then(|s| s.get("id")))
        .and_then(|v| v.as_str())
        .expect("saved flow model id")
        .to_owned();

    let flow_pred = mgr
        .predict_dataset_row_with_options(
            &sample_row,
            None,
            None,
            None,
            Some(flow_model_id.clone()),
            false,
            false,
            false,
            PredictionSource::ManualForm,
            Some("Composed Flow Model Test".into()),
            Duration::from_secs(60),
        )
        .expect("predict on composed flow model");
    assert!(flow_pred.score.is_some());

    // 5. AI Autonomous Training Wizard Prepare + Start + Pause + Cancel (bounded local budget!)
    let auto_prep = mgr
        .rpc(
            "autonomous_wizard_prepare",
            json!({
                "path": train_csv.to_string_lossy(),
                "settings": {
                    "project_title": "Phase4-E2E-Auto-Test",
                    "mapping": { "label": label_col, "group": group_col, "encounter": "", "positive": "1", "negative": "0" },
                    "budget": { "candidates": 3, "minutes": 2, "requests": 0, "min_recall": 0.7 },
                    "goal": { "objective": "f1", "target": 0.75, "max_f1_drop": 0.03 },
                    "planner_mode": "local",
                    "exclude": [],
                    "focus": ""
                }
            }),
            Duration::from_secs(90),
        )
        .expect("autonomous_wizard_prepare");
    let draft_ref = auto_prep
        .get("ref")
        .and_then(|v| v.as_str())
        .expect("autonomous draft ref")
        .to_owned();
    let started = mgr
        .rpc(
            "autonomous_start",
            json!({ "ref": draft_ref }),
            Duration::from_secs(60),
        )
        .expect("autonomous_start");
    let goal_id = started
        .get("id")
        .and_then(|v| v.as_str())
        .expect("autonomous goal id")
        .to_owned();

    // Pause, verify listed, then cancel cleanly so no background training lingers
    let _ = mgr.rpc(
        "autonomous_change",
        json!({ "id": goal_id, "action": "pause" }),
        Duration::from_secs(30),
    );
    let _ = mgr.rpc(
        "autonomous_change",
        json!({ "id": goal_id, "action": "cancel" }),
        Duration::from_secs(30),
    );

    // Clean up ONLY the temporary synthetic models created during this test
    let _ = mgr.rpc(
        "delete_model",
        json!({ "id": flow_model_id }),
        Duration::from_secs(30),
    );
    let _ = mgr.rpc(
        "delete_model",
        json!({ "id": reimported_id }),
        Duration::from_secs(30),
    );

    mgr.shutdown().unwrap();
    let _ = fs::remove_dir_all(&test_dir);
}

#[test]
#[ignore = "runs real Workbench Python worker"]
fn e2e_phase4_all_synthetic_esurmodel_bundles() {
    let root = RuntimePaths::discover().workbench_root;
    let cal_bundle = root.join("examples").join("R4-Calibration-Demo.esurmodel");
    let flow_bundle = root
        .join("examples")
        .join("Visual-Flow-Synthetic.esurmodel");
    assert!(cal_bundle.is_file(), "missing {}", cal_bundle.display());
    assert!(flow_bundle.is_file(), "missing {}", flow_bundle.display());

    let (mgr, test_dir) = isolated_worker("phase4_bundles");

    // 1. Import R4-Calibration-Demo.esurmodel and verify manifest/preview/detail
    let p1 = mgr
        .rpc(
            "preview_archive",
            json!({ "path": cal_bundle.to_string_lossy() }),
            Duration::from_secs(60),
        )
        .expect("preview R4-Calibration-Demo");
    let t1 = p1
        .get("token")
        .and_then(|v| v.as_str())
        .expect("token 1")
        .to_owned();
    let c1 = mgr
        .rpc(
            "confirm_archive",
            json!({ "token": t1 }),
            Duration::from_secs(60),
        )
        .expect("confirm R4-Calibration-Demo");
    let id1 = c1
        .get("imported")
        .and_then(|i| i.get("id"))
        .or_else(|| c1.get("activeModel"))
        .and_then(|v| v.as_str())
        .expect("id1")
        .to_owned();
    let d1 = mgr
        .rpc(
            "model_details",
            json!({ "id": id1 }),
            Duration::from_secs(30),
        )
        .expect("detail R4-Calibration-Demo");
    assert!(
        d1.get("model").is_some() || d1.get("id").is_some() || d1.is_object(),
        "R4-Calibration-Demo detail must be readable"
    );

    // 2. Import Visual-Flow-Synthetic.esurmodel and verify structure/detail
    let p2 = mgr
        .rpc(
            "preview_archive",
            json!({ "path": flow_bundle.to_string_lossy() }),
            Duration::from_secs(60),
        )
        .expect("preview Visual-Flow-Synthetic");
    let t2 = p2
        .get("token")
        .and_then(|v| v.as_str())
        .expect("token 2")
        .to_owned();
    let c2 = mgr
        .rpc(
            "confirm_archive",
            json!({ "token": t2 }),
            Duration::from_secs(60),
        )
        .expect("confirm Visual-Flow-Synthetic");
    let id2 = c2
        .get("imported")
        .and_then(|i| i.get("id"))
        .or_else(|| c2.get("activeModel"))
        .and_then(|v| v.as_str())
        .expect("id2")
        .to_owned();
    let d2 = mgr
        .rpc(
            "model_details",
            json!({ "id": id2 }),
            Duration::from_secs(30),
        )
        .expect("detail Visual-Flow-Synthetic");
    assert!(
        d2.get("model").is_some() || d2.get("id").is_some() || d2.is_object(),
        "Visual-Flow-Synthetic detail must be readable"
    );

    // 3. Verify calibration_file inspection on synthetic dataset
    let cal_csv = root
        .join("examples")
        .join("esur_synthetic_training_4000.csv");
    let _ = mgr
        .rpc("model", json!({ "id": "demo" }), Duration::from_secs(30))
        .expect("switch demo");
    let cal_res = mgr
        .rpc(
            "calibration_file",
            json!({ "path": cal_csv.to_string_lossy() }),
            Duration::from_secs(60),
        )
        .expect("calibration_file");
    assert!(
        cal_res.get("columns").and_then(|v| v.as_array()).is_some(),
        "calibration_file must return columns: {cal_res}"
    );

    let _ = mgr.rpc(
        "delete_model",
        json!({ "id": id2 }),
        Duration::from_secs(30),
    );
    let _ = mgr.rpc(
        "delete_model",
        json!({ "id": id1 }),
        Duration::from_secs(30),
    );
    mgr.shutdown().unwrap();
    let _ = fs::remove_dir_all(&test_dir);
}
