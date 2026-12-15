//! Reproducible automation harness for Phase 3 Release benchmarks, independent per-scale
//! 300-frame GPU canvas benchmarks, same-state Light/Dark visual comparison capture, and
//! full desktop E2E regression tests (Codex 2001-row batch + edit-and-predict + stability).

use crate::actions::{has_automation_signal, log_automation_event};
use crate::state::{ActiveModal, PredictMode, WorkbenchApp};
use esur_core::{ModelSummary, WorkspacePage};
use esur_flow::{FlowDraft, FlowTemplate, generate_stress_dag};
use gpui::{Context, ScrollStrategy};
use serde_json::json;
use std::time::Duration;

impl WorkbenchApp {
    pub fn start_automation_script(&self, script: String, cx: &mut Context<Self>) {
        let idle_sec: u64 = std::env::var("ESUR_BENCH_IDLE_SEC")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(15);
        let after_sec: u64 = std::env::var("ESUR_BENCH_AFTER_SEC")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(15);

        cx.spawn(async move |this, cx| {
            let timer = cx.background_executor().clone();
            match script.as_str() {
                "r4-private-smoke" if std::env::var("ESUR_GPUI_R4_SMOKE").as_deref() == Ok("1") => {
                    let _ = this.update(cx, |app, cx| {
                        app.settings.assistant_open = false;
                        app.navigate(WorkspacePage::Predict, cx);
                        app.predict_mode = PredictMode::Manual;
                        app.refresh_backend_models(cx);
                    });
                    for _ in 0..600 {
                        timer.timer(Duration::from_millis(200)).await;
                        let ready = this.update(cx, |app, cx| {
                            let candidates: Vec<_> = app.models.iter()
                                .filter(|m| m.engine == "r4_a1_optimized"
                                    && m.version == "20261210.1" && m.usable && m.context_bound)
                                .map(|m| m.id.clone()).collect();
                            if let [id] = candidates.as_slice() {
                                if id == &app.active_model_id {
                                    return !app.tasks.is_kind_busy(esur_core::TaskKind::ModelSwitch);
                                }
                                app.select_active_model_unchecked(id.clone(), cx);
                            }
                            false
                        }).unwrap_or(false);
                        if ready { break; }
                    }
                    let ready = this.update(cx, |app, cx| {
                        if let Some(model) = app.active_model()
                            && model.engine == "r4_a1_optimized" && model.version == "20261210.1"
                            && model.context_bound && model.usable
                        {
                            log_automation_event("R4_ENVIRONMENT_READY");
                            if std::env::var("ESUR_GPUI_R4_SMOKE_READY_ONLY").as_deref() != Ok("1") {
                                app.warm_or_unload_model(model.id.clone(), true, cx);
                            }
                            return true;
                        }
                        false
                    }).unwrap_or(false);
                    if !ready {
                        log_automation_event("R4_NOT_READY");
                        return;
                    }
                    if std::env::var("ESUR_GPUI_R4_SMOKE_READY_ONLY").as_deref() == Ok("1") {
                        return;
                    }
                    while this.update(cx, |app, _| app.prediction_worker_busy()).unwrap_or(false) {
                        timer.timer(Duration::from_millis(250)).await;
                    }
                    if !this.update(cx, |app, _| app.active_model().is_some_and(|m| m.loaded)).unwrap_or(false) {
                        log_automation_event("R4_WARM_FAILED");
                        return;
                    }
                    log_automation_event("R4_WARM_OK");
                    for (case, age, lab, value, bp) in [
                        ("plus", "35", "LAB_WBC", "0", "124"),
                        ("unknown", "21", "LAB_HGB", "15.2", ""),
                    ] {
                        let _ = this.update(cx, |app, cx| {
                            app.fill_demo_manual_sample(cx);
                            app.manual_fields.clear();
                            for (key, val) in [("hage_y", age), (lab, value), ("VS_hbp1", bp)] {
                                if !val.is_empty() {
                                    app.manual_fields.insert(key.into(), val.into());
                                }
                            }
                            if case == "unknown" {
                                app.manual_fields.insert("ER_hicd10_0".into(), "ZZZZ999".into());
                            }
                            app.manual_initial_fields = app.manual_fields.clone();
                            app.sync_all_manual_field_inputs(cx);
                            app.run_single_prediction(cx);
                        });
                        log_automation_event(&format!("R4_STARTED {case}"));
                        while this.update(cx, |app, _| app.predict_busy).unwrap_or(false) {
                            timer.timer(Duration::from_millis(250)).await;
                        }
                        let result = this.update(cx, |app, _| {
                            app.single_result.as_ref().filter(|p| p.model_id == app.active_model_id
                                && p.score.is_some_and(f64::is_finite) && p.prediction.is_some()
                                && p.route.is_some() && p.threshold.is_some()).map(|p|
                                    json!({"case":case,"route":p.route,"prediction":p.prediction,
                                        "score":p.score,"threshold":p.threshold,"wall_ms":p.timing.wall_total_ms}))
                        }).ok().flatten();
                        if let Some(result) = result {
                            log_automation_event(&format!("R4_OK {result}"));
                        } else {
                            log_automation_event(&format!("R4_FAILED {case}"));
                            return;
                        }
                        timer.timer(Duration::from_secs(5)).await;
                    }
                    log_automation_event("R4_SINGLE_SMOKE_COMPLETE");
                    if let (Ok(source), Ok(destination)) = (
                        std::env::var("ESUR_GPUI_R4_SMOKE_CSV"),
                        std::env::var("ESUR_GPUI_R4_SMOKE_EXPORT"),
                    ) {
                        let _ = this.update(cx, |app, cx| {
                            app.load_data_file_path_unchecked(source.into(), cx);
                        });
                        for _ in 0..240 {
                            timer.timer(Duration::from_millis(250)).await;
                            if this.update(cx, |app, _| app.batch_eligibility.as_ref()
                                .is_some_and(|state| state.can_predict)).unwrap_or(false) {
                                break;
                            }
                        }
                        let started = this.update(cx, |app, cx| {
                            if !app.batch_eligibility.as_ref().is_some_and(|state| state.can_predict) {
                                return false;
                            }
                            app.open_batch_mode_with_current_dataset(cx);
                            app.run_batch_prediction(false, cx);
                            app.batch_busy
                        }).unwrap_or(false);
                        if !started {
                            log_automation_event("R4_BATCH_NOT_READY");
                            return;
                        }
                        log_automation_event("R4_BATCH_STARTED");
                        while this.update(cx, |app, _| app.batch_busy).unwrap_or(false) {
                            timer.timer(Duration::from_millis(250)).await;
                        }
                        let valid = this.update(cx, |app, _| app.batch_result.as_ref()
                            .is_some_and(|batch| batch.total_rows == 2
                                && batch.model_id == app.active_model_id && batch.rows.len() == 2))
                            .unwrap_or(false);
                        if !valid {
                            log_automation_event("R4_BATCH_FAILED");
                            return;
                        }
                        log_automation_event("R4_BATCH_OK");
                        let _ = this.update(cx, |app, cx| {
                            app.export_batch_results_to_path(destination.clone().into(), cx);
                        });
                        while this.update(cx, |app, _| app.batch_busy).unwrap_or(false) {
                            timer.timer(Duration::from_millis(250)).await;
                        }
                        if !std::path::Path::new(&destination).is_file() {
                            log_automation_event("R4_EXPORT_FAILED");
                            return;
                        }
                        log_automation_event("R4_EXPORT_OK");
                        timer.timer(Duration::from_secs(5)).await;
                    }
                    let _ = this.update(cx, |app, cx| {
                        app.warm_or_unload_model(app.active_model_id.clone(), false, cx);
                    });
                    while this.update(cx, |app, _| app.prediction_worker_busy()).unwrap_or(false) {
                        timer.timer(Duration::from_millis(250)).await;
                    }
                    if this.update(cx, |app, _| app.active_model().is_some_and(|m| !m.loaded))
                        .unwrap_or(false) {
                        log_automation_event("R4_UNLOAD_OK");
                    } else {
                        log_automation_event("R4_UNLOAD_FAILED");
                    }
                }
                "bench-full" => {
                    timer.timer(Duration::from_millis(32)).await;
                    log_automation_event("READY");
                    log_automation_event("IDLE_WAIT_START");
                    timer.timer(Duration::from_secs(idle_sec)).await;
                    log_automation_event("IDLE_SAMPLE_START");
                    while !has_automation_signal("go-pred") {
                        timer.timer(Duration::from_millis(80)).await;
                    }
                    log_automation_event("IDLE_DONE");

                    // 3-case predictions (cold A01 -> warm A02 -> warm A03)
                    for id in [1u8, 2u8, 3u8] {
                        log_automation_event(&format!("PRED_START\tA0{id}"));
                        let _ = this.update(cx, |app, cx| {
                            app.run_demo_case_prediction(id, cx);
                        });
                        loop {
                            timer.timer(Duration::from_millis(25)).await;
                            let done = this
                                .update(cx, |app, _| {
                                    if !app.predict_busy {
                                        if let Some(p) = &app.single_result {
                                            return Some(format!(
                                                "PRED_DONE\tA0{id}\t{:.6}\twall={:.1}\tipc={:.1}\tpre={:.2}\tinf={:.2}\tser={:.2}\treused={}",
                                                p.score.unwrap_or(f64::NAN),
                                                p.timing.wall_total_ms,
                                                p.timing.ipc_ms,
                                                p.timing.python_preprocess_ms,
                                                p.timing.python_inference_ms,
                                                p.timing.serialize_ms,
                                                p.timing.worker_reused,
                                            ));
                                        }
                                        return Some(format!("PRED_ERR\tA0{id}"));
                                    }
                                    None
                                })
                                .ok()
                                .flatten();
                            if let Some(m) = done {
                                log_automation_event(&m);
                                break;
                            }
                        }
                        timer.timer(Duration::from_millis(180)).await;
                    }

                    // 10k table scroll + CJK "闌尾" + sort
                    log_automation_event("TABLE_START");
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::Data, cx);
                        app.load_synthetic_table_rows(10_000, false, cx);
                    });
                    timer.timer(Duration::from_millis(350)).await;
                    for target in [1500usize, 4500, 7500, 9600, 0] {
                        let _ = this.update(cx, |app, cx| {
                            app.table_scroll.scroll_to_item(target, ScrollStrategy::Top);
                            cx.notify();
                        });
                        timer.timer(Duration::from_millis(150)).await;
                    }
                    let _ = this.update(cx, |app, cx| {
                        app.table_search_input
                            .update(cx, |i, cx| i.set_text("闌尾", cx));
                        if let Some(ds) = app.dataset.as_mut() {
                            ds.set_search("闌尾".into());
                        }
                        cx.notify();
                    });
                    timer.timer(Duration::from_millis(250)).await;
                    log_automation_event("TABLE_DONE");

                    // 500-node flow canvas zoom/pan/drag
                    log_automation_event("FLOW_START");
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::ModelsFlow, cx);
                        app.flow_canvas.update(cx, |fc, cx| {
                            fc.set_draft(generate_stress_dag(500), cx);
                            fc.begin_benchmark_run(5);
                        });
                    });
                    for step in 0..30 {
                        timer.timer(Duration::from_millis(20)).await;
                        let _ = this.update(cx, |app, cx| {
                            app.flow_canvas.update(cx, |fc, cx| {
                                fc.step_benchmark(
                                    if step % 2 == 0 { 1.04 } else { 0.96 },
                                    16.0,
                                    -10.0,
                                    step % 5 == 0,
                                    cx,
                                );
                            });
                        });
                    }
                    let snap = this
                        .update(cx, |app, cx| app.flow_canvas.read(cx).bench_snapshot())
                        .unwrap_or_default();
                    log_automation_event(&format!(
                        "FLOW_DONE\tcpu_p50={:.3}\tcpu_p95={:.3}\tcpu_p99={:.3}\tiv_p50={:.2}\tiv_p95={:.2}\tfps={:.1}\tn={}",
                        snap.cpu_paint_callback_ms.p50,
                        snap.cpu_paint_callback_ms.p95,
                        snap.cpu_paint_callback_ms.p99,
                        snap.frame_interval_ms.p50,
                        snap.frame_interval_ms.p95,
                        snap.effective_cadence_fps,
                        snap.cpu_paint_callback_ms.sample_count
                    ));

                    // 100k threshold sweep + optimize (explicit opt-in synthetic benchmark)
                    log_automation_event("THRESH_START");
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::ModelsThresholds, cx);
                        app.load_synthetic_threshold_benchmark(cx);
                    });
                    for t in [0.30, 0.55, 0.72] {
                        timer.timer(Duration::from_millis(120)).await;
                        let _ = this.update(cx, |app, cx| app.set_threshold_value(t, cx));
                    }
                    let _ = this.update(cx, |app, cx| app.optimize_current_threshold(cx));
                    timer.timer(Duration::from_millis(200)).await;
                    log_automation_event("THRESH_DONE");

                    // Non-destructive release + shutdown worker -> settle
                    let _ = this.update(cx, |app, cx| {
                        app.release_derived_data_cache(cx);
                        app.dataset = None;
                        app.unload_python_worker(cx);
                        app.navigate(WorkspacePage::Predict, cx);
                    });
                    log_automation_event("AFTER_WAIT_START");
                    timer.timer(Duration::from_secs(after_sec)).await;
                    log_automation_event("AFTER_SAMPLE_START");
                    while !has_automation_signal("go-exit") {
                        timer.timer(Duration::from_millis(80)).await;
                    }
                    log_automation_event("BENCH_COMPLETE");
                }
                // Fixed Codex P0 #4 benchmark:
                // Independent per-scale reset, explicit warmup discard, >=300 interactive frames
                // per scale (100, 500, 1000, 2000), recording BOTH CPU paint callback AND wall-clock
                // frame interval + input latency + dropped/long frames + viewport + visible counts!
                "flow-bench-scale" => {
                    let frames_per_scale: usize = std::env::var("ESUR_FLOW_BENCH_FRAMES")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(310);
                    let warmup_frames: usize = 15;
                    log_automation_event("FLOW_SCALE_START");
                    let _ = this.update(cx, |app, cx| {
                        app.settings.assistant_open = false;
                        app.navigate(WorkspacePage::ModelsFlow, cx);
                    });
                    timer.timer(Duration::from_millis(300)).await;

                    for count in [100usize, 500, 1000, 2000] {
                        let _ = this.update(cx, |app, cx| {
                            app.flow_canvas.update(cx, |fc, cx| {
                                // `set_draft` clears all prior samples; `begin_benchmark_run` sets warmup discard!
                                fc.set_draft(generate_stress_dag(count), cx);
                                fc.begin_benchmark_run(warmup_frames);
                            });
                        });
                        timer.timer(Duration::from_millis(120)).await;

                        let total_steps = warmup_frames + frames_per_scale;
                        for step in 0..total_steps {
                            timer.timer(Duration::from_millis(16)).await;
                            let _ = this.update(cx, |app, cx| {
                                app.flow_canvas.update(cx, |fc, cx| {
                                    fc.step_benchmark(
                                        if step % 2 == 0 { 1.03 } else { 0.97087 },
                                        if step % 4 < 2 { 10.0 } else { -10.0 },
                                        if step % 6 < 3 { -6.0 } else { 6.0 },
                                        step % 8 == 0,
                                        cx,
                                    );
                                });
                            });
                        }
                        timer.timer(Duration::from_millis(120)).await;

                        let snap = this
                            .update(cx, |app, cx| app.flow_canvas.read(cx).bench_snapshot())
                            .unwrap_or_default();
                        let json_line = serde_json::to_string(&snap).unwrap_or_default();
                        log_automation_event(&format!("FLOW_SCALE_JSON\t{count}\t{json_line}"));
                    }
                    log_automation_event("FLOW_SCALE_DONE");
                }
                // Full Phase 3 stability test (100+ page switches, 100 filters, 100 zooms, predictions,
                // model load/unload cycles — configurable duration/cycles!)
                "stability-cycle" => {
                    let cycles: usize = std::env::var("ESUR_STABILITY_CYCLES")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(100);
                    let pred_count: usize = std::env::var("ESUR_STABILITY_PREDS")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(100);
                    let unload_cycles: usize = std::env::var("ESUR_STABILITY_UNLOADS")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(30);

                    log_automation_event(&format!(
                        "STABILITY_START\tcycles={cycles}\tpreds={pred_count}\tunloads={unload_cycles}"
                    ));

                    // Load 10k table once
                    let _ = this.update(cx, |app, cx| {
                        app.load_synthetic_table_rows(10_000, false, cx);
                    });
                    timer.timer(Duration::from_millis(400)).await;

                    // 100x page switches + 100x table filters + 100x flow zooms
                    let queries = ["闌尾", "頭部", "膽道", "胸痛", "骨科", ""];
                    for i in 0..cycles {
                        let q = queries[i % queries.len()].to_owned();
                        let _ = this.update(cx, |app, cx| {
                            app.navigate(WorkspacePage::Data, cx);
                            if let Some(ds) = app.dataset.as_mut() {
                                ds.set_search(q);
                            }
                            app.navigate(WorkspacePage::ModelsFlow, cx);
                            app.flow_canvas.update(cx, |fc, cx| {
                                fc.zoom_by(if i % 2 == 0 { 1.05 } else { 0.952 }, cx);
                            });
                            app.navigate(WorkspacePage::ModelsInstalled, cx);
                            app.navigate(WorkspacePage::Predict, cx);
                        });
                        timer.timer(Duration::from_millis(30)).await;
                    }
                    log_automation_event("STABILITY_UI_LOOPS_DONE");

                    // 100x predictions (warm worker) + 30x model unload/reload cycles
                    for p_idx in 0..pred_count {
                        let case_id = ((p_idx % 3) + 1) as u8;
                        let _ = this.update(cx, |app, cx| {
                            app.run_demo_case_prediction(case_id, cx);
                        });
                        for _ in 0..300 {
                            timer.timer(Duration::from_millis(20)).await;
                            let busy = this
                                .update(cx, |app, _| app.predict_busy)
                                .unwrap_or(false);
                            if !busy {
                                break;
                            }
                        }
                        if unload_cycles > 0
                            && (p_idx + 1) % (pred_count / unload_cycles).max(1) == 0
                        {
                            let _ = this.update(cx, |app, cx| {
                                app.release_model_cache(cx);
                            });
                            timer.timer(Duration::from_millis(120)).await;
                        }
                    }
                    log_automation_event("STABILITY_PRED_LOOPS_DONE");

                    let _ = this.update(cx, |app, cx| {
                        app.unload_python_worker(cx);
                    });
                    timer.timer(Duration::from_millis(300)).await;
                    log_automation_event("STABILITY_DONE");
                }
                // Same-state Phase 3 screenshot tour matching Electron baseline 1:1!
                "screenshot-tour-phase3" => {
                    log_automation_event("TOUR_START");
                    macro_rules! capture_stage {
                        ($name:expr) => {{
                            timer.timer(Duration::from_millis(360)).await;
                            log_automation_event(&format!("SHOT_READY\t{}", $name));
                            while !has_automation_signal(&format!("next-{}", $name)) {
                                timer.timer(Duration::from_millis(50)).await;
                            }
                        }};
                    }

                    // 1. Predict Manual (with AI Assistant open — matching Electron initial state!)
                    let _ = this.update(cx, |app, cx| {
                        app.settings.assistant_open = true;
                        app.navigate(WorkspacePage::Predict, cx);
                        app.predict_mode = PredictMode::Manual;
                        cx.notify();
                    });
                    capture_stage!("predict-manual");

                    // 2. Predict Manual after filling demo sample + running real prediction
                    let _ = this.update(cx, |app, cx| {
                        app.fill_demo_manual_sample(cx);
                        app.run_single_prediction(cx);
                    });
                    for _ in 0..400 {
                        timer.timer(Duration::from_millis(60)).await;
                        let busy = this.update(cx, |app, _| app.predict_busy).unwrap_or(false);
                        if !busy {
                            break;
                        }
                    }
                    capture_stage!("predict-result");

                    // 3. Predict Batch mode
                    let _ = this.update(cx, |app, cx| {
                        app.predict_mode = PredictMode::Batch;
                        cx.notify();
                    });
                    capture_stage!("predict-batch");

                    // 4. Assistant collapsed
                    let _ = this.update(cx, |app, cx| {
                        app.settings.assistant_open = false;
                        app.predict_mode = PredictMode::Manual;
                        cx.notify();
                    });
                    capture_stage!("predict-no-assistant");

                    // 5. Data Preview Drawer + Full Data Table
                    let _ = this.update(cx, |app, cx| {
                        app.settings.assistant_open = true;
                        app.load_synthetic_table_rows(10_000, false, cx);
                        app.navigate(WorkspacePage::Data, cx);
                    });
                    timer.timer(Duration::from_millis(300)).await;
                    let _ = this.update(cx, |app, cx| {
                        app.table_search_input
                            .update(cx, |i, cx| i.set_text("闌尾", cx));
                        if let Some(ds) = app.dataset.as_mut() {
                            ds.set_search("闌尾".into());
                        }
                        cx.notify();
                    });
                    capture_stage!("data-preview");

                    // 6. Models Installed
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::ModelsInstalled, cx);
                        app.expanded_model_id = Some(app.active_model_id.clone());
                        cx.notify();
                    });
                    capture_stage!("models-installed");

                    // 7. R4 Inference Structure Modal (synthetic preview clearly marked)
                    let _ = this.update(cx, |app, cx| {
                        let synth_r4 = ModelSummary {
                            id: "r4-demo-preview".into(),
                            name: "R4-A1-Optimized (人工預覽)".into(),
                            version: "20261210.1".into(),
                            source_label: "人工示範展示".into(),
                            engine: "r4_a1_optimized".into(),
                            demo: true,
                            features: 182,
                            thresholds: [
                                ("l2".into(), 0.474551),
                                ("lab_minus_causilo".into(), 0.474726),
                                ("rescue_causilo".into(), 0.476123),
                            ]
                            .into_iter()
                            .collect(),
                            inference_structure: Some(json!({
                                "kind": "r4_a1_optimized",
                                "labCount": 38,
                                "rescueBlocks": ["S00-S09", "S20-S29", "T07"],
                                "weights": { "catboost_k4": 0.5, "tabpfn_fast_k2": 0.5 }
                            })),
                            ..Default::default()
                        };
                        app.active_modal = Some(ActiveModal::R4Structure {
                            model: synth_r4,
                            prediction: None,
                        });
                        cx.notify();
                    });
                    capture_stage!("r4-structure");

                    // 8. Models Rank
                    let _ = this.update(cx, |app, cx| {
                        app.active_modal = None;
                        app.navigate(WorkspacePage::ModelsRank, cx);
                        cx.notify();
                    });
                    capture_stage!("models-rank");

                    // 9. Flow Editor
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::ModelsFlow, cx);
                        app.flow_canvas.update(cx, |fc, cx| {
                            fc.set_draft(FlowDraft::from_template(FlowTemplate::DualBlend), cx);
                        });
                        cx.notify();
                    });
                    capture_stage!("models-flow");

                    // 10. Threshold Optimization
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::ModelsThresholds, cx);
                        cx.notify();
                    });
                    capture_stage!("models-thresholds");

                    // 11. Manual Training (6 steps)
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::TrainManual, cx);
                        cx.notify();
                    });
                    capture_stage!("train-manual");

                    // 12. AI Autonomous Training
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::TrainAi, cx);
                        cx.notify();
                    });
                    capture_stage!("train-ai");

                    // 13. Settings
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::Settings, cx);
                        cx.notify();
                    });
                    capture_stage!("settings");

                    // 14. Clean shutdown
                    let _ = this.update(cx, |app, cx| {
                        app.unload_python_worker(cx);
                    });
                    log_automation_event("TOUR_DONE");
                }
                // Desktop E2E verification for Codex's exact 2001/2004-row batch cases!
                "e2e-codex-2001-ui" => {
                    if let Ok(csv_path) = std::env::var("ESUR_TEST_BATCH_CSV") {
                        let out_csv = std::env::var("ESUR_TEST_EXPORT_CSV").ok();
                        let auth_demo = std::env::var("ESUR_TEST_SYNTHETIC_DEMO")
                            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                            .unwrap_or(true);
                        log_automation_event("E2E_2001_START");
                        let _ = this.update(cx, |app, cx| {
                            app.navigate(WorkspacePage::Predict, cx);
                            app.predict_mode = PredictMode::Batch;
                            app.synthetic_demo_test_authorized = auth_demo;
                            app.load_data_file_path_unchecked(csv_path.into(), cx);
                        });
                        // Wait for dataset load AND real backend eligibility verdict (not pending Unknown!)
                        for _ in 0..400 {
                            timer.timer(Duration::from_millis(50)).await;
                            let ready = this
                                .update(cx, |app, _| {
                                    !app.table_loading
                                        && app.dataset.is_some()
                                        && app.batch_eligibility.as_ref().is_some_and(|e| {
                                            e.status != esur_core::EligibilityStatus::Unknown
                                        })
                                })
                                .unwrap_or(false);
                            if ready {
                                break;
                            }
                        }
                        let (elig_log, can_pred) = this
                            .update(cx, |app, _| {
                                app.batch_eligibility
                                    .as_ref()
                                    .map(|e| {
                                        (
                                            format!(
                                                "status={:?}\tcan_predict={}\tsummary={}",
                                                e.status,
                                                e.can_predict,
                                                e.summary_banner()
                                            ),
                                            e.can_predict,
                                        )
                                    })
                                    .unwrap_or_else(|| ("NONE".into(), false))
                            })
                            .unwrap_or_else(|_| ("NONE".into(), false));
                        log_automation_event(&format!("E2E_2001_ELIGIBILITY\t{elig_log}"));
                        let _ = this.update(cx, |app, cx| {
                            app.run_batch_prediction(false, cx);
                        });
                        let wait_ticks = if can_pred { 600 } else { 15 };
                        for _ in 0..wait_ticks {
                            timer.timer(Duration::from_millis(100)).await;
                            let done = this
                                .update(cx, |app, _| !app.batch_busy && app.batch_result.is_some())
                                .unwrap_or(false);
                            if done {
                                break;
                            }
                        }
                        let summary = this
                            .update(cx, |app, _| {
                                app.batch_result.as_ref().map(|b| {
                                    format!(
                                        "total={}\tpos={}\tneg={}\tshown={}\ttrunc={}\tprev_pos={}\tconsistent={}",
                                        b.total_rows,
                                        b.positive_count,
                                        b.negative_count,
                                        b.shown_rows,
                                        b.truncated,
                                        b.preview_positive_count(),
                                        b.is_consistent()
                                    )
                                })
                            })
                            .ok()
                            .flatten()
                            .unwrap_or_else(|| "NONE".into());
                        log_automation_event(&format!("E2E_2001_RESULT\t{summary}"));

                        if let Some(dest) = out_csv {
                            let _ = this.update(cx, |app, cx| {
                                app.export_batch_results_to_path(dest.into(), cx);
                            });
                            timer.timer(Duration::from_millis(1500)).await;
                        }
                        let _ = this.update(cx, |app, cx| {
                            app.unload_python_worker(cx);
                        });
                        timer.timer(Duration::from_millis(300)).await;
                        log_automation_event("E2E_2001_DONE");
                    }
                }
                // Phase 4 Section 19: Real >= 1800-second (30+ minute) distributed continuous soak test!
                // Operations are evenly distributed across >=30 minutes (NOT burst in 20s + sleep!).
                "soak-30m" => {
                    let min_secs: u64 = std::env::var("ESUR_SOAK_MIN_SECS")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(1830);
                    let rounds: usize = std::env::var("ESUR_SOAK_ROUNDS")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(36);
                    let t_start = std::time::Instant::now();
                    let mut total_ops = 0usize;
                    let mut ok_ops = 0usize;
                    let mut failed_ops = 0usize;
                    let mut page_switches = 0usize;
                    let mut search_ops = 0usize;
                    let mut flow_zooms = 0usize;
                    let mut pred_ops = 0usize;
                    let mut unload_reload_ops = 0usize;
                    let mut batch_ops = 0usize;
                    let mut csv_io_ops = 0usize;
                    let mut asst_toggles = 0usize;
                    let mut theme_toggles = 0usize;
                    let mut cancel_retry_ops = 0usize;
                    let mut flow_save_reopen_ops = 0usize;

                    let soak_tmp_dir = std::env::temp_dir()
                        .join(format!("esur-gpui-soak-{}", std::process::id()));
                    let _ = std::fs::create_dir_all(&soak_tmp_dir);

                    log_automation_event(&format!(
                        "SOAK_30M_START\tmin_secs={min_secs}\trounds={rounds}"
                    ));

                    // Load 10,000-row synthetic table once for search/filter/export verification
                    let _ = this.update(cx, |app, cx| {
                        app.load_synthetic_table_rows(10_000, false, cx);
                    });
                    for _ in 0..100 {
                        timer.timer(Duration::from_millis(50)).await;
                        let ready = this
                            .update(cx, |app, _| !app.table_loading && app.dataset.is_some())
                            .unwrap_or(false);
                        if ready {
                            break;
                        }
                    }

                    let target_round_ms = ((min_secs * 1000) / (rounds as u64).max(1)).max(1000);
                    let queries = ["闌尾", "頭部", "膽道", "胸痛", "骨科", ""];
                    let pages = [
                        WorkspacePage::Data,
                        WorkspacePage::ModelsFlow,
                        WorkspacePage::ModelsInstalled,
                        WorkspacePage::ModelsThresholds,
                        WorkspacePage::Settings,
                        WorkspacePage::Predict,
                    ];

                    for round in 0..rounds {
                        let r_start = std::time::Instant::now();
                        log_automation_event(&format!(
                            "SOAK_ROUND_START\tround={}\telapsed_s={}",
                            round + 1,
                            t_start.elapsed().as_secs()
                        ));

                        // 1. 4x Page switches per round (>=144 total)
                        for step in 0..4 {
                            let target_p = pages[(round + step) % pages.len()];
                            let switched = this
                                .update(cx, |app, cx| {
                                    app.navigate(target_p, cx);
                                    app.page == target_p
                                })
                                .unwrap_or(false);
                            total_ops += 1;
                            page_switches += 1;
                            if switched { ok_ops += 1; } else { failed_ops += 1; }
                            timer.timer(Duration::from_millis(120)).await;
                        }

                        // 2. 3x Data searches per round (>=108 total), checking golden 闌尾 == 1227
                        for s_i in 0..3 {
                            let q = if s_i == 0 {
                                "闌尾"
                            } else {
                                queries[(round + s_i) % queries.len()]
                            };
                            let (ok, matched) = this
                                .update(cx, |app, cx| {
                                    app.navigate(WorkspacePage::Data, cx);
                                    if let Some(ds) = app.dataset.as_mut() {
                                        ds.set_search(q.to_owned());
                                        let cnt = ds.filtered_indices().len();
                                        let valid = if q == "闌尾" { cnt == 1227 } else { true };
                                        cx.notify();
                                        (valid, cnt)
                                    } else {
                                        (false, 0)
                                    }
                                })
                                .unwrap_or((false, 0));
                            total_ops += 1;
                            search_ops += 1;
                            if ok { ok_ops += 1; } else { failed_ops += 1; }
                            if s_i == 0 {
                                log_automation_event(&format!(
                                    "SOAK_OP\tsearch\tok={ok}\tq={q}\tmatched={matched}"
                                ));
                            }
                            timer.timer(Duration::from_millis(100)).await;
                        }

                        // 3. 3x Flow canvas zooms per round (>=108 total)
                        for z_i in 0..3 {
                            let ok = this
                                .update(cx, |app, cx| {
                                    app.navigate(WorkspacePage::ModelsFlow, cx);
                                    app.flow_canvas.update(cx, |fc, cx| {
                                        fc.zoom_by(if (round + z_i) % 2 == 0 { 1.06 } else { 0.943 }, cx);
                                        fc.zoom.is_finite() && fc.zoom > 0.1
                                    })
                                })
                                .unwrap_or(false);
                            total_ops += 1;
                            flow_zooms += 1;
                            if ok { ok_ops += 1; } else { failed_ops += 1; }
                            timer.timer(Duration::from_millis(90)).await;
                        }

                        // 4. 3x Real single predictions per round (>=108 total) verifying exact scores
                        for p_i in 0..3 {
                            let case_id = ((round + p_i) % 3 + 1) as u8;
                            let _ = this.update(cx, |app, cx| {
                                app.navigate(WorkspacePage::Predict, cx);
                                app.predict_mode = PredictMode::Manual;
                                app.run_demo_case_prediction(case_id, cx);
                            });
                            let mut pred_ok = false;
                            let mut pred_score = f64::NAN;
                            for _ in 0..400 {
                                timer.timer(Duration::from_millis(40)).await;
                                let done = this
                                    .update(cx, |app, _| {
                                        if !app.predict_busy {
                                            if let Some(res) = &app.single_result {
                                                let sc = res.score.unwrap_or(f64::NAN);
                                                let expected = match case_id {
                                                    1 => esur_core::GOLDEN_A01_SCORE,
                                                    2 => esur_core::GOLDEN_A02_SCORE,
                                                    _ => esur_core::GOLDEN_A03_SCORE,
                                                };
                                                return Some(((sc - expected).abs() < 1e-5, sc));
                                            }
                                            return Some((false, f64::NAN));
                                        }
                                        None
                                    })
                                    .ok()
                                    .flatten();
                                if let Some((ok, sc)) = done {
                                    pred_ok = ok;
                                    pred_score = sc;
                                    break;
                                }
                            }
                            total_ops += 1;
                            pred_ops += 1;
                            if pred_ok { ok_ops += 1; } else { failed_ops += 1; }
                            log_automation_event(&format!(
                                "SOAK_OP\tpredict\tok={pred_ok}\tcase=A0{case_id}\tscore={pred_score:.6}"
                            ));
                        }

                        // 5. Real model unload + reload cycle EVERY round (>=36 total)
                        let _ = this.update(cx, |app, cx| {
                            app.release_model_cache(cx);
                        });
                        for _ in 0..100 {
                            timer.timer(Duration::from_millis(40)).await;
                            let busy = this
                                .update(cx, |app, _| {
                                    app.tasks.is_kind_busy(esur_core::TaskKind::CacheRelease)
                                })
                                .unwrap_or(false);
                            if !busy {
                                break;
                            }
                        }
                        // Reload via A02 prediction to confirm model reloads cleanly
                        let _ = this.update(cx, |app, cx| {
                            app.run_demo_case_prediction(2, cx);
                        });
                        let mut reload_ok = false;
                        for _ in 0..400 {
                            timer.timer(Duration::from_millis(40)).await;
                            let done = this
                                .update(cx, |app, _| {
                                    if !app.predict_busy {
                                        return Some(app.single_result.as_ref().is_some_and(|r| {
                                            r.score.is_some_and(|s| {
                                                (s - esur_core::GOLDEN_A02_SCORE).abs() < 1e-5
                                            })
                                        }));
                                    }
                                    None
                                })
                                .ok()
                                .flatten();
                            if let Some(ok) = done {
                                reload_ok = ok;
                                break;
                            }
                        }
                        total_ops += 1;
                        unload_reload_ops += 1;
                        if reload_ok { ok_ops += 1; } else { failed_ops += 1; }
                        log_automation_event(&format!(
                            "SOAK_OP\tunload_reload\tok={reload_ok}\tcount={unload_reload_ops}"
                        ));

                        // 6. Assistant toggle & Theme toggle every 3rd round (>=12 each)
                        if round % 3 == 0 {
                            let ok = this
                                .update(cx, |app, cx| {
                                    app.settings.assistant_open = !app.settings.assistant_open;
                                    app.settings.theme = match app.settings.theme {
                                        esur_core::ThemeMode::Dark => esur_core::ThemeMode::Light,
                                        _ => esur_core::ThemeMode::Dark,
                                    };
                                    app.sync_theme_to_children(cx);
                                    cx.notify();
                                    true
                                })
                                .unwrap_or(false);
                            total_ops += 2;
                            asst_toggles += 1;
                            theme_toggles += 1;
                            if ok { ok_ops += 2; } else { failed_ops += 2; }
                        }

                        // 7. Flow create -> save -> reset -> reopen + CSV export + batch + cancel/retry every 6th round
                        if round % 6 == 0 {
                            // Flow 6->7 -> save -> reset -> reopen verify 7 nodes
                            let flow_ok = this
                                .update(cx, |app, cx| {
                                    app.navigate(WorkspacePage::ModelsFlow, cx);
                                    app.reset_working_flow_to_template(FlowTemplate::DualBlend, cx);
                                    app.flow_canvas.update(cx, |fc, cx| {
                                        fc.draft.add_node(esur_flow::FlowNodeType::Model, 320.0, 280.0);
                                        fc.mark_dirty_and_emit(cx);
                                    });
                                    let saved = app.save_flow_document(false, cx);
                                    let saved_path = app.recent_flows.first().map(|r| r.path.clone());
                                    app.reset_working_flow_to_template(FlowTemplate::DualBlend, cx);
                                    if let Some(p) = saved_path {
                                        app.open_flow_document_unchecked(p, cx);
                                        let n = app.flow_canvas.read(cx).draft.nodes.len();
                                        saved && n == 7
                                    } else {
                                        false
                                    }
                                })
                                .unwrap_or(false);
                            total_ops += 1;
                            flow_save_reopen_ops += 1;
                            if flow_ok { ok_ops += 1; } else { failed_ops += 1; }
                            log_automation_event(&format!(
                                "SOAK_OP\tflow_save_reopen\tok={flow_ok}"
                            ));

                            // CSV export roundtrip on current dataset
                            let exp_csv = soak_tmp_dir.join(format!("soak_export_r{round}.csv"));
                            let exp_ok = this
                                .update(cx, |app, _| {
                                    app.dataset
                                        .as_mut()
                                        .and_then(|d| d.save_as_csv(&exp_csv, true).ok())
                                        .is_some_and(|n| n > 0 && exp_csv.is_file())
                                })
                                .unwrap_or(false);
                            let _ = std::fs::remove_file(&exp_csv);
                            total_ops += 1;
                            csv_io_ops += 1;
                            if exp_ok { ok_ops += 1; } else { failed_ops += 1; }
                            log_automation_event(&format!("SOAK_OP\tcsv_export\tok={exp_ok}"));

                            // Cancel + immediate safe retry
                            let _ = this.update(cx, |app, cx| {
                                app.run_demo_case_prediction(1, cx);
                                app.cancel_prediction(cx);
                                app.run_demo_case_prediction(3, cx);
                            });
                            let mut retry_ok = false;
                            for _ in 0..400 {
                                timer.timer(Duration::from_millis(40)).await;
                                let done = this
                                    .update(cx, |app, _| {
                                        if !app.predict_busy {
                                            return Some(app.single_result.as_ref().is_some_and(|r| {
                                                r.score.is_some_and(|s| {
                                                    (s - esur_core::GOLDEN_A03_SCORE).abs() < 1e-5
                                                })
                                            }));
                                        }
                                        None
                                    })
                                    .ok()
                                    .flatten();
                                if let Some(ok) = done {
                                    retry_ok = ok;
                                    break;
                                }
                            }
                            total_ops += 1;
                            cancel_retry_ops += 1;
                            if retry_ok { ok_ops += 1; } else { failed_ops += 1; }
                            log_automation_event(&format!(
                                "SOAK_OP\tcancel_retry\tok={retry_ok}"
                            ));

                            // Synthetic batch prediction on a compact 20-row subset CSV
                            if let Ok(b_csv) = std::env::var("ESUR_SOAK_BATCH_CSV") {
                                let _ = this.update(cx, |app, cx| {
                                    app.synthetic_demo_test_authorized = true;
                                    app.predict_mode = PredictMode::Batch;
                                    app.load_data_file_path_unchecked(b_csv.clone().into(), cx);
                                });
                                for _ in 0..300 {
                                    timer.timer(Duration::from_millis(50)).await;
                                    let ready = this
                                        .update(cx, |app, _| {
                                            !app.table_loading
                                                && app.dataset.is_some()
                                                && app.batch_eligibility.as_ref().is_some_and(|e| {
                                                    e.status
                                                        != esur_core::EligibilityStatus::Unknown
                                                })
                                        })
                                        .unwrap_or(false);
                                    if ready {
                                        break;
                                    }
                                }
                                let _ = this.update(cx, |app, cx| {
                                    app.run_batch_prediction(false, cx);
                                });
                                let mut b_ok = false;
                                for _ in 0..400 {
                                    timer.timer(Duration::from_millis(50)).await;
                                    let done = this
                                        .update(cx, |app, _| {
                                            if !app.batch_busy {
                                                return Some(
                                                    app.batch_result
                                                        .as_ref()
                                                        .is_some_and(|b| b.is_consistent() && b.total_rows > 0),
                                                );
                                            }
                                            None
                                        })
                                        .ok()
                                        .flatten();
                                    if let Some(ok) = done {
                                        b_ok = ok;
                                        break;
                                    }
                                }
                                // Restore 10k synthetic table for next round's search tests
                                let _ = this.update(cx, |app, cx| {
                                    app.load_synthetic_table_rows(10_000, false, cx);
                                });
                                for _ in 0..100 {
                                    timer.timer(Duration::from_millis(40)).await;
                                    let ready = this
                                        .update(cx, |app, _| !app.table_loading)
                                        .unwrap_or(false);
                                    if ready { break; }
                                }
                                total_ops += 1;
                                batch_ops += 1;
                                if b_ok { ok_ops += 1; } else { failed_ops += 1; }
                                log_automation_event(&format!("SOAK_OP\tbatch_predict\tok={b_ok}"));
                            }
                        }

                        // Pace rounds across the full >= 1800s wall-clock window (includes natural idle stretches!)
                        let elapsed_round_ms = r_start.elapsed().as_millis() as u64;
                        let target_elapsed_ms = ((round as u64 + 1) * target_round_ms)
                            .min(min_secs * 1000);
                        let cur_total_ms = t_start.elapsed().as_millis() as u64;
                        if cur_total_ms < target_elapsed_ms {
                            let sleep_ms = target_elapsed_ms - cur_total_ms;
                            log_automation_event(&format!(
                                "SOAK_IDLE_SEGMENT\tround={}\tsleep_ms={sleep_ms}\tactive_ms={elapsed_round_ms}",
                                round + 1
                            ));
                            timer.timer(Duration::from_millis(sleep_ms)).await;
                        }
                    }

                    // Ensure wall-clock >= min_secs strictly before finishing
                    while t_start.elapsed().as_secs() < min_secs {
                        timer.timer(Duration::from_secs(1)).await;
                    }

                    let _ = this.update(cx, |app, cx| {
                        app.unload_python_worker(cx);
                    });
                    timer.timer(Duration::from_millis(500)).await;
                    let _ = std::fs::remove_dir_all(&soak_tmp_dir);
                    log_automation_event(&format!(
                        "SOAK_30M_DONE\telapsed_s={}\ttotal_ops={total_ops}\tok_ops={ok_ops}\tfailed_ops={failed_ops}\tpages={page_switches}\tsearches={search_ops}\tzooms={flow_zooms}\tpreds={pred_ops}\tunload_reloads={unload_reload_ops}\tbatches={batch_ops}\tcsv_io={csv_io_ops}\tasst={asst_toggles}\tthemes={theme_toggles}\tcancel_retry={cancel_retry_ops}\tflow_reopen={flow_save_reopen_ops}",
                        t_start.elapsed().as_secs()
                    ));
                }
                // Phase 4 Section 23: 22-Scenario Visual Acceptance Tour
                "screenshot-tour-phase4" => {
                    log_automation_event("TOUR4_START");
                    macro_rules! shot4 {
                        ($name:expr) => {{
                            timer.timer(Duration::from_millis(380)).await;
                            log_automation_event(&format!("SHOT_READY\t{}", $name));
                            while !has_automation_signal(&format!("next-{}", $name)) {
                                timer.timer(Duration::from_millis(50)).await;
                            }
                        }};
                    }

                    // 1 & 2. Main workbench + blank 0/143 form
                    let _ = this.update(cx, |app, cx| {
                        app.settings.assistant_open = true;
                        app.navigate(WorkspacePage::Predict, cx);
                        app.predict_mode = PredictMode::Manual;
                        app.clear_manual_form(cx);
                        app.toasts.clear();
                        cx.notify();
                    });
                    shot4!("01-workbench-home");
                    shot4!("02-predict-blank");

                    // 3. Filled 143-field inline form (17 demo fields visible directly in inline inputs!)
                    let _ = this.update(cx, |app, cx| {
                        app.fill_demo_manual_sample(cx);
                        app.toasts.clear();
                        cx.notify();
                    });
                    shot4!("03-predict-filled-143");

                    // 4. Prediction result
                    let _ = this.update(cx, |app, cx| {
                        app.run_single_prediction(cx);
                    });
                    for _ in 0..400 {
                        timer.timer(Duration::from_millis(50)).await;
                        let busy = this.update(cx, |app, _| app.predict_busy).unwrap_or(false);
                        if !busy { break; }
                    }
                    let _ = this.update(cx, |app, cx| { app.toasts.clear(); cx.notify(); });
                    shot4!("04-predict-result");

                    // 5. Batch predict empty / ready
                    let _ = this.update(cx, |app, cx| {
                        app.predict_mode = PredictMode::Batch;
                        app.toasts.clear();
                        cx.notify();
                    });
                    shot4!("05-batch-predict");

                    // 6. Batch full stats (if ESUR_TOUR_BATCH_CSV provided, run real 2001/2004 batch!)
                    if let Ok(b_csv) = std::env::var("ESUR_TOUR_BATCH_CSV") {
                        let _ = this.update(cx, |app, cx| {
                            app.synthetic_demo_test_authorized = true;
                            app.load_data_file_path_unchecked(b_csv.into(), cx);
                        });
                        for _ in 0..300 {
                            timer.timer(Duration::from_millis(50)).await;
                            let ready = this
                                .update(cx, |app, _| !app.table_loading && app.batch_eligibility.is_some())
                                .unwrap_or(false);
                            if ready { break; }
                        }
                        let _ = this.update(cx, |app, cx| {
                            app.run_batch_prediction(false, cx);
                        });
                        for _ in 0..600 {
                            timer.timer(Duration::from_millis(60)).await;
                            let done = this
                                .update(cx, |app, _| !app.batch_busy && app.batch_result.is_some())
                                .unwrap_or(false);
                            if done { break; }
                        }
                    }
                    let _ = this.update(cx, |app, cx| { app.toasts.clear(); cx.notify(); });
                    shot4!("06-batch-full-stats");

                    // 7. Data editing (10k rows + 闌尾 filter 1227)
                    let _ = this.update(cx, |app, cx| {
                        app.load_synthetic_table_rows(10_000, false, cx);
                        app.navigate(WorkspacePage::Data, cx);
                    });
                    timer.timer(Duration::from_millis(350)).await;
                    let _ = this.update(cx, |app, cx| {
                        app.table_search_input.update(cx, |i, cx| i.set_text("闌尾", cx));
                        if let Some(ds) = app.dataset.as_mut() {
                            ds.set_search("闌尾".into());
                        }
                        app.toasts.clear();
                        cx.notify();
                    });
                    shot4!("07-data-editor");

                    // 8. AI assistant open + 9. AI assistant collapsed + 10. Chat history w/ Markdown table
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::Predict, cx);
                        app.predict_mode = PredictMode::Manual;
                        app.settings.assistant_open = true;
                        app.assistant_store.append_message("user", "查看目前資料摘要", None);
                        app.assistant_store.append_message(
                            "assistant",
                            "### 目前工作區摘要\n| 項目 | 狀態 |\n|---|---|\n| 篩選列數 | 1,227 列 |\n| 模式 | 本機離線安全 |\n```text\nmodel=demo threshold=0.55\n```",
                            None,
                        );
                        app.toasts.clear();
                        cx.notify();
                    });
                    shot4!("08-assistant-open");
                    shot4!("10-chat-history");

                    let _ = this.update(cx, |app, cx| {
                        app.settings.assistant_open = false;
                        cx.notify();
                    });
                    shot4!("09-assistant-collapsed");

                    // 11. Models list + 12. Model details expanded
                    let _ = this.update(cx, |app, cx| {
                        app.settings.assistant_open = true;
                        app.navigate(WorkspacePage::ModelsInstalled, cx);
                        app.expanded_model_id = None;
                        cx.notify();
                    });
                    shot4!("11-models-list");

                    let _ = this.update(cx, |app, cx| {
                        app.expanded_model_id = Some(app.active_model_id.clone());
                        cx.notify();
                    });
                    shot4!("12-model-details");

                    // 13. Models rank
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::ModelsRank, cx);
                        cx.notify();
                    });
                    shot4!("13-models-rank");

                    // 14. R4 structure + 15. R4 live path
                    let synth_r4 = ModelSummary {
                        id: "r4-demo-preview".into(),
                        name: "R4-A1-Optimized (人工預覽)".into(),
                        version: "20261210.1".into(),
                        source_label: "人工示範展示".into(),
                        engine: "r4_a1_optimized".into(),
                        demo: true,
                        features: 182,
                        thresholds: [
                            ("l2".into(), 0.474551),
                            ("lab_minus_causilo".into(), 0.474726),
                            ("rescue_causilo".into(), 0.476123),
                        ]
                        .into_iter()
                        .collect(),
                        inference_structure: Some(json!({
                            "kind": "r4_a1_optimized",
                            "labCount": 38,
                            "rescueBlocks": ["S00-S09", "S20-S29", "T07"],
                            "weights": { "catboost_k4": 0.5, "tabpfn_fast_k2": 0.5 }
                        })),
                        ..Default::default()
                    };
                    let _ = this.update(cx, |app, cx| {
                        app.active_modal = Some(ActiveModal::R4Structure {
                            model: synth_r4.clone(),
                            prediction: None,
                        });
                        cx.notify();
                    });
                    shot4!("14-r4-structure");

                    let _ = this.update(cx, |app, cx| {
                        let live_pred = esur_core::PredictionResult {
                            model_id: synth_r4.id.clone(),
                            model_name: synth_r4.name.clone(),
                            score: Some(0.612345),
                            threshold: Some(0.474551),
                            positive: true,
                            label: "陽性".into(),
                            route: Some("LAB_PLUS_L2".into()),
                            route_label: Some("LAB+ · L2 雙模型融合".into()),
                            final_stage: Some("L2".into()),
                            ..Default::default()
                        };
                        app.active_modal = Some(ActiveModal::R4Structure {
                            model: synth_r4.clone(),
                            prediction: Some(live_pred),
                        });
                        cx.notify();
                    });
                    shot4!("15-r4-live-path");

                    // 16. Flow editor
                    let _ = this.update(cx, |app, cx| {
                        app.active_modal = None;
                        app.navigate(WorkspacePage::ModelsFlow, cx);
                        app.reset_working_flow_to_template(FlowTemplate::DualBlend, cx);
                        cx.notify();
                    });
                    shot4!("16-flow-editor");

                    // 17. Threshold optimization (100k synthetic benchmark with continuous slider + curves)
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::ModelsThresholds, cx);
                        app.load_synthetic_threshold_benchmark(cx);
                        cx.notify();
                    });
                    shot4!("17-threshold-opt");

                    // 18. Manual training + 19. AI autonomous training + 20. Settings
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::TrainManual, cx);
                        cx.notify();
                    });
                    shot4!("18-train-manual");

                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::TrainAi, cx);
                        cx.notify();
                    });
                    shot4!("19-train-ai");

                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::Settings, cx);
                        cx.notify();
                    });
                    shot4!("20-settings");

                    // 21. Save / Shutdown confirmation dialog
                    let _ = this.update(cx, |app, cx| {
                        app.navigate(WorkspacePage::ModelsFlow, cx);
                        app.flow_canvas.update(cx, |fc, cx| {
                            fc.draft.add_node(esur_flow::FlowNodeType::Model, 320.0, 260.0);
                            fc.mark_dirty_and_emit(cx);
                        });
                        app.active_modal = Some(ActiveModal::ShutdownGuard {
                            dirty_items: vec!["流程編輯器「自訂雙模型加權流程」有未儲存修改（共 7 個節點）".into()],
                            active_jobs: Vec::new(),
                            has_dirty_dataset: false,
                            has_dirty_flow: true,
                            save_dataset: false,
                            save_flow: true,
                        });
                        cx.notify();
                    });
                    shot4!("21-save-confirm");

                    // 22. Error / Blank-form guard banner
                    let _ = this.update(cx, |app, cx| {
                        app.active_modal = None;
                        app.navigate(WorkspacePage::Predict, cx);
                        app.predict_mode = PredictMode::Manual;
                        app.clear_manual_form(cx);
                        app.run_single_prediction(cx);
                        cx.notify();
                    });
                    shot4!("22-error-dialog");

                    let _ = this.update(cx, |app, cx| {
                        app.unload_python_worker(cx);
                    });
                    log_automation_event("TOUR4_DONE");
                }
                _ => {}
            }
        })
        .detach();
    }
}
