//! 1:1 Electron-faithful Threshold Optimization & Calibration View (`desktop-electron/src/thresholds.tsx`).
//!
//! Research Integrity Guarantees:
//! - Formal calibration REQUIRES loading real development/calibration CSV/XLSX + checking the
//!   mandatory box `我確認使用開發或校正資料，未使用正式測試集`, and NEVER modifies original model defaults.
//! - 100,000-row synthetic stress scores are strictly opt-in and explicitly badged as synthetic.
//! - Slider supports direct proportional pointer clicking + fine-step adjustment + exact numeric input.

use crate::state::{ThresholdDragState, WorkbenchApp};
use esur_charts::{OptimizeObjective, render_roc_pr_card, render_threshold_curve_canvas};
use esur_ui::{
    components::{BadgeTone, ButtonVariant, badge, button, card, empty_state, slider_track},
    icons::Icon,
    theme::{ThemeTokens, c, radius, spx as px, ui_scale},
};
use gpui::{
    Context, FontWeight, IntoElement, MouseButton, MouseDownEvent, ParentElement, Styled, canvas,
    div, prelude::*,
};

/// True continuous mouse-capture interactive slider (Section 14):
/// - Captures exact painted track bounds via `canvas`
/// - MouseDown initiates window-wide drag (`on_root_mouse_move` tracks smoothly even outside bounds)
/// - MouseUp commits & triggers debounced latest-wins backend calibration sync
/// - Escape during drag restores pre-drag value; ArrowLeft/Right ±0.001, Shift ±0.01, Home/End!
fn render_continuous_threshold_slider(
    app: &WorkbenchApp,
    t: ThemeTokens,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let th_val = app.threshold_value;
    let bounds_slot = app.threshold_track_bounds.clone();
    let bounds_read = app.threshold_track_bounds.clone();
    let is_dragging = app.threshold_drag.is_some();

    div()
        .id("th-continuous-slider")
        .relative()
        .w(px(320.0))
        .h(px(26.0))
        .flex()
        .items_center()
        .cursor_pointer()
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                let b = bounds_read.get();
                let left_x = f32::from(b.origin.x);
                let width = f32::from(b.size.width).max(320.0 * ui_scale());
                let click_x = f32::from(e.position.x);
                let pre_val = this.threshold_value;
                this.threshold_drag = Some(ThresholdDragState {
                    track_left_x: left_x,
                    track_width: width,
                    pre_drag_value: pre_val,
                });
                let ratio = ((click_x - left_x) / width).clamp(0.0, 1.0) as f64;
                this.set_threshold_value(ratio, cx);
                let txt = format!("{:.3}", this.threshold_value);
                this.threshold_input.update(cx, |i, cx| i.set_text(txt, cx));
            }),
        )
        .child(slider_track(th_val as f32, 320.0, t))
        .child(
            div().absolute().inset_0().child(
                canvas(
                    move |bounds, _, _| {
                        bounds_slot.set(bounds);
                    },
                    move |_, _, _, _| {},
                )
                .size_full(),
            ),
        )
        .when(is_dragging, |el| {
            el.child(
                div()
                    .absolute()
                    .top(px(-22.0))
                    .left(px(((th_val as f32) * 320.0 - 26.0).clamp(0.0, 268.0)))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(4.0))
                    .bg(c(t.ink))
                    .text_size(px(10.5))
                    .text_color(c(t.surface))
                    .child(format!("{th_val:.3}")),
            )
        })
}

pub fn render_thresholds(app: &WorkbenchApp, cx: &mut Context<WorkbenchApp>) -> impl IntoElement {
    let t = app.tokens();
    let active_model_name = app
        .active_model()
        .map(|m| format!("{} ({})", m.name, m.version))
        .unwrap_or_else(|| "未選用模型".into());

    let mut page = div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .text_size(px(25.0))
                                .font_weight(FontWeight::BOLD)
                                .child("門檻最佳化"),
                        )
                        .child(
                            div()
                                .w_full()
                                .text_size(px(12.5))
                                .text_color(c(t.muted))
                                .child(format!(
                                    "目前模型：{active_model_name} · 調整門檻不會覆蓋原正式模型，確認後可另存新版本。"
                                )),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(6.0))
                        .child(
                            button(
                                "th-pick-cal",
                                "選擇開發資料",
                                Some(Icon::Upload),
                                ButtonVariant::Primary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.pick_calibration_file(None, cx);
                            })),
                        )
                        .when(app.threshold_engine.is_some() || app.cal_backend_state.is_some(), |el| {
                            el.child(
                                button(
                                    "th-export-csv",
                                    "匯出分析 CSV",
                                    Some(Icon::Download),
                                    ButtonVariant::Secondary,
                                    false,
                                    t,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.export_threshold_analysis_csv(cx);
                                })),
                            )
                            .child(
                                button(
                                    "th-restore",
                                    format!("還原原門檻 ({:.3})", app.threshold_baseline),
                                    Some(Icon::RotateCcw),
                                    ButtonVariant::Secondary,
                                    false,
                                    t,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let base = this.threshold_baseline;
                                    this.set_threshold_value(base, cx);
                                    this.threshold_input
                                        .update(cx, |i, cx| i.set_text(format!("{base:.3}"), cx));
                                    this.sync_threshold_to_backend_calibration(cx);
                                })),
                            )
                        }),
                ),
        );

    // Electron Development Data Setup & Mandatory Isolation Confirmation Panel
    page = page.child(
        card(t)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(13.5))
                            .font_weight(FontWeight::BOLD)
                            .child("開發／校正資料來源設定"),
                    )
                    .when_some(app.cal_file_label.clone(), |el, fname| {
                        el.child(badge(
                            format!(
                                "{fname} · {} 列 · {} 欄",
                                app.cal_file_rows,
                                app.cal_file_columns.len()
                            ),
                            BadgeTone::Teal,
                            t,
                        ))
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(c(t.muted))
                                    .child("標籤欄"),
                            )
                            .child(div().w(px(150.0)).child(app.cal_label_col_input.clone())),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(c(t.muted))
                                    .child("陽性值"),
                            )
                            .child(div().w(px(74.0)).child(app.cal_pos_val_input.clone())),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(c(t.muted))
                                    .child("陰性值"),
                            )
                            .child(div().w(px(74.0)).child(app.cal_neg_val_input.clone())),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .id("cal-dev-confirm-box")
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.cal_dev_confirmed = !this.cal_dev_confirmed;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .w(px(16.0))
                                    .h(px(16.0))
                                    .rounded(px(4.0))
                                    .border_1()
                                    .border_color(c(if app.cal_dev_confirmed {
                                        t.brand
                                    } else {
                                        t.line
                                    }))
                                    .bg(c(if app.cal_dev_confirmed {
                                        t.brand
                                    } else {
                                        t.surface
                                    }))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(11.0))
                                    .text_color(c(t.on_brand))
                                    .child(if app.cal_dev_confirmed { "✓" } else { "" }),
                            )
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .text_color(c(t.ink))
                                    .child("我確認使用開發或校正資料，未使用正式測試集"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                button(
                                    "cal-start-score",
                                    "計算分數",
                                    Some(Icon::Play),
                                    ButtonVariant::Primary,
                                    app.cal_file_token.is_none() || !app.cal_dev_confirmed,
                                    t,
                                )
                                .on_click(cx.listener(
                                    |this, _, _, cx| {
                                        this.start_backend_calibration(cx);
                                    },
                                )),
                            )
                            .child(
                                button(
                                    "cal-optin-synth",
                                    "10 萬筆人工門檻基準",
                                    Some(Icon::Flask),
                                    ButtonVariant::Ghost,
                                    false,
                                    t,
                                )
                                .on_click(cx.listener(
                                    |this, _, _, cx| {
                                        this.load_synthetic_threshold_benchmark(cx);
                                    },
                                )),
                            ),
                    ),
            ),
    );

    // Real backend calibration state view
    if let Some(cal) = &app.cal_backend_state {
        let cur_m = cal.get("current").or_else(|| cal.get("metrics"));
        let base_m = cal.get("baseline");
        let fmt_f = |obj: Option<&serde_json::Value>, k: &str| {
            obj.and_then(|o| o.get(k))
                .and_then(|v| v.as_f64())
                .map(|x| format!("{x:.4}"))
                .unwrap_or_else(|| "—".into())
        };
        let fmt_i = |obj: Option<&serde_json::Value>, k: &str| {
            obj.and_then(|o| o.get(k))
                .and_then(|v| v.as_u64())
                .map(|x| x.to_string())
                .unwrap_or_else(|| "—".into())
        };

        page = page.child(
            card(t)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(14.0))
                                .font_weight(FontWeight::BOLD)
                                .child("後端校正評估結果（原始門檻 vs 目前門檻）"),
                        )
                        .child(badge("開發／校正資料", BadgeTone::Teal, t)),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(12.0))
                        .text_size(px(12.5))
                        .child(format!(
                            "F1：{} → {}",
                            fmt_f(base_m, "f1"),
                            fmt_f(cur_m, "f1")
                        ))
                        .child(format!(
                            "Precision：{} → {}",
                            fmt_f(base_m, "precision"),
                            fmt_f(cur_m, "precision")
                        ))
                        .child(format!(
                            "Recall：{} → {}",
                            fmt_f(base_m, "recall"),
                            fmt_f(cur_m, "recall")
                        ))
                        .child(format!(
                            "TP={} FP={} FN={} TN={}",
                            fmt_i(cur_m, "tp"),
                            fmt_i(cur_m, "fp"),
                            fmt_i(cur_m, "fn"),
                            fmt_i(cur_m, "tn")
                        )),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(10.0))
                        .child(
                            div()
                                .text_size(px(13.0))
                                .font_weight(FontWeight::BOLD)
                                .child(format!("校正門檻：{:.3}", app.threshold_value)),
                        )
                        .child(render_continuous_threshold_slider(app, t, cx))
                        .child(div().w(px(86.0)).child(app.threshold_input.clone()))
                        .child(
                            button(
                                "cal-opt-btn",
                                "後端最佳化",
                                Some(Icon::Sparkles),
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.optimize_current_threshold(cx);
                            })),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(8.0))
                        .child(div().w(px(220.0)).child(app.cal_save_name_input.clone()))
                        .child(
                            button(
                                "cal-save-ver",
                                "另存新版本（不修改原模型）",
                                Some(Icon::Check),
                                ButtonVariant::Primary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.request_save_calibrated_model(cx);
                            })),
                        ),
                ),
        );
    }

    // Opt-in 100k presorted engine view (explicitly badged as synthetic benchmark!)
    if let (Some(engine), Some(cur), Some(base)) = (
        &app.threshold_engine,
        &app.threshold_eval,
        &app.threshold_base_eval,
    ) {
        let th_val = app.threshold_value;
        let objectives = [
            OptimizeObjective::F1,
            OptimizeObjective::F2,
            OptimizeObjective::MinRecall,
            OptimizeObjective::MinPrecision,
            OptimizeObjective::Balanced,
            OptimizeObjective::Cost,
        ];
        let mut obj_row = div().flex().flex_wrap().gap(px(6.0));
        for (idx, obj) in objectives.into_iter().enumerate() {
            let active = app.threshold_objective == obj;
            obj_row = obj_row.child(
                button(
                    ("th-obj", idx),
                    obj.label_zh(),
                    None,
                    if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    },
                    false,
                    t,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.threshold_objective = obj;
                    cx.notify();
                })),
            );
        }

        page = page
            .child(
                div()
                    .px(px(12.0))
                    .py(px(8.0))
                    .rounded(px(radius::SM))
                    .bg(c(t.warn_surface))
                    .border_1()
                    .border_color(c(t.warn_border))
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.0))
                    .child(badge(engine.origin.label_zh(), BadgeTone::Gold, t))
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(c(t.ink))
                            .child(format!(
                                "{} · O(log N) 單次計算 {} µs · AUROC {:.4} · AUPRC {:.4}",
                                engine.source_note, cur.elapsed_us, engine.auroc, engine.auprc
                            )),
                    ),
            )
            .child(
                card(t)
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .font_weight(FontWeight::BOLD)
                                    .child(format!("目前門檻：{th_val:.3}")),
                            )
                            .child(render_continuous_threshold_slider(app, t, cx))
                            .child(div().w(px(90.0)).child(app.threshold_input.clone()))
                            .child(
                                button("th-dn", "-0.005", None, ButtonVariant::Secondary, false, t)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        let v = (this.threshold_value - 0.005).clamp(0.0, 1.0);
                                        this.set_threshold_value(v, cx);
                                        this.threshold_input
                                            .update(cx, |i, cx| i.set_text(format!("{v:.3}"), cx));
                                    })),
                            )
                            .child(
                                button("th-up", "+0.005", None, ButtonVariant::Secondary, false, t)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        let v = (this.threshold_value + 0.005).clamp(0.0, 1.0);
                                        this.set_threshold_value(v, cx);
                                        this.threshold_input
                                            .update(cx, |i, cx| i.set_text(format!("{v:.3}"), cx));
                                    })),
                            )
                            .child(
                                button(
                                    "th-opt-run",
                                    "搜尋最佳門檻",
                                    Some(Icon::Sparkles),
                                    ButtonVariant::Primary,
                                    false,
                                    t,
                                )
                                .on_click(cx.listener(
                                    |this, _, _, cx| {
                                        this.optimize_current_threshold(cx);
                                    },
                                )),
                            ),
                    )
                    .child(obj_row)
                    .when_some(app.threshold_notice.clone(), |el, msg| {
                        el.child(div().text_size(px(12.0)).text_color(c(t.brand)).child(msg))
                    }),
            )
            // Baseline vs Current KPI + 2x2 Confusion Matrix
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(10.0))
                    .child(
                        card(t)
                            .flex_1()
                            .min_w(px(280.0))
                            .child(
                                div()
                                    .text_size(px(13.5))
                                    .font_weight(FontWeight::BOLD)
                                    .child("原始門檻 vs 目前門檻"),
                            )
                            .child(div().text_size(px(12.5)).child(format!(
                                "F1：{:.4} → {:.4}   F2：{:.4} → {:.4}",
                                base.metrics.f1, cur.metrics.f1, base.metrics.f2, cur.metrics.f2
                            )))
                            .child(div().text_size(px(12.5)).child(format!(
                                "Precision：{:.4} → {:.4}   Recall：{:.4} → {:.4}",
                                base.metrics.precision,
                                cur.metrics.precision,
                                base.metrics.recall,
                                cur.metrics.recall
                            )))
                            .child(div().text_size(px(12.5)).child(format!(
                                "Specificity：{:.4} → {:.4}   Balanced Acc：{:.4} → {:.4}",
                                base.metrics.specificity,
                                cur.metrics.specificity,
                                base.metrics.balanced_accuracy,
                                cur.metrics.balanced_accuracy
                            ))),
                    )
                    .child(
                        card(t)
                            .w(px(290.0))
                            .child(
                                div()
                                    .text_size(px(13.5))
                                    .font_weight(FontWeight::BOLD)
                                    .child("2×2 混淆矩陣"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex_1()
                                            .p(px(8.0))
                                            .rounded(px(radius::SM))
                                            .bg(c(t.brand_pale))
                                            .child(format!("TP: {}", cur.matrix.tp)),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .p(px(8.0))
                                            .rounded(px(radius::SM))
                                            .bg(c(t.warn_surface))
                                            .child(format!("FP: {}", cur.matrix.fp)),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex_1()
                                            .p(px(8.0))
                                            .rounded(px(radius::SM))
                                            .bg(c(t.warn_surface))
                                            .child(format!("FN: {}", cur.matrix.fn_count)),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .p(px(8.0))
                                            .rounded(px(radius::SM))
                                            .bg(c(t.subtle))
                                            .child(format!("TN: {}", cur.matrix.tn)),
                                    ),
                            ),
                    ),
            )
            // Interactive GPU Curves
            .child(render_threshold_curve_canvas(
                engine.curve_101.clone(),
                app.threshold_value,
                t,
            ))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(10.0))
                    .child(render_roc_pr_card(
                        "ROC 曲線",
                        format!("AUROC {:.4}", engine.auroc),
                        engine.roc_curve.clone(),
                        true,
                        t.teal,
                        t,
                    ))
                    .child(render_roc_pr_card(
                        "Precision-Recall 曲線",
                        format!("AUPRC {:.4}", engine.auprc),
                        engine.pr_curve.clone(),
                        false,
                        t.purple,
                        t,
                    )),
            );
    } else if app.cal_backend_state.is_none() {
        page = page.child(empty_state(
            Icon::Sliders,
            "尚未載入開發／校正資料",
            "請於上方點選「選擇開發資料」（例如 examples/R4-Calibration-Synthetic.csv），勾選開發資料確認後按「計算分數」。",
            t,
        ));
    }

    page
}
