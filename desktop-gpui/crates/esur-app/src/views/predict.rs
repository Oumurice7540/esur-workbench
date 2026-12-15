//! 1:1 Electron-faithful Model Prediction View (`desktop-electron/src/prediction.tsx` & `record-fields.tsx`).
//!
//! Phase 4.2 restoration highlights:
//! - Exact Electron header, inline model selector strip, and clean underline tabs (zero extra clutter).
//! - Direct per-field inline input for ALL 143 K4 fields (4 underline tabs: 基本與檢傷 / 診斷與檢查 /
//!   生命徵象 10 slots / 檢驗) + dynamic schema models — completely removing the Phase 3 top shared
//!   focus-editor bar!
//! - Responsive 2-column hairline-separated layout matching Electron `.field-reading.editable`.
//! - Inline binary `0 / 1 / 空白` controls, inline categorical option hints, valid numeric `0` badge
//!   (`已填 0`), inline validation alerts, and full Tab / Shift+Tab / Ctrl+A/C/V/Z/Y / IME support.
//! - Strict P0-3 blank-form protection + explicit all-missing opt-in checkbox + P0-4 unified
//!   `PredictionEligibility` batch gate.

use crate::state::{ActiveModal, ManualFormTab, PredictMode, WorkbenchApp};
use esur_charts::render_shap_bars;
use esur_core::{
    EligibilityStatus, FieldSchema, ModelSummary, TaskKind, evaluate_manual_form,
    validate_single_field_value,
};
use esur_ui::{
    components::{
        BadgeTone, ButtonVariant, badge, button, card, checkbox, empty_state, error_banner,
        icon_button, loading_state, underline_tab_item,
    },
    icons::{Icon, icon_svg},
    theme::{ThemeTokens, c, radius, spx as px},
};
use gpui::{
    Context, FontWeight, IntoElement, ParentElement, Styled, div, prelude::*, uniform_list,
};

fn k4_field_tab(f: &FieldSchema) -> ManualFormTab {
    if f.name.starts_with("VS_") || f.group.contains("生命徵象") {
        ManualFormTab::Vitals
    } else if f.name.starts_with("LAB_") || f.group.contains("檢驗") {
        ManualFormTab::Lab
    } else if f.name.starts_with("IMG_")
        || f.name.starts_with("PROC_")
        || f.name == "ER_hicd10_0"
        || f.name == "consult"
        || f.name.starts_with("or")
        || f.group.contains("診斷")
        || f.group.contains("影像")
        || f.group.contains("處置")
        || f.group.contains("會診")
    {
        ManualFormTab::Diag
    } else {
        ManualFormTab::Basic
    }
}

fn kind_chip_label(f: &FieldSchema) -> &'static str {
    if f.field_type == "binary"
        || f.name.starts_with("IMG_")
        || f.name.starts_with("PROC_")
        || f.name == "consult"
    {
        "0／1"
    } else if f.field_type == "numeric" || f.field_type == "number" {
        "數值"
    } else {
        "類別"
    }
}

fn is_binary_field(f: &FieldSchema) -> bool {
    f.field_type == "binary"
        || f.name.starts_with("IMG_")
        || f.name.starts_with("PROC_")
        || f.name == "consult"
}

fn quick_options_for_field(f: &FieldSchema) -> Vec<String> {
    if !f.options.is_empty() {
        return f.options.clone();
    }
    match f.name.as_str() {
        "psex" => vec!["1".into(), "2".into()],
        "TRI_triageid" => vec!["1".into(), "2".into(), "3".into(), "4".into(), "5".into()],
        _ => Vec::new(),
    }
}

/// Renders one 1:1 Electron `.field-reading.editable` row with direct inline input on the right.
fn render_inline_field_row(
    app: &mut WorkbenchApp,
    idx: usize,
    f: &FieldSchema,
    disabled: bool,
    t: ThemeTokens,
    cx: &mut Context<WorkbenchApp>,
) -> gpui::Div {
    let fname = f.name.clone();
    let val = app.manual_fields.get(&f.name).cloned().unwrap_or_default();
    let init_val = app
        .manual_initial_fields
        .get(&f.name)
        .map(String::as_str)
        .unwrap_or("");
    let is_modified = val != init_val;
    let validation = validate_single_field_value(f, &val);
    let err_msg = validation.as_ref().err().cloned();
    let is_zero = matches!(validation, Ok(true))
        && (f.field_type == "numeric" || f.field_type == "number" || is_binary_field(f))
        && val.trim().parse::<f64>().is_ok_and(|v| v == 0.0);

    let label = if f.display_name.is_empty() {
        f.name.clone()
    } else {
        f.display_name.clone()
    };
    let show_label = label != f.name;
    let kind_lbl = kind_chip_label(f);

    // Right-side direct inline editor: binary segmented selector OR direct `TextInput` (31px)!
    let mut control_col = div()
        .flex_1()
        .min_w(px(108.0))
        .flex()
        .flex_col()
        .gap(px(3.0));

    if is_binary_field(f) {
        let mut seg = div()
            .h(px(31.0))
            .w_full()
            .rounded(px(radius::SM))
            .bg(c(t.surface))
            .border_1()
            .border_color(c(if err_msg.is_some() { t.warm } else { t.line }))
            .flex()
            .items_center()
            .overflow_hidden();
        for (oi, (opt_val, opt_lbl)) in [("", "缺失"), ("0", "0"), ("1", "1")]
            .into_iter()
            .enumerate()
        {
            let selected = val.trim() == opt_val;
            let fn_c = fname.clone();
            let v_owned = opt_val.to_owned();
            seg = seg.child(
                div()
                    .id(("mf-bin", idx * 4 + oi))
                    .tab_stop(!disabled)
                    .cursor_pointer()
                    .flex_1()
                    .h_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .bg(c(if selected {
                        if opt_val.is_empty() {
                            t.subtle
                        } else {
                            t.brand_pale
                        }
                    } else {
                        t.surface
                    }))
                    .hover(move |s| s.bg(c(t.hover)))
                    .when(oi > 0, |el| el.border_l_1().border_color(c(t.line_soft)))
                    .text_size(px(12.0))
                    .font_weight(if selected && !opt_val.is_empty() {
                        FontWeight::BOLD
                    } else {
                        FontWeight::NORMAL
                    })
                    .text_color(c(if selected && !opt_val.is_empty() {
                        t.brand
                    } else if opt_val.is_empty() {
                        t.muted
                    } else {
                        t.ink
                    }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if !disabled {
                            this.set_manual_field_value(fn_c.clone(), v_owned.clone(), true, cx);
                        }
                    }))
                    .child(opt_lbl),
            );
        }
        control_col = control_col.child(seg);
    } else {
        let input_entity = app.ensure_manual_field_input(&f.name, err_msg.is_some(), disabled, cx);
        control_col = control_col.child(input_entity);

        let opts = quick_options_for_field(f);
        if !opts.is_empty() && opts.len() <= 5 {
            let mut opt_row = div().flex().flex_wrap().gap(px(3.0));
            for (oi, opt) in opts.into_iter().enumerate() {
                let is_sel = val.trim() == opt;
                let fn_c = fname.clone();
                let opt_c = opt.clone();
                opt_row = opt_row.child(
                    div()
                        .id(("mf-cat-opt", idx * 8 + oi))
                        .cursor_pointer()
                        .px(px(5.0))
                        .py(px(1.0))
                        .rounded(px(4.0))
                        .bg(c(if is_sel { t.brand } else { t.subtle }))
                        .border_1()
                        .border_color(c(if is_sel { t.brand } else { t.line }))
                        .text_size(px(10.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(c(if is_sel { t.on_brand } else { t.muted }))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if !disabled {
                                this.set_manual_field_value(fn_c.clone(), opt_c.clone(), true, cx);
                            }
                        }))
                        .child(opt),
                );
            }
            control_col = control_col.child(opt_row);
        }
    }

    if let Some(err) = err_msg {
        control_col = control_col.child(div().text_size(px(11.0)).text_color(c(t.warm)).child(err));
    } else if is_zero {
        control_col = control_col.child(
            div()
                .text_size(px(10.5))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(c(t.teal))
                .child("已填 0"),
        );
    }

    // Left metadata column (`label` + `code` + `[kind]` + optional `已改`)
    let mut left_col = div()
        .w(gpui::relative(0.54))
        .min_w_0()
        .pr(px(8.0))
        .flex()
        .flex_col()
        .gap(px(2.0));

    if show_label {
        left_col = left_col.child(
            div()
                .text_size(px(13.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(c(t.ink))
                .overflow_hidden()
                .child(if f.unit.is_empty() {
                    label
                } else {
                    format!("{label} ({})", f.unit)
                }),
        );
    }

    left_col = left_col.child(
        div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(5.0))
            .child(
                div()
                    .text_size(px(11.0))
                    .text_color(c(t.muted))
                    .child(f.name.clone()),
            )
            .child(
                div()
                    .px(px(5.0))
                    .py(px(1.0))
                    .rounded(px(4.0))
                    .bg(c(t.subtle))
                    .border_1()
                    .border_color(c(t.line))
                    .text_size(px(10.0))
                    .text_color(c(t.muted))
                    .child(kind_lbl),
            )
            .when(is_modified, |el| {
                el.child(
                    div()
                        .px(px(5.0))
                        .py(px(1.0))
                        .rounded(px(4.0))
                        .bg(c(t.brand))
                        .text_size(px(10.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(c(t.on_brand))
                        .child("已改"),
                )
            }),
    );

    div()
        .w_full()
        .py(px(7.0))
        .px(px(if is_modified { 6.0 } else { 4.0 }))
        .rounded(px(if is_modified { 6.0 } else { 0.0 }))
        .bg(c(if is_modified { t.brand_pale } else { t.surface }))
        .border_b_1()
        .border_color(c(t.line_soft))
        .flex()
        .items_start()
        .gap(px(6.0))
        .child(left_col)
        .child(control_col)
}

fn render_field_grid(
    app: &mut WorkbenchApp,
    items: &[(usize, FieldSchema)],
    two_col: bool,
    disabled: bool,
    t: ThemeTokens,
    cx: &mut Context<WorkbenchApp>,
) -> gpui::Div {
    let mut container = div().w_full().flex().flex_col();
    if two_col {
        for pair in items.chunks(2) {
            let mut row = div().w_full().flex().flex_row().items_start().gap(px(16.0));
            let (i0, ref f0) = pair[0];
            row = row.child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(render_inline_field_row(app, i0, f0, disabled, t, cx)),
            );
            if let Some((i1, f1)) = pair.get(1) {
                row = row.child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(render_inline_field_row(app, *i1, f1, disabled, t, cx)),
                );
            } else {
                row = row.child(div().flex_1().min_w_0());
            }
            container = container.child(row);
        }
    } else {
        for (idx, f) in items {
            container = container.child(render_inline_field_row(app, *idx, f, disabled, t, cx));
        }
    }
    container
}

fn render_manual_form_section(
    app: &mut WorkbenchApp,
    model: &ModelSummary,
    content_inner_w: f32,
    t: ThemeTokens,
    cx: &mut Context<WorkbenchApp>,
) -> gpui::Div {
    let any_busy = app.prediction_worker_busy();
    let fields = &model.fields;
    let total_fields = fields.len();
    let eval = evaluate_manual_form(fields, &app.manual_fields);
    let filled = eval.filled_count;
    let missing = eval.missing_count;
    let invalid = eval.invalid_fields.len();

    let selected_ds_row = app
        .dataset
        .as_ref()
        .and_then(|d| d.selected_stable_row_id());

    let mut root = div().flex().flex_col().gap(px(10.0));

    // Action bar (1:1 Electron manual toolbar — primary predict + sample + clear + search)
    root = root.child(
        div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        button(
                            "mf-run-predict",
                            if app.predict_busy {
                                "推論執行中…"
                            } else {
                                "執行預測"
                            },
                            Some(Icon::Play),
                            ButtonVariant::Primary,
                            any_busy || invalid > 0,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.run_single_prediction(cx))),
                    )
                    .when(any_busy, |el| {
                        el.child(
                            button(
                                "mf-cancel-predict",
                                "取消",
                                Some(Icon::Square),
                                ButtonVariant::Danger,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| this.cancel_prediction(cx))),
                        )
                    })
                    .when(model.uses_legacy_k4_form, |el| {
                        el.child(
                            button(
                                "mf-fill-demo",
                                "帶入人工範例欄位",
                                Some(Icon::Flask),
                                ButtonVariant::Secondary,
                                any_busy,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.fill_demo_manual_sample(cx);
                            })),
                        )
                    })
                    .when_some(selected_ds_row, |el, rid| {
                        el.child(
                            button(
                                "mf-from-ds-row",
                                format!("帶入目前資料列 #{rid}"),
                                Some(Icon::Table),
                                ButtonVariant::Secondary,
                                any_busy,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.load_selected_dataset_row_into_manual_form(cx);
                            })),
                        )
                    })
                    .child(
                        button(
                            "mf-clear",
                            "清空欄位",
                            Some(Icon::Eraser),
                            ButtonVariant::Secondary,
                            any_busy || app.manual_fields.is_empty(),
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.clear_manual_form(cx))),
                    )
                    .child(
                        button(
                            "pred-toggle-demo-strip",
                            if app.demo_strip_open {
                                "隱藏示範案例"
                            } else {
                                "示範案例"
                            },
                            None,
                            ButtonVariant::Ghost,
                            false,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.demo_strip_open = !this.demo_strip_open;
                            cx.notify();
                        })),
                    ),
            )
            .child(div().w(px(260.0)).child(app.manual_search_input.clone())),
    );

    // Optional clearly-labeled Synthetic Demo Case Strip (A01–A03) — explicit click only!
    if app.demo_strip_open {
        let mut demo_row = div()
            .px(px(10.0))
            .py(px(8.0))
            .rounded(px(radius::MD))
            .bg(c(t.subtle))
            .border_1()
            .border_color(c(t.line))
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(8.0))
            .child(badge("人工示範案例（非正式病患）", BadgeTone::Gold, t));

        for case in &app.cases {
            let cid = case.id;
            let active = app.selected_case_id == cid;
            demo_row = demo_row.child(
                button(
                    ("demo-case-btn", cid as usize),
                    format!("{}（年齡 {} · 檢傷 {}）", case.label, case.age, case.triage),
                    None,
                    if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    },
                    any_busy,
                    t,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.run_demo_case_prediction(cid, cx);
                })),
            );
        }
        root = root.child(demo_row);
    }

    // 1:1 Electron `.field-coverage` bar + explicit P0-3 all-missing opt-in checkbox when blank
    root = root.child(
        div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(14.0))
                    .text_size(px(13.0))
                    .text_color(c(t.muted))
                    .child(format!("已填 {filled} / {total_fields} 欄"))
                    .child(format!("缺失 {missing}"))
                    .when(invalid > 0, |el| {
                        el.child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(c(t.warm))
                                .child(format!("格式錯誤 {invalid}")),
                        )
                    })
                    .when_some(app.manual_source_label.clone(), |el, src| {
                        el.child(badge(src, BadgeTone::Brand, t))
                    }),
            )
            .when(filled == 0, |el| {
                el.child(
                    checkbox(
                        "mf-allow-all-missing",
                        "明確提交全缺失案例（不套用示範案例）",
                        app.manual_allow_all_missing,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.manual_allow_all_missing = !this.manual_allow_all_missing;
                        this.predict_error = None;
                        cx.notify();
                    })),
                )
            }),
    );

    let needle = app.manual_search_query.trim().to_lowercase();
    let two_col = content_inner_w >= 496.0;

    if model.uses_legacy_k4_form {
        // 4 exact Electron underline tabs (`基本與檢傷` | `診斷與檢查` | `生命徵象` | `檢驗`)
        let mut sub_tabs = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(3.0))
            .border_b_1()
            .border_color(c(t.line));
        for tab in ManualFormTab::ALL {
            sub_tabs = sub_tabs.child(
                underline_tab_item(
                    ("k4-tab", tab as usize),
                    tab.label_zh(),
                    None,
                    app.manual_tab == tab && needle.is_empty(),
                    t,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.manual_tab = tab;
                    if !this.manual_search_query.is_empty() {
                        this.manual_search_query.clear();
                        this.manual_search_input
                            .update(cx, |i, cx| i.set_text("", cx));
                    }
                    cx.notify();
                })),
            );
        }
        root = root.child(sub_tabs);

        let visible: Vec<(usize, FieldSchema)> = fields
            .iter()
            .cloned()
            .enumerate()
            .filter(|(_, f)| {
                if !needle.is_empty() {
                    f.name.to_lowercase().contains(&needle)
                        || f.display_name.to_lowercase().contains(&needle)
                        || f.group.to_lowercase().contains(&needle)
                } else {
                    k4_field_tab(f) == app.manual_tab
                }
            })
            .collect();

        if !needle.is_empty() {
            if visible.is_empty() {
                root = root.child(empty_state(
                    Icon::Search,
                    "找不到符合的輸入欄位",
                    "請清空搜尋關鍵字，或檢查欄位代碼與中文名稱。",
                    t,
                ));
            } else {
                root = root.child(
                    div()
                        .pt(px(6.0))
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(
                            div()
                                .text_size(px(13.0))
                                .font_weight(FontWeight::BOLD)
                                .text_color(c(t.ink))
                                .child(format!("搜尋結果（{} 欄）", visible.len())),
                        )
                        .child(render_field_grid(app, &visible, two_col, any_busy, t, cx)),
                );
            }
        } else if app.manual_tab == ManualFormTab::Vitals {
            // Exact Electron `vitalSections`: chunk into 量測槽位 1..10 (6 fields per slot)
            for (slot_idx, chunk) in visible.chunks(6).enumerate() {
                root = root.child(
                    div()
                        .pt(px(8.0))
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .child(
                            div()
                                .text_size(px(13.0))
                                .font_weight(FontWeight::BOLD)
                                .text_color(c(t.ink))
                                .child(format!("量測槽位 {}", slot_idx + 1)),
                        )
                        .child(render_field_grid(app, chunk, two_col, any_busy, t, cx)),
                );
            }
        } else if app.manual_tab == ManualFormTab::Diag {
            // Exact Electron `診斷與檢查` 4 groups: 診斷資訊 / 影像與檢查 / 處置紀錄 / 會診紀錄
            let group_order = ["診斷資訊", "影像與檢查", "處置紀錄", "會診紀錄"];
            let mut rendered_any = false;
            for grp in group_order {
                let grp_items: Vec<(usize, FieldSchema)> = visible
                    .iter()
                    .filter(|(_, f)| f.group == grp)
                    .cloned()
                    .collect();
                if !grp_items.is_empty() {
                    rendered_any = true;
                    root = root.child(
                        div()
                            .pt(px(8.0))
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(c(t.ink))
                                    .child(grp),
                            )
                            .child(render_field_grid(app, &grp_items, two_col, any_busy, t, cx)),
                    );
                }
            }
            if !rendered_any {
                root = root.child(render_field_grid(app, &visible, two_col, any_busy, t, cx));
            }
        } else {
            let section_title = match app.manual_tab {
                ManualFormTab::Basic => "基本與檢傷",
                ManualFormTab::Lab => "檢驗結果",
                _ => app.manual_tab.label_zh(),
            };
            root = root.child(
                div()
                    .pt(px(8.0))
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_size(px(13.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(c(t.ink))
                            .child(section_title),
                    )
                    .child(render_field_grid(app, &visible, two_col, any_busy, t, cx)),
            );
        }
    } else {
        // Dynamic non-K4 model schema form (direct inline inputs, NEVER forces K4 layout!)
        let visible: Vec<(usize, FieldSchema)> = fields
            .iter()
            .cloned()
            .enumerate()
            .filter(|(_, f)| {
                needle.is_empty()
                    || f.name.to_lowercase().contains(&needle)
                    || f.display_name.to_lowercase().contains(&needle)
            })
            .collect();
        if visible.is_empty() {
            root = root.child(empty_state(
                Icon::Search,
                "找不到符合的輸入欄位",
                "請清空搜尋關鍵字，或檢查該模型的欄位規格。",
                t,
            ));
        } else {
            root = root.child(render_field_grid(app, &visible, two_col, any_busy, t, cx));
        }
    }

    root
}

pub fn render_predict(
    app: &mut WorkbenchApp,
    content_inner_w: f32,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let t = app.tokens();
    let active_model = app.active_model().cloned();
    let any_busy = app.prediction_worker_busy();

    let mut page = div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        // Clean 1:1 Electron Page Heading (no extra top-right button clutter!)
        .child(
            div()
                .text_size(px(24.0))
                .font_weight(FontWeight::BOLD)
                .text_color(c(t.ink))
                .child("模型預測"),
        );

    // Inline Electron Model Picker Strip (NOT a heavy card!)
    if let Some(m) = &active_model {
        let mid = m.id.clone();
        let thr_text = if m.capabilities.multiple_thresholds {
            "多組門檻".to_owned()
        } else if let Some(th) = m.threshold {
            format!("門檻 {th:.4}")
        } else {
            "門檻：不適用".to_owned()
        };

        let mut picker_bar = div()
            .pb(px(10.0))
            .border_b_1()
            .border_color(c(t.line))
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(13.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(c(t.muted))
                            .child("預測模型"),
                    )
                    .child(
                        div()
                            .id("model-select-trigger")
                            .cursor_pointer()
                            .min_w(px(220.0))
                            .h(px(34.0))
                            .px(px(10.0))
                            .rounded(px(radius::SM))
                            .bg(c(t.surface))
                            .border_1()
                            .border_color(c(if app.model_picker_open {
                                t.brand
                            } else {
                                t.line
                            }))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .text_size(px(13.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(c(t.ink))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.model_picker_open = !this.model_picker_open;
                                cx.notify();
                            }))
                            .child(m.name.clone())
                            .child(icon_svg(Icon::ChevronDown, 14.0, c(t.muted))),
                    )
                    .child(
                        button(
                            "warm-model-btn",
                            if m.loaded && app.worker.status().pid.is_some() {
                                "已預熱"
                            } else {
                                "預熱模型"
                            },
                            None,
                            ButtonVariant::Secondary,
                            any_busy || !m.usable,
                            t,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.warm_or_unload_model(mid.clone(), true, cx);
                        })),
                    )
                    .child(
                        icon_button("pred-sync-models", Icon::Refresh, false, any_busy, t)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.refresh_backend_models(cx);
                            })),
                    )
                    .when(app.tasks.is_kind_busy(esur_core::TaskKind::ModelWarmUnload), |el| {
                        el.child(button("cancel-model-warm", "取消模型作業", None,
                            ButtonVariant::Secondary, app.cancelling_worker, t)
                            .on_click(cx.listener(|this, _, _, cx| this.cancel_prediction(cx))))
                    })
                    .when(m.inference_structure.is_some(), |el| {
                        let mc = m.clone();
                        el.child(
                            button(
                                "pred-open-struct",
                                "查看推論結構",
                                Some(Icon::Network),
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(
                                move |this, _, _, cx| {
                                    this.active_modal = Some(ActiveModal::R4Structure {
                                        model: mc.clone(),
                                        prediction: None,
                                    });
                                    cx.notify();
                                },
                            )),
                        )
                    })
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(c(t.muted))
                            .child(format!(
                                "{} · {} 特徵 · {} · {}",
                                m.version, m.features, thr_text, m.status_label
                            )),
                    ),
            );

        if m.engine == "r4_a1_optimized" && m.gpu_required {
            let status = app.worker.status();
            let loaded = status.loaded_model_id.as_deref() == Some(m.id.as_str());
            let last = app.single_result.as_ref().filter(|result| result.model_id == m.id)
                .map(|result| format!(" · 上次 {:.1} 秒", result.timing.wall_total_ms / 1000.0))
                .unwrap_or_default();
            picker_bar = picker_bar.child(
                div().text_size(px(12.0)).text_color(c(t.muted)).child(format!(
                    "{} · {} · {}{}",
                    if m.context_bound { "私有 K2 上下文已綁定" } else { "缺少私有 K2 上下文" },
                    m.gpu_name.as_deref().filter(|name| !name.is_empty()).unwrap_or("等待 GPU 偵測"),
                    if loaded { "K4 CPU · K2 GPU" } else { "尚未載入" },
                    last,
                )),
            );
        }

        if app.model_picker_open {
            let mut menu = div()
                .p(px(6.0))
                .rounded(px(radius::MD))
                .bg(c(t.surface))
                .border_1()
                .border_color(c(t.line))
                .flex()
                .flex_col()
                .gap(px(2.0));
            for (idx, item) in app.models.iter().enumerate() {
                let iid = item.id.clone();
                let is_cur = item.id == m.id;
                menu = menu.child(
                    div()
                        .id(("mp-opt", idx))
                        .cursor_pointer()
                        .px(px(10.0))
                        .py(px(6.0))
                        .rounded(px(radius::SM))
                        .bg(c(if is_cur { t.brand_pale } else { t.surface }))
                        .hover(move |s| s.bg(c(t.hover)))
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(12.5))
                        .text_color(c(if is_cur { t.brand } else { t.ink }))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_active_model(iid.clone(), cx);
                        }))
                        .child(format!(
                            "{} · {} ({} 特徵)",
                            item.name, item.version, item.features
                        ))
                        .child(badge(
                            if item.usable {
                                item.status_label.clone()
                            } else {
                                "不可用".into()
                            },
                            if item.usable {
                                BadgeTone::Teal
                            } else {
                                BadgeTone::Warm
                            },
                            t,
                        )),
                );
            }
            picker_bar = picker_bar.child(menu);
        }

        page = page.child(picker_bar);
    }

    // 1:1 Electron Mode Underline Tabs (`手動輸入` | `CSV／Excel 匯入多筆`)
    page = page.child(
        div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .border_b_1()
            .border_color(c(t.line))
            .child(
                underline_tab_item(
                    "pmode-manual",
                    "手動輸入",
                    None,
                    app.predict_mode == PredictMode::Manual,
                    t,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.predict_mode = PredictMode::Manual;
                    cx.notify();
                })),
            )
            .child(
                underline_tab_item(
                    "pmode-batch",
                    "CSV／Excel 匯入多筆",
                    None,
                    app.predict_mode == PredictMode::Batch,
                    t,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.predict_mode = PredictMode::Batch;
                    if this.dataset.is_some() && this.batch_eligibility.is_none() {
                        this.refresh_batch_eligibility(cx);
                    }
                    cx.notify();
                })),
            ),
    );

    if let Some(err) = &app.predict_error {
        page = page.child(error_banner(format!("推論執行提示：{err}"), None, t));
    }
    if app.predict_busy {
        page = page.child(loading_state("本機 Python Worker 正在執行推論與解釋…", t));
    }

    // Render Single Prediction Result (shared across Manual & Batch row inspection)
    if let Some(res) = &app.single_result {
        let verdict = if !res.label.is_empty() {
            res.label.clone()
        } else if res.positive {
            "陽性".into()
        } else {
            "陰性".into()
        };
        let score_txt = res
            .score
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "不適用".into());
        let thr_txt = res
            .threshold
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "不適用".into());

        let mut res_card = card(t).child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(10.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(10.0))
                        .child(badge(
                            verdict,
                            if res.positive {
                                BadgeTone::Warm
                            } else {
                                BadgeTone::Teal
                            },
                            t,
                        ))
                        .child(
                            div()
                                .text_size(px(20.0))
                                .font_weight(FontWeight::BOLD)
                                .text_color(c(t.ink))
                                .child(format!("風險分數 {score_txt}")),
                        )
                        .child(
                            div()
                                .text_size(px(12.5))
                                .text_color(c(t.muted))
                                .child(format!("門檻 {thr_txt}")),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .when_some(res.route_label.clone().or(res.route.clone()), |el, rt| {
                            el.child(badge(rt, BadgeTone::Brand, t))
                        })
                        .when_some(
                            active_model
                                .clone()
                                .filter(|m| m.inference_structure.is_some()),
                            |el, m| {
                                let pred_c = res.clone();
                                el.child(
                                    button(
                                        "res-live-path",
                                        "查看本次路徑",
                                        Some(Icon::Network),
                                        ButtonVariant::Secondary,
                                        false,
                                        t,
                                    )
                                    .on_click(cx.listener(
                                        move |this, _, _, cx| {
                                            this.active_modal = Some(ActiveModal::R4Structure {
                                                model: m.clone(),
                                                prediction: Some(pred_c.clone()),
                                            });
                                            cx.notify();
                                        },
                                    )),
                                )
                            },
                        ),
                ),
        );

        res_card = res_card.child(
            div()
                .text_size(px(11.5))
                .text_color(c(t.muted))
                .child(format!(
                    "來源：{} · 模型 {} ({}) · 耗時 {:.1} ms{}",
                    res.source_label
                        .clone()
                        .unwrap_or_else(|| res.provenance.source.label_zh()),
                    res.model_name,
                    res.model_version,
                    res.timing.wall_total_ms.max(res.elapsed_ms),
                    res.provenance
                        .dataset_revision
                        .map(|rev| format!(" · 資料版本 rev {rev}"))
                        .unwrap_or_default()
                )),
        );

        if let Some(reason) = &res.decision_reason
            && !reason.is_empty()
        {
            res_card = res_card.child(
                div()
                    .text_size(px(12.5))
                    .text_color(c(t.ink))
                    .child(reason.clone()),
            );
        }

        if !res.stages.is_empty() {
            let mut st_row = div().flex().flex_wrap().gap(px(6.0));
            for st in &res.stages {
                let s_txt = st.score.map(|v| format!(" · {v:.4}")).unwrap_or_default();
                st_row = st_row.child(badge(
                    format!("{} [{}]{s_txt}", st.stage_name, st.status_label),
                    if st.status == "executed" {
                        BadgeTone::Teal
                    } else {
                        BadgeTone::Neutral
                    },
                    t,
                ));
            }
            res_card = res_card.child(st_row);
        }

        if !res.groups.is_empty() {
            res_card = res_card.child(render_shap_bars(&res.groups, t));
        }

        page = page.child(res_card);
    }

    // Mode Body
    match app.predict_mode {
        PredictMode::Manual => {
            if let Some(m) = &active_model {
                page = page.child(render_manual_form_section(app, m, content_inner_w, t, cx));
            }
        }
        PredictMode::Batch => {
            let has_ds = app.dataset.is_some();
            let ds_summary = app.dataset.as_ref().map(|d| {
                let dirty_txt = if d.is_dirty() {
                    format!(
                        "（已修改 {} 格 · rev {}，將以最新編輯快照推論）",
                        d.edited_cell_count(),
                        d.revision
                    )
                } else {
                    format!("（rev {}）", d.revision)
                };
                format!(
                    "{} · 共 {} 列 × {} 欄 · 符合篩選 {} 列{dirty_txt}",
                    d.source.label,
                    d.row_count(),
                    d.col_count(),
                    d.filtered_indices().len()
                )
            });
            let elig = app.batch_eligibility.clone();
            let elig_checking = app.tasks.is_kind_busy(TaskKind::EligibilityCheck);
            let batch_blocked_by_elig = elig.as_ref().is_some_and(|e| !e.can_predict);
            let show_demo_auth_btn = elig
                .as_ref()
                .is_some_and(|e| e.status == EligibilityStatus::DemoOnly);

            page =
                page.child(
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
                                        .flex()
                                        .flex_wrap()
                                        .gap(px(6.0))
                                        .child(
                                            button(
                                                "batch-pick-file",
                                                "選擇 CSV／Excel 檔案",
                                                Some(Icon::Upload),
                                                ButtonVariant::Secondary,
                                                any_busy,
                                                t,
                                            )
                                            .on_click(
                                                cx.listener(|this, _, _, cx| {
                                                    this.pick_and_import_data_file(cx);
                                                }),
                                            ),
                                        )
                                        .child(
                                            button(
                                                "batch-run-all",
                                                if app.batch_busy {
                                                    "批次預測執行中…"
                                                } else {
                                                    "執行批次預測"
                                                },
                                                Some(Icon::Play),
                                                ButtonVariant::Primary,
                                                any_busy
                                                    || !has_ds
                                                    || elig_checking
                                                    || batch_blocked_by_elig,
                                                t,
                                            )
                                            .on_click(
                                                cx.listener(|this, _, _, cx| {
                                                    this.run_batch_prediction(false, cx);
                                                }),
                                            ),
                                        )
                                        .when(
                                            app.dataset.as_ref().is_some_and(|d| {
                                                d.filtered_indices().len() < d.row_count()
                                            }),
                                            |el| {
                                                el.child(
                                                    button(
                                                        "batch-run-filtered",
                                                        "僅預測目前篩選列",
                                                        Some(Icon::Sliders),
                                                        ButtonVariant::Secondary,
                                                        any_busy
                                                            || elig_checking
                                                            || batch_blocked_by_elig,
                                                        t,
                                                    )
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.run_batch_prediction(true, cx);
                                                    })),
                                                )
                                            },
                                        )
                                        .when(app.batch_busy, |el| {
                                            el.child(
                                                button(
                                                    "batch-cancel",
                                                    "取消",
                                                    Some(Icon::Square),
                                                    ButtonVariant::Danger,
                                                    false,
                                                    t,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.cancel_prediction(cx);
                                                })),
                                            )
                                        })
                                        .when(app.batch_result.is_some(), |el| {
                                            el.child(
                                                button(
                                                    "batch-export-csv",
                                                    "匯出結果 CSV",
                                                    Some(Icon::Download),
                                                    ButtonVariant::Secondary,
                                                    any_busy,
                                                    t,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.export_batch_results_csv(cx);
                                                })),
                                            )
                                        }),
                                ),
                        )
                        .when_some(ds_summary, |el, s| {
                            el.child(div().text_size(px(12.5)).text_color(c(t.ink)).child(s))
                        })
                        .when(elig_checking, |el| {
                            el.child(badge(
                                "正在驗證模型相容性與必要欄位…",
                                BadgeTone::Neutral,
                                t,
                            ))
                        })
                        .when_some(elig, |el, e| {
                            let tone = if e.can_predict {
                                if e.warnings.is_empty() && e.missing_optional_fields.is_empty() {
                                    BadgeTone::Teal
                                } else {
                                    BadgeTone::Gold
                                }
                            } else {
                                BadgeTone::Warm
                            };
                            let (elig_bg, elig_bd, elig_fg) = match tone {
                                BadgeTone::Brand => (t.brand_pale, t.brand, t.brand),
                                BadgeTone::Warm => (t.warn_surface, t.warn_border, t.warm),
                                BadgeTone::Gold => (t.warn_surface, t.gold, t.gold),
                                _ => (t.subtle, t.line, t.muted),
                            };
                            el.child(
                                div()
                                    .w_full()
                                    .flex()
                                    .flex_col()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .w_full()
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(radius::SM))
                                            .bg(c(elig_bg))
                                            .border_1()
                                            .border_color(c(elig_bd))
                                            .text_size(px(11.5))
                                            .text_color(c(elig_fg))
                                            .child(format!(
                                                "{} · {}",
                                                e.status.label_zh(),
                                                e.summary_banner()
                                            )),
                                    )
                                    .when(show_demo_auth_btn, |col| {
                                        col.child(
                                            div().flex().child(
                                                button(
                                                    "batch-authorize-synth-demo",
                                                    "明確授權人工驗收模式（示範模型）",
                                                    Some(Icon::ShieldCheck),
                                                    ButtonVariant::Secondary,
                                                    any_busy,
                                                    t,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.authorize_synthetic_demo_testing(true, cx);
                                                })),
                                            ),
                                        )
                                    }),
                            )
                        }),
                );

            if app.batch_busy {
                page = page.child(loading_state(
                    "正在執行批次模型預測（使用最新資料快照）…",
                    t,
                ));
            } else if let Some(batch) = app.batch_result.clone() {
                let total = batch.total_rows;
                let pos = batch.positive_count;
                let neg = batch.negative_count;
                let pos_pct = if total > 0 {
                    (pos as f64 / total as f64) * 100.0
                } else {
                    0.0
                };
                let neg_pct = if total > 0 {
                    (neg as f64 / total as f64) * 100.0
                } else {
                    0.0
                };
                let thr_kpi = if batch.multiple_thresholds {
                    "多組門檻".to_owned()
                } else if let Some(th) = batch.threshold {
                    format!("{th:.4}")
                } else {
                    "不適用".to_owned()
                };

                let kpi_box = |label: &'static str, val: String, sub: String, accent: u32| {
                    div()
                        .flex_1()
                        .min_w(px(130.0))
                        .p(px(12.0))
                        .rounded(px(radius::MD))
                        .bg(c(t.subtle))
                        .border_1()
                        .border_color(c(t.line))
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(c(t.muted))
                                .child(label),
                        )
                        .child(
                            div()
                                .text_size(px(20.0))
                                .font_weight(FontWeight::BOLD)
                                .text_color(c(accent))
                                .child(val),
                        )
                        .child(div().text_size(px(11.0)).text_color(c(t.muted)).child(sub))
                };

                page = page.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(10.0))
                        .child(kpi_box(
                            "預測總筆數",
                            format!("{total}"),
                            batch.filename.clone(),
                            t.ink,
                        ))
                        .child(kpi_box(
                            "預測陽性（全量）",
                            format!("{pos}"),
                            format!("{pos_pct:.1}%"),
                            t.warm,
                        ))
                        .child(kpi_box(
                            "預測陰性（全量）",
                            format!("{neg}"),
                            format!("{neg_pct:.1}%"),
                            t.teal,
                        ))
                        .child(kpi_box(
                            "分類門檻",
                            thr_kpi,
                            format!("{:.1} ms", batch.elapsed_ms),
                            t.brand,
                        )),
                );

                let prev_pos = batch.preview_positive_count();
                let prev_neg = batch.preview_negative_count();
                if batch.truncated {
                    page = page.child(
                        div()
                            .px(px(12.0))
                            .py(px(8.0))
                            .rounded(px(radius::SM))
                            .bg(c(t.warn_surface))
                            .border_1()
                            .border_color(c(t.warn_border))
                            .text_size(px(12.0))
                            .text_color(c(t.warm))
                            .child(format!(
                                "表格僅預覽前 {} 筆（共 {} 筆）；全量統計：陽性 {} 筆、陰性 {} 筆（前 {} 筆預覽中陽性 {} 筆）。按「匯出結果 CSV」可儲存完整 {} 筆結果。",
                                batch.shown_rows,
                                batch.total_rows,
                                batch.positive_count,
                                batch.negative_count,
                                batch.shown_rows,
                                prev_pos,
                                batch.total_rows
                            )),
                    );
                }

                if !batch.route_counts.is_empty() || batch.rescue_triggered_count.is_some() {
                    let mut rbar = div().flex().flex_wrap().gap(px(6.0));
                    for (rt, cnt) in &batch.route_counts {
                        rbar =
                            rbar.child(badge(format!("分支 {rt}: {cnt} 筆"), BadgeTone::Brand, t));
                    }
                    if let Some(resc) = batch.rescue_triggered_count {
                        rbar = rbar.child(badge(
                            format!("第二階段救援觸發: {resc} 筆"),
                            BadgeTone::Gold,
                            t,
                        ));
                    }
                    page = page.child(rbar);
                }

                let filter = app.batch_filter;
                page = page.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            button(
                                "bf-all",
                                format!("預覽全部 ({})", batch.shown_rows),
                                None,
                                if filter.is_none() {
                                    ButtonVariant::Primary
                                } else {
                                    ButtonVariant::Secondary
                                },
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.batch_filter = None;
                                cx.notify();
                            })),
                        )
                        .child(
                            button(
                                "bf-pos",
                                format!("預覽陽性 ({prev_pos})"),
                                None,
                                if filter == Some(true) {
                                    ButtonVariant::Primary
                                } else {
                                    ButtonVariant::Secondary
                                },
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.batch_filter = Some(true);
                                cx.notify();
                            })),
                        )
                        .child(
                            button(
                                "bf-neg",
                                format!("預覽陰性 ({prev_neg})"),
                                None,
                                if filter == Some(false) {
                                    ButtonVariant::Primary
                                } else {
                                    ButtonVariant::Secondary
                                },
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.batch_filter = Some(false);
                                cx.notify();
                            })),
                        ),
                );

                let filtered_indices: Vec<usize> = batch
                    .rows
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| match filter {
                        None => true,
                        Some(want) => r.positive == want,
                    })
                    .map(|(i, _)| i)
                    .collect();

                let batch_for_list = batch.clone();
                let list_len = filtered_indices.len();
                let list_el = uniform_list(
                    "batch-result-ul",
                    list_len,
                    cx.processor(move |_this, range: std::ops::Range<usize>, _, cx| {
                        range
                            .map(|vis_i| {
                                let row_idx = filtered_indices[vis_i];
                                let r = &batch_for_list.rows[row_idx];
                                let rid_disp = r
                                    .stable_row_id
                                    .map(|id| format!("#{id}"))
                                    .unwrap_or_else(|| format!("#{}", r.position));
                                let sc_disp = r
                                    .score
                                    .map(|v| format!("{v:.5}"))
                                    .unwrap_or_else(|| "—".into());
                                let th_disp = r
                                    .threshold
                                    .map(|v| format!("{v:.4}"))
                                    .unwrap_or_else(|| "—".into());
                                let route_disp = r
                                    .route_label
                                    .as_deref()
                                    .or(r.route.as_deref())
                                    .unwrap_or("—")
                                    .to_owned();
                                div()
                                    .h(px(34.0))
                                    .px(px(10.0))
                                    .border_b_1()
                                    .border_color(c(t.line_soft))
                                    .flex()
                                    .items_center()
                                    .gap(px(10.0))
                                    .text_size(px(12.0))
                                    .child(div().w(px(64.0)).text_color(c(t.muted)).child(rid_disp))
                                    .child(
                                        div()
                                            .w(px(90.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child(sc_disp),
                                    )
                                    .child(div().w(px(76.0)).text_color(c(t.muted)).child(th_disp))
                                    .child(div().w(px(72.0)).child(badge(
                                        if r.positive { "陽性" } else { "陰性" },
                                        if r.positive {
                                            BadgeTone::Warm
                                        } else {
                                            BadgeTone::Teal
                                        },
                                        t,
                                    )))
                                    .child(
                                        div()
                                            .flex_1()
                                            .overflow_hidden()
                                            .text_color(c(t.muted))
                                            .child(route_disp),
                                    )
                                    .child(
                                        div()
                                            .id(("inspect-brow", row_idx))
                                            .cursor_pointer()
                                            .px(px(8.0))
                                            .py(px(3.0))
                                            .rounded(px(radius::SM))
                                            .border_1()
                                            .border_color(c(t.line))
                                            .text_size(px(11.5))
                                            .text_color(c(t.brand))
                                            .hover(move |s| s.bg(c(t.brand_pale)))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.inspect_batch_row(row_idx, cx);
                                            }))
                                            .child("檢視"),
                                    )
                            })
                            .collect()
                    }),
                )
                .track_scroll(&app.batch_scroll)
                .size_full();

                page = page.child(
                    div()
                        .rounded(px(radius::MD))
                        .border_1()
                        .border_color(c(t.line))
                        .bg(c(t.surface))
                        .overflow_hidden()
                        .child(
                            div()
                                .h(px(32.0))
                                .px(px(10.0))
                                .bg(c(t.subtle))
                                .border_b_1()
                                .border_color(c(t.line))
                                .flex()
                                .items_center()
                                .gap(px(10.0))
                                .text_size(px(11.5))
                                .font_weight(FontWeight::BOLD)
                                .text_color(c(t.muted))
                                .child(div().w(px(64.0)).child("列號"))
                                .child(div().w(px(90.0)).child("預測分數"))
                                .child(div().w(px(76.0)).child("門檻"))
                                .child(div().w(px(72.0)).child("判定"))
                                .child(div().flex_1().child("分支／階段"))
                                .child(div().w(px(48.0)).child("詳情")),
                        )
                        .child(div().h(px(320.0)).w_full().child(list_el)),
                );
            } else {
                page = page.child(empty_state(
                    Icon::FileSpreadsheet,
                    "尚無批次預測結果",
                    "匯入 CSV 或 Excel 資料後，點擊「執行批次預測」即可批次推論並檢視全量統計與匯出完整 CSV。",
                    t,
                ));
            }
        }
    }

    page
}
