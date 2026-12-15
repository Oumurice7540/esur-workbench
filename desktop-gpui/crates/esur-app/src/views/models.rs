//! 1:1 Electron-faithful Model Catalog (`本機模型`) & Model Rankings (`指標排行`) views.

use crate::state::{ActiveModal, RankSubView, WorkbenchApp};
use esur_core::WorkspacePage;
use esur_ui::{
    components::{BadgeTone, ButtonVariant, badge, button, card, empty_state, tab_item},
    icons::Icon,
    theme::{c, radius, spx as px},
};
use gpui::{
    Context, FontWeight, IntoElement, ParentElement, Styled, div, prelude::*, uniform_list,
};

pub fn render_models_installed(
    app: &WorkbenchApp,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let t = app.tokens();

    let mut page = div().flex().flex_col().gap(px(12.0)).child(
        div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .child(
                div()
                    .text_size(px(25.0))
                    .font_weight(FontWeight::BOLD)
                    .child("本機模型"),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(6.0))
                    .child(
                        button(
                            "models-refresh",
                            "重新整理工作區模型",
                            Some(Icon::Refresh),
                            ButtonVariant::Secondary,
                            false,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.refresh_backend_models(cx);
                        })),
                    )
                    .child(
                        button(
                            "models-import-esurmodel",
                            "匯入模型 (.esurmodel)",
                            Some(Icon::Upload),
                            ButtonVariant::Primary,
                            false,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.start_esurmodel_import(None, cx);
                        })),
                    )
                    .child(
                        button(
                            "models-import-folder",
                            "匯入資料夾",
                            Some(Icon::FolderOpen),
                            ButtonVariant::Secondary,
                            false,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.import_model_folder(cx);
                        })),
                    ),
            ),
    );

    if let Some(env_msg) = &app.env_check_summary {
        page = page.child(
            div()
                .px(px(12.0))
                .py(px(8.0))
                .rounded(px(radius::SM))
                .bg(c(t.brand_pale))
                .border_1()
                .border_color(c(t.line))
                .text_size(px(12.5))
                .text_color(c(t.brand))
                .child(format!("環境檢查結果：{env_msg}")),
        );
    }

    for (m_idx, model) in app.models.iter().enumerate() {
        let mid = model.id.clone();
        let mname = model.name.clone();
        let is_active = model.id == app.active_model_id;
        let is_expanded = app.expanded_model_id.as_deref() == Some(model.id.as_str());
        let model_clone = model.clone();

        let f1_str = model
            .f1
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "—".into());
        let ap_str = model
            .ap
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "—".into());
        let thr_str = if model.capabilities.multiple_thresholds {
            "多組門檻".into()
        } else {
            model
                .threshold
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "—".into())
        };

        let mut mcard =
            card(t).child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .text_size(px(15.0))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(c(t.ink))
                                            .child(model.name.clone()),
                                    )
                                    .when(is_active, |el| {
                                        el.child(badge("使用中", BadgeTone::Brand, t))
                                    })
                                    .child(badge(
                                        model.status_label.clone(),
                                        if model.usable {
                                            BadgeTone::Teal
                                        } else {
                                            BadgeTone::Warm
                                        },
                                        t,
                                    ))
                                    .when(!model.source_label.is_empty(), |el| {
                                        el.child(badge(
                                            model.source_label.clone(),
                                            BadgeTone::Neutral,
                                            t,
                                        ))
                                    })
                                    .when(model.demo, |el| {
                                        el.child(badge("人工展示", BadgeTone::Gold, t))
                                    }),
                            )
                            .child(div().text_size(px(12.0)).text_color(c(t.muted)).child(
                                format!(
                                    "版本 {} · 引擎 {} · {} 特徵 · 門檻 {} · 套件 {}",
                                    model.version,
                                    model.engine,
                                    model.features,
                                    thr_str,
                                    if model.python_packages.is_empty() {
                                        "標準環境".into()
                                    } else {
                                        model.python_packages.join(", ")
                                    }
                                ),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(12.0))
                            .child(
                                div()
                                    .flex()
                                    .gap(px(10.0))
                                    .text_size(px(12.0))
                                    .child(format!("F1 {f1_str}"))
                                    .child(format!("AP {ap_str}")),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(px(6.0))
                                    .child({
                                        let id_sel = mid.clone();
                                        button(
                                            ("m-use", m_idx),
                                            if is_active { "前往預測" } else { "選用" },
                                            None,
                                            if is_active {
                                                ButtonVariant::Primary
                                            } else {
                                                ButtonVariant::Secondary
                                            },
                                            !model.usable,
                                            t,
                                        )
                                        .on_click(
                                            cx.listener(move |this, _, _, cx| {
                                                if this.active_model_id != id_sel {
                                                    this.select_active_model(id_sel.clone(), cx);
                                                }
                                                this.navigate(WorkspacePage::Predict, cx);
                                            }),
                                        )
                                    })
                                    .child({
                                        let id_exp = mid.clone();
                                        button(
                                            ("m-detail", m_idx),
                                            if is_expanded {
                                                "收合詳情"
                                            } else {
                                                "詳細資訊"
                                            },
                                            None,
                                            ButtonVariant::Ghost,
                                            false,
                                            t,
                                        )
                                        .on_click(
                                            cx.listener(move |this, _, _, cx| {
                                                this.expanded_model_id = if is_expanded {
                                                    None
                                                } else {
                                                    Some(id_exp.clone())
                                                };
                                                cx.notify();
                                            }),
                                        )
                                    })
                                    .when(model.deletable && !model.demo, |el| {
                                        let id_del = mid.clone();
                                        let nm_del = mname.clone();
                                        el.child(
                                            button(
                                                ("m-del", m_idx),
                                                "刪除",
                                                Some(Icon::Trash),
                                                ButtonVariant::Danger,
                                                false,
                                                t,
                                            )
                                            .on_click(
                                                cx.listener(move |this, _, _, cx| {
                                                    this.active_modal =
                                                        Some(ActiveModal::ConfirmDeleteModel {
                                                            model_id: id_del.clone(),
                                                            model_name: nm_del.clone(),
                                                        });
                                                    cx.notify();
                                                }),
                                            ),
                                        )
                                    }),
                            ),
                    ),
            );

        if is_expanded {
            let id_exp2 = mid.clone();
            let nm_exp2 = mname.clone();
            let id_env = mid.clone();
            let id_ctx = mid.clone();
            let id_ctx_clr = mid.clone();
            let id_unl = mid.clone();
            let mc_struct = model_clone.clone();

            let q_low = app.schema_query.trim().to_lowercase();
            let filtered_fields: Vec<_> = model
                .fields
                .iter()
                .filter(|f| {
                    q_low.is_empty()
                        || f.name.to_lowercase().contains(&q_low)
                        || f.display_name.to_lowercase().contains(&q_low)
                        || f.group.to_lowercase().contains(&q_low)
                })
                .cloned()
                .collect();
            let f_count = filtered_fields.len();

            mcard = mcard.child(
                div()
                    .pt(px(10.0))
                    .border_t_1()
                    .border_color(c(t.line))
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(6.0))
                            .when(model.inference_structure.is_some(), |el| {
                                el.child(
                                    button(
                                        ("m-struct", m_idx),
                                        "查看推論結構",
                                        Some(Icon::Network),
                                        ButtonVariant::Primary,
                                        false,
                                        t,
                                    )
                                    .on_click(cx.listener(
                                        move |this, _, _, cx| {
                                            this.active_modal = Some(ActiveModal::R4Structure {
                                                model: mc_struct.clone(),
                                                prediction: None,
                                            });
                                            cx.notify();
                                        },
                                    )),
                                )
                            })
                            .child(
                                button(
                                    ("m-export", m_idx),
                                    "匯出 .esurmodel",
                                    Some(Icon::Download),
                                    ButtonVariant::Secondary,
                                    model.demo,
                                    t,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        this.export_esurmodel(id_exp2.clone(), nm_exp2.clone(), cx);
                                    },
                                )),
                            )
                            .child(
                                button(
                                    ("m-env", m_idx),
                                    "檢查環境",
                                    Some(Icon::ShieldCheck),
                                    ButtonVariant::Secondary,
                                    false,
                                    t,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        this.run_environment_check(id_env.clone(), cx);
                                    },
                                )),
                            )
                            .when(model.context_required, |el| {
                                el.child(
                                    button(
                                        ("m-ctx-bind", m_idx),
                                        "綁定推論上下文",
                                        Some(Icon::FolderOpen),
                                        ButtonVariant::Secondary,
                                        false,
                                        t,
                                    )
                                    .on_click(cx.listener(
                                        move |this, _, _, cx| {
                                            this.bind_model_context(id_ctx.clone(), false, cx);
                                        },
                                    )),
                                )
                                .when(model.context_bound, |e2| {
                                    e2.child(
                                        button(
                                            ("m-ctx-clear", m_idx),
                                            "清除上下文",
                                            Some(Icon::X),
                                            ButtonVariant::Ghost,
                                            false,
                                            t,
                                        )
                                        .on_click(
                                            cx.listener(move |this, _, _, cx| {
                                                this.bind_model_context(
                                                    id_ctx_clr.clone(),
                                                    true,
                                                    cx,
                                                );
                                            }),
                                        ),
                                    )
                                })
                            })
                            .child(
                                button(
                                    ("m-unload", m_idx),
                                    "卸載釋放資源",
                                    Some(Icon::Eraser),
                                    ButtonVariant::Secondary,
                                    !model.loaded,
                                    t,
                                )
                                .on_click(cx.listener(
                                    move |this, _, _, cx| {
                                        this.warm_or_unload_model(id_unl.clone(), false, cx);
                                    },
                                )),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(c(t.muted))
                            .child(format!(
                                "目標：{} · 執行裝置：{} · 上下文：{}（{}） · 說明：{}",
                                model.target_name,
                                model.effective_device.as_deref().unwrap_or("CPU"),
                                model.context_status_label,
                                model.context_detail,
                                model.status_detail
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .font_weight(FontWeight::BOLD)
                                    .child(format!(
                                        "輸入欄位規格（符合 {f_count}／{} 欄）",
                                        model.fields.len()
                                    )),
                            )
                            .child(div().w(px(260.0)).child(app.schema_search_input.clone())),
                    )
                    .child(
                        div()
                            .h(px(210.0))
                            .rounded(px(radius::SM))
                            .border_1()
                            .border_color(c(t.line))
                            .bg(c(t.surface))
                            .overflow_hidden()
                            .child(
                                uniform_list("model-schema-ul", f_count, move |range, _, _| {
                                    range
                                        .map(|i| {
                                            let f = &filtered_fields[i];
                                            div()
                                                .h(px(28.0))
                                                .px(px(10.0))
                                                .border_b_1()
                                                .border_color(c(t.line_soft))
                                                .flex()
                                                .items_center()
                                                .gap(px(10.0))
                                                .text_size(px(11.5))
                                                .child(
                                                    div()
                                                        .w(px(140.0))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .child(f.name.clone()),
                                                )
                                                .child(div().flex_1().child(f.display_name.clone()))
                                                .child(
                                                    div()
                                                        .w(px(110.0))
                                                        .text_color(c(t.muted))
                                                        .child(f.group.clone()),
                                                )
                                                .child(
                                                    div()
                                                        .w(px(74.0))
                                                        .text_color(c(t.muted))
                                                        .child(f.field_type.clone()),
                                                )
                                        })
                                        .collect()
                                })
                                .track_scroll(&app.schema_scroll)
                                .size_full(),
                            ),
                    ),
            );
        }

        page = page.child(mcard);
    }

    page
}

pub fn render_models_rank(app: &WorkbenchApp, cx: &mut Context<WorkbenchApp>) -> impl IntoElement {
    let t = app.tokens();

    let page = div()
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
                        .text_size(px(25.0))
                        .font_weight(FontWeight::BOLD)
                        .child("指標排行"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(div().w(px(220.0)).child(app.rank_search_input.clone()))
                        .child(
                            button(
                                "rank-sync-btn",
                                "同步指標目錄",
                                Some(Icon::Refresh),
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.refresh_backend_models(cx);
                            })),
                        ),
                ),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .border_b_1()
                .border_color(c(t.line))
                .pb(px(6.0))
                .child(
                    tab_item(
                        "rsub-rank",
                        "模型排行",
                        None,
                        app.rank_sub == RankSubView::Rank,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.rank_sub = RankSubView::Rank;
                        cx.notify();
                    })),
                )
                .child(
                    tab_item(
                        "rsub-seeds",
                        "跨分折比較",
                        None,
                        app.rank_sub == RankSubView::Seeds,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.rank_sub = RankSubView::Seeds;
                        cx.notify();
                    })),
                )
                .child(
                    tab_item(
                        "rsub-pairs",
                        "配對比較",
                        None,
                        app.rank_sub == RankSubView::Pairs,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.rank_sub = RankSubView::Pairs;
                        cx.notify();
                    })),
                ),
        );

    let q_low = app.rank_search_query.trim().to_lowercase();
    let sort_key = app.rank_metric.clone();
    let mut rows: Vec<&serde_json::Value> = app
        .rankings_rows
        .iter()
        .filter(|r| {
            if q_low.is_empty() {
                return true;
            }
            let nm = r
                .get("name")
                .or_else(|| r.get("model"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            nm.to_lowercase().contains(&q_low)
        })
        .collect();
    rows.sort_by(|a, b| {
        let va = a.get(&sort_key).and_then(|v| v.as_f64()).unwrap_or(-1.0);
        let vb = b.get(&sort_key).and_then(|v| v.as_f64()).unwrap_or(-1.0);
        vb.partial_cmp(&va).unwrap_or(std::cmp::Ordering::Equal)
    });

    if rows.is_empty() {
        return page.child(empty_state(
            Icon::BarChart,
            "尚未載入研究指標排行目錄",
            "點擊右上角「同步指標目錄」以載入本機已驗收模型與研究報告指標（嚴格保留外折評估隔離）。",
            t,
        ));
    }

    let metric_hdr =
        |idx: usize, key: &'static str, label: &'static str, cx: &mut Context<WorkbenchApp>| {
            let active = app.rank_metric == key;
            div()
                .id(("rank-sort", idx))
                .w(px(84.0))
                .cursor_pointer()
                .text_color(c(if active { t.brand } else { t.muted }))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.rank_metric = key.to_owned();
                    cx.notify();
                }))
                .child(if active {
                    format!("{label} ↓")
                } else {
                    label.to_owned()
                })
        };

    let mut tbl = card(t).child(
        div()
            .pb(px(6.0))
            .border_b_1()
            .border_color(c(t.line))
            .flex()
            .items_center()
            .gap(px(10.0))
            .text_size(px(11.5))
            .font_weight(FontWeight::BOLD)
            .text_color(c(t.muted))
            .child(div().w(px(36.0)).child("#"))
            .child(div().flex_1().child("模型名稱"))
            .child(metric_hdr(0, "f1", "F1", cx))
            .child(metric_hdr(1, "ap", "AP", cx))
            .child(metric_hdr(2, "recall", "Recall", cx))
            .child(metric_hdr(3, "precision", "Precision", cx)),
    );

    for (idx, r) in rows.iter().take(40).enumerate() {
        let name = r
            .get("name")
            .or_else(|| r.get("model"))
            .and_then(|v| v.as_str())
            .unwrap_or("—");
        let fmt_m = |k: &str| {
            r.get(k)
                .and_then(|v| v.as_f64())
                .map(|x| format!("{x:.4}"))
                .unwrap_or_else(|| "—".into())
        };
        tbl = tbl.child(
            div()
                .py(px(6.0))
                .border_b_1()
                .border_color(c(t.line_soft))
                .flex()
                .items_center()
                .gap(px(10.0))
                .text_size(px(12.5))
                .child(
                    div()
                        .w(px(36.0))
                        .text_color(c(t.muted))
                        .child(format!("{}", idx + 1)),
                )
                .child(
                    div()
                        .flex_1()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(name.to_owned()),
                )
                .child(div().w(px(84.0)).text_color(c(t.brand)).child(fmt_m("f1")))
                .child(div().w(px(84.0)).child(fmt_m("ap")))
                .child(div().w(px(84.0)).child(fmt_m("recall")))
                .child(div().w(px(84.0)).child(fmt_m("precision"))),
        );
    }

    page.child(tbl)
}
