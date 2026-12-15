//! 1:1 Electron-faithful Training Views:
//! - Full 6-Step Manual Training Pipeline (`匯入訓練資料` -> `資料清洗` -> `資料前處理` ->
//!   `資料拆分` -> `特徵選取` -> `訓練模型`, matching `manual-training-panel.tsx`)
//! - Full AI Autonomous Training (`GoalWizard` + `GoalPanel`, matching `goal-wizard.tsx` & `goal-panel.tsx`).

use crate::state::WorkbenchApp;
use esur_platform::dialogs::{FileFilter, pick_open_file};
use esur_training::ManualStep;
use esur_ui::{
    components::{BadgeTone, ButtonVariant, badge, button, card, empty_state, loading_state},
    icons::Icon,
    theme::{c, radius, spx as px},
};
use gpui::{Context, FontWeight, IntoElement, ParentElement, Styled, div, prelude::*};

pub fn render_train_manual(app: &WorkbenchApp, cx: &mut Context<WorkbenchApp>) -> impl IntoElement {
    let t = app.tokens();
    let st = &app.manual_train;

    let mut stepper = div().flex().flex_wrap().gap(px(6.0));
    for step in ManualStep::ALL {
        let current = st.step == step;
        let done = step.number() < st.step.number();
        let stale = st.is_step_stale(step);
        stepper = stepper.child(
            div()
                .id(("mstep", step.number()))
                .cursor_pointer()
                .px(px(10.0))
                .py(px(7.0))
                .rounded(px(radius::MD))
                .border_1()
                .border_color(c(if current { t.brand } else { t.line }))
                .bg(c(if current {
                    t.brand_pale
                } else if stale {
                    t.warn_surface
                } else {
                    t.surface
                }))
                .flex()
                .items_center()
                .gap(px(6.0))
                .text_size(px(12.5))
                .font_weight(if current {
                    FontWeight::BOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_color(c(if current { t.brand } else { t.ink }))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.manual_train.step = step;
                    cx.notify();
                }))
                .child(format!("{}. {}", step.number(), step.label_zh()))
                .when(done && !stale, |el| {
                    el.child(badge("已完成", BadgeTone::Teal, t))
                })
                .when(stale, |el| el.child(badge("待重跑", BadgeTone::Warm, t))),
        );
    }

    let step_card = match st.step {
        ManualStep::Import => card(t)
            .child(
                div()
                    .text_size(px(15.0))
                    .font_weight(FontWeight::BOLD)
                    .child("步驟 1／6 · 匯入訓練資料"),
            )
            .child(div().text_size(px(12.5)).text_color(c(t.muted)).child(
                st.source_path
                    .as_deref()
                    .map(|p| format!("已匯入：{p}（{} 列 × {} 欄）", st.row_count, st.columns.len()))
                    .unwrap_or_else(|| {
                        "選擇本機人工訓練 CSV／Excel（例：examples/esur_synthetic_training_4000.csv）。"
                            .into()
                    }),
            ))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(6.0))
                    .child(div().text_size(px(12.0)).text_color(c(t.muted)).child("編碼："))
                    .children(
                        [("auto", "自動"), ("utf-8-sig", "UTF-8"), ("cp950", "Big5"), ("latin-1", "Latin-1")]
                            .into_iter()
                            .enumerate()
                            .map(|(i, (code, lbl))| {
                                let active = st.encoding == code;
                                let c_str = code.to_owned();
                                button(
                                    ("mt-enc", i),
                                    lbl,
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
                                    this.manual_train.encoding = c_str.clone();
                                    cx.notify();
                                }))
                            }),
                    )
                    .child(div().text_size(px(12.0)).text_color(c(t.muted)).child("表頭列："))
                    .children([1usize, 2].into_iter().map(|hr| {
                        button(
                            ("mt-hdr", hr),
                            format!("第 {hr} 列"),
                            None,
                            if st.header_row == hr {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            },
                            false,
                            t,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.manual_train.header_row = hr;
                            cx.notify();
                        }))
                    })),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(8.0))
                    .child(
                        button(
                            "mt-pick",
                            "選擇訓練 CSV／Excel",
                            Some(Icon::FolderOpen),
                            ButtonVariant::Primary,
                            app.train_busy,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            if let Some(path) = pick_open_file(
                                "選擇訓練資料檔",
                                &[FileFilter {
                                    label: "訓練表格 (*.csv;*.xlsx)",
                                    pattern: "*.csv;*.xlsx",
                                }],
                            ) {
                                this.run_manual_train_step(ManualStep::Import, Some(path), cx);
                            }
                        })),
                    )
                    .when_some(app.paths.examples_dir.clone(), |el, ex_dir| {
                        let synth_csv = ex_dir.join("esur_synthetic_training_4000.csv");
                        if synth_csv.is_file() {
                            el.child(
                                button(
                                    "mt-load-synth",
                                    "載入人工訓練範例 (4,000 筆)",
                                    Some(Icon::Flask),
                                    ButtonVariant::Secondary,
                                    app.train_busy,
                                    t,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.run_manual_train_step(
                                        ManualStep::Import,
                                        Some(synth_csv.clone()),
                                        cx,
                                    );
                                })),
                            )
                        } else {
                            el
                        }
                    }),
            ),

        ManualStep::Clean => card(t)
            .child(
                div()
                    .text_size(px(15.0))
                    .font_weight(FontWeight::BOLD)
                    .child("步驟 2／6 · 資料清洗與欄位角色"),
            )
            .child(div().text_size(px(12.5)).text_color(c(t.muted)).child(format!(
                "標籤欄：{}（正類 {} ／ 負類 {}） · 病患分組欄：{} · 清洗模式：{}",
                st.label_col, st.positive_value, st.negative_value, st.group_col, st.clean_mode
            )))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(8.0))
                    .child(
                        button(
                            "mt-clean-prep",
                            "清洗模式：標準整理表 (prepared)",
                            None,
                            if st.clean_mode == "prepared" {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            },
                            false,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.manual_train.clean_mode = "prepared".into();
                            this.manual_train.mark_upstream_changed(ManualStep::Clean);
                            cx.notify();
                        })),
                    )
                    .child(
                        button(
                            "mt-clean-er",
                            "清洗模式：急診原始欄位 (emergency)",
                            None,
                            if st.clean_mode == "emergency" {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            },
                            false,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.manual_train.clean_mode = "emergency".into();
                            this.manual_train.mark_upstream_changed(ManualStep::Clean);
                            cx.notify();
                        })),
                    )
                    .child(
                        button(
                            "mt-clean-run",
                            "執行資料清洗並進入前處理",
                            Some(Icon::Play),
                            ButtonVariant::Primary,
                            app.train_busy || st.source_path.is_none(),
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.run_manual_train_step(ManualStep::Clean, None, cx);
                        })),
                    ),
            )
            .when_some(st.clean_retained, |el, ret| {
                el.child(badge(
                    format!(
                        "清洗保留 {ret} 筆 · 隔離 {} 筆",
                        st.clean_quarantined.unwrap_or(0)
                    ),
                    BadgeTone::Teal,
                    t,
                ))
            }),

        ManualStep::Preprocess => {
            let mut type_rows = div().flex().flex_wrap().gap(px(6.0));
            for (idx, col) in st.candidate_features.iter().take(18).enumerate() {
                let cur_t = st
                    .feature_types
                    .get(col)
                    .map(String::as_str)
                    .unwrap_or("auto");
                let col_c = col.clone();
                let next_t = match cur_t {
                    "auto" => "numeric",
                    "numeric" => "categorical",
                    _ => "auto",
                };
                type_rows = type_rows.child(
                    div()
                        .id(("mt-ftype", idx))
                        .cursor_pointer()
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(radius::SM))
                        .bg(c(if cur_t == "auto" { t.subtle } else { t.brand_pale }))
                        .border_1()
                        .border_color(c(if cur_t == "auto" { t.line } else { t.brand }))
                        .text_size(px(11.5))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.manual_train
                                .feature_types
                                .insert(col_c.clone(), next_t.to_owned());
                            this.manual_train.mark_upstream_changed(ManualStep::Preprocess);
                            cx.notify();
                        }))
                        .child(format!("{col}: {cur_t}")),
                );
            }
            card(t)
                .child(
                    div()
                        .text_size(px(15.0))
                        .font_weight(FontWeight::BOLD)
                        .child("步驟 3／6 · 資料前處理（缺值策略與欄位型態）"),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(8.0))
                        .child(
                            button(
                                "mt-miss-native",
                                "缺值處理：CatBoost 原生保留缺失（建議）",
                                None,
                                if st.missing_strategy == "native" {
                                    ButtonVariant::Primary
                                } else {
                                    ButtonVariant::Secondary
                                },
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.manual_train.missing_strategy = "native".into();
                                cx.notify();
                            })),
                        )
                        .child(
                            button(
                                "mt-miss-median",
                                "缺值處理：中位數補值 (median)",
                                None,
                                if st.missing_strategy == "median" {
                                    ButtonVariant::Primary
                                } else {
                                    ButtonVariant::Secondary
                                },
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.manual_train.missing_strategy = "median".into();
                                cx.notify();
                            })),
                        ),
                )
                .child(
                    div()
                        .text_size(px(12.0))
                        .text_color(c(t.muted))
                        .child("點選欄位標籤可覆寫推論型態（auto → numeric → categorical）："),
                )
                .child(type_rows)
                .child(
                    button(
                        "mt-prep-next",
                        "套用前處理並前往資料拆分",
                        Some(Icon::ArrowRight),
                        ButtonVariant::Primary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.run_manual_train_step(ManualStep::Preprocess, None, cx);
                    })),
                )
        }

        ManualStep::Split => card(t)
            .child(
                div()
                    .text_size(px(15.0))
                    .font_weight(FontWeight::BOLD)
                    .child("步驟 4／6 · 病患分組隔離拆分"),
            )
            .child(div().text_size(px(12.5)).text_color(c(t.muted)).child(format!(
                "Holdout 比例：{:.0}% · 隨機種子 {}（確保同一病患僅出現在 Dev 或 Holdout 單側，杜絕洩漏）",
                st.holdout_ratio * 100.0,
                st.split_seed
            )))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(6.0))
                    .children([0.15f64, 0.20, 0.25, 0.30].into_iter().enumerate().map(|(i, r)| {
                        button(
                            ("mt-ratio", i),
                            format!("{:.0}%", r * 100.0),
                            None,
                            if (st.holdout_ratio - r).abs() < 1e-4 {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            },
                            false,
                            t,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.manual_train.holdout_ratio = r;
                            this.manual_train.mark_upstream_changed(ManualStep::Split);
                            cx.notify();
                        }))
                    }))
                    .child(
                        button(
                            "mt-split-run",
                            "執行病患群組拆分",
                            Some(Icon::Play),
                            ButtonVariant::Primary,
                            app.train_busy,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.run_manual_train_step(ManualStep::Split, None, cx);
                        })),
                    ),
            )
            .when_some(st.dev_rows, |el, dev| {
                el.child(badge(
                    format!(
                        "Dev {dev} 筆 · Holdout {} 筆 · 病患重疊 {} 人",
                        st.holdout_rows.unwrap_or(0),
                        st.group_overlap.unwrap_or(0)
                    ),
                    BadgeTone::Teal,
                    t,
                ))
            }),

        ManualStep::Features => {
            let q = st.feature_search.trim().to_lowercase();
            let cands = if st.candidate_features.is_empty() {
                st.columns
                    .iter()
                    .filter(|c| **c != st.label_col && **c != st.group_col)
                    .cloned()
                    .collect::<Vec<_>>()
            } else {
                st.candidate_features.clone()
            };
            let mut f_grid = div().flex().flex_wrap().gap(px(5.0));
            for (i, feat) in cands
                .iter()
                .filter(|f| q.is_empty() || f.to_lowercase().contains(&q))
                .take(48)
                .enumerate()
            {
                let chosen = st.selected_features.contains(feat);
                let fname = feat.clone();
                f_grid = f_grid.child(
                    div()
                        .id(("mt-feat", i))
                        .cursor_pointer()
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(px(radius::SM))
                        .bg(c(if chosen { t.brand_pale } else { t.subtle }))
                        .border_1()
                        .border_color(c(if chosen { t.brand } else { t.line }))
                        .text_size(px(11.5))
                        .text_color(c(if chosen { t.brand } else { t.muted }))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if let Some(pos) = this
                                .manual_train
                                .selected_features
                                .iter()
                                .position(|x| x == &fname)
                            {
                                this.manual_train.selected_features.remove(pos);
                            } else {
                                this.manual_train.selected_features.push(fname.clone());
                            }
                            cx.notify();
                        }))
                        .child(format!("{} {feat}", if chosen { "✓" } else { "+" })),
                );
            }
            let all_cands = cands.clone();
            card(t)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(15.0))
                                .font_weight(FontWeight::BOLD)
                                .child(format!(
                                    "步驟 5／6 · 特徵選取（已選 {}／{} 欄）",
                                    st.selected_features.len(),
                                    cands.len()
                                )),
                        )
                        .child(div().w(px(220.0)).child(app.manual_feat_search_input.clone())),
                )
                .child(
                    div()
                        .flex()
                        .gap(px(6.0))
                        .child(
                            button("mt-feat-all", "全選特徵", None, ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.manual_train.selected_features = all_cands.clone();
                                    cx.notify();
                                })),
                        )
                        .child(
                            button("mt-feat-none", "清除選取", None, ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.manual_train.selected_features.clear();
                                    cx.notify();
                                })),
                        )
                        .child(
                            button("mt-feat-next", "前往訓練模型", Some(Icon::ArrowRight), ButtonVariant::Primary, false, t)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.run_manual_train_step(ManualStep::Features, None, cx);
                                })),
                        ),
                )
                .child(f_grid)
        }

        ManualStep::Train => card(t)
            .child(
                div()
                    .text_size(px(15.0))
                    .font_weight(FontWeight::BOLD)
                    .child("步驟 6／6 · 訓練 CatBoost 模型與儲存"),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.0))
                    .text_size(px(12.5))
                    .child(format!(
                        "迭代次數：{} · 樹深：{} · 學習率：{:.3} · 類別權重：{:.1} · 門檻：{}",
                        st.iterations,
                        st.depth,
                        st.learning_rate,
                        st.class_weight,
                        if st.optimize_threshold {
                            "OOF 自動最佳化".into()
                        } else {
                            format!("固定 {:.2}", st.fixed_threshold)
                        }
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(6.0))
                    .children([40u32, 120, 180, 300].into_iter().map(|it| {
                        button(
                            ("mt-iter", it as usize),
                            format!("{it} 樹"),
                            None,
                            if st.iterations == it {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            },
                            false,
                            t,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.manual_train.iterations = it;
                            cx.notify();
                        }))
                    }))
                    .children([4u32, 6, 8].into_iter().map(|d| {
                        button(
                            ("mt-depth", d as usize),
                            format!("深度 {d}"),
                            None,
                            if st.depth == d {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::Secondary
                            },
                            false,
                            t,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.manual_train.depth = d;
                            cx.notify();
                        }))
                    }))
                    .child(
                        button(
                            "mt-run-train",
                            if app.train_busy { "訓練執行中…" } else { "開始訓練模型" },
                            Some(Icon::Play),
                            ButtonVariant::Primary,
                            app.train_busy || st.source_path.is_none(),
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.run_manual_train_step(ManualStep::Train, None, cx);
                        })),
                    )
                    .when(app.train_busy, |el| {
                        el.child(
                            button(
                                "mt-cancel-train",
                                "取消訓練",
                                Some(Icon::Square),
                                ButtonVariant::Danger,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.cancel_manual_training(cx);
                            })),
                        )
                    }),
            )
            .when(st.train_f1.is_some(), |el| {
                el.child(
                    div()
                        .p(px(10.0))
                        .rounded(px(radius::SM))
                        .bg(c(t.brand_pale))
                        .border_1()
                        .border_color(c(t.line))
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(div().text_size(px(13.0)).font_weight(FontWeight::BOLD).child(format!(
                            "獨立 Holdout 指標：F1 = {:.4} · AP = {} · Precision = {} · Recall = {} · 門檻 = {}",
                            st.train_f1.unwrap_or(0.0),
                            st.train_ap.map(|x| format!("{x:.4}")).unwrap_or_else(|| "—".into()),
                            st.train_precision.map(|x| format!("{x:.4}")).unwrap_or_else(|| "—".into()),
                            st.train_recall.map(|x| format!("{x:.4}")).unwrap_or_else(|| "—".into()),
                            st.train_threshold.map(|x| format!("{x:.4}")).unwrap_or_else(|| "—".into()),
                        )))
                        .when(st.train_tp.is_some(), |e2| {
                            e2.child(div().text_size(px(12.0)).text_color(c(t.muted)).child(format!(
                                "混淆矩陣：TP={} · FP={} · FN={} · TN={}",
                                st.train_tp.unwrap_or(0),
                                st.train_fp.unwrap_or(0),
                                st.train_fn.unwrap_or(0),
                                st.train_tn.unwrap_or(0),
                            )))
                        })
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .child(div().w(px(240.0)).child(app.manual_model_name_input.clone()))
                                .child(
                                    button(
                                        "mt-save-model",
                                        "儲存並啟用模型",
                                        Some(Icon::Check),
                                        ButtonVariant::Primary,
                                        app.train_busy,
                                        t,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.save_manual_trained_model(cx);
                                    })),
                                ),
                        ),
                )
            }),
    };

    div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .child(
            div()
                .text_size(px(25.0))
                .font_weight(FontWeight::BOLD)
                .child("手動訓練"),
        )
        .child(stepper)
        .when(app.train_busy, |el| {
            el.child(loading_state("背景 Python Worker 正在執行訓練管線…", t))
        })
        .when_some(app.train_log.clone(), |el, log| {
            el.child(div().text_size(px(12.5)).text_color(c(t.brand)).child(log))
        })
        .child(step_card)
}

pub fn render_train_ai(app: &WorkbenchApp, cx: &mut Context<WorkbenchApp>) -> impl IntoElement {
    let t = app.tokens();
    let wiz = &app.autonomous_wizard;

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
                    .child("AI 自主訓練"),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .child(
                        button(
                            "ai-new-goal",
                            if wiz.open {
                                "收合建立精靈"
                            } else {
                                "新建自主訓練目標"
                            },
                            Some(Icon::Plus),
                            ButtonVariant::Primary,
                            false,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.autonomous_wizard.open = !this.autonomous_wizard.open;
                            cx.notify();
                        })),
                    )
                    .child(
                        button(
                            "ai-refresh-goals",
                            "重新整理目標狀態",
                            Some(Icon::Refresh),
                            ButtonVariant::Secondary,
                            false,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.refresh_autonomous_goals(cx);
                        })),
                    ),
            ),
    );

    if app.train_busy {
        page = page.child(loading_state("背景正在驗證或啟動 AI 自主訓練排程…", t));
    }

    // Electron `GoalWizard`
    if wiz.open {
        page = page.child(
            card(t)
                .child(
                    div()
                        .text_size(px(15.0))
                        .font_weight(FontWeight::BOLD)
                        .child("建立 AI 自主訓練目標（小預算隔離驗證）"),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .w(px(240.0))
                                .child(app.auto_project_title_input.clone()),
                        )
                        .child(
                            button(
                                "wiz-pick-file",
                                "選擇訓練 CSV／Excel",
                                Some(Icon::FolderOpen),
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Some(p) = pick_open_file(
                                    "選擇自主訓練資料檔",
                                    &[FileFilter {
                                        label: "訓練表格 (*.csv;*.xlsx)",
                                        pattern: "*.csv;*.xlsx",
                                    }],
                                ) {
                                    this.autonomous_wizard.source_path =
                                        Some(p.to_string_lossy().into_owned());
                                    this.autonomous_wizard.prepared_draft_id = None;
                                    cx.notify();
                                }
                            })),
                        )
                        .when_some(app.paths.examples_dir.clone(), |el, ex_dir| {
                            let synth = ex_dir.join("esur_synthetic_training_4000.csv");
                            if synth.is_file() {
                                el.child(
                                    button(
                                        "wiz-synth",
                                        "使用人工 4,000 筆範例",
                                        Some(Icon::Flask),
                                        ButtonVariant::Secondary,
                                        false,
                                        t,
                                    )
                                    .on_click(cx.listener(
                                        move |this, _, _, cx| {
                                            this.autonomous_wizard.source_path =
                                                Some(synth.to_string_lossy().into_owned());
                                            this.autonomous_wizard.prepared_draft_id = None;
                                            cx.notify();
                                        },
                                    )),
                                )
                            } else {
                                el
                            }
                        }),
                )
                .when_some(wiz.source_path.clone(), |el, sp| {
                    el.child(
                        div()
                            .text_size(px(12.0))
                            .text_color(c(t.muted))
                            .child(format!("資料檔：{sp}")),
                    )
                })
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .text_size(px(12.0))
                                .text_color(c(t.muted))
                                .child("規劃模式："),
                        )
                        .child(
                            button(
                                "wiz-local",
                                "本機離線規劃 (local)",
                                None,
                                if wiz.planner_mode == "local" {
                                    ButtonVariant::Primary
                                } else {
                                    ButtonVariant::Secondary
                                },
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.autonomous_wizard.planner_mode = "local".into();
                                cx.notify();
                            })),
                        )
                        .child(
                            div()
                                .text_size(px(12.0))
                                .text_color(c(t.muted))
                                .child("最佳化目標："),
                        )
                        .child(
                            button(
                                "wiz-obj-f1",
                                "最大化 F1",
                                None,
                                if wiz.objective == "f1" {
                                    ButtonVariant::Primary
                                } else {
                                    ButtonVariant::Secondary
                                },
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.autonomous_wizard.objective = "f1".into();
                                cx.notify();
                            })),
                        )
                        .child(
                            button(
                                "wiz-obj-rec",
                                "最大化 Recall",
                                None,
                                if wiz.objective == "recall" {
                                    ButtonVariant::Primary
                                } else {
                                    ButtonVariant::Secondary
                                },
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.autonomous_wizard.objective = "recall".into();
                                cx.notify();
                            })),
                        )
                        .child(
                            div()
                                .text_size(px(12.0))
                                .text_color(c(t.muted))
                                .child(format!(
                                    "預算：最多 {} 候選 · {} 分鐘",
                                    wiz.max_candidates, wiz.max_minutes
                                )),
                        ),
                )
                .when_some(wiz.prepared_summary.clone(), |el, sum| {
                    el.child(
                        div()
                            .px(px(10.0))
                            .py(px(6.0))
                            .rounded(px(radius::SM))
                            .bg(c(t.brand_pale))
                            .text_size(px(12.0))
                            .text_color(c(t.brand))
                            .child(sum),
                    )
                })
                .child(
                    div()
                        .flex()
                        .gap(px(8.0))
                        .child(
                            button(
                                "wiz-prepare",
                                "檢查資料與分折",
                                Some(Icon::ShieldCheck),
                                ButtonVariant::Secondary,
                                app.train_busy || wiz.source_path.is_none(),
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.prepare_autonomous_wizard(cx);
                            })),
                        )
                        .child(
                            button(
                                "wiz-start",
                                "確認並開始訓練",
                                Some(Icon::Play),
                                ButtonVariant::Primary,
                                app.train_busy || wiz.prepared_draft_id.is_none(),
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.start_autonomous_goal(cx);
                            })),
                        ),
                ),
        );
    }

    // Electron `GoalPanel`
    if app.autonomous_goals.is_empty() {
        page = page.child(empty_state(
            Icon::Sparkles,
            "尚未建立 AI 自主訓練目標",
            "點擊右上角「新建自主訓練目標」，選擇人工訓練資料並設定候選預算即可於本機執行自主實驗。",
            t,
        ));
    } else {
        for (gi, g) in app.autonomous_goals.iter().enumerate() {
            let gid_p = g.id.clone();
            let gid_r = g.id.clone();
            let gid_c = g.id.clone();
            let is_running = g.status == "running";
            let is_paused = g.status == "paused";
            let mut gcard = card(t)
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
                                .items_center()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .text_size(px(15.0))
                                        .font_weight(FontWeight::BOLD)
                                        .child(g.title.clone()),
                                )
                                .child(badge(
                                    g.status_label.clone(),
                                    if g.status == "complete" {
                                        BadgeTone::Teal
                                    } else if is_running {
                                        BadgeTone::Brand
                                    } else {
                                        BadgeTone::Neutral
                                    },
                                    t,
                                ))
                                .child(badge(
                                    format!("{} / {}", g.mode, g.objective),
                                    BadgeTone::Neutral,
                                    t,
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(6.0))
                                .when(is_running, |el| {
                                    el.child(
                                        button(
                                            ("g-pause", gi),
                                            "暫停目標",
                                            None,
                                            ButtonVariant::Secondary,
                                            false,
                                            t,
                                        )
                                        .on_click(
                                            cx.listener(move |this, _, _, cx| {
                                                this.change_autonomous_goal(
                                                    gid_p.clone(),
                                                    "pause",
                                                    cx,
                                                );
                                            }),
                                        ),
                                    )
                                })
                                .when(is_paused, |el| {
                                    el.child(
                                        button(
                                            ("g-resume", gi),
                                            "續跑目標",
                                            Some(Icon::Play),
                                            ButtonVariant::Primary,
                                            false,
                                            t,
                                        )
                                        .on_click(
                                            cx.listener(move |this, _, _, cx| {
                                                this.change_autonomous_goal(
                                                    gid_r.clone(),
                                                    "resume",
                                                    cx,
                                                );
                                            }),
                                        ),
                                    )
                                })
                                .when(is_running || is_paused, |el| {
                                    el.child(
                                        button(
                                            ("g-cancel", gi),
                                            "取消目標",
                                            Some(Icon::Square),
                                            ButtonVariant::Danger,
                                            false,
                                            t,
                                        )
                                        .on_click(
                                            cx.listener(move |this, _, _, cx| {
                                                this.change_autonomous_goal(
                                                    gid_c.clone(),
                                                    "cancel",
                                                    cx,
                                                );
                                            }),
                                        ),
                                    )
                                }),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(14.0))
                        .text_size(px(12.5))
                        .text_color(c(t.muted))
                        .child(format!("輪次：{}/{}", g.rounds_completed, g.max_rounds))
                        .child(format!(
                            "最佳 OOF F1：{}",
                            g.best_f1
                                .map(|x| format!("{x:.4}"))
                                .unwrap_or_else(|| "—".into())
                        ))
                        .child(format!(
                            "Holdout F1：{}",
                            g.holdout_f1
                                .map(|x| format!("{x:.4}"))
                                .unwrap_or_else(|| "—".into())
                        ))
                        .child(format!("更新：{}", g.updated_at)),
                );

            if !g.candidates.is_empty() {
                let mut c_list = div().flex().flex_col().gap(px(3.0));
                for cand in g.candidates.iter().take(8) {
                    c_list = c_list.child(
                        div()
                            .px(px(8.0))
                            .py(px(4.0))
                            .rounded(px(radius::SM))
                            .bg(c(t.subtle))
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(11.5))
                            .child(format!("{} · {}", cand.name, cand.model_family))
                            .child(format!(
                                "OOF F1 {} · AP {} · {}",
                                cand.oof_f1
                                    .map(|x| format!("{x:.4}"))
                                    .unwrap_or_else(|| "—".into()),
                                cand.oof_ap
                                    .map(|x| format!("{x:.4}"))
                                    .unwrap_or_else(|| "—".into()),
                                cand.status
                            )),
                    );
                }
                gcard = gcard.child(c_list);
            }
            page = page.child(gcard);
        }
    }

    page
}
