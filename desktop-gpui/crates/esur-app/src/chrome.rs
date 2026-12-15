//! 1:1 Electron-faithful Application Chrome:
//! - 36px clean Top Menu Bar (`檔案 編輯 檢視 說明`, zero engineering badges)
//! - 192px Electron Left Sidebar (exact nav tree, conditional `目前資料`, `操作助理`, `對話紀錄` + search/rename/delete, `設定`)
//! - 29px clean Status Bar inside Workspace Frame (no PID/DPI/version telemetry clutter)
//! - Complete Modal suite (R4 Structure, .esurmodel Preflight, Unsaved Changes Guard, Delete Confirmations, About)

use crate::state::{ActiveModal, WorkbenchApp};
use esur_core::{ThemeMode, WorkspacePage};
use esur_flow::{R4StructureSpec, render_r4_structure_diagram};
use esur_ui::{
    components::{ButtonVariant, button, icon_button},
    icons::{Icon, icon_svg},
    overlays::{confirm_dialog_footer, context_menu_item, modal_close_button, modal_shell},
    theme::{c, radius, spx as px},
};
use gpui::{AnyElement, Context, FontWeight, IntoElement, ParentElement, Styled, div, prelude::*};

pub fn render_menu_bar(
    app: &WorkbenchApp,
    maximized: bool,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let t = app.tokens();
    let open = app.open_menu;
    let menus: [(&'static str, &'static str); 4] = [
        ("file", "檔案"),
        ("edit", "編輯"),
        ("view", "檢視"),
        ("help", "說明"),
    ];

    let mut bar = div()
        .h(px(36.0))
        .w_full()
        .flex_none()
        .pl(px(12.0))
        .flex()
        .items_center()
        .relative();

    let mut left = div().flex().items_center().gap(px(2.0));
    for (idx, (id, label)) in menus.into_iter().enumerate() {
        let active = open == Some(id);
        left = left.child(
            div()
                .id(("menu-btn", idx))
                .cursor_pointer()
                .px(px(8.0))
                .py(px(4.0))
                .rounded(px(radius::SM))
                .when(active, |s| s.bg(c(t.hover)))
                .hover(move |s| s.bg(c(t.hover)))
                .text_size(px(13.0))
                .font_weight(FontWeight::NORMAL)
                .text_color(c(if active { t.ink } else { t.muted }))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.open_menu = if this.open_menu == Some(id) {
                        None
                    } else {
                        Some(id)
                    };
                    cx.notify();
                }))
                .child(label),
        );
    }

    bar = bar.child(left);
    // Native hit tests keep menus clickable and send Close through WM_CLOSE.
    #[cfg(windows)]
    {
        use gpui::WindowControlArea as Area;
        bar = bar.child(div().flex_1().h_full().window_control_area(Area::Drag));
        let zoom_icon = if maximized { "\u{e923}" } else { "\u{e922}" };
        for (area, glyph, close) in [
            (Area::Min, "\u{e921}", false),
            (Area::Max, zoom_icon, false),
            (Area::Close, "\u{e8bb}", true),
        ] {
            bar = bar.child(
                div()
                    .w(px(46.0))
                    .h_full()
                    .flex_none()
                    .flex()
                    .items_center()
                    .justify_center()
                    .font_family("Segoe MDL2 Assets")
                    .text_size(px(10.0))
                    .text_color(c(t.ink))
                    .hover(move |s| {
                        if close {
                            s.bg(c(0xc42b1c)).text_color(c(0xffffff))
                        } else {
                            s.bg(c(t.ink).opacity(0.09))
                        }
                    })
                    .window_control_area(area)
                    .child(glyph),
            );
        }
    }

    bar
}

/// Top-level overlay for the active menu bar dropdown (`檔案` / `編輯` / `檢視` / `說明`).
/// Rendered on the root shell AFTER `row_body` so it always paints and hit-tests strictly
/// above the Sidebar, AI Assistant, and Workspace panels, with click-away dismissal.
pub fn render_menu_popup(app: &WorkbenchApp, cx: &mut Context<WorkbenchApp>) -> Option<AnyElement> {
    let menu_id = app.open_menu?;
    let t = app.tokens();

    let mut popup = div()
        .id("top-menu-popup")
        .occlude()
        .absolute()
        .left(px(match menu_id {
            "file" => 12.0,
            "edit" => 54.0,
            "view" => 96.0,
            _ => 138.0,
        }))
        .top(px(0.0))
        .w(px(276.0))
        .p(px(6.0))
        .rounded(px(radius::MD))
        .bg(c(t.surface))
        .border_1()
        .border_color(c(t.line))
        .shadow_lg()
        .flex()
        .flex_col()
        .gap(px(2.0));

    match menu_id {
        "file" => {
            popup = popup
                .child(
                    context_menu_item(
                        "m-open",
                        "開啟資料或文件... (Ctrl+O)",
                        Some(Icon::FolderOpen),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.pick_and_import_data_file(cx);
                    })),
                )
                .child(
                    context_menu_item("m-sample", "載入人工範例欄位", Some(Icon::Flask), false, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.open_menu = None;
                            this.navigate(WorkspacePage::Predict, cx);
                            this.fill_demo_manual_sample(cx);
                        })),
                )
                .child(
                    context_menu_item(
                        "m-import-model",
                        "匯入模型 (.esurmodel)...",
                        Some(Icon::Upload),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.start_esurmodel_import(None, cx);
                    })),
                )
                .child(
                    context_menu_item(
                        "m-save-ds",
                        "另存目前資料集 (Ctrl+S)",
                        Some(Icon::Download),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        let _ = this.save_dataset_as_csv(cx);
                    })),
                )
                .child(
                    context_menu_item(
                        "m-open-flow",
                        "開啟流程文件 (.esurflow.json)...",
                        Some(Icon::FolderOpen),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.navigate(WorkspacePage::ModelsFlow, cx);
                        this.pick_and_open_flow_document(cx);
                    })),
                )
                .child(
                    context_menu_item("m-save-flow", "儲存流程文件", Some(Icon::Check), false, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.open_menu = None;
                            let _ = this.save_flow_document(false, cx);
                        })),
                )
                .child(
                    context_menu_item(
                        "m-save-flow-as",
                        "另存流程文件...",
                        Some(Icon::Download),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        let _ = this.save_flow_document(true, cx);
                    })),
                )
                .child(
                    context_menu_item("m-close-ds", "關閉目前資料集", Some(Icon::X), false, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.open_menu = None;
                            this.request_close_dataset(cx);
                        })),
                )
                .child(
                    context_menu_item(
                        "m-exit-app",
                        "離開程式 (Alt+F4 / Ctrl+Q)",
                        Some(Icon::X),
                        true,
                        t,
                    )
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.open_menu = None;
                        this.request_application_exit(window, cx);
                    })),
                );
        }
        "edit" => {
            popup = popup
                .child(
                    context_menu_item("m-undo", "復原 (Ctrl+Z)", Some(Icon::Undo), false, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.open_menu = None;
                            if this.page == WorkspacePage::ModelsFlow {
                                this.flow_canvas.update(cx, |fc, cx| {
                                    if fc.draft.undo() {
                                        fc.mark_dirty_and_emit(cx);
                                    }
                                });
                            } else {
                                this.undo_dataset_edit(cx);
                            }
                        })),
                )
                .child(
                    context_menu_item("m-redo", "重做 (Ctrl+Y)", Some(Icon::Redo), false, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.open_menu = None;
                            if this.page == WorkspacePage::ModelsFlow {
                                this.flow_canvas.update(cx, |fc, cx| {
                                    if fc.draft.redo() {
                                        fc.mark_dirty_and_emit(cx);
                                    }
                                });
                            } else {
                                this.redo_dataset_edit(cx);
                            }
                        })),
                )
                .child(
                    context_menu_item(
                        "m-release-model",
                        "釋放模型快取（保留資料）",
                        Some(Icon::Eraser),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.release_model_cache(cx);
                    })),
                )
                .child(
                    context_menu_item(
                        "m-reset-ws",
                        "重設工作區...",
                        Some(Icon::RotateCcw),
                        true,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.request_reset_workspace(cx);
                    })),
                );
        }
        "view" => {
            popup = popup
                .child(
                    context_menu_item(
                        "m-v-pred",
                        "模型預測 (Ctrl+1)",
                        Some(Icon::Activity),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.navigate(WorkspacePage::Predict, cx);
                    })),
                )
                .child(
                    context_menu_item(
                        "m-v-train",
                        "訓練方案 (Ctrl+2)",
                        Some(Icon::Sliders),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.navigate(WorkspacePage::TrainManual, cx);
                    })),
                )
                .child(
                    context_menu_item(
                        "m-v-models",
                        "模型總覽 (Ctrl+3)",
                        Some(Icon::BarChart),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.navigate(WorkspacePage::ModelsInstalled, cx);
                    })),
                )
                .child(
                    context_menu_item(
                        "m-toggle-asst",
                        "顯示或收合 AI 助理 (Ctrl+B)",
                        Some(Icon::MessageSquare),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.settings.assistant_open = !this.settings.assistant_open;
                        this.save_settings();
                        cx.notify();
                    })),
                )
                .child(
                    context_menu_item(
                        "m-toggle-prev",
                        "顯示或收合右側資料預覽",
                        Some(Icon::PanelRight),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.settings.preview_open = !this.settings.preview_open;
                        this.save_settings();
                        cx.notify();
                    })),
                )
                .child(
                    context_menu_item(
                        "m-sys-theme",
                        "外觀：跟隨系統",
                        Some(Icon::Sparkles),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_menu = None;
                        this.settings.theme = ThemeMode::System;
                        this.sync_theme_to_children(cx);
                        this.save_settings();
                        cx.notify();
                    })),
                )
                .child(
                    context_menu_item("m-light", "外觀：淺色模式", Some(Icon::Sparkles), false, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.open_menu = None;
                            this.settings.theme = ThemeMode::Light;
                            this.sync_theme_to_children(cx);
                            this.save_settings();
                            cx.notify();
                        })),
                )
                .child(
                    context_menu_item("m-dark", "外觀：暗色模式", Some(Icon::Sparkles), false, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.open_menu = None;
                            this.settings.theme = ThemeMode::Dark;
                            this.sync_theme_to_children(cx);
                            this.save_settings();
                            cx.notify();
                        })),
                )
                .child(
                    context_menu_item("m-zoom-in", "放大介面 (Ctrl++)", Some(Icon::Plus), false, t)
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.open_menu = None;
                            let next = (this.settings.ui_zoom_percent + 10).min(150);
                            this.set_ui_zoom(next, window, cx);
                        })),
                )
                .child(
                    context_menu_item(
                        "m-zoom-out",
                        "縮小介面 (Ctrl+-)",
                        Some(Icon::Minus),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.open_menu = None;
                        let next = this.settings.ui_zoom_percent.saturating_sub(10).max(80);
                        this.set_ui_zoom(next, window, cx);
                    })),
                )
                .child(
                    context_menu_item(
                        "m-zoom-reset",
                        format!("重設縮放 100%（目前 {}%）", app.settings.ui_zoom_percent),
                        Some(Icon::RotateCcw),
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.open_menu = None;
                        this.set_ui_zoom(100, window, cx);
                    })),
                );
        }
        _ => {
            popup = popup.child(
                context_menu_item(
                    "m-about",
                    "關於 ESUR 工作台",
                    Some(Icon::ShieldCheck),
                    false,
                    t,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.open_menu = None;
                    this.active_modal = Some(ActiveModal::About);
                    cx.notify();
                })),
            );
        }
    }

    // Sibling transparent click-away layer (below 36px menu bar) + elevated popup.
    // Being siblings guarantees clicks inside `popup` never bubble into the backdrop
    // and never dismiss items before `on_click` fires.
    Some(
        div()
            .id("top-menu-layer")
            .absolute()
            .top(px(34.0))
            .left_0()
            .right_0()
            .bottom_0()
            .child(
                div()
                    .id("top-menu-backdrop")
                    .absolute()
                    .top(px(2.0))
                    .left_0()
                    .right_0()
                    .bottom_0()
                    .on_mouse_down(
                        gpui::MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.open_menu = None;
                            cx.notify();
                        }),
                    ),
            )
            .child(popup)
            .into_any_element(),
    )
}

pub fn render_sidebar(
    app: &WorkbenchApp,
    width: f32,
    compact: bool,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let t = app.tokens();
    let pad_x = if compact { 8.0 } else { 12.0 };

    let nav_parent = |id: &'static str,
                      label: &'static str,
                      icon: Icon,
                      current: bool,
                      chevron: Option<bool>| {
        let mut el = div()
            .id(id)
            .tab_stop(true)
            .cursor_pointer()
            .w_full()
            .h(px(33.0))
            .px(px(10.0))
            .rounded(px(radius::SM))
            .when(current, |s| s.bg(c(t.brand_pale)))
            .hover(move |s| s.bg(c(if current { t.brand_pale } else { t.hover })))
            .flex()
            .items_center()
            .gap(px(8.0))
            .text_size(px(13.5))
            .font_weight(if current {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::MEDIUM
            })
            .text_color(c(if current { t.brand } else { t.ink }))
            .child(icon_svg(
                icon,
                16.0,
                c(if current { t.brand } else { t.muted }),
            ))
            .child(div().flex_1().overflow_hidden().child(label));
        if let Some(exp) = chevron {
            el = el.child(icon_svg(
                if exp {
                    Icon::ChevronDown
                } else {
                    Icon::ChevronRight
                },
                13.0,
                c(t.muted),
            ));
        }
        el
    };

    let nav_child = |id: &'static str, label: &'static str, page: WorkspacePage, active: bool| {
        div()
            .id(id)
            .tab_stop(true)
            .cursor_pointer()
            .w_full()
            .h(px(30.0))
            .pl(px(32.0))
            .pr(px(10.0))
            .rounded(px(radius::SM))
            .when(active, |s| s.bg(c(t.brand_pale)))
            .hover(move |s| s.bg(c(if active { t.brand_pale } else { t.hover })))
            .flex()
            .items_center()
            .text_size(px(13.0))
            .font_weight(if active {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::NORMAL
            })
            .text_color(c(if active { t.brand } else { t.muted }))
            .on_click(cx.listener(move |this, _, _, cx| this.navigate(page, cx)))
            .child(label)
    };

    let mut side = div()
        .w(px(width))
        .h_full()
        .flex_shrink_0()
        .px(px(pad_x))
        .pt(px(8.0))
        .pb(px(4.0))
        .flex()
        .flex_col()
        .gap(px(3.0))
        // Electron Brand Mark (`ESUR`)
        .child(
            div()
                .px(px(8.0))
                .py(px(6.0))
                .mb(px(4.0))
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(icon_svg(Icon::Activity, 20.0, c(t.brand)))
                .child(
                    div()
                        .text_size(px(17.0))
                        .font_weight(FontWeight::BOLD)
                        .text_color(c(t.ink))
                        .child("ESUR"),
                ),
        )
        // Exact Electron Primary Navigation Tree: 模型預測 -> 訓練方案 -> 模型總覽
        .child(
            nav_parent(
                "nav-predict",
                "模型預測",
                Icon::Activity,
                app.page == WorkspacePage::Predict,
                None,
            )
            .on_click(cx.listener(|this, _, _, cx| this.navigate(WorkspacePage::Predict, cx))),
        )
        .child(
            nav_parent(
                "nav-train",
                "訓練方案",
                Icon::Sliders,
                matches!(
                    app.page,
                    WorkspacePage::TrainManual | WorkspacePage::TrainAi
                ),
                Some(app.train_nav_expanded),
            )
            .on_click(cx.listener(|this, _, _, cx| {
                this.train_nav_expanded = !this.train_nav_expanded;
                cx.notify();
            })),
        );

    if app.train_nav_expanded {
        side = side
            .child(nav_child(
                "nav-train-manual",
                "手動訓練",
                WorkspacePage::TrainManual,
                app.page == WorkspacePage::TrainManual,
            ))
            .child(nav_child(
                "nav-train-ai",
                "AI 自主訓練",
                WorkspacePage::TrainAi,
                app.page == WorkspacePage::TrainAi,
            ));
    }

    side = side.child(
        nav_parent(
            "nav-models",
            "模型總覽",
            Icon::BarChart,
            matches!(
                app.page,
                WorkspacePage::ModelsRank
                    | WorkspacePage::ModelsInstalled
                    | WorkspacePage::ModelsFlow
                    | WorkspacePage::ModelsThresholds
            ),
            Some(app.models_nav_expanded),
        )
        .on_click(cx.listener(|this, _, _, cx| {
            this.models_nav_expanded = !this.models_nav_expanded;
            cx.notify();
        })),
    );

    if app.models_nav_expanded {
        side = side
            .child(nav_child(
                "nav-models-rank",
                "指標排行",
                WorkspacePage::ModelsRank,
                app.page == WorkspacePage::ModelsRank,
            ))
            .child(nav_child(
                "nav-models-installed",
                "本機模型",
                WorkspacePage::ModelsInstalled,
                app.page == WorkspacePage::ModelsInstalled,
            ))
            .child(nav_child(
                "nav-models-flow",
                "流程編輯器",
                WorkspacePage::ModelsFlow,
                app.page == WorkspacePage::ModelsFlow,
            ))
            .child(nav_child(
                "nav-models-thresholds",
                "門檻最佳化",
                WorkspacePage::ModelsThresholds,
                app.page == WorkspacePage::ModelsThresholds,
            ));
    }

    // Conditional `目前資料` entry (matches Electron sidebar!)
    if let Some(ds) = &app.dataset {
        let dirty = ds.is_dirty();
        side = side.child(
            div()
                .mt(px(4.0))
                .px(px(8.0))
                .py(px(6.0))
                .rounded(px(radius::SM))
                .bg(c(t.surface))
                .border_1()
                .border_color(c(if dirty { t.gold } else { t.line }))
                .flex()
                .flex_col()
                .gap(px(3.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(11.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(c(t.muted))
                        .child("目前資料")
                        .when(dirty, |el| {
                            el.child(div().text_color(c(t.gold)).child("● 未儲存"))
                        }),
                )
                .child(
                    div()
                        .text_size(px(11.5))
                        .text_color(c(t.ink))
                        .overflow_hidden()
                        .child(format!("{}（{} 列）", ds.source.label, ds.row_count())),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .text_size(px(11.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(
                            div()
                                .id("sidebar-toggle-preview")
                                .cursor_pointer()
                                .text_color(c(t.brand))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.settings.preview_open = !this.settings.preview_open;
                                    this.save_settings();
                                    cx.notify();
                                }))
                                .child(if app.settings.preview_open {
                                    "收合預覽"
                                } else {
                                    "右側預覽"
                                }),
                        )
                        .child(
                            div()
                                .id("sidebar-open-full-data")
                                .cursor_pointer()
                                .text_color(c(t.muted))
                                .hover(move |s| s.text_color(c(t.ink)))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.navigate(WorkspacePage::Data, cx);
                                }))
                                .child("展開檢視"),
                        ),
                ),
        );
    }

    // Divider + `操作助理` toggle
    side = side.child(
        div()
            .mt(px(8.0))
            .pt(px(8.0))
            .border_t_1()
            .border_color(c(t.line))
            .child(
                nav_parent(
                    "nav-assistant-toggle",
                    "操作助理",
                    Icon::MessageSquare,
                    app.settings.assistant_open,
                    None,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.settings.assistant_open = !this.settings.assistant_open;
                    this.save_settings();
                    cx.notify();
                })),
            ),
    );

    // Divider + `對話紀錄` section (matches Electron `conversations.tsx` 1:1!)
    let filtered_threads = app.assistant_store.filtered_threads(&app.conv_search_query);
    let mut conv_list = div()
        .id("sidebar-conv-scroll")
        .flex_1()
        .min_h(px(60.0))
        .overflow_y_scroll()
        .flex()
        .flex_col()
        .gap(px(2.0));

    for (idx, th) in filtered_threads.into_iter().enumerate() {
        let tid = th.id.clone();
        let title = th.title.clone();
        let active = tid == app.assistant_store.active_id;
        let is_renaming = app.renaming_thread_id.as_deref() == Some(tid.as_str());

        if is_renaming {
            conv_list = conv_list.child(
                div()
                    .w_full()
                    .py(px(2.0))
                    .child(app.rename_thread_input.clone()),
            );
        } else {
            let tid_click = tid.clone();
            let tid_ren = tid.clone();
            let title_ren = title.clone();
            let tid_del = tid.clone();
            let title_del = title.clone();
            conv_list = conv_list.child(
                div()
                    .id(("sb-conv", idx))
                    .cursor_pointer()
                    .w_full()
                    .px(px(8.0))
                    .py(px(5.0))
                    .rounded(px(radius::SM))
                    .when(active, |s| s.bg(c(t.brand_pale)))
                    .hover(move |s| s.bg(c(if active { t.brand_pale } else { t.hover })))
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.assistant_store.active_id = tid_click.clone();
                        this.settings.assistant_open = true;
                        let draft = this
                            .assistant_store
                            .active_thread()
                            .map(|t| t.draft_text.clone())
                            .unwrap_or_default();
                        this.assistant_input
                            .update(cx, |i, cx| i.set_text(draft, cx));
                        let _ = this.assistant_store.save(&this.assistant_store_path);
                        cx.notify();
                    }))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .text_size(px(12.5))
                            .font_weight(if active {
                                FontWeight::SEMIBOLD
                            } else {
                                FontWeight::NORMAL
                            })
                            .text_color(c(if active { t.brand } else { t.ink }))
                            .child(title),
                    )
                    .when(active, |el| {
                        el.child(
                            div()
                                .id(("sb-conv-ren", idx))
                                .p(px(2.0))
                                .rounded(px(4.0))
                                .hover(move |s| s.bg(c(t.hover)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.start_rename_thread(
                                        tid_ren.clone(),
                                        title_ren.clone(),
                                        cx,
                                    );
                                }))
                                .child(icon_svg(Icon::Pencil, 12.0, c(t.muted))),
                        )
                        .child(
                            div()
                                .id(("sb-conv-del", idx))
                                .p(px(2.0))
                                .rounded(px(4.0))
                                .hover(move |s| s.bg(c(t.warn_surface)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.request_delete_thread(
                                        tid_del.clone(),
                                        title_del.clone(),
                                        cx,
                                    );
                                }))
                                .child(icon_svg(Icon::Trash, 12.0, c(t.muted))),
                        )
                    }),
            );
        }
    }

    side = side
        .child(
            div()
                .mt(px(6.0))
                .pt(px(8.0))
                .border_t_1()
                .border_color(c(t.line))
                .flex_1()
                .min_h(px(100.0))
                .flex()
                .flex_col()
                .gap(px(6.0))
                .child(
                    div()
                        .px(px(6.0))
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(11.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(c(t.muted))
                                .child("對話紀錄"),
                        )
                        .child(
                            icon_button("sb-new-conv", Icon::Plus, false, false, t).on_click(
                                cx.listener(|this, _, _, cx| {
                                    this.assistant_store.create_thread("新的對話");
                                    this.settings.assistant_open = true;
                                    let _ = this.assistant_store.save(&this.assistant_store_path);
                                    cx.notify();
                                }),
                            ),
                        ),
                )
                .child(app.conv_search_input.clone())
                .child(conv_list),
        )
        // Bottom pinned `設定`
        .child(
            div()
                .pt(px(6.0))
                .border_t_1()
                .border_color(c(t.line))
                .child(
                    nav_parent(
                        "nav-settings",
                        "設定",
                        Icon::Settings,
                        app.page == WorkspacePage::Settings,
                        None,
                    )
                    .on_click(
                        cx.listener(|this, _, _, cx| this.navigate(WorkspacePage::Settings, cx)),
                    ),
                ),
        );

    side
}

/// 29px Electron-faithful Status Bar inside `workspace-frame`.
/// Clean user-facing indicators ONLY (engineering PID/DPI/build details live in Settings -> System Info).
pub fn render_status_bar(app: &WorkbenchApp, _cx: &mut Context<WorkbenchApp>) -> impl IntoElement {
    let t = app.tokens();
    let busy = app.predict_busy || app.batch_busy || app.train_busy || app.busy_message.is_some();
    let dot_col = if busy {
        t.gold
    } else if app.diagnostics.python_available {
        t.active_dot
    } else {
        t.idle_dot
    };

    let r4_progress = if app.cancelling_worker {
        Some("正在取消並釋放推論資源…".to_owned())
    } else if app.prediction_worker_busy() {
        app.worker.r4_progress()
    } else {
        None
    };
    let py_label = if let Some(progress) = r4_progress {
        progress
    } else if let Some(msg) = &app.busy_message {
        msg.clone()
    } else if app.diagnostics.python_available {
        "本機 Python 就緒".to_owned()
    } else {
        "本機 Python 未就緒".to_owned()
    };

    let active_model = app.active_model();
    let model_name = active_model
        .map(|m| m.name.clone())
        .unwrap_or_else(|| "未選用模型".into());

    let right_label = if let Some(ds) = &app.dataset {
        if ds.is_dirty() {
            format!("未儲存修改（{} 格）", ds.edited_cell_count())
        } else if ds.source.kind.is_synthetic() {
            "人工示範資料".into()
        } else {
            "本機研究工作區".into()
        }
    } else if active_model.is_some_and(|m| m.demo) {
        "課程研究展示".into()
    } else {
        "本機離線模式".into()
    };

    let mut bar = div()
        .h(px(29.0))
        .w_full()
        .flex_shrink_0()
        .px(px(10.0))
        .bg(c(t.subtle))
        .border_t_1()
        .border_color(c(t.line))
        .flex()
        .items_center()
        .gap(px(11.0))
        .text_size(px(11.0))
        .text_color(c(t.muted))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(div().w(px(7.0)).h(px(7.0)).rounded(px(4.0)).bg(c(dot_col)))
                .child(py_label),
        )
        .child(model_name);

    if let Some(ds) = &app.dataset {
        bar = bar.child(format!("{} · {} 筆", ds.source.label, ds.row_count()));
    }

    bar.child(div().ml_auto().child(right_label))
}

/// Compact, non-obstructing, clickable-to-dismiss toast stack (capped to 2 simultaneous items).
pub fn render_toast_stack(app: &WorkbenchApp, cx: &mut Context<WorkbenchApp>) -> impl IntoElement {
    let t = app.tokens();
    let mut stack = div()
        .absolute()
        .right(px(14.0))
        .bottom(px(36.0))
        .w(px(290.0))
        .flex()
        .flex_col()
        .gap(px(6.0));

    for item in app.toasts.iter().rev().take(2) {
        let tid = item.id;
        let (accent, bg, icon) = match item.level {
            esur_core::ToastLevel::Success => (t.teal, t.surface, Icon::CheckCircle),
            esur_core::ToastLevel::Warning => (t.gold, t.warn_surface, Icon::AlertTriangle),
            esur_core::ToastLevel::Error => (t.warm, t.warn_surface, Icon::AlertTriangle),
            esur_core::ToastLevel::Info => (t.brand, t.surface, Icon::Sparkles),
        };
        stack = stack.child(
            div()
                .id(("toast-card", tid as usize))
                .w_full()
                .px(px(10.0))
                .py(px(7.0))
                .rounded(px(radius::SM))
                .bg(c(bg))
                .border_1()
                .border_color(c(t.line))
                .border_l_2()
                .border_color(c(accent))
                .flex()
                .items_start()
                .gap(px(7.0))
                .child(icon_svg(icon, 14.0, c(accent)))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(px(1.0))
                        .child(
                            div()
                                .text_size(px(12.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(c(t.ink))
                                .child(item.title.clone()),
                        )
                        .when(!item.detail.is_empty(), |el| {
                            el.child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(c(t.muted))
                                    .child(item.detail.clone()),
                            )
                        }),
                )
                .child(
                    div()
                        .id(("toast-close", tid as usize))
                        .cursor_pointer()
                        .px(px(4.0))
                        .text_size(px(12.0))
                        .text_color(c(t.muted))
                        .hover(move |s| s.text_color(c(t.ink)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.dismiss_toast(tid, cx);
                        }))
                        .child("×"),
                ),
        );
    }
    stack
}

pub fn render_active_modal(
    app: &WorkbenchApp,
    cx: &mut Context<WorkbenchApp>,
) -> Option<AnyElement> {
    let modal = app.active_modal.as_ref()?;
    let t = app.tokens();

    let close_btn = modal_close_button("modal-close-btn", t)
        .on_click(cx.listener(|this, _, _, cx| {
            if matches!(this.active_modal, Some(ActiveModal::ShutdownGuard { .. })) {
                this.cancel_shutdown_prompt(cx);
            } else {
                this.active_modal = None;
                cx.notify();
            }
        }))
        .into_any_element();

    match modal {
        ActiveModal::R4Structure { model, prediction } => {
            let body = if let Some(spec) = R4StructureSpec::from_model(model) {
                div()
                    .id("r4-modal-scroll")
                    .max_h(px(590.0))
                    .overflow_y_scroll()
                    .pr(px(4.0))
                    .child(render_r4_structure_diagram(&spec, prediction.as_ref(), t))
                    .into_any_element()
            } else {
                esur_ui::components::empty_state(
                    Icon::Network,
                    "此模型尚無可用的推論結構圖",
                    "僅 R4-A1-Optimized 與視覺化流程模型提供多階段分流結構檢視。",
                    t,
                )
                .into_any_element()
            };
            Some(
                modal_shell(
                    if prediction.is_some() {
                        format!("本次推論路徑 · {}", model.name)
                    } else {
                        format!("推論結構 · {}", model.name)
                    },
                    Some(
                        if prediction.is_some() {
                            "✓ 標示本次經過的步驟與實際分數".into()
                        } else {
                            "依模型套件顯示分流規則與分類門檻（開啟結構圖不載入權重、不觸發推論）".into()
                        },
                    ),
                    920.0,
                    close_btn,
                    body,
                    None,
                    t,
                )
                .into_any_element(),
            )
        }
        ActiveModal::ArchivePreflight {
            file_path,
            report,
            backend_token,
            matches_info,
        } => {
            let mut body = div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .text_size(px(12.5))
                .child(
                    div()
                        .p(px(10.0))
                        .rounded(px(radius::SM))
                        .bg(c(t.brand_pale))
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .text_color(c(t.brand))
                        .child(icon_svg(Icon::ShieldCheck, 16.0, c(t.brand)))
                        .child("已通過靜態安全預檢：零路徑穿越、零不受信任腳本、SHA-256 完整性驗證一致。"),
                )
                .child(format!(
                    "套件檔案：{}（壓縮 {:.1} KB ／ 解包 {:.1} KB · 共 {} 檔）",
                    report.filename,
                    report.archive_bytes as f64 / 1024.0,
                    report.unpacked_bytes as f64 / 1024.0,
                    report.file_count
                ))
                .child(
                    div()
                        .text_size(px(11.0))
                        .text_color(c(t.muted))
                        .child(format!("來源路徑：{}", file_path.display())),
                )
                .child(format!(
                    "模型名稱：{} · 版本 {} · 引擎 {}（{} / 介面 v{}）",
                    report.name,
                    report.version,
                    report.engine,
                    report.bundle_format,
                    report.interface_version
                ))
                .child(format!(
                    "預測目標：{} · 輸入特徵 {} 欄 · 執行環境 {} · GPU 需求 {} · 上下文需求 {}",
                    if report.target_name.is_empty() {
                        "—"
                    } else {
                        &report.target_name
                    },
                    report.feature_count,
                    report.runtime_id,
                    if report.gpu_required { "是" } else { "否" },
                    if report.context_required {
                        "是（匯入後需另行綁定）"
                    } else {
                        "否"
                    }
                ))
                .child(format!("套件 SHA-256：{}", report.archive_sha256));

            if !report.thresholds.is_empty() {
                let th_str = report
                    .thresholds
                    .iter()
                    .map(|(k, v)| format!("{k}={v:.6}"))
                    .collect::<Vec<_>>()
                    .join(" · ");
                body = body.child(format!("預設門檻：{th_str}"));
            }
            for m in matches_info {
                body = body.child(div().text_color(c(t.gold)).child(format!("比對提示：{m}")));
            }
            for w in &report.warnings {
                body = body.child(div().text_color(c(t.warm)).child(format!("注意：{w}")));
            }

            let is_exact_dup = matches_info.iter().any(|m| m.contains("完全相同"));
            let tok = backend_token.clone();
            let footer = confirm_dialog_footer(
                button("arch-cancel", "取消", None, ButtonVariant::Secondary, false, t)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.active_modal = None;
                        cx.notify();
                    }))
                    .into_any_element(),
                button(
                    "arch-confirm",
                    if is_exact_dup {
                        "重複套件已停用"
                    } else {
                        "確認匯入"
                    },
                    Some(Icon::Check),
                    ButtonVariant::Primary,
                    is_exact_dup || tok.is_none(),
                    t,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(tk) = tok.clone() {
                        this.confirm_esurmodel_import(tk, cx);
                    }
                }))
                .into_any_element(),
            )
            .into_any_element();

            Some(
                modal_shell(
                    "模型匯入預檢 (.esurmodel)",
                    Some("匯入前完整驗證結構、雜湊與相容性，失敗不留下半完成模型".into()),
                    720.0,
                    close_btn,
                    body.into_any_element(),
                    Some(footer),
                    t,
                )
                .into_any_element(),
            )
        }
        ActiveModal::ConfirmDeleteModel {
            model_id,
            model_name,
        } => {
            let mid = model_id.clone();
            let footer = confirm_dialog_footer(
                button("del-cancel", "取消", None, ButtonVariant::Secondary, false, t)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.active_modal = None;
                        cx.notify();
                    }))
                    .into_any_element(),
                button(
                    "del-confirm",
                    "確認刪除本機模型",
                    Some(Icon::Trash),
                    ButtonVariant::Danger,
                    false,
                    t,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.delete_model_confirmed(mid.clone(), cx);
                }))
                .into_any_element(),
            )
            .into_any_element();
            Some(
                modal_shell(
                    "確認刪除本機模型",
                    None,
                    480.0,
                    close_btn,
                    div()
                        .text_size(px(13.0))
                        .child(format!(
                            "確定要從工作區移除「{model_name}」（ID: {model_id}）嗎？此動作無法復原。"
                        ))
                        .into_any_element(),
                    Some(footer),
                    t,
                )
                .into_any_element(),
            )
        }
        ActiveModal::ConfirmDeleteThread { thread_id, title } => {
            let tid = thread_id.clone();
            let footer = confirm_dialog_footer(
                button("del-th-cancel", "取消", None, ButtonVariant::Secondary, false, t)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.active_modal = None;
                        cx.notify();
                    }))
                    .into_any_element(),
                button(
                    "del-th-confirm",
                    "刪除對話",
                    Some(Icon::Trash),
                    ButtonVariant::Danger,
                    false,
                    t,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.delete_thread_confirmed(tid.clone(), cx);
                }))
                .into_any_element(),
            )
            .into_any_element();
            Some(
                modal_shell(
                    "確認刪除對話紀錄",
                    None,
                    440.0,
                    close_btn,
                    div()
                        .text_size(px(13.0))
                        .child(format!("確定要刪除對話「{title}」嗎？刪除後無法復原。"))
                        .into_any_element(),
                    Some(footer),
                    t,
                )
                .into_any_element(),
            )
        }
        ActiveModal::ConfirmAssistantCommand { command } => {
            let cmd = command.clone();
            let footer = confirm_dialog_footer(
                button("asst-cancel", "拒絕執行", None, ButtonVariant::Secondary, false, t)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.active_modal = None;
                        cx.notify();
                    }))
                    .into_any_element(),
                button("asst-confirm", "允許執行", Some(Icon::Check), ButtonVariant::Primary, false, t)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.execute_assistant_command(cmd.clone(), cx);
                    }))
                    .into_any_element(),
            )
            .into_any_element();
            Some(
                modal_shell(
                    "確認操作助理指令",
                    Some("所有狀態變更操作均須使用者明確授權".into()),
                    480.0,
                    close_btn,
                    div()
                        .text_size(px(13.0))
                        .child(format!("操作助理請求執行：{}", command.description_zh()))
                        .into_any_element(),
                    Some(footer),
                    t,
                )
                .into_any_element(),
            )
        }
        ActiveModal::UnsavedChanges {
            action,
            summary,
            can_save_dataset,
            can_save_flow,
        } => {
            let act_discard = action.clone();
            let act_save_ds = action.clone();
            let act_save_fl = action.clone();

            let mut footer = div()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_end()
                .gap(px(8.0))
                .child(
                    button("unsaved-cancel", "取消", None, ButtonVariant::Secondary, false, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.active_modal = None;
                            cx.notify();
                        })),
                )
                .child(
                    button(
                        "unsaved-discard",
                        "放棄變更並繼續",
                        Some(Icon::Trash),
                        ButtonVariant::Danger,
                        false,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.execute_protected_action(act_discard.clone(), cx);
                    })),
                );

            if *can_save_dataset && *can_save_flow {
                let act_save_both = action.clone();
                footer = footer.child(
                    button(
                        "unsaved-save-both",
                        "全部儲存並繼續",
                        Some(Icon::Check),
                        ButtonVariant::Primary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.save_dataset_as_csv(cx) && this.save_flow_document(false, cx) {
                            this.execute_protected_action(act_save_both.clone(), cx);
                        }
                    })),
                );
            } else if *can_save_dataset {
                footer = footer.child(
                    button(
                        "unsaved-save-ds",
                        "另存資料集並繼續",
                        Some(Icon::Download),
                        ButtonVariant::Primary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.save_dataset_as_csv(cx) {
                            this.execute_protected_action(act_save_ds.clone(), cx);
                        }
                    })),
                );
            } else if *can_save_flow {
                footer = footer.child(
                    button(
                        "unsaved-save-fl",
                        "儲存流程文件並繼續",
                        Some(Icon::Check),
                        ButtonVariant::Primary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.save_flow_document(false, cx) {
                            this.execute_protected_action(act_save_fl.clone(), cx);
                        }
                    })),
                );
            }

            Some(
                modal_shell(
                    format!("尚未儲存的變更 — {}", action.label_zh()),
                    Some("為避免遺失您已編輯的資料或流程文件，請先選擇處理方式".into()),
                    540.0,
                    close_btn,
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .text_size(px(13.0))
                        .child(summary.clone())
                        .child(
                            div()
                                .text_size(px(12.0))
                                .text_color(c(t.muted))
                                .child("注意：已儲存的流程文件會永久保留於工作區「flows/documents」中，不會因重設草稿而刪除。"),
                        )
                        .into_any_element(),
                    Some(footer.into_any_element()),
                    t,
                )
                .into_any_element(),
            )
        }
        ActiveModal::ShutdownGuard {
            dirty_items,
            active_jobs,
            has_dirty_dataset,
            has_dirty_flow,
            save_dataset,
            save_flow,
        } => {
            let sel_ds = *save_dataset;
            let sel_fl = *save_flow;
            let any_save_available = *has_dirty_dataset || *has_dirty_flow;
            let any_selected = (sel_ds && *has_dirty_dataset) || (sel_fl && *has_dirty_flow);

            let mut body = div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .text_size(px(13.0));

            if !dirty_items.is_empty() {
                let mut list = div()
                    .p(px(10.0))
                    .rounded(px(radius::SM))
                    .bg(c(t.subtle))
                    .border_1()
                    .border_color(c(t.line))
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_size(px(12.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(c(t.ink))
                            .child("偵測到以下尚未儲存的工作內容："),
                    );
                for item in dirty_items {
                    list = list.child(
                        div()
                            .text_size(px(12.0))
                            .text_color(c(t.muted))
                            .child(format!("• {item}")),
                    );
                }
                body = body.child(list);
            }

            if !active_jobs.is_empty() {
                let mut jlist = div()
                    .p(px(10.0))
                    .rounded(px(radius::SM))
                    .bg(c(t.warn_surface))
                    .border_1()
                    .border_color(c(t.warn_border))
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_size(px(12.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(c(t.warm))
                            .child("仍有背景作業正在執行中："),
                    );
                for j in active_jobs {
                    jlist = jlist.child(
                        div()
                            .text_size(px(12.0))
                            .text_color(c(t.warm))
                            .child(format!("• {j}")),
                    );
                }
                body = body.child(jlist);
            }

            if any_save_available {
                let mut sel_box = div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_size(px(12.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(c(t.ink))
                            .child("選擇離開前要儲存的項目："),
                    );
                if *has_dirty_dataset {
                    sel_box = sel_box.child(
                        esur_ui::components::toggle_switch(
                            "sd-toggle-ds",
                            "另存修改後的資料集 CSV",
                            sel_ds,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            if let Some(ActiveModal::ShutdownGuard { save_dataset, .. }) =
                                this.active_modal.as_mut()
                            {
                                *save_dataset = !*save_dataset;
                            }
                            cx.notify();
                        })),
                    );
                }
                if *has_dirty_flow {
                    sel_box = sel_box.child(
                        esur_ui::components::toggle_switch(
                            "sd-toggle-fl",
                            "儲存流程編輯器文件 (.esurflow.json)",
                            sel_fl,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            if let Some(ActiveModal::ShutdownGuard { save_flow, .. }) =
                                this.active_modal.as_mut()
                            {
                                *save_flow = !*save_flow;
                            }
                            cx.notify();
                        })),
                    );
                }
                body = body.child(sel_box);
            }

            body = body.child(
                div()
                    .text_size(px(11.5))
                    .text_color(c(t.muted))
                    .child("若選擇「取消離開」，程式、背景工作、資料集與所有編輯內容皆會原封不動保留；若儲存失敗亦會阻止關閉視窗。"),
            );

            let mut footer = div()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_end()
                .gap(px(8.0))
                .child(
                    button("sd-cancel", "取消離開", None, ButtonVariant::Secondary, false, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.cancel_shutdown_prompt(cx);
                        })),
                )
                .child(
                    button(
                        "sd-discard",
                        if !active_jobs.is_empty() && dirty_items.is_empty() {
                            "取消工作並離開"
                        } else {
                            "放棄變更並離開"
                        },
                        Some(Icon::Trash),
                        ButtonVariant::Danger,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.confirm_shutdown_discard_and_exit(window, cx);
                    })),
                );

            if any_save_available {
                let save_label = if *has_dirty_dataset && *has_dirty_flow && sel_ds && sel_fl {
                    "全部儲存並離開"
                } else {
                    "儲存並離開"
                };
                footer = footer.child(
                    button(
                        "sd-save-exit",
                        save_label,
                        Some(Icon::Check),
                        ButtonVariant::Primary,
                        !any_selected,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.confirm_shutdown_save_and_exit(sel_ds, sel_fl, window, cx);
                    })),
                );
            }

            Some(
                modal_shell(
                    "關閉前確認 — 保護未儲存工作",
                    Some("視窗尚未關閉，請選擇儲存、放棄或返回工作台".into()),
                    560.0,
                    close_btn,
                    body.into_any_element(),
                    Some(footer.into_any_element()),
                    t,
                )
                .into_any_element(),
            )
        }
        ActiveModal::ConfirmSaveThreshold {
            model_name,
            baseline,
            current,
        } => {
            let footer = confirm_dialog_footer(
                button("th-save-cancel", "取消", None, ButtonVariant::Secondary, false, t)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.active_modal = None;
                        cx.notify();
                    }))
                    .into_any_element(),
                button(
                    "th-save-confirm",
                    "確認另存新版本",
                    Some(Icon::Check),
                    ButtonVariant::Primary,
                    false,
                    t,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.active_modal = None;
                    this.save_calibrated_model_version(cx);
                }))
                .into_any_element(),
            )
            .into_any_element();
            Some(
                modal_shell(
                    "確認另存門檻校正版本",
                    Some("將建立獨立新版本模型，不覆蓋原正式模型權重與預設門檻".into()),
                    500.0,
                    close_btn,
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .text_size(px(13.0))
                        .child(format!("來源模型：{model_name}"))
                        .child(format!("原始門檻：{baseline:.4} → 新門檻：{current:.4}"))
                        .child(
                            div()
                                .text_size(px(12.0))
                                .text_color(c(t.muted))
                                .child("原始模型版本與權重檔案將保持不變，可隨時切回原版本。"),
                        )
                        .into_any_element(),
                    Some(footer),
                    t,
                )
                .into_any_element(),
            )
        }
        ActiveModal::About => Some(
            modal_shell(
                "關於 ESUR 工作台",
                Some("急診 72 小時內手術風險預測研究工作台".into()),
                500.0,
                close_btn,
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .text_size(px(12.5))
                    .child("版本：0.4.0-rc1（原生桌面候選版 · unsigned RC1）")
                    .child("支援模型：CatBoost K4 / TabPFN / Causilo / R4-A1-Optimized / 視覺化流程模型 (.esurmodel)")
                    .child("資料保護：本機離線優先、嚴格區分開發與正式外折評估資料、保護未儲存變更。")
                    .into_any_element(),
                None,
                t,
            )
            .into_any_element(),
        ),
    }
}
