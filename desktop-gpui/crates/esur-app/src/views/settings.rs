//! Modern 2-Pane Dedicated Settings Experience (ChatGPT / Codex Desktop Style).
//!
//! Layout:
//! - Left dedicated Settings sidebar (~236px, Mica-translucent chrome):
//!   - `← 返回應用程式` back button returning to `last_non_settings_page`
//!   - Live search input (`搜尋`)
//!   - Workspace profile card (`個人檔案`)
//!   - Grouped flat navigation (`應用程式` / `AI 與模型` / `資料與系統`)
//! - Right clean spacious surface canvas (`max-w: 680px` centered):
//!   - Large bold section heading + 1-line subtitle
//!   - Flat horizontal setting rows separated by crisp 1px hairlines (no heavy cards)
//!   - Pill toggle switches, compact segmented selectors, action buttons, and inline editors
//!   - Preserves 100% of ESUR Workbench settings, Credential Manager, WinHTTP testing,
//!     Worker 3-mode tuning, cache release, and collapsible developer diagnostics.

use crate::state::{SettingsTab, WorkbenchApp};
use esur_core::{ComputeDevicePreference, ThemeMode, WorkerPerformanceMode};
use esur_platform::dialogs::open_folder_in_explorer;
use esur_ui::{
    components::{BadgeTone, ButtonVariant, badge, button},
    icons::{Icon, icon_svg},
    theme::{ThemeTokens, c, radius, spx as px},
};
use gpui::{
    AnyElement, Context, FontWeight, IntoElement, ParentElement, SharedString, Styled, div,
    prelude::*,
};

/// Pill toggle switch matching the clean blue/accent toggle style in the reference screenshot.
fn pill_switch(
    id: impl Into<gpui::ElementId>,
    checked: bool,
    t: ThemeTokens,
) -> gpui::Stateful<gpui::Div> {
    let track_bg = if checked {
        if t.dark { 0x1e88ff } else { t.brand }
    } else if t.dark {
        0x3a3a3d
    } else {
        0xd0d5dc
    };
    let thumb_x = if checked { 20.0 } else { 2.0 };
    div()
        .id(id)
        .cursor_pointer()
        .flex_none()
        .w(px(40.0))
        .h(px(22.0))
        .rounded(px(11.0))
        .bg(c(track_bg))
        .relative()
        .child(
            div()
                .absolute()
                .top(px(3.0))
                .left(px(thumb_x))
                .w(px(16.0))
                .h(px(16.0))
                .rounded(px(8.0))
                .bg(c(0xffffff)),
        )
}

/// Compact pill selector button (e.g., `跟隨系統`, `淺色`, `暗色` or `自動`, `僅 CPU`, `優先 GPU`).
fn choice_pill(
    id: impl Into<gpui::ElementId>,
    label: impl Into<SharedString>,
    selected: bool,
    t: ThemeTokens,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .cursor_pointer()
        .h(px(28.0))
        .px(px(11.0))
        .rounded(px(radius::SM))
        .bg(c(if selected {
            if t.dark { 0x2f3136 } else { t.brand_pale }
        } else {
            t.subtle
        }))
        .border_1()
        .border_color(c(if selected { t.brand } else { t.line }))
        .hover(move |s| s.bg(c(t.hover)))
        .flex()
        .items_center()
        .text_size(px(12.0))
        .font_weight(if selected {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::NORMAL
        })
        .text_color(c(if selected {
            if t.dark { t.ink } else { t.brand }
        } else {
            t.muted
        }))
        .whitespace_nowrap()
        .child(label.into())
}

/// Clean flat section header with subtle bottom hairline (matching reference screenshot `權限` / `一般`).
fn section_header(title: &'static str, t: ThemeTokens) -> impl IntoElement {
    div()
        .w_full()
        .pt(px(18.0))
        .pb(px(10.0))
        .border_b_1()
        .border_color(c(t.line))
        .text_size(px(14.5))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(c(t.ink))
        .child(title)
}

/// Clean flat horizontal setting row: left title + muted description, right control widget.
fn setting_row(
    title: impl Into<SharedString>,
    desc: impl Into<SharedString>,
    control: AnyElement,
    t: ThemeTokens,
) -> impl IntoElement {
    div()
        .w_full()
        .py(px(15.0))
        .border_b_1()
        .border_color(c(t.line).opacity(0.55))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(20.0))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(3.0))
                .child(
                    div()
                        .text_size(px(13.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(c(t.ink))
                        .child(title.into()),
                )
                .child(
                    div()
                        .text_size(px(12.0))
                        .text_color(c(t.muted))
                        .child(desc.into()),
                ),
        )
        .child(
            div()
                .flex_none()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(control),
        )
}

struct SettingsNavEntry {
    tab: SettingsTab,
    label: &'static str,
    icon: Icon,
    keywords: &'static str,
}

fn nav_groups() -> [(&'static str, &'static [SettingsNavEntry]); 3] {
    [
        (
            "應用程式",
            &[
                SettingsNavEntry {
                    tab: SettingsTab::General,
                    label: "一般",
                    icon: Icon::Settings,
                    keywords: "一般 權限 離線 安全 助理 啟動 工作區 縮放 general permissions offline",
                },
                SettingsNavEntry {
                    tab: SettingsTab::Appearance,
                    label: "外觀",
                    icon: Icon::Sparkles,
                    keywords: "外觀 主題 深色 暗色 淺色 系統 縮放 欄寬 theme dark light zoom",
                },
                SettingsNavEntry {
                    tab: SettingsTab::Shortcuts,
                    label: "鍵盤快捷鍵",
                    icon: Icon::Sliders,
                    keywords: "鍵盤 快捷鍵 熱鍵 ctrl alt esc shortcuts keybindings",
                },
            ],
        ),
        (
            "AI 與模型",
            &[
                SettingsNavEntry {
                    tab: SettingsTab::Assistant,
                    label: "AI 助理",
                    icon: Icon::MessageSquare,
                    keywords: "ai 助理 對話 離線 安全 白名單 指令 assistant chat",
                },
                SettingsNavEntry {
                    tab: SettingsTab::ModelConnection,
                    label: "模型接入",
                    icon: Icon::Network,
                    keywords: "模型 接入 api key 金鑰 openai ollama nkust iai endpoint url 認證管理員 connection",
                },
                SettingsNavEntry {
                    tab: SettingsTab::TrainingDefaults,
                    label: "訓練預設",
                    icon: Icon::Activity,
                    keywords: "訓練 預設 cpu gpu 裝置 holdout 種子 seed catboost training",
                },
            ],
        ),
        (
            "資料與系統",
            &[
                SettingsNavEntry {
                    tab: SettingsTab::Workspace,
                    label: "資料與工作區",
                    icon: Icon::Database,
                    keywords: "資料 工作區 資料夾 快取 釋放 重設 對話 workspace cache reset folder",
                },
                SettingsNavEntry {
                    tab: SettingsTab::SystemInfo,
                    label: "系統與效能",
                    icon: Icon::ShieldCheck,
                    keywords: "系統 效能 python worker 記憶體 診斷 pid dpi d3d11 版本 system diagnostics",
                },
            ],
        ),
    ]
}

fn tab_header_meta(tab: SettingsTab) -> (&'static str, &'static str) {
    match tab {
        SettingsTab::General => ("一般", "設定應用程式權限安全、工作區路徑與常用偏好設定"),
        SettingsTab::Appearance => ("外觀", "設定深淺色主題、介面縮放比例與預設窗格欄寬"),
        SettingsTab::Shortcuts => ("鍵盤快捷鍵", "檢視 ESUR 工作台常用操作與導覽快捷鍵"),
        SettingsTab::Assistant => (
            "AI 助理",
            "設定單一 AI 操作助理之顯示行為、離線原則與指令權限",
        ),
        SettingsTab::ModelConnection => (
            "模型接入",
            "設定本機或 OpenAI 相容端點、高科 iAI 與 Windows 認證管理員金鑰",
        ),
        SettingsTab::TrainingDefaults => {
            ("訓練預設", "設定運算裝置偏好、資料切分比例與可重現隨機種子")
        }
        SettingsTab::Workspace => (
            "資料與工作區",
            "管理私有工作區目錄、非破壞性記憶體快取釋放與工作區重設",
        ),
        SettingsTab::SystemInfo => (
            "系統與效能",
            "管理 Python Worker 記憶體模式、系統硬體資訊與開發者診斷",
        ),
    }
}

/// Full 2-pane dedicated Settings shell matching the reference screenshot:
/// Left Settings Nav (back button + search + profile + grouped items) | Right centered flat settings pane.
pub fn render_settings_shell(
    app: &WorkbenchApp,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let t = app.tokens();
    let q = app.settings_search_query.trim().to_lowercase();

    // -------------------------------------------------------------------------
    // LEFT SETTINGS SIDEBAR (~236px, Mica-translucent chrome)
    // -------------------------------------------------------------------------
    let mut left_nav = div()
        .id("settings-left-sidebar")
        .w(px(236.0))
        .h_full()
        .flex_none()
        .overflow_y_scroll()
        .px(px(12.0))
        .pt(px(6.0))
        .pb(px(16.0))
        .flex()
        .flex_col()
        .gap(px(10.0));

    // Back to Application button (`← 返回應用程式`)
    left_nav = left_nav.child(
        div()
            .id("settings-back-to-app")
            .cursor_pointer()
            .w_full()
            .h(px(32.0))
            .px(px(8.0))
            .rounded(px(radius::SM))
            .hover(move |s| s.bg(c(t.hover)))
            .flex()
            .items_center()
            .gap(px(8.0))
            .text_size(px(13.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(c(t.ink))
            .on_click(cx.listener(|this, _, _, cx| {
                let target = if this.last_non_settings_page == esur_core::WorkspacePage::Settings {
                    esur_core::WorkspacePage::Predict
                } else {
                    this.last_non_settings_page
                };
                this.settings_search_query.clear();
                this.settings_search_input
                    .update(cx, |i, cx| i.set_text("", cx));
                this.navigate(target, cx);
            }))
            .child(icon_svg(Icon::ArrowLeft, 15.0, c(t.ink)))
            .child("返回應用程式"),
    );

    // Search box (`搜尋`)
    left_nav = left_nav.child(div().w_full().child(app.settings_search_input.clone()));

    // Profile / Workspace identity section (`個人檔案`)
    left_nav = left_nav.child(
        div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .pt(px(4.0))
            .child(
                div()
                    .px(px(8.0))
                    .text_size(px(11.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(c(t.muted))
                    .child("個人檔案"),
            )
            .child(
                div()
                    .w_full()
                    .px(px(8.0))
                    .py(px(6.0))
                    .rounded(px(radius::SM))
                    .flex()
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
                                    .w(px(20.0))
                                    .h(px(20.0))
                                    .rounded(px(10.0))
                                    .bg(c(if t.dark { 0xeab308 } else { t.brand }))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(c(if t.dark { 0x141414 } else { 0xffffff }))
                                    .child("E"),
                            )
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(c(t.ink))
                                    .child("ESUR 工作台"),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(11.0))
                            .text_color(c(t.muted))
                            .child("RC1"),
                    ),
            ),
    );

    // Grouped Navigation Categories
    let mut item_idx = 0usize;
    for (group_title, entries) in nav_groups() {
        let matched_entries: Vec<&SettingsNavEntry> = entries
            .iter()
            .filter(|e| {
                q.is_empty()
                    || e.label.to_lowercase().contains(&q)
                    || e.keywords.to_lowercase().contains(&q)
                    || group_title.to_lowercase().contains(&q)
            })
            .collect();
        if matched_entries.is_empty() {
            continue;
        }
        let mut group_el = div().flex().flex_col().gap(px(2.0)).pt(px(6.0)).child(
            div()
                .px(px(8.0))
                .pb(px(3.0))
                .text_size(px(11.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(c(t.muted))
                .child(group_title),
        );

        for entry in matched_entries {
            let tab = entry.tab;
            let active = app.settings_tab == tab && q.is_empty();
            let row_id = ("settings-nav-item", item_idx);
            item_idx += 1;
            group_el = group_el.child(
                div()
                    .id(row_id)
                    .cursor_pointer()
                    .w_full()
                    .h(px(32.0))
                    .px(px(8.0))
                    .rounded(px(radius::SM))
                    .when(active, |s| s.bg(c(if t.dark { 0x2c2c2f } else { t.hover })))
                    .hover(move |s| s.bg(c(t.hover)))
                    .flex()
                    .items_center()
                    .gap(px(9.0))
                    .text_size(px(13.0))
                    .font_weight(if active {
                        FontWeight::MEDIUM
                    } else {
                        FontWeight::NORMAL
                    })
                    .text_color(c(if active { t.ink } else { t.muted }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.settings_tab = tab;
                        if !this.settings_search_query.is_empty() {
                            this.settings_search_query.clear();
                            this.settings_search_input
                                .update(cx, |i, cx| i.set_text("", cx));
                        }
                        this.refresh_system_diagnostics(cx);
                    }))
                    .child(icon_svg(
                        entry.icon,
                        15.0,
                        c(if active { t.ink } else { t.muted }),
                    ))
                    .child(entry.label),
            );
        }
        left_nav = left_nav.child(group_el);
    }

    // -------------------------------------------------------------------------
    // RIGHT SETTINGS CONTENT SURFACE (centered max-w 680px, flat hairline rows)
    // -------------------------------------------------------------------------
    let content: AnyElement = if !q.is_empty() {
        render_search_results(app, &q, t, cx).into_any_element()
    } else {
        render_settings_tab_content(app, app.settings_tab, t, cx).into_any_element()
    };

    let right_pane = div()
        .flex_1()
        .h_full()
        .min_w_0()
        .rounded(px(10.0))
        .border_1()
        .border_color(c(t.line))
        .bg(c(t.surface))
        .overflow_hidden()
        .flex()
        .flex_col()
        .child(
            div()
                .id("settings-content-scroll")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .child(
                    div()
                        .w_full()
                        .max_w(px(680.0))
                        .mx_auto()
                        .px(px(36.0))
                        .pt(px(32.0))
                        .pb(px(48.0))
                        .child(content),
                ),
        )
        .child(crate::chrome::render_status_bar(app, cx));

    div()
        .flex_1()
        .min_h_0()
        .w_full()
        .flex()
        .flex_row()
        .pr(px(8.0))
        .pb(px(8.0))
        .child(left_nav)
        .child(right_pane)
}

fn render_search_results(
    _app: &WorkbenchApp,
    q: &str,
    t: ThemeTokens,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let mut matches: Vec<(SettingsTab, &'static str, &'static str, Icon)> = Vec::new();
    for (_, entries) in nav_groups() {
        for e in entries {
            let (title, sub) = tab_header_meta(e.tab);
            if e.label.to_lowercase().contains(q)
                || e.keywords.to_lowercase().contains(q)
                || title.to_lowercase().contains(q)
                || sub.to_lowercase().contains(q)
            {
                matches.push((e.tab, title, sub, e.icon));
            }
        }
    }

    let mut col = div()
        .flex()
        .flex_col()
        .gap(px(4.0))
        .child(
            div()
                .text_size(px(26.0))
                .font_weight(FontWeight::BOLD)
                .text_color(c(t.ink))
                .child("搜尋設定"),
        )
        .child(
            div()
                .pb(px(12.0))
                .text_size(px(13.0))
                .text_color(c(t.muted))
                .child(format!("關鍵字「{q}」共找到 {} 個相符分類", matches.len())),
        )
        .child(section_header("相符分類", t));

    if matches.is_empty() {
        col = col.child(
            div()
                .py(px(24.0))
                .text_size(px(13.0))
                .text_color(c(t.muted))
                .child("找不到相符的設定項目，請嘗試其他關鍵字（如：主題、離線、API、快取、Worker、快捷鍵）。"),
        );
    } else {
        for (idx, (tab, title, sub, icon)) in matches.into_iter().enumerate() {
            col = col.child(setting_row(
                title,
                sub,
                button(
                    ("set-search-jump", idx),
                    "前往設定",
                    Some(icon),
                    ButtonVariant::Secondary,
                    false,
                    t,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.settings_tab = tab;
                    this.settings_search_query.clear();
                    this.settings_search_input
                        .update(cx, |i, cx| i.set_text("", cx));
                    this.refresh_system_diagnostics(cx);
                }))
                .into_any_element(),
                t,
            ));
        }
    }
    col
}

fn render_settings_tab_content(
    app: &WorkbenchApp,
    tab: SettingsTab,
    t: ThemeTokens,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let (title, subtitle) = tab_header_meta(tab);
    let mut root = div()
        .w_full()
        .flex()
        .flex_col()
        .child(
            div()
                .text_size(px(26.0))
                .font_weight(FontWeight::BOLD)
                .text_color(c(t.ink))
                .child(title),
        )
        .child(
            div()
                .pt(px(4.0))
                .pb(px(14.0))
                .text_size(px(13.0))
                .text_color(c(t.muted))
                .child(subtitle),
        );

    match tab {
        SettingsTab::General => {
            let ws_path_short = app.paths.workspace_dir.display().to_string();
            root = root
                .child(section_header("權限與安全", t))
                .child(setting_row(
                    "嚴格本機離線安全模式",
                    "預設情況下，ESUR 僅於本機處理資料與推論，禁止任何病患資料、模型權重或工作區檔案傳送至外部服務。",
                    pill_switch("gen-offline-sw", app.settings.offline_mode, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.settings.offline_mode = !this.settings.offline_mode;
                            this.save_settings();
                            cx.notify();
                        }))
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "允許外部模型 API 連線",
                    "當關閉離線模式並開啟此權限時，AI 助理可連線至已設定之 OpenAI 相容端點或高科 iAI；仍絕不自動上傳病患資料。",
                    pill_switch(
                        "gen-cloud-sw",
                        app.settings.model_connection.cloud_allowed,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.settings.model_connection.cloud_allowed =
                            !this.settings.model_connection.cloud_allowed;
                        this.save_settings();
                        cx.notify();
                    }))
                    .into_any_element(),
                    t,
                ))
                .child(section_header("一般", t))
                .child(setting_row(
                    "私人工作區資料夾",
                    "流程文件、設定檔、本機模型與日誌之隔離儲存位置（絕不寫入安裝目錄）。",
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .max_w(px(210.0))
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .text_size(px(11.5))
                                .text_color(c(t.muted))
                                .child(ws_path_short),
                        )
                        .child(
                            button(
                                "gen-open-ws",
                                "開啟",
                                Some(Icon::FolderOpen),
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Err(err) =
                                    open_folder_in_explorer(&this.paths.workspace_dir)
                                {
                                    this.push_toast(
                                        esur_core::ToastLevel::Error,
                                        "無法開啟工作區資料夾",
                                        err.to_string(),
                                    );
                                    cx.notify();
                                }
                            })),
                        )
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "預設展開 AI 助理面板",
                    "於主工作台並排顯示單一 AI 操作助理，跨頁面保留同一對話脈絡。",
                    pill_switch("gen-asst-sw", app.settings.assistant_open, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.settings.assistant_open = !this.settings.assistant_open;
                            this.save_settings();
                            cx.notify();
                        }))
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "外觀主題",
                    "選擇跟隨 Windows 系統外觀、淺色或暗色模式。",
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .child(
                            choice_pill(
                                "gen-th-sys",
                                "跟隨系統",
                                app.settings.theme == ThemeMode::System,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.theme = ThemeMode::System;
                                this.sync_theme_to_children(cx);
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .child(
                            choice_pill(
                                "gen-th-light",
                                "淺色",
                                app.settings.theme == ThemeMode::Light,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.theme = ThemeMode::Light;
                                this.sync_theme_to_children(cx);
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .child(
                            choice_pill(
                                "gen-th-dark",
                                "暗色",
                                app.settings.theme == ThemeMode::Dark,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.theme = ThemeMode::Dark;
                                this.sync_theme_to_children(cx);
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "介面縮放比例",
                    "調整工作台文字與控制項縮放倍率（80% – 150%）。",
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .child(
                            button("gen-z-dn", "−", None, ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    let next =
                                        this.settings.ui_zoom_percent.saturating_sub(10).max(80);
                                    this.set_ui_zoom(next, window, cx);
                                })),
                        )
                        .child(
                            div()
                                .min_w(px(44.0))
                                .text_center()
                                .text_size(px(12.5))
                                .font_weight(FontWeight::MEDIUM)
                                .child(format!("{}%", app.settings.ui_zoom_percent)),
                        )
                        .child(
                            button("gen-z-up", "+", None, ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    let next = (this.settings.ui_zoom_percent + 10).min(150);
                                    this.set_ui_zoom(next, window, cx);
                                })),
                        )
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "還原預設窗格欄寬",
                    "將側邊欄、AI 助理與右側資料預覽寬度重設為原版響應式預設值。",
                    button(
                        "gen-reset-w",
                        "還原欄寬",
                        Some(Icon::RotateCcw),
                        ButtonVariant::Secondary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.reset_pane_widths(cx);
                    }))
                    .into_any_element(),
                    t,
                ));
        }

        SettingsTab::Appearance => {
            root = root
                .child(section_header("主題與視覺風格", t))
                .child(setting_row(
                    "應用程式主題",
                    "切換深色、淺色或跟隨作業系統主題，並即時同步 Windows 11 Mica 背景質感。",
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .child(
                            choice_pill(
                                "th-sys",
                                "跟隨系統",
                                app.settings.theme == ThemeMode::System,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.theme = ThemeMode::System;
                                this.sync_theme_to_children(cx);
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .child(
                            choice_pill(
                                "th-light",
                                "淺色（Light）",
                                app.settings.theme == ThemeMode::Light,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.theme = ThemeMode::Light;
                                this.sync_theme_to_children(cx);
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .child(
                            choice_pill(
                                "th-dark",
                                "暗色（Dark）",
                                app.settings.theme == ThemeMode::Dark,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.theme = ThemeMode::Dark;
                                this.sync_theme_to_children(cx);
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .into_any_element(),
                    t,
                ))
                .child(section_header("版面與縮放", t))
                .child(setting_row(
                    "介面縮放比例",
                    format!(
                        "目前縮放：{}%（支援 80% 至 150%）",
                        app.settings.ui_zoom_percent
                    ),
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            button("zoom-dn", "縮小", None, ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    let next =
                                        this.settings.ui_zoom_percent.saturating_sub(10).max(80);
                                    this.set_ui_zoom(next, window, cx);
                                })),
                        )
                        .child(
                            button(
                                "zoom-100",
                                "重設 100%",
                                None,
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(
                                |this, _, window, cx| {
                                    this.set_ui_zoom(100, window, cx);
                                },
                            )),
                        )
                        .child(
                            button("zoom-up", "放大", None, ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(|this, _, window, cx| {
                                    let next = (this.settings.ui_zoom_percent + 10).min(150);
                                    this.set_ui_zoom(next, window, cx);
                                })),
                        )
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "窗格寬度配置",
                    "可於主工作台拖曳分隔線微調寬度，雙擊分隔線或點此還原原版預設欄寬。",
                    button(
                        "reset-widths",
                        "還原預設欄寬",
                        Some(Icon::RotateCcw),
                        ButtonVariant::Secondary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.reset_pane_widths(cx);
                    }))
                    .into_any_element(),
                    t,
                ));
        }

        SettingsTab::Shortcuts => {
            let bindings: [(&str, &str, &str); 10] = [
                ("開啟資料或文件", "匯入本機 CSV 或 Excel 檔案", "Ctrl + O"),
                ("儲存目前資料集／流程", "將修改原子寫入檔案", "Ctrl + S"),
                ("復原上一步", "於資料表或流程編輯器執行 Undo", "Ctrl + Z"),
                ("重做", "於資料表或流程編輯器執行 Redo", "Ctrl + Y"),
                ("展開／收合 AI 助理", "切換左側單一 AI 助理面板", "Ctrl + B"),
                (
                    "調整介面縮放比例",
                    "即時放大、縮小或重設為 100%",
                    "Ctrl + + / - / 0",
                ),
                ("切換至模型預測", "快速前往單筆／批次預測頁面", "Ctrl + 1"),
                ("切換至訓練方案", "快速前往手動訓練頁面", "Ctrl + 2"),
                ("切換至模型總覽", "快速前往本機模型清單", "Ctrl + 3"),
                (
                    "安全離開應用程式",
                    "觸發未儲存保護檢查後退出",
                    "Alt + F4 / Ctrl + Q",
                ),
            ];
            root = root.child(section_header("全域與工作台快捷鍵", t));
            for (name, desc, keys) in bindings {
                root = root.child(setting_row(
                    name,
                    desc,
                    div()
                        .px(px(9.0))
                        .py(px(4.0))
                        .rounded(px(radius::SM))
                        .bg(c(t.subtle))
                        .border_1()
                        .border_color(c(t.line))
                        .text_size(px(11.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(c(t.ink))
                        .child(keys)
                        .into_any_element(),
                    t,
                ));
            }
        }

        SettingsTab::Assistant => {
            root = root
                .child(section_header("行為與安全原則", t))
                .child(setting_row(
                    "顯示並排 AI 助理面板",
                    "於主工作台開啟統一的單一 AI 操作助理，切換分頁時持續保留對話與草稿。",
                    pill_switch("asst-open-sw", app.settings.assistant_open, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.settings.assistant_open = !this.settings.assistant_open;
                            this.save_settings();
                            cx.notify();
                        }))
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "嚴格本機離線安全模式",
                    "禁止任何病患資料、模型權重或推論內容外傳；僅允許本機導覽與 Loopback 測試。",
                    pill_switch("asst-offline-sw", app.settings.offline_mode, t)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.settings.offline_mode = !this.settings.offline_mode;
                            this.save_settings();
                            cx.notify();
                        }))
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "受限指令白名單保護",
                    "AI 助理僅能透過受控的結構化指令操作介面，任何預測、修改資料或切換模型均需使用者明確確認。",
                    badge("已強制啟用", BadgeTone::Teal, t).into_any_element(),
                    t,
                ));
        }

        SettingsTab::ModelConnection => {
            let prov = app.settings.model_connection.provider.as_str();
            let providers: [(&str, &str, &str); 4] = [
                ("offline", "本機離線", ""),
                ("local", "本機 Ollama", "http://127.0.0.1:11434/v1"),
                ("school", "高科 iAI", "https://iai.nkust.edu.tw/v1"),
                ("custom", "自訂 OpenAI", "http://127.0.0.1:8000/v1"),
            ];
            let mut prov_pills = div().flex().flex_wrap().gap(px(5.0));
            for (idx, (code, lbl, default_url)) in providers.into_iter().enumerate() {
                let code_s = code.to_owned();
                let url_s = default_url.to_owned();
                prov_pills = prov_pills.child(
                    choice_pill(("ai-prov", idx), lbl, prov == code, t).on_click(cx.listener(
                        move |this, _, _, cx| {
                            this.settings.model_connection.provider = code_s.clone();
                            if !url_s.is_empty() {
                                this.settings.model_connection.base_url = url_s.clone();
                                this.ai_base_url_input
                                    .update(cx, |i, cx| i.set_text(url_s.clone(), cx));
                            }
                            let target = esur_platform::credentials::provider_credential_target(
                                &this.settings.model_connection.provider,
                            );
                            this.settings.model_connection.has_api_key =
                                esur_platform::credentials::has_secret(&target);
                            this.save_settings();
                            cx.notify();
                        },
                    )),
                );
            }

            let mut model_chips = div().flex().flex_wrap().gap(px(6.0));
            for (mi, mid) in app.ai_discovered_models.iter().take(12).enumerate() {
                let mid_c = mid.clone();
                model_chips = model_chips.child(
                    choice_pill(
                        ("ai-disc-m", mi),
                        mid.clone(),
                        app.settings.model_connection.model_name == *mid,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.settings.model_connection.model_name = mid_c.clone();
                        this.ai_model_name_input
                            .update(cx, |i, cx| i.set_text(mid_c.clone(), cx));
                        this.save_settings();
                        cx.notify();
                    })),
                );
            }

            root = root
                .child(section_header("模型提供者與連線權限", t))
                .child(setting_row(
                    "模型提供者",
                    "選擇本機離線導覽、Ollama／Loopback、高科 iAI 或自訂 OpenAI 相容端點。",
                    prov_pills.into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "允許連線至非本機端點",
                    "需同時關閉離線模式才生效；系統絕不會自動上傳病患資料或工作區檔案。",
                    pill_switch(
                        "ai-cloud-allowed",
                        app.settings.model_connection.cloud_allowed,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.settings.model_connection.cloud_allowed =
                            !this.settings.model_connection.cloud_allowed;
                        this.save_settings();
                        cx.notify();
                    }))
                    .into_any_element(),
                    t,
                ))
                .child(section_header("端點與安全憑證", t))
                .child(setting_row(
                    "API Base URL",
                    "OpenAI 相容服務之基底網址（例如 http://127.0.0.1:11434/v1）。",
                    div()
                        .w(px(280.0))
                        .child(app.ai_base_url_input.clone())
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "預設文字模型名稱",
                    "送出串流對話請求時使用之模型識別碼。",
                    div()
                        .w(px(280.0))
                        .child(app.ai_model_name_input.clone())
                        .into_any_element(),
                    t,
                ))
                .child(
                    div()
                        .w_full()
                        .py(px(15.0))
                        .border_b_1()
                        .border_color(c(t.line).opacity(0.55))
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(13.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(c(t.ink))
                                        .child("API Key（Windows 認證管理員加密儲存）"),
                                )
                                .child(badge(
                                    if app.settings.model_connection.has_api_key {
                                        "已加密保存"
                                    } else {
                                        "未設定"
                                    },
                                    if app.settings.model_connection.has_api_key {
                                        BadgeTone::Teal
                                    } else {
                                        BadgeTone::Neutral
                                    },
                                    t,
                                )),
                        )
                        .child(
                            div()
                                .text_size(px(12.0))
                                .text_color(c(t.muted))
                                .child("金鑰透過 Windows Credential Manager 安全保存，絕不明文寫入設定檔、截圖或日誌。"),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .items_center()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w(px(240.0))
                                        .child(app.ai_api_key_input.clone()),
                                )
                                .child(
                                    button(
                                        "ai-save-key",
                                        "加密儲存金鑰",
                                        Some(Icon::ShieldCheck),
                                        ButtonVariant::Secondary,
                                        false,
                                        t,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.save_ai_api_key_securely(cx);
                                    })),
                                )
                                .child(
                                    button(
                                        "ai-clear-key",
                                        "清除金鑰",
                                        Some(Icon::Trash),
                                        ButtonVariant::Ghost,
                                        !app.settings.model_connection.has_api_key,
                                        t,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.clear_ai_api_key_securely(cx);
                                    })),
                                ),
                        ),
                )
                .child(
                    div()
                        .pt(px(14.0))
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            button(
                                "ai-save-conn",
                                "儲存連線設定",
                                Some(Icon::Check),
                                ButtonVariant::Primary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.save_ai_connection_settings(cx);
                            })),
                        )
                        .child(
                            button(
                                "ai-test-conn",
                                "測試連線與讀取模型清單",
                                Some(Icon::Activity),
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.test_ai_connection(cx);
                            })),
                        ),
                )
                .when_some(app.ai_connection_status.clone(), |el, st| {
                    el.child(
                        div()
                            .pt(px(10.0))
                            .text_size(px(12.5))
                            .text_color(c(t.brand))
                            .child(st),
                    )
                })
                .when(!app.ai_discovered_models.is_empty(), |el| {
                    el.child(
                        div()
                            .pt(px(10.0))
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(c(t.muted))
                                    .child("偵測到的可用模型（點擊選用）："),
                            )
                            .child(model_chips),
                    )
                });
        }

        SettingsTab::TrainingDefaults => {
            root = root
                .child(section_header("運算裝置", t))
                .child(setting_row(
                    "偏好運算裝置",
                    "設定手動訓練與推論預設使用之硬體裝置；缺少相容 GPU 時將自動安全回退至 CPU。",
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .child(
                            choice_pill(
                                "dev-auto",
                                "自動選擇",
                                app.settings.compute_device == ComputeDevicePreference::Auto,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.compute_device = ComputeDevicePreference::Auto;
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .child(
                            choice_pill(
                                "dev-cpu",
                                "僅 CPU",
                                app.settings.compute_device == ComputeDevicePreference::Cpu,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.compute_device = ComputeDevicePreference::Cpu;
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .child(
                            choice_pill(
                                "dev-gpu",
                                "優先 GPU",
                                app.settings.compute_device == ComputeDevicePreference::Gpu,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.compute_device = ComputeDevicePreference::Gpu;
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .into_any_element(),
                    t,
                ))
                .child(section_header("研究拆分預設", t))
                .child(setting_row(
                    "預設 Holdout 留出比例",
                    "嚴格遵守病患層級群組隔離拆分（groupOverlap = 0），避免同一病患跨集洩漏。",
                    badge(
                        format!("{:.0}%", app.settings.default_holdout_ratio * 100.0),
                        BadgeTone::Neutral,
                        t,
                    )
                    .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "預設隨機種子",
                    "確保資料切分與基準實驗具完整可重現性。",
                    badge(
                        format!("{}", app.settings.default_train_seed),
                        BadgeTone::Neutral,
                        t,
                    )
                    .into_any_element(),
                    t,
                ));
        }

        SettingsTab::Workspace => {
            root = root
                .child(section_header("儲存空間與目錄", t))
                .child(setting_row(
                    "私有工作區目錄",
                    format!("{}", app.paths.workspace_dir.display()),
                    button(
                        "ws-open-dir",
                        "開啟資料夾",
                        Some(Icon::FolderOpen),
                        ButtonVariant::Secondary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        if let Err(err) = open_folder_in_explorer(&this.paths.workspace_dir) {
                            this.push_toast(
                                esur_core::ToastLevel::Error,
                                "無法開啟工作區資料夾",
                                err.to_string(),
                            );
                            cx.notify();
                        }
                    }))
                    .into_any_element(),
                    t,
                ))
                .child(section_header("非破壞性快取回收", t))
                .child(setting_row(
                    "釋放模型快取",
                    "卸載常駐 Python 模型權重並立即回收記憶體；保留所有資料與已儲存流程文件。",
                    button(
                        "ws-rel-model",
                        "釋放模型快取",
                        Some(Icon::Eraser),
                        ButtonVariant::Secondary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| this.release_model_cache(cx)))
                    .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "釋放畫面與衍生資料快取",
                    "清理畫面暫存與查詢索引快取，絕不刪除未儲存之資料修改或流程草稿。",
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            button(
                                "ws-rel-render",
                                "畫面快取",
                                None,
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| this.release_render_cache(cx))),
                        )
                        .child(
                            button(
                                "ws-rel-derived",
                                "衍生快取",
                                None,
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(
                                cx.listener(|this, _, _, cx| this.release_derived_data_cache(cx)),
                            ),
                        )
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "卸載 Python Worker",
                    "優雅結束背景 Python 推論程序，下次推論時自動重新啟動並同步模型。",
                    button(
                        "ws-unload-py",
                        "卸載 Worker",
                        None,
                        ButtonVariant::Secondary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| this.unload_python_worker(cx)))
                    .into_any_element(),
                    t,
                ))
                .child(section_header("重設操作", t))
                .child(setting_row(
                    "重設目前分析結果",
                    "僅清除畫面中之單筆／批次預測與門檻預覽結果，不動已儲存檔案。",
                    button(
                        "ws-reset-analysis",
                        "重設分析...",
                        None,
                        ButtonVariant::Secondary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| this.request_reset_analysis(cx)))
                    .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "重設工作區",
                    "重設工作區狀態；若偵測到未儲存變更，將先彈出保護確認對話框。",
                    button(
                        "ws-reset-all",
                        "重設工作區...",
                        Some(Icon::RotateCcw),
                        ButtonVariant::Danger,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| this.request_reset_workspace(cx)))
                    .into_any_element(),
                    t,
                ));
        }

        SettingsTab::SystemInfo => {
            let d = &app.diagnostics;
            let ws = &app.worker_status;
            root = root
                .child(section_header("Python Worker 資源模式", t))
                .child(setting_row(
                    "常駐記憶體策略",
                    "依電腦記憶體容量選擇低記憶體快速卸載、平衡自動卸載或效能優先保留暖機快取。",
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .child(
                            choice_pill(
                                "wm-low",
                                "低記憶體",
                                app.settings.worker_mode == WorkerPerformanceMode::LowMemory,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.worker_mode = WorkerPerformanceMode::LowMemory;
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .child(
                            choice_pill(
                                "wm-bal",
                                "平衡模式",
                                app.settings.worker_mode == WorkerPerformanceMode::Balanced,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.worker_mode = WorkerPerformanceMode::Balanced;
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .child(
                            choice_pill(
                                "wm-perf",
                                "效能優先",
                                app.settings.worker_mode == WorkerPerformanceMode::Performance,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.worker_mode = WorkerPerformanceMode::Performance;
                                this.save_settings();
                                cx.notify();
                            })),
                        )
                        .into_any_element(),
                    t,
                ))
                .child(section_header("執行環境概覽", t))
                .child(setting_row(
                    "Python 推論核心",
                    format!("邏輯 CPU {} 核心 · 系統記憶體 {} MiB", d.logical_cpus, d.total_ram_mib),
                    badge(
                        if d.python_available {
                            "本機 Python 就緒"
                        } else {
                            "缺少本機 Python"
                        },
                        if d.python_available {
                            BadgeTone::Teal
                        } else {
                            BadgeTone::Warm
                        },
                        t,
                    )
                    .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "本機已註冊模型",
                    "包含內建人工示範模型與使用者匯入之 .esurmodel 套件。",
                    badge(format!("{} 個模型", app.models.len()), BadgeTone::Neutral, t)
                        .into_any_element(),
                    t,
                ))
                .child(setting_row(
                    "Worker 連線健康檢查",
                    format!(
                        "狀態：{} · 請求數 {} · 重啟 {}",
                        ws.state_label, ws.request_count, ws.restart_count
                    ),
                    button(
                        "dev-ping",
                        "執行健康檢查",
                        Some(Icon::Activity),
                        ButtonVariant::Secondary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.run_worker_health_check(cx);
                    }))
                    .into_any_element(),
                    t,
                ))
                .child(
                    div()
                        .pt(px(14.0))
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(
                            div()
                                .id("sys-toggle-dev")
                                .cursor_pointer()
                                .text_size(px(12.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(c(t.brand))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.dev_diagnostics_expanded = !this.dev_diagnostics_expanded;
                                    this.refresh_system_diagnostics(cx);
                                }))
                                .child(if app.dev_diagnostics_expanded {
                                    "▾ 隱藏進階與開發者診斷資訊"
                                } else {
                                    "▸ 進階與開發者診斷資訊（PID、DPI、Direct3D 11、執行檔路徑）"
                                }),
                        )
                        .when(app.dev_diagnostics_expanded, |el| {
                            el.child(
                                div()
                                    .p(px(12.0))
                                    .rounded(px(radius::SM))
                                    .bg(c(t.subtle))
                                    .border_1()
                                    .border_color(c(t.line))
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.0))
                                    .text_size(px(11.5))
                                    .text_color(c(t.muted))
                                    .child(format!(
                                        "介面引擎：Rust + GPUI 0.3.0 原生工作台 · 版本 0.4.0-rc1 · DPI {}% ({} DPI)",
                                        d.dpi_scale_percent, d.system_dpi
                                    ))
                                    .child(format!(
                                        "繪圖後端：D3D11={} · WARP={} · 系統深色={} · 可攜版布局={}",
                                        d.d3d11_dll_present,
                                        d.warp_software_dll_present,
                                        d.system_dark_theme,
                                        d.portable_mode
                                    ))
                                    .child(format!(
                                        "Worker PID={:?} · 閒置 {}s / 逾時 {}s",
                                        ws.pid, ws.idle_seconds, ws.idle_timeout_sec
                                    ))
                                    .child(format!("Python 執行檔：{}", d.python_path))
                                    .child(format!("Worker 腳本：{}", d.worker_script_path)),
                            )
                        }),
                );
        }
    }

    root
}

/// Legacy single-pane entry preserved for backwards compatibility; primary route uses `render_settings_shell`.
pub fn render_settings(app: &WorkbenchApp, cx: &mut Context<WorkbenchApp>) -> impl IntoElement {
    render_settings_tab_content(app, app.settings_tab, app.tokens(), cx)
}
