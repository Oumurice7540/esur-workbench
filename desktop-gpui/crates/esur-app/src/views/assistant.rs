//! 1:1 Electron-faithful Single Unified AI Assistant Pane (`desktop-electron/src/assistant-pane.tsx`).
//!
//! Features:
//! - Single global conversation state preserved seamlessly across all workspace pages
//! - Markdown display (headings, bullet points, tables, fenced code blocks with Copy button)
//! - Tool execution step badges, Copy + Regenerate/Retry, Stop Streaming button, attachment pills
//! - Multiline composer (`Enter` sends, `Shift+Enter` newline, Chinese IME composition safe, draft persisted)
//! - Circular 32px primary send button matching Electron's exact geometry & colors.

use crate::state::WorkbenchApp;
use esur_core::WorkspacePage;
use esur_ui::{
    components::icon_button,
    icons::{Icon, icon_svg},
    theme::{FONT_MONO, c, radius, spx as px},
};
use gpui::{Context, FontWeight, IntoElement, ParentElement, Styled, div, prelude::*};

fn render_markdown_message(
    msg_id: &str,
    text: &str,
    t: esur_ui::theme::ThemeTokens,
    cx: &mut Context<WorkbenchApp>,
) -> gpui::Div {
    let mut blocks = div().flex().flex_col().gap(px(6.0));
    let mut in_code = false;
    let mut code_buf = Vec::new();
    let mut code_idx = 0usize;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("```") {
            if in_code {
                let code_str = code_buf.join("\n");
                let copy_payload = code_str.clone();
                let cid = format!("copy-code-{msg_id}-{code_idx}");
                code_idx += 1;
                blocks = blocks.child(
                    div()
                        .rounded(px(radius::SM))
                        .bg(c(t.surface))
                        .border_1()
                        .border_color(c(t.line))
                        .overflow_hidden()
                        .child(
                            div()
                                .px(px(8.0))
                                .py(px(3.0))
                                .bg(c(t.subtle))
                                .border_b_1()
                                .border_color(c(t.line))
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(c(t.muted))
                                        .child("程式碼"),
                                )
                                .child(
                                    div()
                                        .id(gpui::SharedString::from(cid))
                                        .cursor_pointer()
                                        .text_size(px(10.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(c(t.brand))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.copy_text_to_clipboard(copy_payload.clone(), cx);
                                        }))
                                        .child("複製"),
                                ),
                        )
                        .child(
                            div()
                                .p(px(8.0))
                                .font_family(FONT_MONO)
                                .text_size(px(11.5))
                                .text_color(c(t.ink))
                                .child(code_str),
                        ),
                );
                code_buf.clear();
                in_code = false;
            } else {
                in_code = true;
            }
            continue;
        }
        if in_code {
            code_buf.push(raw_line.to_owned());
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        if let Some(h) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            blocks = blocks.child(
                div()
                    .text_size(px(13.5))
                    .font_weight(FontWeight::BOLD)
                    .text_color(c(t.ink))
                    .child(h.replace("**", "")),
            );
        } else if let Some(bullet) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            blocks = blocks.child(
                div()
                    .pl(px(10.0))
                    .flex()
                    .gap(px(6.0))
                    .text_size(px(13.0))
                    .text_color(c(t.ink))
                    .child(div().text_color(c(t.brand)).child("•"))
                    .child(
                        div()
                            .flex_1()
                            .child(bullet.replace("**", "").replace('`', "")),
                    ),
            );
        } else if trimmed.starts_with('|')
            && trimmed.ends_with('|')
            && trimmed.matches('|').count() >= 2
        {
            let cells: Vec<&str> = trimmed
                .trim_matches('|')
                .split('|')
                .map(str::trim)
                .collect();
            let is_sep = cells
                .iter()
                .all(|c| !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':' || ch == ' '));
            if !is_sep {
                let mut row_el = div()
                    .w_full()
                    .flex()
                    .items_center()
                    .border_b_1()
                    .border_color(c(t.line_soft))
                    .bg(c(t.surface));
                for cell in cells {
                    row_el = row_el.child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .px(px(6.0))
                            .py(px(3.0))
                            .text_size(px(11.5))
                            .text_color(c(t.ink))
                            .child(cell.replace("**", "").replace('`', "")),
                    );
                }
                blocks = blocks.child(row_el);
            }
        } else {
            let is_bold_heading =
                trimmed.starts_with("**") && trimmed.ends_with("**") && trimmed.len() > 4;
            blocks = blocks.child(
                div()
                    .text_size(px(13.0))
                    .font_weight(if is_bold_heading {
                        FontWeight::BOLD
                    } else {
                        FontWeight::NORMAL
                    })
                    .text_color(c(t.ink))
                    .child(raw_line.replace("**", "").replace('`', "")),
            );
        }
    }
    blocks
}

pub fn render_assistant_pane(
    app: &WorkbenchApp,
    width: f32,
    overlay_mode: bool,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let t = app.tokens();
    let width = width.clamp(220.0, 560.0);
    let active_thread = app.assistant_store.active_thread();
    let has_messages = active_thread.is_some_and(|th| !th.messages.is_empty());

    let mut msg_list = div()
        .id("assistant-messages-scroll")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .px(px(14.0))
        .py(px(12.0))
        .flex()
        .flex_col()
        .gap(px(10.0));

    if !has_messages {
        let chip = |id: &'static str, label: &'static str| {
            div()
                .id(id)
                .cursor_pointer()
                .h(px(26.0))
                .px(px(8.0))
                .rounded(px(radius::SM))
                .bg(c(t.surface))
                .border_1()
                .border_color(c(t.line))
                .hover(|s| s.bg(c(t.hover)))
                .flex()
                .items_center()
                .text_size(px(11.5))
                .text_color(c(t.ink))
                .whitespace_nowrap()
                .child(label)
        };
        msg_list = msg_list.child(
            div().w_full().flex().flex_col().gap(px(8.0)).child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(5.0))
                    .child(chip("asst-g-manual", "手動訓練").on_click(cx.listener(
                        |this, _, _, cx| {
                            this.navigate(WorkspacePage::TrainManual, cx);
                        },
                    )))
                    .child(chip("asst-g-auto", "AI 自主訓練").on_click(cx.listener(
                        |this, _, _, cx| {
                            this.navigate(WorkspacePage::TrainAi, cx);
                        },
                    )))
                    .child(chip("asst-g-model", "前往模型設定").on_click(cx.listener(
                        |this, _, _, cx| {
                            this.settings_tab = crate::state::SettingsTab::ModelConnection;
                            this.navigate(WorkspacePage::Settings, cx);
                        },
                    ))),
            ),
        );
    } else if let Some(active) = active_thread {
        for (m_idx, m) in active.messages.iter().enumerate() {
            let is_user = m.role == "user";
            if is_user {
                let mut bubble = div()
                    .max_w(px((width - 42.0).max(160.0)))
                    .px(px(12.0))
                    .py(px(8.0))
                    .rounded(px(14.0))
                    .bg(c(t.user_bubble))
                    .text_size(px(13.5))
                    .text_color(c(t.user_bubble_text))
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(m.text.clone());

                if !m.attachments.is_empty() {
                    bubble = bubble.child(
                        div()
                            .text_size(px(11.0))
                            .text_color(c(t.user_bubble_text))
                            .child(format!("附件：{}", m.attachments.join("、"))),
                    );
                }

                msg_list = msg_list.child(div().w_full().flex().justify_end().child(bubble));
            } else {
                let copy_txt = m.text.clone();
                let mut block = div()
                    .w_full()
                    .flex()
                    .flex_col()
                    .gap(px(5.0))
                    .child(render_markdown_message(&m.id, &m.text, t, cx));

                if !m.tool_logs.is_empty() {
                    let mut logs_row = div().flex().flex_wrap().gap(px(4.0));
                    for tl in &m.tool_logs {
                        logs_row = logs_row.child(
                            div()
                                .px(px(7.0))
                                .py(px(2.0))
                                .rounded(px(radius::PILL))
                                .bg(c(if tl.ok { t.brand_pale } else { t.warn_surface }))
                                .border_1()
                                .border_color(c(if tl.ok { t.line } else { t.warn_border }))
                                .text_size(px(10.5))
                                .text_color(c(if tl.ok { t.brand } else { t.warm }))
                                .child(format!("{} · {}", tl.tool, tl.summary)),
                        );
                    }
                    block = block.child(logs_row);
                }

                let actions_row = div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .text_size(px(11.0))
                    .text_color(c(t.muted))
                    .child(m.timestamp.clone())
                    .child(
                        div()
                            .id(("asst-copy", m_idx))
                            .cursor_pointer()
                            .hover(move |s| s.text_color(c(t.ink)))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.copy_text_to_clipboard(copy_txt.clone(), cx);
                            }))
                            .child("複製"),
                    )
                    .child(
                        div()
                            .id(("asst-regen", m_idx))
                            .cursor_pointer()
                            .text_color(c(if m.failed { t.brand } else { t.muted }))
                            .hover(move |s| s.text_color(c(t.brand)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.retry_last_assistant_message(cx);
                            }))
                            .child(if m.failed { "重試" } else { "重新生成" }),
                    );
                block = block.child(actions_row);

                msg_list = msg_list.child(block);
            }
        }
    }

    let mut attach_strip = div().flex().flex_wrap().gap(px(4.0));
    for (idx, path) in app.assistant_attachments.iter().enumerate() {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file")
            .to_owned();
        attach_strip = attach_strip.child(
            div()
                .px(px(7.0))
                .py(px(2.0))
                .rounded(px(radius::SM))
                .bg(c(t.subtle))
                .border_1()
                .border_color(c(t.line))
                .flex()
                .items_center()
                .gap(px(4.0))
                .text_size(px(11.0))
                .child(name)
                .child(
                    div()
                        .id(("rm-att", idx))
                        .cursor_pointer()
                        .text_color(c(t.muted))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.remove_assistant_attachment(idx, cx);
                        }))
                        .child("×"),
                ),
        );
    }

    let can_send = !app.assistant_input.read(cx).text().trim().is_empty();

    div()
        .w(px(width))
        .h_full()
        .flex_shrink_0()
        .when(overlay_mode, |el| el.rounded(px(radius::LG)).border_1())
        .when(!overlay_mode, |el| {
            el.rounded_l(px(radius::LG)).border_y_1().border_l_1()
        })
        .bg(c(t.assistant_surface))
        .border_color(c(t.line))
        .flex()
        .flex_col()
        .overflow_hidden()
        .child(
            div()
                .px(px(14.0))
                .py(px(10.0))
                .border_b_1()
                .border_color(c(t.line))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_size(px(14.0))
                                .font_weight(FontWeight::BOLD)
                                .text_color(c(t.ink))
                                .child("AI 助理"),
                        )
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(c(if app.assistant_busy { t.brand } else { t.muted }))
                                .child(if app.assistant_busy {
                                    "串流生成中…"
                                } else if app.settings.offline_mode {
                                    "本機離線"
                                } else {
                                    "端點就緒"
                                }),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .when(app.assistant_busy, |el| {
                            el.child(
                                icon_button("asst-stop-gen", Icon::Square, false, false, t)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.stop_assistant_generation(cx);
                                    })),
                            )
                        })
                        .child(
                            icon_button("asst-close-pane", Icon::PanelLeft, false, false, t)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.settings.assistant_open = false;
                                    this.save_settings();
                                    cx.notify();
                                })),
                        ),
                ),
        )
        .child(msg_list)
        .child(
            div()
                .px(px(12.0))
                .pb(px(12.0))
                .pt(px(4.0))
                .flex()
                .flex_col()
                .gap(px(6.0))
                .when(!app.assistant_attachments.is_empty(), |el| {
                    el.child(attach_strip)
                })
                .child(
                    div()
                        .p(px(8.0))
                        .rounded(px(12.0))
                        .bg(c(t.surface))
                        .border_1()
                        .border_color(c(t.line))
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(app.assistant_input.clone())
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    icon_button("asst-attach", Icon::Plus, false, false, t)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.pick_assistant_attachment(cx);
                                        })),
                                )
                                .child(
                                    div()
                                        .id("asst-send-circle")
                                        .w(px(32.0))
                                        .h(px(32.0))
                                        .rounded(px(16.0))
                                        .bg(c(t.brand))
                                        .opacity(if can_send { 1.0 } else { 0.58 })
                                        .cursor_pointer()
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            let txt =
                                                this.assistant_input.read(cx).text().to_owned();
                                            if !txt.trim().is_empty() {
                                                this.assistant_store
                                                    .set_active_draft(String::new());
                                                this.assistant_input
                                                    .update(cx, |i, cx| i.set_text("", cx));
                                                this.submit_assistant_message(txt, cx);
                                            }
                                        }))
                                        .child(icon_svg(Icon::ArrowUp, 16.0, c(t.on_brand))),
                                ),
                        ),
                ),
        )
}
