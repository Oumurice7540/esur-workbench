//! Electron-aligned Right Data Preview Drawer (`desktop-electron/src/file-preview.tsx`).
//! Backed directly by unified `DatasetStore` (live copy-on-write edits, StableRowId selection,
//! one-click single-row prediction, and expand to full dataset table).

use crate::state::WorkbenchApp;
use esur_core::WorkspacePage;
use esur_ui::{
    components::{ButtonVariant, button, empty_state, icon_button},
    icons::{Icon, icon_svg},
    theme::{c, radius, spx as px},
};
use gpui::{
    Context, FontWeight, IntoElement, ParentElement, Styled, div, prelude::*, uniform_list,
};

pub fn render_preview_drawer(
    app: &WorkbenchApp,
    cx: &mut Context<WorkbenchApp>,
) -> impl IntoElement {
    let t = app.tokens();
    let width = app.settings.preview_width.clamp(230.0, 560.0);

    let body = if let Some(ds) = app.dataset.clone() {
        let rows = ds.filtered_indices().len();
        let cols = ds.col_count().min(4);
        let sel_id = ds.selected_stable_row_id();
        let header_line = format!(
            "{} · {}／{} 列 × {} 欄{}",
            ds.source.label,
            rows,
            ds.row_count(),
            ds.col_count(),
            if ds.is_dirty() {
                format!(" · 已改 {} 格", ds.edited_cell_count())
            } else {
                String::new()
            }
        );

        let ds_for_list = ds.clone();
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(
                div()
                    .px(px(10.0))
                    .py(px(6.0))
                    .bg(c(t.subtle))
                    .border_b_1()
                    .border_color(c(t.line))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex_1()
                            .overflow_hidden()
                            .text_size(px(11.5))
                            .text_color(c(t.muted))
                            .child(header_line),
                    )
                    .child(
                        button(
                            "prev-open-full",
                            "完整表格編輯",
                            None,
                            ButtonVariant::Ghost,
                            false,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.navigate(WorkspacePage::Data, cx);
                        })),
                    ),
            )
            .when_some(sel_id, |el, rid| {
                el.child(
                    div()
                        .px(px(10.0))
                        .py(px(6.0))
                        .bg(c(t.brand_pale))
                        .border_b_1()
                        .border_color(c(t.line))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .child(
                            div()
                                .text_size(px(11.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(c(t.brand))
                                .child(format!("已選列 #{rid}")),
                        )
                        .child(
                            button(
                                "prev-predict-row",
                                "預測此列",
                                Some(Icon::Play),
                                ButtonVariant::Primary,
                                app.predict_busy,
                                t,
                            )
                            .on_click(cx.listener(
                                move |this, _, _, cx| {
                                    this.navigate(WorkspacePage::Predict, cx);
                                    this.predict_dataset_stable_row(rid, false, cx);
                                },
                            )),
                        ),
                )
            })
            .child(
                div().flex_1().min_h_0().child(
                    uniform_list(
                        "preview-drawer-ul",
                        rows,
                        cx.processor(move |_this, range: std::ops::Range<usize>, _, cx| {
                            range
                                .map(|vis_r| {
                                    let backing = ds_for_list.filtered_indices()[vis_r];
                                    let rid = ds_for_list.stable_row_id_at(backing).unwrap_or(0);
                                    let selected =
                                        ds_for_list.selected_stable_row_id() == Some(rid);
                                    let mut row_el = div()
                                        .id(("prev-row", vis_r))
                                        .cursor_pointer()
                                        .h(px(28.0))
                                        .px(px(8.0))
                                        .bg(c(if selected { t.brand_pale } else { t.surface }))
                                        .hover(move |s| s.bg(c(t.hover)))
                                        .border_b_1()
                                        .border_color(c(t.line_soft))
                                        .flex()
                                        .items_center()
                                        .gap(px(6.0))
                                        .text_size(px(11.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.select_dataset_row_and_sync_editor(rid, cx);
                                        }))
                                        .child(
                                            div()
                                                .w(px(42.0))
                                                .font_weight(if selected {
                                                    FontWeight::BOLD
                                                } else {
                                                    FontWeight::NORMAL
                                                })
                                                .text_color(c(if selected {
                                                    t.brand
                                                } else {
                                                    t.muted
                                                }))
                                                .child(format!("#{rid}")),
                                        );
                                    for c_idx in 0..cols {
                                        row_el = row_el.child(
                                            div()
                                                .flex_1()
                                                .overflow_hidden()
                                                .child(ds_for_list.cell_string(backing, c_idx)),
                                        );
                                    }
                                    row_el
                                })
                                .collect()
                        }),
                    )
                    .track_scroll(&app.preview_scroll)
                    .size_full(),
                ),
            )
            .into_any_element()
    } else {
        div()
            .p(px(14.0))
            .child(empty_state(
                Icon::FileText,
                "尚無預覽檔案",
                "匯入 CSV／Excel 後，將即時顯示於右側資料預覽抽屜。",
                t,
            ))
            .into_any_element()
    };

    div()
        .w(px(width))
        .h_full()
        .flex_shrink_0()
        .rounded_r(px(radius::LG))
        .bg(c(t.surface))
        .border_y_1()
        .border_r_1()
        .border_color(c(t.line))
        .flex()
        .flex_col()
        .overflow_hidden()
        .child(
            div()
                .px(px(12.0))
                .py(px(10.0))
                .bg(c(t.subtle))
                .border_b_1()
                .border_color(c(t.line))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(icon_svg(Icon::FileSpreadsheet, 15.0, c(t.brand)))
                        .child(
                            div()
                                .text_size(px(13.5))
                                .font_weight(FontWeight::BOLD)
                                .child("資料預覽"),
                        ),
                )
                .child(
                    icon_button("prev-close", Icon::X, false, false, t).on_click(cx.listener(
                        |this, _, _, cx| {
                            this.settings.preview_open = false;
                            this.save_settings();
                            cx.notify();
                        },
                    )),
                ),
        )
        .child(div().flex_1().min_h_0().child(body))
}
